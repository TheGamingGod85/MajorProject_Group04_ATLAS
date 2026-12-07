"""test_providers.py — Tests for OpenRouter free models, Ollama local+cloud listing, and rate-limit failover."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage

from major_browser_agent import events, main, providers, settings_store

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv("ATLAS_CONFIG_DIR", str(tmp_path))
    for var in (
        "PLANNER_PROVIDER",
        "EXECUTOR_PROVIDER",
        "PLANNER_MODEL",
        "EXECUTOR_MODEL",
        "OPENROUTER_MODEL",
        "OLLAMA_MODEL",
        "OLLAMA_EXECUTOR_MODEL",
        "OPENROUTER_API_KEY",
        "NVIDIA_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    providers._models_cache.clear()
    return tmp_path


def test_defaults_keep_planner_openrouter_and_executor_ollama(isolated_config, monkeypatch):
    # Even if an old OLLAMA_MODEL exists in env, default openrouter planner must keep its OpenRouter ID.
    monkeypatch.setenv("OLLAMA_MODEL", "gemma4:31b-cloud")
    s = main.load_settings()
    assert s["planner_provider"] == "openrouter"
    assert s["model"] == providers.DEFAULT_OPENROUTER_MODEL
    assert s["executor_provider"] == "ollama"
    assert s["executor_model"] == providers.DEFAULT_OLLAMA_LOCAL_EXECUTOR_MODEL


def test_openrouter_free_model_parsing_filters_paid_and_non_tool_models():
    raw = [
        {
            "id": "openai/gpt-5",
            "name": "GPT 5",
            "pricing": {"prompt": "0.00001", "completion": "0.00003"},
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "supported_parameters": ["tools"],
        },
        {
            "id": "google/lyria-3-pro-preview",
            "name": "Lyria 3",
            "pricing": {"prompt": "0", "completion": "0"},
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text", "audio"]},
            "supported_parameters": [],
        },
        {
            "id": "google/gemma-4-31b-it:free",
            "name": "Google: Gemma 4 31B IT (free)",
            "pricing": {"prompt": "0", "completion": "0"},
            "architecture": {"input_modalities": ["image", "text"], "output_modalities": ["text"]},
            "supported_parameters": ["tools", "temperature"],
        },
        {
            "id": "nvidia/nemotron-3-ultra-550b-a55b:free",
            "name": "NVIDIA: Nemotron 3 Ultra (free)",
            "pricing": {"prompt": "0", "completion": "0"},
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "supported_parameters": ["tools"],
        },
        {
            "id": "openrouter/free",
            "name": "OpenRouter Free Auto",
            "pricing": {"prompt": "0", "completion": "0"},
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "supported_parameters": [],
        },
    ]
    models = providers._parse_openrouter_free_models(raw)
    ids = [m["id"] for m in models]
    assert "openai/gpt-5" not in ids
    assert "google/lyria-3-pro-preview" not in ids
    assert "google/gemma-4-31b-it:free" in ids
    assert "nvidia/nemotron-3-ultra-550b-a55b:free" in ids
    assert "openrouter/free" in ids
    gemma = next(m for m in models if m["id"] == "google/gemma-4-31b-it:free")
    assert gemma["supports_vision"] is True
    assert gemma["free"] is True


def test_ollama_listing_includes_both_local_and_cloud_models():
    fake_list = SimpleNamespace(
        models=[
            SimpleNamespace(model="gemma4:31b-cloud"),
            SimpleNamespace(model="qwen3-vl:8b"),
            SimpleNamespace(model="qwen3.5:9b"),
            SimpleNamespace(model="mxbai-embed-large:latest"),
        ]
    )
    with patch("ollama.list", return_value=fake_list):
        models, err = providers.fetch_ollama_models()
    assert err is None
    ids = [m["id"] for m in models]
    assert "mxbai-embed-large:latest" not in ids
    assert "qwen3-vl:8b" in ids
    assert "qwen3.5:9b" in ids
    assert "gemma4:31b-cloud" in ids
    vl = next(m for m in models if m["id"] == "qwen3-vl:8b")
    cloud = next(m for m in models if m["id"] == "gemma4:31b-cloud")
    assert vl["is_cloud"] is False and vl["supports_vision"] is True
    assert cloud["is_cloud"] is True
    # Local vision model prioritized before :cloud tags
    assert ids.index("qwen3-vl:8b") < ids.index("gemma4:31b-cloud")


def test_openrouter_failover_switches_model_on_rate_limit_and_emits_event(isolated_config):
    seen_events = []
    events.set_sink(seen_events.append)
    try:
        model = providers.OpenRouterFailoverModel(
            model_name="google/gemma-4-31b-it:free",
            role="planner",
            api_key="sk-or-test",
        )
        assert isinstance(model, BaseChatModel)

        catalog = [
            {"id": "google/gemma-4-31b-it:free", "supports_tools": True, "supports_vision": True},
            {"id": "nvidia/nemotron-3.5-super-vl:free", "supports_tools": True, "supports_vision": True},
            {"id": "openrouter/free", "supports_tools": True, "supports_vision": True},
        ]

        attempts = []

        def fake_make_client(model_id: str):
            client = MagicMock()

            def _bind(tools, **kw):
                bound = MagicMock()

                def _invoke(msgs, config=None, **ikw):
                    attempts.append(model_id)
                    if model_id == "google/gemma-4-31b-it:free":
                        err = RuntimeError("Error code: 429 - Rate limit exceeded")
                        raise err
                    return AIMessage(content="Recovered via backup free model")

                bound.invoke.side_effect = _invoke
                return bound

            client.bind_tools.side_effect = _bind
            return client

        with patch("major_browser_agent.providers.fetch_openrouter_free_models", return_value=(catalog, None)):
            with patch.object(model, "_make_client", side_effect=fake_make_client):
                bound = model.bind_tools([])
                reply = bound.invoke([HumanMessage(content="Hi")])
                # Second call must reuse switched model directly without retrying failed primary.
                reply2 = bound.invoke([HumanMessage(content="Again")])

        assert reply.content == "Recovered via backup free model"
        assert reply2.content == "Recovered via backup free model"
        assert attempts == [
            "google/gemma-4-31b-it:free",
            "nvidia/nemotron-3.5-super-vl:free",
            "nvidia/nemotron-3.5-super-vl:free",
        ]
        switched = [e for e in seen_events if e["type"] == "model_switched"]
        assert len(switched) == 1
        assert switched[0]["role"] == "planner"
        assert switched[0]["from_model"] == "google/gemma-4-31b-it:free"
        assert switched[0]["to_model"] == "nvidia/nemotron-3.5-super-vl:free"
    finally:
        events.set_sink(None)


def test_settings_store_accepts_openrouter_and_rejects_invalid_provider(isolated_config):
    assert settings_store.coerce("planner_provider", "OpenRouter") == "openrouter"
    assert settings_store.coerce("executor_provider", "ollama") == "ollama"
    with pytest.raises(ValueError):
        settings_store.coerce("planner_provider", "unknown_vendor")


def test_bypass_permissions_persists_and_applies_to_live_session(isolated_config):
    assert main.load_settings()["bypass_permissions"] is False
    settings_store.save_patch({"bypass_permissions": "true"})
    assert main.load_settings()["bypass_permissions"] is True
    # Applies to the next action, not just a fresh session (no "New chat" needed).
    assert settings_store.session_scoped_changed({"bypass_permissions": True}) is False


def test_bridge_models_list_and_openrouter_secret_roundtrip(tmp_path):
    env = os.environ.copy()
    env["ATLAS_CONFIG_DIR"] = str(tmp_path)

    proc = subprocess.Popen(
        [sys.executable, "-m", "major_browser_agent.bridge"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
        env=env,
    )
    cmds = [
        {"type": "settings_set", "patch": {"openrouter_api_key": "sk-or-secret-xyz", "planner_provider": "openrouter"}},
        {"type": "models_list", "provider": "ollama", "refresh": False},
        {"type": "exit"},
    ]
    proc.stdin.write("\n".join(json.dumps(c) for c in cmds) + "\n")
    proc.stdin.flush()
    out, _ = proc.communicate(timeout=60)

    evts = [json.loads(line) for line in out.splitlines()]
    settings_evts = [e for e in evts if e["type"] == "settings"]
    assert settings_evts[-1]["provider_secrets"]["openrouter_api_key"] is True
    assert "sk-or-secret-xyz" not in json.dumps(settings_evts[-1])
    model_evts = [e for e in evts if e["type"] == "models" and e["provider"] == "ollama"]
    assert len(model_evts) == 1
    assert isinstance(model_evts[0]["models"], list)
    assert proc.returncode == 0


def test_custom_endpoint_normalization_and_settings_store(isolated_config, monkeypatch):
    monkeypatch.delenv("CUSTOM_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("CUSTOM_API_KEY", raising=False)

    assert providers.normalize_custom_base_url("http://localhost:1234/v1/") == "http://localhost:1234/v1"
    assert providers.normalize_custom_base_url("http://localhost:1234/v1/models") == "http://localhost:1234/v1"
    assert providers.normalize_custom_base_url("https://api.example.com/openai/chat/completions") == "https://api.example.com/openai"
    assert providers.normalize_custom_base_url("") == ""

    assert settings_store.coerce("planner_provider", "Custom") == "custom"
    assert settings_store.coerce("executor_provider", "custom") == "custom"
    assert settings_store.coerce("custom_endpoint_url", " http://localhost:8000/v1/ ") == "http://localhost:8000/v1/"

    settings_store.save_patch({"custom_endpoint_url": "http://localhost:1234/v1"})
    assert main.load_settings()["custom_endpoint_url"] == "http://localhost:1234/v1"
    assert providers.resolve_custom_base_url("http://localhost:9000") == "http://localhost:9000/v1"
    assert providers.resolve_custom_base_url("http://localhost:9000/v1/models") == "http://localhost:9000/v1"

    providers.save_provider_secrets({"custom_api_key": "sk-custom-123"})
    assert providers.get_custom_api_key() == "sk-custom-123"


def test_fetch_custom_models_handles_empty_direct_and_v1_fallback(isolated_config, monkeypatch):
    monkeypatch.delenv("CUSTOM_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("CUSTOM_API_KEY", raising=False)

    models, err = providers.fetch_custom_models("", refresh=True)
    assert models == []
    assert err is not None

    seen_requests: list[tuple[str, dict[str, str]]] = []

    class FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

        def raise_for_status(self):
            if self.status_code >= 400:
                import httpx
                req = httpx.Request("GET", "http://example.invalid")
                raise httpx.HTTPStatusError("err", request=req, response=self)

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, headers=None):
            seen_requests.append((url, dict(headers or {})))
            if url == "http://localhost:1234/models":
                return FakeResp(404, {})
            if url == "http://localhost:1234/v1/models":
                return FakeResp(
                    200,
                    {
                        "data": [
                            {"id": "qwen2.5-vl-7b", "owned_by": "lmstudio", "vision": True},
                            {"id": "llama-3.1-8b", "owned_by": "lmstudio"},
                        ]
                    },
                )
            return FakeResp(
                200,
                {"data": [{"id": "vllm-model", "name": "vLLM Model"}]},
            )

    with patch("major_browser_agent.providers.httpx.Client", FakeClient):
        models, err = providers.fetch_custom_models(
            "http://localhost:1234",
            api_key="sk-test-token",
            refresh=True,
        )
        assert err is None
        assert [m["id"] for m in models] == ["qwen2.5-vl-7b", "llama-3.1-8b"]
        assert models[0]["supports_vision"] is True
        assert seen_requests[0][0] == "http://localhost:1234/models"
        assert seen_requests[1][0] == "http://localhost:1234/v1/models"
        assert seen_requests[1][1].get("Authorization") == "Bearer sk-test-token"

        seen_requests.clear()
        models2, err2 = providers.list_models(
            "custom",
            refresh=True,
            endpoint_url="http://localhost:8000/v1",
        )
        assert err2 is None
        assert [m["id"] for m in models2] == ["vllm-model"]
        assert seen_requests[0][0] == "http://localhost:8000/v1/models"
        assert "Authorization" not in seen_requests[0][1]


def test_build_model_custom_endpoint(isolated_config, monkeypatch):
    monkeypatch.delenv("CUSTOM_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("CUSTOM_API_KEY", raising=False)

    with pytest.raises(ValueError):
        main.build_model(
            provider="custom",
            model_name="local-model",
            keep_alive="-1m",
            role="planner",
            custom_endpoint_url="",
        )

    client = main.build_model(
        provider="custom",
        model_name="qwen2.5-vl-7b",
        keep_alive="-1m",
        role="executor",
        custom_endpoint_url="http://localhost:1234/v1/models",
    )
    assert getattr(client, "model_name", None) == "qwen2.5-vl-7b"
    assert getattr(client, "openai_api_base", None) == "http://localhost:1234/v1"
    assert client.openai_api_key.get_secret_value() == "not-needed"
    assert getattr(client, "reasoning_effort", None) == "none"
    assert getattr(client, "extra_body", None) == {
        "chat_template_kwargs": {"enable_thinking": False}
    }

    client_auth = main.build_model(
        provider="custom",
        model_name="custom-hosted",
        keep_alive="-1m",
        role="planner",
        custom_endpoint_url="https://api.example.com/v1",
        custom_api_key="sk-custom-key",
    )
    assert client_auth.openai_api_key.get_secret_value() == "sk-custom-key"
