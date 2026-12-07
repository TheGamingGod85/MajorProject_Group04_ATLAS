"""providers.py — Multi-provider LLM discovery, OpenRouter client, and rate-limit failover.

Handles:
  - Dynamic live model catalog fetching for OpenRouter (free `:free` models + `openrouter/free`),
    Ollama (installed local + `:cloud` models), and NVIDIA NIM.
  - Persistent write-only storage for provider API keys (`OPENROUTER_API_KEY`, `NVIDIA_API_KEY`)
    in `config/providers.json` (layered cleanly above `.env`).
  - `OpenRouterFailoverModel`: automatic rate-limit / availability failover across OpenRouter free
    models while preserving `.bind_tools(...)` and notifying the UI via `events.model_switched()`.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, List, Optional, Sequence

import httpx
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_openai import ChatOpenAI
from pydantic import Field, PrivateAttr

from . import events
from .db.config import config_dir

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODELS_URL = f"{OPENROUTER_BASE_URL}/models"

DEFAULT_OPENROUTER_MODEL = "google/gemma-4-31b-it:free"
DEFAULT_OLLAMA_LOCAL_EXECUTOR_MODEL = "qwen3-vl:8b"

VALID_LLM_PROVIDERS = ("openrouter", "ollama", "nvidia", "custom")

PROVIDER_SECRETS: tuple[str, ...] = (
    "openrouter_api_key",
    "nvidia_api_key",
    "custom_api_key",
)

PROVIDER_ENV_KEYS: dict[str, str] = {
    "openrouter_api_key": "OPENROUTER_API_KEY",
    "nvidia_api_key": "NVIDIA_API_KEY",
    "custom_api_key": "CUSTOM_API_KEY",
}

# Fallback free list used only if OpenRouter catalog fetch fails offline.
CURATED_OPENROUTER_FREE_MODELS: list[dict[str, Any]] = [
    {
        "id": "google/gemma-4-31b-it:free",
        "name": "Google: Gemma 4 31B IT (free)",
        "free": True,
        "supports_vision": True,
        "supports_tools": True,
        "is_cloud": True,
    },
    {
        "id": "google/gemma-4-26b-a4b-it:free",
        "name": "Google: Gemma 4 26B A4B IT (free)",
        "free": True,
        "supports_vision": True,
        "supports_tools": True,
        "is_cloud": True,
    },
    {
        "id": "nvidia/nemotron-3.5-super-vl:free",
        "name": "NVIDIA: Nemotron 3.5 Super VL (free)",
        "free": True,
        "supports_vision": True,
        "supports_tools": True,
        "is_cloud": True,
    },
    {
        "id": "nvidia/nemotron-3-ultra-550b-a55b:free",
        "name": "NVIDIA: Nemotron 3 Ultra 550B (free)",
        "free": True,
        "supports_vision": False,
        "supports_tools": True,
        "is_cloud": True,
    },
    {
        "id": "openrouter/free",
        "name": "OpenRouter: Auto Free Router",
        "free": True,
        "supports_vision": True,
        "supports_tools": True,
        "is_cloud": True,
    },
]

_CACHE_TTL_SECONDS = 300.0
_models_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_cache_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Provider API Key Persistence (config/providers.json)
# ---------------------------------------------------------------------------


def providers_config_path() -> Path:
    return config_dir() / "providers.json"


def _read_saved_providers() -> dict[str, Any]:
    try:
        raw = json.loads(providers_config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def export_provider_secrets() -> None:
    """Export saved provider secrets into os.environ without touching .env."""
    saved = _read_saved_providers()
    for key, env_name in PROVIDER_ENV_KEYS.items():
        val = str(saved.get(key) or "").strip()
        if val:
            os.environ[env_name] = val


def save_provider_secrets(patch: dict[str, Any]) -> dict[str, bool]:
    """Persist non-empty provider API keys to config/providers.json."""
    merged = _read_saved_providers()
    changed = False
    for key in PROVIDER_SECRETS:
        if key in patch:
            val = str(patch[key] or "").strip()
            if val:
                merged[key] = val
                os.environ[PROVIDER_ENV_KEYS[key]] = val
                changed = True
    if changed:
        merged["saved_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        path = providers_config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        try:
            path.chmod(0o600)
        except OSError:
            pass
    return provider_secrets_status()


def provider_secrets_status() -> dict[str, bool]:
    """Return True/False per provider secret (checks both providers.json and env)."""
    saved = _read_saved_providers()
    out: dict[str, bool] = {}
    for key, env_name in PROVIDER_ENV_KEYS.items():
        val = str(saved.get(key) or os.environ.get(env_name) or "").strip()
        out[key] = bool(val)
    return out


def get_openrouter_api_key() -> str:
    saved = _read_saved_providers()
    return str(
        saved.get("openrouter_api_key") or os.environ.get("OPENROUTER_API_KEY") or ""
    ).strip()


def get_custom_api_key() -> str:
    saved = _read_saved_providers()
    return str(
        saved.get("custom_api_key") or os.environ.get("CUSTOM_API_KEY") or ""
    ).strip()


def normalize_custom_base_url(url: str) -> str:
    """Normalize a user-pasted OpenAI-compatible base URL cleanly."""
    clean = (url or "").strip().rstrip("/")
    if not clean:
        return ""
    for suffix in ("/chat/completions", "/models"):
        if clean.lower().endswith(suffix):
            clean = clean[: -len(suffix)].rstrip("/")
            break
    if not (clean.startswith("http://") or clean.startswith("https://")):
        clean = f"http://{clean}"
    return clean


def resolve_custom_base_url(url: str) -> str:
    """Return an OpenAI-compatible ChatOpenAI base_url (adding /v1 for bare host:port URLs)."""
    from urllib.parse import urlparse

    base = normalize_custom_base_url(url)
    if not base:
        return ""
    parsed = urlparse(base)
    if parsed.path in ("", "/"):
        return f"{base}/v1"
    return base


# ---------------------------------------------------------------------------
# Live Model Discovery
# ---------------------------------------------------------------------------


def _is_zero_price(val: Any) -> bool:
    if val is None or val == "":
        return False
    try:
        return float(val) == 0.0
    except (TypeError, ValueError):
        return str(val).strip() == "0"


def _parse_openrouter_free_models(raw_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter OpenRouter catalog to free text/tool-capable chat models."""
    parsed: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for m in raw_items:
        if not isinstance(m, dict):
            continue
        mid = str(m.get("id") or "").strip()
        if not mid or mid in seen_ids:
            continue
        pricing = m.get("pricing") or {}
        is_zero = _is_zero_price(pricing.get("prompt")) and _is_zero_price(
            pricing.get("completion")
        )
        is_free_tag = mid.endswith(":free") or mid == "openrouter/free"
        if not (is_zero or is_free_tag):
            continue

        arch = m.get("architecture") or {}
        input_mods = [str(x).lower() for x in (arch.get("input_modalities") or ["text"])]
        output_mods = [str(x).lower() for x in (arch.get("output_modalities") or ["text"])]
        supported_params = [str(x).lower() for x in (m.get("supported_parameters") or [])]

        # Skip pure audio/image generation models (e.g. lyria-3-pro) that lack chat tool-use.
        if "text" not in output_mods:
            continue
        supports_tools = ("tools" in supported_params) or (mid == "openrouter/free")
        if not supports_tools:
            continue

        supports_vision = ("image" in input_mods) or (mid == "openrouter/free")
        seen_ids.add(mid)
        parsed.append(
            {
                "id": mid,
                "name": str(m.get("name") or mid),
                "free": True,
                "supports_vision": supports_vision,
                "supports_tools": supports_tools,
                "is_cloud": True,
                "context_length": m.get("context_length"),
            }
        )

    # Sort with Gemma 4 / vision+tool models first and openrouter/free router available.
    def _sort_key(item: dict[str, Any]) -> tuple:
        mid = item["id"]
        is_default = 0 if mid == DEFAULT_OPENROUTER_MODEL else 1
        is_gemma4 = 0 if "gemma-4" in mid else 1
        is_router = 0 if mid == "openrouter/free" else 1
        no_vision = 0 if item.get("supports_vision") else 1
        return (is_default, is_gemma4, no_vision, is_router, mid)

    parsed.sort(key=_sort_key)
    return parsed


def fetch_openrouter_free_models(
    refresh: bool = False,
) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Fetch live free models from OpenRouter public catalog with 5-min cache."""
    now = time.monotonic()
    if not refresh:
        with _cache_lock:
            hit = _models_cache.get("openrouter")
            if hit and (now - hit[0]) < _CACHE_TTL_SECONDS:
                return list(hit[1]), None

    try:
        with httpx.Client(timeout=12.0) as client:
            resp = client.get(OPENROUTER_MODELS_URL)
            resp.raise_for_status()
            payload = resp.json()
        raw_data = payload.get("data") if isinstance(payload, dict) else []
        models = _parse_openrouter_free_models(raw_data or [])
        if models:
            with _cache_lock:
                _models_cache["openrouter"] = (now, models)
            return list(models), None
        return list(CURATED_OPENROUTER_FREE_MODELS), "OpenRouter returned no free chat models; using curated defaults."
    except Exception as exc:
        logger.warning("Failed to fetch OpenRouter models: %s", exc)
        return (
            list(CURATED_OPENROUTER_FREE_MODELS),
            f"Could not refresh OpenRouter catalog ({exc}); showing cached defaults.",
        )


def _ollama_supports_vision(model_id: str) -> bool:
    low = model_id.lower()
    return any(
        kw in low
        for kw in ("vl", "vision", "gemma4", "gemma3", "minicpm", "llava", "pixtral", "moondream", "ministral")
    )


def fetch_ollama_models() -> tuple[list[dict[str, Any]], Optional[str]]:
    """List ALL Ollama models on the host (both local models and `:cloud` tags)."""
    try:
        import ollama

        res = ollama.list()
        raw = getattr(res, "models", None) or []
        models: list[dict[str, Any]] = []
        for entry in raw:
            mid = str(getattr(entry, "model", "") or "").strip()
            if not mid:
                continue
            low = mid.lower()
            is_cloud = low.endswith(":cloud") or "-cloud" in low
            # Skip pure embedding models from Planner/Executor chat dropdowns
            if "embed" in low:
                continue
            models.append(
                {
                    "id": mid,
                    "name": f"{mid} ({'cloud' if is_cloud else 'local'})",
                    "free": not is_cloud,
                    "supports_vision": _ollama_supports_vision(mid),
                    "supports_tools": True,
                    "is_cloud": is_cloud,
                }
            )
        # Prioritize local non-cloud vision/chat models above :cloud tags.
        models.sort(
            key=lambda m: (
                1 if m["is_cloud"] else 0,
                0 if m["supports_vision"] else 1,
                m["id"],
            )
        )
        return models, None
    except Exception as exc:
        logger.warning("Failed to list Ollama models: %s", exc)
        return [], f"Could not connect to Ollama ({exc})."


def fetch_nvidia_models(refresh: bool = False) -> tuple[list[dict[str, Any]], Optional[str]]:
    now = time.monotonic()
    if not refresh:
        with _cache_lock:
            hit = _models_cache.get("nvidia")
            if hit and (now - hit[0]) < _CACHE_TTL_SECONDS:
                return list(hit[1]), None

    try:
        from langchain_nvidia_ai_endpoints import ChatNVIDIA
    except ImportError:
        return [], "langchain-nvidia-ai-endpoints is not installed."

    try:
        raw = ChatNVIDIA.get_available_models()
        models = [
            {
                "id": str(m.id),
                "name": str(m.id),
                "free": False,
                "supports_vision": _ollama_supports_vision(str(m.id)),
                "supports_tools": True,
                "is_cloud": True,
            }
            for m in (raw or [])
            if getattr(m, "id", None)
        ]
        models.sort(key=lambda m: m["id"])
        with _cache_lock:
            _models_cache["nvidia"] = (now, models)
        return models, None
    except Exception as exc:
        return [], f"Failed to fetch NVIDIA models ({exc})."


def _parse_openai_compatible_models(
    raw_items: list[Any], *, is_remote: bool
) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in raw_items:
        if isinstance(item, str):
            mid = item.strip()
            name = mid
            ctx = None
        elif isinstance(item, dict):
            mid = str(item.get("id") or item.get("model") or item.get("name") or "").strip()
            name = str(item.get("name") or mid).strip()
            ctx = item.get("context_length") or item.get("max_model_len")
        else:
            continue
        if not mid or mid in seen_ids or "embed" in mid.lower():
            continue
        seen_ids.add(mid)
        models.append(
            {
                "id": mid,
                "name": name or mid,
                "free": not is_remote,
                "supports_vision": _ollama_supports_vision(mid),
                "supports_tools": True,
                "is_cloud": is_remote,
                "context_length": ctx,
            }
        )
    models.sort(key=lambda m: (0 if m["supports_vision"] else 1, m["id"].lower()))
    return models


def fetch_custom_models(
    endpoint_url: Optional[str] = None,
    api_key: Optional[str] = None,
    refresh: bool = False,
) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Fetch available models from a custom OpenAI-compatible HTTP endpoint."""
    from urllib.parse import urlparse

    raw_url = (endpoint_url or "").strip()
    if not raw_url:
        try:
            from .settings_store import load_saved

            raw_url = str(load_saved().get("custom_endpoint_url") or "").strip()
        except Exception:
            raw_url = ""
    if not raw_url:
        raw_url = os.environ.get("CUSTOM_ENDPOINT_URL", "").strip()

    base = normalize_custom_base_url(raw_url)
    if not base:
        return [], "Enter a Custom Endpoint URL (e.g. http://localhost:1234/v1) and click Refresh."

    cache_key = f"custom:{base}"
    now = time.monotonic()
    if not refresh:
        with _cache_lock:
            hit = _models_cache.get(cache_key)
            if hit and (now - hit[0]) < _CACHE_TTL_SECONDS:
                return list(hit[1]), None

    token = (api_key or get_custom_api_key()).strip()
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    candidate_urls = [f"{base}/models"]
    if not base.lower().endswith("/v1"):
        candidate_urls.append(f"{base}/v1/models")

    parsed_host = (urlparse(base).hostname or "").lower()
    is_remote = parsed_host not in ("localhost", "127.0.0.1", "0.0.0.0", "::1")

    last_err: Optional[str] = None
    try:
        with httpx.Client(timeout=10.0) as client:
            payload: Any = None
            for idx, probe_url in enumerate(candidate_urls):
                resp = client.get(probe_url, headers=headers)
                if resp.status_code == 404 and idx + 1 < len(candidate_urls):
                    continue
                resp.raise_for_status()
                payload = resp.json()
                break

        if isinstance(payload, dict):
            raw_items = (
                payload.get("data")
                or payload.get("models")
                or payload.get("items")
                or []
            )
        elif isinstance(payload, list):
            raw_items = payload
        else:
            raw_items = []

        models = _parse_openai_compatible_models(list(raw_items), is_remote=is_remote)
        if not models:
            return [], f"Endpoint responded at {base}, but returned no chat models."
        with _cache_lock:
            _models_cache[cache_key] = (now, models)
        return list(models), None
    except Exception as exc:
        last_err = str(exc)
        logger.warning("Failed to fetch custom endpoint models from %s: %s", base, exc)
        return [], f"Could not fetch models from {base} ({last_err})."


def list_models(
    provider: str,
    refresh: bool = False,
    *,
    endpoint_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Return available models and optional warning for the given provider."""
    p = (provider or "openrouter").strip().lower()
    if p == "openrouter":
        return fetch_openrouter_free_models(refresh=refresh)
    if p == "ollama":
        return fetch_ollama_models()
    if p == "nvidia":
        return fetch_nvidia_models(refresh=refresh)
    if p == "custom":
        return fetch_custom_models(
            endpoint_url=endpoint_url, api_key=api_key, refresh=refresh
        )
    return [], f"Unknown provider: {provider}"


# ---------------------------------------------------------------------------
# OpenRouter Rate-Limit Failover Wrapper
# ---------------------------------------------------------------------------


def _is_auth_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    status = getattr(exc, "status_code", None)
    return status == 401 or "401" in text or "invalid api key" in text or "authentication" in text


def _is_retryable_openrouter_error(exc: Exception) -> bool:
    """True when an OpenRouter call should fail over to another free model."""
    if _is_auth_error(exc):
        return False
    status = getattr(exc, "status_code", None)
    if status in (402, 404, 408, 429, 500, 502, 503, 504):
        return True
    name = type(exc).__name__.lower()
    text = f"{name}: {exc}".lower()
    keywords = (
        "ratelimit",
        "rate limit",
        "rate_limit",
        "429",
        "too many requests",
        "quota",
        "insufficient",
        "temporarily unavailable",
        "overloaded",
        "provider returned error",
        "no endpoints found",
        "not a valid model",
        "timeout",
        "timed out",
        "502",
        "503",
        "504",
    )
    return any(kw in text for kw in keywords)


class _OpenRouterBoundRunnable(Runnable):
    """Tool-bound runnable delegating calls through `OpenRouterFailoverModel`."""

    def __init__(
        self,
        owner: "OpenRouterFailoverModel",
        tools: Sequence[Any],
        bind_kwargs: dict[str, Any],
    ) -> None:
        self._owner = owner
        self._tools = list(tools)
        self._bind_kwargs = dict(bind_kwargs)

    def invoke(
        self,
        input: Any,
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> Any:
        return self._owner._invoke_with_failover(
            input,
            config=config,
            tools=self._tools,
            bind_kwargs=self._bind_kwargs,
            **kwargs,
        )


class OpenRouterFailoverModel(BaseChatModel):
    """
    LangChain ChatModel for OpenRouter that automatically fails over across free
    OpenRouter models on 429 rate limits or upstream outages, emitting UI
    notifications via `events.model_switched()`.
    """

    model_name: str = DEFAULT_OPENROUTER_MODEL
    role: str = "planner"  # "planner" | "executor"
    requires_vision: bool = False
    temperature: float = 0.0
    api_key: Optional[str] = Field(default=None, exclude=True)
    base_url: str = OPENROUTER_BASE_URL
    max_failovers: int = 5

    _active_model: str = PrivateAttr(default="")
    _failed_models: list[str] = PrivateAttr(default_factory=list)
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    def model_post_init(self, __context: Any) -> None:
        self._active_model = self.model_name or DEFAULT_OPENROUTER_MODEL

    @property
    def _llm_type(self) -> str:
        return "openrouter-failover"

    @property
    def active_model(self) -> str:
        return self._active_model or self.model_name

    def _resolve_key(self) -> str:
        key = (self.api_key or get_openrouter_api_key()).strip()
        if not key:
            raise ValueError(
                "OPENROUTER_API_KEY is not set. Add it in Settings → Agent & browser, "
                "or switch Planner provider to local Ollama."
            )
        return key

    def _make_client(self, model_id: str) -> ChatOpenAI:
        return ChatOpenAI(
            model=model_id,
            api_key=self._resolve_key(),
            base_url=self.base_url,
            temperature=self.temperature,
            default_headers={
                "HTTP-Referer": "https://github.com/atlas-agent",
                "X-Title": "ATLAS Desktop",
            },
        )

    def _pick_next_model(self, failed_model: str) -> Optional[str]:
        if failed_model and failed_model not in self._failed_models:
            self._failed_models.append(failed_model)

        models, _ = fetch_openrouter_free_models(refresh=False)
        tried = set(self._failed_models)

        # Prefer models matching tool + vision requirement first
        for m in models:
            mid = m["id"]
            if mid in tried:
                continue
            if not m.get("supports_tools", True):
                continue
            if self.requires_vision and not m.get("supports_vision", False):
                continue
            return mid

        # Second pass: relax vision check only for planner, or fall back to openrouter/free
        if "openrouter/free" not in tried:
            return "openrouter/free"
        return None

    def _invoke_with_failover(
        self,
        input: Any,
        config: Optional[RunnableConfig] = None,
        tools: Optional[Sequence[Any]] = None,
        bind_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        attempts = 0
        last_exc: Optional[Exception] = None

        while attempts <= self.max_failovers:
            with self._lock:
                current_id = self.active_model

            client = self._make_client(current_id)
            runnable: Any = (
                client.bind_tools(tools, **(bind_kwargs or {}))
                if tools is not None
                else client
            )

            try:
                return runnable.invoke(input, config=config, **kwargs)
            except Exception as exc:
                last_exc = exc
                if not _is_retryable_openrouter_error(exc):
                    raise

                with self._lock:
                    next_id = self._pick_next_model(current_id)
                    if next_id is None:
                        break
                    self._active_model = next_id

                reason = f"rate limit / unavailable ({type(exc).__name__})"
                logger.warning(
                    "OpenRouter %s switching %s -> %s due to %s",
                    self.role,
                    current_id,
                    next_id,
                    reason,
                )
                events.activity(
                    f"Model switched due to rate limits ({self.role}): {current_id} → {next_id}"
                )
                events.model_switched(
                    role=self.role,
                    from_model=current_id,
                    to_model=next_id,
                    reason="Rate limits hit on OpenRouter",
                )
                attempts += 1

        assert last_exc is not None
        raise last_exc

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: Optional[str] = None,
        **kwargs: Any,
    ) -> Runnable:
        bind_kw = dict(kwargs)
        if tool_choice is not None:
            bind_kw["tool_choice"] = tool_choice
        return _OpenRouterBoundRunnable(self, tools, bind_kw)

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = self._invoke_with_failover(messages, stop=stop, **kwargs)
        return ChatResult(generations=[ChatGeneration(message=msg)])
