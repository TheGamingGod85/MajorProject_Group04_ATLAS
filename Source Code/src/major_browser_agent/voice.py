"""voice.py — Push-to-Talk Voice Pipeline (Groq/Gemini STT, Azure/Browser TTS)
& Composer Speech-to-Text (Local Parakeet ONNX + NVIDIA NIM).
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import threading
import urllib.error
import urllib.request
import uuid
import wave
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from html import escape as xml_escape
from pathlib import Path
from typing import Any, Optional

import httpx

from .db.config import config_dir

DEFAULT_GROQ_MODEL = "whisper-large-v3-turbo"
DEFAULT_AZURE_REGION = "eastus"
DEFAULT_AZURE_VOICE = "en-US-JennyMultilingualNeural"
DEFAULT_GEMINI_STT_MODEL = "gemini-2.5-flash"

VALID_STT_PROVIDERS = ("auto", "groq", "gemini")
VALID_TTS_PROVIDERS = ("auto", "azure", "browser", "off")
VALID_PTT_MODES = ("hold", "toggle")

VOICE_SECRETS: tuple[str, ...] = (
    "groq_api_key",
    "azure_speech_key",
    "google_api_key",
)

# Common Whisper hallucinations emitted on near-silent / short cough clips.
_WHISPER_HALLUCINATIONS = frozenset(
    {
        "thank you",
        "thank you.",
        "thanks",
        "thanks.",
        "thanks for watching",
        "thanks for watching.",
        "you",
        "bye",
        "bye.",
        "goodbye",
        "goodbye.",
        "...",
    }
)


def is_valid_key(key: Optional[str]) -> bool:
    """Return True if an API key is non-empty and not a placeholder."""
    if not key:
        return False
    k = key.strip()
    return bool(
        k
        and not k.startswith("your_")
        and not k.endswith("_here")
        and "placeholder" not in k.lower()
    )


def parse_azure_region(val: Optional[str]) -> str:
    """Extract an Azure region slug from either a plain region or an endpoint URL."""
    if not val:
        return DEFAULT_AZURE_REGION
    v = val.strip()
    m = re.search(
        r"(?:https?://)?([a-z0-9-]+)\.api\.cognitive\.microsoft\.com",
        v,
        re.IGNORECASE,
    )
    if m:
        return m.group(1).lower()
    m2 = re.search(
        r"(?:https?://)?([a-z0-9-]+)\.tts\.speech\.microsoft\.com",
        v,
        re.IGNORECASE,
    )
    if m2:
        return m2.group(1).lower()
    if v.startswith("http://") or v.startswith("https://"):
        cleaned = (
            v.replace("https://", "")
            .replace("http://", "")
            .split(".")[0]
            .split("/")[0]
        )
        if cleaned:
            return cleaned.lower()
    return v.lower()


class ThinkTagFilter:
    """Strip `<think>...</think>` reasoning blocks before text reaches TTS."""

    def __init__(self) -> None:
        self.in_think = False
        self.buffer = ""
        self.post_think_strip = False

    def process(self, chunk: str) -> str:
        self.buffer += chunk
        output: list[str] = []

        while self.buffer:
            if not self.in_think:
                think_start = self.buffer.find("<think")
                if think_start == -1:
                    potential = False
                    for i in range(1, 6):
                        if len(self.buffer) >= i and "<think"[:i] == self.buffer[-i:]:
                            potential = True
                            if len(self.buffer) > i:
                                output.append(self.buffer[:-i])
                                self.buffer = self.buffer[-i:]
                            break
                    if not potential:
                        output.append(self.buffer)
                        self.buffer = ""
                    break
                else:
                    if think_start > 0:
                        output.append(self.buffer[:think_start])
                        self.buffer = self.buffer[think_start:]
                    close_bracket = self.buffer.find(">")
                    if close_bracket != -1:
                        self.in_think = True
                        self.buffer = self.buffer[close_bracket + 1 :]
                    else:
                        break
            else:
                think_end = self.buffer.find("</think>")
                if think_end != -1:
                    self.buffer = self.buffer[think_end + 8 :]
                    self.in_think = False
                    self.post_think_strip = True
                else:
                    if len(self.buffer) > 8:
                        self.buffer = self.buffer[-8:]
                    break

        out_str = "".join(output)
        if self.post_think_strip and out_str:
            out_str = out_str.lstrip("\r\n ")
            if out_str:
                self.post_think_strip = False
        return out_str

    def flush(self) -> str:
        if not self.in_think and self.buffer:
            res = self.buffer
            self.buffer = ""
            return res
        return ""


def strip_think_tags(text: str) -> str:
    """Remove all `<think>...</think>` blocks from a complete string."""
    flt = ThinkTagFilter()
    cleaned = flt.process(text) + flt.flush()
    return cleaned.strip()


def format_for_speech(text: str, max_chars: int = 900) -> str:
    """Convert an assistant markdown reply into clean, natural spoken plain text.

    Follows `core_pipeline_reference.py` voice guidelines:
      - No `<think>` blocks
      - No markdown bold/italic/headings/bullets/code blocks
      - No raw URLs recited verbatim
    """
    if not text:
        return ""

    cleaned = strip_think_tags(text)
    if not cleaned:
        return ""

    # Replace fenced code blocks with a brief spoken note.
    cleaned = re.sub(r"```[\s\S]*?```", " code snippet ", cleaned)
    # Unwrap inline code spans.
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    # Turn markdown links [label](url) into just their readable label.
    cleaned = re.sub(r"\[([^\]]+)\]\((?:https?://|file://)[^)]+\)", r"\1", cleaned)
    # Replace bare URLs with a spoken domain reference instead of spelling query strings.
    cleaned = re.sub(
        r"https?://(?:www\.)?([A-Za-z0-9.-]+)[^\s),]*",
        r"\1",
        cleaned,
    )
    # Strip headings and blockquote markers.
    cleaned = re.sub(r"(?m)^\s{0,3}(?:#{1,6}|>)\s*", "", cleaned)
    # Turn bullet/numbered lists into comma/sentence-friendly pauses.
    cleaned = re.sub(r"(?m)^\s*(?:[-*+]|\d+\.)\s+", "", cleaned)
    # Strip bold/italic/strikethrough markers.
    cleaned = re.sub(r"(\*\*|__|\*|_|~~)", "", cleaned)
    # Collapse excess whitespace/newlines into clean spacing.
    cleaned = re.sub(r"\n{2,}", ". ", cleaned)
    cleaned = re.sub(r"\s*\n\s*", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    if max_chars > 0 and len(cleaned) > max_chars:
        slice_part = cleaned[:max_chars]
        last_punct = max(slice_part.rfind(". "), slice_part.rfind("! "), slice_part.rfind("? "))
        if last_punct > max_chars // 2:
            cleaned = slice_part[: last_punct + 1].strip()
        else:
            cleaned = slice_part.rstrip(" ,;:-") + "."

    return cleaned


def voice_config_path() -> Path:
    """Path to saved voice settings JSON (under ATLAS_CONFIG_DIR or config/)."""
    return config_dir() / "voice.json"


@dataclass
class VoiceConfig:
    """Configuration for Push-to-Talk STT and Neural TTS."""

    voice_enabled: bool = True
    ptt_mode: str = "hold"  # hold | toggle
    global_ptt_enabled: bool = True
    stt_provider: str = "auto"  # auto | groq | gemini
    tts_provider: str = "auto"  # auto | azure | browser | off
    groq_model: str = DEFAULT_GROQ_MODEL
    azure_speech_region: str = DEFAULT_AZURE_REGION
    azure_voice_name: str = DEFAULT_AZURE_VOICE
    gemini_stt_model: str = DEFAULT_GEMINI_STT_MODEL

    groq_api_key: str = field(default="", repr=False)
    azure_speech_key: str = field(default="", repr=False)
    google_api_key: str = field(default="", repr=False)

    def public_dict(self) -> dict[str, Any]:
        """Non-secret configuration values safe to expose to the Electron renderer."""
        data = asdict(self)
        for secret in VOICE_SECRETS:
            data.pop(secret, None)
        return data

    def secrets_status(self) -> dict[str, bool]:
        """Boolean flags indicating whether each voice secret is configured."""
        return {
            "groq_api_key": is_valid_key(self.groq_api_key),
            "azure_speech_key": is_valid_key(self.azure_speech_key),
            "google_api_key": is_valid_key(self.google_api_key),
        }

    def resolve_stt_provider(self) -> Optional[str]:
        """Pick the active STT backend based on preference and valid credentials."""
        req = (self.stt_provider or "auto").strip().lower()
        has_groq = is_valid_key(self.groq_api_key)
        has_google = is_valid_key(self.google_api_key)
        if req == "groq":
            return "groq" if has_groq else None
        if req == "gemini":
            return "gemini" if has_google else None
        if has_groq:
            return "groq"
        if has_google:
            return "gemini"
        return None

    def resolve_tts_provider(self) -> str:
        """Pick the active TTS backend based on preference and valid credentials."""
        if not self.voice_enabled:
            return "off"
        req = (self.tts_provider or "auto").strip().lower()
        if req == "off":
            return "off"
        if req == "browser":
            return "browser"
        has_azure = is_valid_key(self.azure_speech_key)
        if req == "azure":
            return "azure" if has_azure else "browser"
        return "azure" if has_azure else "browser"


def _read_saved_voice_json() -> dict[str, Any]:
    try:
        raw = json.loads(voice_config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _as_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def load_voice_config() -> VoiceConfig:
    """Build VoiceConfig: defaults < .env / os.environ < saved config/voice.json."""
    saved = _read_saved_voice_json()

    def _pick(saved_key: str, env_key: str, default: str = "") -> str:
        val = saved.get(saved_key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        env_val = os.environ.get(env_key, "")
        if env_val.strip():
            return env_val.strip()
        return default

    voice_enabled_raw = saved.get("voice_enabled")
    if voice_enabled_raw is None and "VOICE_ENABLED" in os.environ:
        voice_enabled_raw = os.environ.get("VOICE_ENABLED")
    voice_enabled = _as_bool(voice_enabled_raw, default=True)

    global_ptt_raw = saved.get("global_ptt_enabled")
    if global_ptt_raw is None and "VOICE_GLOBAL_PTT" in os.environ:
        global_ptt_raw = os.environ.get("VOICE_GLOBAL_PTT")
    global_ptt_enabled = _as_bool(global_ptt_raw, default=True)

    ptt_mode = _pick("ptt_mode", "VOICE_PTT_MODE", "hold").lower()
    if ptt_mode not in VALID_PTT_MODES:
        ptt_mode = "hold"

    stt_provider = _pick("stt_provider", "VOICE_STT_PROVIDER", "auto").lower()
    if stt_provider not in VALID_STT_PROVIDERS:
        stt_provider = "auto"

    tts_provider = _pick("tts_provider", "VOICE_TTS_PROVIDER", "auto").lower()
    if tts_provider not in VALID_TTS_PROVIDERS:
        tts_provider = "auto"

    google_key = _pick("google_api_key", "GOOGLE_API_KEY", "")
    if not google_key:
        google_key = os.environ.get("GEMINI_API_KEY", "").strip()

    return VoiceConfig(
        voice_enabled=voice_enabled,
        ptt_mode=ptt_mode,
        global_ptt_enabled=global_ptt_enabled,
        stt_provider=stt_provider,
        tts_provider=tts_provider,
        groq_model=_pick("groq_model", "GROQ_MODEL", DEFAULT_GROQ_MODEL),
        azure_speech_region=parse_azure_region(
            _pick("azure_speech_region", "AZURE_SPEECH_REGION", DEFAULT_AZURE_REGION)
        ),
        azure_voice_name=_pick(
            "azure_voice_name", "AZURE_VOICE_NAME", DEFAULT_AZURE_VOICE
        ),
        gemini_stt_model=_pick(
            "gemini_stt_model", "GEMINI_STT_MODEL", DEFAULT_GEMINI_STT_MODEL
        ),
        groq_api_key=_pick("groq_api_key", "GROQ_API_KEY", ""),
        azure_speech_key=_pick("azure_speech_key", "AZURE_SPEECH_KEY", ""),
        google_api_key=google_key,
    )


def save_voice_patch(patch: dict[str, Any]) -> VoiceConfig:
    """Validate and persist voice configuration updates to config/voice.json."""
    if not isinstance(patch, dict):
        raise ValueError("voice settings patch must be an object")

    merged = _read_saved_voice_json()

    for key in VOICE_SECRETS:
        if key in patch:
            val = str(patch[key] or "").strip()
            if val:
                merged[key] = val

    if "voice_enabled" in patch:
        merged["voice_enabled"] = _as_bool(patch["voice_enabled"], default=True)

    if "global_ptt_enabled" in patch:
        merged["global_ptt_enabled"] = _as_bool(
            patch["global_ptt_enabled"], default=True
        )

    if "ptt_mode" in patch:
        choice = str(patch["ptt_mode"] or "hold").strip().lower()
        if choice not in VALID_PTT_MODES:
            raise ValueError(
                f"ptt_mode must be one of {', '.join(VALID_PTT_MODES)}"
            )
        merged["ptt_mode"] = choice

    if "stt_provider" in patch:
        choice = str(patch["stt_provider"] or "auto").strip().lower()
        if choice not in VALID_STT_PROVIDERS:
            raise ValueError(
                f"stt_provider must be one of {', '.join(VALID_STT_PROVIDERS)}"
            )
        merged["stt_provider"] = choice

    if "tts_provider" in patch:
        choice = str(patch["tts_provider"] or "auto").strip().lower()
        if choice not in VALID_TTS_PROVIDERS:
            raise ValueError(
                f"tts_provider must be one of {', '.join(VALID_TTS_PROVIDERS)}"
            )
        merged["tts_provider"] = choice

    if "groq_model" in patch:
        val = str(patch["groq_model"] or "").strip()
        if not val:
            raise ValueError("groq_model cannot be empty")
        merged["groq_model"] = val

    if "azure_speech_region" in patch:
        merged["azure_speech_region"] = parse_azure_region(
            str(patch["azure_speech_region"] or DEFAULT_AZURE_REGION)
        )

    if "azure_voice_name" in patch:
        val = str(patch["azure_voice_name"] or "").strip()
        if not val:
            raise ValueError("azure_voice_name cannot be empty")
        merged["azure_voice_name"] = val

    if "gemini_stt_model" in patch:
        val = str(patch["gemini_stt_model"] or "").strip()
        if val:
            merged["gemini_stt_model"] = val

    merged["saved_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    path = voice_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass
    return load_voice_config()


class VoiceConfigError(RuntimeError):
    """Raised when required voice provider credentials are missing or invalid."""


@dataclass
class TranscriptionResult:
    text: str
    provider: str
    empty: bool = False


@dataclass
class SpeechResult:
    spoken_text: str
    provider: str
    audio_b64: Optional[str] = None
    mime_type: Optional[str] = None
    use_browser_tts: bool = False


def _ext_for_mime(mime_type: str) -> str:
    m = (mime_type or "").lower()
    if "ogg" in m:
        return "ogg"
    if "mp4" in m or "m4a" in m:
        return "m4a"
    if "wav" in m:
        return "wav"
    if "mpeg" in m or "mp3" in m:
        return "mp3"
    return "webm"


def _is_hallucinated_silence(text: str, segments: Any = None) -> bool:
    """Detect common Whisper silence hallucinations when speech probability is tiny."""
    norm = text.strip().lower()
    if not norm:
        return True
    if segments:
        try:
            probs = [
                float(
                    getattr(seg, "no_speech_prob", 0.0)
                    if not isinstance(seg, dict)
                    else seg.get("no_speech_prob", 0.0)
                )
                for seg in segments
            ]
            if probs and all(p > 0.85 for p in probs):
                return True
        except Exception:
            pass
    if norm in _WHISPER_HALLUCINATIONS and segments:
        try:
            probs = [
                float(
                    getattr(seg, "no_speech_prob", 0.0)
                    if not isinstance(seg, dict)
                    else seg.get("no_speech_prob", 0.0)
                )
                for seg in segments
            ]
            if probs and max(probs) > 0.55:
                return True
        except Exception:
            pass
    return False


def transcribe_audio(
    audio_bytes: bytes,
    mime_type: str = "audio/webm",
    config: Optional[VoiceConfig] = None,
) -> TranscriptionResult:
    """Transcribe recorded push-to-talk audio via Groq Whisper (or Gemini fallback)."""
    cfg = config or load_voice_config()
    if not cfg.voice_enabled:
        raise VoiceConfigError("Voice pipeline is disabled in Settings.")

    if not audio_bytes or len(audio_bytes) < 512:
        return TranscriptionResult(text="", provider="none", empty=True)

    provider = cfg.resolve_stt_provider()
    if provider is None:
        raise VoiceConfigError(
            "No Speech-to-Text API key configured. Add a Groq API key (or Google Gemini API key) in Settings → Voice."
        )

    ext = _ext_for_mime(mime_type)

    if provider == "groq":
        from groq import Groq

        client = Groq(api_key=cfg.groq_api_key)
        res = client.audio.transcriptions.create(
            file=(f"ptt.{ext}", audio_bytes, mime_type or f"audio/{ext}"),
            model=cfg.groq_model,
            language="en",
            response_format="verbose_json",
        )
        raw_text = (getattr(res, "text", None) or "").strip()
        segments = getattr(res, "segments", None)
        if _is_hallucinated_silence(raw_text, segments):
            return TranscriptionResult(text="", provider="groq", empty=True)
        return TranscriptionResult(text=raw_text, provider="groq", empty=False)

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=cfg.google_api_key)
    prompt = (
        "Transcribe the spoken English in this audio verbatim. "
        "If there is only silence or background noise with no speech, respond with an empty string."
    )
    resp = client.models.generate_content(
        model=cfg.gemini_stt_model,
        contents=[
            types.Part.from_bytes(
                data=audio_bytes, mime_type=mime_type or "audio/webm"
            ),
            prompt,
        ],
    )
    raw_text = (getattr(resp, "text", None) or "").strip()
    if not raw_text or raw_text.lower() in ('""', "''", "[silence]", "(silence)"):
        return TranscriptionResult(text="", provider="gemini", empty=True)
    return TranscriptionResult(text=raw_text, provider="gemini", empty=False)


def synthesize_speech(
    text: str,
    config: Optional[VoiceConfig] = None,
) -> SpeechResult:
    """Synthesize spoken audio for a voice-turn reply using Azure Neural TTS or browser fallback."""
    cfg = config or load_voice_config()
    spoken_text = format_for_speech(text)
    if not spoken_text:
        return SpeechResult(spoken_text="", provider="off")

    provider = cfg.resolve_tts_provider()
    if provider == "off":
        return SpeechResult(spoken_text=spoken_text, provider="off")

    if provider == "azure":
        region = parse_azure_region(cfg.azure_speech_region)
        voice = cfg.azure_voice_name or DEFAULT_AZURE_VOICE
        parts = voice.split("-")
        lang = f"{parts[0]}-{parts[1]}" if len(parts) >= 2 else "en-US"
        ssml = (
            f"<speak version='1.0' xml:lang='{xml_escape(lang)}'>"
            f"<voice xml:lang='{xml_escape(lang)}' name='{xml_escape(voice)}'>"
            f"{xml_escape(spoken_text)}"
            f"</voice></speak>"
        )
        url = f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1"
        headers = {
            "Ocp-Apim-Subscription-Key": cfg.azure_speech_key,
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": "audio-24khz-48kbitrate-mono-mp3",
            "User-Agent": "ATLAS-Desktop",
        }
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(url, content=ssml.encode("utf-8"), headers=headers)
            resp.raise_for_status()
            audio_b64 = base64.b64encode(resp.content).decode("ascii")
        return SpeechResult(
            spoken_text=spoken_text,
            provider="azure",
            audio_b64=audio_b64,
            mime_type="audio/mpeg",
            use_browser_tts=False,
        )

    return SpeechResult(
        spoken_text=spoken_text,
        provider="browser",
        audio_b64=None,
        mime_type=None,
        use_browser_tts=True,
    )


class VoicePipeline:
    """High-level coordinator wrapping Push-to-Talk STT and modality-gated TTS."""

    def __init__(self, config: Optional[VoiceConfig] = None) -> None:
        self._config = config

    @property
    def config(self) -> VoiceConfig:
        return self._config or load_voice_config()

    def reload(self) -> VoiceConfig:
        self._config = load_voice_config()
        return self._config

    def transcribe_base64(
        self, audio_b64: str, mime_type: str = "audio/webm"
    ) -> TranscriptionResult:
        try:
            raw = base64.b64decode(audio_b64 or "", validate=False)
        except Exception:
            raw = b""
        return transcribe_audio(raw, mime_type=mime_type, config=self.config)

    def synthesize(self, text: str) -> SpeechResult:
        return synthesize_speech(text, config=self.config)


# ---------------------------------------------------------------------------
# Local Parakeet ONNX / NVIDIA NIM PCM16 Composer Transcription
# ---------------------------------------------------------------------------

MODEL = "nemo-parakeet-tdt-0.6b-v3"
QUANTIZATION = "int8"
SAMPLE_RATE = 16_000
# ponytail: local audio over 25 s is cut into fixed segments; a VAD would
# avoid splitting mid-word, add one only if transcripts start losing words.
CHUNK_SECONDS = 25

NIM_URL = "https://integrate.api.nvidia.com/v1/audio/transcriptions"
NIM_DEFAULT_MODEL = "nvidia/parakeet-tdt-0.6b-v2"

_lock = threading.Lock()
_model = None


def model_dir() -> Path:
    return config_dir() / "models" / "parakeet-tdt-0.6b-v3-int8"


def download_bytes() -> int:
    """Bytes currently on disk for the model (partial downloads included)."""
    total = 0
    try:
        for path in model_dir().rglob("*"):
            if path.is_file():
                total += path.stat().st_size
    except OSError:
        pass
    return total


def is_downloaded() -> bool:
    """True when the int8 graph files are present, not merely a partial dir."""
    folder = model_dir()
    return bool(
        (folder / "config.json").is_file()
        and list(folder.glob("encoder-model*int8.onnx"))
        and list(folder.glob("decoder_joint-model*int8.onnx"))
    )


def provider(settings: dict) -> str:
    value = str(settings.get("voice_provider") or "local").strip().lower()
    return value if value in ("local", "nvidia", "off") else "local"


def status() -> dict:
    return {
        "model": MODEL,
        "downloaded": is_downloaded(),
        "bytes": download_bytes(),
        "path": str(model_dir()),
    }


def _load():
    """Load the local model once. First call downloads it (blocking)."""
    global _model
    with _lock:
        if _model is None:
            import onnx_asr

            folder = model_dir()
            # onnx-asr treats an existing directory as offline; a failed
            # download would otherwise leave the model permanently broken.
            if folder.exists() and not is_downloaded():
                shutil.rmtree(folder, ignore_errors=True)
            _model = onnx_asr.load_model(MODEL, folder, quantization=QUANTIZATION)
        return _model


def prepare() -> dict:
    _load()
    return status()


def decode_pcm(audio: str) -> bytes:
    try:
        return base64.b64decode(audio, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("Audio payload is not valid base64.") from exc


def transcribe_local(pcm: bytes) -> str:
    import numpy as np

    model = _load()
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if samples.size == 0:
        raise ValueError("No audio recorded.")
    step = CHUNK_SECONDS * SAMPLE_RATE
    parts: list[str] = []
    for start in range(0, samples.size, step):
        text = model.recognize(samples[start : start + step], sample_rate=SAMPLE_RATE)
        if text and text.strip():
            parts.append(text.strip())
    return " ".join(parts)


def wav_bytes(pcm: bytes, rate: int = SAMPLE_RATE) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm)
    return buffer.getvalue()


def _multipart(
    fields: dict[str, str], filename: str, content: bytes, boundary: str
) -> bytes:
    lines: list[bytes] = []
    for name, value in fields.items():
        lines.append(f"--{boundary}\r\n".encode())
        lines.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        lines.append(value.encode() + b"\r\n")
    lines.append(f"--{boundary}\r\n".encode())
    lines.append(
        (
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode()
    )
    lines.append(content + b"\r\n")
    lines.append(f"--{boundary}--\r\n".encode())
    return b"".join(lines)


def transcribe_nim(pcm: bytes, settings: dict) -> str:
    key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not key:
        raise ValueError("Add your NVIDIA API key in Settings → Voice input.")
    model = str(settings.get("nvidia_voice_model") or NIM_DEFAULT_MODEL).strip()
    boundary = f"----atlas-{uuid.uuid4().hex}"
    body = _multipart(
        {"model": model, "response_format": "json"},
        "speech.wav",
        wav_bytes(pcm),
        boundary,
    )
    request = urllib.request.Request(
        NIM_URL,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:400]
        except OSError:
            pass
        raise RuntimeError(
            f"NVIDIA NIM rejected the request ({exc.code}): {detail or exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach NVIDIA NIM: {exc.reason}") from exc
    text = str(payload.get("text") or "").strip()
    if not text:
        raise ValueError("No speech detected.")
    return text


def transcribe(pcm: bytes, settings: dict) -> str:
    choice = provider(settings)
    if choice == "off":
        raise ValueError("Voice input is turned off in Settings.")
    if choice == "nvidia":
        return transcribe_nim(pcm, settings)
    text = transcribe_local(pcm)
    if not text:
        raise ValueError("No speech detected.")
    return text
