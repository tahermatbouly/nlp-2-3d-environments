"""
Text-to-speech for voice mode: OmniVoice (k2-fsa) + the Egyptian Arabic
LoRA adapter taherelmatbouly/omnivoice-masri-100h-lora.

Used by backend/websocket/handler.py as:

    tts = OmniVoiceTTS()
    pcm16_bytes, sample_rate = await tts.synthesize("أهلاً بيك")
    tts.speaker      # part of the on-disk cache file name

How it works
------------
- The model is heavy, so ONE copy is loaded lazily and shared by every
  connection (the handler creates a new OmniVoiceTTS per connection).
- The adapter is applied with OmniVoice's own loader and MERGED into the
  base weights once, so generation is the normal OmniVoice.generate().
- generate() is not safe to run twice at once on one model, so every
  call goes through a single worker thread. Calls queue up; the event
  loop (and the WebSocket) never blocks.
- The reference voice is encoded once and reused for every clip.

Two modes
---------
- LOCAL (default): the model runs inside this server (needs
  `pip install omnivoice peft`).
- REMOTE: set TTS_REMOTE_URL / TTS_REMOTE_TOKEN and this server loads
  nothing. Each clip is requested over HTTPS from the GPU server in
  colab/omnivoice_tts_server.ipynb (exposed through a Cloudflare
  tunnel). The voice, adapter and speed are then set in the notebook.

Settings live in backend/config.py (TTS_*).
"""

import asyncio
import hashlib
import json
import logging
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from backend import config
from backend.tts_text import CACHE_TAG, prepare_for_tts

logger = logging.getLogger("tts")

_model = None
_clone_prompt = None
_load_lock = threading.Lock()

# max_workers=1 is the whole point: one generation at a time.
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="omnivoice")


# ============================================================
# Loading
# ============================================================

def _pick_device() -> str:

    if config.TTS_DEVICE != "auto":
        return config.TTS_DEVICE

    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _apply_adapter(model, adapter: str):
    """Attach the LoRA and merge it into the base weights."""

    try:
        from omnivoice.utils.lora import load_lora_adapter

        return load_lora_adapter(model, adapter, merge=True)

    except ImportError:
        # Older omnivoice release without the helper: same steps by hand.
        from peft import PeftModel

        return PeftModel.from_pretrained(model, adapter).merge_and_unload()


def _load() -> None:
    """Load the model once. Safe to call from any thread, any number of times."""

    global _model, _clone_prompt

    if _model is not None:
        return

    with _load_lock:

        if _model is not None:
            return

        import torch
        from omnivoice import OmniVoice

        device = _pick_device()

        # float16 only makes sense on a GPU; CPU needs float32.
        dtype = torch.float16 if device.startswith("cuda") else torch.float32

        logger.info("[TTS] Loading %s on %s (%s)", config.TTS_BASE_MODEL, device, dtype)

        model = OmniVoice.from_pretrained(
            config.TTS_BASE_MODEL, device_map=device, dtype=dtype
        )

        if config.TTS_ADAPTER:
            logger.info("[TTS] Applying LoRA adapter %s", config.TTS_ADAPTER)
            model = _apply_adapter(model, config.TTS_ADAPTER)

        model.eval()

        if config.TTS_REF_AUDIO:

            if not Path(config.TTS_REF_AUDIO).is_file():
                raise FileNotFoundError(
                    f"TTS_REF_AUDIO not found: {config.TTS_REF_AUDIO}"
                )

            if not config.TTS_REF_TEXT:
                logger.warning(
                    "[TTS] TTS_REF_TEXT is empty: OmniVoice will download Whisper "
                    "to transcribe the reference clip. Set TTS_REF_TEXT to avoid that."
                )

            _clone_prompt = model.create_voice_clone_prompt(
                ref_audio=config.TTS_REF_AUDIO,
                ref_text=config.TTS_REF_TEXT or None,
            )

            logger.info("[TTS] Reference voice ready: %s", config.TTS_REF_AUDIO)

        else:
            logger.warning(
                "[TTS] No TTS_REF_AUDIO set: the voice will change from clip to clip."
            )

        _model = model

        logger.info("[TTS] Ready | sample_rate=%s", model.sampling_rate)


# ============================================================
# Generation (runs in the worker thread)
# ============================================================

def _generate_blocking(text: str) -> tuple[bytes, int]:

    import torch

    _load()

    kwargs = {"text": text, "num_step": config.TTS_NUM_STEP}

    if _clone_prompt is not None:
        kwargs["voice_clone_prompt"] = _clone_prompt

    if config.TTS_LANGUAGE:
        kwargs["language"] = config.TTS_LANGUAGE

    if config.TTS_SPEED != 1.0:
        kwargs["speed"] = config.TTS_SPEED

    with torch.inference_mode():
        audios = _model.generate(**kwargs)

    wave_f32 = np.asarray(audios[0], dtype=np.float32).reshape(-1)

    pcm16 = (np.clip(wave_f32, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

    return pcm16, int(_model.sampling_rate)


# ============================================================
# Public interface
# ============================================================

def _remote_enabled() -> bool:

    return bool(config.TTS_REMOTE_URL)


# ============================================================
# Remote GPU server (Colab through a Cloudflare tunnel)
# ============================================================

_remote_speaker: str | None = None


def _remote_call(path: str, payload: dict | None = None, timeout: float | None = None):
    """
    One HTTPS call to the GPU server. Returns (body_bytes, headers).
    Plain urllib on purpose: no extra dependency. Blocking, so it is
    always called from a worker thread.
    """

    if not config.TTS_REMOTE_TOKEN:
        raise RuntimeError("TTS_REMOTE_URL is set but TTS_REMOTE_TOKEN is empty.")

    request = urllib.request.Request(
        config.TTS_REMOTE_URL + path,
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        method="POST" if payload is not None else "GET",
        headers={
            "Authorization": f"Bearer {config.TTS_REMOTE_TOKEN}",
            "Content-Type": "application/json",
            # Cloudflare can reject urllib's default User-Agent.
            "User-Agent": "floorplan-agent/1.0",
        },
    )

    try:
        with urllib.request.urlopen(
            request, timeout=timeout or config.TTS_REMOTE_TIMEOUT
        ) as response:
            return response.read(), response.headers

    except urllib.error.HTTPError as exc:

        detail = exc.read()[:200].decode("utf-8", "replace")

        if exc.code in (401, 403):
            hint = "wrong TTS_REMOTE_TOKEN"
        elif exc.code in (502, 503, 504, 530):
            hint = "the Colab server is down, still loading, or the tunnel URL changed"
        else:
            hint = "unexpected response"

        raise RuntimeError(f"TTS server returned {exc.code} ({hint}): {detail}") from exc

    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach the TTS server at {config.TTS_REMOTE_URL}: {exc.reason}"
        ) from exc


def _remote_synthesize_blocking(text: str) -> tuple[bytes, int]:

    body, headers = _remote_call("/synthesize", {"text": text})

    return body, int(headers.get("X-Sample-Rate", "24000"))


def _remote_speaker_id() -> str:
    """
    The voice identity lives on the GPU server, so ask it. Cached once it
    answers, so cache file names stay stable across Colab sessions (the
    tunnel URL changes every time, the voice does not).
    """

    global _remote_speaker

    if _remote_speaker is not None:
        return _remote_speaker

    try:
        body, _ = _remote_call("/info", timeout=8)
        info = json.loads(body)
        _remote_speaker = str(info["speaker"])

        logger.info(
            "[TTS] Remote server ready | speaker=%s | device=%s",
            _remote_speaker,
            info.get("device"),
        )

        return _remote_speaker

    except Exception as exc:
        logger.warning("[TTS] Remote server not reachable yet: %s", exc)

        # Deliberately NOT cached, and a different name, so clips made while
        # the server is unreachable can never be mixed into the real voice's cache.
        return "omnivoice-remote-unknown"


async def preload() -> None:
    """Get ready in the background (called at server start)."""

    loop = asyncio.get_running_loop()

    try:
        if _remote_enabled():
            await loop.run_in_executor(None, _remote_speaker_id)
        else:
            await loop.run_in_executor(_executor, _load)

    except Exception:
        logger.exception("[TTS] Preload failed (it will be retried on first use)")


def _speaker_id() -> str:
    """
    Goes into every cached clip's file name. It changes whenever the
    adapter, reference voice, language or speed changes, so old audio
    is never replayed in the wrong voice.
    """

    h = hashlib.sha256()

    h.update((config.TTS_ADAPTER or "base").encode())
    h.update((config.TTS_REF_TEXT or "").encode())
    h.update((config.TTS_LANGUAGE or "").encode())
    h.update(str(config.TTS_SPEED).encode())

    if config.TTS_REF_AUDIO and Path(config.TTS_REF_AUDIO).is_file():
        h.update(Path(config.TTS_REF_AUDIO).read_bytes())

    return f"omnivoice-masri-{h.hexdigest()[:8]}"


def _with_text_tag(speaker: str) -> str:
    """Clips made from cleaned text must never be mixed with clips from raw text."""

    return f"{speaker}-{CACHE_TAG}" if config.TTS_TEXT_PREP else speaker


class OmniVoiceTTS:

    def __init__(self):
        base = _remote_speaker_id() if _remote_enabled() else _speaker_id()
        self.speaker = _with_text_tag(base)

    async def synthesize(self, text: str) -> tuple[bytes, int]:
        """Text in, (PCM16 mono bytes, sample_rate) out. ("", 0) for empty text."""

        text = (text or "").strip()

        if not text:
            return b"", 0

        spoken = prepare_for_tts(text) if config.TTS_TEXT_PREP else text

        if spoken != text:
            logger.info("[TTS] Text prepared: %r -> %r", text[:90], spoken[:90])

        loop = asyncio.get_running_loop()

        if _remote_enabled():
            return await loop.run_in_executor(None, _remote_synthesize_blocking, spoken)

        return await loop.run_in_executor(_executor, _generate_blocking, spoken)
