"""
GPU text-to-speech server for Google Colab.

Runs OmniVoice + the Egyptian (Masri) LoRA once, keeps it in GPU memory,
and answers clip requests from the floor plan agent over HTTP. The
notebook (omnivoice_tts_server.ipynb) starts this with uvicorn and puts a
Cloudflare tunnel in front of it.

Endpoints
    GET  /health       no auth. {"status", "model", "loaded": bool, "error": str|None}
    GET  /info         auth. {"speaker", "sample_rate", "device"}
    POST /synthesize   auth. JSON {"text": "..."}  ->  raw PCM16 mono bytes,
                       headers X-Sample-Rate and X-Speaker

Auth is a shared secret: "Authorization: Bearer <TTS_TOKEN>". The tunnel
URL is public, so the token is what keeps strangers from using your GPU.

Short phrases: OmniVoice plans each clip's length up front from the text.
For very short text ("حاضر.", "وكمان،") it deliberately plans much MORE time
than the words need (up to 2-3x), and the model fills the extra time with
stretched sounds or words that are not in the text. TTS_SHORT_TEXT_BOOST
says how much of that lengthening to keep: 1.0 = OmniVoice's default,
0.0 = none. POST /synthesize can override it per request ("short_boost").

Everything is configured with environment variables (the notebook sets
them): TTS_TOKEN (required), TTS_BASE_MODEL, TTS_ADAPTER, TTS_REF_AUDIO,
TTS_REF_TEXT, TTS_LANGUAGE, TTS_NUM_STEP, TTS_SPEED, TTS_SHORT_TEXT_BOOST.
"""

import hashlib
import hmac
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field

logger = logging.getLogger("tts-server")
logging.basicConfig(level=logging.INFO)

BASE_MODEL = os.getenv("TTS_BASE_MODEL", "k2-fsa/OmniVoice")
ADAPTER = os.getenv("TTS_ADAPTER", "taherelmatbouly/omnivoice-masri-100h-lora")
REF_AUDIO = os.getenv("TTS_REF_AUDIO", "")
REF_TEXT = os.getenv("TTS_REF_TEXT", "")
LANGUAGE = os.getenv("TTS_LANGUAGE", "").strip() or None
NUM_STEP = int(os.getenv("TTS_NUM_STEP", "32"))
SPEED = float(os.getenv("TTS_SPEED", "1.0"))
SHORT_TEXT_BOOST = min(1.0, max(0.0, float(os.getenv("TTS_SHORT_TEXT_BOOST", "0.5"))))
TOKEN = os.getenv("TTS_TOKEN", "")

if not TOKEN:
    raise RuntimeError("TTS_TOKEN is not set. The server refuses to start without a secret.")

_state: dict = {"model": None, "prompt": None, "speaker": None, "device": None, "error": None}

# One clip at a time on the GPU. FastAPI runs these sync endpoints in a
# thread pool, so without this lock two requests would run together.
_gpu_lock = threading.Lock()


def _speaker_id() -> str:
    """Names the voice AND how it is produced: any change gives different cached clips."""

    h = hashlib.sha256()

    h.update((ADAPTER or "base").encode())
    h.update((REF_TEXT or "").encode())
    h.update((LANGUAGE or "").encode())
    h.update(str(SPEED).encode())
    h.update(str(SHORT_TEXT_BOOST).encode())

    if REF_AUDIO and Path(REF_AUDIO).is_file():
        h.update(Path(REF_AUDIO).read_bytes())

    return f"omnivoice-masri-{h.hexdigest()[:8]}"


def _apply_adapter(model, adapter: str):

    try:
        from omnivoice.utils.lora import load_lora_adapter

        return load_lora_adapter(model, adapter, merge=True)

    except ImportError:
        from peft import PeftModel

        return PeftModel.from_pretrained(model, adapter).merge_and_unload()


def _load() -> None:

    from omnivoice import OmniVoice

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device.startswith("cuda") else torch.float32

    logger.info("Loading %s on %s (%s)", BASE_MODEL, device, dtype)

    model = OmniVoice.from_pretrained(BASE_MODEL, device_map=device, dtype=dtype)

    if ADAPTER:
        logger.info("Applying LoRA adapter %s", ADAPTER)
        model = _apply_adapter(model, ADAPTER)

    model.eval()

    prompt = None

    if REF_AUDIO:

        if not Path(REF_AUDIO).is_file():
            raise FileNotFoundError(f"TTS_REF_AUDIO not found: {REF_AUDIO}")

        prompt = model.create_voice_clone_prompt(
            ref_audio=REF_AUDIO, ref_text=REF_TEXT or None
        )

        logger.info("Reference voice ready: %s", REF_AUDIO)

    else:
        logger.warning("No TTS_REF_AUDIO: the voice will change from clip to clip.")

    _state.update(model=model, prompt=prompt, speaker=_speaker_id(), device=device)

    # One throwaway clip so the first real request is not slow.
    _generate("مرحبا")

    logger.info("Ready | speaker=%s | sample_rate=%s", _state["speaker"], model.sampling_rate)


def short_text_speed(estimator, ref_text, ref_tokens, text, keep) -> float:
    """
    The `speed` that takes back part of OmniVoice's extra time for short text.

    OmniVoice plans  est = estimate / speed  tokens for a clip. For text
    whose natural length is under about 2 s it inflates `estimate` (a
    power-curve boost). Returns 1.0 when nothing should change, otherwise
    a speed above 1.0:

        keep = 1.0 -> 1.0               (OmniVoice's own behaviour)
        keep = 0.0 -> boost removed     (planned length = natural length)
    """

    if estimator is None or keep >= 1.0 or not ref_text or not ref_tokens:
        return 1.0

    ref_weight = estimator.calculate_total_weight(ref_text)
    target_weight = estimator.calculate_total_weight(text)

    if ref_weight <= 0 or target_weight <= 0:
        return 1.0

    natural = target_weight / (ref_weight / ref_tokens)
    planned = estimator.estimate_duration(text, ref_text, ref_tokens)

    if natural <= 0 or planned <= natural:
        return 1.0

    return 1.0 + (planned / natural - 1.0) * (1.0 - keep)


def _boost_speed(text: str, keep: float) -> float:

    try:
        model = _state["model"]
        prompt = _state["prompt"]

        if prompt is not None:
            ref_text, ref_tokens = prompt.ref_text, int(prompt.ref_audio_tokens.size(-1))
        else:
            # OmniVoice's own fallback when there is no reference clip
            ref_text, ref_tokens = "Nice to meet you.", 25

        return short_text_speed(
            getattr(model, "duration_estimator", None), ref_text, ref_tokens, text, keep
        )

    except Exception:
        logger.exception("Could not work out the short-text speed; using OmniVoice's default")
        return 1.0


def _generate(text: str, short_boost: float | None = None) -> tuple[bytes, int]:

    model = _state["model"]

    kwargs = {"text": text, "num_step": NUM_STEP}

    if _state["prompt"] is not None:
        kwargs["voice_clone_prompt"] = _state["prompt"]

    if LANGUAGE:
        kwargs["language"] = LANGUAGE

    keep = SHORT_TEXT_BOOST if short_boost is None else short_boost
    speed = SPEED * _boost_speed(text, keep)

    if abs(speed - 1.0) > 1e-3:
        kwargs["speed"] = speed

    with _gpu_lock, torch.inference_mode():
        audios = model.generate(**kwargs)

    wave = np.asarray(audios[0], dtype=np.float32).reshape(-1)

    pcm16 = (np.clip(wave, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

    return pcm16, int(model.sampling_rate)


@asynccontextmanager
async def lifespan(_app: FastAPI):

    # Load in a background thread: /health answers "not ready" meanwhile.
    threading.Thread(target=_load_safely, daemon=True).start()

    yield


def _load_safely() -> None:

    try:
        _load()
    except Exception as exc:
        logger.exception("Model failed to load")
        _state["error"] = f"{type(exc).__name__}: {exc}"


app = FastAPI(title="OmniVoice TTS server", lifespan=lifespan)


def _check_auth(authorization: str | None) -> None:

    expected = f"Bearer {TOKEN}"

    if not authorization or not hmac.compare_digest(authorization, expected):
        raise HTTPException(401, "Invalid or missing token.")


def _require_model() -> None:
    """503 while loading; a clear 500 with the real reason if loading failed."""

    if _state["model"] is not None:
        return

    if _state["error"]:
        raise HTTPException(
            500,
            f"The model failed to load on this server: {_state['error']} "
            "(see omnivoice_server.log in Colab).",
        )

    raise HTTPException(503, "Model is still loading.")


class SynthRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)

    # How much of OmniVoice's short-text lengthening to keep, 0.0 to 1.0.
    # Leave it out to use the server's TTS_SHORT_TEXT_BOOST.
    short_boost: float | None = Field(default=None, ge=0.0, le=1.0)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "OmniVoice-Masri-LoRA",
        "loaded": _state["model"] is not None,
        "error": _state["error"],
    }


@app.get("/info")
def info(authorization: str | None = Header(default=None)):

    _check_auth(authorization)

    _require_model()

    return {
        "speaker": _state["speaker"],
        "sample_rate": int(_state["model"].sampling_rate),
        "device": _state["device"],
        "short_text_boost": SHORT_TEXT_BOOST,
    }


@app.post("/synthesize")
def synthesize(req: SynthRequest, authorization: str | None = Header(default=None)):

    _check_auth(authorization)

    _require_model()

    text = req.text.strip()

    if not text:
        raise HTTPException(422, "Text is empty.")

    pcm16, sample_rate = _generate(text, req.short_boost)

    return Response(
        content=pcm16,
        media_type="application/octet-stream",
        headers={"X-Sample-Rate": str(sample_rate), "X-Speaker": _state["speaker"]},
    )
