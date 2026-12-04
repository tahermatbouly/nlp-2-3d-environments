"""
Central settings for the backend.

Put this file at  Backend/config.py

Values come from environment variables. For local work, put them in a
`.env` file in the project root (next to the `Backend/` folder), for
example:

    GROQ_API_KEY=gsk_...

Install the optional loader with:  pip install python-dotenv
Never commit the .env file.
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    # python-dotenv is optional: real environment variables still work.
    pass


BASE_DIR = Path(__file__).resolve().parent


def _require(name: str) -> str:
    """A setting the app cannot run without. Fails early and clearly."""

    value = os.getenv(name, "").strip()

    if not value:
        raise RuntimeError(
            f"Missing required setting {name}. Set it as an environment "
            "variable or add it to the .env file in the project root."
        )

    return value


# ============================================================
# LLM (Groq)
# ============================================================

GROQ_API_KEY = _require("GROQ_API_KEY")

# Model used for extraction and reply classification.
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


# ============================================================
# Agent
# ============================================================

# Requirements questions, messages and validation rules.
QUESTIONS_PATH = Path(
    os.getenv("QUESTIONS_PATH", BASE_DIR / "agent" / "requirements_questions.json")
)

# "ar_eg" (Egyptian Arabic) or "en".
DEFAULT_LANGUAGE = os.getenv("DEFAULT_LANGUAGE", "ar_eg")


# ============================================================
# Storage
# ============================================================

CHAT_DB_PATH = Path(os.getenv("CHAT_DB_PATH", BASE_DIR / "data" / "chat.db"))
CHAT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# Speech (voice mode)
# ============================================================
# Voice mode is optional: the text chat runs without any of this.

# --- STT: Cohere (hosted API, needs COHERE_API_KEY) ---------

COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")
COHERE_STT_MODEL = os.getenv("COHERE_STT_MODEL", "cohere-transcribe-arabic-07-2026")

# ISO-639-1 code of the spoken language, sent to Cohere with each clip.
COHERE_STT_LANGUAGE = os.getenv("COHERE_STT_LANGUAGE", "ar")

# --- TTS: OmniVoice + the Egyptian (Masri) LoRA, runs locally ---

# Base model and the fine-tuned adapter. The adapter is downloaded
# from Hugging Face on first use (about 108 MB) and cached.
TTS_BASE_MODEL = os.getenv("TTS_BASE_MODEL", "k2-fsa/OmniVoice")
TTS_ADAPTER = os.getenv("TTS_ADAPTER", "taherelmatbouly/omnivoice-masri-100h-lora")

# --- TTS on a remote GPU (Google Colab through a Cloudflare tunnel) ---
# When TTS_REMOTE_URL is set, this machine does NOT load OmniVoice at all:
# every clip is requested from colab/omnivoice_tts_server.ipynb, which
# holds the model, the adapter and the reference voice. The settings
# below (TTS_ADAPTER, TTS_REF_*, TTS_NUM_STEP, ...) are then configured
# in the notebook instead.
TTS_REMOTE_URL = os.getenv("TTS_REMOTE_URL", "").strip().rstrip("/")
TTS_REMOTE_TOKEN = os.getenv("TTS_REMOTE_TOKEN", "").strip()
TTS_REMOTE_TIMEOUT = float(os.getenv("TTS_REMOTE_TIMEOUT", "60"))

# Clean the text before it is spoken: numbers become Egyptian words,
# vowel marks / brackets / quotes / colons are dropped (see backend/tts_text.py).
# Only the spoken text changes; the chat on screen does not.
TTS_TEXT_PREP = os.getenv("TTS_TEXT_PREP", "1") == "1"

# One fixed reference voice keeps every clip (and the on-disk cache)
# sounding like the same speaker. Use a clean 3-10 second Egyptian
# Arabic clip and its exact transcript. Without a reference the model
# picks a random voice for each clip.
TTS_REF_AUDIO = os.getenv("TTS_REF_AUDIO", "")
TTS_REF_TEXT = os.getenv("TTS_REF_TEXT", "")

# "auto" = cuda if available, otherwise cpu. Or set "cpu" / "cuda:0".
TTS_DEVICE = os.getenv("TTS_DEVICE", "auto")

# Diffusion steps per clip: the main speed/quality knob. 32 is the
# OmniVoice default; 16 is about twice as fast and is the safer
# starting point on CPU.
TTS_NUM_STEP = int(os.getenv("TTS_NUM_STEP", "16"))

# Speaking speed (1.0 = normal) and an optional language hint, for
# example "arz" for Egyptian Arabic. Empty = language-agnostic.
TTS_SPEED = float(os.getenv("TTS_SPEED", "1.0"))
TTS_LANGUAGE = os.getenv("TTS_LANGUAGE", "").strip() or None

# Load the TTS model in the background when the server starts, so the
# first voice session does not wait for it.
TTS_PRELOAD = os.getenv("TTS_PRELOAD", "1") == "1"

# Pre-generate every fixed question/message clip once, in the
# background, and keep them on disk. Strongly recommended on CPU.
TTS_WARM_CACHE = os.getenv("TTS_WARM_CACHE", "1") == "1"
