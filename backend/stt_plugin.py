"""
Speech-to-text for voice mode: Cohere's Arabic transcription model.

Used by backend/websocket/handler.py as:

    stt = CohereArabicSTT()
    text = await stt.transcribe(audio_bytes=pcm16_bytes, sample_rate=16000)

The handler hands over one finished utterance (PCM16 mono, 16 kHz, cut
by the VAD). Cohere's API takes an audio file, so the PCM is wrapped in
an in-memory WAV and uploaded. The call is blocking, so it runs in a
worker thread to keep the WebSocket loop responsive.

Needs COHERE_API_KEY (see backend/config.py).
"""

import asyncio
import io
import logging
import wave

from backend import config

logger = logging.getLogger("stt")

# Anything shorter than this is a click or a cough, not an answer.
MIN_UTTERANCE_SECONDS = 0.25

_client = None


def _get_client():
    """One shared Cohere client for every connection."""

    global _client

    if _client is None:

        if not config.COHERE_API_KEY:
            raise RuntimeError(
                "COHERE_API_KEY is not set. Add it to the .env file to use voice mode."
            )

        import cohere

        _client = cohere.ClientV2(api_key=config.COHERE_API_KEY)

    return _client


def _pcm16_to_wav(audio_bytes: bytes, sample_rate: int) -> bytes:

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio_bytes)

    return buffer.getvalue()


class CohereArabicSTT:

    def __init__(
        self,
        model: str | None = None,
        language: str | None = None,
    ):
        self.model = model or config.COHERE_STT_MODEL
        self.language = language or config.COHERE_STT_LANGUAGE

    def _transcribe_blocking(self, wav_bytes: bytes) -> str:

        response = _get_client().audio.transcriptions.create(
            model=self.model,
            language=self.language,
            file=("utterance.wav", wav_bytes, "audio/wav"),
        )

        return (response.text or "").strip()

    async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        """PCM16 mono audio in, transcript out ("" if nothing was heard)."""

        if not audio_bytes:
            return ""

        seconds = len(audio_bytes) / (sample_rate * 2)

        if seconds < MIN_UTTERANCE_SECONDS:
            logger.info("[STT] Skipping a %.2fs clip (too short)", seconds)
            return ""

        wav_bytes = _pcm16_to_wav(audio_bytes, sample_rate)

        logger.info("[STT] Transcribing %.1fs of audio | model=%s", seconds, self.model)

        return await asyncio.to_thread(self._transcribe_blocking, wav_bytes)
