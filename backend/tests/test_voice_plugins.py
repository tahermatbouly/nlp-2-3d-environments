"""
Offline tests for the STT/TTS plugins. No network, no model downloads:
Cohere and OmniVoice are replaced by small fakes, so these check the
glue (WAV wrapping, PCM conversion, one-at-a-time generation, cache id).

Run from the repo root:  python -m pytest backend/tests/test_voice_plugins.py
"""

import asyncio
import io
import os
import types
import wave

import numpy as np

os.environ.setdefault("GROQ_API_KEY", "test")
os.environ["COHERE_API_KEY"] = "test-key"

from backend import config, stt_plugin, tts_plugin  # noqa: E402


# ---------------- STT ----------------

class _FakeTranscriptions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return types.SimpleNamespace(text="  عايز شقة ٣ أوض  ")


def _fake_cohere_client():
    transcriptions = _FakeTranscriptions()
    client = types.SimpleNamespace(audio=types.SimpleNamespace(transcriptions=transcriptions))
    return client, transcriptions


def test_stt_sends_a_valid_wav_and_trims_the_text(monkeypatch):
    client, transcriptions = _fake_cohere_client()
    monkeypatch.setattr(stt_plugin, "_client", client)

    pcm = (np.zeros(16000, dtype="<i2")).tobytes()  # 1 s of silence at 16 kHz
    text = asyncio.run(stt_plugin.CohereArabicSTT().transcribe(pcm, 16000))

    assert text == "عايز شقة ٣ أوض"

    call = transcriptions.calls[0]
    assert call["model"] == config.COHERE_STT_MODEL
    assert call["language"] == "ar"

    name, wav_bytes, content_type = call["file"]
    assert content_type == "audio/wav"

    with wave.open(io.BytesIO(wav_bytes)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        assert w.getnframes() == 16000


def test_stt_skips_empty_and_tiny_clips(monkeypatch):
    client, transcriptions = _fake_cohere_client()
    monkeypatch.setattr(stt_plugin, "_client", client)

    stt = stt_plugin.CohereArabicSTT()

    assert asyncio.run(stt.transcribe(b"", 16000)) == ""
    assert asyncio.run(stt.transcribe(b"\x00\x00" * 100, 16000)) == ""
    assert transcriptions.calls == []


# ---------------- TTS ----------------

class _FakeOmniVoice:
    sampling_rate = 24000
    running = 0
    max_running = 0

    def generate(self, **kwargs):
        import time

        type(self).running += 1
        type(self).max_running = max(type(self).max_running, type(self).running)
        time.sleep(0.05)
        type(self).running -= 1
        self.last_kwargs = kwargs
        return [np.array([0.0, 0.5, -0.5, 2.0], dtype=np.float32)]  # 2.0 must clip


def test_tts_returns_pcm16_and_rate(monkeypatch):
    fake = _FakeOmniVoice()
    monkeypatch.setattr(tts_plugin, "_model", fake)
    monkeypatch.setattr(tts_plugin, "_clone_prompt", "PROMPT")

    pcm, rate = asyncio.run(tts_plugin.OmniVoiceTTS().synthesize("أهلاً"))

    assert rate == 24000
    samples = np.frombuffer(pcm, dtype="<i2")
    assert list(samples) == [0, 16383, -16383, 32767]
    assert fake.last_kwargs["voice_clone_prompt"] == "PROMPT"
    assert fake.last_kwargs["num_step"] == config.TTS_NUM_STEP


def test_tts_empty_text_returns_nothing(monkeypatch):
    monkeypatch.setattr(tts_plugin, "_model", _FakeOmniVoice())
    assert asyncio.run(tts_plugin.OmniVoiceTTS().synthesize("   ")) == (b"", 0)


def test_tts_never_generates_two_clips_at_once(monkeypatch):
    fake = _FakeOmniVoice()
    _FakeOmniVoice.max_running = 0
    monkeypatch.setattr(tts_plugin, "_model", fake)

    async def run():
        tts = tts_plugin.OmniVoiceTTS()
        await asyncio.gather(*[tts.synthesize(f"جملة {i}") for i in range(4)])

    asyncio.run(run())

    assert _FakeOmniVoice.max_running == 1


def test_speaker_id_changes_with_the_adapter(monkeypatch):
    a = tts_plugin._speaker_id()
    monkeypatch.setattr(config, "TTS_ADAPTER", "someone/else")
    b = tts_plugin._speaker_id()

    assert a != b
    assert "/" not in a and a.startswith("omnivoice-masri-")
