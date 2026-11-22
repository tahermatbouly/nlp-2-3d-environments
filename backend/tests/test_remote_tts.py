"""
End-to-end test of remote TTS: the REAL colab/tts_server.py runs on a
local port and the REAL backend/tts_plugin.py talks to it over HTTP.
Only the model is fake (no GPU, no downloads), so this checks auth,
the wire format, the voice id and the error messages.

Run from the repo root:  python -m pytest backend/tests/test_remote_tts.py
"""

import asyncio
import importlib.util
import json
import os
import socket
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

TOKEN = "test-secret-token"

os.environ.setdefault("GROQ_API_KEY", "test")
os.environ["TTS_TOKEN"] = TOKEN

# ---- stand-in for omnivoice (torch is handled in conftest.py) ----


class _FakeModel:
    sampling_rate = 24000

    def eval(self):
        return self

    def create_voice_clone_prompt(self, ref_audio, ref_text=None):
        return "PROMPT"

    def generate(self, **kwargs):
        self.last_kwargs = kwargs
        return [np.array([0.0, 0.5, -0.5, 2.0], dtype=np.float32)]


class _FakeOmniVoice:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return _FakeModel()


_omnivoice = types.ModuleType("omnivoice")
_omnivoice.OmniVoice = _FakeOmniVoice
_utils = types.ModuleType("omnivoice.utils")
_lora = types.ModuleType("omnivoice.utils.lora")
_lora.load_lora_adapter = lambda model, adapter, merge=True: model
sys.modules.update(
    {"omnivoice": _omnivoice, "omnivoice.utils": _utils, "omnivoice.utils.lora": _lora}
)

from backend import config, tts_plugin  # noqa: E402

_SERVER_FILE = Path(__file__).resolve().parents[2] / "colab" / "tts_server.py"
_spec = importlib.util.spec_from_file_location("tts_server_under_test", _SERVER_FILE)
tts_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tts_server)


@pytest.fixture(scope="module")
def server_url():
    import uvicorn

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    server = uvicorn.Server(
        uvicorn.Config(tts_server.app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}"

    for _ in range(100):  # wait for the fake model to "load"
        try:
            with urllib.request.urlopen(url + "/health", timeout=1) as r:
                if json.loads(r.read())["loaded"]:
                    break
        except Exception:
            pass
        time.sleep(0.1)
    else:
        pytest.fail("test server never became ready")

    yield url

    server.should_exit = True
    thread.join(timeout=5)


@pytest.fixture
def remote(monkeypatch, server_url):
    monkeypatch.setattr(config, "TTS_REMOTE_URL", server_url)
    monkeypatch.setattr(config, "TTS_REMOTE_TOKEN", TOKEN)
    monkeypatch.setattr(tts_plugin, "_remote_speaker", None)


def test_server_rejects_missing_and_wrong_tokens(server_url):
    for headers in ({}, {"Authorization": "Bearer nope"}):
        request = urllib.request.Request(server_url + "/info", headers=headers)
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(request)
        assert exc.value.code == 401


def test_health_needs_no_token(server_url):
    with urllib.request.urlopen(server_url + "/health") as r:
        health = json.loads(r.read())
    assert health["loaded"] is True and health["error"] is None


def test_plugin_gets_audio_and_voice_id_from_the_server(remote):
    tts = tts_plugin.OmniVoiceTTS()

    assert tts.speaker == tts_server._state["speaker"]
    assert tts.speaker.startswith("omnivoice-masri-")

    pcm, rate = asyncio.run(tts.synthesize("أهلاً بيك"))

    assert rate == 24000
    assert list(np.frombuffer(pcm, dtype="<i2")) == [0, 16383, -16383, 32767]


def test_empty_text_never_hits_the_network(remote):
    assert asyncio.run(tts_plugin.OmniVoiceTTS().synthesize("  ")) == (b"", 0)


def test_wrong_token_gives_a_clear_error(remote, monkeypatch):
    monkeypatch.setattr(config, "TTS_REMOTE_TOKEN", "wrong")

    with pytest.raises(RuntimeError, match="wrong TTS_REMOTE_TOKEN"):
        asyncio.run(tts_plugin.OmniVoiceTTS().synthesize("مرحبا"))


def test_unreachable_server_is_reported_and_never_cached_as_a_voice(monkeypatch):
    monkeypatch.setattr(config, "TTS_REMOTE_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(config, "TTS_REMOTE_TOKEN", TOKEN)
    monkeypatch.setattr(tts_plugin, "_remote_speaker", None)

    tts = tts_plugin.OmniVoiceTTS()

    assert tts.speaker == "omnivoice-remote-unknown"
    assert tts_plugin._remote_speaker is None

    with pytest.raises(RuntimeError, match="Cannot reach the TTS server"):
        asyncio.run(tts.synthesize("مرحبا"))
