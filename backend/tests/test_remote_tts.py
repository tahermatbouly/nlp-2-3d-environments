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
from backend.tts_text import CACHE_TAG  # noqa: E402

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

    # the voice id comes from the server; ".." + tag marks clips made from cleaned text
    assert tts.speaker == tts_server._state["speaker"] + "-" + CACHE_TAG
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

    assert tts.speaker == "omnivoice-remote-unknown-" + CACHE_TAG
    assert tts_plugin._remote_speaker is None

    with pytest.raises(RuntimeError, match="Cannot reach the TTS server"):
        asyncio.run(tts.synthesize("مرحبا"))


def test_server_reports_a_failed_load_instead_of_saying_still_loading(monkeypatch):
    from fastapi.testclient import TestClient

    headers = {"Authorization": f"Bearer {tts_server.TOKEN}"}
    client = TestClient(tts_server.app)  # no "with": the lifespan (model load) is not started

    monkeypatch.setitem(tts_server._state, "model", None)

    monkeypatch.setitem(tts_server._state, "error", None)
    r = client.post("/synthesize", json={"text": "مرحبا"}, headers=headers)
    assert r.status_code == 503 and "still loading" in r.json()["detail"]

    monkeypatch.setitem(tts_server._state, "error", "OSError: adapter repo not found")
    r = client.post("/synthesize", json={"text": "مرحبا"}, headers=headers)
    assert r.status_code == 500
    assert "adapter repo not found" in r.json()["detail"]
    assert "failed to load" in r.json()["detail"]


def test_the_server_receives_the_cleaned_text(remote):
    asyncio.run(tts_plugin.OmniVoiceTTS().synthesize("الميزانية: 2500000 جنيه."))

    assert tts_server._state["model"].last_kwargs["text"] == "الميزانية، مليونين وخمسمية ألف جنيه."


def test_text_cleaning_can_be_switched_off(remote, monkeypatch):
    monkeypatch.setattr(config, "TTS_TEXT_PREP", False)

    tts = tts_plugin.OmniVoiceTTS()

    assert tts.speaker == tts_server._state["speaker"], "no tag when nothing is cleaned"

    asyncio.run(tts.synthesize("المساحة: 120 متر"))

    assert tts_server._state["model"].last_kwargs["text"] == "المساحة: 120 متر"


# ---------------- short-text length control ----------------


class _Estimator:
    """OmniVoice's RuleDurationEstimator formula, with a weight of 1 per character."""

    def calculate_total_weight(self, text):
        return float(len(text))

    def estimate_duration(self, target_text, ref_text, ref_duration, low_threshold=50, boost_strength=3):
        est = self.calculate_total_weight(target_text) / (
            self.calculate_total_weight(ref_text) / ref_duration
        )
        if est < low_threshold:
            return low_threshold * (est / low_threshold) ** (1.0 / boost_strength)
        return est


REF = "x" * 40          # 40 characters spoken in 125 tokens (5 s at 25 tokens/s)
REF_TOKENS = 125


def test_short_text_speed_takes_back_the_extra_time():
    est = _Estimator()
    short = "حاضر."          # about 0.6 s of speech, which OmniVoice plans at about 1.4 s

    natural = len(short) / (len(REF) / REF_TOKENS)
    planned = est.estimate_duration(short, REF, REF_TOKENS)

    assert planned > natural * 2, "the boost this fix is about"

    default = tts_server.short_text_speed(est, REF, REF_TOKENS, short, keep=1.0)
    none = tts_server.short_text_speed(est, REF, REF_TOKENS, short, keep=0.0)
    half = tts_server.short_text_speed(est, REF, REF_TOKENS, short, keep=0.5)

    assert default == 1.0
    assert planned / none == pytest.approx(natural), "keep=0 plans exactly the natural length"
    assert 1.0 < half < none


def test_long_text_and_missing_reference_are_never_touched():
    est = _Estimator()

    assert tts_server.short_text_speed(est, REF, REF_TOKENS, "ك" * 200, keep=0.0) == 1.0
    assert tts_server.short_text_speed(est, "", REF_TOKENS, "حاضر.", keep=0.0) == 1.0
    assert tts_server.short_text_speed(None, REF, REF_TOKENS, "حاضر.", keep=0.0) == 1.0


def _model_with_estimator(monkeypatch):
    model = _FakeModel()
    model.duration_estimator = _Estimator()

    prompt = types.SimpleNamespace(
        ref_text=REF, ref_audio_tokens=types.SimpleNamespace(size=lambda dim: REF_TOKENS)
    )

    monkeypatch.setitem(tts_server._state, "model", model)
    monkeypatch.setitem(tts_server._state, "prompt", prompt)

    return model


def test_generate_passes_the_speed_only_when_needed(monkeypatch):
    model = _model_with_estimator(monkeypatch)

    tts_server._generate("حاضر.", short_boost=0.0)
    assert model.last_kwargs["speed"] > 1.5

    tts_server._generate("حاضر.", short_boost=1.0)
    assert "speed" not in model.last_kwargs, "keep=1.0 is OmniVoice's default: send nothing"

    tts_server._generate("ك" * 200, short_boost=0.0)
    assert "speed" not in model.last_kwargs, "long text is never touched"


def test_the_server_default_applies_when_a_request_sends_nothing(monkeypatch):
    model = _model_with_estimator(monkeypatch)

    monkeypatch.setattr(tts_server, "SHORT_TEXT_BOOST", 0.0)
    tts_server._generate("حاضر.")
    assert model.last_kwargs["speed"] > 1.5

    monkeypatch.setattr(tts_server, "SHORT_TEXT_BOOST", 1.0)
    tts_server._generate("حاضر.")
    assert "speed" not in model.last_kwargs


def test_a_broken_estimate_falls_back_to_omnivoice_default(monkeypatch):
    model = _model_with_estimator(monkeypatch)
    monkeypatch.setitem(tts_server._state, "prompt", "PROMPT")   # no .ref_text: the estimate fails

    pcm, rate = tts_server._generate("حاضر.", short_boost=0.0)

    assert rate == 24000 and pcm, "synthesis must still work"
    assert "speed" not in model.last_kwargs


def test_short_boost_is_validated_and_reaches_the_model(monkeypatch):
    from fastapi.testclient import TestClient

    model = _model_with_estimator(monkeypatch)
    client = TestClient(tts_server.app)
    headers = {"Authorization": f"Bearer {tts_server.TOKEN}"}

    assert client.post("/synthesize", json={"text": "حاضر.", "short_boost": 1.5}, headers=headers).status_code == 422

    ok = client.post("/synthesize", json={"text": "حاضر.", "short_boost": 0.0}, headers=headers)

    assert ok.status_code == 200
    assert model.last_kwargs["speed"] > 1.5


def test_a_different_short_boost_means_a_different_cache_name(monkeypatch):
    before = tts_server._speaker_id()
    monkeypatch.setattr(tts_server, "SHORT_TEXT_BOOST", 0.123)

    assert tts_server._speaker_id() != before
