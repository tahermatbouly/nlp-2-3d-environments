"""
End-to-end check of the whole backend: TEXT chat and VOICE mode.

What is REAL: backend/main.py, the FastAPI routes, the voice WebSocket
handler, the LangGraph agent and its state machine, the SQLite store,
stt_plugin.py, tts_plugin.py (in remote mode) and colab/tts_server.py.

What is FAKED (so no GPU, torch, network or API keys are needed):
the OmniVoice model, Cohere's API, the Groq LLM call, and the voice
activity detector / resampler (swapped for tiny numpy versions that
only need loud-vs-quiet audio).

Run from the repo root:  python -m pytest backend/tests/test_voice_e2e.py -s
"""

import importlib.util
import json
import os
import socket
import sys
import tempfile
import threading
import time
import types
import urllib.request
from unittest import mock
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "e2e-token"

# ---------------- environment (before any backend import) ----------------

_tmp = tempfile.mkdtemp()
os.environ.update(
    GROQ_API_KEY="test",
    COHERE_API_KEY="test",
    CHAT_DB_PATH=str(Path(_tmp) / "chat.db"),
    TTS_TOKEN=TOKEN,
    TTS_PRELOAD="1",
)

# ---------------- fakes (only active while this file's tests run) ----------------

class FakeVAD:
    """Loud frames = speech. Ends after ~0.4 s of quiet. Same interface as the Silero wrapper."""

    def __init__(self, **kwargs):
        self.reset()

    def reset(self):
        self.active, self.quiet = False, 0

    def process(self, chunk: bytes):
        samples = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768
        events = []
        for i in range(0, len(samples) - 511, 512):
            loud = float(np.sqrt(np.mean(samples[i : i + 512] ** 2))) > 0.05
            if loud:
                self.quiet = 0
                if not self.active:
                    self.active = True
                    events.append("speech_start")
            elif self.active:
                self.quiet += 1
                if self.quiet >= 12:
                    self.active = False
                    events.append("speech_end")
        return events


class FakeResampler:
    def __init__(self, source_rate, target_rate=16000, **kw):
        self.step = source_rate / target_rate

    def process(self, audio):
        idx = np.arange(0, len(audio), self.step).astype(int)
        return audio[idx[idx < len(audio)]]


def _f32_to_pcm16(a):
    return (np.clip(a, -1, 1) * 32767).astype("<i2").tobytes()


class _FakeModel:
    sampling_rate = 24000

    def eval(self):
        return self

    def create_voice_clone_prompt(self, **kw):
        return "PROMPT"

    def generate(self, **kw):
        # 0.5 s tone so the client really receives playable audio
        t = np.arange(12000) / 24000
        return [(0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)]


def _fake_modules() -> dict:
    vad = types.ModuleType("backend.audio.vad")
    vad.VoiceActivityDetector = FakeVAD

    utils = types.ModuleType("backend.audio.audio_utils")
    utils.TARGET_SAMPLE_RATE = 16000
    utils.pcm16_to_float32 = lambda b: np.frombuffer(b, dtype="<i2").astype(np.float32) / 32768
    utils.float32_to_pcm16 = _f32_to_pcm16
    utils.StreamResampler = FakeResampler

    omni = types.ModuleType("omnivoice")
    omni.OmniVoice = type(
        "OmniVoice", (), {"from_pretrained": classmethod(lambda c, *a, **k: _FakeModel())}
    )
    omni_utils = types.ModuleType("omnivoice.utils")
    omni_lora = types.ModuleType("omnivoice.utils.lora")
    omni_lora.load_lora_adapter = lambda m, a, merge=True: m

    return {
        "backend.audio.vad": vad,
        "backend.audio.audio_utils": utils,
        "omnivoice": omni,
        "omnivoice.utils": omni_utils,
        "omnivoice.utils.lora": omni_lora,
    }


@pytest.fixture(scope="module", autouse=True)
def fake_modules():
    """Fakes live in sys.modules only for this file; everything is restored afterwards."""
    with mock.patch.dict(sys.modules, _fake_modules()):
        yield


# ---------------- the real backend ----------------

from fastapi.testclient import TestClient  # noqa: E402

from backend import config, stt_plugin, tts_plugin  # noqa: E402
from backend.agent import graph as graph_module  # noqa: E402


async def _fake_process_turn(**kwargs):
    """Stands in for the Groq call: answers the property-type question, nothing else."""
    ids = [s["id"] for s in kwargs["current_slots"]]
    if "property_type" in ids:
        return {"kind": "answer", "updates": {"property_type": "apartment"}, "use_default_for": []}
    return {"kind": "none"}


graph_module.process_turn = _fake_process_turn

_spec = importlib.util.spec_from_file_location("e2e_tts_server", ROOT / "colab" / "tts_server.py")
tts_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tts_server)


class _FakeTranscriptions:
    calls = []

    def create(self, **kw):
        type(self).calls.append(kw)
        return types.SimpleNamespace(text="شقة عادية")


stt_plugin._client = types.SimpleNamespace(audio=types.SimpleNamespace(transcriptions=_FakeTranscriptions()))


@pytest.fixture(scope="module")
def gpu_server():
    import uvicorn

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    server = uvicorn.Server(uvicorn.Config(tts_server.app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"

    for _ in range(100):
        try:
            with urllib.request.urlopen(url + "/health", timeout=1) as r:
                if json.loads(r.read())["loaded"]:
                    break
        except Exception:
            time.sleep(0.1)
    yield url
    server.should_exit = True


@pytest.fixture(scope="module")
def client(gpu_server, fake_modules):
    names = ("TTS_REMOTE_URL", "TTS_REMOTE_TOKEN", "TTS_WARM_CACHE", "CHAT_DB_PATH")
    saved = {n: getattr(config, n) for n in names}
    saved_speaker = tts_plugin._remote_speaker

    config.TTS_REMOTE_URL = gpu_server
    config.TTS_REMOTE_TOKEN = TOKEN
    config.TTS_WARM_CACHE = False
    config.CHAT_DB_PATH = Path(_tmp) / "chat.db"
    tts_plugin._remote_speaker = None

    try:
        from backend import main
        from backend.audio import recorder
        from backend.websocket import handler

        # Nothing from the test may land in the real backend/data folder.
        handler.TTS_CACHE_DIR = Path(_tmp) / "tts_cache"
        handler.ROOM_GRAPH_DIR = Path(_tmp) / "room_graphs"
        recorder.RECORDINGS_DIR = Path(_tmp) / "recordings"

        assert main.VOICE_ENABLED, "voice route was not registered"

        with TestClient(main.app) as c:
            yield c

    finally:
        for n, v in saved.items():
            setattr(config, n, v)
        tts_plugin._remote_speaker = saved_speaker


def _speech_burst(seconds=1.0, rate=24000):
    t = np.arange(int(seconds * rate)) / rate
    return (0.4 * np.sin(2 * np.pi * 300 * t) * 32767).astype("<i2").tobytes()


def _silence(seconds=1.0, rate=24000):
    return np.zeros(int(seconds * rate), dtype="<i2").tobytes()


def _collect_turn(ws):
    """Read until turn_playback_end; return (events, audio_bytes_received)."""
    events, audio = [], 0
    while True:
        msg = ws.receive()
        if msg.get("bytes"):
            audio += len(msg["bytes"])
            continue
        data = json.loads(msg["text"])
        events.append(data)
        if data["type"] == "turn_playback_end":
            return events, audio
        assert data["type"] != "error", data


# ============================================================
# TEXT
# ============================================================

def test_text_chat_still_works(client):
    r = client.post("/sessions", json={})
    assert r.status_code == 200, r.text
    session_id = r.json()["session_id"]
    first = r.json()["reply"]

    assert first["text"], "greeting should be non-empty"

    r = client.post(f"/sessions/{session_id}/messages", json={"text": "عايز شقة"})
    assert r.status_code == 200, r.text
    reply = r.json()
    reply = reply.get("reply", reply)

    assert reply["text"], "agent should answer a typed message"
    print("\n[TEXT] greeting:", first["text"][:60], "| reply:", reply["text"][:60])


# ============================================================
# VOICE
# ============================================================

def test_voice_round_trip(client):
    session_id = client.post("/sessions", json={}).json()["session_id"]

    with client.websocket_connect(f"/sessions/{session_id}/voice") as ws:

        # 1) the agent speaks first: greeting audio generated by the (remote) TTS
        events, audio = _collect_turn(ws)
        kinds = [e["type"] for e in events]
        assert "turn" in kinds and "tts_start" in kinds and "tts_end" in kinds
        assert audio > 20000, "no audio arrived from the TTS"
        start = next(e for e in events if e["type"] == "tts_start")
        assert start["sample_rate"] == 24000
        print("\n[VOICE] greeting audio bytes:", audio)

        ws.send_text(json.dumps({"type": "playback_done"}))

        # The server ignores the mic for 0.4 s after playback (echo guard);
        # a real microphone streams in real time, so wait it out.
        time.sleep(0.7)

        # 2) the user speaks: loud burst then silence -> VAD -> STT -> agent -> TTS
        for i in range(0, len(_speech_burst()), 4800 * 2):
            ws.send_bytes(_speech_burst()[i : i + 4800 * 2])
        silence = _silence(1.5)
        for i in range(0, len(silence), 4800 * 2):
            ws.send_bytes(silence[i : i + 4800 * 2])

        seen, audio2 = [], 0
        while True:
            msg = ws.receive()
            if msg.get("bytes"):
                audio2 += len(msg["bytes"])
                continue
            assert msg.get("text") is not None, f"connection closed early; events so far: {seen}; msg={msg}"
            data = json.loads(msg["text"])
            seen.append(data["type"])
            assert data["type"] != "error", data
            if data["type"] == "transcript":
                assert data["text"] == "شقة عادية"
            if data["type"] == "turn_playback_end":
                break

        print("[VOICE] events after speaking:", seen, "| reply audio bytes:", audio2)

        for needed in ("speech_started", "speech_ended", "transcript", "assistant", "tts_start", "tts_end"):
            assert needed in seen, f"missing {needed}: {seen}"

        assert audio2 > 20000, "agent's spoken reply had no audio"
        assert _FakeTranscriptions.calls, "Cohere STT was never called"

        ws.send_text(json.dumps({"type": "end"}))

    # 3) the spoken turn is in the same session history as typed ones
    history = client.get(f"/sessions/{session_id}").json()
    texts = json.dumps(history, ensure_ascii=False)
    assert "شقة عادية" in texts, "spoken answer missing from the saved chat"


# ============================================================
# TEXT without any voice packages installed
# ============================================================

def test_text_chat_works_when_voice_packages_are_missing():
    """
    A machine without torch / silero-vad must still run the text chat:
    the voice route is skipped (VOICE_ENABLED False), nothing crashes.
    Runs in a fresh interpreter with those packages blocked.
    """
    import subprocess
    import textwrap

    code = textwrap.dedent(
        """
        import sys

        class Block:
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in ("torch", "torchaudio", "silero_vad"):
                    raise ImportError("blocked for this test: " + name)

        sys.meta_path.insert(0, Block())

        from fastapi.testclient import TestClient
        from backend.agent import graph

        async def fake(**kw):
            return {"kind": "none"}

        graph.process_turn = fake

        from backend import main

        assert main.VOICE_ENABLED is False, "voice should be disabled"

        with TestClient(main.app) as c:
            r = c.post("/sessions", json={})
            assert r.status_code == 200, r.text
            sid = r.json()["session_id"]
            r = c.post(f"/sessions/{sid}/messages", json={"text": "hi"})
            assert r.status_code == 200, r.text
            assert c.get("/health").json() == {"status": "ok"}
            assert c.get("/").status_code == 200

            # The browser must be told WHY voice is off, not just get a 403.
            with c.websocket_connect(f"/sessions/{sid}/voice") as ws:
                msg = ws.receive_json()
                assert msg["type"] == "error", msg
                assert "torch" in msg["message"], msg
                assert "requirements-voice.txt" in msg["message"], msg

        print("TEXT-ONLY-OK")
        """
    )

    env = dict(
        os.environ,
        GROQ_API_KEY="test",
        CHAT_DB_PATH=str(Path(_tmp) / "textonly.db"),
        PYTHONDONTWRITEBYTECODE="1",
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
    )

    assert "TEXT-ONLY-OK" in result.stdout, result.stdout[-1500:] + result.stderr[-1500:]
