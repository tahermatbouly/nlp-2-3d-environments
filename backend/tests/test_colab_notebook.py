"""
Guards for colab/omnivoice_tts_server.ipynb.

The notebook carries its own copy of the server (written to api.py with
%%writefile, so it runs without cloning anything). The tests use
colab/tts_server.py, so these checks make sure the two never drift apart
and that every notebook cell is valid Python.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "colab" / "omnivoice_tts_server.ipynb"
SERVER = ROOT / "colab" / "tts_server.py"


def _code_cells():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_embeds_exactly_the_tested_server():
    embedded = [c for c in _code_cells() if c.startswith("%%writefile api.py\n")]

    assert len(embedded) == 1

    body = embedded[0].split("\n", 1)[1]

    assert body.rstrip("\n") == SERVER.read_text(encoding="utf-8").rstrip("\n"), (
        "colab/tts_server.py changed but the notebook was not regenerated"
    )


def test_every_notebook_cell_is_valid_python():
    for i, source in enumerate(_code_cells()):
        if source.startswith("%%writefile"):
            source = source.split("\n", 1)[1]

        plain = "\n".join(l for l in source.split("\n") if not l.startswith("!"))

        compile(plain, f"notebook code cell {i}", "exec")


def test_notebook_starts_the_embedded_api_module():
    start_cells = [c for c in _code_cells() if "uvicorn" in c and "Popen" in c]

    assert len(start_cells) == 1
    assert '"api:app"' in start_cells[0]


def test_private_adapter_needs_a_hugging_face_token():
    cells = _code_cells()

    settings = [c for c in cells if c.startswith("# Settings")]
    start = [c for c in cells if "uvicorn" in c and "Popen" in c]

    assert len(settings) == 1 and len(start) == 1
    assert 'userdata.get("HF_TOKEN")' in settings[0]
    assert 'server_env["HF_TOKEN"] = HF_TOKEN' in start[0]
    assert "huggingface.co/api/models/" in start[0], "access check before the long model load is missing"


def test_short_text_boost_reaches_the_server_and_can_be_listened_to():
    cells = _code_cells()

    settings = [c for c in cells if c.startswith("# Settings")][0]
    start = [c for c in cells if "uvicorn" in c and "Popen" in c][0]
    listening = [c for c in cells if "SHORT_PHRASES" in c]

    assert "SHORT_TEXT_BOOST = " in settings
    assert '"TTS_SHORT_TEXT_BOOST": str(SHORT_TEXT_BOOST)' in start
    assert len(listening) == 1 and '"short_boost": keep' in listening[0]
