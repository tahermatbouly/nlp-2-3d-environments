"""
"Let's go back to the bedrooms": the user wants to change something they
already answered, without saying the new value.

The real LangGraph agent and the real questions.json run here. Only the
LLM is replaced: each turn gets a scripted decision, so these tests check
what the AGENT does with each decision. Whether the live Groq model makes
the right decision for a given sentence can only be seen in a live run
(look for "go_back" in the [EXTRACTION] log line).

Run from the repo root:  python -m pytest backend/tests/test_agent_revisit.py
"""

import asyncio
import os
import types

import pytest

os.environ.setdefault("GROQ_API_KEY", "test")

from backend.agent import extraction  # noqa: E402
from backend.agent import graph as graph_module  # noqa: E402
from backend.agent.graph import agent_graph, manager  # noqa: E402
from backend.agent.state import new_state  # noqa: E402

REVISIT_TEXT = "تمام، تحب نعدل إيه هناك؟"


def _say(segments):
    return " ".join(seg["text"] for seg in segments)


class Conversation:
    """Drives the real graph; each turn the LLM 'decides' what the script says."""

    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        self.state = asyncio.run(agent_graph.ainvoke(new_state("ar_eg")))

    def turn(self, said: str, decision: dict) -> dict:

        async def scripted(**kwargs):
            return decision

        self.monkeypatch.setattr(graph_module, "process_turn", scripted)

        self.state = asyncio.run(agent_graph.ainvoke({**self.state, "transcript": said}))

        return self.state


@pytest.fixture
def chat(monkeypatch):
    c = Conversation(monkeypatch)

    # Get past the open first turn: bedrooms and bathrooms are answered.
    c.turn(
        "شقة ٣ أوض وحمامين",
        {"kind": "answer", "updates": {"num_bedrooms": 3, "num_bathrooms": 2}, "use_default_for": []},
    )

    assert c.state["requirements"]["num_bedrooms"] == 3
    assert c.state["mode"] == "gathering" and c.state["current_slots"]

    return c


def test_going_back_asks_what_to_change_there(chat):
    pending = chat.state["current_slots"]

    state = chat.turn("ممكن نرجع نعدل في غرف النوم", {"kind": "revisit", "field": "num_bedrooms"})

    assert _say(state["current_prompt"]) == REVISIT_TEXT
    assert state["mode"] == "correcting"
    assert state["current_slots"] == ["num_bedrooms"]
    assert state["requirements"]["num_bedrooms"] == 3, "nothing is changed until the user says what"
    assert pending != ["num_bedrooms"]


def test_the_edit_is_applied_confirmed_and_the_open_question_comes_back(chat):
    pending = chat.state["current_slots"]

    chat.turn("ممكن نرجع نعدل في غرف النوم", {"kind": "revisit", "field": "num_bedrooms"})

    state = chat.turn("خليها ٤", {"kind": "answer", "updates": {"num_bedrooms": 4}, "use_default_for": []})

    assert state["requirements"]["num_bedrooms"] == 4
    assert "عدّلت" in _say(state["intent_prompt"]), "the agent should say what it changed"
    assert state["mode"] == "gathering"
    assert state["current_slots"] == pending, "it must return to the question that was open"


def test_never_mind_resumes_without_changing_anything(chat):
    pending = chat.state["current_slots"]

    chat.turn("ممكن نرجع نعدل في غرف النوم", {"kind": "revisit", "field": "num_bedrooms"})

    state = chat.turn("لأ سيبها زي ما هي", {"kind": "intent", "intent_id": "no_change"})

    assert state["requirements"]["num_bedrooms"] == 3
    assert _say(state["intent_prompt"]) == "تمام، سيبناها زي ما هي."
    assert state["mode"] == "gathering"
    assert state["current_slots"] == pending


def test_going_back_to_something_not_answered_yet_just_asks_it(chat):
    assert "kitchen_type" not in chat.state["resolved"]

    state = chat.turn("خلينا نرجع للمطبخ", {"kind": "revisit", "field": "kitchen_type"})

    assert state["current_slots"] == ["kitchen_type"]
    assert _say(state["current_prompt"]) != REVISIT_TEXT
    assert _say(state["current_prompt"]) == _say(
        manager.question_segments(["kitchen_type"], state["requirements"], "ar_eg")
    )


def test_an_unclear_reply_after_going_back_asks_the_question_again(chat):
    chat.turn("نرجع نعدل غرف النوم", {"kind": "revisit", "field": "num_bedrooms"})

    state = chat.turn("امم مش عارف", {"kind": "none"})

    assert state["mode"] == "correcting" and state["current_slots"] == ["num_bedrooms"]
    assert _say(state["current_prompt"]) != "", "it must not go silent"
    assert state["requirements"]["num_bedrooms"] == 3


def test_going_back_clears_earlier_warning_confirmations(chat):
    chat.state = {**chat.state, "acknowledged_rules": ["bathrooms_not_exceed_rooms"]}

    state = chat.turn("نرجع نعدل غرف النوم", {"kind": "revisit", "field": "num_bedrooms"})

    assert state["acknowledged_rules"] == []


def test_the_revisit_line_is_pre_generated_with_the_other_fixed_clips():
    ids = [item_id for item_id, _ in manager.static_tts_items("ar_eg")]

    assert "msg__revisit__ar_eg" in ids
    assert "intent__no_change__ar_eg" in ids


# ---------------- what the model is asked, and how its answer is read ----------------


class FakeLLM:
    def __init__(self, tool_calls):
        self.tool_calls = tool_calls
        self.tools = []
        self.messages = []

    def bind_tools(self, tools):
        self.tools = tools
        return self

    async def ainvoke(self, messages):
        self.messages = messages
        return types.SimpleNamespace(tool_calls=self.tool_calls)


def _ask_model(monkeypatch, tool_calls, *, with_revisit=True):
    fake = FakeLLM(tool_calls)
    monkeypatch.setattr(extraction, "llm", fake)

    result = asyncio.run(
        extraction.process_turn(
            question_text="كام أوضة نوم؟",
            slots=manager.slots,
            current_slots=[],
            intents=manager.intents,
            transcript="ممكن نرجع نعدل في غرف النوم",
            revisit_fields=(
                [manager.get_slot(f["name"]) for f in manager.correctable_slots()]
                if with_revisit
                else None
            ),
        )
    )

    return result, fake


def test_model_picks_go_back_and_the_tool_and_prompt_are_offered(monkeypatch):
    result, fake = _ask_model(monkeypatch, [{"name": "go_back", "args": {"field": "num_bedrooms"}}])

    assert result == {"kind": "revisit", "field": "num_bedrooms"}
    assert "go_back" in [t.name for t in fake.tools]
    assert "FIELDS THE USER CAN GO BACK TO" in fake.messages[0].content
    assert "num_bedrooms" in fake.messages[0].content


def test_go_back_is_not_offered_when_no_fields_are_given(monkeypatch):
    result, fake = _ask_model(
        monkeypatch, [{"name": "go_back", "args": {"field": "num_bedrooms"}}], with_revisit=False
    )

    assert "go_back" not in [t.name for t in fake.tools]
    assert result == {"kind": "none"}


def test_a_real_answer_beats_go_back_in_the_same_reply(monkeypatch):
    calls = [
        {"name": "go_back", "args": {"field": "num_bedrooms"}},
        {"name": "update_requirements", "args": {"num_bedrooms": 3}},
    ]

    result, _ = _ask_model(monkeypatch, calls)

    assert result["kind"] == "answer" and result["updates"] == {"num_bedrooms": 3}


def test_a_made_up_field_is_rejected(monkeypatch):
    result, _ = _ask_model(monkeypatch, [{"name": "go_back", "args": {"field": "swimming_pool"}}])

    assert result == {"kind": "none"}
