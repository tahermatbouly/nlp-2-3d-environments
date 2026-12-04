"""
"If I already told you, do not ask me again."

Information the user volunteers out of order must be kept and never asked
for later. These tests run the REAL agent graph AND the real extraction
code (value cleaning, room-id checks), with only the LLM replaced by a
script of what it "heard". Skipping the extraction code is exactly how
this bug stayed hidden before: a correct answer was thrown away inside it.

Run from the repo root:  python -m pytest backend/tests/test_agent_volunteered.py
"""

import asyncio
import os
import types

import pytest

os.environ.setdefault("GROQ_API_KEY", "test")

from backend.agent import extraction  # noqa: E402
from backend.agent import graph as graph_module  # noqa: E402
from backend.agent.graph import agent_graph, manager  # noqa: E402
from backend.agent.room_aliases import normalize_room_word  # noqa: E402
from backend.agent.state import new_state  # noqa: E402


class HeardLLM:
    """Stands in for the model: returns whatever the test says it 'heard'."""

    def __init__(self):
        self.args = {}

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        return types.SimpleNamespace(
            tool_calls=[{"name": "update_requirements", "args": dict(self.args)}]
        )


def _answer_for(slot_id: str):
    """Any valid answer for a question, so a conversation can run to the end."""

    slot = manager.get_slot(slot_id)

    if slot["type"] == "integer":
        return slot.get("min", 1) + 1 if slot.get("max", 2) > slot.get("min", 1) else slot.get("min", 1)
    if slot["type"] == "number":
        return 120
    if slot["type"] == "boolean":
        return True
    if slot["type"] == "multi_enum":
        return []
    if slot["type"] == "enum":
        return slot["options"][0] if slot.get("options") else "living"

    return None


class Chat:

    def __init__(self, monkeypatch):
        self.llm = HeardLLM()
        monkeypatch.setattr(extraction, "llm", self.llm)
        monkeypatch.setattr(graph_module, "process_turn", extraction.process_turn)  # the REAL one

        self.state = asyncio.run(agent_graph.ainvoke(new_state("ar_eg")))
        self.asked = []   # every slot the agent asked about, in order

    def say(self, words: str, **heard) -> dict:
        self.llm.args = heard
        self.state = asyncio.run(agent_graph.ainvoke({**self.state, "transcript": words}))
        self.asked += list(self.state["current_slots"])
        return self.state

    def answer_everything_else(self, limit=25, overrides=None):
        """Keep answering whatever is asked, until the summary or the limit."""

        overrides = overrides or {}

        for _ in range(limit):
            if self.state["mode"] != "gathering":
                break

            heard = {sid: overrides.get(sid, _answer_for(sid)) for sid in self.state["current_slots"]}
            heard = {k: v for k, v in heard.items() if v is not None}

            self.say("جواب", **heard)

        return self.state


@pytest.fixture
def chat(monkeypatch):
    return Chat(monkeypatch)


# ---------------- the user's example: the front door ----------------


def test_the_front_door_said_early_is_kept_in_the_agents_own_terms(chat):
    state = chat.say(
        "الباب الرئيسي يفتح على الريسبشن، وعايز ٣ أوض نوم",
        entrance_room="ريسبشن",
        num_bedrooms=3,
    )

    assert "entrance_room" in state["resolved"]
    assert state["requirements"]["entrance_room"] == "living", "the word became the room id"
    assert state["requirements"]["num_bedrooms"] == 3


def test_the_agent_never_asks_where_the_door_opens_after_being_told(chat):
    chat.say("الباب الرئيسي يفتح على الريسبشن", entrance_room="ريسبشن")

    state = chat.answer_everything_else()

    assert state["mode"] == "summary", "the conversation should reach the end"
    assert "entrance_room" not in chat.asked, f"asked again! questions were: {chat.asked}"
    assert state["requirements"]["entrance_room"] == "living"


def test_the_model_may_also_send_the_id_itself_or_other_words(chat):
    state = chat.say("الباب يفتح على المطبخ", entrance_room="kitchen")

    assert state["requirements"]["entrance_room"] == "kitchen"


@pytest.mark.parametrize(
    "word, room_id",
    [
        ("ريسبشن", "living"), ("الريسبشن", "living"), ("الصالة", "living"),
        ("اوضة الريسبشن", "living"), ("الليفينج", "living"), ("living room", "living"),
        ("Reception", "living"), ("الصالون", "living"), ("غرفة المعيشة", "living"),
        ("المطبخ", "kitchen"), ("kitchen", "kitchen"),
        ("اوضة السفرة", "dining"), ("السفرة", "dining"), ("dining room", "dining"),
    ],
)
def test_everyday_words_for_rooms_map_to_ids(word, room_id):
    assert normalize_room_word(word) == room_id


@pytest.mark.parametrize("word", ["", None, "جراج", "garage", "الحمام الكبير", "اوضة النوم"])
def test_unsure_words_map_to_nothing(word):
    assert normalize_room_word(word) is None


def test_a_room_that_does_not_exist_is_not_kept_and_is_asked_normally(chat):
    state = chat.say("الباب يفتح على الجراج", entrance_room="جراج")

    assert "entrance_room" not in state["resolved"], "better to ask than to store a guess"


def test_a_door_onto_a_room_that_ends_up_not_existing_is_asked_again(chat):
    chat.say("الباب يفتح على أوضة السفرة", entrance_room="سفرة")

    assert chat.state["requirements"]["entrance_room"] == "dining"

    state = chat.answer_everything_else(overrides={"extra_rooms": []})   # no dining room after all

    assert "entrance_room" in chat.asked, "the old answer no longer fits: ask again"
    assert state["mode"] in ("gathering", "summary")


def test_the_prompt_lists_rooms_for_the_entrance_before_rooms_are_final():
    context = manager.rooms_context({}, [], "ar_eg")

    for rid in ("living", "kitchen", "dining"):
        assert f"- {rid} (" in context

    assert "entrance_room" in context and "NOT final" in context


# ---------------- details said before the question they depend on ----------------


def test_a_detail_said_before_its_question_is_kept(chat):
    # "the master bedroom has its own bathroom", before the bedroom count is known
    state = chat.say("أوضة النوم الرئيسية فيها حمام خاص", master_has_ensuite=True)

    assert "master_has_ensuite" in state["resolved"]

    state = chat.answer_everything_else()

    assert "master_has_ensuite" not in chat.asked, f"asked again! questions were: {chat.asked}"
    assert state["requirements"]["master_has_ensuite"] is True


def test_that_detail_is_dropped_when_the_answer_it_depends_on_rules_it_out(chat):
    chat.say("أوضة النوم الرئيسية فيها حمام خاص", master_has_ensuite=True)

    state = chat.say("أوضة نوم واحدة بس", num_bedrooms=1)

    assert "master_has_ensuite" not in state["resolved"], "one bedroom: there is no 'master' to ask about"


def test_values_filled_in_by_default_are_still_cleaned_up():
    req = {"num_bedrooms": 1, "master_has_ensuite": False}
    resolved = ["num_bedrooms", "master_has_ensuite"]
    assumed = ["master_has_ensuite"]

    manager.reconcile(req, resolved, assumed)

    assert "master_has_ensuite" not in resolved
    assert "master_has_ensuite" not in req


def test_answers_to_unrelated_questions_are_untouched(chat):
    state = chat.say(
        "٣ أوض نوم، وحمامين، وميزانيتي مليونين",
        num_bedrooms=3, num_bathrooms=2, budget_egp=2000000,
    )

    for sid in ("num_bedrooms", "num_bathrooms", "budget_egp"):
        assert sid in state["resolved"]
