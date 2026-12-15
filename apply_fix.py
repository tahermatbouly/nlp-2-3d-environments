"""Run from the repo root:  python apply_fix.py
Edits backend/agent files by matching text (not line numbers). Reports any edit it could not make."""
import json, pathlib, sys

A = pathlib.Path("backend/agent")
failed = []

def edit(fname, old, new, label):
    p = A / fname
    s = p.read_text(encoding="utf-8")
    if new in s:
        print(f"[skip] already applied: {label}"); return
    if old not in s:
        failed.append(label); print(f"[FAIL] {label}"); return
    p.write_text(s.replace(old, new, 1), encoding="utf-8")
    print(f"[ok]   {label}")

# ---- questions.json ----
edit("questions.json", '"max_questions_per_turn": 2,', '"max_questions_per_turn": 1,', "one question per turn (json)")
edit("questions.json",
 '''"en": "How many balconies, and which room should each one open from?",
        "ar_eg": "كام بلكونة، وكل واحدة تفتح على أنهي أوضة؟"''',
 '''"en": "How many balconies do you want?",
        "ar_eg": "عايز كام بلكونة؟"''', "balcony question: one thing only")
edit("questions.json",
 '"en": "Do you want any extra spaces: a balcony, a dining room, storage, or a laundry area?",',
 '"en": "Do you want any extra spaces, such as a balcony, a dining room, storage, or a laundry area?",', "extras wording")
json.loads((A / "questions.json").read_text(encoding="utf-8"))

# ---- conversation_manager.py ----
edit("conversation_manager.py",
 'self.max_questions_per_turn = self.policy.get("max_questions_per_turn", 2)',
 '# Always one question per turn: two questions in one prompt made users\n        # answer only one, and the other was asked again.\n        self.max_questions_per_turn = 1',
 "force one question per turn")
edit("conversation_manager.py",
 '''    def room_ids(self, req: dict, resolved: list[str]) -> list[str]:''',
 '''    def room_ids(self, req: dict, resolved: list[str], provisional: bool = False) -> list[str]:''',
 "room_ids signature")
edit("conversation_manager.py",
 '''        if not self.rooms_known(req, resolved):
            return []

        return [r["id"] for r in self.rooms(req)]''',
 '''        # provisional=True: rooms known so far even if the set is not final,
        # so early answers ("door opens into the living room") are kept.
        # reconcile() prunes answers about rooms that end up not existing.
        if not provisional and not self.rooms_known(req, resolved):
            return []

        return [r["id"] for r in self.rooms(req)]''',
 "room_ids provisional logic")
edit("conversation_manager.py",
 '''    def rooms_context(self, req: dict, resolved: list[str], lang: str) -> str:''',
 '''    def rooms_context(
        self, req: dict, resolved: list[str], lang: str, provisional: bool = False
    ) -> str:''', "rooms_context signature")
edit("conversation_manager.py",
 '''        ids = self.room_ids(req, resolved)

        if not ids:
            return ""''',
 '''        ids = self.room_ids(req, resolved, provisional)

        if not ids:
            return ""''', "rooms_context uses provisional")

# ---- graph.py ----
edit("graph.py",
 '''rooms_context=manager.rooms_context(requirements, resolved, lang),
        room_ids=manager.room_ids(requirements, resolved),''',
 '''rooms_context=manager.rooms_context(requirements, resolved, lang, provisional=True),
        room_ids=manager.room_ids(requirements, resolved, provisional=True),''',
 "graph: pass provisional rooms to extraction")

# ---- extraction.py prompt ----
edit("extraction.py",
 '''KNOWN ROOMS (valid room ids for connection and room-choice fields;
empty means the room set is not final, so leave those fields null):''',
 '''KNOWN ROOMS (valid room ids for connection and room-choice fields. The
list may still grow, but anything the user says about these rooms must
be captured NOW, even if it answers a later question):''', "prompt: known rooms wording")
edit("extraction.py",
 "- Fields marked ALREADY ANSWERED",
 '''- Capture everything the user states, even when it answers a question
  that has not been asked yet. Examples: "the front door opens into
  the living room" -> entrance_room = living (and has_living_room =
  true). The user describes how rooms link in their own words (for
  example "connect the bathrooms to the bedrooms with a hallway and put
  the kitchen and reception at the end") -> connections_mode = manual,
  bedroom_access = hallway when a hallway is mentioned, plus
  room_connections for every pair of known rooms they name.
- A short "no" / "لا" / "yes" / "أيوه" answers ONLY the single current
  question; fill that one field and nothing else.
- Fields marked ALREADY ANSWERED''', "prompt: capture-everything rules")

print("\nDONE" if not failed else f"\nCould not apply: {failed}")
sys.exit(1 if failed else 0)
