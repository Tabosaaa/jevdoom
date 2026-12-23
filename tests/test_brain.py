"""The plain-sentence state sent to small local models."""

from jevdoom import brain

QUIET = {"enemies": [], "shooters_in_view": 0, "melee_threat_close": False, "cover_nearby": False,
         "under_attack": False, "low_health": False, "wanted_item": None}


class FakeClient:
    def system_one(self, state, questions):
        self.state = state
        return type("Response", (), {"answers": {"action": "answer"}})


def test_quiet_state():
    assert brain.describe_facts(QUIET) == "There is no enemy in view. There is no item to pick up."


def test_nearest_enemy_sets_the_distance():
    far, close = {"distance": 900}, {"distance": 300}
    assert "An enemy is in view, far away." in brain.describe_facts({**QUIET, "enemies": [far]})
    assert "A close enemy is in view." in brain.describe_facts({**QUIET, "enemies": [far, close]})


def test_shooters_mention_cover():
    state = {**QUIET, "enemies": [{"distance": 300}], "shooters_in_view": 2}
    assert "2 enemies are shooting; there is no cover." in brain.describe_facts(state)
    assert "2 enemies are shooting and cover is nearby." in brain.describe_facts({**state, "cover_nearby": True})


def test_only_the_short_question_gets_sentences():
    client = FakeClient()
    brain.choose_action(client, QUIET, brain.SHORT_TACTIC_QUESTION)
    assert isinstance(client.state, str)
    brain.choose_action(client, QUIET, brain.SURVIVAL_QUESTION)
    assert client.state is QUIET
