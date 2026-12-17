"""One source for the send countdown's "in N s", and a guide's reply that doesn't repeat its marks."""

from __future__ import annotations

import types

import agent as agent_mod
from config import SkyfallConfig
from marks import ReviewCard
from marks_api import Anchor


def test_the_agent_asks_for_a_review_of_sending_and_the_card_adds_the_seconds_once() -> None:
    titles: list[str] = []

    class UI(agent_mod.NullUI):
        def review(self, anchor: object, title: str, seconds: float) -> bool:
            titles.append(title)
            return True

    ex = agent_mod.ActionExecutor(SkyfallConfig(USE_GPU=False, REVIEW_SENDS_S=3.0),
                                  types.SimpleNamespace(uia=None), UI())
    step = agent_mod.ActionStep(type="click", element_id="e1")
    assert ex._review_send(step, Anchor(rect=(10, 10, 60, 30)), "Send", (30, 20))
    assert titles == ["Sending"]


def test_a_card_given_a_title_with_seconds_in_it_still_reads_once() -> None:
    card = ReviewCard.__new__(ReviewCard)
    card.title, card.seconds, card.started = "Sending in 3 s", 3.0, 0.0
    assert card._headline() == "Sending in 3 s"


def test_a_sentence_that_only_repeats_a_mark_is_dropped_when_the_reply_says_more() -> None:
    drop = agent_mod.drop_pin_echo
    pins = ["Open Display", "Night light"]
    assert drop("Open Display first. Then switch Night light on.", pins) == "Then switch Night light on."
    assert drop("Now Night light. It warms the screen after sunset.", pins) == "It warms the screen after sunset."
    assert drop("Open Display first.", pins) == "Open Display first."          # only the echo: keep the answer
    advice = "Click Display, then scroll down to Night light."
    assert drop(advice, pins) == advice
    assert drop("Nothing to repeat here. Really.", []) == "Nothing to repeat here. Really."


def test_the_prompt_tells_claude_not_to_restate_a_marks_label() -> None:
    assert "never restate a mark's label" in agent_mod.system_prompt()
