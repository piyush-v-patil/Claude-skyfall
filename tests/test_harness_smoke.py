from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from harness import batch, finish, run_scenario, text, type_, world


def test_smoke_open_notepad_and_type() -> None:
    d = world()
    script = [
        [text("Opening Notepad."), batch({"type": "open_app", "text": "notepad"}, expect_change=True)],
        lambda ctx: [text("Typing."), batch({"type": "click", "element_id": ctx.element("Text editor")},
                                            type_("hello world"))],
        [finish("done", "Typed it.")],
    ]
    r = run_scenario(d, script, "open notepad and type hello world")
    print(r.summary(), d.log)
    assert r.status == "done", (r.outcome, r.model.errors)
    assert r.typed_text("Text editor") == "hello world"
    assert not r.model.errors
