# Whole-task test harness

Runs the **real** `SkyfallAgent`, `ActionExecutor` and `Perception` (settling, change detection, WebP encoding,
the UI element table) against a **fake Windows desktop**, with a **scripted Claude** served through
`httpx2.MockTransport`. No Windows, GPU, network or API key needed; a scenario takes tens of milliseconds.

```
pytest tests/test_harness_scenarios.py          # all scenarios (about 10 s)
```

## Adding a scenario

```python
from harness import batch, click, finish, run_scenario, type_, world

def test_my_story() -> None:
    d = world("notepad")                                   # apps open (last one in front)
    script = [
        lambda ctx: [batch(click(ctx.element("Text editor")), type_("hi"))],   # turn 1: sees the screen
        [finish("done", "Typed it.")],                                          # turn 2
    ]
    r = run_scenario(d, script, "type hi")
    assert r.status == "done" and r.typed_text("Text editor") == "hi"
```

* `world(*apps)`: notepad, mail, files, settings, bank (password form), browser (page with an injection line).
  Build your own with `Window(...).add(Control(...))`. Controls can have `delay_ms` (slow app),
  `ignore_clicks` (flaky button), `password`, and `on_click` / `on_delete` effects.
* A script turn is a list of blocks, or `lambda ctx: [...]`. `ctx.element("Send")` finds a control id in the
  newest UI table; `ctx.last_results` / `ctx.last_error` show what the last batch returned, so a script can
  react the way Claude would.
* `run_scenario(..., confirm=, review=)` answers Allow/Deny and the send countdown (a bool, a list or a function).
* `on_request(ctx)` runs when Claude is about to answer (change the world between its look and its action);
  `desktop.on_input(hook)` runs before every click / key (interrupt, take over the mouse, pop a window up).
* `run_two()` runs two commands on one agent (follow-ups such as "next" or "continue").
* After the run: `r.status`, `r.clicks("Send")`, `r.typed_text("Body")`, `r.leaked(secret)`, `r.ui.confirms`,
  `r.ui.notes`, `r.step_results()`, `r.model.stats` (tokens sent vs prompt-cache reuse per turn).
* Every request is also checked against the API's rules (`test_agent_loop._check_api_rules`); a script or rule
  failure is answered with an HTTP 400 and recorded in `r.model.errors`.

Mark a scenario `@pytest.mark.xfail(strict=False, reason=...)` while the feature it guards is not built; drop
the mark when it lands.
