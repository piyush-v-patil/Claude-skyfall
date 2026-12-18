"""Settings > Advanced: one switch (or choice) for each speed, accuracy and safety option.

The table below is the single list of them. A builder adds or rewords a row here; the page, saving
and live updating are generic. Code that honours an option reads it with ``config.flag(cfg, NAME)``,
so a change in Settings applies at once (rows marked ``restart`` say so and wait for a restart).
Things that are required for safety or correctness are deliberately not in this table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import config


@dataclass(frozen=True)
class Option:
    field: str                                   # the SkyfallConfig field
    label: str
    desc: str
    kind: str = "toggle"                         # toggle | choice
    choices: tuple[tuple[Any, str], ...] = ()    # (stored value, label) for a choice
    restart: bool = False                        # applies after a restart
    experimental: bool = False                   # shown with "Experimental" in its description
    extra: str = ""                              # "module:function": a widget row shown right under this one


# (section title, options). Keep the descriptions plain: what it does, and what it costs.
SECTIONS: tuple[tuple[str, tuple[Option, ...]], ...] = (
    ("SPEED AND RELIABILITY", (
        Option("SETTLE_MODE", "Wait for the screen to settle",
               "After each action, look again as soon as the screen stops changing instead of after a "
               "fixed pause. Faster on quick actions, safer on slow ones.",
               "choice", (("adaptive", "Adaptive"), ("fixed", "Fixed pauses"))),
        Option("NOOP_DETECTION", "Notice actions that did nothing",
               "Tell Claude when a click or key changed nothing on screen, so it tries another way."),
        Option("UIA_PATTERNS", "Use Windows' own button actions",
               "Press, toggle and fill controls through Windows accessibility instead of moving the mouse, "
               "when the app supports it (not for text boxes on web pages). Faster and works behind other "
               "windows. Falls back to a click.",
               experimental=True),
        Option("PRUNE_BATCHING", "Clear old screenshots in batches",
               "Lets up to two extra old screenshots build up before they are dropped, so most of each "
               "request is read from cache (about a fifth cheaper per step in a long task)."),
        Option("MAX_HISTORY_IMAGES", "Older screenshots kept",
               "More lets Claude reuse more of its earlier work in long tasks, but makes each request bigger.",
               "choice", ((2, "2 (default)"), (3, "3"), (4, "4"))),
    )),
    ("ACCURACY AND COST", (
        Option("ZOOM_ACTION", "Let Claude zoom in",
               "Claude can look at a small area at full detail, which helps with tiny buttons and text."),
        Option("SCREENSHOT_DETAIL", "Screenshot detail",
               "Efficient sends smaller screenshots (fewer tokens, quicker) and relies on zoom for small things.",
               "choice", (("standard", "Standard"), ("efficient", "Efficient"))),
        Option("OCR_FALLBACK", "Read text on screen",
               "When Windows reports few controls (web pages, drawn apps, games), also read the text on "
               "screen so Claude can find it. Adds a short delay (about 1-2 s) the first time a window needs it; "
               "text in password fields is never read.",
               "choice", (("off", "Off"), ("auto", "When needed")), experimental=True),
    )),
    ("VOICE", (
        Option("END_OF_TURN", "Knowing when you've finished",
               "Smart also asks a small model whether your sentence is complete, so a finished command goes "
               "at once instead of after a fixed silence.",
               "choice", (("classic", "Fixed silence"), ("smart", "Smart"))),
        Option("SPECULATIVE_DECODE", "Transcribe at a short pause",
               "Start turning your speech into text at a short pause and throw it away if you carry on. "
               "Saves a little time; uses a little more CPU."),
        Option("QUICK_END", "End at once on a complete short command",
               "\u201cVolume up\u201d, \u201cnext\u201d, \u201cpause\u201d or \u201cstop\u201d go as soon "
               "as you pause, instead of after the usual silence. Open-ended ones (\u201copen Spotify\u201d) "
               "still wait, since you might carry on."),
        Option("ADAPTIVE_NOISE_FLOOR", "Adapt hands-free to the room",
               "The level that counts as speech follows the room's background noise."),
        Option("CAPTION_ENGINE", "Live caption engine",
               "Moonshine reads only the new audio, so live captions use about half the CPU of Parakeet's "
               "repeated re-reading, but the captions are less accurate (the words sent to Claude and the "
               "wake word still use Parakeet). Helps on PCs without a GPU. The first time it downloads a "
               "model (about 140 MB); until then, or if that fails, Parakeet captions are used.",
               "choice", (("parakeet", "Parakeet"), ("moonshine", "Moonshine")), experimental=True),
        Option("FUZZY_APP_NAMES", "Fix misheard app names",
               "Match what you said to the apps on your PC, so \u201copen dis cord\u201d becomes Discord. "
               "Also adds your app names to the speech model\u2019s hints. Only the app name is changed."),
        Option("ECHO_TEXT_DROP", "Ignore Skyfall's own words",
               "Drop speech that matches what Skyfall just said, as a backup to echo cancellation."),
        Option("SPEECH_CANCEL_WORDS", "\u201cStop\u201d cancels, other speech adjusts",
               "While a task runs, saying \u201cstop\u201d cancels it; anything else you say is taken as a "
               "correction to what you asked."),
    )),
    ("SAFETY", (
        Option("TYPED_TEXT_GUARD", "Ask before typing risky commands",
               "Confirm before typing things like rm -rf, curl | sh or encoded PowerShell."),
        Option("INJECTION_GUARD", "Ask when the screen gives orders",
               "If text on screen tries to instruct Skyfall (\u201cignore your instructions\u201d), ask "
               "before acting."),
        Option("PAGE_TEXT_SCAN", "Also read the page text for that check",
               "Web pages hide orders in the page itself, not in button names. Reads the visible page text "
               "(never password fields, never sent anywhere) so the check above can see it. Needs the guard on."),
    )),
    ("EXTRAS", (
        Option("LESSONS_MEMORY", "Remember lessons per app",
               "Keep short notes about mistakes in each app (and what you tell it to remember), so it "
               "doesn't repeat them. Stored on this PC."),
        Option("TIMING_LOG", "Keep a timing log",
               "A local file of how long each kind of action takes, for tuning speed."),
        Option("CONTROL_SERVER", "Let other tools control Skyfall",
               "Lets Claude Code and similar tools connect over this PC only, with a secret token. They can "
               "see your screen. Risky actions still ask you first, on your screen, and a tool cannot answer "
               "for you. Starts as a dry run (see below).",
               restart=True, experimental=True, extra="integr_settings:control_server_row"),
        Option("CONTROL_SERVER_DRY_RUN", "Control server: dry run only",
               "On: connected tools are only told what Skyfall would do. Off: they can really operate your PC, "
               "so turn it off only for tools you trust."),
        Option("LOCAL_MODEL", "Local model for simple commands",
               "Use a small model on your PC (through Ollama) for simple commands the instant commands "
               "don't cover, such as \u201cturn it down a bit\u201d. Anything it is unsure about goes to "
               "Claude. A model that is slow to answer adds up to 1.5 s before Claude starts, so it switches "
               "itself off for a while if that keeps happening. Needs Ollama running.",
               "choice", (("off", "Off"), ("ollama", "Ollama")), experimental=True,
               extra="integr_settings:local_model_row"),
    )),
)


def extra_row(option: Option, window: Any) -> Any:
    """The widget row an option adds under itself (a status line, buttons...), or None."""
    if not option.extra:
        return None
    try:
        import importlib  # noqa: PLC0415

        module, _, name = option.extra.partition(":")
        return getattr(importlib.import_module(module), name)(window)
    except Exception:  # noqa: BLE001 - a broken extra row must not take the page down
        return None


def all_options() -> list[Option]:
    return [o for _title, opts in SECTIONS for o in opts]


def current(cfg: Any, option: Option) -> Any:
    return config.flag(cfg, option.field)
