"""Claude-Skyfall configuration.

A single frozen, validated :class:`SkyfallConfig` instance (``CONFIG``) is the
source of truth for every subsystem. Any field can be overridden without
editing this file through an environment variable named ``SKYFALL_<FIELD>``
(for example ``set SKYFALL_USE_GPU=0`` or ``set SKYFALL_DEBUG_SAVE_FRAMES=1``).

GPU resolution happens once, at load time: if ``USE_GPU`` is requested but
PyTorch is missing, CUDA is unavailable, or the installed wheel has no kernels
for the detected GPU architecture (the classic RTX 50-series / sm_120 trap),
a clear warning is logged and the whole system falls back to the CPU path.
"""

from __future__ import annotations

import dataclasses
import logging
import os
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("skyfall.config")

_EFFORTS = ("low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class SkyfallConfig:
    # ------------------------------------------------------------------ hardware
    USE_GPU: bool = True
    CUDA_DEVICE: str = "cuda:0"
    ENABLE_VOICE: bool = True
    # While a full-screen game or video is in front: hide the overlay handle and move the
    # speech model out of GPU memory (hotkeys keep working).
    GAME_MODE: bool = True

    # -------------------------------------------------------------------- models
    FAST_MODEL: str = "claude-haiku-5-5"
    REASONING_MODEL: str = "claude-sonnet-5-5"
    FAST_EFFORT: str = "low"
    REASONING_EFFORT: str = "medium"
    MAX_OUTPUT_TOKENS: int = 8000
    # Server-side refusal fallback for the reasoning model (Sonnet 5.5).
    ENABLE_REFUSAL_FALLBACK: bool = True
    # Cache the static system prompt + tool definitions for 1h (2x write, tiny prefix).
    STATIC_CACHE_TTL: str = "1h"
    # Send a max_tokens=0 request at startup so the first command hits a warm cache.
    PREWARM_CACHE: bool = True

    # ------------------------------------------------------------------- whisper
    # Speech to text: "parakeet" (NVIDIA Parakeet TDT 0.6B v2, CUDA or CPU), "parakeet-int8"
    # (smaller download, slightly less accurate) or "whisper" (faster-whisper, below).
    STT_ENGINE: str = "parakeet"
    WHISPER_MODEL_GPU: str = "large-v3-turbo"
    WHISPER_COMPUTE_GPU: str = "float16"
    WHISPER_MODEL_CPU: str = "small.en"
    WHISPER_COMPUTE_CPU: str = "int8"
    WHISPER_LANGUAGE: str = "en"
    WHISPER_BEAM_SIZE: int = 1            # beam 5 measured no better on large-v3-turbo, and slower
    # Extra words to recognise (names, apps, jargon), comma separated - Settings > Custom words.
    SPEECH_VOCAB: str = ""
    AUDIO_SAMPLE_RATE: int = 16000
    AUDIO_MAX_SECONDS: int = 30
    # Audio kept from just before the talk key goes down. People often start a word a moment before
    # the press registers: at 300 ms a start 0.5 s early lost its first words in a third of tests.
    AUDIO_PREROLL_MS: int = 600
    # Keep listening this long after the talk key is released (people let go on the last word).
    AUDIO_POSTROLL_MS: int = 300
    AUDIO_MIN_MS: int = 250
    # Microphone name as Windows lists it ("" = the Windows default input device).
    AUDIO_INPUT_DEVICE: str = ""
    # What Skyfall says when it finishes: "recap" = a short recap of what it did (or the answer),
    # "brief" = just "Done." unless you asked a question. ("detailed", the old name, means recap.)
    REPLY_STYLE: str = "recap"
    # A Windows notification when a task finishes or Skyfall needs your answer / OK.
    NOTIFY_TOASTS: bool = True
    # A short chime when a task finishes (rising), needs you (falling) or fails (low).
    DONE_SOUND: bool = True
    # Speaking: read results aloud with a local Kokoro voice.
    SPEAK_RESULTS: bool = True
    TTS_VOICE: str = "af_heart"
    TTS_SPEED: float = 1.05
    # Questions are answered directly (Claude's knowledge, or a web search for current things like the
    # weather) instead of driving the browser. A search costs about 1 cent; at most two per question.
    WEB_ANSWERS: bool = True
    # Run each action the moment Claude has written it, instead of waiting for the whole batch.
    STREAM_ACTIONS: bool = True
    # Moving the mouse during a task pauses it: your hand always wins over Skyfall's, and the task
    # can be picked up again by saying "continue".
    MOUSE_TAKEOVER: bool = True
    # Optional, for weather and "near me": "City, Region, CC" (CC = two-letter country code).
    USER_LOCATION: str = ""
    # Everyday commands (open/switch apps, close windows, media, volume, web search) done on the PC
    # at once, without Claude. Anything else still goes to Claude.
    QUICK_COMMANDS: bool = True
    # Send Claude the list of other open windows (titles + app names) and the browser's address
    # with each screenshot. Off: only the screenshot and the window in front.
    SHARE_WINDOW_CONTEXT: bool = True
    # Show your words in the capsule while you talk (re-transcribes as you speak; costs some CPU).
    LIVE_CAPTIONS: bool = True
    # Hands-free: no talk key. Skyfall notices when you speak. For HANDS_FREE_FOLLOWUP_S after it has
    # answered or asked something (once it has finished speaking), what you say is taken as the reply;
    # otherwise only sentences that start with the wake word count. Short on purpose: a long window turns
    # ordinary talk in the room into commands. Talking over Skyfall stops its voice.
    HANDS_FREE: bool = False
    HANDS_FREE_FOLLOWUP_S: float = 10.0
    HANDS_FREE_WAKE_WORD: str = "Skyfall"
    # Echo cancellation: subtract what the PC is playing (speaker loopback) from the microphone.
    ECHO_CANCEL: bool = True
    # While the talk key is held: "auto" mutes the speakers only if echo cancellation isn't
    # running; "mute" / "lower" always do; "off" leaves them alone.
    AUDIO_DUCK_MODE: str = "auto"
    # Silero voice-activity filter: drops music / background sound before Whisper sees it.
    WHISPER_VAD: bool = True

    # -------------------------------------------------------------------- vision
    TARGET_LONG_EDGE: int = 1568
    WEBP_QUALITY: int = 75
    WEBP_METHOD: int = 0
    CAPTURE_FPS: int = 30
    CAPTURE_IDLE_FPS: int = 0             # 0 = no capture while idle (keeps games smooth)
    # Mean absolute error (0..255 scale) under which two frames count as identical.
    SETTLE_DIFF_THRESHOLD: float = 1.5
    SETTLE_POLL_MS: int = 20
    SETTLE_STABLE_POLLS: int = 2
    SETTLE_MIN_MS: int = 40
    SETTLE_TIMEOUT_SEC: float = 1.2
    # MAE between pre-action and settled frame above which the screen "changed".
    CHANGE_THRESHOLD: float = 0.35
    GPU_DIFF_STRIDE: int = 4
    CPU_DIFF_STRIDE: int = 8

    # ------------------------------------------------------------ UI Automation
    UIA_MAX_DEPTH: int = 7
    UIA_MAX_ELEMENTS: int = 75
    UIA_BUDGET_MS: int = 30
    UIA_HARD_TIMEOUT_MS: int = 250
    UIA_NAME_MAX_CHARS: int = 48

    # ------------------------------------------------------------------- history
    MAX_HISTORY_IMAGES: int = 2
    RECENT_COMMAND_MEMORY: int = 3

    # ------------------------------------------------------------------- actions
    ACTION_STEP_DELAY_MS: int = 35
    TYPE_CHUNK_CHARS: int = 24
    DRAG_STEPS: int = 18
    CONFIRM_DESTRUCTIVE: bool = True
    CONFIRM_TIMEOUT_SEC: float = 30.0

    # ------------------------------------------------------------------- routing
    ESCALATE_AFTER_NO_CHANGE: int = 2
    REASONING_WORD_THRESHOLD: int = 22
    REASONING_KEYWORDS: tuple[str, ...] = (
        "then", "after that", "afterwards", "next,", "for each", "for every",
        "each of", "all of", "copy", "paste", "move it to", "compare", "between",
        "across", "from one", "into the", "summarize", "summarise", "research",
        "organize", "organise", "plan", "step by step", "workflow", "multiple",
        "both", "every ", "until", "and also", "think:",
    )

    # -------------------------------------------------------------- task limits
    MAX_TURNS: int = 25
    MAX_TASK_SECONDS: int = 180

    # ------------------------------------------------------------------ hotkeys
    HOTKEY_VOICE: str = "ctrl+shift+space"
    HOTKEY_TEXT: str = "ctrl+shift+enter"
    HOTKEY_KILL: str = "esc+esc"
    KILL_WINDOW_MS: int = 400

    # ------------------------------------------------------------------ overlay
    OVERLAY_POSITION: str = "bottom_center"
    OVERLAY_ACCENT: str = "#FF8A4C"
    OVERLAY_AUTOHIDE_SEC: float = 4.0
    # The capsule's look: refined | glow (rainbow ring) | edge (screen-edge glow) | island (top) | swarm
    OVERLAY_STYLE: str = "refined"
    # "split": your words and Skyfall's replies in a bar at the top of the screen, and marks pinned to the
    # things Skyfall acts on or points at (the capsule keeps a short status). "capsule": all in the capsule.
    TEXT_SURFACES: str = "split"
    # On-screen marks: "smart" (highlights where Skyfall acts, notes only when they add something, and
    # pointing when you ask "show me / where is"), "asked" (only when you ask), "off".
    MARKS_MODE: str = "smart"
    # Before clicking Send / Post / Reply / Submit: a countdown card by the button; Esc or the mouse cancels.
    REVIEW_SENDS_S: float = 3.0           # 0 = off
    # How Skyfall paces its actions: "fast", "balanced" (default) or "deliberate" (slower, easy to follow).
    ACTION_SPEED: str = "balanced"
    TEXT_SCALE: float = 1.0               # size of the top bar and mark text ("make the text bigger")
    # Start acting at a pause while you're still talking (needs live captions). Costs extra requests when you
    # change your mind mid-sentence, and can start the wrong thing, so it is off unless you turn it on.
    EARLY_START: bool = False

    # ---------------------------------------------- speed, accuracy and safety options (Settings > Advanced)
    # Each can be switched in Settings and takes effect at once where the code reads it through
    # config.flag(cfg, "NAME") (a few say "after restart"). Things that are required for safety or
    # correctness have no switch: the stale-control re-check before acting, stopping a batch at its first
    # failure, blacking out password fields in screenshots, and treating control names as untrusted text.
    SETTLE_MODE: str = "adaptive"         # adaptive: look again once the screen is still. fixed: old waits
    NOOP_DETECTION: bool = True           # tell Claude when an action changed nothing on screen
    PRUNE_BATCHING: bool = True           # drop old screenshots in batches so more of the chat stays cached
    UIA_PATTERNS: bool = False            # experimental: press / toggle / set value through Windows' own
    #                                       accessibility actions instead of a mouse click, where possible
    ZOOM_ACTION: bool = True              # let Claude look at a small area at full detail
    SCREENSHOT_DETAIL: str = "standard"   # standard: today's size. efficient: smaller (fewer tokens)
    OCR_FALLBACK: str = "off"             # off | auto: read text on screen when Windows gives few controls
    END_OF_TURN: str = "classic"          # classic: fixed silence. smart: also asks a small model if you're done
    SPECULATIVE_DECODE: bool = True       # start transcribing at a short pause; discard if you go on
    QUICK_END: bool = True                # a complete "volume up" / "next" / "stop" ends the turn at once
    ADAPTIVE_NOISE_FLOOR: bool = True     # hands-free: the speech threshold follows the room's noise
    CAPTION_ENGINE: str = "parakeet"      # parakeet | moonshine (lighter live captions; needs a download)
    FUZZY_APP_NAMES: bool = True          # fix misheard app names against your Start-menu apps
    ECHO_TEXT_DROP: bool = True           # ignore speech that matches what Skyfall just said
    SPEECH_CANCEL_WORDS: bool = True      # "stop" cancels a task; other speech during it adjusts it
    TYPED_TEXT_GUARD: bool = True         # ask before typing risky commands (rm -rf, curl | sh, ...)
    INJECTION_GUARD: bool = True          # ask before acting when on-screen text tries to give orders
    PAGE_TEXT_SCAN: bool = True           # also read the page's own text (UI Automation) for the injection check
    LESSONS_MEMORY: bool = True           # short per-app notes from mistakes, shown to Claude
    TIMING_LOG: bool = True               # local log of how long each action takes
    CONTROL_SERVER: bool = False          # let other tools (Claude Code...) drive Skyfall, with confirmations
    CONTROL_SERVER_PORT: int = 8765
    CONTROL_SERVER_DRY_RUN: bool = True   # connected tools only see what Skyfall would do, until this is off
    LOCAL_MODEL: str = "off"              # off | ollama: a small model on your PC for simple commands
    LOCAL_MODEL_NAME: str = "qwen3:4b"
    LOCAL_MODEL_URL: str = "http://127.0.0.1:11434"
    OVERLAY_IDLE_HANDLE: bool = True      # slim resting handle at the screen edge while idle

    # -------------------------------------------------------------- logging
    LOG_DIR: str = "logs"
    KEEP_SESSIONS: int = 5
    DEBUG_SAVE_FRAMES: bool = False
    LOG_LEVEL: str = "INFO"

    # Populated by resolve_hardware(); not meant to be set by hand.
    GPU_NAME: str = field(default="", compare=False)

    # ------------------------------------------------------------------ helpers
    def validate(self) -> None:
        problems: list[str] = []

        def need(cond: bool, msg: str) -> None:
            if not cond:
                problems.append(msg)

        need(self.FAST_EFFORT in _EFFORTS, f"FAST_EFFORT must be one of {_EFFORTS}")
        need(self.REASONING_EFFORT in _EFFORTS, f"REASONING_EFFORT must be one of {_EFFORTS}")
        need(self.STATIC_CACHE_TTL in ("5m", "1h"), "STATIC_CACHE_TTL must be '5m' or '1h'")
        need(1024 <= self.MAX_OUTPUT_TOKENS <= 128000, "MAX_OUTPUT_TOKENS out of range")
        need(256 <= self.TARGET_LONG_EDGE <= 2576, "TARGET_LONG_EDGE must be 256..2576")
        need(0 <= self.WEBP_QUALITY <= 100, "WEBP_QUALITY must be 0..100")
        need(0 <= self.WEBP_METHOD <= 6, "WEBP_METHOD must be 0..6")
        need(1 <= self.CAPTURE_FPS <= 240, "CAPTURE_FPS must be 1..240")
        need(0 <= self.CAPTURE_IDLE_FPS <= self.CAPTURE_FPS, "CAPTURE_IDLE_FPS must be 0..CAPTURE_FPS")
        need(self.SETTLE_DIFF_THRESHOLD > 0, "SETTLE_DIFF_THRESHOLD must be > 0")
        need(5 <= self.SETTLE_POLL_MS <= 500, "SETTLE_POLL_MS must be 5..500")
        need(self.SETTLE_STABLE_POLLS >= 1, "SETTLE_STABLE_POLLS must be >= 1")
        need(0.1 <= self.SETTLE_TIMEOUT_SEC <= 10, "SETTLE_TIMEOUT_SEC must be 0.1..10")
        need(self.GPU_DIFF_STRIDE >= 1 and self.CPU_DIFF_STRIDE >= 1, "diff strides must be >= 1")
        need(1 <= self.UIA_MAX_DEPTH <= 20, "UIA_MAX_DEPTH must be 1..20")
        need(1 <= self.UIA_MAX_ELEMENTS <= 400, "UIA_MAX_ELEMENTS must be 1..400")
        need(self.UIA_BUDGET_MS <= self.UIA_HARD_TIMEOUT_MS, "UIA_BUDGET_MS must be <= UIA_HARD_TIMEOUT_MS")
        need(self.MAX_HISTORY_IMAGES >= 1, "MAX_HISTORY_IMAGES must be >= 1")
        need(0 <= self.ACTION_STEP_DELAY_MS <= 2000, "ACTION_STEP_DELAY_MS must be 0..2000")
        need(self.TYPE_CHUNK_CHARS >= 1, "TYPE_CHUNK_CHARS must be >= 1")
        need(self.MAX_TURNS >= 1 and self.MAX_TASK_SECONDS >= 5, "task limits too small")
        need(self.AUDIO_SAMPLE_RATE == 16000, "speech models expect AUDIO_SAMPLE_RATE = 16000")
        need(self.AUDIO_MAX_SECONDS > 0 and 0 <= self.AUDIO_MIN_MS < self.AUDIO_MAX_SECONDS * 1000,
             "invalid recording duration limits")
        need(self.AUDIO_PREROLL_MS >= 0 and self.AUDIO_POSTROLL_MS >= 0, "audio padding cannot be negative")
        need(self.KEEP_SESSIONS >= 1, "KEEP_SESSIONS must be >= 1")
        need(self.STT_ENGINE in ("parakeet", "parakeet-int8", "whisper"),
             "STT_ENGINE must be parakeet, parakeet-int8 or whisper")
        need(self.REPLY_STYLE in ("recap", "brief", "detailed"), "REPLY_STYLE must be recap or brief")
        need(0.5 <= self.TTS_SPEED <= 2.0, "TTS_SPEED must be between 0.5 and 2.0")
        need(0 <= self.HANDS_FREE_FOLLOWUP_S <= 600, "HANDS_FREE_FOLLOWUP_S must be 0..600")
        need(any(ch.isalpha() for ch in self.HANDS_FREE_WAKE_WORD), "HANDS_FREE_WAKE_WORD needs letters")
        need(self.AUDIO_DUCK_MODE in ("auto", "mute", "lower", "off"),
             "AUDIO_DUCK_MODE must be auto, mute, lower or off")
        need(self.OVERLAY_STYLE in ("refined", "glow", "edge", "island", "swarm", "orb"),
             "OVERLAY_STYLE must be refined, glow, edge, island, swarm or orb")
        need(self.TEXT_SURFACES in ("split", "capsule"), "TEXT_SURFACES must be split or capsule")
        need(self.MARKS_MODE in ("smart", "asked", "off"), "MARKS_MODE must be smart, asked or off")
        need(0 <= self.REVIEW_SENDS_S <= 10, "REVIEW_SENDS_S must be 0..10")
        need(self.ACTION_SPEED in ("fast", "balanced", "deliberate"),
             "ACTION_SPEED must be fast, balanced or deliberate")
        need(0.75 <= self.TEXT_SCALE <= 2.0, "TEXT_SCALE must be 0.75..2.0")
        need(self.SETTLE_MODE in ("adaptive", "fixed"), "SETTLE_MODE must be adaptive or fixed")
        need(self.MAX_HISTORY_IMAGES <= 6, "MAX_HISTORY_IMAGES must be <= 6")
        need(self.SCREENSHOT_DETAIL in ("standard", "efficient"), "SCREENSHOT_DETAIL must be standard or efficient")
        need(self.OCR_FALLBACK in ("off", "auto"), "OCR_FALLBACK must be off or auto")
        need(self.END_OF_TURN in ("classic", "smart"), "END_OF_TURN must be classic or smart")
        need(self.CAPTION_ENGINE in ("parakeet", "moonshine"), "CAPTION_ENGINE must be parakeet or moonshine")
        need(self.LOCAL_MODEL in ("off", "ollama"), "LOCAL_MODEL must be off or ollama")
        need(1024 <= self.CONTROL_SERVER_PORT <= 65535, "CONTROL_SERVER_PORT must be 1024..65535")
        need(self.OVERLAY_POSITION in ("top_center", "bottom_center", "bottom_right"),
             "OVERLAY_POSITION must be top_center, bottom_center or bottom_right")
        need(self.HOTKEY_KILL.lower() in ("esc+esc", "escape+escape"), "HOTKEY_KILL only supports 'esc+esc'")
        parts = [p.strip() for p in self.HOTKEY_TEXT.lower().split("+") if p.strip()]
        need(len(parts) >= 2, "HOTKEY_TEXT needs at least one modifier and one key")
        try:
            from os_control import parse_talk_binding  # noqa: PLC0415 - avoids a heavy import at module load

            parse_talk_binding(self.HOTKEY_VOICE)
        except ValueError as exc:
            need(False, f"HOTKEY_VOICE: {exc}")
        if problems:
            raise ValueError("Invalid Claude-Skyfall configuration:\n  - " + "\n  - ".join(problems))

    def summary(self) -> dict[str, Any]:
        return {
            "backend": f"GPU ({self.GPU_NAME})" if self.USE_GPU else "CPU",
            "fast_model": f"{self.FAST_MODEL} (effort {self.FAST_EFFORT})",
            "reasoning_model": f"{self.REASONING_MODEL} (effort {self.REASONING_EFFORT})",
            "speech": ("Parakeet TDT 0.6B v2" + (" int8" if self.STT_ENGINE == "parakeet-int8" else "")
                       if self.STT_ENGINE.startswith("parakeet") else
                       f"Whisper {self.WHISPER_MODEL_GPU} / {self.WHISPER_COMPUTE_GPU}" if self.USE_GPU
                       else f"Whisper {self.WHISPER_MODEL_CPU} / {self.WHISPER_COMPUTE_CPU}"),
            "voice": f"Kokoro {self.TTS_VOICE} x{self.TTS_SPEED}" if self.SPEAK_RESULTS else "off",
            "image": f"{self.TARGET_LONG_EDGE}px WebP q{self.WEBP_QUALITY} m{self.WEBP_METHOD}",
            "limits": f"{self.MAX_TURNS} turns / {self.MAX_TASK_SECONDS}s",
            "hotkeys": f"voice {self.HOTKEY_VOICE} | text {self.HOTKEY_TEXT} | stop {self.HOTKEY_KILL}",
        }


def _coerce(raw: str, current: Any) -> Any:
    if isinstance(current, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, tuple):
        return tuple(p.strip() for p in raw.split(",") if p.strip())
    return raw


def _env_overrides(base: SkyfallConfig) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for f in dataclasses.fields(base):
        raw = os.environ.get(f"SKYFALL_{f.name}")
        if raw is None:
            continue
        try:
            overrides[f.name] = _coerce(raw, getattr(base, f.name))
        except ValueError as exc:
            raise ValueError(f"SKYFALL_{f.name}={raw!r} is not a valid {type(getattr(base, f.name)).__name__}") from exc
    return overrides


def resolve_hardware(cfg: SkyfallConfig) -> SkyfallConfig:
    """Downgrade to the CPU path (with a loud warning) if CUDA cannot be used."""
    if not cfg.USE_GPU:
        return cfg
    try:
        import torch  # noqa: PLC0415 - optional heavy import, only on the GPU path
    except ImportError:
        log.warning("USE_GPU=True but PyTorch is not installed - falling back to the CPU pipeline. "
                    "Install the CUDA 12.8 wheel (see requirements.txt).")
        return dataclasses.replace(cfg, USE_GPU=False)

    if not torch.cuda.is_available():
        log.warning("USE_GPU=True but torch.cuda.is_available() is False (torch %s, built for CUDA %s) - "
                    "falling back to the CPU pipeline.", torch.__version__, torch.version.cuda)
        return dataclasses.replace(cfg, USE_GPU=False)

    try:
        device = torch.device(cfg.CUDA_DEVICE)
        index = device.index if device.index is not None else 0
        major, minor = torch.cuda.get_device_capability(index)
        name = torch.cuda.get_device_name(index)
        arch = f"sm_{major}{minor}"
        built_for = torch.cuda.get_arch_list()
        if built_for and arch not in built_for and f"compute_{major}{minor}" not in built_for:
            log.warning("GPU %s is %s but this PyTorch build only has kernels for %s. "
                        "Install torch from https://download.pytorch.org/whl/cu128 - falling back to CPU.",
                        name, arch, ", ".join(built_for))
            return dataclasses.replace(cfg, USE_GPU=False)
        # A tiny kernel launch catches broken drivers before the capture loop does.
        probe = torch.ones(8, device=device, dtype=torch.float16) * 2
        torch.cuda.synchronize(device)
        if float(probe.sum().item()) != 16.0:
            raise RuntimeError("CUDA probe kernel returned a wrong result")
    except Exception as exc:  # noqa: BLE001 - any CUDA failure means "use CPU"
        log.warning("CUDA initialisation failed (%s) - falling back to the CPU pipeline.", exc)
        return dataclasses.replace(cfg, USE_GPU=False)

    log.info("GPU pipeline enabled on %s (%s, CUDA %s).", name, arch, torch.version.cuda)
    return dataclasses.replace(cfg, GPU_NAME=f"{name} {arch}")


def _file_overrides(base: SkyfallConfig) -> dict[str, Any]:
    """Values saved from the Settings window (lowest precedence after the defaults)."""
    try:
        from user_settings import load_settings  # noqa: PLC0415 - avoids a cycle at import time
    except ImportError:
        return {}
    known = {f.name: getattr(base, f.name) for f in dataclasses.fields(base)}
    out: dict[str, Any] = {}
    saved = load_settings()
    if saved.get("REPLY_STYLE") == "detailed":
        saved["REPLY_STYLE"] = "recap"           # renamed: the old one-sentence style is now the recap
    for name, value in saved.items():
        if name not in known or name == "GPU_NAME":
            continue
        current = known[name]
        if isinstance(current, bool) and isinstance(value, bool):
            out[name] = value
        elif isinstance(current, bool):
            continue
        elif isinstance(current, (int, float)) and isinstance(value, (int, float)):
            out[name] = type(current)(value)
        elif isinstance(current, str) and isinstance(value, str):
            out[name] = value
        else:
            log.warning("ignoring setting %s=%r (wrong type)", name, value)
    return out


# Live values from the Settings window: a switch takes effect at once without rebuilding the (frozen) config.
OVERRIDES: dict[str, Any] = {}


def set_live(name: str, value: Any) -> None:
    """Settings calls this when a switch is flipped; code reads it back through flag()."""
    OVERRIDES[name] = value


def flag(cfg: SkyfallConfig, name: str) -> Any:
    """A setting's current value: a live change from Settings, else what the config was started with."""
    if name in OVERRIDES:
        return OVERRIDES[name]
    return getattr(cfg, name)


def load_config(**overrides: Any) -> SkyfallConfig:
    """Defaults < Settings window (settings.json) < SKYFALL_* environment < command line."""
    base = SkyfallConfig()
    saved = _file_overrides(base)
    merged = {**saved, **_env_overrides(base), **overrides}
    cfg = dataclasses.replace(base, **merged) if merged else base
    try:
        cfg.validate()
    except ValueError as exc:
        if not saved:
            raise
        # A bad value in settings.json must never stop Skyfall from starting.
        log.warning("ignoring saved settings (%s)", exc)
        merged = {**_env_overrides(base), **overrides}
        cfg = dataclasses.replace(base, **merged) if merged else base
        cfg.validate()
    return resolve_hardware(cfg)
