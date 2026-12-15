# Claude-Skyfall

A low-latency, voice-or-text desktop agent for Windows 11, powered by Claude.
Hold **Ctrl+Shift+Space** and say *"open Edge and check the weather in Pune"*.
Skyfall captures the screen while you are still talking, transcribes your speech on your GPU, and sends Claude
the screenshot, the Windows UI Automation element table and your command in one request. It then executes the
returned action batch with exact, DPI-correct clicks.

![Overlay states](docs/overlay_states.png)

| Hotkey | Action |
|---|---|
| **Ctrl+Shift+Space** (hold) | Talk. Release to send. |
| **Ctrl+Shift+Enter** | Open the command bar and type a command. |
| **Esc Esc** (within 400 ms) | Kill switch: stops the task immediately and releases any held keys or buttons. |
| **Enter / Esc** | Allow / deny while a confirmation card is showing. |

---

## Install (Windows 10 2004+ / Windows 11, Python 3.11+)

```powershell
# 1. PyTorch: GPU path (RTX 50-series Blackwell / sm_120 needs CUDA 12.8 wheels)
pip install torch --index-url https://download.pytorch.org/whl/cu128
#    ...or CPU only:
# pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2. Everything else
pip install -r requirements.txt

# 3. Claude credentials
ant auth login          # browser sign-in (recommended); or: setx ANTHROPIC_API_KEY sk-ant-...

# 4. Run
python main.py
```

On first launch, faster-whisper downloads its speech model (`large-v3-turbo` on GPU, `small.en` on CPU). The
terminal prints a banner with the resolved backend, the detected monitors and the DPI mode.

```text
python main.py --cpu                 # force the CPU pipeline (USE_GPU=False)
python main.py --debug-frames        # save annotated screenshots for every turn
python main.py --no-voice            # command bar only
python main.py --run "open notepad and type hello"   # one-shot
```

Any config field can be overridden with an environment variable such as `set SKYFALL_MAX_TURNS=40` or
`set SKYFALL_USE_GPU=0`.

To control **elevated** windows (Task Manager, installers, admin terminals), run Skyfall from an elevated
terminal. Windows blocks input from a non-elevated process into elevated windows (UIPI). Skyfall detects this
and reports it instead of failing silently.

---

## Architecture

```text
 hotkey down ──► VoiceCommandListener ──► mic ring buffer (300 ms pre-roll, stream always open)
      │                                         │ release
      └─► speculative observe() ─────┐          ▼
                                     │    faster-whisper (CUDA FP16 / CPU INT8)
                                     ▼          │ transcript
 FrameGrabber (dxcam 30 FPS ─► mss fallback)    ▼
      │ ring buffer            SkyfallAgent.run_task ─── HTTP/2 stream ──► Claude
      ▼                               │  ▲                (Haiku 5.5 / Sonnet 5.5)
 settle (MAE on strided frames)       │  │ tool_use: execute_actions{actions[], stop_condition}
 resize (CUDA / Pillow) + WebP        ▼  │
 UiaWalker (COM thread, BFS) ──► Observation ◄── ActionExecutor (SendInput, safety gate)
```

| File | Responsibility |
|---|---|
| `config.py` | Frozen, validated `SkyfallConfig`; GPU auto-detection including the sm_120 wheel check; `SKYFALL_*` env overrides. |
| `os_control.py` | Per-Monitor-V2 DPI awareness at import; 64-bit `SendInput` structs; virtual-desktop absolute coordinates (negative-coordinate monitors); window and focus helpers; the low-level keyboard hook for hotkeys and the Esc-Esc kill switch. |
| `perception.py` | dxcam capture thread (30 FPS while active, 2 FPS idle) with mss fallback during UAC / Ctrl+Alt+Del; motion settlement; CUDA (`F.interpolate`, pinned memory) or NumPy / Pillow resize; WebP encode; bounded UI Automation walk. |
| `voice_input.py` | Always-open 16 kHz mic stream with pre-roll; hold-to-talk; speculative capture at t=0; faster-whisper with automatic GPU-to-CPU fallback. |
| `agent.py` | HTTP/2 client; prompt caching; rolling image pruning; Haiku/Sonnet routing; pydantic-validated action batches; UIA-first target resolution; confirmation of destructive actions. |
| `overlay.py` | PySide6 dark-glass overlay. Never takes focus and is excluded from screen capture. Includes the tray icon. |
| `telemetry.py` | Per-turn HUD line, task summary table, `logs/session_*/trace.jsonl` and annotated frames. |
| `main.py` | Wiring, lifecycle and CLI flags. |

### Where the speed comes from

1. **Motion-settled capture.** After each batch, frames are diffed every 20 ms (MAE on a 4x or 8x strided view).
   An instant menu settles in about 40–80 ms and a heavy page in about 800 ms. No fixed sleeps. DXGI only
   delivers a frame when something changed, so "no new frame" counts as stillness.
2. **Zero-bounce GPU pipeline.** Frames are uploaded through a pinned host buffer, diffed and
   antialias-downscaled on CUDA, and only the 1568 px result comes back for WebP encoding. The CPU path offers
   the same API.
3. **Hybrid grounding.** Claude gets the screenshot plus up to 75 UIA elements with exact native centres, and
   targets them by id (`"element_id": "e12"`). For anything the accessibility tree lacks, it gives screenshot
   pixels (`"source": "vision"`), which Python maps back to native pixels.
4. **No hidden resize.** Screenshots are sized (`fit_image_size`) so the API never rescales them. A 4K monitor
   becomes exactly 1568×882, so one scale factor per axis is the whole coordinate transform.
5. **Speculative capture.** The screen and UIA tree are captured the moment the hotkey goes down, while you
   speak or type. If the screen changes before you finish, Skyfall detects it and re-captures.
6. **Batching.** One `execute_actions` call carries `[click, type, enter]` up to the next point where Claude
   needs to look.
7. **Transport and caching.** HTTP/2 with TCP_NODELAY, the connection pre-opened at startup, tools and system
   prompt cached for 1 h and pre-warmed, automatic caching for the conversation, and only the newest 2
   screenshots kept in history.

### Model routing

- Every turn uses **`claude-haiku-5-5`** (effort `low`) by default.
- Turn 0 goes to **`claude-sonnet-5-5`** (effort `medium`) when the command looks multi-step: *then, copy,
  paste, compare, for each, …*, a `think:` prefix, or 22+ words.
- The next turn escalates to Sonnet after **2 consecutive batches with no screen change**, or when Claude sets
  `escalate_to_sonnet: true`.
- Sonnet requests enable Anthropic's server-side refusal fallback (`fallbacks: "default"`). Haiku 5.5 has no
  server-side fallback; a refusal there ends the task with a message.

### Image pruning and thinking blocks

Haiku 5.5 and Sonnet 5.5 check that earlier turns are unchanged before they reuse earlier reasoning ("thinking")
blocks. Replacing old screenshots with `[Older screenshot pruned]` counts as such an edit. Every request
therefore sends `thinking.block_binding.prefix_mismatch_behavior = "drop_block"`: affected thinking blocks are
dropped instead of the request failing. The HUD reports how many were dropped each turn. To keep more history,
raise `MAX_HISTORY_IMAGES`.

### Safety

- Shift+Delete, Alt+F4, the Delete key outside text fields, clicks on controls named
  Delete / Remove / Uninstall / Format / Discard / Don't save / Reset, and Close on an unsaved window all pause
  for **Allow (Enter) / Deny (Esc)** in the overlay. A denial is never retried. With no answer, the action is
  denied after 30 s.
- Each command is limited to 25 turns and 3 minutes. Then Skyfall pauses and asks; saying "continue" resumes
  the same conversation.
- Injection is held back while you still physically hold Ctrl/Shift/Alt/Win.
- Text typed into password fields is redacted in `trace.jsonl`.
- The system prompt tells Claude to treat on-screen text as data, never as instructions.
- The overlay is excluded from capture (`WDA_EXCLUDEFROMCAPTURE`), so Claude never sees it.

---

## Telemetry

Each turn prints one line:

```text
 T02  haiku-5-5    │ Settle     84ms │ Encode   6.2ms │ UIA  21.4ms (41) │ TTFT    612ms │ API  1.43s │ Exec    210ms │ Cache  91.3% │ 3 act
```

`logs/session_<timestamp>/trace.jsonl` records every turn: timings, model and routing reason, tokens, cache hit,
UIA element count, executed actions and dropped thinking blocks. Only the newest 5 sessions are kept. With
`DEBUG_SAVE_FRAMES = True` (or `--debug-frames`), `<task>_turn_XX_annotated.webp` shows crosshairs at the exact
targets on the frame Claude saw. Use it to verify multi-monitor and DPI alignment.

---

## Tests

```powershell
python -m pytest -q
```

These tests run on any OS. They cover:

- coordinate maths, including negative-coordinate 4K monitors;
- image sizing against the API resize rules;
- action validation, the risk gate, routing and history pruning;
- an **offline end-to-end agent loop** that replays real Messages-API SSE streams through a mock transport,
  with no network and no API key.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Banner says `backend CPU` on an RTX 50-series GPU | Install torch from the `cu128` index (see above). Check that `torch.cuda.get_arch_list()` contains `sm_120`. |
| `faster-whisper ... on cuda failed` | CTranslate2 could not load CUDA 12 / cuDNN 9 or lacks Blackwell kernels. Skyfall falls back to CPU INT8 automatically. Upgrade `ctranslate2` for GPU speech. |
| Clicks land in the wrong place | Run with `--debug-frames` and inspect the annotated frames. Check the banner's `dpi awareness` reads `per-monitor-v2`. |
| `SendInput injected 0/…` | The target is elevated or a UAC prompt is up. Run Skyfall elevated, or handle the prompt yourself. |
| `Not signed in` | Run `ant auth login` or set `ANTHROPIC_API_KEY`. |
