# Claude-Skyfall

Claude-Skyfall lets you control Windows 10 and 11 by voice or text. Hold **Ctrl+Shift+Space**
to speak or press **Ctrl+Shift+Enter** to type. A small overlay shows what Skyfall is doing
and gives you the answer without switching away from your work.

[See example commands and results](#example-commands-and-results) · [Install](#install-windows-10-2004--windows-11) · [Settings](#settings) · [Troubleshooting](#troubleshooting)

**Install in one line.** Open PowerShell on Windows 10 2004+ / 11 and paste:

```powershell
irm https://raw.githubusercontent.com/piyush-v-patil/claude-skyfall/main/get.ps1 | iex
```

It sets up Python, the GPU or CPU pipeline, credentials and a desktop shortcut. Run it again to update.
For other ways to install, see [Install](#install-windows-10-2004--windows-11).

## Example commands and results

These screenshots show Skyfall’s own overlay with sample responses. The weather example
replays the [offline agent test](tests/test_agent_loop.py). The forecast is illustrative.

### “What’s the weather in Pune?”

This example uses Edge with direct web answers disabled. The green check marks the completed
click. The orange ring shows Skyfall typing the query. Pressing Enter is still queued.

<img src="docs/weather-progress.png" width="476" alt="Searching the weather. Address bar selected, typing weather in Pune, Enter pending.">

The counter tracks finished actions in the current batch. Click **Stop** to interrupt the task.
When the search finishes, the answer replaces the list of steps.

<img src="docs/weather-result.png" width="226" alt="Pune is 24 °C and sunny.">

### “Summarize the meeting notes on screen.”

Open the notes and ask for a summary. Click the result to copy it into a message or document.

<img src="docs/summary.png" width="532" alt="The team moved the launch to Friday. Maya will update the release notes by Thursday, and Sam will run the final checks on Friday morning.">

Hover over the result to show its controls. **Pin** keeps it visible until you close it or start
another task. **Expand** uses larger text and a wider card. Scroll with the mouse wheel to
read long answers. Click **Close** or right-click the card to dismiss it. To bring one back, choose **Show last result** from the tray menu.

### “Open my budget spreadsheet.”

<img src="docs/question.png" width="468" alt="Which budget should I open, personal or project?">

When Skyfall asks a question, speak or click **Reply** and type **“The project budget”** within five minutes
to continue the same task. You don’t need to repeat the original request.

### “Close Notepad.”

<img src="docs/confirmation.png" width="452" alt="Close this window? Draft in Notepad has unsaved changes. Deny with Esc or allow with Enter.">

With **Ask before risky actions** enabled, Skyfall pauses before sending **Alt+F4**.
Press **Esc** to keep the draft open or **Enter** to allow the close action. If you
don’t respond within 30 seconds, Skyfall denies the action.

### “Edit the title in this shared document.”

<img src="docs/unavailable.png" width="468" alt="This document is view-only. I can’t edit the title.">

The red cross means Skyfall couldn’t complete the request. In this example, get edit
access or open an editable copy before asking again. **Edit & retry** reopens your original
command. Review it and press **Enter** to run it again.

## Keyboard shortcuts

<details>
<summary>See the overlay states side by side</summary>

![Overlay states](docs/overlay_states.png)

</details>


| Hotkey | Action |
|---|---|
| **Push to talk** (hold; Ctrl+Shift+Space by default, any key, mouse button or mic switch in Settings) | Talk. Release to send. |
| **Ctrl+Shift+Enter** | Open the command bar and type a command. |
| **Esc Esc** (within 400 ms) | Kill switch: stops the task immediately and releases any held keys or buttons. |
| **Enter / Esc** | Allow / deny while a confirmation card is showing. |

---

## Install (Windows 10 2004+ / Windows 11)

**One line:** open PowerShell (Start menu, type *PowerShell*, then Enter) and paste:

```powershell
irm https://raw.githubusercontent.com/piyush-v-patil/claude-skyfall/main/get.ps1 | iex
```

This downloads Skyfall to `%LOCALAPPDATA%\Programs\Claude-Skyfall` and runs the installer described below.
To update, right-click the tray icon and choose **Check for updates...** (it reads **Update available** when there
is one), or run the same line again. Your `.venv`, settings and logs are kept. To pass installer options, use this form:

```powershell
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/piyush-v-patil/claude-skyfall/main/get.ps1))) -Cpu -Yes
```

**Or download it:**

<p align="center">
  <a href="https://github.com/piyush-v-patil/claude-skyfall/archive/refs/heads/main.zip">
    <img alt="Download Claude-Skyfall for Windows" src="https://img.shields.io/badge/Download%20for%20Windows-Claude--Skyfall-FF8A4C?style=for-the-badge&logo=windows&logoColor=white&labelColor=1E2030">
  </a>
</p>

1. Click **Download for Windows** above. You can also use **Code → Download ZIP**.
2. Extract the ZIP. Right-click it, choose **Extract All**, and pick a folder you will keep, such as `C:\Apps\Claude-Skyfall`.
3. Double-click **`install.bat`**.

The installer does everything else and is safe to run again; every step is idempotent:

| Step | What it does |
|---|---|
| Python | Finds Python 3.11+, or installs Python 3.12 per-user with `winget` (no admin needed). |
| Virtual env | Creates an isolated `.venv` inside the folder. Nothing is installed system-wide. |
| GPU | Detects your NVIDIA GPU and driver. On driver 570+ (needed for RTX 50-series / Blackwell sm_120) it installs PyTorch with CUDA 12.8; with no NVIDIA GPU it sets up the CPU pipeline and skips the 3 GB download. |
| Dependencies | `pip install -r requirements.txt` |
| Verify | Runs `tools/check_install.py`: imports every package, checks the GPU path, monitors and microphone, then downloads and warms up the speech model (Parakeet, 2.4 GB) and the voice (Kokoro, 120 MB). |
| Connect to Claude | Keeps an existing `ANTHROPIC_API_KEY` or browser sign-in. Otherwise it downloads the Anthropic CLI and signs you in with your browser, or lets you paste an API key (input hidden; saved to your Windows user environment, never to a file). This needs a Claude Console account (platform.claude.com). A Claude.ai or Claude Code subscription can't be used by other apps. If you skip this step, the Skyfall shortcut asks you to sign in when it starts. |
| Shortcuts | Adds **Claude-Skyfall** to the Desktop and the Start menu, then offers to launch it. |

After that, start Skyfall from the **Claude-Skyfall** shortcut. It runs quietly in the background, with no terminal
window. Its icon sits in the system tray (click **^** next to the clock): click it for **Settings**, or right-click it
for Stop, Logs and Quit. If Skyfall isn't connected to Claude yet, a sign-in window opens first.

Prefer to watch the live timing HUD? Start **`run.bat`** instead. It opens Skyfall with a terminal and passes extra
arguments on to `main.py`.

### Settings

Click the tray icon to open Settings. **Voice & audio** includes the microphone test.
**Performance** shows the loaded speech model and processor separately from your GPU preference.
Click **Refresh** to check again after a download. **Appearance** previews the overlay position.

<p align="center"><img alt="Settings window" src="docs/settings.png" width="826"></p>

<p align="center"><img alt="The five styles: listening, thinking and answering" src="docs/styles.png" width="760"></p>

<p align="center"><img alt="Screen-edge glow while listening, with a live caption" src="docs/style_edge.png" width="640"></p>

| Setting | What it does |
|---|---|
| Claude account | Shows whether Skyfall is connected and lets you sign in again or switch to an API key. |
| Voice input | Hold-to-talk on or off. Off: type commands only. |
| Hands-free | No key to hold: Skyfall notices when you start and stop talking (see [Real-time mode](#real-time-mode)). Start with the wake word, or just keep talking right after a reply. Talk over Skyfall to stop or redirect it. Applies at once; also in the tray menu. |
| Wake word, Follow-up time | The word that tells hands-free you're talking to Skyfall (default `Skyfall`; "hey"/"ok" in front is fine), and how long after Skyfall answers or asks something you can reply without it (default 10 s, starting once it has finished speaking). |
| Talk button | What you hold to talk. **Detect** learns your push-to-talk button: press and hold it and Skyfall recognises a key or key combo (USB mic buttons, foot pedals and Stream Decks usually send one, often F13-F24), a mouse button (4, 5 or middle), or a microphone's own push-to-talk switch, which only mutes the mic (Skyfall then starts when sound arrives from the mic and runs the command when it goes silent). **Reset** returns to Ctrl+Shift+Space. Applies at once. |
| Microphone | Which microphone to listen to. **Windows default** follows your sound settings. |
| Speech recognition | **Parakeet** (default): NVIDIA Parakeet TDT 0.6B v2 on GPU or CPU, 2.4 GB. **Parakeet compact**: 630 MB, slightly less accurate. **Whisper**: large-v3-turbo on the GPU. If Parakeet can't load, Skyfall uses Whisper. |
| Answer questions directly | Questions are answered and spoken without opening a browser: from Claude's own knowledge when the answer doesn't change (facts, definitions, maths), or with Claude's web search for current things (weather, news, prices, scores, opening hours). At most two searches per question; each search costs about 1 cent, more than the browser route (a step with a screenshot is about $0.0003 on Haiku) but much faster. Questions about what's on your screen still look at the screen. |
| Your location | Optional, for the weather and "near me": city and two-letter country code, e.g. `Pune, IN`. Your local time is always included. |
| Instant commands | Everyday commands run straight away on your PC (also "clear the marks" and "make the text bigger/smaller", which always work), with no wait for Claude and no API cost: open or switch to an app or website ("open Spotify", "switch to Chrome", "go to github.com"), close or minimise a window or tab, show the desktop, play/pause/next/previous, volume up/down/set/mute, lock the PC, and search the web or YouTube. For a combined command ("open Spotify and play focus music"), Skyfall opens the app at once and hands the rest to Claude. Anything else, and any window with unsaved work, goes to Claude as usual. |
| Live captions | Your words appear while you talk, in a steady dictation box like a chat app's: it keeps one width and grows a line at a time (up to three, newest at the bottom). Settled words are white; the last few, which may still change, are grey. Settled stretches are locked in at natural pauses so only the newest few seconds are re-read, and a new pass starts as soon as the last one has had an equal rest (updates about every 0.8 s on a 4-core PC, faster on more cores; uses up to about half the CPU while you speak, nothing otherwise). The full transcription still runs when you let go. |
| Test microphone | Records 4 seconds through the same path as a voice command and shows what Skyfall heard, whether your voice is too quiet or distorted, and whether audio was dropped. **Play** lets you hear the recording. |
| Custom words | Names, apps and jargon Skyfall should recognise, separated by commas (for example `Figma, Jira`). |
| Echo cancellation | Removes your PC's own sound from the microphone, so you can talk over videos, music and calls. Skyfall listens to the speaker mix (Windows loopback) and subtracts it with the WebRTC echo canceller. Nothing is recorded or sent anywhere. |
| While you talk | What happens to PC sound while you hold the talk key. **Automatic** (default) mutes it only when echo cancellation is not running; **Mute PC sound**, **Lower PC sound** or **Leave it** always apply. Sound comes back when you let go. |
| Filter background sound | Ignores music, videos and other non-speech audio the microphone picks up. |
| Ask before risky actions | Confirmation card before deletes, closing unsaved windows and similar actions. Paying, signing out and cancelling always ask first, whatever this says. |
| Review before sending | Before Skyfall clicks Send, Post, Reply or Submit, a card next to the button counts down (default 3 seconds). Press Esc, Stop or move the mouse to stop the send; the task ends there. Permanent deletes, payments and closing unsaved work keep the Allow / Deny card. **Off** sends at once. |
| Pause when you move the mouse | Your hand always wins: moving the mouse during a task pauses it at once (a soft chime, no notification). Say "continue" to pick up where it left off. Answering an Allow / Deny card with the mouse doesn't count. |
| Replies | **Short recap** (default): when a task is done Skyfall says, in a sentence or two, what it did and how it turned out, with the details that matter (the app, the file and where it is, what was sent to whom). Questions get the answer itself. **Just "Done"** keeps it to one word unless you asked something. |
| Sound when finished | A soft chime when a task is done (two rising notes), a different one when Skyfall needs your answer or OK (two falling notes), and a low one if something went wrong. It plays before the spoken recap, and also when speaking is off. |
| Notifications | A Windows notification when Skyfall is waiting for your OK on a risky action, and for results that can't show on screen: in game mode, or after a task that ran 45 s or more (you have probably looked away). Otherwise the result is already in the top bar and read aloud, so it isn't repeated as a notification. It also says a short line aloud: the answer, the question, or "Permanently delete? Press Enter to allow, or Escape to deny." Click a notification to see the full result again. Tasks you stopped yourself are not announced. |
| Read results aloud | Skyfall speaks what it did, or its question, with a local Kokoro voice. Pressing the talk key, Esc Esc or starting a new command stops it. Long answers: the start is read, the rest stays on screen. |
| Voice, Speed | Seven English voices (US and British) and four speeds. **Preview** plays a sample. These apply immediately. |
| GPU acceleration | Use the NVIDIA GPU for vision and speech. Shows which GPU is active, or that Skyfall fell back to the CPU. |
| Game mode | While a full-screen game or video is in front, the resting handle is hidden, and after 20 seconds Skyfall releases speech GPU memory. Hotkeys keep working; the model returns while you speak. |
| Style | How the capsule looks: **Refined** (graphite pill, default), **Glow ring** (a rainbow ring that turns faster as you speak), **Screen-edge glow** (the edges of your screen glow while you talk and while it works; click-through and never in Claude's screenshots), **Top island** (a black pill at the top of the screen with a spinner while working) **Swarm** (coloured particles that swarm while you talk, gather while it works and settle round the answer) or **Orb** (a glass orb that breathes at rest, swells with your voice, swirls while it thinks and leans toward the pointer while it works). |
| Where text appears | **Top bar and marks** (default): your words and Skyfall's replies in a bar at the top of the screen, and marks right where Skyfall acts or points (see [Marks where it matters](#marks-where-it-matters)). **Everything in the capsule**: the previous layout. Applies after a restart. |
| On-screen marks | **Smart** (default): a soft highlight on the control Skyfall acts on, a few words next to it only when they say something the top bar doesn't, and pointing instead of clicking when you ask "show me where…". **Only when I ask**: no highlights while it works, only pointing when you ask. **Off**. Say "clear the marks" or press Esc twice to remove them. |
| Text size | Size of the top bar and the marks. You can also say "make the text bigger", "smaller" or "reset the text size". Applies at once. |
| Position, Resting handle | Where the capsule appears, and the slim handle that waits at the screen edge (hover for the hotkeys, click to type). |
| Act while Claude is still writing | Each step runs the moment Claude has written it, instead of after the whole plan (default on). |
| Action speed | **Balanced** (default) runs steps at full speed. **Deliberate** pauses briefly before each click, with the highlight showing first, so you can follow and steer. **Fast** drops the short gaps between steps. |
| Start acting while I'm still talking | Off by default. At a pause while you're still talking, Skyfall starts on what you've said so far; anything you add goes in as a follow-up that adjusts it. It saves a moment only when you pause before letting go; a natural pause mid-sentence often starts it on the first half (in tests it did at 11 of 12 such pauses), which costs an extra request and can start the wrong thing. It reads the live captions, so turning it on turns them on too (and turning captions off turns it off). |
| Steps / Time per task | Limits for a single task. |
| Start with Windows | Launch Skyfall in the background when you sign in to Windows. |
| Share open windows and web address | With each screenshot Claude also gets the other open windows (title and app, front-most first, up to 10) and, in a browser, the page's address, so it can say "switch to the budget spreadsheet" and jump straight there (a focus_window action instead of Alt+Tab). Secret-looking parts of addresses (tokens, keys, codes) are replaced with "hidden". About 200 extra tokens a step. Off: only the screenshot and the window in front. |
| Save debug screenshots | Annotated screenshot of every step in the logs folder. |

Settings are saved to `%APPDATA%\Claude-Skyfall\settings.json` as you change them, and updates keep them. Some
settings need a restart: a **Restart now** bar appears when they do.

### Advanced settings

**Settings → Advanced** holds the switches for the speed, accuracy, voice, safety and extras options below. Each one
applies at once unless it says "restart"; experimental ones are marked. A few protections have **no switch because
they are required for safe, correct runs**: re-checking a control is still there right before Skyfall acts on it,
a batch of steps stops at the first step that fails, password fields are never read or sent to Claude, and
control names are cleaned before Claude sees them. Send, Delete, Pay and similar buttons always ask first.

| Option | Default | What it does |
|---|---|---|
| Wait for the screen to settle | Adaptive | After a click or key, Skyfall waits until the screen stops changing instead of a fixed pause: faster on quick clicks' follow-ups, safer on slow page loads. |
| Notice actions that did nothing | On | If an action changed nothing, Claude is told, and a task that repeats the same dead action four times stops with a plain message. |
| Use Windows' own button actions | Off (experimental) | Presses buttons, sets text and selects items through Windows accessibility instead of mouse clicks where the control supports it. |
| Clear old screenshots in batches | On | Prunes old screenshots every couple of steps instead of every step, which keeps Claude's cached prefix stable and trims tokens. |
| Let Claude zoom in | On | A `zoom` action returns a sharper crop of one area for small text. |
| Screenshot detail | Standard | **Efficient** sends 1280 px screenshots: fewer tokens, slightly less detail. |
| Read text on screen | Off (experimental) | Adds on-screen text from OCR for windows that expose no accessibility info. |
| Knowing when you've finished | Classic | **Smart** uses a small local model (8 MB, downloaded once) plus the words you said to decide you are done. Left off because it did not clearly beat the default in testing. |
| Transcribe at a short pause | On | Starts transcribing at a 0.2 s pause and keeps the result only if you did not carry on: about 0.65 s faster to start. |
| End at once on a complete short command | On | "Volume up", "mute", "next song" and similar run without waiting for the usual silence. "Open …" and "search …" never end early. |
| Adapt hands-free to the room | On | Tracks background noise so hands-free works in a noisy room. |
| Live caption engine | Parakeet (experimental) | **Moonshine** uses less CPU for the live captions but is less accurate; the wake word always uses Parakeet. |
| Fix misheard app names | On | "open crow" becomes "open Chrome" when one installed app is clearly the match. Claude still sees what you said. |
| Ignore Skyfall's own words | On | Drops microphone text that matches what Skyfall just said. |
| "Stop" cancels, other speech adjusts | On | A bare "stop", "cancel" or "never mind" cancels the task and silences speech; anything else said mid-task is a correction. "Stop the music" is still a normal command. |
| Ask before typing risky commands | On | Asks before typing commands such as `rm -rf` or `format` into a terminal. |
| Ask when the screen gives orders | On | If text on a page or window tells Skyfall to do something, it asks you first. Also reads the page text in Chrome and Edge (separate switch). |
| Remember lessons per app | On | Say "remember that in Excel …" to keep a note for an app; "forget the notes for Excel" removes them. Notes show in Settings with a Clear button. |
| Keep a timing log | On | A local file (`timings.jsonl`, rotated at 5 MB) of how long each phase took. Nothing is sent anywhere. |
| Let other tools control Skyfall | Off (experimental) | A local-only control server for tools that speak MCP. It needs a private token, only accepts requests from this PC, starts in dry-run mode (it reports what it would do), and cannot approve Skyfall's own safety prompts. |
| Local model for simple commands | Off (experimental) | Lets a small local Ollama model plan simple commands without calling Claude. |

Everything marked above was tested on Linux with a fake desktop and recorded speech; the Windows-only parts
(accessibility patterns, OCR, the microphone path, the Smart Turn download) have not run on a real Windows PC yet.

### Teach Skyfall your app names and shortcuts

With **Instant commands** enabled, open **Settings → Local commands**. Choose **Save commands**
after editing either list. These changes take effect immediately.

![Local commands settings with example shortcuts and voice corrections](docs/local-commands.png)

- **Correct a misheard name.** If Skyfall heard “open glob”, hover over the result, choose **Edit & retry**,
  change it to “open Claude” and press Enter. Skyfall saves `glob = claude` on this PC when it recognizes the
  destination. You can also add that line yourself. It applies to spoken launches only. Delete the line to forget it.
- **Review a close match.** If “open Spotfy” has one close Start menu match, Skyfall puts “Open Spotify”
  in the command bar. Press Enter to accept, edit the text, or press Escape to cancel.
- **Open a group.** Add `start work = chrome, spotify` and say or type “start work”. Use up to ten names
  per line. Skyfall checks every name before launching anything. It accepts installed apps, built-in shortcuts
  and known website names. For example, Claude opens claude.ai if the desktop app is unavailable.
- **Repeat a command.** Say “do that again” to repeat the latest successful action. App launches, groups,
  window focus, volume and media controls can repeat directly. Other actions and changed targets open for review.
  **Clear recent commands** empties the five-command session list. Session logs are separate.

These features use local matching and the existing app list. They add no model or API calls.
A correction applies after transcription, so the original words may still appear in live captions.

### Try NVIDIA Parakeet TDT V2

1. Run `install.bat` from the updated Skyfall folder. The installer adds ONNX Runtime for CUDA on supported NVIDIA systems.
2. Open **Settings → Voice & audio → Speech recognition**, choose **Parakeet (2.4 GB)** and select **Restart now**.
3. Wait for the first model download, then use **Test microphone**. Say “Open Claude” and check both the transcript and the **GPU** or **CPU** label. The test does not run the command.

| GPU acceleration | Parakeet behavior |
|---|---|
| On, CUDA available | Uses the NVIDIA GPU for the full model. |
| Off, or CUDA fails during startup | Uses the same full model on CPU. Choose Parakeet compact for the separate INT8 CPU model. |

Both versions transcribe English locally. Skyfall caches the
[ONNX conversion of NVIDIA’s model](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx)
from Hugging Face. Audio stays on your computer. Instant commands run locally. For desktop tasks handled by Claude, Skyfall sends the command text and screen context. **Filter background sound** works with both engines.
The environment override is `SKYFALL_STT_ENGINE=parakeet`.

### Installer options

```text
install.bat -Cpu          # force the CPU pipeline even with an NVIDIA GPU
install.bat -Yes          # no questions, accept the defaults
install.bat -SkipModels   # don't pre-download the speech model
install.bat -NoShortcut   # no Desktop / Start-menu shortcuts
install.bat -DryRun       # show every step without changing anything
install.bat -Uninstall    # remove .venv and the shortcuts (your logs stay)
```

> The one-line install needs the repository to be public. While it is private, use the download button while
> signed in to GitHub.

<details>
<summary>Manual install</summary>

```powershell
python -m venv .venv
.venv\Scripts\activate

# 1. PyTorch: GPU path (RTX 50-series Blackwell / sm_120 needs CUDA 12.8 wheels)
pip install torch --index-url https://download.pytorch.org/whl/cu128
#    CPU only: skip torch entirely and run with --cpu

# 2. Everything else
pip install -r requirements.txt
# Optional for Parakeet on NVIDIA. Keep CUDA separate from Whisper's CPU ONNX package.
python -m pip install --target .venv\ort-cuda --upgrade --no-deps onnxruntime-gpu==1.23.2
python -m pip install "nvidia-cuda-runtime-cu12~=12.0" "nvidia-cufft-cu12~=11.0"   # its CUDA runtime DLLs

# 3. Claude credentials
ant auth login          # browser sign-in (recommended); or: setx ANTHROPIC_API_KEY sk-ant-...

# 4. Check, then run
python tools\check_install.py
python main.py
```

</details>

When Whisper is selected, faster-whisper downloads its speech model (`large-v3-turbo` on GPU, `small.en` on CPU). The
terminal prints a banner with the resolved backend, the detected monitors and the DPI mode.

```text
python main.py --cpu                 # force the CPU pipeline (USE_GPU=False)
python main.py --debug-frames        # save annotated screenshots for every turn
python main.py --no-voice            # command bar only
python main.py --run "open notepad and type hello"   # one-shot
```

Any config field can also be set with an environment variable such as `set SKYFALL_MAX_TURNS=40` or
`set SKYFALL_USE_GPU=0`. Precedence: defaults < Settings window < environment < command-line flags.

To control **elevated** windows (Task Manager, installers, admin terminals), run Skyfall from an elevated
terminal. Windows blocks input from a non-elevated process into elevated windows (UIPI). Skyfall detects this
and reports it instead of failing silently.

---

## Architecture

```text
 hotkey down ──► VoiceCommandListener ──► mic ring buffer (600 ms pre-roll, 300 ms right after Skyfall spoke; stream always open)
                                                │ release
                                                ▼
                                      Whisper or Parakeet (GPU / CPU)
                                                │ transcript or typed command
                                                ▼
                                      Instant commands ──► local action or review
                                                │ other tasks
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
| `perception.py` | dxcam capture thread (30 FPS while observing, off while idle) with mss fallback during UAC / Ctrl+Alt+Del; motion settlement; CUDA (`F.interpolate`, pinned memory) or NumPy / Pillow resize; WebP encode; bounded UI Automation walk. |
| `voice_input.py` | Always-open 16 kHz mic stream with pre-roll; hold-to-talk and hands-free turns; Whisper or Parakeet with GPU-to-CPU fallback at startup. |
| `hands_free.py` | Hands-free listening: a cheap local speech detector (start and end of a turn, robust to clicks and music) and who-is-it-for logic (wake word, follow-up window, conversation session, mute). |
| `subtitles.py` | The top text bar: a status word plus your live words, Skyfall's intent while it works, and its reply paced to reading speed. Click-through and kept out of screenshots. |
| `marks.py` | On-screen marks: the highlight on the control Skyfall acts on, short notes and numbered points next to an element (guide mode and answers), and the countdown card before a send. Small click-through windows, kept out of screenshots, placed beside the element (never over it) and kept aligned as its window moves. |
| `agent.py` | HTTP/2 client; prompt caching; rolling image pruning; Haiku/Sonnet routing; pydantic-validated action batches; UIA-first target resolution; confirmation of destructive actions. |
| `overlay.py` | PySide6 capsule overlay: resting handle, voice-reactive waveform, action card, confirmations. Never takes focus and is excluded from screen capture. Includes the tray icon. |
| `settings_window.py` | Tray **Settings** window and the **Connect to Claude** sign-in dialog. |
| `echo_cancel.py` | Echo cancellation: speaker loopback capture plus the WebRTC echo canceller, applied to every microphone block. |
| `updater.py` | Tray update check (compares the installed commit with GitHub) and the in-place update. |
| `speech_output.py` | Speaking: downloads and verifies the Kokoro voice (always on the CPU), turns results into speakable text, and synthesises it sentence by sentence while one continuous audio stream plays it (interruptible). |
| `audio_duck.py` | Mutes or lowers PC sound while you hold the talk key, and always puts it back (even after a crash). |
| `user_settings.py` | `settings.json`, start-with-Windows, and the sign-in helpers (finds or downloads the Anthropic CLI, runs the browser sign-in with no console). |
| `skyfall.pyw` | Console-less launcher used by the shortcut (`pythonw.exe`); output goes to `logs/console.log`. |
| `telemetry.py` | Per-turn HUD line, task summary table, `logs/session_*/trace.jsonl` and annotated frames. |
| `main.py` | Wiring, lifecycle, CLI flags, single-instance guard, restart. |

### Where the speed comes from

- **No AI at all for everyday commands.** Opening and switching apps, windows, media keys, volume and web
  searches are recognised from the words and done locally in well under a second; Start-menu apps launch
  directly (cached list), and an app that is already open is brought to the front.
- **No extra turn to say "Done".** When Claude marks its last batch `final`, Skyfall ends the task itself once
  every action succeeded and the screen changed as expected, instead of sending another screenshot back just to
  hear "Done." (about one model round trip saved on simple commands). Anything unexpected goes back to Claude.
- **Release only waits when it must.** The 0.3 s after you let go of push to talk is only spent when you were
  still speaking at that moment; and the final transcription never waits behind a live-caption pass. Measured on
  a 3-second command: release-to-text 604 ms -> 360 ms without captions, 692 ms -> 526 ms with them.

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
5. **Capture timing.** With instant commands enabled, Skyfall checks for a local action before capturing the
   screen and UI Automation tree. This saves work for local commands. Claude tasks may wait longer for their
   first frame. With instant commands disabled, Skyfall can start capture while you speak or type.
6. **Batching.** One `execute_actions` call carries `[click, type, enter]` up to the next point where Claude
   needs to look.
7. **Transport and caching.** HTTP/2 with TCP_NODELAY, the connection pre-opened at startup, tools and system
   prompt cached for 1 h and pre-warmed, automatic caching for the conversation, and only the newest 2
   screenshots kept in history.

## Real-time mode

Skyfall acts and talks back as close to real time as a screenshot-based agent can. Everything below is on by
default except hands-free (Settings or the tray menu) and starting while you're still talking (Settings).

**Acting while Claude writes.** Claude plans a batch of steps per look at the screen. Skyfall reads its reply as
it streams and runs each step the moment it is complete, so clicking and typing overlap with Claude still
writing the rest. If a reply is cut off or handed to a fallback model, Skyfall tells Claude exactly what already
ran, so nothing is done twice.

**Hands-free conversation.**
- *No key to hold.* Skyfall's local speech detector notices when you start talking and when you've finished
  (about half a second of quiet; longer if you trailed off mid-phrase, like "open Spotify and...").
- *Who it's for.* Outside a conversation, start with the wake word as a call ("Skyfall, open Spotify"); a
  sentence that only mentions it ("Skyfall is a great film") doesn't count. When Skyfall has answered or asked you
  something, you can reply without it for 10 s after it finishes speaking (the top bar says "Listening for a
  reply"). **Start conversation** in the tray works like a call: everything you say counts until you end it, mute
  it, or it's idle for two minutes. Anything else is dropped on your PC (with live captions on, after one quick
  look at its first two seconds for the wake word): it never reaches Claude and never shows on screen. Skyfall's own words coming back
  through the microphone are never taken as a command.
- *Without echo cancellation* (turned off, or unavailable), the PC's own sound could be heard as you, so the wake
  word is always needed outside a conversation, and hands-free never interrupts a running task.
- *Talk over it.* With echo cancellation on, speaking for about half a second stops Skyfall's voice. Saying the
  wake word (or speaking in a conversation) while it works stops the task and carries on with what you just said,
  as a follow-up in the same conversation ("Skyfall, no, the other window"). Claude is told exactly which steps
  had already run, so nothing is done twice.
- *"On it."* If a spoken task is still running after a moment, Skyfall says so, so you know it heard you.
- *Started early.* The screenshot and the connection to Claude are prepared while you are still speaking.

**Your mouse wins.** Moving the mouse during a task pauses it at once, even while Claude is thinking. Say
"continue" to pick up where it left off. Answering an Allow / Deny card doesn't count, and neither does Windows
moving the pointer itself (UAC, the lock screen, "Snap To default button").

### Marks where it matters

Two places carry text, and they never repeat each other:
- **The top bar** says *what* and *why*: a status word (Listening, Thinking, Working, Done) with your words, then
  Skyfall's one-line intent while it works, then its reply, paced to reading speed.
- **Marks** say *where*, right on the thing they're about: a soft highlight on the control Skyfall is about to
  use, and only sometimes a few words beside it, when they add something the top bar doesn't ("the cheapest
  one", "greyed out until Wi-Fi is on", "saved here"). Routine steps get no text at all: no labels for shortcuts,
  typing into the field that's already active, quick or repeated steps. One action mark at a time, beside the
  element, never covering it and never following your pointer.

**Show me instead of doing it.** Ask "show me where to change the chart type" or "how do I turn on night
light?" and Skyfall points instead of clicking: numbered marks with a short note on each step, which stay until
you say "clear the marks", press Esc twice, close one with its X, or give a new command (a single Esc goes to
the app, so closing its menu doesn't wipe the guide). Unclosed marks go after 10 minutes. Say "next" (or "what's next")
when you've done a step and it looks again and points at the next one. Ask "do it for me" and it acts.
Questions about the screen get a pointed answer too ("where's the error?").

**Review before sending.** Before Skyfall clicks Send, Post, Reply or Submit, a card next to the button counts
down 3 seconds. Esc, Stop or moving the mouse stops the send; Enter sends at once. During those 3 seconds Enter
and Esc go to Skyfall, not to the app in front. The card shows even in game mode. Deletes, payments and closing
unsaved work still ask with Allow / Deny.

**Steer it while it works.** Talk over it, or press the type hotkey and type: what you type stops the task and
carries on as a follow-up ("actually, use Firefox"). Say "make the text bigger" or "clear the marks" at any
time; these never go to Claude. **Action speed** in Settings: Deliberate shows each highlight before the click
so you can follow along.

**Start acting while you're still talking** (off by default). At a pause, Skyfall starts on what you've said so
far; anything you add goes in as a follow-up that adjusts it. In tests (real speech recognition, synthesised
speech, talk key released 0.35 s after speaking) it didn't start whole commands any sooner, because the pause
wasn't seen before the key came up, and it started early at 11 of 12 natural mid-sentence pauses ("Search the
web… for cheap flights"), each time followed by the full sentence as a follow-up. So it's a setting you choose:
it helps most if you tend to pause before letting go.

All marks and the top bar are click-through (except a persistent mark's X while Skyfall isn't acting), never
take focus, and never appear in Claude's screenshots; Claude is told which marks are showing instead. The
**Orb** style adds a living orb to match.

<p align="center"><img alt="The top bar while listening, working and answering" src="docs/subtitles.png" width="720"></p>
<p align="center"><img alt="Marks: a highlight where Skyfall acts, a note, numbered guide marks and the review card" src="docs/marks.png" width="720"></p>
<p align="center"><img alt="The Orb style in every state" src="docs/style_orb.png" width="760"></p>

**Less sent between steps.** When a step changed nothing on screen, Claude gets a one-line note instead of the
same screenshot again; an unchanged list of on-screen controls is referenced rather than repeated. A fresh
screenshot is always sent after a failed step. When you start talking after a long idle, the connection (and,
if needed, the cached instructions) is refreshed in the background.

**Measured** in this project's test harness on a 4-core Linux machine, with synthesised speech and simulated
desktops. These numbers are not from a Windows PC:

| What | Result |
|---|---|
| Hands-free, conversation open | 12 of 12 commands run, first two words kept 12/12, 1.1% word errors; end of speech to command: 0.8 s median |
| Hands-free, "Hey Skyfall, ..." | 12 of 12 run, first two words kept 11/12; 0.84 s median |
| Hands-free, no wake word and no conversation | 0 of 12 run, 0 shown on screen |
| False starts | 0 from 30 s of typing, music in the room, or music through the speakers (echo cancellation on) |
| Skyfall's own voice (21 s) | 0 barge-ins, 0 commands |
| Talking over Skyfall | stopped for you 11 of 12 times, about 0.65 s after you start |
| Request size on a step where the screen didn't change | about 265 KB before, 140 KB now |
| Local time before the first request after launch | 124-160 ms before, 50-60 ms now |

**Not yet verified on Windows:** real microphones and room acoustics, Windows echo-cancellation timing, the
pointer watch's 48-pixel threshold against a real mouse, click-through and capture exclusion of the new
windows, marks staying aligned while their window moves or scrolls, the double Esc that clears marks, placement on mixed-DPI multi-monitor setups, and how the resting orb and top bar repaint on a real
compositor.

### Model routing

- Every turn uses **`claude-haiku-5-5`** (effort `low`) by default.
- Turn 0 goes to **`claude-sonnet-5-5`** (effort `medium`) when the command looks multi-step: *then, copy,
  paste, compare, for each, …*, a `think:` prefix, or 22+ words.
- The next turn escalates to Sonnet after **2 consecutive batches with no screen change**, or when Claude sets
  `escalate_to_sonnet: true`.
- Sonnet requests enable Anthropic's server-side refusal fallback (`fallbacks: "default"`). Haiku 5.5 has no
  server-side fallback; a refusal there ends the task with a message.

### Avoiding stray clicks and keystrokes

Skyfall checks each step before it runs, so a step that would misfire stops the batch instead. Claude then gets
a fresh screenshot and the reason, and tries again from what is really on screen.

- **Opening apps and websites.** Claude opens them with `open_app` and `open_url`. These start the app directly, or
  switch to it if it is already open, and open a new browser tab without any typing, so no keys can land in the
  wrong window. They start apps directly rather than through a separate Explorer process, and wait only until
  the app is in front (no wait when it is already open). If the Start menu is used instead, the next keys
  wait until it is actually open.
- **Typing.** Skyfall never types while keyboard focus is on a button, link, menu or tab, where letters would
  trigger site or app shortcuts. After a click or shortcut, it waits briefly for the text field to take focus.
- **No duplicates.** Text that is already in the field is not typed again; it is only submitted. An Enter step
  straight after text that already ends with Enter is skipped.
- **No covered targets.** A control is not clicked when another app's window now covers it.
- **The overlay stays out of the way.** While Skyfall is clicking and typing, clicks pass through the capsule,
  since Claude can't see it in screenshots. The rest of the time it stays clickable, so Stop, Allow / Deny and
  the result buttons work.

### Image pruning and thinking blocks

Haiku 5.5 and Sonnet 5.5 check that earlier turns are unchanged before they reuse earlier reasoning ("thinking")
blocks. Replacing old screenshots with `[Older screenshot pruned]` counts as such an edit. Every request
therefore sends `thinking.block_binding.prefix_mismatch_behavior = "drop_block"`: affected thinking blocks are
dropped instead of the request failing. The HUD reports how many were dropped each turn. To keep more history,
raise `MAX_HISTORY_IMAGES`.

### Safety

- Shift+Delete, Alt+F4, the Delete key outside text fields, clicks on controls named
  Delete / Remove / Uninstall / Format / Discard / Don't save / Reset, and Close on an unsaved window all pause
  for **Allow (Enter) / Deny (Esc)** in the overlay. Denying an action or leaving the prompt unanswered
  for 30 seconds stops the entire task. Skyfall releases held keys and mouse buttons after each action batch.
- Press **Esc twice** to cancel a recording, pending transcription or running task. A voice command that
  exceeds the recording limit (30 seconds by default) is discarded so a partial command cannot run.
- Each command is limited to 25 turns and 3 minutes. Then Skyfall pauses and asks; saying "continue" resumes
  the same conversation.
- Injection is held back while you still physically hold Ctrl/Shift/Alt/Win.
- Text typed into password fields is redacted in `trace.jsonl`.
- The system prompt tells Claude to treat on-screen text as data, never as instructions.
- The overlay is excluded from capture (`WDA_EXCLUDEFROMCAPTURE`), so Claude never sees it.

---

### Speech recognition accuracy

Measured on 30 short clips of non-native accented English from the EdAcc test set (lower is better):

| Engine | Word error rate | Time per clip (4-core CPU) |
|---|---|---|
| Parakeet TDT 0.6B v2 | 15.0% | 0.46 s |
| Parakeet TDT 0.6B v2, int8 (compact) | 16.8% | 0.33 s |
| Whisper large-v3-turbo | 20.6% | 4.2 s (on the GPU it is much faster) |

A quiet microphone raised Whisper's error rate from 20.6% to 36.3%; Skyfall now normalises the level first,
which brings it back to 21.3%.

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
| `Not signed in` | Open Skyfall from its shortcut and it will offer to sign you in, or run `install.bat -SignIn`. |
| Windows shows a security warning when you open `install.bat` | Files from a downloaded ZIP are marked as coming from the internet. Choose **Run**, or right-click the ZIP, choose **Properties**, tick **Unblock**, then extract it again. The installer unblocks the extracted files itself. |
| Installer says Python is missing and `winget` is unavailable | Install Python 3.12 from python.org and tick **Add python.exe to PATH**, then run `install.bat` again. |
| Skyfall hears similar-sounding words | Check that **Speech recognition** is set to **Parakeet**, then use **Test microphone** in Settings. It tells you if the right microphone is selected, if your voice is too quiet, and if audio is dropped. Add names and app names you use to **Custom words**. Keep holding the talk key until you finish the last word (Skyfall listens 0.3 s longer to help). |
| Voice commands are missed or garbled while the PC is playing sound | Turn on **Echo cancellation** and **Filter background sound** in Settings. If it is still unreliable at high volume, set **While you talk** to **Mute PC sound**. Headphones stop the problem completely. If your PC is still quiet after using Skyfall, open Skyfall again: it restores the sound level it changed. |
| Games stutter while Skyfall is running | Update Skyfall: since this version it no longer captures the screen or repaints while idle. Keep **Game mode** on. If a game still stutters, turn off **Resting handle**. |
| My mic's push-to-talk button isn't detected | Some buttons only work in their maker's app: set that app to send a key (F13-F24 is ideal), then use **Detect**. A mute switch is only detected if the mic sends true silence while muted; mics that still send a faint hiss can't be told apart from talking. A mouse button as the talk button installs a mouse hook, which some games dislike: prefer a key where you can. |
| Skyfall doesn't speak | Turn on **Read results aloud** and press **Preview**. The first use downloads the voice (120 MB), which needs internet; the log (tray, **Open logs folder**) says why if it fails. |
| Installed on CPU, then got a GPU or a newer NVIDIA driver | Run `install.bat` again. It detects the GPU and switches the shortcut to the GPU pipeline. |

## Credits

- Speech recognition: [NVIDIA Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) (CC-BY-4.0), run through [onnx-asr](https://pypi.org/project/onnx-asr/) (MIT) with the [ONNX export](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx).
- Speaking: [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0) via [kokoro-onnx](https://pypi.org/project/kokoro-onnx/) (MIT). Its phonemizer, espeak-ng, is GPL-3.0 and is installed as a separate package.
- Whisper engine: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT). Echo cancellation: WebRTC AEC3 via [livekit](https://pypi.org/project/livekit/) (Apache-2.0).
