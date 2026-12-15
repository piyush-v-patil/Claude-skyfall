"""Console-less launcher: `pythonw.exe skyfall.pyw` (what the desktop shortcut runs).

pythonw has no console, so print() and the terminal HUD go to logs/console.log
instead. Everything else is main.py.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

if sys.stdout is None or sys.stderr is None:
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / "console.log"
    if log_file.exists() and log_file.stat().st_size > 5_000_000:
        log_file.replace(log_dir / "console.old.log")
    stream = open(log_file, "a", encoding="utf-8", buffering=1)  # noqa: SIM115 - lives for the process
    sys.stdout = sys.stderr = stream

import main  # noqa: E402 - after the stream redirect above

sys.exit(main.main())
