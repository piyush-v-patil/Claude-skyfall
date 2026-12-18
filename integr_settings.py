"""Settings widgets for the control server and the local model (rows shown under their switches)."""

from __future__ import annotations

import threading
from typing import Any

from PySide6.QtCore import QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QHBoxLayout, QLineEdit, QVBoxLayout, QWidget

import config
import control_server
import local_model
import user_settings as us


def _ui() -> tuple[Any, Any]:
    from settings_window import _button, _label  # noqa: PLC0415 - settings_window is already loaded

    return _label, _button


def _copy(text: str) -> None:
    QGuiApplication.clipboard().setText(text)


def _flash(button: Any, text: str = "Copied") -> None:
    old = button.text()
    button.setText(text)
    QTimer.singleShot(1400, lambda: button.setText(old))


def _block(status: Any, controls: QHBoxLayout) -> QWidget:
    row = QWidget()
    v = QVBoxLayout(row)
    v.setContentsMargins(0, 0, 0, 10)
    v.setSpacing(6)
    v.addWidget(status)
    v.addLayout(controls)
    return row


def control_server_row(window: Any) -> QWidget:
    """Where the server is, and the token (never shown in full): copy it, copy the Claude Code command, or
    make a new one (the old one stops working at once)."""
    label, button = _ui()
    cfg = window.cfg
    status = label("", "desc")

    def refresh() -> None:
        server = getattr(window._talk, "control", None)  # noqa: SLF001 - the running app
        token = control_server.mask_token(control_server.TOKENS.get()) if config.flag(
            cfg, "CONTROL_SERVER") else ""
        if server is not None and server.running:
            status.setText(f"Listening on 127.0.0.1:{server.port}. Token {token}. "
                           + ("Dry run: tools can only see what Skyfall would do."
                              if config.flag(cfg, "CONTROL_SERVER_DRY_RUN") else
                              "Dry run is OFF: connected tools can operate this PC."))
        elif config.flag(cfg, "CONTROL_SERVER"):
            status.setText(f"Starts on 127.0.0.1:{cfg.CONTROL_SERVER_PORT} after a restart. Token {token}.")
        else:
            status.setText("Off. Nothing is listening.")

    copy_token = button("Copy token", "link")
    copy_cmd = button("Copy Claude Code command", "link")
    new_token = button("New token", "link")

    def on_copy_token() -> None:
        _copy(control_server.TOKENS.get())
        _flash(copy_token)

    def on_copy_command() -> None:
        server = getattr(window._talk, "control", None)  # noqa: SLF001
        port = server.port if server is not None and server.running else cfg.CONTROL_SERVER_PORT
        _copy(control_server.claude_code_command(port, control_server.TOKENS.get()))
        _flash(copy_cmd)

    def on_new_token() -> None:
        control_server.TOKENS.regenerate()
        refresh()
        _flash(new_token, "New token made")

    copy_token.clicked.connect(on_copy_token)
    copy_cmd.clicked.connect(on_copy_command)
    new_token.clicked.connect(on_new_token)
    controls = QHBoxLayout()
    controls.setSpacing(10)
    for b in (copy_token, copy_cmd, new_token):
        controls.addWidget(b)
    controls.addStretch(1)
    refresh()
    window.__dict__.setdefault("_integr_refresh", []).append(refresh)       # called after any Advanced change
    return _block(status, controls)


def local_model_row(window: Any) -> QWidget:
    """Ollama status, the model to use, and a Check button."""
    label, button = _ui()
    cfg = window.cfg
    status = label("", "desc")
    name = QLineEdit(str(config.flag(cfg, "LOCAL_MODEL_NAME")))
    name.setMaximumWidth(220)
    name.setPlaceholderText("model, e.g. qwen3:4b")
    check = button("Check", "link")
    pending: dict[str, Any] = {}

    def planner() -> Any:
        return getattr(window._talk, "local_planner", None)  # noqa: SLF001

    def show() -> None:
        p = planner()
        if p is not None and p.enabled():
            status.setText(p.status().text)
        elif pending.get("status") is not None:
            status.setText(pending["status"].text)
        else:
            status.setText("Off. Press Check to see whether Ollama and the model are ready.")

    def on_name() -> None:
        value = name.text().strip()
        if not value:
            return
        us.save_settings({"LOCAL_MODEL_NAME": value})
        config.set_live("LOCAL_MODEL_NAME", value)
        on_check()

    def on_check() -> None:
        p = planner()
        if p is not None and p.enabled():
            p.refresh()
        else:
            url, model = str(config.flag(cfg, "LOCAL_MODEL_URL")), str(config.flag(cfg, "LOCAL_MODEL_NAME"))
            status.setText("Checking for Ollama\u2026")

            def work() -> None:
                pending["status"] = local_model.probe(url, model)

            threading.Thread(target=work, name="local-model-check", daemon=True).start()
        QTimer.singleShot(600, show)
        QTimer.singleShot(2400, show)

    name.editingFinished.connect(on_name)
    check.clicked.connect(on_check)
    timer = QTimer(status)
    timer.setInterval(2000)
    timer.timeout.connect(show)
    timer.start()                                   # the status can change while this page is open
    controls = QHBoxLayout()
    controls.setSpacing(10)
    controls.addWidget(name)
    controls.addWidget(check)
    controls.addStretch(1)
    show()
    window.__dict__.setdefault("_integr_refresh", []).append(show)
    return _block(status, controls)
