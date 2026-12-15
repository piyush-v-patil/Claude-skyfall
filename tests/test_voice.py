"""Voice robustness: hallucination filter and speaker ducking (with a fake Windows volume control)."""

from __future__ import annotations

import dataclasses
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import audio_duck as ad
from config import SkyfallConfig
from voice_input import is_hallucination


@pytest.mark.parametrize(
    "text", ["Thank you.", "Thanks for watching!", " you ", "Subtitles by the Amara.org community"],
)
def test_music_hallucinations_are_dropped(text: str) -> None:
    assert is_hallucination(text)


@pytest.mark.parametrize("text", ["thank you, now open notepad", "open youtube", "play music"])
def test_real_commands_are_kept(text: str) -> None:
    assert not is_hallucination(text)


class FakeVolume:
    def __init__(self, mute: bool = False, level: float = 0.6) -> None:
        self.mute, self.level = mute, level

    def GetMute(self) -> bool:  # noqa: N802 - COM method name
        return self.mute

    def SetMute(self, value: bool, _ctx: object) -> None:  # noqa: N802
        self.mute = bool(value)

    def GetMasterVolumeLevelScalar(self) -> float:  # noqa: N802
        return self.level

    def SetMasterVolumeLevelScalar(self, value: float, _ctx: object) -> None:  # noqa: N802
        self.level = float(value)


@pytest.fixture
def fake(tmp_path, monkeypatch: pytest.MonkeyPatch) -> FakeVolume:  # noqa: ANN001
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.delenv("APPDATA", raising=False)
    vol = FakeVolume()
    monkeypatch.setattr(ad, "_endpoint_volume", lambda: vol, raising=False)
    return vol


def _ducker(mode: str) -> ad.AudioDucker:
    d = ad.AudioDucker("off")      # no worker thread: call the COM-thread methods directly
    d.mode = mode
    return d


def test_mute_and_restore(fake: FakeVolume) -> None:
    d = _ducker("mute")
    d._duck()
    assert fake.mute and ad._marker_path().exists()
    d._restore()
    assert not fake.mute and not ad._marker_path().exists()


def test_already_muted_stays_muted(fake: FakeVolume) -> None:
    fake.mute = True
    d = _ducker("mute")
    d._duck()
    d._restore()
    assert fake.mute


def test_lower_restores_level_unless_user_changed_it(fake: FakeVolume) -> None:
    d = _ducker("lower")
    d._duck()
    assert fake.level == pytest.approx(ad.DUCK_LEVEL)
    d._restore()
    assert fake.level == pytest.approx(0.6)
    d._duck()
    fake.level = 0.3               # user moved the slider while talking
    d._restore()
    assert fake.level == pytest.approx(0.3)


def test_crash_marker_is_restored_on_next_start(fake: FakeVolume) -> None:
    d = _ducker("mute")
    d._duck()                      # ... and the process dies here
    assert fake.mute
    _ducker("mute")._restore_from_marker()
    assert not fake.mute and not ad._marker_path().exists()


def test_ducker_is_inert_when_off_or_not_windows() -> None:
    d = ad.AudioDucker("off")
    assert not d.enabled
    d.duck()
    assert d.restore() is None
    d.close()


def test_invalid_duck_mode_is_rejected() -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(SkyfallConfig(), AUDIO_DUCK_MODE="loud").validate()
