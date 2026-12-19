from __future__ import annotations

from unittest.mock import Mock

import pytest

from earloop.utils import windows_singleton


def test_non_windows_audio_singleton_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(windows_singleton.sys, "platform", "linux")

    mutex = windows_singleton.acquire_audio_engine_mutex()

    assert mutex.handle is None


def test_duplicate_windows_audio_singleton_closes_duplicate_handle(monkeypatch: pytest.MonkeyPatch) -> None:
    kernel32 = Mock()
    kernel32.CreateMutexW.return_value = 123
    monkeypatch.setattr(windows_singleton.sys, "platform", "win32")
    monkeypatch.setattr(windows_singleton.ctypes, "WinDLL", Mock(return_value=kernel32), raising=False)
    monkeypatch.setattr(windows_singleton.ctypes, "set_last_error", Mock(), raising=False)
    monkeypatch.setattr(windows_singleton.ctypes, "get_last_error", Mock(return_value=windows_singleton.ERROR_ALREADY_EXISTS), raising=False)

    with pytest.raises(windows_singleton.DuplicateAudioEngineError):
        windows_singleton.acquire_audio_engine_mutex()

    kernel32.CloseHandle.assert_called_once_with(123)
