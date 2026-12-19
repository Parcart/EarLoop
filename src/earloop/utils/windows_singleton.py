from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from typing import Any


ERROR_ALREADY_EXISTS = 183
AUDIO_ENGINE_MUTEX_NAME = r"Local\EarLoop.AudioEngine"


class DuplicateAudioEngineError(RuntimeError):
    pass


@dataclass(slots=True)
class WindowsNamedMutex:
    handle: Any | None = None
    kernel32: Any | None = None

    def close(self) -> None:
        if self.handle is None or self.kernel32 is None:
            return
        self.kernel32.CloseHandle(self.handle)
        self.handle = None


def acquire_audio_engine_mutex() -> WindowsNamedMutex:
    if sys.platform != "win32":
        return WindowsNamedMutex()

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = (ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
    kernel32.CloseHandle.restype = ctypes.c_bool

    ctypes.set_last_error(0)
    handle = kernel32.CreateMutexW(None, False, AUDIO_ENGINE_MUTEX_NAME)
    if not handle:
        raise OSError(ctypes.get_last_error(), "Unable to create EarLoop audio-engine mutex")
    if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
        kernel32.CloseHandle(handle)
        raise DuplicateAudioEngineError("Another EarLoop audio engine is already running")
    return WindowsNamedMutex(handle=handle, kernel32=kernel32)
