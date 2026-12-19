from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable

from earloop.utils.logging_utils import setup_logger


def _process_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        synchronize = 0x00100000
        wait_timeout = 0x00000102
        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_bool, ctypes.c_uint32]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.WaitForSingleObject.restype = ctypes.c_uint32
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_bool
        handle = kernel32.OpenProcess(synchronize, False, pid)
        if not handle:
            return False
        try:
            return kernel32.WaitForSingleObject(handle, 0) == wait_timeout
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def install_parent_watchdog(cleanup: Callable[[], None] | None = None) -> None:
    """Stop a worker if its Node/Electron owner is terminated abruptly."""
    raw_parent_pid = os.getenv("EARLOOP_PARENT_PID", "").strip()
    if not raw_parent_pid:
        return
    try:
        parent_pid = int(raw_parent_pid)
    except ValueError:
        return

    logger = setup_logger("earloop.parent-watchdog")

    def watch() -> None:
        while _process_is_alive(parent_pid):
            time.sleep(0.5)
        logger.warning("owner process exited; stopping worker: parent_pid=%s", parent_pid)
        try:
            if cleanup is not None:
                cleanup()
        except Exception:
            logger.exception("worker cleanup after owner exit failed")
        finally:
            os._exit(0)

    threading.Thread(target=watch, name="earloop-parent-watchdog", daemon=True).start()
