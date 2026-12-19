from __future__ import annotations

import io
import os
from unittest.mock import Mock

from earloop.engine.server import EngineProtocolServer
from earloop.utils.parent_watchdog import _process_is_alive


def test_engine_server_stops_audio_and_domain_on_stdin_eof() -> None:
    router = Mock()
    server = EngineProtocolServer(router=router)

    server.serve_stdio(io.StringIO(""), io.StringIO())

    router.audio_runtime.shutdown.assert_called_once_with()
    router.domain_client.stop.assert_called_once_with()


def test_parent_watchdog_process_probe_distinguishes_live_pid() -> None:
    assert _process_is_alive(os.getpid()) is True
    assert _process_is_alive(0) is False
