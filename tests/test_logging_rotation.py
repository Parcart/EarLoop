from __future__ import annotations

from logging.handlers import RotatingFileHandler

from earloop.utils import logging_utils


def test_jsonl_log_rotates_with_one_backup(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(logging_utils, "_JSONL_LOG_MAX_BYTES", 120)
    log_path = tmp_path / "events.jsonl"

    for index in range(8):
        logging_utils.append_jsonl(log_path, "event", index=index, payload="x" * 30)

    assert log_path.is_file()
    assert (tmp_path / "events.jsonl.1").is_file()
    assert not (tmp_path / "events.jsonl.2").exists()


def test_runtime_logger_uses_bounded_rotating_handler(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("EARLOOP_RUNTIME_LOG_PATH", str(tmp_path / "runtime.log"))
    logger = logging_utils.setup_logger("earloop.test.rotating")
    rotating = [handler for handler in logger.handlers if isinstance(handler, RotatingFileHandler)]

    assert len(rotating) == 1
    assert rotating[0].maxBytes == 20 * 1024 * 1024
    assert rotating[0].backupCount == 1
