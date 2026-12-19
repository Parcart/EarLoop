from __future__ import annotations

import logging

from earloop.utils.logging_utils import _resolve_log_level


def test_log_level_defaults_to_info(monkeypatch) -> None:
    monkeypatch.delenv("EARLOOP_LOG_LEVEL", raising=False)

    assert _resolve_log_level(None) == logging.INFO


def test_log_level_accepts_case_insensitive_debug(monkeypatch) -> None:
    monkeypatch.setenv("EARLOOP_LOG_LEVEL", "debug")

    assert _resolve_log_level(None) == logging.DEBUG


def test_explicit_log_level_has_priority_over_environment(monkeypatch) -> None:
    monkeypatch.setenv("EARLOOP_LOG_LEVEL", "DEBUG")

    assert _resolve_log_level(logging.WARNING) == logging.WARNING


def test_invalid_log_level_falls_back_to_info(monkeypatch) -> None:
    monkeypatch.setenv("EARLOOP_LOG_LEVEL", "verbose")

    assert _resolve_log_level(None) == logging.INFO
