from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest

from earloop.audio.engine import AudioEngine
from earloop.audio.processors import PassthroughProcessor
from earloop.engine.audio_runtime import AudioRuntimeController
from earloop.engine.builtin_profiles import builtin_profiles
from earloop.engine.handlers import EngineCommandRouter
from earloop.engine.types import EngineAudioConfig, EngineConfig, PerceptualParams


def _config() -> EngineConfig:
    return EngineConfig(
        audio=EngineAudioConfig(
            capture_source_type="render_loopback",
            capture_device_id="capture-1",
            output_device_id="output-1",
            sample_rate="48000",
            channels="2",
        ),
        active_profile_id="profile-1",
        processing_enabled=True,
    )


PARAMS_A = PerceptualParams(bass=1.0, tilt=0.0, presence=0.0, air=0.0, lowmid=0.0, sparkle=0.0)
PARAMS_B = PerceptualParams(bass=-1.0, tilt=0.0, presence=1.0, air=0.0, lowmid=0.0, sparkle=0.0)


def _curve_kwargs(target: str) -> dict[str, object]:
    profile = builtin_profiles()[0 if target == "A" else 1]
    return {
        "frequencies": profile.frequencies,
        "eq_db": profile.eq_db,
        "preamp_db": profile.preamp_db,
        "curve_source": "production_mapper",
    }


def _running_engine() -> AudioEngine:
    engine = AudioEngine(capture_device=1, playback_device=2, samplerate=48000, channels=2)
    engine._running = True
    return engine


def test_a_and_b_change_output_without_restarting_engine() -> None:
    controller = AudioRuntimeController()
    engine = _running_engine()
    input_stream = object()
    output_stream = object()
    engine._input_stream = input_stream
    engine._output_stream = output_stream
    controller._engine = engine
    engine_identity = id(engine)

    status_a = controller.apply_session_preview(
        session_id="session-1", target="A", params=PARAMS_A, label="A", config=_config(), **_curve_kwargs("A")
    )
    processor_a = engine._processor_for_next_block()
    impulse = np.zeros((4096, 2), dtype=np.float32)
    impulse[0] = 0.25
    output_a = processor_a.process(impulse)

    status_b = controller.apply_session_preview(
        session_id="session-1", target="B", params=PARAMS_B, label="B", config=_config(), **_curve_kwargs("B")
    )
    processor_b = engine._processor_for_next_block()
    output_b = processor_b.process(impulse)

    assert status_a.diagnostics["profileParametersHash"] != status_b.diagnostics["profileParametersHash"]
    assert status_a.diagnostics["coefficientsHash"] != status_b.diagnostics["coefficientsHash"]
    assert not np.allclose(output_a, output_b)
    assert id(engine) == engine_identity
    assert engine._input_stream is input_stream
    assert engine._output_stream is output_stream


def test_identical_preview_is_idempotent() -> None:
    controller = AudioRuntimeController()
    engine = _running_engine()
    controller._engine = engine

    controller.apply_session_preview(
        session_id="session-1", target="A", params=PARAMS_A, label="A", config=_config(), **_curve_kwargs("A")
    )
    engine._processor_for_next_block()
    build_count = controller._processor_build_count
    swap_count = engine.get_debug_snapshot()["processorSwapCount"]

    status = controller.apply_session_preview(
        session_id="session-1", target="A", params=PARAMS_A, label="A", config=_config(), **_curve_kwargs("A")
    )

    assert status.diagnostics["idempotentSkip"] is True
    assert controller._processor_build_count == build_count
    assert engine.get_debug_snapshot()["processorSwapCount"] == swap_count


def test_rapid_a_b_a_b_leaves_last_b_pending_and_active() -> None:
    controller = AudioRuntimeController()
    engine = _running_engine()
    controller._engine = engine

    for target, params in (("A", PARAMS_A), ("B", PARAMS_B), ("A", PARAMS_A), ("B", PARAMS_B)):
        controller.apply_session_preview(
            session_id="session-1", target=target, params=params, label=target, config=_config(), **_curve_kwargs(target)
        )

    pending = engine.get_debug_snapshot()
    assert pending["pendingProcessorReason"] == "session_preview:B"

    processor = engine._processor_for_next_block()
    active = engine.get_debug_snapshot()
    assert getattr(processor.active_profile, "name", None) == "B"
    assert active["processorApplyReason"] == "session_preview:B"
    assert active["pendingProcessorIdentity"] is None


def test_committed_processor_swap_is_logged_once_from_status_thread() -> None:
    controller = AudioRuntimeController()
    controller._logger = Mock()
    engine = _running_engine()
    controller._engine = engine

    controller.apply_session_preview(
        session_id="session-1", target="B", params=PARAMS_B, label="B", config=_config(), **_curve_kwargs("B")
    )
    engine._processor_for_next_block()

    controller.get_status()
    controller.get_status()

    swap_logs = [
        call for call in controller._logger.info.call_args_list
        if call.args and call.args[0].startswith("processor committed in audio loop")
    ]
    assert len(swap_logs) == 1


def test_read_only_router_handlers_do_not_apply_runtime_profile() -> None:
    domain = Mock()
    domain.request.side_effect = lambda command, payload: {
        "get_main_state": {"processingEnabled": True},
        "get_engine_status": {"status": "ok"},
        "get_engine_config": _config().to_dict(),
        "list_profiles": [],
    }[command]
    audio_runtime = AudioRuntimeController()
    audio_runtime._engine = _running_engine()
    router = EngineCommandRouter(domain_client=domain, audio_runtime=audio_runtime)
    before = audio_runtime._engine.get_debug_snapshot()

    router.handle_get_main_state({})
    router.handle_get_engine_status({})
    router.handle_get_engine_config({})
    router.handle_list_profiles({})

    after = audio_runtime._engine.get_debug_snapshot()
    assert after["processorIdentity"] == before["processorIdentity"]
    assert after["processorSignature"] == before["processorSignature"]
    assert after["processorSwapCount"] == before["processorSwapCount"]


def test_loopback_processor_swap_preserves_capture_and_player_lifecycle() -> None:
    pytest.importorskip("soundcard")
    from earloop.audio.windows_loopback_engine import WindowsLoopbackAudioEngine

    engine = WindowsLoopbackAudioEngine(
        loopback_endpoint_id="loopback-1",
        playback_device=2,
        samplerate=48000,
        channels=2,
    )
    capture_worker = object()
    output_stream = object()
    engine._capture_worker = capture_worker
    engine._output_stream = output_stream
    engine._running = True

    replacement = PassthroughProcessor()
    replacement._earloop_processor_signature = "replacement"
    engine.set_processor(replacement, reason="test", signature="replacement")
    engine._processor_for_next_block()

    assert engine._capture_worker is capture_worker
    assert engine._output_stream is output_stream
    assert engine.processor is replacement


def test_soundcard_binary_buffer_uses_numpy_frombuffer_compatibility() -> None:
    pytest.importorskip("soundcard")
    from earloop.audio.windows_loopback_engine import _SoundcardNumpyCompat

    source = np.array([0.25, -0.5], dtype=np.float32)
    decoded = _SoundcardNumpyCompat.fromstring(memoryview(source), dtype="float32")

    np.testing.assert_array_equal(decoded, source)
