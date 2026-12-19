from __future__ import annotations

import queue
import threading
from unittest.mock import patch

import numpy as np
import pytest
from scipy.signal import sosfreqz

from earloop.audio.dsp import SOSCascade
from earloop.audio.engine import AudioEngine
from earloop.audio.processors import AudioProcessor, EqProfile, EqualizerProcessor
from earloop.engine.audio_runtime import AudioRuntimeController
from earloop.engine.personalization_runtime import DesktopPersonalizationRuntime
from earloop.engine.types import EngineAudioConfig, EngineConfig, PipelineConfig, SavedProfile


@pytest.fixture(scope="module")
def fixed_pair():
    runtime = DesktopPersonalizationRuntime()
    payload = {
        "profiles": [],
        "sessionBaseProfileId": "none",
        "sessionBaseLabel": "С нуля",
        "pipelineConfig": runtime.default_pipeline_config().to_dict(),
        "pairVersion": 0,
    }
    with patch("earloop.engine.personalization_runtime.time.time", return_value=424242):
        return runtime.create_session(payload)


def _config() -> EngineConfig:
    return EngineConfig(
        audio=EngineAudioConfig(
            capture_source_type="render_loopback",
            capture_device_id="capture",
            output_device_id="output",
            sample_rate="48000",
            channels="2",
        ),
        active_profile_id="none",
        processing_enabled=True,
    )


def _cli_profile(pair) -> EqProfile:
    return EqProfile(
        profile_id=1,
        freqs_hz=np.asarray(pair.frequencies, dtype=np.float64),
        gains_db=np.asarray(pair.eq_db, dtype=np.float64),
        preamp_db=0.0,
        name=pair.pair_id,
    )


def _desktop_profile(pair) -> EqProfile:
    controller = AudioRuntimeController()
    profile, _ = controller._build_eq_profile_from_curve(
        profile_id=pair.pair_id,
        label=pair.pair_id,
        frequencies=pair.frequencies,
        eq_db=pair.eq_db,
        preamp_db=0.0,
    )
    return profile


def _test_signal(sample_rate: int = 48000) -> np.ndarray:
    rng = np.random.default_rng(123)
    frames = sample_rate
    time_axis = np.arange(frames) / sample_rate
    mono = 0.03 * rng.standard_normal(frames)
    for frequency in (40, 100, 250, 1000, 3200, 8000, 14000):
        mono += 0.025 * np.sin(2.0 * np.pi * frequency * time_axis)
    return np.column_stack([mono, mono]).astype(np.float32)


def _magnitude_response(profile: EqProfile, sample_rate: int = 48000) -> tuple[np.ndarray, np.ndarray]:
    cascade = SOSCascade(sample_rate, profile.freqs_hz, profile.gains_db)
    frequencies = np.geomspace(20.0, 20000.0, 4096)
    _, response = sosfreqz(cascade.sos, worN=frequencies, fs=sample_rate)
    magnitude_db = 20.0 * np.log10(np.maximum(np.abs(response), 1.0e-12)) + profile.preamp_db
    return frequencies, magnitude_db


@pytest.mark.parametrize("side", ["A", "B"])
def test_cli_and_desktop_use_identical_curve_bands_and_coefficients(fixed_pair, side: str) -> None:
    pair = fixed_pair.pair_a if side == "A" else fixed_pair.pair_b
    cli = _cli_profile(pair)
    desktop = _desktop_profile(pair)
    cli_sos = SOSCascade(48000, cli.freqs_hz, cli.gains_db).sos
    desktop_sos = SOSCascade(48000, desktop.freqs_hz, desktop.gains_db).sos

    np.testing.assert_allclose(desktop.freqs_hz, cli.freqs_hz, rtol=0.0, atol=1.0e-9)
    np.testing.assert_allclose(desktop.gains_db, cli.gains_db, rtol=0.0, atol=1.0e-9)
    assert desktop.preamp_db == cli.preamp_db
    np.testing.assert_allclose(desktop_sos, cli_sos, rtol=0.0, atol=1.0e-12)
    assert desktop_sos.shape == (23, 6)


def test_six_decimal_transport_preserves_raw_cli_mapper_curve() -> None:
    runtime = DesktopPersonalizationRuntime()
    payload = {
        "profiles": [],
        "sessionBaseProfileId": "none",
        "sessionBaseLabel": "С нуля",
        "pipelineConfig": runtime.default_pipeline_config().to_dict(),
        "pairVersion": 0,
    }
    with patch("earloop.engine.personalization_runtime.time.time", return_value=424242):
        snapshot = runtime.create_session(payload)
    raw_pair = runtime.session.current_pair
    assert raw_pair is not None
    raw_frequencies = np.asarray(runtime._imports["FREQS_23_DEFAULT"], dtype=np.float64)

    for raw_curve, transported in (
        (raw_pair.curve_a, snapshot.pair_a),
        (raw_pair.curve_b, snapshot.pair_b),
    ):
        transported_frequencies = np.asarray(transported.frequencies, dtype=np.float64)
        transported_curve = np.asarray(transported.eq_db, dtype=np.float64)
        raw_sos = SOSCascade(48000, raw_frequencies, raw_curve).sos
        transported_sos = SOSCascade(48000, transported_frequencies, transported_curve).sos
        assert float(np.max(np.abs(raw_frequencies - transported_frequencies))) < 5.0e-7
        assert float(np.max(np.abs(raw_curve - transported_curve))) < 5.0e-7
        assert float(np.max(np.abs(raw_sos - transported_sos))) < 1.0e-7


def test_preview_curve_resolver_returns_raw_pair_and_base_curves() -> None:
    runtime = DesktopPersonalizationRuntime()
    payload = {
        "profiles": [],
        "sessionBaseProfileId": "none",
        "sessionBaseLabel": "С нуля",
        "pipelineConfig": runtime.default_pipeline_config().to_dict(),
        "pairVersion": 0,
    }
    with patch("earloop.engine.personalization_runtime.time.time", return_value=424242):
        snapshot = runtime.create_session(payload)
    assert runtime.session is not None and runtime.session.current_pair is not None

    frequencies_a, curve_a, preamp_a = runtime.resolve_preview_curve(session_id=snapshot.session_id, target="A")
    frequencies_base, curve_base, preamp_base = runtime.resolve_preview_curve(session_id=snapshot.session_id, target="base")

    np.testing.assert_array_equal(curve_a, runtime.session.current_pair.curve_a)
    assert len(frequencies_a) == len(curve_a) == 23
    assert len(frequencies_base) == len(curve_base) == 23
    assert preamp_a == preamp_base == 0.0
    np.testing.assert_array_equal(snapshot.session_base_frequencies, frequencies_base)
    np.testing.assert_array_equal(snapshot.session_base_eq_db, curve_base)


@pytest.mark.parametrize("side", ["A", "B"])
def test_cli_and_desktop_offline_outputs_are_identical(fixed_pair, side: str) -> None:
    pair = fixed_pair.pair_a if side == "A" else fixed_pair.pair_b
    signal = _test_signal()
    cli_output = EqualizerProcessor(48000, 2, _cli_profile(pair)).process(signal)
    desktop_output = EqualizerProcessor(48000, 2, _desktop_profile(pair)).process(signal)

    np.testing.assert_allclose(desktop_output, cli_output, rtol=0.0, atol=1.0e-7)


def test_real_generated_pair_remains_distinguishable_after_runtime_mapping(fixed_pair) -> None:
    profile_a = _desktop_profile(fixed_pair.pair_a)
    profile_b = _desktop_profile(fixed_pair.pair_b)
    frequencies, response_a = _magnitude_response(profile_a)
    _, response_b = _magnitude_response(profile_b)
    delta = response_a - response_b
    largest_index = int(np.argmax(np.abs(delta)))

    assert float(np.max(np.abs(delta))) > 8.0
    assert float(np.sqrt(np.mean(np.square(delta)))) > 3.0
    assert 60.0 < float(frequencies[largest_index]) < 120.0


def test_exact_session_curve_moves_through_queued_committed_and_processing_states(fixed_pair) -> None:
    pair = fixed_pair.pair_a
    controller = AudioRuntimeController()
    engine = AudioEngine(1, 2, 48000, channels=2)
    engine._running = True
    controller._engine = engine

    queued = controller.apply_session_preview(
        session_id="session",
        target="A",
        params=pair.params,
        label="A",
        config=_config(),
        frequencies=pair.frequencies,
        eq_db=pair.eq_db,
        preamp_db=0.0,
        curve_source="session_pair_23_band",
    )
    pending = engine.get_debug_snapshot()
    assert queued.apply_status == "queued"
    assert queued.applied_to_audio is False
    assert pending["pendingProcessorRevision"] == 1

    processor = engine._processor_for_next_block()
    engine._block_index = 1
    block = _test_signal()[:1024]
    output = processor.process(block)
    engine._record_first_processed_block(processor, block, output, processing_duration_ms=0.1)
    processing = controller.get_session_preview_status()

    assert len(processor.active_profile.freqs_hz) == 23
    assert processing.apply_status == "processing"
    assert processing.applied_to_audio is True
    assert processing.diagnostics["engine"]["lastFirstProcessed"]["revision"] == 1


def test_filter_state_continuity_matches_joined_processing(fixed_pair) -> None:
    signal = _test_signal()
    profile = _desktop_profile(fixed_pair.pair_a)
    joined = EqualizerProcessor(48000, 2, profile).process(signal)
    chunked_processor = EqualizerProcessor(48000, 2, profile)
    chunked = np.concatenate([
        chunked_processor.process(signal[index:index + 1024])
        for index in range(0, len(signal), 1024)
    ])

    np.testing.assert_allclose(chunked, joined, rtol=0.0, atol=1.0e-7)


def test_saved_ml_profile_preserves_exact_runtime_curve(fixed_pair) -> None:
    pair = fixed_pair.pair_a
    saved = SavedProfile(
        profile_id="saved-a",
        name="Saved A",
        params=pair.params,
        pipeline_config=PipelineConfig("model", "23-band-eq-v6", "mapper"),
        frequencies=pair.frequencies,
        eq_db=pair.eq_db,
        preamp_db=0.0,
    )
    restored = SavedProfile.from_dict(saved.to_dict())
    runtime_profile, _ = AudioRuntimeController()._build_eq_profile(restored)

    assert len(runtime_profile.freqs_hz) == 23
    np.testing.assert_allclose(runtime_profile.freqs_hz, pair.frequencies, rtol=0.0, atol=1.0e-9)
    np.testing.assert_allclose(runtime_profile.gains_db, pair.eq_db, rtol=0.0, atol=1.0e-9)


def test_failed_curve_build_keeps_current_processor(fixed_pair) -> None:
    controller = AudioRuntimeController()
    engine = AudioEngine(1, 2, 48000, processor=EqualizerProcessor(48000, 2, _desktop_profile(fixed_pair.pair_a)))
    engine._running = True
    controller._engine = engine
    current_identity = id(engine.processor)

    status = controller.apply_session_preview(
        session_id="session",
        target="B",
        params=fixed_pair.pair_b.params,
        label="B",
        config=_config(),
        frequencies=[1000.0, 500.0, 2000.0],
        eq_db=[0.0, 12.0, 0.0],
        preamp_db=0.0,
    )

    assert status.apply_status == "failed"
    assert id(engine.processor) == current_identity
    assert engine.get_debug_snapshot()["pendingProcessorIdentity"] is None


class _OffsetProcessor(AudioProcessor):
    def process(self, chunk: np.ndarray) -> np.ndarray:
        return np.asarray(chunk, dtype=np.float32) + 0.25


def test_live_worker_routes_processed_block_to_player_queue() -> None:
    engine = AudioEngine(1, 2, 48000, channels=2, processor=_OffsetProcessor())
    worker = threading.Thread(target=engine._worker_loop, daemon=True)
    input_block = np.zeros((engine.blocksize, 2), dtype=np.float32)
    worker.start()
    engine._capture_queue.put(input_block)
    output_block = engine._playback_queue.get(timeout=2.0)
    engine._worker_stop.set()
    worker.join(timeout=2.0)

    np.testing.assert_allclose(output_block, 0.25, rtol=0.0, atol=0.0)
    assert engine.get_debug_snapshot()["blockIndex"] == 1
