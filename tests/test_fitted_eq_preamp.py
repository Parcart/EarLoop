from __future__ import annotations

from types import MethodType

import numpy as np
from scipy.signal import sosfreqz

from earloop.audio.fitted_eq import (
    auto_preamp_from_actual_peak,
    build_fitted_eq_sos,
    clamp_manual_preamp_db,
)
from earloop.audio.processors import EqProfile, EqualizerProcessor
from earloop.engine.storage import InMemoryEngineStorage
from earloop.engine.types import DomainState, EngineAudioConfig, EngineConfig, PerceptualParams, PipelineConfig, SavedProfile


FREQUENCIES = np.geomspace(20.0, 20_000.0, 23)


def _profile() -> SavedProfile:
    return SavedProfile(
        profile_id="profile-1",
        name="Original",
        params=PerceptualParams(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        pipeline_config=PipelineConfig("model", "eq", "mapper"),
        frequencies=FREQUENCIES.tolist(),
        eq_db=np.linspace(-2.0, 5.0, 23).tolist(),
        preamp_db=-7.3,
        preamp_auto_locked=True,
        z_contract=[0.0] * 8,
    )


def _storage() -> InMemoryEngineStorage:
    storage = InMemoryEngineStorage.__new__(InMemoryEngineStorage)
    profile = _profile()
    storage._state = DomainState(
        profiles=[profile],
        config=EngineConfig(EngineAudioConfig("input", "capture", "output", "48000", "2"), profile.profile_id),
        session=None,
    )
    storage._persist_domain_state = MethodType(lambda self: None, storage)
    return storage


def test_auto_and_manual_preamp_ranges() -> None:
    assert auto_preamp_from_actual_peak(-2.0) == 0.0
    assert auto_preamp_from_actual_peak(6.0) == -6.5
    assert auto_preamp_from_actual_peak(100.0) == -16.0
    assert clamp_manual_preamp_db(-100.0) == -16.0
    assert clamp_manual_preamp_db(0.0) == 0.0
    assert clamp_manual_preamp_db(100.0) == 6.0


def test_fitted_peak_is_measured_from_final_sos_on_dense_grid() -> None:
    target = 6.0 * np.exp(-0.5 * ((np.log10(FREQUENCIES) - np.log10(900.0)) / 0.35) ** 2)
    fitted = build_fitted_eq_sos(48_000, FREQUENCIES, target, dense_points=512, max_nfev=120)
    grid = np.geomspace(20.0, 20_000.0, 4096)
    _, response = sosfreqz(fitted.sos, worN=grid, fs=48_000)
    measured_peak = float(np.max(20.0 * np.log10(np.maximum(np.abs(response), 1.0e-12))))
    assert fitted.sos.shape == (23, 6)
    assert 0.35 <= fitted.q_scale <= 1.25
    assert abs(fitted.actual_peak_db - measured_peak) < 0.1
    assert auto_preamp_from_actual_peak(fitted.actual_peak_db) <= 0.0


def test_low_sample_rate_respects_nyquist_and_produces_finite_sos() -> None:
    fitted = build_fitted_eq_sos(22_050, FREQUENCIES, np.linspace(-3.0, 4.0, 23), dense_points=256, max_nfev=80)
    assert np.all(np.isfinite(fitted.sos))
    assert fitted.sos.shape == (23, 6)


def test_audio_process_does_not_run_optimizer(monkeypatch) -> None:
    fitted = build_fitted_eq_sos(48_000, FREQUENCIES, np.zeros(23), dense_points=128, max_nfev=20)
    profile = EqProfile(1, FREQUENCIES, np.zeros(23), -3.0, "test")
    processor = EqualizerProcessor(48_000, 2, profile, fitted_result=fitted)

    def fail(*args, **kwargs):
        raise AssertionError("optimizer entered realtime process")

    monkeypatch.setattr("earloop.audio.fitted_eq.least_squares", fail)
    output = processor.process(np.zeros((128, 2), dtype=np.float32))
    assert output.shape == (128, 2)


def test_manual_preamp_lock_and_rename_preserve_exact_curve() -> None:
    storage = _storage()
    original = storage.get_profiles()[0]

    renamed = storage.update_profile(profile_id=original.profile_id, name="Renamed", update_kind="rename")[0]
    assert renamed.name == "Renamed"
    assert renamed.eq_db == original.eq_db
    assert renamed.preamp_db == original.preamp_db

    unlocked = storage.update_profile(profile_id=original.profile_id, preamp_auto_locked=False, update_kind="lock")[0]
    assert unlocked.preamp_auto_locked is False
    assert unlocked.preamp_db == original.preamp_db

    for requested, expected in [(-30.0, -16.0), (0.0, 0.0), (12.0, 6.0)]:
        updated = storage.update_profile(profile_id=original.profile_id, preamp_db=requested, update_kind="preamp")[0]
        assert updated.preamp_db == expected
        assert updated.eq_db == original.eq_db


def test_old_profile_defaults_lock_to_false_and_roundtrip_keeps_preamp_and_lock() -> None:
    payload = _profile().to_dict()
    payload.pop("preampAutoLocked")
    migrated = SavedProfile.from_dict(payload)
    assert migrated.preamp_auto_locked is False

    payload["preampDb"] = -9.4
    payload["preampAutoLocked"] = True
    restored = SavedProfile.from_dict(payload)
    assert restored.preamp_db == -9.4
    assert restored.preamp_auto_locked is True


def test_exact_reset_and_save_as_new_copy_preamp_and_lock_without_remap() -> None:
    storage = _storage()
    original = storage.get_profiles()[0]
    storage.update_profile(profile_id=original.profile_id, preamp_db=3.0, preamp_auto_locked=False, update_kind="preamp")
    reset = storage.update_profile(
        profile_id=original.profile_id,
        name=original.name,
        params=original.params.to_dict(),
        z_contract=original.z_contract,
        frequencies=original.frequencies,
        eq_db=original.eq_db,
        preamp_db=original.preamp_db,
        preamp_auto_locked=original.preamp_auto_locked,
        update_kind="exact",
    )[0]
    assert reset.eq_db == original.eq_db
    assert reset.preamp_db == -7.3
    assert reset.preamp_auto_locked is True

    candidate = {
        "params": reset.params.to_dict(),
        "frequencies": reset.frequencies,
        "eqDb": reset.eq_db,
        "preampDb": reset.preamp_db,
        "preampAutoLocked": reset.preamp_auto_locked,
        "zContract": reset.z_contract,
    }
    result = storage.save_profile(
        name="Copy",
        final_choice="A",
        pair_a=candidate,
        pair_b=candidate,
        pipeline_config=reset.pipeline_config.to_dict(),
        session_base_params=reset.params.to_dict(),
    )
    copied = SavedProfile.from_dict(result["savedProfile"])
    assert copied.eq_db == reset.eq_db
    assert copied.preamp_db == reset.preamp_db
    assert copied.preamp_auto_locked is True
