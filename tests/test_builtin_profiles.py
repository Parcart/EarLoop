from __future__ import annotations

import numpy as np

from earloop.engine.builtin_profiles import (
    BUILTIN_PROFILE_Z_CONTRACTS,
    MLP_FREQUENCIES_23,
    builtin_profiles,
)
from earloop.engine.persistence import load_persisted_domain_state, save_persisted_domain_state
from earloop.engine.personalization_runtime import DesktopPersonalizationRuntime
from earloop.engine.storage import _migrate_builtin_profiles
from earloop.engine.types import DomainState, EngineAudioConfig, EngineConfig, PerceptualParams, PipelineConfig, SavedProfile


def _legacy_profile(profile_id: str) -> SavedProfile:
    return SavedProfile(
        profile_id=profile_id,
        name=profile_id,
        params=PerceptualParams(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        pipeline_config=PipelineConfig("old", "old", "old"),
    )


def test_builtin_profile_curves_are_production_mlp_outputs() -> None:
    runtime = DesktopPersonalizationRuntime()
    profiles = builtin_profiles()

    assert [profile.profile_id for profile in profiles] == [
        "preset-bass-boost",
        "preset-detail",
        "preset-vocal-clarity",
    ]
    for profile in profiles:
        z_contract = np.asarray(BUILTIN_PROFILE_Z_CONTRACTS[profile.profile_id], dtype=np.float64)
        expected_curve = runtime.mapper.map_one(z_contract)
        np.testing.assert_allclose(profile.eq_db, expected_curve, rtol=0.0, atol=5.0e-7)
        np.testing.assert_allclose(profile.frequencies, MLP_FREQUENCIES_23, rtol=0.0, atol=0.0)
        assert len(profile.eq_db) == len(profile.frequencies) == 23
        assert profile.preamp_db <= -float(np.max(expected_curve)) + 0.051
        assert profile.pipeline_config.mapper_id == "numpy-model-b-contract-controllable-mlp"


def test_legacy_builtins_are_replaced_without_removing_user_profiles() -> None:
    user_profile = SavedProfile(
        profile_id="user-profile",
        name="Пользовательский",
        params=PerceptualParams(0.1, 0.0, 0.0, 0.0, 0.0, 0.0),
        pipeline_config=PipelineConfig("model", "eq", "mapper"),
    )
    profiles, active_profile_id, migrated = _migrate_builtin_profiles(
        [_legacy_profile("wave"), _legacy_profile("night"), _legacy_profile("soft"), _legacy_profile("preset-v-shape"), user_profile],
        "night",
    )

    assert migrated is True
    assert active_profile_id == "preset-bass-boost"
    assert [profile.profile_id for profile in profiles][-1] == "user-profile"
    assert not {"wave", "night", "soft", "preset-v-shape"}.intersection(profile.profile_id for profile in profiles)


def test_persisted_profiles_keep_exact_runtime_curves(tmp_path) -> None:
    state_path = tmp_path / "domain-state.json"
    profile = builtin_profiles()[1]
    state = DomainState(
        profiles=[profile],
        config=EngineConfig(
            audio=EngineAudioConfig("input", "capture", "output", "48000", "2"),
            active_profile_id=profile.profile_id,
        ),
        session=None,
    )

    save_persisted_domain_state(state, state_path)
    restored = load_persisted_domain_state(state_path)

    assert restored is not None
    np.testing.assert_array_equal(restored.profiles[0].frequencies, profile.frequencies)
    np.testing.assert_array_equal(restored.profiles[0].eq_db, profile.eq_db)
    assert restored.profiles[0].preamp_db == profile.preamp_db
    assert restored.profiles[0].z_contract == profile.z_contract
