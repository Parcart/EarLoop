from __future__ import annotations

import math
import os
import re
from datetime import datetime, timezone
from uuid import uuid4
from dataclasses import replace
from typing import Any

import numpy as np

from earloop import __version__ as EARLOOP_VERSION
from earloop.ml.preference.linear import LinearPreferenceModel
from earloop.ml.types import PerceptualPair, PerceptualProfile, PreferenceChoice
from earloop.utils.logging_utils import setup_logger

from .builtin_profiles import BUILTIN_PROFILE_IDS, LEGACY_BUILTIN_PROFILE_IDS, builtin_profiles
from .persistence import (
    append_event_log_entry,
    describe_runtime_paths,
    load_or_create_user_identity,
    save_user_identity,
    load_persisted_domain_state,
    save_persisted_domain_state,
)
from .personalization_runtime import DesktopPersonalizationRuntime
from .types import (
    DomainState,
    EngineAudioConfig,
    EngineConfig,
    EngineStatus,
    MainRuntimeState,
    PairData,
    PerceptualParams,
    PipelineConfig,
    SavedProfile,
    SessionSnapshot,
    SessionState,
)


DEFAULT_PROFILE_NAME = "Новый профиль"
SESSION_DEFAULT_PROFILE_ID = "__default__"
INITIAL_ITERATION = 12
INITIAL_PROGRESS = 62
PIPELINE_CATALOG = {
    "models": [
        {"id": "logistic-distance-preference-v6", "label": "Logistic Distance Preference v6"},
    ],
    "eqs": [
        {"id": "23-band-eq-v6", "label": "23-band EQ"},
    ],
    "mappers": [
        {"id": "numpy-model-b-contract-controllable-mlp", "label": "Contract 8D -> 23-band mapper"},
    ],
    "generators": [
        {"id": "contract-pair-generator-v6", "label": "Contract Pair Generator v6"},
    ],
    "strategies": [
        {"id": "phase_aware_feedback", "label": "Phase-aware feedback"},
    ],
}
STARTUP_STEPS = [
    "Инициализация аудиомоста",
    "Загрузка mapper-модели",
    "Запуск real personalization runtime",
    "Генерация A/B-пары",
]
PERCEPTUAL_DIM = 6
MODEL_VERSION = "linear_preference_v1"
EVENT_LOG_TAIL_LIMIT = 128
STRICT_DESKTOP_ENV_VARS = ("EARLOOP_STRICT_DESKTOP_MODE", "EARLOOP_APP_IS_PACKAGED")


def _default_profile_params() -> PerceptualParams:
    return PerceptualParams(
        bass=0.18,
        tilt=-0.08,
        presence=0.24,
        air=0.16,
        lowmid=-0.12,
        sparkle=0.20,
    )


def _default_audio_config() -> EngineAudioConfig:
    return EngineAudioConfig(
        capture_source_type="input",
        capture_device_id="CABLE Output (VB-Audio Virtual Cable)",
        output_device_id="Динамики (Razer Barracuda X 2.4)",
        sample_rate="48000",
        channels="2",
    )


def _default_pipeline_config() -> PipelineConfig:
    return PipelineConfig(
        model_id="logistic-distance-preference-v6",
        eq_id="23-band-eq-v6",
        mapper_id="numpy-model-b-contract-controllable-mlp",
        generator_id="contract-pair-generator-v6",
        strategy_id="phase_aware_feedback",
    )


def _initial_profiles() -> list[SavedProfile]:
    return builtin_profiles()


def _migrate_builtin_profiles(
    profiles: list[SavedProfile],
    active_profile_id: str,
) -> tuple[list[SavedProfile], str, bool]:
    if not any(profile.profile_id in LEGACY_BUILTIN_PROFILE_IDS for profile in profiles):
        return profiles, active_profile_id, False

    user_profiles = [
        profile for profile in profiles
        if profile.profile_id not in LEGACY_BUILTIN_PROFILE_IDS
        and profile.profile_id not in BUILTIN_PROFILE_IDS
    ]
    migrated_profiles = [*builtin_profiles(), *user_profiles]
    migrated_active_id = (
        migrated_profiles[0].profile_id
        if active_profile_id in LEGACY_BUILTIN_PROFILE_IDS
        else active_profile_id
    )
    return migrated_profiles, migrated_active_id, True


def _clone_params(params: PerceptualParams) -> PerceptualParams:
    return replace(params)


def _clone_pipeline_config(config: PipelineConfig) -> PipelineConfig:
    return replace(config)


def _clone_profile(profile: SavedProfile) -> SavedProfile:
    return SavedProfile(
        profile_id=profile.profile_id,
        name=profile.name,
        params=_clone_params(profile.params),
        pipeline_config=_clone_pipeline_config(profile.pipeline_config),
        frequencies=list(profile.frequencies),
        eq_db=list(profile.eq_db),
        preamp_db=profile.preamp_db,
        preamp_auto_locked=profile.preamp_auto_locked,
        z_contract=list(profile.z_contract),
        metadata=dict(profile.metadata),
    )


def _profile_has_production_mapper_curve(profile: SavedProfile) -> bool:
    return (
        len(profile.frequencies) == 23
        and len(profile.eq_db) == 23
        and profile.pipeline_config.mapper_id == "numpy-model-b-contract-controllable-mlp"
    )


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def _pseudo_random(seed: float) -> float:
    value = math.sin(seed * 12.9898) * 43758.5453
    return value - math.floor(value)


def _build_pair(seed: int, key: str, base_params: PerceptualParams) -> PairData:
    key_offset = 0.71 if key == "A" else 1.37

    def sample(n: float, scale: float = 1.0) -> float:
        return (_pseudo_random(seed + key_offset + n) * 2.0 - 1.0) * scale

    params = PerceptualParams(
        bass=round(_clamp(base_params.bass + sample(0.11, 0.42), -1.0, 1.0), 2),
        tilt=round(_clamp(base_params.tilt + sample(0.29, 0.24), -1.0, 1.0), 2),
        presence=round(_clamp(base_params.presence + sample(0.43, 0.38), -1.0, 1.0), 2),
        air=round(_clamp(base_params.air + sample(0.67, 0.32), -1.0, 1.0), 2),
        lowmid=round(_clamp(base_params.lowmid + sample(0.91, 0.28), -1.0, 1.0), 2),
        sparkle=round(_clamp(base_params.sparkle + sample(1.17, 0.35), -1.0, 1.0), 2),
    )
    score = round(
        params.bass * 0.42
        + params.presence * 0.36
        + params.sparkle * 0.28
        - abs(params.tilt) * 0.18
        - abs(params.lowmid) * 0.08
        + (0.24 if key == "A" else -0.06),
        2,
    )
    return PairData(pair_id=key, params=params, score=score)


def _blend_params(base_params: PerceptualParams, target_params: PerceptualParams, ratio: float) -> PerceptualParams:
    return PerceptualParams(
        bass=round(_clamp(base_params.bass + (target_params.bass - base_params.bass) * ratio, -1.0, 1.0), 2),
        tilt=round(_clamp(base_params.tilt + (target_params.tilt - base_params.tilt) * ratio, -1.0, 1.0), 2),
        presence=round(_clamp(base_params.presence + (target_params.presence - base_params.presence) * ratio, -1.0, 1.0), 2),
        air=round(_clamp(base_params.air + (target_params.air - base_params.air) * ratio, -1.0, 1.0), 2),
        lowmid=round(_clamp(base_params.lowmid + (target_params.lowmid - base_params.lowmid) * ratio, -1.0, 1.0), 2),
        sparkle=round(_clamp(base_params.sparkle + (target_params.sparkle - base_params.sparkle) * ratio, -1.0, 1.0), 2),
    )


def _apply_feedback(params: PerceptualParams, feedback: str) -> PerceptualParams:
    if feedback == "more_bass":
        return PerceptualParams(
            bass=round(_clamp(params.bass + 0.14, -1.0, 1.0), 2),
            tilt=round(_clamp(params.tilt - 0.03, -1.0, 1.0), 2),
            presence=params.presence,
            air=params.air,
            lowmid=round(_clamp(params.lowmid + 0.04, -1.0, 1.0), 2),
            sparkle=params.sparkle,
        )
    if feedback == "less_harsh":
        return PerceptualParams(
            bass=params.bass,
            tilt=round(_clamp(params.tilt - 0.06, -1.0, 1.0), 2),
            presence=round(_clamp(params.presence - 0.10, -1.0, 1.0), 2),
            air=round(_clamp(params.air - 0.02, -1.0, 1.0), 2),
            lowmid=round(_clamp(params.lowmid + 0.05, -1.0, 1.0), 2),
            sparkle=round(_clamp(params.sparkle - 0.06, -1.0, 1.0), 2),
        )
    if feedback == "more_air":
        return PerceptualParams(
            bass=params.bass,
            tilt=round(_clamp(params.tilt + 0.04, -1.0, 1.0), 2),
            presence=round(_clamp(params.presence - 0.06, -1.0, 1.0), 2),
            air=round(_clamp(params.air + 0.12, -1.0, 1.0), 2),
            lowmid=round(_clamp(params.lowmid - 0.03, -1.0, 1.0), 2),
            sparkle=round(_clamp(params.sparkle + 0.08, -1.0, 1.0), 2),
        )
    if feedback == "warmer":
        return PerceptualParams(
            bass=round(_clamp(params.bass + 0.06, -1.0, 1.0), 2),
            tilt=round(_clamp(params.tilt - 0.06, -1.0, 1.0), 2),
            presence=round(_clamp(params.presence - 0.07, -1.0, 1.0), 2),
            air=round(_clamp(params.air - 0.05, -1.0, 1.0), 2),
            lowmid=round(_clamp(params.lowmid + 0.10, -1.0, 1.0), 2),
            sparkle=round(_clamp(params.sparkle - 0.04, -1.0, 1.0), 2),
        )
    return _clone_params(params)


def _params_to_vector(params: PerceptualParams) -> np.ndarray:
    return np.asarray(
        [
            params.bass,
            params.tilt,
            params.presence,
            params.air,
            params.lowmid,
            params.sparkle,
        ],
        dtype=np.float32,
    )


def _params_to_profile(params: PerceptualParams, *, profile_id: str | None = None) -> PerceptualProfile:
    return PerceptualProfile(values=_params_to_vector(params), profile_id=profile_id)


def _model_state_from_session(session: SessionState | None) -> dict[str, Any]:
    if session is not None and isinstance(session.model_state, dict) and session.model_state.get("weights"):
        return dict(session.model_state)
    return {
        "modelType": "linear_preference",
        "dim": PERCEPTUAL_DIM,
        "learningRate": 0.1,
        "l2Reg": 0.0,
        "weights": [0.0] * PERCEPTUAL_DIM,
        "version": 1,
    }


def _serialize_model_state(model: LinearPreferenceModel) -> dict[str, Any]:
    state = model.get_state()
    return {
        "modelType": state.model_type,
        "dim": state.dim,
        "learningRate": state.learning_rate,
        "l2Reg": state.l2_reg,
        "weights": [float(x) for x in state.weights],
        "version": state.version,
    }


def _build_candidate_pool(base_params: PerceptualParams, *, pair_version: int, pool_size: int = 14) -> list[PerceptualParams]:
    # candidate[0] stays close to base to keep local continuity.
    params_pool: list[PerceptualParams] = [PerceptualParams(**base_params.to_dict())]
    scales = (0.30, 0.18, 0.26, 0.24, 0.22, 0.25)
    for i in range(pool_size):
        seed = pair_version * 100 + i + 1

        def sample(axis: int, scale: float) -> float:
            return (_pseudo_random(seed + axis * 0.173) * 2.0 - 1.0) * scale

        params_pool.append(
            PerceptualParams(
                bass=round(_clamp(base_params.bass + sample(1, scales[0]), -1.0, 1.0), 2),
                tilt=round(_clamp(base_params.tilt + sample(2, scales[1]), -1.0, 1.0), 2),
                presence=round(_clamp(base_params.presence + sample(3, scales[2]), -1.0, 1.0), 2),
                air=round(_clamp(base_params.air + sample(4, scales[3]), -1.0, 1.0), 2),
                lowmid=round(_clamp(base_params.lowmid + sample(5, scales[4]), -1.0, 1.0), 2),
                sparkle=round(_clamp(base_params.sparkle + sample(6, scales[5]), -1.0, 1.0), 2),
            )
        )
    return params_pool


def _resolve_event_type(*, selected_target: str, feedback: str) -> str | None:
    if selected_target in {"A", "B"}:
        return "pair_choice"
    if selected_target == "base" and feedback != "none":
        return "directional_feedback"
    return None


def _slugify_profile_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower())
    slug = slug.strip("-")
    return slug or "profile"


def _is_strict_desktop_mode() -> bool:
    return any(os.getenv(name) == "1" for name in STRICT_DESKTOP_ENV_VARS)


def _is_mock_device_id(device_id: str) -> bool:
    return str(device_id).strip().lower().startswith("mock-")


def _contains_mock_audio_devices(config: EngineAudioConfig) -> bool:
    return _is_mock_device_id(config.capture_device_id) or _is_mock_device_id(config.output_device_id)


class InMemoryEngineStorage:
    def __init__(self) -> None:
        self._logger = setup_logger("earloop.engine-storage")
        self._personalization_runtime = DesktopPersonalizationRuntime()
        self._app_build_version = str(EARLOOP_VERSION)
        self._user_identity = load_or_create_user_identity()
        if not self._user_identity.get("appBuildVersion"):
            self._user_identity["appBuildVersion"] = self._app_build_version
            save_user_identity(self._user_identity)

        persisted_state = load_persisted_domain_state()
        persist_sanitized_state = False
        if persisted_state is not None:
            migrated_profiles, migrated_active_profile_id, profiles_migrated = _migrate_builtin_profiles(
                persisted_state.profiles,
                persisted_state.config.active_profile_id,
            )
            persist_sanitized_state = persist_sanitized_state or profiles_migrated
            persisted_config = EngineConfig(
                audio=replace(persisted_state.config.audio),
                active_profile_id=migrated_active_profile_id,
                processing_enabled=persisted_state.config.processing_enabled,
            )
            if _is_strict_desktop_mode() and _contains_mock_audio_devices(persisted_config.audio):
                self._logger.error(
                    "mock device ids found in persisted config for strict desktop mode; resetting audio config: input=%s output=%s",
                    persisted_config.audio.capture_device_id,
                    persisted_config.audio.output_device_id,
                )
                persisted_config.audio = _default_audio_config()
                persist_sanitized_state = True
            if (
                str(persisted_config.audio.capture_device_id).strip()
                and str(persisted_config.audio.capture_device_id).strip()
                == str(persisted_config.audio.output_device_id).strip()
            ):
                self._logger.error(
                    "invalid persisted audio route found; clearing output selection: input=%s output=%s",
                    persisted_config.audio.capture_device_id,
                    persisted_config.audio.output_device_id,
                )
                persisted_config.audio.output_device_id = ""
                persist_sanitized_state = True
            self._state = DomainState(
                profiles=[_clone_profile(profile) for profile in migrated_profiles],
                config=persisted_config,
                session=None,
            )
        else:
            initial_profiles = _initial_profiles()
            self._state = DomainState(
                profiles=[_clone_profile(profile) for profile in initial_profiles],
                config=EngineConfig(
                    audio=_default_audio_config(),
                    active_profile_id=initial_profiles[0].profile_id,
                    processing_enabled=True,
                ),
                session=None,
            )
        upgraded_profiles: list[SavedProfile] = []
        for profile in self._state.profiles:
            if _profile_has_production_mapper_curve(profile):
                upgraded_profiles.append(_clone_profile(profile))
                continue
            mapped = self._personalization_runtime.map_profile_params(profile.params)
            upgraded_profiles.append(SavedProfile(
                profile_id=profile.profile_id,
                name=profile.name,
                params=_clone_params(profile.params),
                pipeline_config=self._personalization_runtime.default_pipeline_config(),
                frequencies=[float(value) for value in mapped["frequencies"]],
                eq_db=[float(value) for value in mapped["eqDb"]],
                preamp_db=float(mapped["preampDb"]),
                preamp_auto_locked=profile.preamp_auto_locked,
                z_contract=[float(value) for value in mapped["zContract"]],
                metadata=dict(profile.metadata),
            ))
            persist_sanitized_state = True
        self._state.profiles = upgraded_profiles
        if persist_sanitized_state:
            self._persist_domain_state()

    def _persist_domain_state(self) -> None:
        save_persisted_domain_state(
            DomainState(
                profiles=self.get_profiles(),
                config=self.get_engine_config(),
                session=None,
            )
        )

    def get_profiles(self) -> list[SavedProfile]:
        return [_clone_profile(profile) for profile in self._state.profiles]

    def get_active_profile(self) -> SavedProfile | None:
        return next(
            (_clone_profile(profile) for profile in self._state.profiles if profile.profile_id == self._state.config.active_profile_id),
            None,
        )

    def get_engine_status(self) -> EngineStatus:
        mapper_status = self._personalization_runtime.mapper_status()
        pipeline_catalog = self._personalization_runtime.pipeline_catalog()
        return EngineStatus(
            default_profile_name=DEFAULT_PROFILE_NAME,
            default_profile_params=_default_profile_params(),
            default_pipeline_config=self._personalization_runtime.default_pipeline_config(),
            initial_iteration=0,
            initial_progress=0,
            pipeline_catalog={key: [dict(option) for option in value] for key, value in pipeline_catalog.items()},
            session_default_profile_id=SESSION_DEFAULT_PROFILE_ID,
            startup_steps=self._personalization_runtime.startup_steps(),
            backend_mode="real",
            log_paths={**describe_runtime_paths(), "mapperModelPath": str(mapper_status["modelPath"])},
        )

    def get_engine_config(self) -> EngineConfig:
        return EngineConfig(
            audio=replace(self._state.config.audio),
            active_profile_id=self._state.config.active_profile_id,
            processing_enabled=self._state.config.processing_enabled,
        )

    def get_main_state(self) -> MainRuntimeState:
        active_profile = self.get_active_profile()
        return MainRuntimeState(
            processing_enabled=self._state.config.processing_enabled,
            active_profile_id=active_profile.profile_id if active_profile is not None else None,
            active_profile_name=active_profile.name if active_profile is not None else None,
        )

    def get_domain_state(self) -> DomainState:
        session = None if self._state.session is None else replace(
            self._state.session,
            session_base_params=_clone_params(self._state.session.session_base_params),
            pipeline_config=_clone_pipeline_config(self._state.session.pipeline_config),
            current_base_params=_clone_params(self._state.session.current_base_params),
            current_pair_a=(
                None if self._state.session.current_pair_a is None
                else PairData(
                    pair_id=self._state.session.current_pair_a.pair_id,
                    params=_clone_params(self._state.session.current_pair_a.params),
                    score=self._state.session.current_pair_a.score,
                    frequencies=list(self._state.session.current_pair_a.frequencies),
                    eq_db=list(self._state.session.current_pair_a.eq_db),
                    z_contract=list(self._state.session.current_pair_a.z_contract),
                    debug=dict(self._state.session.current_pair_a.debug),
                )
            ),
            current_pair_b=(
                None if self._state.session.current_pair_b is None
                else PairData(
                    pair_id=self._state.session.current_pair_b.pair_id,
                    params=_clone_params(self._state.session.current_pair_b.params),
                    score=self._state.session.current_pair_b.score,
                    frequencies=list(self._state.session.current_pair_b.frequencies),
                    eq_db=list(self._state.session.current_pair_b.eq_db),
                    z_contract=list(self._state.session.current_pair_b.z_contract),
                    debug=dict(self._state.session.current_pair_b.debug),
                )
            ),
            history=[dict(entry) for entry in self._state.session.history],
            model_state=dict(self._state.session.model_state),
            event_log_tail=[dict(entry) for entry in self._state.session.event_log_tail],
            debug=dict(self._state.session.debug),
        )
        return DomainState(
            profiles=self.get_profiles(),
            config=self.get_engine_config(),
            session=session,
        )

    def resolve_session_preview_target(self, *, session_id: str, target: str, iteration: int | None = None, pair_version: int | None = None) -> dict[str, Any]:
        current_session = self._state.session
        if current_session is None:
            raise RuntimeError("No active session to preview")
        if current_session.session_id != session_id:
            raise RuntimeError(
                f"Preview session {session_id!r} does not match the active session "
                f"{current_session.session_id!r}"
            )

        resolved = self._personalization_runtime.resolve_preview_curve(
            session_id=session_id,
            target=target,
            iteration=iteration,
            pair_version=pair_version,
        )
        runtime_frequencies = list(resolved.get("frequencies", []))
        runtime_eq_db = list(resolved.get("eqDb", []))
        if iteration is not None:
            return {
                "params": PerceptualParams.from_dict(resolved["params"]),
                "label": str(resolved["label"]),
                "frequencies": runtime_frequencies,
                "eqDb": runtime_eq_db,
                "curveSource": str(resolved.get("curveSource", "session_history_23_band")),
                "iteration": int(resolved["iteration"]),
                "pairVersion": int(resolved["pairVersion"]),
            }

        if target == "A":
            if current_session.current_pair_a is None:
                raise RuntimeError("Session pair A is unavailable")
            pair = current_session.current_pair_a
            return {
                "params": _clone_params(pair.params),
                "label": "Вариант A",
                "frequencies": runtime_frequencies or list(pair.frequencies),
                "eqDb": runtime_eq_db or list(pair.eq_db),
                "curveSource": "session_pair_23_band",
            }

        if target == "B":
            if current_session.current_pair_b is None:
                raise RuntimeError("Session pair B is unavailable")
            pair = current_session.current_pair_b
            return {
                "params": _clone_params(pair.params),
                "label": "Вариант B",
                "frequencies": runtime_frequencies or list(pair.frequencies),
                "eqDb": runtime_eq_db or list(pair.eq_db),
                "curveSource": "session_pair_23_band",
            }

        if len(runtime_frequencies) != 23 or len(runtime_eq_db) != 23:
            mapped_base = self._personalization_runtime.map_profile_params(current_session.current_base_params)
            runtime_frequencies = list(mapped_base["frequencies"])
            runtime_eq_db = list(mapped_base["eqDb"])

        return {
            "params": _clone_params(current_session.current_base_params),
            "label": current_session.current_base_label,
            "frequencies": runtime_frequencies,
            "eqDb": runtime_eq_db,
            "curveSource": "session_state_23_band",
        }

    def update_engine_config(self, payload: dict[str, Any]) -> EngineConfig:
        audio_payload = payload.get("audio", {})
        defaults_payload = payload.get("defaults", {})
        runtime_payload = payload.get("runtime", {})
        current = self._state.config
        next_active = str(defaults_payload.get("activeProfileId", current.active_profile_id))
        if not any(profile.profile_id == next_active for profile in self._state.profiles):
            next_active = self._state.profiles[0].profile_id if self._state.profiles else SESSION_DEFAULT_PROFILE_ID

        next_config = EngineConfig(
            audio=EngineAudioConfig(
                capture_source_type=str(audio_payload.get("captureSourceType", current.audio.capture_source_type)),
                capture_device_id=str(audio_payload.get("captureDeviceId", audio_payload.get("inputDeviceId", current.audio.capture_device_id))),
                output_device_id=str(audio_payload.get("outputDeviceId", current.audio.output_device_id)),
                sample_rate=str(audio_payload.get("sampleRate", current.audio.sample_rate)),
                channels=str(audio_payload.get("channels", current.audio.channels)),
                capture_device_name=(
                    str(audio_payload["captureDeviceName"])
                    if audio_payload.get("captureDeviceName")
                    else current.audio.capture_device_name
                ),
                capture_device_hostapi=(
                    str(audio_payload["captureDeviceHostapi"])
                    if audio_payload.get("captureDeviceHostapi")
                    else current.audio.capture_device_hostapi
                ),
                output_device_name=(
                    str(audio_payload["outputDeviceName"])
                    if audio_payload.get("outputDeviceName")
                    else current.audio.output_device_name
                ),
                output_device_hostapi=(
                    str(audio_payload["outputDeviceHostapi"])
                    if audio_payload.get("outputDeviceHostapi")
                    else current.audio.output_device_hostapi
                ),
            ),
            active_profile_id=next_active,
            processing_enabled=bool(runtime_payload.get("processingEnabled", current.processing_enabled)),
        )
        if _is_strict_desktop_mode() and _contains_mock_audio_devices(next_config.audio):
            self._logger.error(
                "blocked mock audio config in strict desktop mode: input=%s output=%s",
                next_config.audio.capture_device_id,
                next_config.audio.output_device_id,
            )
            raise ValueError("Mock audio device ids are not allowed in packaged desktop mode")
        if next_config.audio.capture_device_id.isdigit() or next_config.audio.output_device_id.isdigit():
            self._logger.error(
                "blocked transient PortAudio index before persistence: input=%s output=%s",
                next_config.audio.capture_device_id,
                next_config.audio.output_device_id,
            )
            raise ValueError("Transient PortAudio device indexes cannot be persisted")
        if (
            str(next_config.audio.capture_device_id).strip()
            and str(next_config.audio.capture_device_id).strip()
            == str(next_config.audio.output_device_id).strip()
        ):
            self._logger.error(
                "blocked invalid audio config before persistence: input=%s output=%s",
                next_config.audio.capture_device_id,
                next_config.audio.output_device_id,
            )
            raise ValueError("Capture and output devices must be different")

        self._state.config = next_config
        self._persist_domain_state()
        return self.get_engine_config()

    def set_active_profile(self, *, profile_id: str) -> MainRuntimeState:
        if not any(profile.profile_id == profile_id for profile in self._state.profiles):
            raise KeyError(f"profileId:{profile_id}")
        self._state.config.active_profile_id = profile_id
        self._persist_domain_state()
        return self.get_main_state()

    def set_processing_enabled(self, *, enabled: bool) -> MainRuntimeState:
        self._state.config.processing_enabled = bool(enabled)
        self._persist_domain_state()
        return self.get_main_state()

    def update_profile(
        self,
        *,
        profile_id: str,
        name: str | None = None,
        params: dict[str, Any] | None = None,
        z_contract: list[float] | None = None,
        frequencies: list[float] | None = None,
        eq_db: list[float] | None = None,
        preamp_db: float | None = None,
        preamp_auto_locked: bool | None = None,
        update_kind: str | None = None,
        pipeline_config: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        expected_active_profile_id: str | None = None,
    ) -> list[SavedProfile]:
        if expected_active_profile_id is not None and self._state.config.active_profile_id != expected_active_profile_id:
            return self.get_profiles()
        next_profiles: list[SavedProfile] = []
        kind = str(update_kind or "legacy")
        has_exact_curve = frequencies is not None and eq_db is not None and preamp_db is not None
        should_map = kind in {"legacy", "perceptual"} and not has_exact_curve
        mapped_from_z = None if not should_map else (
            self._personalization_runtime.map_profile_z_contract(z_contract) if z_contract is not None else None
        )
        if kind in {"legacy", "perceptual"} and mapped_from_z is None and params is None and not has_exact_curve:
            raise ValueError("params or zContract is required")
        found = False
        for profile in self._state.profiles:
            if profile.profile_id == profile_id:
                found = True
                if kind in {"rename", "preamp", "lock"}:
                    next_profiles.append(SavedProfile(
                        profile_id=profile.profile_id,
                        name=profile.name if name is None else name,
                        params=_clone_params(profile.params),
                        pipeline_config=_clone_pipeline_config(profile.pipeline_config),
                        frequencies=list(profile.frequencies),
                        eq_db=list(profile.eq_db),
                        preamp_db=profile.preamp_db if preamp_db is None else max(-16.0, min(6.0, float(preamp_db))),
                        preamp_auto_locked=profile.preamp_auto_locked if preamp_auto_locked is None else bool(preamp_auto_locked),
                        z_contract=list(profile.z_contract),
                        metadata=dict(profile.metadata),
                    ))
                    continue
                next_params = PerceptualParams.from_dict(
                    mapped_from_z["params"] if mapped_from_z is not None else (params or profile.params.to_dict())
                )
                preserve_runtime_curve = not has_exact_curve and mapped_from_z is None and next_params == profile.params
                mapped = None if has_exact_curve else (
                    mapped_from_z if mapped_from_z is not None else (None if preserve_runtime_curve else self._personalization_runtime.map_profile_params(next_params))
                )
                next_profiles.append(SavedProfile(
                    profile_id=profile.profile_id,
                    name=profile.name if name is None else name,
                    params=next_params,
                    pipeline_config=PipelineConfig.from_dict(pipeline_config) if pipeline_config is not None else _clone_pipeline_config(profile.pipeline_config),
                    frequencies=[float(value) for value in frequencies] if has_exact_curve else (list(profile.frequencies) if preserve_runtime_curve else list(mapped["frequencies"])),
                    eq_db=[float(value) for value in eq_db] if has_exact_curve else (list(profile.eq_db) if preserve_runtime_curve else list(mapped["eqDb"])),
                    preamp_db=float(preamp_db) if has_exact_curve else (profile.preamp_db if preserve_runtime_curve else float(mapped["preampDb"])),
                    preamp_auto_locked=profile.preamp_auto_locked if preamp_auto_locked is None else bool(preamp_auto_locked),
                    z_contract=[float(value) for value in (z_contract or [])] if has_exact_curve else (list(profile.z_contract) if preserve_runtime_curve else list(mapped["zContract"])),
                    metadata=dict(metadata) if metadata is not None else dict(profile.metadata),
                ))
            else:
                next_profiles.append(_clone_profile(profile))
        if not found:
            raise KeyError(f"profileId:{profile_id}")
        self._state.profiles = next_profiles
        self._persist_domain_state()
        return self.get_profiles()

    def map_profile_params(self, *, params: dict[str, Any] | None = None, z_contract: list[float] | None = None) -> dict[str, Any]:
        """Map editor controls through the same production MLP used by sessions."""
        if z_contract is not None:
            return self._personalization_runtime.map_profile_z_contract(z_contract)
        if params is None:
            raise ValueError("params or zContract is required")
        return self._personalization_runtime.map_profile_params(PerceptualParams.from_dict(params))

    def delete_profile(self, *, profile_id: str) -> list[SavedProfile]:
        if not any(profile.profile_id == profile_id for profile in self._state.profiles):
            raise KeyError(f"profileId:{profile_id}")
        self._state.profiles = [profile for profile in self._state.profiles if profile.profile_id != profile_id]
        if not any(profile.profile_id == self._state.config.active_profile_id for profile in self._state.profiles):
            self._state.config.active_profile_id = self._state.profiles[0].profile_id if self._state.profiles else SESSION_DEFAULT_PROFILE_ID
        self._persist_domain_state()
        return self.get_profiles()

    def save_profile(
        self,
        *,
        name: str,
        final_choice: str,
        pair_a: dict[str, Any],
        pair_b: dict[str, Any],
        pipeline_config: dict[str, Any],
        session_base_params: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        pair_a_params = PerceptualParams.from_dict(pair_a["params"])
        pair_b_params = PerceptualParams.from_dict(pair_b["params"])
        fallback_params = PerceptualParams.from_dict(session_base_params)
        chosen_params = pair_a_params if final_choice == "A" else pair_b_params if final_choice == "B" else fallback_params
        chosen_pair = pair_a if final_choice == "A" else pair_b if final_choice == "B" else None
        chosen_frequencies = [float(value) for value in (chosen_pair or {}).get("frequencies", [])]
        chosen_eq_db = [float(value) for value in (chosen_pair or {}).get("eqDb", (chosen_pair or {}).get("eq_db", []))]
        mapped = None if len(chosen_frequencies) == len(chosen_eq_db) == 23 else self._personalization_runtime.map_profile_params(chosen_params)
        if mapped is None and (chosen_pair or {}).get("preampDb", (chosen_pair or {}).get("preamp_db")) is None:
            raise ValueError("preampDb is required when saving an exact EQ curve")
        slug = _slugify_profile_name(name)
        profile_id = slug
        suffix = 1
        existing_ids = {profile.profile_id for profile in self._state.profiles}
        while profile_id in existing_ids:
            suffix += 1
            profile_id = f"{slug}-{suffix}"
        saved_profile = SavedProfile(
            profile_id=profile_id,
            name=name,
            params=chosen_params,
            pipeline_config=PipelineConfig.from_dict(pipeline_config),
            frequencies=chosen_frequencies if mapped is None else list(mapped["frequencies"]),
            eq_db=chosen_eq_db if mapped is None else list(mapped["eqDb"]),
            preamp_db=float((chosen_pair or {}).get("preampDb", (chosen_pair or {}).get("preamp_db"))) if mapped is None else float(mapped["preampDb"]),
            preamp_auto_locked=bool((chosen_pair or {}).get("preampAutoLocked", (chosen_pair or {}).get("preamp_auto_locked", False))),
            z_contract=[float(value) for value in (chosen_pair or {}).get("zContract", (chosen_pair or {}).get("z_contract", []))] if mapped is None else list(mapped["zContract"]),
            metadata=dict(metadata or {}),
        )
        self._state.profiles.append(saved_profile)
        self._state.config.active_profile_id = profile_id
        self._persist_domain_state()
        return {
            "profileId": profile_id,
            "profiles": [profile.to_dict() for profile in self.get_profiles()],
            "savedProfile": saved_profile.to_dict(),
        }

    def save_profile_from_session(
        self,
        *,
        name: str,
        final_choice: str,
        completion_reason: str = "manual",
        finalization_key: str = "",
        selection_source: str = "current",
        source_iteration: int | None = None,
        source_pair_version: int | None = None,
        source_target: str | None = None,
        preamp_db: float | None = None,
        preamp_auto_locked: bool = False,
    ) -> dict[str, Any]:
        result = self._personalization_runtime.save_profile_from_session(
            name=name,
            final_choice=final_choice,
            completion_reason=completion_reason,
            finalization_key=finalization_key,
            selection_source=selection_source,
            source_iteration=source_iteration,
            source_pair_version=source_pair_version,
            source_target=source_target,
            preamp_db=preamp_db,
            preamp_auto_locked=preamp_auto_locked,
        )
        saved_payload = dict(result["savedProfile"])
        profile_id = str(saved_payload["id"])
        existing_profile = next((profile for profile in self._state.profiles if profile.profile_id == profile_id), None)
        if existing_profile is not None:
            return {
                "profileId": profile_id,
                "profiles": [profile.to_dict() for profile in self.get_profiles()],
                "savedProfile": saved_payload,
                "profilePath": result.get("profilePath"),
            }
        existing_ids = {profile.profile_id for profile in self._state.profiles}
        while profile_id in existing_ids:
            profile_id = f"{saved_payload['id']}-{uuid4().hex[:4]}"

        saved_profile = SavedProfile.from_dict({**saved_payload, "id": profile_id})
        self._state.profiles.append(saved_profile)
        self._state.config.active_profile_id = profile_id
        self._persist_domain_state()
        saved_payload["id"] = profile_id
        return {
            "profileId": profile_id,
            "profiles": [profile.to_dict() for profile in self.get_profiles()],
            "savedProfile": saved_payload,
            "profilePath": result.get("profilePath"),
        }

    def _resolve_session_components(self, payload: dict[str, Any]) -> tuple[SavedProfile | None, PipelineConfig, PerceptualParams, str, int, int, int]:
        profiles = self._state.profiles
        session_base_profile_id = str(payload["sessionBaseProfileId"])
        session_base_profile = next((profile for profile in profiles if profile.profile_id == session_base_profile_id), None)

        pipeline_config = PipelineConfig.from_dict(payload["pipelineConfig"]) if payload.get("pipelineConfig") else (
            _clone_pipeline_config(session_base_profile.pipeline_config) if session_base_profile is not None else _default_pipeline_config()
        )
        session_base_params = PerceptualParams.from_dict(payload["sessionBaseParams"]) if payload.get("sessionBaseParams") else (
            _clone_params(session_base_profile.params) if session_base_profile is not None else _default_profile_params()
        )
        session_base_label = str(payload.get("sessionBaseLabel") or (session_base_profile.name if session_base_profile is not None else "С нуля"))
        iteration = int(payload.get("iteration", INITIAL_ITERATION))
        progress = int(payload.get("progress", INITIAL_PROGRESS))
        pair_version = int(payload.get("pairVersion", 0))
        return session_base_profile, pipeline_config, session_base_params, session_base_label, iteration, progress, pair_version

    def _build_session_snapshot(
        self,
        *,
        session_id: str,
        status: str,
        session_base_profile: SavedProfile | None,
        pipeline_config: PipelineConfig,
        session_base_params: PerceptualParams,
        session_base_label: str,
        iteration: int,
        progress: int,
        pair_version: int,
        last_feedback: str,
        last_selected_target: str,
    ) -> SessionSnapshot:
        return SessionSnapshot(
            session_id=session_id,
            status=status,
            session_base_profile=_clone_profile(session_base_profile) if session_base_profile is not None else None,
            session_base_params=_clone_params(session_base_params),
            session_base_label=session_base_label,
            session_pipeline_config=_clone_pipeline_config(pipeline_config),
            iteration=iteration,
            progress=progress,
            pair_version=pair_version,
            last_feedback=last_feedback,
            last_selected_target=last_selected_target,
            pair_a=_build_pair(pair_version + 1, "A", session_base_params),
            pair_b=_build_pair(pair_version + 1, "B", session_base_params),
        )

    def _init_preference_model(self, session: SessionState | None) -> LinearPreferenceModel:
        state = _model_state_from_session(session)
        dim = int(state.get("dim", PERCEPTUAL_DIM))
        learning_rate = float(state.get("learningRate", 0.1))
        l2_reg = float(state.get("l2Reg", 0.0))
        weights = np.asarray(state.get("weights", [0.0] * dim), dtype=np.float32)
        if weights.shape[0] != dim:
            weights = np.zeros(dim, dtype=np.float32)
        return LinearPreferenceModel(
            dim=dim,
            learning_rate=learning_rate,
            l2_reg=l2_reg,
            initial_weights=weights,
        )

    def _update_model_from_last_choice(
        self,
        *,
        model: LinearPreferenceModel,
        selected_target: str,
        pair_a: PairData | None,
        pair_b: PairData | None,
    ) -> bool:
        if pair_a is None or pair_b is None:
            return False
        if selected_target == "A":
            choice = PreferenceChoice.LEFT
        elif selected_target == "B":
            choice = PreferenceChoice.RIGHT
        else:
            return False

        model.update_from_choice(
            PerceptualPair(
                left=_params_to_profile(pair_a.params, profile_id="A"),
                right=_params_to_profile(pair_b.params, profile_id="B"),
                pair_id=f"{pair_a.pair_id}-{pair_b.pair_id}",
            ),
            choice,
        )
        return True

    def _build_ml_pair(self, *, model: LinearPreferenceModel, next_base_params: PerceptualParams, pair_version: int) -> tuple[PairData, PairData]:
        pool = _build_candidate_pool(next_base_params, pair_version=pair_version)
        scored: list[tuple[PerceptualParams, float]] = []
        for idx, candidate in enumerate(pool):
            profile = _params_to_profile(candidate, profile_id=f"c{idx}")
            scored.append((candidate, float(model.score(profile))))
        scored.sort(key=lambda item: item[1], reverse=True)
        if len(scored) < 2:
            raise RuntimeError("candidate_pool_too_small")
        pair_a_params, pair_a_score = scored[0]
        pair_b_params, pair_b_score = scored[1]
        return (
            PairData(pair_id="A", params=_clone_params(pair_a_params), score=round(pair_a_score, 4)),
            PairData(pair_id="B", params=_clone_params(pair_b_params), score=round(pair_b_score, 4)),
        )

    def _append_event_log(
        self,
        *,
        event_type: str,
        session_id: str,
        pipeline_config: PipelineConfig,
        iteration: int,
        pair_version: int,
        base_params_before: PerceptualParams,
        pair_a_before: PairData | None,
        pair_b_before: PairData | None,
        selected_target: str,
        feedback: str,
        base_params_after: PerceptualParams,
        generation_mode: str,
        fallback_reason: str | None,
    ) -> dict[str, Any]:
        event = {
            "event_type": event_type,
            "user_id": str(self._user_identity.get("userId") or ""),
            "session_id": session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "app_build_version": self._app_build_version,
            "model_version": MODEL_VERSION,
            "iteration": iteration,
            "pair_version": pair_version,
            "base_params_before": base_params_before.to_dict(),
            "pair_a_params": pair_a_before.params.to_dict() if pair_a_before is not None else None,
            "pair_b_params": pair_b_before.params.to_dict() if pair_b_before is not None else None,
            "selected_target": selected_target,
            "base_params_after": base_params_after.to_dict(),
            "generation_mode": generation_mode,
            "fallback_reason": fallback_reason,
            "pipeline_model_id": pipeline_config.model_id,
        }
        if event_type == "directional_feedback":
            event["feedback"] = feedback
        try:
            append_event_log_entry(event)
        except Exception as exc:
            event["event_log_error"] = str(exc)
            self._logger.warning(
                "failed to append session event log: session_id=%s iteration=%s event_type=%s error=%s",
                session_id,
                iteration,
                event_type,
                exc,
            )
        return event

    def _sync_session_from_snapshot(self, snapshot: SessionSnapshot, *, session_base_profile_id: str, history: list[dict[str, Any]] | None = None) -> None:
        self._state.session = SessionState(
            session_id=snapshot.session_id,
            status=snapshot.status,
            session_base_profile_id=session_base_profile_id,
            session_base_params=_clone_params(snapshot.session_base_params),
            session_base_label=snapshot.session_base_label,
            current_base_params=_clone_params(snapshot.session_base_params),
            current_base_label=snapshot.session_base_label,
            pipeline_config=_clone_pipeline_config(snapshot.session_pipeline_config),
            iteration=snapshot.iteration,
            progress=snapshot.progress,
            pair_version=snapshot.pair_version,
            last_feedback=snapshot.last_feedback,
            last_selected_target=snapshot.last_selected_target,
            current_pair_a=PairData(
                pair_id=snapshot.pair_a.pair_id,
                params=_clone_params(snapshot.pair_a.params),
                score=snapshot.pair_a.score,
                frequencies=list(snapshot.pair_a.frequencies),
                eq_db=list(snapshot.pair_a.eq_db),
                z_contract=list(snapshot.pair_a.z_contract),
                debug=dict(snapshot.pair_a.debug),
            ),
            current_pair_b=PairData(
                pair_id=snapshot.pair_b.pair_id,
                params=_clone_params(snapshot.pair_b.params),
                score=snapshot.pair_b.score,
                frequencies=list(snapshot.pair_b.frequencies),
                eq_db=list(snapshot.pair_b.eq_db),
                z_contract=list(snapshot.pair_b.z_contract),
                debug=dict(snapshot.pair_b.debug),
            ),
            history=[] if history is None else [dict(entry) for entry in history],
            model_state=dict(snapshot.debug),
            last_generation_mode=str(snapshot.pair_source or "contract_runtime"),
            last_fallback_reason=None,
            event_log_tail=[],
            debug={
                "softStop": snapshot.soft_stop_triggered,
                "readyMarkerSet": snapshot.ready_marker_set,
                "readyStep": snapshot.ready_step,
                "feedbackCount": snapshot.feedback_count,
                "stepsCount": snapshot.steps_count,
                "completedSteps": snapshot.completed_steps,
                "isStable": snapshot.is_stable,
                "stabilityReason": snapshot.stability_reason,
                "stabilityPromptPending": snapshot.stability_prompt_pending,
                "firstStabilityDetectedAtStep": snapshot.first_stability_detected_at_step,
                "lastStabilityDetectedAtStep": snapshot.last_stability_detected_at_step,
                "lastStabilityPromptedAtStep": snapshot.last_stability_prompted_at_step,
                "lastStabilityDecision": snapshot.last_stability_decision,
                "nextStabilityPromptEligibleAtStep": snapshot.next_stability_prompt_eligible_at_step,
                "finalized": snapshot.finalized,
                "completionReason": snapshot.completion_reason,
                "mapperVersion": snapshot.mapper_version,
                "strategy": snapshot.strategy,
                "pairSource": snapshot.pair_source,
                **dict(snapshot.debug),
            },
        )

    def create_session(self, payload: dict[str, Any]) -> SessionSnapshot:
        payload = {**payload, "profiles": [profile.to_dict() for profile in self.get_profiles()]}
        snapshot = self._personalization_runtime.create_session(payload)
        self._sync_session_from_snapshot(snapshot, session_base_profile_id=str(payload["sessionBaseProfileId"]))
        return snapshot

    def start_session(self, payload: dict[str, Any]) -> SessionSnapshot:
        payload = {**payload, "profiles": [profile.to_dict() for profile in self.get_profiles()]}
        snapshot = self._personalization_runtime.start_session(payload)
        self._sync_session_from_snapshot(snapshot, session_base_profile_id=str(payload["sessionBaseProfileId"]))
        return snapshot

    def generate_next_pair(self, payload: dict[str, Any]) -> SessionSnapshot:
        payload = {**payload, "profiles": [profile.to_dict() for profile in self.get_profiles()]}
        snapshot = self._personalization_runtime.generate_next_pair(payload)
        previous_session = self._state.session
        history = [*(previous_session.history if previous_session is not None else [])]
        is_duplicate = previous_session is not None and snapshot.pair_version == previous_session.pair_version
        if not is_duplicate:
            history.append({
                "iteration": snapshot.iteration,
                "selectedTarget": snapshot.last_selected_target,
                "feedback": snapshot.last_feedback,
                "baseLabel": snapshot.session_base_label,
                "generationMode": snapshot.pair_source,
                "readyMarkerSet": snapshot.ready_marker_set,
                "readyStep": snapshot.ready_step,
            })
        self._sync_session_from_snapshot(snapshot, session_base_profile_id=str(payload["sessionBaseProfileId"]), history=history[-128:])
        return snapshot

    def continue_session(self, *, decision_id: str) -> SessionSnapshot:
        snapshot = self._personalization_runtime.continue_session(decision_id=decision_id)
        current = self._state.session
        if current is None:
            raise RuntimeError("No active personalization session")
        self._sync_session_from_snapshot(
            snapshot,
            session_base_profile_id=current.session_base_profile_id,
            history=current.history,
        )
        return snapshot
