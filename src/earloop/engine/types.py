from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


CommandName = Literal[
    "get_main_state",
    "get_engine_status",
    "list_audio_devices",
    "get_default_render_endpoint",
    "list_profiles",
    "get_audio_bridge_health",
    "get_audio_status",
    "get_runtime_profile_status",
    "get_session_preview_status",
    "get_domain_worker_health",
    "apply_engine_config",
    "fit_profile_curve",
    "sync_runtime_profile",
    "apply_session_preview",
    "resolve_session_preview_target",
    "prepare_historical_result",
    "prepare_session_previews",
    "preview_session_target",
    "set_active_profile",
    "set_processing_enabled",
    "save_profile",
    "save_profile_from_session",
    "update_profile",
    "map_profile_params",
    "delete_profile",
    "get_engine_config",
    "update_engine_config",
    "get_domain_state",
    "create_session",
    "start_session",
    "generate_next_pair",
    "continue_session",
    "shutdown_audio_bridge",
    "shutdown_domain_worker",
]

PairKey = Literal["A", "B"]
ListeningTarget = Literal["base", "A", "B"]
CaptureSourceType = Literal["input", "render_loopback"]


@dataclass(slots=True)
class PerceptualParams:
    bass: float
    tilt: float
    presence: float
    air: float
    lowmid: float
    sparkle: float

    def to_dict(self) -> dict[str, float]:
        return {
            "bass": self.bass,
            "tilt": self.tilt,
            "presence": self.presence,
            "air": self.air,
            "lowmid": self.lowmid,
            "sparkle": self.sparkle,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PerceptualParams":
        return cls(
            bass=float(payload["bass"]),
            tilt=float(payload["tilt"]),
            presence=float(payload["presence"]),
            air=float(payload["air"]),
            lowmid=float(payload["lowmid"]),
            sparkle=float(payload["sparkle"]),
        )


@dataclass(slots=True)
class PipelineConfig:
    model_id: str
    eq_id: str
    mapper_id: str
    generator_id: str | None = None
    strategy_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = {
            "modelId": self.model_id,
            "eqId": self.eq_id,
            "mapperId": self.mapper_id,
        }
        if self.generator_id is not None:
            data["generatorId"] = self.generator_id
        if self.strategy_id is not None:
            data["strategyId"] = self.strategy_id
        return data

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PipelineConfig":
        return cls(
            model_id=str(payload["modelId"]),
            eq_id=str(payload["eqId"]),
            mapper_id=str(payload["mapperId"]),
            generator_id=str(payload["generatorId"]) if payload.get("generatorId") is not None else None,
            strategy_id=str(payload["strategyId"]) if payload.get("strategyId") is not None else None,
        )


@dataclass(slots=True)
class SavedProfile:
    profile_id: str
    name: str
    params: PerceptualParams
    pipeline_config: PipelineConfig
    frequencies: list[float] = field(default_factory=list)
    eq_db: list[float] = field(default_factory=list)
    preamp_db: float = 0.0
    preamp_auto_locked: bool = False
    z_contract: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "id": self.profile_id,
            "name": self.name,
            "params": self.params.to_dict(),
            "pipelineConfig": self.pipeline_config.to_dict(),
            "preampDb": float(self.preamp_db),
            "preampAutoLocked": bool(self.preamp_auto_locked),
        }
        if self.frequencies and self.eq_db:
            payload["frequencies"] = [float(value) for value in self.frequencies]
            payload["eqDb"] = [float(value) for value in self.eq_db]
        if self.z_contract:
            payload["zContract"] = [float(value) for value in self.z_contract]
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SavedProfile":
        return cls(
            profile_id=str(payload["id"]),
            name=str(payload["name"]),
            params=PerceptualParams.from_dict(payload["params"]),
            pipeline_config=PipelineConfig.from_dict(payload["pipelineConfig"]),
            frequencies=[float(value) for value in payload.get("frequencies", [])],
            eq_db=[float(value) for value in payload.get("eqDb", payload.get("eq_db", []))],
            preamp_db=float(payload.get("preampDb", payload.get("preamp_db", 0.0))),
            preamp_auto_locked=bool(payload.get("preampAutoLocked", payload.get("preamp_auto_locked", False))),
            z_contract=[float(value) for value in payload.get("zContract", payload.get("z_contract", []))],
            metadata=dict(payload.get("metadata", {
                key: payload[key]
                for key in ("createdFrom", "completionReason", "completedSteps", "sessionId")
                if key in payload
            })),
        )


@dataclass(slots=True)
class PairData:
    pair_id: PairKey
    params: PerceptualParams
    score: float
    frequencies: list[float] = field(default_factory=list)
    eq_db: list[float] = field(default_factory=list)
    z_contract: list[float] = field(default_factory=list)
    debug: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        points = [
            {"freq": float(freq), "db": float(db)}
            for freq, db in zip(self.frequencies, self.eq_db)
        ]
        return {
            "id": self.pair_id,
            "params": self.params.to_dict(),
            "score": self.score,
            "frequencies": [float(freq) for freq in self.frequencies],
            "eqDb": [float(db) for db in self.eq_db],
            "eq_db": [float(db) for db in self.eq_db],
            "points": points,
            "zContract": [float(x) for x in self.z_contract],
            "z_contract": [float(x) for x in self.z_contract],
            "debug": dict(self.debug),
        }


@dataclass(slots=True)
class EngineAudioConfig:
    capture_source_type: CaptureSourceType
    capture_device_id: str
    output_device_id: str
    sample_rate: str
    channels: str
    capture_device_name: str | None = None
    capture_device_hostapi: str | None = None
    output_device_name: str | None = None
    output_device_hostapi: str | None = None

    @property
    def input_device_id(self) -> str:
        return self.capture_device_id

    def to_dict(self) -> dict[str, str]:
        return {
            "captureSourceType": self.capture_source_type,
            "captureDeviceId": self.capture_device_id,
            "inputDeviceId": self.capture_device_id,
            "outputDeviceId": self.output_device_id,
            "sampleRate": self.sample_rate,
            "channels": self.channels,
            "captureDeviceName": self.capture_device_name,
            "captureDeviceHostapi": self.capture_device_hostapi,
            "outputDeviceName": self.output_device_name,
            "outputDeviceHostapi": self.output_device_hostapi,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EngineAudioConfig":
        return cls(
            capture_source_type=str(payload.get("captureSourceType", "input")),
            capture_device_id=str(payload.get("captureDeviceId") or payload.get("inputDeviceId") or ""),
            output_device_id=str(payload["outputDeviceId"]),
            sample_rate=str(payload["sampleRate"]),
            channels=str(payload["channels"]),
            capture_device_name=str(payload["captureDeviceName"]) if payload.get("captureDeviceName") else None,
            capture_device_hostapi=str(payload["captureDeviceHostapi"]) if payload.get("captureDeviceHostapi") else None,
            output_device_name=str(payload["outputDeviceName"]) if payload.get("outputDeviceName") else None,
            output_device_hostapi=str(payload["outputDeviceHostapi"]) if payload.get("outputDeviceHostapi") else None,
        )


@dataclass(slots=True)
class AudioDeviceInfo:
    device_id: str
    label: str
    kind: Literal["input", "output"]
    is_default: bool = False
    hostapi: str | None = None
    max_input_channels: int | None = None
    max_output_channels: int | None = None
    default_sample_rate: str | None = None
    compatible_device_ids: list[str] = field(default_factory=list)
    compatible_sample_rates: list[str] = field(default_factory=list)
    supports_loopback: bool | None = None
    loopback_input_device_id: str | None = None
    loopback_endpoint_id: str | None = None
    endpoint_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "deviceId": self.device_id,
            "label": self.label,
            "kind": self.kind,
            "isDefault": self.is_default,
            "hostapi": self.hostapi,
            "maxInputChannels": self.max_input_channels,
            "maxOutputChannels": self.max_output_channels,
            "defaultSampleRate": self.default_sample_rate,
            "compatibleDeviceIds": list(self.compatible_device_ids),
            "compatibleSampleRates": list(self.compatible_sample_rates),
            "supportsLoopback": self.supports_loopback,
            "loopbackInputDeviceId": self.loopback_input_device_id,
            "loopbackEndpointId": self.loopback_endpoint_id,
            "endpointId": self.endpoint_id,
        }


@dataclass(slots=True)
class AudioDevicesSnapshot:
    inputs: list[AudioDeviceInfo]
    outputs: list[AudioDeviceInfo]
    status: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputs": [device.to_dict() for device in self.inputs],
            "outputs": [device.to_dict() for device in self.outputs],
            "status": self.status,
            "error": self.error,
        }


@dataclass(slots=True)
class AudioStatusSnapshot:
    status: str
    active_config: EngineAudioConfig | None
    desired_config: EngineAudioConfig | None
    last_error: str | None = None
    last_applied_at: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "activeConfig": self.active_config.to_dict() if self.active_config is not None else None,
            "desiredConfig": self.desired_config.to_dict() if self.desired_config is not None else None,
            "lastError": self.last_error,
            "lastAppliedAt": self.last_applied_at,
            "diagnostics": dict(self.diagnostics),
        }


@dataclass(slots=True)
class RuntimeProfileStatusSnapshot:
    active_profile_id: str | None
    active_profile_name: str | None
    processor_mode: str
    eq_curve_ready: bool
    eq_band_count: int | None = None
    preamp_db: float | None = None
    applied_to_audio: bool = False
    apply_status: str = "not_applied"
    last_error: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "activeProfileId": self.active_profile_id,
            "activeProfileName": self.active_profile_name,
            "processorMode": self.processor_mode,
            "eqCurveReady": self.eq_curve_ready,
            "eqBandCount": self.eq_band_count,
            "preampDb": self.preamp_db,
            "appliedToAudio": self.applied_to_audio,
            "applyStatus": self.apply_status,
            "lastError": self.last_error,
            "diagnostics": dict(self.diagnostics),
        }


@dataclass(slots=True)
class SessionPreviewStatusSnapshot:
    session_id: str | None
    target: ListeningTarget | None
    label: str | None
    processor_mode: str
    eq_curve_ready: bool
    eq_band_count: int | None = None
    preamp_db: float | None = None
    applied_to_audio: bool = False
    apply_status: str = "idle"
    last_error: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sessionId": self.session_id,
            "target": self.target,
            "label": self.label,
            "processorMode": self.processor_mode,
            "eqCurveReady": self.eq_curve_ready,
            "eqBandCount": self.eq_band_count,
            "preampDb": self.preamp_db,
            "appliedToAudio": self.applied_to_audio,
            "applyStatus": self.apply_status,
            "lastError": self.last_error,
            "diagnostics": dict(self.diagnostics),
        }


@dataclass(slots=True)
class EngineConfig:
    audio: EngineAudioConfig
    active_profile_id: str
    processing_enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "audio": self.audio.to_dict(),
            "defaults": {
                "activeProfileId": self.active_profile_id,
            },
            "runtime": {
                "processingEnabled": self.processing_enabled,
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EngineConfig":
        return cls(
            audio=EngineAudioConfig.from_dict(payload["audio"]),
            active_profile_id=str(payload["defaults"]["activeProfileId"]),
            processing_enabled=bool(payload.get("runtime", {}).get("processingEnabled", True)),
        )


@dataclass(slots=True)
class SessionState:
    session_id: str
    status: str
    session_base_profile_id: str
    session_base_params: PerceptualParams
    session_base_label: str
    current_base_params: PerceptualParams
    current_base_label: str
    pipeline_config: PipelineConfig
    iteration: int
    progress: int
    pair_version: int
    last_feedback: str = "none"
    last_selected_target: ListeningTarget = "base"
    current_pair_a: PairData | None = None
    current_pair_b: PairData | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    model_state: dict[str, Any] = field(default_factory=dict)
    last_generation_mode: str = "heuristic"
    last_fallback_reason: str | None = None
    event_log_tail: list[dict[str, Any]] = field(default_factory=list)
    debug: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sessionId": self.session_id,
            "status": self.status,
            "sessionBaseProfileId": self.session_base_profile_id,
            "sessionBaseParams": self.session_base_params.to_dict(),
            "sessionBaseLabel": self.session_base_label,
            "currentBaseParams": self.current_base_params.to_dict(),
            "currentBaseLabel": self.current_base_label,
            "pipelineConfig": self.pipeline_config.to_dict(),
            "iteration": self.iteration,
            "progress": self.progress,
            "pairVersion": self.pair_version,
            "lastFeedback": self.last_feedback,
            "lastSelectedTarget": self.last_selected_target,
            "currentPairA": self.current_pair_a.to_dict() if self.current_pair_a is not None else None,
            "currentPairB": self.current_pair_b.to_dict() if self.current_pair_b is not None else None,
            "history": [dict(entry) for entry in self.history],
            "modelState": dict(self.model_state),
            "lastGenerationMode": self.last_generation_mode,
            "lastFallbackReason": self.last_fallback_reason,
            "eventLogTail": [dict(entry) for entry in self.event_log_tail],
            "debug": dict(self.debug),
        }


@dataclass(slots=True)
class DomainState:
    profiles: list[SavedProfile]
    config: EngineConfig
    session: SessionState | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "profiles": [profile.to_dict() for profile in self.profiles],
            "config": self.config.to_dict(),
            "session": self.session.to_dict() if self.session is not None else None,
        }


@dataclass(slots=True)
class SessionSnapshot:
    session_id: str
    status: str
    session_base_profile: SavedProfile | None
    session_base_params: PerceptualParams
    session_base_label: str
    session_pipeline_config: PipelineConfig
    iteration: int
    progress: int
    pair_version: int
    pair_a: PairData
    pair_b: PairData
    session_base_frequencies: list[float] = field(default_factory=list)
    session_base_eq_db: list[float] = field(default_factory=list)
    last_feedback: str = "none"
    last_selected_target: ListeningTarget = "base"
    soft_stop_triggered: bool = False
    ready_marker_set: bool = False
    ready_step: int | None = None
    feedback_count: int = 0
    steps_count: int = 0
    completed_steps: int = 0
    is_stable: bool = False
    stability_reason: str | None = None
    stability_prompt_pending: bool = False
    first_stability_detected_at_step: int | None = None
    last_stability_detected_at_step: int | None = None
    last_stability_prompted_at_step: int | None = None
    last_stability_decision: str | None = None
    next_stability_prompt_eligible_at_step: int | None = None
    finalized: bool = False
    completion_reason: str | None = None
    mapper_version: str | None = None
    strategy: str | None = None
    pair_source: str | None = None
    iteration_history: list[dict[str, Any]] = field(default_factory=list)
    debug: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sessionId": self.session_id,
            "status": self.status,
            "sessionBaseProfile": self.session_base_profile.to_dict() if self.session_base_profile is not None else None,
            "sessionBaseParams": self.session_base_params.to_dict(),
            "sessionBaseLabel": self.session_base_label,
            "sessionPipelineConfig": self.session_pipeline_config.to_dict(),
            "iteration": self.iteration,
            "progress": self.progress,
            "pairVersion": self.pair_version,
            "lastFeedback": self.last_feedback,
            "lastSelectedTarget": self.last_selected_target,
            "pairA": self.pair_a.to_dict(),
            "pairB": self.pair_b.to_dict(),
            "sessionBaseFrequencies": [float(value) for value in self.session_base_frequencies],
            "sessionBaseEqDb": [float(value) for value in self.session_base_eq_db],
            "softStop": self.soft_stop_triggered,
            "softStopTriggered": self.soft_stop_triggered,
            "readyMarkerSet": self.ready_marker_set,
            "readyStep": self.ready_step,
            "feedbackCount": self.feedback_count,
            "stepsCount": self.steps_count,
            "completedSteps": self.completed_steps,
            "isStable": self.is_stable,
            "stabilityReason": self.stability_reason,
            "stabilityPromptPending": self.stability_prompt_pending,
            "firstStabilityDetectedAtStep": self.first_stability_detected_at_step,
            "lastStabilityDetectedAtStep": self.last_stability_detected_at_step,
            "lastStabilityPromptedAtStep": self.last_stability_prompted_at_step,
            "lastStabilityDecision": self.last_stability_decision,
            "nextStabilityPromptEligibleAtStep": self.next_stability_prompt_eligible_at_step,
            "finalized": self.finalized,
            "completionReason": self.completion_reason,
            "mapperVersion": self.mapper_version,
            "strategy": self.strategy,
            "pairSource": self.pair_source,
            "iterationHistory": self.iteration_history,
            "debug": dict(self.debug),
        }


@dataclass(slots=True)
class EngineStatus:
    default_profile_name: str
    default_profile_params: PerceptualParams
    default_pipeline_config: PipelineConfig
    initial_iteration: int
    initial_progress: int
    pipeline_catalog: dict[str, list[dict[str, str]]]
    session_default_profile_id: str
    startup_steps: list[str]
    backend_mode: str = "unknown"
    audio_status: AudioStatusSnapshot | None = None
    runtime_profile_status: RuntimeProfileStatusSnapshot | None = None
    domain_worker_status: dict[str, Any] = field(default_factory=dict)
    log_paths: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "defaultProfileName": self.default_profile_name,
            "defaultProfileParams": self.default_profile_params.to_dict(),
            "defaultPipelineConfig": self.default_pipeline_config.to_dict(),
            "initialIteration": self.initial_iteration,
            "initialProgress": self.initial_progress,
            "pipelineCatalog": self.pipeline_catalog,
            "sessionDefaultProfileId": self.session_default_profile_id,
            "startupSteps": self.startup_steps,
            "backendMode": self.backend_mode,
            "audioStatus": self.audio_status.to_dict() if self.audio_status is not None else None,
            "runtimeProfileStatus": self.runtime_profile_status.to_dict() if self.runtime_profile_status is not None else None,
            "domainWorkerStatus": dict(self.domain_worker_status),
            "logPaths": dict(self.log_paths),
        }


@dataclass(slots=True)
class MainRuntimeState:
    processing_enabled: bool
    active_profile_id: str | None
    active_profile_name: str | None
    audio_status: AudioStatusSnapshot | None = None
    runtime_profile_status: RuntimeProfileStatusSnapshot | None = None
    domain_worker_status: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "processingEnabled": self.processing_enabled,
            "activeProfileId": self.active_profile_id,
            "activeProfileName": self.active_profile_name,
            "audioStatus": self.audio_status.to_dict() if self.audio_status is not None else None,
            "runtimeProfileStatus": self.runtime_profile_status.to_dict() if self.runtime_profile_status is not None else None,
            "domainWorkerStatus": dict(self.domain_worker_status),
        }


@dataclass(slots=True)
class ProtocolError:
    code: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
        }
        if self.details:
            payload["details"] = self.details
        return payload
