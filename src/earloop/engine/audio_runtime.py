from __future__ import annotations

import os
import sys
import hashlib
import json
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, Literal

from earloop.utils.logging_utils import append_jsonl
from earloop.utils.logging_utils import setup_logger

from .persistence import describe_runtime_paths, resolve_audio_diagnostic_log_path
from .types import AudioDeviceInfo, AudioDevicesSnapshot, AudioStatusSnapshot, CaptureSourceType, EngineAudioConfig, EngineConfig, PerceptualParams, RuntimeProfileStatusSnapshot, SavedProfile, SessionPreviewStatusSnapshot

if TYPE_CHECKING:
    from earloop.audio.engine import AudioEngine


AudioApplyState = Literal["idle", "applied", "failed", "pending_restart", "device_unavailable"]
EQ_BAND_FREQUENCIES = (25.0, 40.0, 63.0, 100.0, 160.0, 250.0, 400.0, 630.0, 1000.0, 2500.0, 6300.0, 16000.0)
WASAPI_HOSTAPI_NAME = "Windows WASAPI"
NATIVE_LOOPBACK_STRATEGY = "windows_loopback_soundcard"
LOOPBACK_UNSUPPORTED_REASON = "Selected render endpoint does not expose a Windows loopback capture path in the current runtime"


def _clone_audio_config(config: EngineAudioConfig | None) -> EngineAudioConfig | None:
    if config is None:
        return None
    return replace(config)


@dataclass(slots=True)
class ResolvedCaptureRoute:
    capture_source_type: CaptureSourceType
    capture_strategy: str
    capture_config_device_id: str
    capture_runtime_device_id: str
    capture_runtime_index: int | None
    output_device_id: str
    output_index: int
    capture_label: str
    capture_runtime_label: str
    output_label: str


class AudioRuntimeController:
    def __init__(self) -> None:
        self._logger = setup_logger("earloop.audio-runtime")
        self._runtime_paths = describe_runtime_paths()
        self._diagnostic_preview_mode = os.getenv("EARLOOP_AUDIO_DIAGNOSTIC_MODE", "0") == "1"
        self._engine: AudioEngine | None = None
        self._pending_eq_profile: Any | None = None
        self._pending_processor_signature: str | None = None
        self._pending_coefficients_hash: str | None = None
        self._last_processor_signature: str | None = None
        self._processor_build_count = 0
        self._processor_apply_count = 0
        self._processor_skip_count = 0
        self._fitted_eq_cache: dict[str, Any] = {}
        self._last_logged_processor_swap_key: tuple[int, int] | None = None
        self._last_logged_first_processed_key: tuple[int, int] | None = None
        self._last_audio_performance_log_at = 0.0
        self._processing_enabled = True
        self._status = AudioStatusSnapshot(
            status="idle",
            active_config=None,
            desired_config=None,
            last_error=None,
            last_applied_at=None,
            diagnostics={},
        )
        self._runtime_profile_status = RuntimeProfileStatusSnapshot(
            active_profile_id=None,
            active_profile_name=None,
            processor_mode="passthrough",
            eq_curve_ready=False,
            eq_band_count=None,
            preamp_db=None,
            applied_to_audio=False,
            apply_status="not_applied",
            last_error=None,
            diagnostics={},
        )
        self._session_preview_status = SessionPreviewStatusSnapshot(
            session_id=None,
            target=None,
            label=None,
            processor_mode="passthrough",
            eq_curve_ready=False,
            eq_band_count=None,
            preamp_db=None,
            applied_to_audio=False,
            apply_status="idle",
            last_error=None,
            diagnostics={},
        )
        self._log_runtime_identity(context="controller_init")

    def _serialize_params(self, params: PerceptualParams | None) -> dict[str, float] | None:
        return params.to_dict() if params is not None else None

    @staticmethod
    def _stable_hash(payload: Any) -> str:
        encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _runtime_processor_signature(
        self,
        *,
        mode: str,
        config: EngineConfig,
        profile_id: str | None,
        params: PerceptualParams | None,
        pipeline_config: Any | None = None,
        curve_hash: str | None = None,
    ) -> str:
        return self._stable_hash({
            "mode": mode,
            "profileId": profile_id,
            "params": self._serialize_params(params),
            "pipelineConfig": pipeline_config.to_dict() if pipeline_config is not None else None,
            "curveHash": curve_hash,
            "sampleRate": config.audio.sample_rate,
            "channels": config.audio.channels,
        })

    def _coefficients_hash(self, eq_profile: Any | None) -> str | None:
        if eq_profile is None:
            return None
        return self._stable_hash({
            "freqsHz": [float(value) for value in eq_profile.freqs_hz],
            "gainsDb": [float(value) for value in eq_profile.gains_db],
            "preampDb": float(eq_profile.preamp_db),
        })

    def _processor_coefficients_hash(self, processor: Any) -> str | None:
        cascade = getattr(processor, "_cascade", None)
        sos = getattr(cascade, "sos", None)
        if sos is None:
            return None
        return self._stable_hash({
            "sos": [[float(value) for value in row] for row in sos],
            "preampLinearGain": float(getattr(processor, "_gain", 1.0)),
        })

    def _fitted_eq_cache_key(self, *, samplerate: int, frequencies: Any, eq_db: Any) -> str:
        return self._stable_hash({
            "dsp": "fitted-eq-v2",
            "sampleRate": int(samplerate),
            "frequencies": [float(value) for value in frequencies],
            "eqDb": [float(value) for value in eq_db],
        })

    def _fit_eq_curve(self, *, samplerate: int, frequencies: Any, eq_db: Any) -> tuple[str, Any]:
        from earloop.audio.fitted_eq import build_fitted_eq_sos

        cache_key = self._fitted_eq_cache_key(
            samplerate=samplerate,
            frequencies=frequencies,
            eq_db=eq_db,
        )
        cached = self._fitted_eq_cache.get(cache_key)
        if cached is not None:
            return cache_key, cached
        fitted = build_fitted_eq_sos(
            int(samplerate),
            frequencies,
            eq_db,
        )
        self._fitted_eq_cache[cache_key] = fitted
        while len(self._fitted_eq_cache) > 8:
            self._fitted_eq_cache.pop(next(iter(self._fitted_eq_cache)))
        return cache_key, fitted

    def fit_profile_curve(
        self,
        *,
        frequencies: list[float],
        eq_db: list[float],
        config: EngineConfig,
    ) -> dict[str, Any]:
        from earloop.audio.fitted_eq import auto_preamp_from_actual_peak

        cache_key, fitted = self._fit_eq_curve(
            samplerate=int(config.audio.sample_rate),
            frequencies=frequencies,
            eq_db=eq_db,
        )
        return {
            "fitKey": cache_key,
            "actualPeakDb": float(fitted.actual_peak_db),
            "autoPreampDb": float(auto_preamp_from_actual_peak(fitted.actual_peak_db)),
            "qScale": float(fitted.q_scale),
            "denseRmsErrorDb": float(fitted.dense_rms_error_db),
            "denseMaxErrorDb": float(fitted.dense_max_error_db),
            "fitDurationMs": float(fitted.fit_duration_ms),
            "nfev": int(fitted.nfev),
            "optimizerSuccess": bool(fitted.optimizer_success),
            "usedLegacyFallback": bool(fitted.used_legacy_fallback),
            "failureReason": fitted.failure_reason,
        }

    def _tag_processor(
        self,
        processor: Any,
        *,
        signature: str,
        coefficients_hash: str | None,
        reason: str,
    ) -> Any:
        processor._earloop_processor_signature = signature
        actual_coefficients_hash = self._processor_coefficients_hash(processor) or coefficients_hash
        processor._earloop_coefficients_hash = actual_coefficients_hash
        processor._earloop_apply_reason = reason
        processor._earloop_target = reason.split(":", 1)[1] if reason.startswith("session_preview:") else None
        self._processor_build_count += 1
        return processor

    def _processor_signature_is_current(self, signature: str) -> bool:
        if self._engine is None:
            return signature == self._last_processor_signature
        snapshot = self._engine.get_debug_snapshot()
        return signature in {
            snapshot.get("processorSignature"),
            snapshot.get("pendingProcessorSignature"),
        }

    def _wait_for_first_processed_revision(self, signature: str) -> dict[str, Any]:
        if self._engine is None:
            return {}
        initial = self._engine.get_debug_snapshot()
        block_duration_seconds = float(initial.get("blockDurationMs") or 0.0) / 1000.0
        timeout_seconds = min(0.1, max(0.02, block_duration_seconds * 2.5))
        deadline = time.monotonic() + timeout_seconds
        snapshot = initial
        while time.monotonic() < deadline:
            snapshot = self._engine_debug_snapshot()
            first_processed = snapshot.get("lastFirstProcessed") or {}
            if first_processed.get("signature") == signature:
                return snapshot
            time.sleep(0.002)
        return snapshot

    def _processor_diagnostics(
        self,
        *,
        signature: str,
        coefficients_hash: str | None,
        reason: str,
        idempotent_skip: bool = False,
    ) -> dict[str, Any]:
        return {
            "processorSignature": signature,
            "coefficientsHash": coefficients_hash,
            "applyReason": reason,
            "idempotentSkip": idempotent_skip,
            "processorBuildCount": self._processor_build_count,
            "processorApplyCount": self._processor_apply_count,
            "processorSkipCount": self._processor_skip_count,
        }

    def _engine_debug_snapshot(self) -> dict[str, Any]:
        if self._engine is None:
            return {
                "enginePresent": False,
                "engineRunning": False,
                "processorClass": None,
            }
        snapshot = self._engine.get_debug_snapshot()
        snapshot["enginePresent"] = True
        snapshot["engineRunning"] = bool(snapshot.get("running"))
        last_swap = snapshot.get("lastProcessorSwap")
        if isinstance(last_swap, dict):
            swap_key = (id(self._engine), int(last_swap.get("revision", 0)))
            if swap_key != self._last_logged_processor_swap_key:
                self._last_logged_processor_swap_key = swap_key
                self._logger.info(
                    "processor committed in audio loop: target=%s reason=%s revision=%s old_id=%s new_id=%s signature=%s queued_at_ns=%s committed_at_ns=%s swap_latency_ms=%s",
                    last_swap.get("target"),
                    last_swap.get("reason"),
                    last_swap.get("revision"),
                    last_swap.get("oldProcessorIdentity"),
                    last_swap.get("newProcessorIdentity"),
                    last_swap.get("signature"),
                    last_swap.get("queuedAtNs"),
                    last_swap.get("committedAtNs"),
                    last_swap.get("swapLatencyMs"),
                )
        first_processed = snapshot.get("lastFirstProcessed")
        if isinstance(first_processed, dict):
            first_key = (id(self._engine), int(first_processed.get("revision", 0)))
            if first_key != self._last_logged_first_processed_key:
                self._last_logged_first_processed_key = first_key
                self._logger.info(
                    "first block processed: target=%s reason=%s revision=%s processor_id=%s signature=%s block_index=%s time_from_commit_ms=%s processing_duration_ms=%s input_rms=%s output_rms=%s",
                    first_processed.get("target"),
                    first_processed.get("reason"),
                    first_processed.get("revision"),
                    first_processed.get("processorIdentity"),
                    first_processed.get("signature"),
                    first_processed.get("blockIndex"),
                    first_processed.get("timeFromCommitMs"),
                    first_processed.get("processingDurationMs"),
                    first_processed.get("inputRms"),
                    first_processed.get("outputRms"),
                )
        block_duration_ms = float(snapshot.get("blockDurationMs") or 0.0)
        backlog_ms = float(snapshot.get("captureBacklogMs") or 0.0) + float(snapshot.get("playbackBacklogMs") or 0.0)
        processing_duration_ms = float(snapshot.get("processingDurationMs") or 0.0)
        now = time.monotonic()
        if (
            block_duration_ms > 0.0
            and (backlog_ms > block_duration_ms * 2.0 or processing_duration_ms > block_duration_ms)
            and now - self._last_audio_performance_log_at >= 5.0
        ):
            self._last_audio_performance_log_at = now
            self._logger.warning(
                "audio pipeline timing: sample_rate=%s block_size_frames=%s block_duration_ms=%.3f capture_duration_ms=%.3f processing_duration_ms=%.3f loop_iteration_duration_ms=%.3f capture_backlog_ms=%.3f playback_backlog_ms=%.3f estimated_backlog_frames=%s estimated_backlog_ms=%.3f",
                snapshot.get("samplerate"),
                snapshot.get("blocksize"),
                block_duration_ms,
                float(snapshot.get("captureDurationMs") or 0.0),
                processing_duration_ms,
                float(snapshot.get("loopIterationDurationMs") or 0.0),
                float(snapshot.get("captureBacklogMs") or 0.0),
                float(snapshot.get("playbackBacklogMs") or 0.0),
                int(snapshot.get("captureBacklogFrames") or 0) + int(snapshot.get("playbackBacklogFrames") or 0),
                backlog_ms,
            )
        active_profile = getattr(self._engine.processor, "active_profile", None)
        snapshot["activeEqProfileName"] = getattr(active_profile, "name", None)
        snapshot["activeEqProfileId"] = getattr(active_profile, "profile_id", None)
        return snapshot

    def _resolve_device_labels(self, config: EngineAudioConfig | None) -> dict[str, str | None]:
        if config is None:
            return {
                "captureSourceType": None,
                "captureDeviceId": None,
                "inputDeviceId": None,
                "outputDeviceId": None,
                "captureDeviceLabel": None,
                "inputDeviceLabel": None,
                "outputDeviceLabel": None,
            }
        return {
            "captureSourceType": config.capture_source_type,
            "captureDeviceId": config.capture_device_id,
            "inputDeviceId": config.capture_device_id,
            "outputDeviceId": config.output_device_id,
            "captureDeviceLabel": config.capture_device_id,
            "inputDeviceLabel": config.capture_device_id,
            "outputDeviceLabel": config.output_device_id,
        }

    def _write_audio_diagnostic(self, event_name: str, **payload: Any) -> None:
        try:
            append_jsonl(resolve_audio_diagnostic_log_path(), event_name, **payload)
        except Exception as exc:
            self._logger.warning("failed to write audio diagnostic log: %s", exc)

    def _build_common_diagnostics(self, *, config: EngineConfig | None = None) -> dict[str, Any]:
        active_config = config.audio if config is not None else self._status.active_config or self._status.desired_config
        diagnostics = {
            "timestampUtc": datetime.now(timezone.utc).isoformat(),
            "runtimePaths": dict(self._runtime_paths),
            "diagnosticPreviewMode": self._diagnostic_preview_mode,
            "processingEnabled": self._processing_enabled,
            "audioStatus": self._status.status,
            "audioLastError": self._status.last_error,
            "runtimeProfileApplyStatus": self._runtime_profile_status.apply_status,
            "runtimeProfileLastError": self._runtime_profile_status.last_error,
            "sessionPreviewApplyStatus": self._session_preview_status.apply_status,
            "sessionPreviewLastError": self._session_preview_status.last_error,
            **self._resolve_device_labels(active_config),
            "engine": self._engine_debug_snapshot(),
        }
        return diagnostics

    def _runtime_identity_snapshot(self) -> dict[str, Any]:
        frozen = bool(getattr(sys, "frozen", False))
        soundcard_spec = find_spec("soundcard")
        soundcard_module = sys.modules.get("soundcard")
        return {
            "sysExecutable": sys.executable,
            "frozen": frozen,
            "frozenMode": "pyinstaller" if frozen and hasattr(sys, "_MEIPASS") else ("frozen" if frozen else "python"),
            "soundcardModuleFile": getattr(soundcard_module, "__file__", None),
            "soundcardModuleOrigin": getattr(soundcard_spec, "origin", None),
        }

    def _log_runtime_identity(
        self,
        *,
        context: str,
        capture_strategy: str | None = None,
        capture_source_type: str | None = None,
        capture_device_id: str | None = None,
        capture_label: str | None = None,
        output_device_id: str | None = None,
        output_label: str | None = None,
        loopback_endpoint_id: str | None = None,
    ) -> None:
        snapshot = self._runtime_identity_snapshot()
        self._logger.info(
            "runtime identity [%s]: exe=%s frozen=%s frozen_mode=%s capture_strategy=%s capture_source_type=%s capture_device_id=%s capture_label=%s output_device_id=%s output_label=%s loopback_endpoint_id=%s soundcard_module=%s soundcard_origin=%s",
            context,
            snapshot["sysExecutable"],
            snapshot["frozen"],
            snapshot["frozenMode"],
            capture_strategy,
            capture_source_type,
            capture_device_id,
            capture_label,
            output_device_id,
            output_label,
            loopback_endpoint_id,
            snapshot["soundcardModuleFile"],
            snapshot["soundcardModuleOrigin"],
        )

    def _apply_diagnostic_preview_transform(self, *, target: str, params: PerceptualParams) -> PerceptualParams:
        if not self._diagnostic_preview_mode:
            return params
        if target == "A":
            return PerceptualParams(
                bass=0.95,
                tilt=-0.45,
                presence=0.82,
                air=0.08,
                lowmid=-0.22,
                sparkle=0.88,
            )
        if target == "B":
            return PerceptualParams(
                bass=-0.62,
                tilt=0.32,
                presence=-0.48,
                air=0.82,
                lowmid=0.44,
                sparkle=-0.36,
            )
        return params

    def get_status(self) -> AudioStatusSnapshot:
        diagnostics = dict(self._status.diagnostics)
        diagnostics["engine"] = self._engine_debug_snapshot()
        return AudioStatusSnapshot(
            status=self._status.status,
            active_config=_clone_audio_config(self._status.active_config),
            desired_config=_clone_audio_config(self._status.desired_config),
            last_error=self._status.last_error,
            last_applied_at=self._status.last_applied_at,
            diagnostics=diagnostics,
        )

    def get_runtime_profile_status(self) -> RuntimeProfileStatusSnapshot:
        diagnostics = dict(self._runtime_profile_status.diagnostics)
        engine_snapshot = self._engine_debug_snapshot()
        diagnostics["engine"] = engine_snapshot
        apply_status = self._runtime_profile_status.apply_status
        applied_to_audio = self._runtime_profile_status.applied_to_audio
        desired_signature = diagnostics.get("processorSignature")
        if desired_signature and engine_snapshot.get("processorSignature") == desired_signature:
            applied_to_audio = True
            first_processed = engine_snapshot.get("lastFirstProcessed") or {}
            apply_status = "processing" if first_processed.get("signature") == desired_signature else "committed"
        return RuntimeProfileStatusSnapshot(
            active_profile_id=self._runtime_profile_status.active_profile_id,
            active_profile_name=self._runtime_profile_status.active_profile_name,
            processor_mode=self._runtime_profile_status.processor_mode,
            eq_curve_ready=self._runtime_profile_status.eq_curve_ready,
            eq_band_count=self._runtime_profile_status.eq_band_count,
            preamp_db=self._runtime_profile_status.preamp_db,
            applied_to_audio=applied_to_audio,
            apply_status=apply_status,
            last_error=self._runtime_profile_status.last_error,
            diagnostics=diagnostics,
        )

    def get_session_preview_status(self) -> SessionPreviewStatusSnapshot:
        diagnostics = dict(self._session_preview_status.diagnostics)
        engine_snapshot = self._engine_debug_snapshot()
        diagnostics["engine"] = engine_snapshot
        apply_status = self._session_preview_status.apply_status
        applied_to_audio = self._session_preview_status.applied_to_audio
        desired_signature = diagnostics.get("processorSignature")
        if desired_signature and engine_snapshot.get("processorSignature") == desired_signature:
            applied_to_audio = True
            first_processed = engine_snapshot.get("lastFirstProcessed") or {}
            apply_status = "processing" if first_processed.get("signature") == desired_signature else "committed"
        return SessionPreviewStatusSnapshot(
            session_id=self._session_preview_status.session_id,
            target=self._session_preview_status.target,
            label=self._session_preview_status.label,
            processor_mode=self._session_preview_status.processor_mode,
            eq_curve_ready=self._session_preview_status.eq_curve_ready,
            eq_band_count=self._session_preview_status.eq_band_count,
            preamp_db=self._session_preview_status.preamp_db,
            applied_to_audio=applied_to_audio,
            apply_status=apply_status,
            last_error=self._session_preview_status.last_error,
            diagnostics=diagnostics,
        )

    def list_audio_devices(self) -> AudioDevicesSnapshot:
        audio_engine_cls, _, import_error = self._load_audio_runtime()
        if import_error is not None or audio_engine_cls is None:
            self._logger.warning("audio device enumeration unavailable: %s", import_error or "Audio backend is unavailable")
            return AudioDevicesSnapshot(inputs=[], outputs=[], status="unavailable", error=import_error or "Audio backend is unavailable")

        try:
            import sounddevice as sd
            devices, hostapis = self._load_device_catalog(audio_engine_cls)
            default_input, default_output = sd.default.device
        except Exception as exc:
            self._logger.exception("audio device enumeration failed")
            return AudioDevicesSnapshot(inputs=[], outputs=[], status="failed", error=str(exc))

        inputs: list[AudioDeviceInfo] = []
        outputs: list[AudioDeviceInfo] = []
        input_indexes_by_id: dict[str, int] = {}
        output_indexes_by_id: dict[str, int] = {}
        endpoint_ids = self._load_windows_endpoint_ids_by_name()
        identity_occurrences: dict[tuple[str, str, str], int] = {}
        for index, device in enumerate(devices):
            hostapi_name = self._resolve_hostapi_name(device=device, hostapis=hostapis)
            label = str(device.get("name", index))
            default_sample_rate = self._normalize_sample_rate(device.get("default_samplerate"))
            if int(device.get("max_input_channels", 0)) > 0:
                device_id, endpoint_id = self._catalog_device_identity(
                    index=index,
                    label=label,
                    kind="input",
                    hostapi=hostapi_name,
                    endpoint_ids=endpoint_ids,
                    occurrences=identity_occurrences,
                )
                inputs.append(AudioDeviceInfo(
                    device_id=device_id,
                    label=label,
                    kind="input",
                    is_default=index == default_input,
                    hostapi=hostapi_name,
                    max_input_channels=int(device.get("max_input_channels", 0)),
                    max_output_channels=int(device.get("max_output_channels", 0)),
                    default_sample_rate=default_sample_rate,
                    endpoint_id=endpoint_id,
                ))
                input_indexes_by_id[device_id] = index
            if int(device.get("max_output_channels", 0)) > 0:
                device_id, endpoint_id = self._catalog_device_identity(
                    index=index,
                    label=label,
                    kind="output",
                    hostapi=hostapi_name,
                    endpoint_ids=endpoint_ids,
                    occurrences=identity_occurrences,
                )
                outputs.append(AudioDeviceInfo(
                    device_id=device_id,
                    label=label,
                    kind="output",
                    is_default=index == default_output,
                    hostapi=hostapi_name,
                    max_input_channels=int(device.get("max_input_channels", 0)),
                    max_output_channels=int(device.get("max_output_channels", 0)),
                    default_sample_rate=default_sample_rate,
                    endpoint_id=endpoint_id,
                ))
                output_indexes_by_id[device_id] = index
        self._annotate_native_loopback_support(
            outputs=outputs,
            devices=devices,
            hostapis=hostapis,
            output_indexes_by_id=output_indexes_by_id,
        )
        self._annotate_wasapi_compatibility(
            inputs=inputs,
            outputs=outputs,
            devices=devices,
            hostapis=hostapis,
            input_indexes_by_id=input_indexes_by_id,
            output_indexes_by_id=output_indexes_by_id,
        )
        self._append_live_loopback_devices(outputs=outputs)
        self._logger.info("audio devices enumerated: %s inputs, %s outputs", len(inputs), len(outputs))
        return AudioDevicesSnapshot(inputs=inputs, outputs=outputs, status="ok", error=None)

    @staticmethod
    def _read_default_render_multimedia_endpoint(soundcard_runtime: Any) -> tuple[str, str]:
        """Read the live Core Audio default render endpoint for the multimedia role."""
        if sys.platform != "win32":
            speaker = soundcard_runtime.default_speaker()
            if speaker is None:
                raise LookupError("Default render endpoint is unavailable")
            return str(speaker.id), str(speaker.name)

        # SoundCard already owns the Core Audio COM bindings shipped with the
        # audio worker. Its public default_speaker() requests eConsole, while
        # onboarding specifically needs the eMultimedia default role.
        from soundcard import mediafoundation as soundcard_windows

        endpoint_pointer = soundcard_windows._ffi.new("IMMDevice **")
        with soundcard_windows._DeviceEnumerator() as enumerator:
            result = enumerator._ptr[0][0].lpVtbl.GetDefaultAudioEndpoint(
                enumerator._ptr[0],
                0,  # eRender
                0,  # eConsole
                endpoint_pointer,
            )
            soundcard_windows._com.check_error(result)
            try:
                endpoint_id = str(enumerator._device_id(endpoint_pointer))
            finally:
                if endpoint_pointer[0] != soundcard_windows._ffi.NULL:
                    soundcard_windows._com.release(endpoint_pointer)

        speaker = soundcard_windows._Speaker(soundcard_windows._Device(endpoint_id))
        return endpoint_id, str(speaker.name)


    def get_default_render_endpoint(self) -> dict[str, Any]:
        """Read the current default render endpoint without cached catalog state."""
        soundcard_runtime, soundcard_error = self._load_soundcard_runtime()
        if soundcard_runtime is not None:
            try:
                endpoint_id, label = self._read_default_render_multimedia_endpoint(soundcard_runtime)
                return {
                    "endpointId": endpoint_id,
                    "deviceId": endpoint_id,
                    "label": label,
                    "available": True,
                    "source": "windows_core_audio_multimedia" if sys.platform == "win32" else "system_default_render",
                    "error": None,
                }
            except Exception as exc:
                soundcard_error = str(exc)
        return {
            "endpointId": None,
            "deviceId": None,
            "label": None,
            "available": False,
            "source": "unavailable",
            "error": soundcard_error or "Windows default render multimedia endpoint is unavailable",
        }

    def apply_engine_config(self, config: EngineConfig) -> AudioStatusSnapshot:
        desired = _clone_audio_config(config.audio)
        timestamp = datetime.now(timezone.utc).isoformat()
        self._logger.info(
            "apply audio route requested: capture=%s output=%s mode=%s sr=%s ch=%s",
            desired.capture_device_id,
            desired.output_device_id,
            desired.capture_source_type,
            desired.sample_rate,
            desired.channels,
        )
        if (
            str(desired.capture_device_id).strip()
            and str(desired.output_device_id).strip()
            and str(desired.capture_device_id).strip() == str(desired.output_device_id).strip()
        ):
            message = "Capture and output devices must be different"
            self._logger.warning("audio route rejected before startup: %s", message)
            diagnostics = self._build_common_diagnostics(config=config)
            diagnostics["validationError"] = message
            self._status = AudioStatusSnapshot(
                status="failed",
                active_config=_clone_audio_config(self._status.active_config),
                desired_config=desired,
                last_error=message,
                last_applied_at=timestamp,
                diagnostics=diagnostics,
            )
            self._write_audio_diagnostic(
                "apply_engine_config",
                stage="validation_failed",
                desiredConfig=desired.to_dict(),
                diagnostics=diagnostics,
            )
            return self.get_status()
        audio_engine_cls, passthrough_processor_cls, import_error = self._load_audio_runtime()
        loopback_engine_cls, loopback_import_error = self._load_windows_loopback_runtime()

        if import_error is not None or audio_engine_cls is None or passthrough_processor_cls is None:
            self._logger.error("audio runtime import unavailable: %s", import_error or "Audio runtime is unavailable")
            diagnostics = self._build_common_diagnostics(config=config)
            diagnostics["importError"] = import_error or "Audio runtime is unavailable"
            self._status = AudioStatusSnapshot(
                status="failed",
                active_config=_clone_audio_config(self._status.active_config),
                desired_config=desired,
                last_error=import_error or "Audio runtime is unavailable",
                last_applied_at=timestamp,
                diagnostics=diagnostics,
            )
            self._write_audio_diagnostic(
                "apply_engine_config",
                stage="import_failed",
                desiredConfig=desired.to_dict(),
                diagnostics=diagnostics,
            )
            return self.get_status()
        if desired.capture_source_type == "render_loopback" and (loopback_import_error is not None or loopback_engine_cls is None):
            diagnostics = self._build_common_diagnostics(config=config)
            diagnostics["loopbackRuntimeImportError"] = loopback_import_error or "Windows loopback runtime is unavailable"
            self._status = AudioStatusSnapshot(
                status="failed",
                active_config=_clone_audio_config(self._status.active_config),
                desired_config=desired,
                last_error=loopback_import_error or "Windows loopback runtime is unavailable",
                last_applied_at=timestamp,
                diagnostics=diagnostics,
            )
            self._write_audio_diagnostic(
                "apply_engine_config",
                stage="loopback_runtime_import_failed",
                desiredConfig=desired.to_dict(),
                diagnostics=diagnostics,
            )
            return self.get_status()

        try:
            devices, hostapis = self._load_device_catalog(audio_engine_cls)
            resolved_route = self._resolve_capture_route(
                audio_engine_cls=audio_engine_cls,
                desired=desired,
                devices=devices,
                hostapis=hostapis,
            )
        except ValueError as exc:
            self._logger.warning("audio route validation failed during device resolution: %s", exc)
            diagnostics = self._build_common_diagnostics(config=config)
            diagnostics["validationError"] = str(exc)
            self._status = AudioStatusSnapshot(
                status="failed",
                active_config=_clone_audio_config(self._status.active_config),
                desired_config=desired,
                last_error=str(exc),
                last_applied_at=timestamp,
                diagnostics=diagnostics,
            )
            self._write_audio_diagnostic(
                "apply_engine_config",
                stage="validation_failed",
                desiredConfig=desired.to_dict(),
                diagnostics=diagnostics,
            )
            return self.get_status()
        except LookupError as exc:
            self._logger.warning("audio device resolution failed: %s", exc)
            diagnostics = self._build_common_diagnostics(config=config)
            diagnostics["deviceResolutionError"] = str(exc)
            self._status = AudioStatusSnapshot(
                status="device_unavailable",
                active_config=_clone_audio_config(self._status.active_config),
                desired_config=desired,
                last_error=str(exc),
                last_applied_at=timestamp,
                diagnostics=diagnostics,
            )
            self._write_audio_diagnostic(
                "apply_engine_config",
                stage="device_resolution_failed",
                desiredConfig=desired.to_dict(),
                diagnostics=diagnostics,
            )
            return self.get_status()
        except Exception as exc:
            self._logger.exception("audio device resolution crashed")
            diagnostics = self._build_common_diagnostics(config=config)
            diagnostics["deviceResolutionCrash"] = str(exc)
            self._status = AudioStatusSnapshot(
                status="failed",
                active_config=_clone_audio_config(self._status.active_config),
                desired_config=desired,
                last_error=str(exc),
                last_applied_at=timestamp,
                diagnostics=diagnostics,
            )
            self._write_audio_diagnostic(
                "apply_engine_config",
                stage="device_resolution_crashed",
                desiredConfig=desired.to_dict(),
                diagnostics=diagnostics,
            )
            return self.get_status()

        try:
            self._logger.info(
                "resolved audio devices: capture_selected=%s | capture_runtime=%s | output=%s",
                resolved_route.capture_label,
                resolved_route.capture_runtime_label,
                resolved_route.output_label,
            )
            self._log_runtime_identity(
                context="apply_engine_config",
                capture_strategy=resolved_route.capture_strategy,
                capture_source_type=resolved_route.capture_source_type,
                capture_device_id=resolved_route.capture_config_device_id,
                capture_label=resolved_route.capture_label,
                output_device_id=resolved_route.output_device_id,
                output_label=resolved_route.output_label,
                loopback_endpoint_id=resolved_route.capture_runtime_device_id if resolved_route.capture_strategy == NATIVE_LOOPBACK_STRATEGY else None,
            )
            runtime_config, sample_rate_candidates = self._resolve_runtime_audio_config(
                desired=desired,
                devices=devices,
                hostapis=hostapis,
                capture_route=resolved_route,
            )
            self._logger.info(
                "validated sample-rate candidates for capture_type=%s capture=%s output=%s: %s",
                desired.capture_source_type,
                desired.capture_device_id,
                desired.output_device_id,
                sample_rate_candidates,
            )
        except ValueError as exc:
            self._logger.warning("audio setting validation failed: %s", exc)
            diagnostics = self._build_common_diagnostics(config=config)
            diagnostics["validationError"] = str(exc)
            self._status = AudioStatusSnapshot(
                status="failed",
                active_config=_clone_audio_config(self._status.active_config),
                desired_config=desired,
                last_error=str(exc),
                last_applied_at=timestamp,
                diagnostics=diagnostics,
            )
            self._write_audio_diagnostic(
                "apply_engine_config",
                stage="validation_failed",
                desiredConfig=desired.to_dict(),
                diagnostics=diagnostics,
            )
            return self.get_status()
        except Exception as exc:
            self._logger.exception("audio setting validation crashed")
            diagnostics = self._build_common_diagnostics(config=config)
            diagnostics["validationCrash"] = str(exc)
            self._status = AudioStatusSnapshot(
                status="failed",
                active_config=_clone_audio_config(self._status.active_config),
                desired_config=desired,
                last_error=str(exc),
                last_applied_at=timestamp,
                diagnostics=diagnostics,
            )
            self._write_audio_diagnostic(
                "apply_engine_config",
                stage="validation_crashed",
                desiredConfig=desired.to_dict(),
                diagnostics=diagnostics,
            )
            return self.get_status()

        if self._engine is not None and getattr(self._engine, "_running", False) and self._same_audio_config(self._status.active_config, runtime_config):
            self._logger.info("audio engine already running with the same config; keeping active streams")
            diagnostics = self._build_common_diagnostics(config=config)
            diagnostics["restartSkipped"] = True
            self._status = AudioStatusSnapshot(
                status="applied",
                active_config=runtime_config,
                desired_config=desired,
                last_error=None,
                last_applied_at=timestamp,
                diagnostics=diagnostics,
            )
            self._write_audio_diagnostic(
                "apply_engine_config",
                stage="already_running",
                desiredConfig=desired.to_dict(),
                activeConfig=runtime_config.to_dict(),
                diagnostics=diagnostics,
            )
            return self.get_status()

        if self._engine is not None:
            self._logger.info("restarting running audio engine for new device settings")
            self._engine.close()

        last_start_error: str | None = None
        for candidate_sample_rate in sample_rate_candidates:
            candidate_config = replace(runtime_config, sample_rate=str(candidate_sample_rate))
            try:
                processor = self._build_processor_for_config(
                    passthrough_processor_cls=passthrough_processor_cls,
                    samplerate=int(candidate_config.sample_rate),
                    channels=int(candidate_config.channels),
                )
                if resolved_route.capture_strategy == NATIVE_LOOPBACK_STRATEGY:
                    next_engine = loopback_engine_cls(
                        loopback_endpoint_id=resolved_route.capture_runtime_device_id,
                        playback_device=resolved_route.output_index,
                        samplerate=int(candidate_config.sample_rate),
                        channels=int(candidate_config.channels),
                        processor=processor,
                    )
                else:
                    next_engine = audio_engine_cls(
                        capture_device=resolved_route.capture_runtime_index,
                        playback_device=resolved_route.output_index,
                        samplerate=int(candidate_config.sample_rate),
                        channels=int(candidate_config.channels),
                        processor=processor,
                    )
                next_engine.start()
                self._engine = next_engine
                self._logger.info(
                    "audio route applied: capture=%s output=%s sample_rate=%s strategy=%s",
                    candidate_config.capture_device_id,
                    candidate_config.output_device_id,
                    candidate_config.sample_rate,
                    resolved_route.capture_strategy,
                )
                self._status = AudioStatusSnapshot(
                    status="applied",
                    active_config=candidate_config,
                    desired_config=desired,
                    last_error=None,
                    last_applied_at=timestamp,
                    diagnostics={
                        **self._build_common_diagnostics(config=config),
                        "captureStrategy": resolved_route.capture_strategy,
                        "resolvedSampleRate": candidate_config.sample_rate,
                        "sampleRateCandidates": sample_rate_candidates,
                    },
                )
                self._write_audio_diagnostic(
                    "apply_engine_config",
                    stage="applied",
                    desiredConfig=desired.to_dict(),
                    activeConfig=candidate_config.to_dict(),
                    diagnostics=self._status.diagnostics,
                )
                return self.get_status()
            except Exception as exc:
                last_start_error = str(exc)
                self._logger.warning(
                    "audio engine start failed at %s Hz, trying next fallback if available: %s",
                    candidate_sample_rate,
                    exc,
                )
                self._engine = None

        self._status = AudioStatusSnapshot(
            status="failed",
            active_config=_clone_audio_config(self._status.active_config),
            desired_config=desired,
            last_error=last_start_error or "Audio engine start failed",
            last_applied_at=timestamp,
            diagnostics={
                **self._build_common_diagnostics(config=config),
                "captureStrategy": resolved_route.capture_strategy,
                "sampleRateCandidates": sample_rate_candidates,
            },
        )
        self._write_audio_diagnostic(
            "apply_engine_config",
            stage="start_failed",
            desiredConfig=desired.to_dict(),
            diagnostics=self._status.diagnostics,
        )
        return self.get_status()

    def apply_active_profile(
        self,
        profile: SavedProfile | None,
        config: EngineConfig,
        *,
        reason: str = "runtime_profile_sync",
    ) -> RuntimeProfileStatusSnapshot:
        processor_mode = "eq" if self._processing_enabled and profile is not None else "passthrough"
        profile_curve_hash = self._stable_hash({
            "frequencies": profile.frequencies,
            "eqDb": profile.eq_db,
            "preampDb": profile.preamp_db,
        }) if profile is not None and profile.frequencies and profile.eq_db else None
        signature = self._runtime_processor_signature(
            mode=processor_mode,
            config=config,
            profile_id=profile.profile_id if profile is not None else None,
            params=profile.params if profile is not None else None,
            pipeline_config=profile.pipeline_config if profile is not None else None,
            curve_hash=profile_curve_hash,
        )
        params_hash = self._stable_hash(profile.params.to_dict()) if profile is not None else None
        if self._processor_signature_is_current(signature):
            self._processor_skip_count += 1
            engine_present = self._engine is not None
            self._runtime_profile_status.applied_to_audio = engine_present
            if engine_present and self._processing_enabled and profile is not None:
                self._runtime_profile_status.apply_status = "applied"
            self._runtime_profile_status.diagnostics = {
                **self._runtime_profile_status.diagnostics,
                **self._processor_diagnostics(
                    signature=signature,
                    coefficients_hash=self._pending_coefficients_hash,
                    reason=reason,
                    idempotent_skip=True,
                ),
                "profileParametersHash": params_hash,
            }
            self._logger.info(
                "runtime processor apply skipped (unchanged): reason=%s profile_id=%s signature=%s",
                reason,
                profile.profile_id if profile is not None else None,
                signature,
            )
            return self.get_runtime_profile_status()

        self._session_preview_status = SessionPreviewStatusSnapshot(
            session_id=None,
            target=None,
            label=None,
            processor_mode="passthrough",
            eq_curve_ready=False,
            eq_band_count=None,
            preamp_db=None,
            applied_to_audio=False,
            apply_status="idle",
            last_error=None,
            diagnostics={},
        )
        if profile is None:
            self._pending_eq_profile = None
            self._pending_processor_signature = signature
            self._pending_coefficients_hash = None
            self._last_processor_signature = signature
            self._logger.info("runtime profile cleared; processor mode passthrough")
            self._runtime_profile_status = RuntimeProfileStatusSnapshot(
                active_profile_id=None,
                active_profile_name=None,
                processor_mode="passthrough",
                eq_curve_ready=False,
                eq_band_count=None,
                preamp_db=None,
                applied_to_audio=self._engine is not None,
                apply_status="bypass" if not self._processing_enabled else "not_applied",
                last_error=None,
                diagnostics={
                    **self._build_common_diagnostics(config=config),
                    **self._processor_diagnostics(
                        signature=signature,
                        coefficients_hash=None,
                        reason=reason,
                    ),
                    "profileParametersHash": None,
                },
            )
            if self._engine is not None:
                processor = self._tag_processor(
                    self._create_passthrough_processor(),
                    signature=signature,
                    coefficients_hash=None,
                    reason=reason,
                )
                if self._engine.set_processor(processor, reason=reason, signature=signature):
                    self._processor_apply_count += 1
            self._write_audio_diagnostic(
                "apply_active_profile",
                stage="cleared",
                profileId=None,
                diagnostics=self._runtime_profile_status.diagnostics,
            )
            return self.get_runtime_profile_status()

        try:
            eq_profile, eq_curve = self._build_eq_profile(profile)
            self._pending_eq_profile = eq_profile
            coefficients_hash = self._coefficients_hash(eq_profile)
            self._pending_processor_signature = signature
            self._pending_coefficients_hash = coefficients_hash
            self._logger.info(
                "runtime EQ prepared for active profile %s (%s), processing_enabled=%s",
                profile.profile_id,
                profile.name,
                self._processing_enabled,
            )
            applied_to_audio = False
            apply_status = "bypass" if not self._processing_enabled else "ready"
            last_error = None
            if self._engine is not None:
                processor = self._tag_processor(
                    self._create_passthrough_processor() if not self._processing_enabled else self._create_equalizer_processor(
                        samplerate=int(config.audio.sample_rate),
                        channels=int(config.audio.channels),
                        eq_profile=eq_profile,
                    ),
                    signature=signature,
                    coefficients_hash=coefficients_hash,
                    reason=reason,
                )
                processor._earloop_target = profile.profile_id
                coefficients_hash = getattr(processor, "_earloop_coefficients_hash", coefficients_hash)
                self._logger.info(
                    "processor built: target=%s reason=%s processor_id=%s signature=%s coefficients_hash=%s bands=%s",
                    profile.profile_id,
                    reason,
                    id(processor),
                    signature,
                    coefficients_hash,
                    len(eq_profile.freqs_hz),
                )
                accepted = self._engine.set_processor(processor, reason=reason, signature=signature)
                if accepted:
                    self._processor_apply_count += 1
                engine_snapshot = self._engine.get_debug_snapshot()
                queued = engine_snapshot.get("pendingProcessorSignature") == signature
                applied_to_audio = not queued and engine_snapshot.get("processorSignature") == signature
                apply_status = "queued" if queued else ("bypass" if not self._processing_enabled else "processing")
                if queued:
                    self._logger.info(
                        "processor queued: target=%s reason=%s revision=%s processor_id=%s signature=%s queued_at_ns=%s",
                        profile.profile_id,
                        reason,
                        engine_snapshot.get("pendingProcessorRevision"),
                        engine_snapshot.get("pendingProcessorIdentity"),
                        signature,
                        engine_snapshot.get("pendingProcessorQueuedAtNs"),
                    )

            self._last_processor_signature = signature

            self._runtime_profile_status = RuntimeProfileStatusSnapshot(
                active_profile_id=profile.profile_id,
                active_profile_name=profile.name,
                processor_mode="passthrough" if not self._processing_enabled else "eq",
                eq_curve_ready=True,
                eq_band_count=int(len(eq_curve.freqs_hz)),
                preamp_db=float(eq_curve.preamp_db),
                applied_to_audio=applied_to_audio,
                apply_status=apply_status,
                last_error=last_error,
                diagnostics={
                    **self._build_common_diagnostics(config=config),
                    "profileId": profile.profile_id,
                    "profileName": profile.name,
                    "profileParams": profile.params.to_dict(),
                    "profileParametersHash": params_hash,
                    **self._processor_diagnostics(
                        signature=signature,
                        coefficients_hash=coefficients_hash,
                        reason=reason,
                    ),
                },
            )
            self._write_audio_diagnostic(
                "apply_active_profile",
                stage="applied",
                profileId=profile.profile_id,
                profileName=profile.name,
                profileParams=profile.params.to_dict(),
                diagnostics=self._runtime_profile_status.diagnostics,
            )
            return self.get_runtime_profile_status()
        except Exception as exc:
            self._logger.exception("runtime EQ preparation failed for profile %s", profile.profile_id)
            self._runtime_profile_status = RuntimeProfileStatusSnapshot(
                active_profile_id=profile.profile_id,
                active_profile_name=profile.name,
                processor_mode="passthrough",
                eq_curve_ready=False,
                eq_band_count=None,
                preamp_db=None,
                applied_to_audio=False,
                apply_status="failed",
                last_error=str(exc),
                diagnostics={
                    **self._build_common_diagnostics(config=config),
                    "profileId": profile.profile_id,
                    "profileName": profile.name,
                    "profileParams": profile.params.to_dict(),
                },
            )
            self._write_audio_diagnostic(
                "apply_active_profile",
                stage="failed",
                profileId=profile.profile_id,
                profileName=profile.name,
                profileParams=profile.params.to_dict(),
                diagnostics=self._runtime_profile_status.diagnostics,
            )
            return self.get_runtime_profile_status()

    def set_processing_enabled(
        self,
        enabled: bool,
        profile: SavedProfile | None,
        config: EngineConfig,
        *,
        reason: str = "runtime_profile_sync",
    ) -> RuntimeProfileStatusSnapshot:
        next_enabled = bool(enabled)
        if self._processing_enabled != next_enabled:
            self._logger.info("processing_enabled changed: %s reason=%s", next_enabled, reason)
        self._processing_enabled = next_enabled
        return self.apply_active_profile(profile, config, reason=reason)

    def apply_session_preview(
        self,
        *,
        session_id: str,
        target: str,
        params: PerceptualParams,
        label: str,
        config: EngineConfig,
        frequencies: list[float] | None = None,
        eq_db: list[float] | None = None,
        preamp_db: float = 0.0,
        curve_source: str | None = None,
    ) -> SessionPreviewStatusSnapshot:
        reason = f"session_preview:{target}"
        has_runtime_curve = len(frequencies or []) == 23 and len(eq_db or []) == 23
        source_curve_hash = self._stable_hash({
            "frequencies": frequencies,
            "eqDb": eq_db,
            "preampDb": preamp_db,
        }) if has_runtime_curve else None
        signature = self._runtime_processor_signature(
            mode="eq",
            config=config,
            profile_id=f"session-preview:{session_id}:{target}",
            params=params,
            curve_hash=source_curve_hash,
        )
        params_hash = self._stable_hash(params.to_dict())
        self._logger.info("session preview requested: session_id=%s target=%s label=%s", session_id, target, label)
        if self._processor_signature_is_current(signature):
            self._processor_skip_count += 1
            self._session_preview_status.diagnostics = {
                **self._session_preview_status.diagnostics,
                **self._processor_diagnostics(
                    signature=signature,
                    coefficients_hash=self._session_preview_status.diagnostics.get("coefficientsHash"),
                    reason=reason,
                    idempotent_skip=True,
                ),
                "profileParametersHash": params_hash,
            }
            self._logger.info(
                "session preview apply skipped (unchanged): session_id=%s target=%s signature=%s",
                session_id,
                target,
                signature,
            )
            return self.get_session_preview_status()
        try:
            if not has_runtime_curve:
                raise ValueError("Session preview requires the production mapper 23-band EQ curve")
            eq_profile, eq_curve = self._build_eq_profile_from_curve(
                profile_id=f"session-preview:{session_id}:{target}",
                label=label,
                frequencies=list(frequencies or []),
                eq_db=list(eq_db or []),
                preamp_db=float(preamp_db),
            )
            curve_hash = self._coefficients_hash(eq_profile)
            coefficients_hash = None
            applied_to_audio = False
            apply_status = "ready"
            if self._engine is not None:
                processor = self._tag_processor(
                    self._create_equalizer_processor(
                        samplerate=int(config.audio.sample_rate),
                        channels=int(config.audio.channels),
                        eq_profile=eq_profile,
                    ),
                    signature=signature,
                    coefficients_hash=curve_hash,
                    reason=reason,
                )
                coefficients_hash = getattr(processor, "_earloop_coefficients_hash", None)
                self._logger.info(
                    "processor built: target=%s reason=%s processor_id=%s signature=%s curve_hash=%s coefficients_hash=%s bands=%s",
                    target,
                    reason,
                    id(processor),
                    signature,
                    curve_hash,
                    coefficients_hash,
                    len(eq_profile.freqs_hz),
                )
                accepted = self._engine.set_processor(processor, reason=reason, signature=signature)
                if accepted:
                    self._processor_apply_count += 1
                engine_snapshot = self._engine.get_debug_snapshot()
                queued = engine_snapshot.get("pendingProcessorSignature") == signature
                applied_to_audio = not queued and engine_snapshot.get("processorSignature") == signature
                apply_status = "queued" if queued else ("processing" if applied_to_audio else "ready")
                if queued:
                    self._logger.info(
                        "processor queued: target=%s reason=%s revision=%s processor_id=%s signature=%s queued_at_ns=%s",
                        target,
                        reason,
                        engine_snapshot.get("pendingProcessorRevision"),
                        engine_snapshot.get("pendingProcessorIdentity"),
                        signature,
                        engine_snapshot.get("pendingProcessorQueuedAtNs"),
                    )
                    engine_snapshot = self._wait_for_first_processed_revision(signature)
                    first_processed = engine_snapshot.get("lastFirstProcessed") or {}
                    if first_processed.get("signature") == signature:
                        queued = False
                        applied_to_audio = True
                        apply_status = "processing"
                else:
                    self._logger.info(
                        "session preview processor already current: session_id=%s target=%s processor_id=%s signature=%s",
                        session_id,
                        target,
                        engine_snapshot.get("processorIdentity"),
                        signature,
                    )
            else:
                self._logger.info("session preview prepared without live audio engine: session_id=%s target=%s", session_id, target)

            if self._runtime_profile_status.active_profile_id is not None:
                self._runtime_profile_status.applied_to_audio = False
                if self._runtime_profile_status.apply_status == "applied":
                    self._runtime_profile_status.apply_status = "preview_overridden"

            self._session_preview_status = SessionPreviewStatusSnapshot(
                session_id=session_id,
                target=target,
                label=label,
                processor_mode="eq",
                eq_curve_ready=True,
                eq_band_count=int(len(eq_curve.freqs_hz)),
                preamp_db=float(eq_curve.preamp_db),
                applied_to_audio=applied_to_audio,
                apply_status=apply_status,
                last_error=None,
                diagnostics={
                    **self._build_common_diagnostics(config=config),
                    "sessionId": session_id,
                    "target": target,
                    "label": label,
                    "requestedParams": params.to_dict(),
                    "effectiveParams": params.to_dict(),
                    "previewSource": "session_target",
                    "curveSource": curve_source or "session_pair_23_band",
                    "curveHash": curve_hash,
                    "profileParametersHash": params_hash,
                    **self._processor_diagnostics(
                        signature=signature,
                        coefficients_hash=coefficients_hash,
                        reason=reason,
                    ),
                },
            )
            self._write_audio_diagnostic(
                "apply_session_preview",
                stage="applied" if applied_to_audio else "prepared",
                sessionId=session_id,
                target=target,
                label=label,
                requestedParams=params.to_dict(),
                effectiveParams=params.to_dict(),
                diagnostics=self._session_preview_status.diagnostics,
            )
            return self.get_session_preview_status()
        except Exception as exc:
            self._logger.exception("session preview apply failed: session_id=%s target=%s", session_id, target)
            self._session_preview_status = SessionPreviewStatusSnapshot(
                session_id=session_id,
                target=target if target in {"A", "B", "base"} else None,
                label=label,
                processor_mode="passthrough",
                eq_curve_ready=False,
                eq_band_count=None,
                preamp_db=None,
                applied_to_audio=False,
                apply_status="failed",
                last_error=str(exc),
                diagnostics={
                    **self._build_common_diagnostics(config=config),
                    "sessionId": session_id,
                    "target": target,
                    "label": label,
                    "requestedParams": params.to_dict(),
                    "effectiveParams": params.to_dict(),
                },
            )
            self._write_audio_diagnostic(
                "apply_session_preview",
                stage="failed",
                sessionId=session_id,
                target=target,
                label=label,
                requestedParams=params.to_dict(),
                effectiveParams=params.to_dict(),
                diagnostics=self._session_preview_status.diagnostics,
            )
            return self.get_session_preview_status()

    def _resolve_device_index(
        self,
        configured_device: str,
        *,
        devices: list[Any],
        hostapis: list[Any],
        require_input: bool = False,
        require_output: bool = False,
        configured_name: str | None = None,
        configured_hostapi: str | None = None,
    ) -> int:
        kind = "input" if require_input else "output"
        endpoint_ids = self._load_windows_endpoint_ids_by_name()
        identity_occurrences: dict[tuple[str, str, str], int] = {}
        candidates: list[tuple[int, str, str | None, str, str | None]] = []
        for index, device in enumerate(devices):
            if require_input and int(device.get("max_input_channels", 0)) <= 0:
                continue
            if require_output and int(device.get("max_output_channels", 0)) <= 0:
                continue
            name = str(device.get("name", index))
            hostapi = self._resolve_hostapi_name(device=device, hostapis=hostapis)
            device_id, endpoint_id = self._catalog_device_identity(
                index=index,
                label=name,
                kind=kind,
                hostapi=hostapi,
                endpoint_ids=endpoint_ids,
                occurrences=identity_occurrences,
            )
            candidates.append((index, device_id, endpoint_id, name, hostapi))

        # PortAudio indexes are deliberately not accepted as persisted identity.
        # They are only returned after resolving a live endpoint in this process.
        if configured_device and not configured_device.isdigit():
            stable_matches = [
                candidate for candidate in candidates
                if configured_device in {candidate[1], candidate[2]}
            ]
            if len(stable_matches) == 1:
                return stable_matches[0][0]
            if len(stable_matches) > 1:
                raise LookupError(f"Configured {kind} device is ambiguous: {configured_device}")

        saved_name = configured_name or (configured_device if not configured_device.isdigit() else None)
        normalized_name = self._normalize_device_name(saved_name)
        normalized_hostapi = self._normalize_device_name(configured_hostapi)
        name_matches = [
            candidate for candidate in candidates
            if normalized_name
            and self._normalize_device_name(candidate[3]) == normalized_name
            and (
                not normalized_hostapi
                or self._normalize_device_name(candidate[4]) == normalized_hostapi
            )
        ]
        if len(name_matches) == 1:
            return name_matches[0][0]
        if len(name_matches) > 1:
            raise LookupError(f"Configured {kind} device name is ambiguous: {saved_name}")
        raise LookupError(f"Configured {kind} device is unavailable: {configured_device}")

    def _resolve_capture_route(
        self,
        *,
        audio_engine_cls: type[Any],
        desired: EngineAudioConfig,
        devices: list[Any],
        hostapis: list[Any],
    ) -> ResolvedCaptureRoute:
        output_index = self._resolve_device_index(
            desired.output_device_id,
            devices=devices,
            hostapis=hostapis,
            require_output=True,
            configured_name=desired.output_device_name,
            configured_hostapi=desired.output_device_hostapi,
        )
        output_label = self._describe_device(index=output_index, device=devices[output_index], hostapis=hostapis)

        if desired.capture_source_type == "input":
            capture_index = self._resolve_device_index(
                desired.capture_device_id,
                devices=devices,
                hostapis=hostapis,
                require_input=True,
                configured_name=desired.capture_device_name,
                configured_hostapi=desired.capture_device_hostapi,
            )
            if capture_index == output_index:
                raise ValueError("Capture and output devices resolve to the same audio endpoint")
            capture_label = self._describe_device(index=capture_index, device=devices[capture_index], hostapis=hostapis)
            return ResolvedCaptureRoute(
                capture_source_type="input",
                capture_strategy="input_sounddevice",
                capture_config_device_id=desired.capture_device_id,
                capture_runtime_device_id=str(capture_index),
                capture_runtime_index=capture_index,
                output_device_id=desired.output_device_id,
                output_index=output_index,
                capture_label=capture_label,
                capture_runtime_label=capture_label,
                output_label=output_label,
            )

        if desired.capture_source_type != "render_loopback":
            raise ValueError(f"Unsupported capture source type: {desired.capture_source_type}")

        live_loopback = self._find_live_loopback_microphone(desired.capture_device_id)
        if live_loopback is not None:
            loopback_endpoint_id = str(live_loopback.id)
            try:
                output_endpoint_id = self._resolve_loopback_endpoint_id(
                    render_name=str(devices[output_index].get("name", output_index)),
                )
            except LookupError:
                output_endpoint_id = None
            if loopback_endpoint_id == output_endpoint_id:
                raise ValueError("Capture render endpoint and output device resolve to the same audio endpoint")
            render_name = str(live_loopback.name)
            return ResolvedCaptureRoute(
                capture_source_type="render_loopback",
                capture_strategy=NATIVE_LOOPBACK_STRATEGY,
                capture_config_device_id=desired.capture_device_id,
                capture_runtime_device_id=loopback_endpoint_id,
                capture_runtime_index=None,
                output_device_id=desired.output_device_id,
                output_index=output_index,
                capture_label=f"Core Audio '{render_name}' endpoint={loopback_endpoint_id}",
                capture_runtime_label=f"loopback:{loopback_endpoint_id}",
                output_label=output_label,
            )

        render_index = self._resolve_device_index(
            desired.capture_device_id,
            devices=devices,
            hostapis=hostapis,
            require_output=True,
            configured_name=desired.capture_device_name,
            configured_hostapi=desired.capture_device_hostapi,
        )
        if render_index == output_index:
            raise ValueError("Capture render endpoint and output device resolve to the same audio endpoint")
        render_hostapi = self._resolve_hostapi_name(device=devices[render_index], hostapis=hostapis)
        if not self._is_wasapi_hostapi(render_hostapi):
            raise ValueError("Render loopback capture requires a Windows WASAPI render endpoint")

        loopback_endpoint_id = self._resolve_loopback_endpoint_id(render_name=str(devices[render_index].get("name", render_index)))
        render_label = self._describe_device(index=render_index, device=devices[render_index], hostapis=hostapis)
        return ResolvedCaptureRoute(
            capture_source_type="render_loopback",
            capture_strategy=NATIVE_LOOPBACK_STRATEGY,
            capture_config_device_id=desired.capture_device_id,
            capture_runtime_device_id=loopback_endpoint_id,
            capture_runtime_index=None,
            output_device_id=desired.output_device_id,
            output_index=output_index,
            capture_label=render_label,
            capture_runtime_label=f"loopback:{loopback_endpoint_id}",
            output_label=output_label,
        )

    def _resolve_loopback_endpoint_id(
        self,
        *,
        render_name: str,
    ) -> str:
        soundcard_runtime, import_error = self._load_soundcard_runtime()
        if import_error is not None or soundcard_runtime is None:
            raise LookupError(import_error or LOOPBACK_UNSUPPORTED_REASON)
        normalized_render_name = self._normalize_loopback_name(render_name)
        matches = [
            str(microphone.id)
            for microphone in soundcard_runtime.all_microphones(include_loopback=True)
            if getattr(microphone, "isloopback", False)
            and self._normalize_loopback_name(microphone.name) == normalized_render_name
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise LookupError(f"Loopback endpoint name is ambiguous: {render_name}")
        raise LookupError(LOOPBACK_UNSUPPORTED_REASON)

    def _find_live_loopback_microphone(self, endpoint_id: str):
        soundcard_runtime, import_error = self._load_soundcard_runtime()
        if import_error is not None or soundcard_runtime is None:
            return None
        for microphone in soundcard_runtime.all_microphones(include_loopback=True):
            if not getattr(microphone, "isloopback", False):
                continue
            if str(microphone.id) == endpoint_id:
                return microphone
        return None

    def _load_device_catalog(self, audio_engine_cls: type[Any]) -> tuple[list[Any], list[Any]]:
        import sounddevice as sd

        return list(audio_engine_cls.list_devices()), list(sd.query_hostapis())

    def _load_windows_endpoint_ids_by_name(self) -> dict[str, dict[str, list[str]]]:
        result: dict[str, dict[str, list[str]]] = {"input": {}, "output": {}}
        soundcard_runtime, import_error = self._load_soundcard_runtime()
        if import_error is not None or soundcard_runtime is None:
            return result
        try:
            endpoint_groups = {
                "input": soundcard_runtime.all_microphones(include_loopback=False),
                "output": soundcard_runtime.all_speakers(),
            }
            for kind, endpoints in endpoint_groups.items():
                for endpoint in endpoints:
                    key = self._normalize_device_name(endpoint.name)
                    if key:
                        result[kind].setdefault(key, []).append(str(endpoint.id))
        except Exception:
            self._logger.exception("Windows endpoint identity enumeration failed")
        return result

    def _catalog_device_identity(
        self,
        *,
        index: int,
        label: str,
        kind: Literal["input", "output"],
        hostapi: str | None,
        endpoint_ids: dict[str, dict[str, list[str]]],
        occurrences: dict[tuple[str, str, str], int],
    ) -> tuple[str, str | None]:
        normalized_name = self._normalize_device_name(label)
        matching_endpoint_ids = endpoint_ids[kind].get(normalized_name, []) if self._is_wasapi_hostapi(hostapi) else []
        endpoint_id = matching_endpoint_ids[0] if len(matching_endpoint_ids) == 1 else None
        if endpoint_id:
            return endpoint_id, endpoint_id
        normalized_hostapi = self._normalize_device_name(hostapi) or "unknown"
        occurrence_key = (kind, normalized_hostapi, normalized_name)
        occurrence = occurrences.get(occurrence_key, 0)
        occurrences[occurrence_key] = occurrence + 1
        digest = hashlib.sha256(f"{kind}\0{normalized_hostapi}\0{normalized_name}".encode("utf-8")).hexdigest()[:16]
        return f"portaudio:{kind}:{digest}:{occurrence}", None

    def _resolve_hostapi_name(self, *, device: Any, hostapis: list[Any]) -> str | None:
        hostapi_index = int(device.get("hostapi", -1))
        return hostapis[hostapi_index]["name"] if 0 <= hostapi_index < len(hostapis) else None

    def _annotate_wasapi_compatibility(
        self,
        *,
        inputs: list[AudioDeviceInfo],
        outputs: list[AudioDeviceInfo],
        devices: list[Any],
        hostapis: list[Any],
        input_indexes_by_id: dict[str, int],
        output_indexes_by_id: dict[str, int],
    ) -> None:
        wasapi_inputs = [device for device in inputs if self._is_wasapi_hostapi(device.hostapi)]
        wasapi_outputs = [device for device in outputs if self._is_wasapi_hostapi(device.hostapi)]
        for input_info in wasapi_inputs:
            input_index = input_indexes_by_id.get(input_info.device_id)
            if input_index is None:
                continue
            for output_info in wasapi_outputs:
                output_index = output_indexes_by_id.get(output_info.device_id)
                if output_index is None:
                    continue
                channels = min(
                    2,
                    input_info.max_input_channels or 0,
                    output_info.max_output_channels or 0,
                )
                if channels <= 0:
                    continue
                compatible_sample_rates = self._find_pair_sample_rates(
                    input_index=input_index,
                    output_index=output_index,
                    input_device=devices[input_index],
                    output_device=devices[output_index],
                    channels=channels,
                )
                if not compatible_sample_rates:
                    continue
                input_info.compatible_device_ids.append(output_info.device_id)
                output_info.compatible_device_ids.append(input_info.device_id)
                for sample_rate in compatible_sample_rates:
                    if sample_rate not in input_info.compatible_sample_rates:
                        input_info.compatible_sample_rates.append(sample_rate)
                    if sample_rate not in output_info.compatible_sample_rates:
                        output_info.compatible_sample_rates.append(sample_rate)

    def _annotate_native_loopback_support(
        self,
        *,
        outputs: list[AudioDeviceInfo],
        devices: list[Any],
        hostapis: list[Any],
        output_indexes_by_id: dict[str, int],
    ) -> None:
        soundcard_runtime, import_error = self._load_soundcard_runtime()
        loopback_ids_by_name: dict[str, list[str]] = {}
        if import_error is None and soundcard_runtime is not None:
            for microphone in soundcard_runtime.all_microphones(include_loopback=True):
                if not getattr(microphone, "isloopback", False):
                    continue
                loopback_ids_by_name.setdefault(
                    self._normalize_loopback_name(microphone.name),
                    [],
                ).append(str(microphone.id))
        for output_info in outputs:
            output_info.supports_loopback = False
            output_info.loopback_input_device_id = None
            output_info.loopback_endpoint_id = None
            output_index = output_indexes_by_id.get(output_info.device_id)
            if output_index is None:
                continue
            hostapi_name = self._resolve_hostapi_name(device=devices[output_index], hostapis=hostapis)
            if not self._is_wasapi_hostapi(hostapi_name):
                continue
            endpoint_matches = loopback_ids_by_name.get(
                self._normalize_loopback_name(str(devices[output_index].get("name", output_index))),
                [],
            )
            if len(endpoint_matches) != 1:
                continue
            endpoint_id = endpoint_matches[0]
            output_info.supports_loopback = True
            output_info.loopback_endpoint_id = endpoint_id

    def _append_live_loopback_devices(self, *, outputs: list[AudioDeviceInfo]) -> None:
        """Merge live Core Audio loopback endpoints missing from PortAudio's cached catalog."""
        soundcard_runtime, import_error = self._load_soundcard_runtime()
        if import_error is not None or soundcard_runtime is None:
            return
        represented_endpoint_ids = {
            output.loopback_endpoint_id
            for output in outputs
            if output.loopback_endpoint_id
        }
        for microphone in soundcard_runtime.all_microphones(include_loopback=True):
            if not getattr(microphone, "isloopback", False):
                continue
            endpoint_id = str(microphone.id)
            if endpoint_id in represented_endpoint_ids:
                continue
            outputs.append(AudioDeviceInfo(
                device_id=endpoint_id,
                label=str(microphone.name),
                kind="output",
                is_default=False,
                hostapi=WASAPI_HOSTAPI_NAME,
                max_input_channels=0,
                max_output_channels=0,
                default_sample_rate=None,
                supports_loopback=True,
                loopback_endpoint_id=endpoint_id,
                endpoint_id=endpoint_id,
            ))
            represented_endpoint_ids.add(endpoint_id)

    def _find_pair_sample_rates(
        self,
        *,
        input_index: int,
        output_index: int,
        input_device: Any,
        output_device: Any,
        channels: int,
    ) -> list[str]:
        sample_rates: list[str] = []
        for candidate in self._collect_sample_rate_candidates(
            requested_sample_rate=None,
            input_device=input_device,
            output_device=output_device,
        ):
            try:
                self._validate_settings(
                    capture_route=ResolvedCaptureRoute(
                        capture_source_type="input",
                        capture_strategy="input_sounddevice",
                        capture_config_device_id=str(input_index),
                        capture_runtime_device_id=str(input_index),
                        capture_runtime_index=input_index,
                        output_device_id=str(output_index),
                        output_index=output_index,
                        capture_label=str(input_device.get("name", input_index)),
                        capture_runtime_label=str(input_device.get("name", input_index)),
                        output_label=str(output_device.get("name", output_index)),
                    ),
                    output_index=output_index,
                    samplerate=candidate,
                    channels=channels,
                )
                sample_rates.append(str(candidate))
            except Exception:
                continue
        return sample_rates

    def _resolve_runtime_audio_config(
        self,
        *,
        desired: EngineAudioConfig,
        devices: list[Any],
        hostapis: list[Any],
        capture_route: ResolvedCaptureRoute,
    ) -> tuple[EngineAudioConfig, list[int]]:
        output_device = devices[capture_route.output_index]
        if capture_route.capture_source_type == "input":
            input_device = devices[capture_route.capture_runtime_index]
        else:
            input_device = output_device
        requested_sample_rate = self._safe_int(desired.sample_rate)
        sample_rate_candidates = self._build_sample_rate_candidates(
            capture_route=capture_route,
            input_device=input_device,
            output_device=output_device,
            requested_sample_rate=requested_sample_rate,
            channels=self._safe_int(desired.channels),
        )
        return (
            EngineAudioConfig(
                capture_source_type=desired.capture_source_type,
                capture_device_id=desired.capture_device_id,
                output_device_id=desired.output_device_id,
                sample_rate=str(sample_rate_candidates[0]),
                channels=desired.channels,
                capture_device_name=desired.capture_device_name,
                capture_device_hostapi=desired.capture_device_hostapi,
                output_device_name=desired.output_device_name,
                output_device_hostapi=desired.output_device_hostapi,
            ),
            sample_rate_candidates,
        )

    def _validate_settings(self, *, capture_route: ResolvedCaptureRoute, output_index: int, samplerate: int, channels: int) -> None:
        import sounddevice as sd

        if capture_route.capture_source_type == "input":
            sd.check_input_settings(device=capture_route.capture_runtime_index, samplerate=samplerate, channels=channels)
        else:
            self._check_loopback_settings(loopback_endpoint_id=capture_route.capture_runtime_device_id, samplerate=samplerate, channels=channels)
        sd.check_output_settings(device=output_index, samplerate=samplerate, channels=channels)

    def _probe_settings(
        self,
        *,
        capture_route: ResolvedCaptureRoute,
        output_index: int,
        samplerate: int,
        channels: int,
    ) -> tuple[bool, str | None, bool, str | None]:
        import sounddevice as sd

        input_ok = True
        input_error: str | None = None
        output_ok = True
        output_error: str | None = None

        try:
            if capture_route.capture_source_type == "input":
                sd.check_input_settings(device=capture_route.capture_runtime_index, samplerate=samplerate, channels=channels)
            else:
                self._check_loopback_settings(loopback_endpoint_id=capture_route.capture_runtime_device_id, samplerate=samplerate, channels=channels)
        except Exception as exc:
            input_ok = False
            input_error = str(exc)

        try:
            sd.check_output_settings(device=output_index, samplerate=samplerate, channels=channels)
        except Exception as exc:
            output_ok = False
            output_error = str(exc)

        return input_ok, input_error, output_ok, output_error

    def _build_sample_rate_candidates(
        self,
        *,
        capture_route: ResolvedCaptureRoute,
        input_device: Any,
        output_device: Any,
        requested_sample_rate: int,
        channels: int,
    ) -> list[int]:
        candidates = self._collect_sample_rate_candidates(
            requested_sample_rate=requested_sample_rate,
            input_device=input_device,
            output_device=output_device,
        )

        valid_candidates: list[int] = []
        candidate_failures: list[str] = []
        for candidate in candidates:
            input_ok, input_error, output_ok, output_error = self._probe_settings(
                capture_route=capture_route,
                output_index=capture_route.output_index,
                samplerate=candidate,
                channels=channels,
            )
            if input_ok and output_ok:
                valid_candidates.append(candidate)
                continue
            candidate_failures.append(
                f"{candidate}Hz: input={'ok' if input_ok else input_error}; output={'ok' if output_ok else output_error}"
            )

        if valid_candidates:
            if valid_candidates[0] != requested_sample_rate:
                self._logger.info(
                    "sample rate fallback applied: requested=%s resolved=%s capture=%s output=%s strategy=%s",
                    requested_sample_rate,
                    valid_candidates[0],
                    capture_route.capture_config_device_id,
                    capture_route.output_device_id,
                    capture_route.capture_strategy,
                )
            return valid_candidates

        self._logger.warning(
            "no compatible sample rate for capture=%s output=%s channels=%s strategy=%s; candidates=%s; failures=%s",
            capture_route.capture_config_device_id,
            capture_route.output_device_id,
            channels,
            capture_route.capture_strategy,
            candidates,
            candidate_failures,
        )

        raise ValueError(
            "No compatible sample rate found for the selected capture/output route"
        )

    def _collect_sample_rate_candidates(
        self,
        *,
        requested_sample_rate: int | None,
        input_device: Any,
        output_device: Any,
    ) -> list[int]:
        candidates: list[int] = []
        for value in (
            requested_sample_rate,
            self._safe_int(self._normalize_sample_rate(output_device.get("default_samplerate"))),
            self._safe_int(self._normalize_sample_rate(input_device.get("default_samplerate"))),
            48000,
            44100,
            88200,
            96000,
        ):
            if value is None or value <= 0 or value in candidates:
                continue
            candidates.append(value)
        return candidates

    @staticmethod
    def _normalize_sample_rate(value: Any) -> str | None:
        if value is None:
            return None
        try:
            return str(int(float(value)))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _safe_int(value: Any) -> int | None:
        try:
            return int(str(value))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _is_wasapi_hostapi(hostapi_name: str | None) -> bool:
        return hostapi_name == WASAPI_HOSTAPI_NAME

    @staticmethod
    def _normalize_loopback_name(name: str) -> str:
        normalized = name.casefold()
        for token in ("(loopback)", "[loopback]", " loopback"):
            normalized = normalized.replace(token, "")
        return " ".join(normalized.split())

    @staticmethod
    def _normalize_device_name(name: Any) -> str:
        return " ".join(str(name or "").strip().casefold().split())

    def _check_loopback_settings(self, *, loopback_endpoint_id: str, samplerate: int, channels: int) -> None:
        try:
            soundcard_runtime, import_error = self._load_soundcard_runtime()
            if import_error is not None or soundcard_runtime is None:
                raise RuntimeError(import_error or LOOPBACK_UNSUPPORTED_REASON)
            microphone = soundcard_runtime.get_microphone(loopback_endpoint_id, include_loopback=True)
            if microphone is None or not getattr(microphone, "isloopback", False):
                raise RuntimeError(LOOPBACK_UNSUPPORTED_REASON)
            with microphone.recorder(samplerate=samplerate, channels=channels, blocksize=128):
                return None
        except Exception as exc:
            raise RuntimeError(f"Loopback capture is unavailable: {exc}") from exc

    def _describe_device(self, *, index: int, device: Any, hostapis: list[Any]) -> str:
        return (
            f"#{index} '{device.get('name', index)}' "
            f"hostapi={self._resolve_hostapi_name(device=device, hostapis=hostapis)} "
            f"in={int(device.get('max_input_channels', 0))} "
            f"out={int(device.get('max_output_channels', 0))} "
            f"default_sr={self._normalize_sample_rate(device.get('default_samplerate'))}"
        )

    def _load_audio_runtime(self) -> tuple[type[Any] | None, type[Any] | None, str | None]:
        try:
            from earloop.audio.engine import AudioEngine
            from earloop.audio.processors import PassthroughProcessor
        except Exception as exc:
            return None, None, str(exc)
        return AudioEngine, PassthroughProcessor, None

    def _load_windows_loopback_runtime(self) -> tuple[type[Any] | None, str | None]:
        if os.name != "nt":
            return None, "Windows native loopback runtime is only available on Windows"
        try:
            from earloop.audio.windows_loopback_engine import WindowsLoopbackAudioEngine
        except Exception as exc:
            return None, str(exc)
        return WindowsLoopbackAudioEngine, None

    def _load_soundcard_runtime(self):
        if os.name != "nt":
            return None, "Windows native loopback runtime is only available on Windows"
        try:
            import soundcard as sc
        except Exception as exc:
            return None, str(exc)
        return sc, None

    def _build_processor_for_config(self, *, passthrough_processor_cls: type[Any], samplerate: int, channels: int) -> Any:
        if not self._processing_enabled or self._pending_eq_profile is None:
            processor = passthrough_processor_cls()
        else:
            processor = self._create_equalizer_processor(samplerate=samplerate, channels=channels, eq_profile=self._pending_eq_profile)
        if self._pending_processor_signature is None:
            return processor
        return self._tag_processor(
            processor,
            signature=self._pending_processor_signature,
            coefficients_hash=self._pending_coefficients_hash,
            reason="audio_engine_start",
        )

    def _create_equalizer_processor(self, *, samplerate: int, channels: int, eq_profile: Any) -> Any:
        from earloop.audio.processors import EqualizerProcessor

        _, fitted = self._fit_eq_curve(
            samplerate=samplerate,
            frequencies=eq_profile.freqs_hz,
            eq_db=eq_profile.gains_db,
        )
        return EqualizerProcessor(
            samplerate=samplerate,
            channels=channels,
            initial_profile=eq_profile,
            fitted_result=fitted,
        )

    def _create_passthrough_processor(self) -> Any:
        from earloop.audio.processors import PassthroughProcessor

        return PassthroughProcessor()

    def _build_eq_profile(self, profile: SavedProfile) -> tuple[Any, Any]:
        if len(profile.frequencies) != 23 or len(profile.eq_db) != 23:
            raise ValueError("Active profile requires the production mapper 23-band EQ curve")
        return self._build_eq_profile_from_curve(
            profile_id=profile.profile_id,
            label=profile.name,
            frequencies=profile.frequencies,
            eq_db=profile.eq_db,
            preamp_db=profile.preamp_db,
        )

    def _build_eq_profile_from_curve(
        self,
        *,
        profile_id: str,
        label: str,
        frequencies: list[float],
        eq_db: list[float],
        preamp_db: float,
    ) -> tuple[Any, Any]:
        import numpy as np
        from earloop.audio.processors import EqProfile
        from earloop.ml.types import EqCurve

        freqs = np.asarray(frequencies, dtype=np.float64)
        gains = np.asarray(eq_db, dtype=np.float64)
        if freqs.ndim != 1 or gains.ndim != 1 or freqs.size != 23 or gains.size != 23:
            raise ValueError("Runtime EQ curve must contain exactly 23 matching frequency and gain values")
        if np.any(freqs <= 0.0) or np.any(np.diff(freqs) <= 0.0):
            raise ValueError("Runtime EQ frequencies must be positive and strictly increasing")
        if not np.all(np.isfinite(gains)) or not np.isfinite(preamp_db):
            raise ValueError("Runtime EQ curve contains non-finite values")

        eq_curve = EqCurve(
            freqs_hz=freqs.astype(np.float32),
            gains_db=gains.astype(np.float32),
            preamp_db=float(preamp_db),
        )
        eq_profile = EqProfile(
            profile_id=abs(hash(profile_id)) % (10 ** 9),
            freqs_hz=freqs,
            gains_db=gains,
            preamp_db=float(preamp_db),
            name=label,
        )
        return eq_profile, eq_curve

    def _build_eq_profile_from_params(self, *, profile_id: str, label: str, params: PerceptualParams) -> tuple[Any, Any]:
        import numpy as np
        from earloop.audio.processors import EqProfile
        from earloop.ml.mapping.parametric_eq import ParametricEqMapper
        from earloop.ml.types import PerceptualProfile

        mapper = ParametricEqMapper(np.asarray(EQ_BAND_FREQUENCIES, dtype=np.float32))
        perceptual_profile = PerceptualProfile(
            values=np.asarray([
                params.bass,
                params.tilt,
                params.presence,
                params.air,
                params.lowmid,
                params.sparkle,
            ], dtype=np.float32),
            profile_id=profile_id,
            label=label,
        )
        eq_curve = mapper.map_profile(perceptual_profile)
        eq_profile = EqProfile(
            profile_id=abs(hash(profile_id)) % (10 ** 9),
            freqs_hz=eq_curve.freqs_hz,
            gains_db=eq_curve.gains_db,
            preamp_db=float(eq_curve.preamp_db),
            name=label,
        )
        return eq_profile, eq_curve

    @staticmethod
    def _same_audio_config(left: EngineAudioConfig | None, right: EngineAudioConfig | None) -> bool:
        if left is None or right is None:
            return False
        return (
            left.capture_source_type == right.capture_source_type
            and left.capture_device_id == right.capture_device_id
            and left.output_device_id == right.output_device_id
            and left.sample_rate == right.sample_rate
            and left.channels == right.channels
        )

    def shutdown(self) -> None:
        if self._engine is None:
            return
        try:
            self._engine.stop()
            self._logger.info("audio runtime engine stopped")
        except Exception as exc:
            self._logger.warning("audio runtime shutdown failed: %s", exc)
        finally:
            self._engine = None
