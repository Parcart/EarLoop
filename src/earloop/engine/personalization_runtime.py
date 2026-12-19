from __future__ import annotations

import os
import json
import sys
import time
from datetime import datetime, timezone
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import numpy as np

from earloop.utils.logging_utils import setup_logger

from .types import PairData, PerceptualParams, PipelineConfig, SavedProfile, SessionSnapshot


RUNTIME_STRATEGY = "phase_aware_feedback"
CONTRACT_STRATEGY = "phase_mixed_contract_v6"
MODEL_FILE_NAME = "model_b_contract_controllable_mlp.npz"
CLI_FEEDBACK_ALIASES = {
    "none": "none",
    "more_bass": "not_enough_bass",
    "less_harsh": "too_harsh",
    "warmer": "too_thin",
}
MIN_STEPS_BEFORE_STABILITY_CHECK = 12
STABILITY_DIALOG_COOLDOWN_STEPS = 4


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _ensure_cli_import_paths() -> None:
    if getattr(sys, "frozen", False):
        return
    root = _project_root()
    cli_root = root / "research" / "earloop_personalization_cli"
    vendor = cli_root / "vendor"
    for path in (cli_root, vendor):
        if path.exists() and str(path) not in sys.path:
            sys.path.insert(0, str(path))


def _resource_model_path() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        frozen_path = Path(sys._MEIPASS) / "earloop" / "resources" / "models" / MODEL_FILE_NAME
        if frozen_path.exists():
            return frozen_path
    return Path(__file__).resolve().parents[1] / "resources" / "models" / MODEL_FILE_NAME


def _runtime_data_root() -> Path:
    root = os.getenv("EARLOOP_RUNTIME_ROOT")
    if root:
        return Path(root) / "personalization"
    return _project_root() / "runtime_data" / "desktop_personalization"


def _safe_float_list(value: Any, ndigits: int = 6) -> list[float]:
    return [round(float(x), ndigits) for x in np.asarray(value, dtype=float).reshape(-1)]


def _params_from_z(z_contract: np.ndarray) -> PerceptualParams:
    z = np.asarray(z_contract, dtype=float)
    return PerceptualParams(
        bass=round(float(np.clip((z[0] + z[1]) * 0.32, -1.0, 1.0)), 2),
        tilt=round(float(np.clip((z[6] + z[7] - z[0] - z[1]) * 0.18, -1.0, 1.0)), 2),
        presence=round(float(np.clip(z[4] * 0.42, -1.0, 1.0)), 2),
        air=round(float(np.clip(z[6] * 0.42, -1.0, 1.0)), 2),
        lowmid=round(float(np.clip((z[2] + z[3]) * 0.24, -1.0, 1.0)), 2),
        sparkle=round(float(np.clip(z[7] * 0.38, -1.0, 1.0)), 2),
    )


def _z_from_params(params: PerceptualParams) -> np.ndarray:
    z = np.asarray([
        params.bass / 0.64,
        params.bass / 0.64,
        params.lowmid / 0.48,
        params.lowmid / 0.48,
        params.presence / 0.42,
        params.presence / 0.42,
        params.air / 0.42,
        params.sparkle / 0.38,
    ], dtype=np.float64)
    current_tilt = float((z[6] + z[7] - z[0] - z[1]) * 0.18)
    tilt_adjustment = (float(params.tilt) - current_tilt) / 0.72
    z[0:2] -= tilt_adjustment
    z[6:8] += tilt_adjustment
    return np.clip(z, -2.0, 2.0)


@dataclass
class RuntimePair:
    z_a: np.ndarray
    z_b: np.ndarray
    curve_a: np.ndarray
    curve_b: np.ndarray
    direction: np.ndarray
    meta: dict[str, Any]
    source: str


class ResolvedPreview(dict[str, Any]):
    """Structured preview payload with backward-compatible tuple unpacking."""

    def __iter__(self):
        yield self.get("_tupleFrequencies", self.get("frequencies", []))
        yield self.get("_tupleEqDb", self.get("eqDb", []))
        yield float(self.get("preampDb", 0.0))


@dataclass
class PersonalizationSession:
    session_id: str
    base_profile: SavedProfile | None
    base_label: str
    pipeline_config: PipelineConfig
    iteration: int
    progress: int
    pair_version: int
    strategy: Any
    session_cfg: Any
    mapper: Any
    pair_generator: Any
    state: Any
    model: Any
    rng: np.random.Generator
    current_pair: RuntimePair | None = None
    ready_step: int | None = None
    feedback_count: int = 0
    recent_update_norms: list[float] = field(default_factory=list)
    pending_feedback_recovery: dict[str, Any] | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    iteration_snapshots: list[dict[str, Any]] = field(default_factory=list)
    completed_steps: int = 0
    is_stable: bool = False
    first_stability_detected_at_step: int | None = None
    last_stability_detected_at_step: int | None = None
    last_stability_prompted_at_step: int | None = None
    last_stability_decision: str | None = None
    next_stability_prompt_eligible_at_step: int = MIN_STEPS_BEFORE_STABILITY_CHECK
    stability_prompt_pending: bool = False
    stability_decisions: list[dict[str, Any]] = field(default_factory=list)
    last_vote_id: str | None = None
    last_vote_snapshot: SessionSnapshot | None = None
    last_continue_id: str | None = None
    finalized: bool = False
    completion_reason: str | None = None
    finalization_key: str | None = None
    finalized_result: dict[str, Any] | None = None


class DesktopPersonalizationRuntime:
    def __init__(self) -> None:
        self.logger = setup_logger("earloop.personalization-runtime")
        self.session: PersonalizationSession | None = None
        self.data_root = _runtime_data_root()
        self.data_root.mkdir(parents=True, exist_ok=True)
        _ensure_cli_import_paths()
        self._imports = self._load_cli_imports()
        self.mapper = self._make_mapper()
        self.mapper_version = str(getattr(self.mapper, "mapper_version", self.mapper.__class__.__name__))
        self.logger.info("personalization mapper loaded: %s", self.mapper_version)
        self._restore_session()

    @property
    def _session_state_path(self) -> Path:
        return self.data_root / "active-session.json"

    def _to_jsonable_value(self, value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        if isinstance(value, dict):
            return {str(key): self._to_jsonable_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._to_jsonable_value(item) for item in value]
        return value

    def _persist_session(self) -> None:
        session = self.session
        if session is None:
            return
        pair = session.current_pair
        payload = {
            "sessionId": session.session_id,
            "baseProfile": session.base_profile.to_dict() if session.base_profile else None,
            "baseLabel": session.base_label,
            "pipelineConfig": session.pipeline_config.to_dict(),
            "iteration": session.iteration,
            "progress": session.progress,
            "pairVersion": session.pair_version,
            "rngState": self._to_jsonable_value(session.rng.bit_generator.state),
            "state": {
                "zMean": self._to_jsonable_value(session.state.z_mean),
                "zStd": self._to_jsonable_value(session.state.z_std),
                "step": int(session.state.step),
                "history": self._to_jsonable_value(session.state.history),
            },
            "model": {
                "zPref": self._to_jsonable_value(session.model.z_pref),
                "featureWeight": self._to_jsonable_value(session.model.feature_weight),
                "history": self._to_jsonable_value(session.model.history),
            },
            "currentPair": None if pair is None else {
                "zA": self._to_jsonable_value(pair.z_a),
                "zB": self._to_jsonable_value(pair.z_b),
                "curveA": self._to_jsonable_value(pair.curve_a),
                "curveB": self._to_jsonable_value(pair.curve_b),
                "direction": self._to_jsonable_value(pair.direction),
                "meta": self._to_jsonable_value(pair.meta),
                "source": pair.source,
            },
            "readyStep": session.ready_step,
            "feedbackCount": session.feedback_count,
            "recentUpdateNorms": session.recent_update_norms,
            "pendingFeedbackRecovery": session.pending_feedback_recovery,
            "history": self._to_jsonable_value(session.history),
            "iterationSnapshots": self._to_jsonable_value(session.iteration_snapshots),
            "completedSteps": session.completed_steps,
            "isStable": session.is_stable,
            "firstStabilityDetectedAtStep": session.first_stability_detected_at_step,
            "lastStabilityDetectedAtStep": session.last_stability_detected_at_step,
            "lastStabilityPromptedAtStep": session.last_stability_prompted_at_step,
            "lastStabilityDecision": session.last_stability_decision,
            "nextStabilityPromptEligibleAtStep": session.next_stability_prompt_eligible_at_step,
            "stabilityPromptPending": session.stability_prompt_pending,
            "stabilityDecisions": session.stability_decisions,
            "lastVoteId": session.last_vote_id,
            "lastContinueId": session.last_continue_id,
            "finalized": session.finalized,
            "completionReason": session.completion_reason,
            "finalizationKey": session.finalization_key,
            "finalizedResult": session.finalized_result,
        }
        temp_path = self._session_state_path.with_suffix(".json.tmp")
        temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temp_path.replace(self._session_state_path)

    def _restore_session(self) -> None:
        path = self._session_state_path
        if not path.exists():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            strategy = self._imports["get_strategy"](RUNTIME_STRATEGY)
            session_cfg = self._imports["ContractSessionConfig"](
                strategy=strategy.contract_strategy,
                experiment_label=strategy.name,
                n_steps=24,
                seed=0,
                feedback_phase_aware=bool(strategy.phase_aware_feedback),
                min_ready_step=MIN_STEPS_BEFORE_STABILITY_CHECK,
            )
            rng = np.random.default_rng()
            if isinstance(payload.get("rngState"), dict):
                rng.bit_generator.state = payload["rngState"]
            pair_cfg = session_cfg.pair_config or self._imports["ContractPairConfig"](clip_value=session_cfg.clip_value)
            state = self._imports["init_preference_state"](dim=8, init_std=session_cfg.init_std)
            state_payload = payload["state"]
            state.z_mean = np.asarray(state_payload["zMean"], dtype=np.float64)
            state.z_std = np.asarray(state_payload["zStd"], dtype=np.float64)
            state.step = int(state_payload.get("step", 0))
            state.history = list(state_payload.get("history", []))
            model_payload = payload["model"]
            model = self._imports["LogisticDistancePreferenceModel"](
                dim=8,
                lr=session_cfg.model_lr,
                temperature=session_cfg.model_temperature,
                l2=session_cfg.model_l2,
                clip_value=session_cfg.clip_value,
                z_pref=np.asarray(model_payload["zPref"], dtype=np.float64),
                feature_weight=np.asarray(model_payload["featureWeight"], dtype=np.float64),
                history=list(model_payload.get("history", [])),
            )
            pair_payload = payload.get("currentPair")
            pair = None if not pair_payload else RuntimePair(
                z_a=np.asarray(pair_payload["zA"], dtype=np.float64),
                z_b=np.asarray(pair_payload["zB"], dtype=np.float64),
                curve_a=np.asarray(pair_payload["curveA"], dtype=np.float64),
                curve_b=np.asarray(pair_payload["curveB"], dtype=np.float64),
                direction=np.asarray(pair_payload["direction"], dtype=np.float64),
                meta=dict(pair_payload.get("meta", {})),
                source=str(pair_payload.get("source", "semantic")),
            )
            self.session = PersonalizationSession(
                session_id=str(payload["sessionId"]),
                base_profile=SavedProfile.from_dict(payload["baseProfile"]) if payload.get("baseProfile") else None,
                base_label=str(payload.get("baseLabel", "С нуля")),
                pipeline_config=PipelineConfig.from_dict(payload["pipelineConfig"]),
                iteration=int(payload.get("iteration", 0)),
                progress=int(payload.get("progress", 0)),
                pair_version=int(payload.get("pairVersion", 0)),
                strategy=strategy,
                session_cfg=session_cfg,
                mapper=self.mapper,
                pair_generator=self._imports["ContractPairGenerator"](config=pair_cfg, mapper=self.mapper, rng=rng),
                state=state,
                model=model,
                rng=rng,
                current_pair=pair,
                ready_step=payload.get("readyStep"),
                feedback_count=int(payload.get("feedbackCount", 0)),
                recent_update_norms=[float(value) for value in payload.get("recentUpdateNorms", [])],
                pending_feedback_recovery=payload.get("pendingFeedbackRecovery"),
                history=list(payload.get("history", [])),
                iteration_snapshots=list(payload.get("iterationSnapshots", [])),
                completed_steps=int(payload.get("completedSteps", 0)),
                is_stable=bool(payload.get("isStable", False)),
                first_stability_detected_at_step=payload.get("firstStabilityDetectedAtStep"),
                last_stability_detected_at_step=payload.get("lastStabilityDetectedAtStep"),
                last_stability_prompted_at_step=payload.get("lastStabilityPromptedAtStep"),
                last_stability_decision=payload.get("lastStabilityDecision"),
                next_stability_prompt_eligible_at_step=int(payload.get("nextStabilityPromptEligibleAtStep", MIN_STEPS_BEFORE_STABILITY_CHECK)),
                stability_prompt_pending=bool(payload.get("stabilityPromptPending", False)),
                stability_decisions=list(payload.get("stabilityDecisions", [])),
                last_vote_id=payload.get("lastVoteId"),
                last_continue_id=payload.get("lastContinueId"),
                finalized=bool(payload.get("finalized", False)),
                completion_reason=payload.get("completionReason"),
                finalization_key=payload.get("finalizationKey"),
                finalized_result=payload.get("finalizedResult"),
            )
            if not self.session.finalized:
                # Migrate active sessions saved by the former 8-step policy without
                # touching optimizer state, vote history, or a prior Continue decision.
                self.session.next_stability_prompt_eligible_at_step = max(
                    MIN_STEPS_BEFORE_STABILITY_CHECK,
                    self.session.next_stability_prompt_eligible_at_step,
                )
                if self.session.completed_steps < MIN_STEPS_BEFORE_STABILITY_CHECK:
                    self.session.stability_prompt_pending = False
                    self.session.is_stable = False
                self._persist_session()
            self.logger.info("personalization session restored: sessionId=%s completedSteps=%s", self.session.session_id, self.session.completed_steps)
        except Exception:
            self.logger.exception("failed to restore personalization session; ignoring persisted snapshot")
            self.session = None

    def _clear_persisted_session(self) -> None:
        self._session_state_path.unlink(missing_ok=True)

    def _load_cli_imports(self) -> dict[str, Any]:
        from earloop_cli.config import MapperConfig
        from earloop_cli.mapper_runtime import make_mapper
        from earloop_cli.profile_manager import ProfileManager, SavedEqProfile
        from earloop_cli.strategy import get_strategy
        from personalization.contract_feedback import apply_feedback_to_model, apply_feedback_to_state
        from personalization.contract_mapper import FREQS_23_DEFAULT
        from personalization.contract_metrics import mapped_curve_metrics, mapped_pair_metrics
        from personalization.contract_pair_generator import ContractPairConfig, ContractPairGenerator
        from personalization.contract_session import ContractSessionConfig, _feedback_phase_params, _select_pair_source, is_soft_stop_candidate
        from personalization.preference_model import LogisticDistancePreferenceModel
        from personalization.preference_update import update_state_from_choice
        from personalization.state import init_preference_state

        return {
            "MapperConfig": MapperConfig,
            "make_mapper": make_mapper,
            "ProfileManager": ProfileManager,
            "SavedEqProfile": SavedEqProfile,
            "get_strategy": get_strategy,
            "apply_feedback_to_model": apply_feedback_to_model,
            "apply_feedback_to_state": apply_feedback_to_state,
            "FREQS_23_DEFAULT": FREQS_23_DEFAULT,
            "mapped_curve_metrics": mapped_curve_metrics,
            "mapped_pair_metrics": mapped_pair_metrics,
            "ContractPairConfig": ContractPairConfig,
            "ContractPairGenerator": ContractPairGenerator,
            "ContractSessionConfig": ContractSessionConfig,
            "_feedback_phase_params": _feedback_phase_params,
            "_select_pair_source": _select_pair_source,
            "is_soft_stop_candidate": is_soft_stop_candidate,
            "LogisticDistancePreferenceModel": LogisticDistancePreferenceModel,
            "update_state_from_choice": update_state_from_choice,
            "init_preference_state": init_preference_state,
        }

    def _make_mapper(self) -> Any:
        mapper_config = self._imports["MapperConfig"](
            mode="auto",
            model_path=str(_resource_model_path()),
            device="cpu",
            allow_interpretable_fallback=False,
        )
        cfg = SimpleNamespace(mapper=mapper_config, max_abs_db=12.0)
        return self._imports["make_mapper"](cfg)

    def mapper_status(self) -> dict[str, Any]:
        path = _resource_model_path()
        return {
            "mapperVersion": self.mapper_version,
            "modelPath": str(path),
            "modelExists": path.exists(),
        }

    def map_profile_params(self, params: PerceptualParams) -> dict[str, Any]:
        z_contract = _z_from_params(params)
        return self.map_profile_z_contract(z_contract)

    def map_profile_z_contract(self, z_contract: Any) -> dict[str, Any]:
        z_contract = np.clip(np.asarray(z_contract, dtype=np.float64).reshape(-1), -2.0, 2.0)
        if z_contract.size != 8:
            raise ValueError("zContract must contain exactly 8 values")
        params = _params_from_z(z_contract)
        curve = np.asarray(self.mapper.map_one(z_contract), dtype=np.float64)
        frequencies = np.asarray(self._imports["FREQS_23_DEFAULT"], dtype=np.float64)
        return {
            "params": params.to_dict(),
            "zContract": _safe_float_list(z_contract),
            "frequencies": _safe_float_list(frequencies),
            "eqDb": _safe_float_list(curve),
            "preampDb": round(-max(0.0, float(np.max(curve))), 2),
            "mapperVersion": self.mapper_version,
            "curveSource": "production_mlp_23_band",
        }

    def _current_iteration_snapshot(self, session: PersonalizationSession) -> dict[str, Any]:
        if session.current_pair is None:
            session.current_pair = self._make_pair(session, step=max(1, session.state.step + 1))
        return self._build_iteration_snapshot(
            session,
            iteration=session.completed_steps + 1,
            pair_version=session.pair_version,
            base_z=session.state.z_mean,
            pair=session.current_pair,
            selected_target=None,
            current=True,
        )

    def _candidate_snapshot(self, session: PersonalizationSession, target: str, z: np.ndarray, curve: np.ndarray) -> dict[str, Any]:
        return {
            "target": target,
            "params": _params_from_z(z).to_dict(),
            "frequencies": _safe_float_list(self._imports["FREQS_23_DEFAULT"]),
            "eqDb": _safe_float_list(curve),
            "zContract": _safe_float_list(z),
            "score": round(float(session.model.utility(z)), 4) if target != "base" else None,
            "label": "Опорный вариант" if target == "base" else f"Вариант {target}",
        }

    def _build_iteration_snapshot(self, session: PersonalizationSession, *, iteration: int, pair_version: int, base_z: np.ndarray, pair: RuntimePair, selected_target: str | None, current: bool = False) -> dict[str, Any]:
        base_curve = np.asarray(session.mapper.map_one(base_z), dtype=np.float64)
        return {
            "sessionId": session.session_id,
            "iteration": int(iteration),
            "pairVersion": int(pair_version),
            "base": self._candidate_snapshot(session, "base", np.asarray(base_z, dtype=np.float64), base_curve),
            "A": self._candidate_snapshot(session, "A", pair.z_a, pair.curve_a),
            "B": self._candidate_snapshot(session, "B", pair.z_b, pair.curve_b),
            "selectedTarget": selected_target if selected_target in {"A", "B"} else None,
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "isCurrent": bool(current),
        }

    def _resolve_iteration_snapshot(self, session: PersonalizationSession, *, iteration: int | None, pair_version: int | None) -> dict[str, Any]:
        snapshots = [*session.iteration_snapshots, self._current_iteration_snapshot(session)]
        if iteration is None:
            return snapshots[-1]
        match = next((item for item in snapshots if int(item.get("iteration", -1)) == int(iteration)), None)
        if match is None:
            raise ValueError(f"Unknown session iteration: {iteration}")
        if pair_version is not None and int(match.get("pairVersion", -1)) != int(pair_version):
            raise ValueError("Session iteration pairVersion does not match")
        return match

    def resolve_preview_curve(self, *, session_id: str, target: str, iteration: int | None = None, pair_version: int | None = None) -> dict[str, Any]:
        session = self.session
        if session is None or session.session_id != session_id:
            raise RuntimeError("Personalization runtime session is unavailable for preview")
        if target not in {"base", "A", "B"}:
            raise ValueError(f"Invalid preview target: {target}")
        available_snapshots = [*session.iteration_snapshots, self._current_iteration_snapshot(session)]
        self.logger.info(
            "resolve_session_preview_target identity: sessionId=%s requestedIteration=%s requestedPairVersion=%s target=%s availablePairs=%s",
            session_id,
            iteration,
            pair_version,
            target,
            [
                {
                    "iteration": int(item["iteration"]),
                    "pairVersion": int(item["pairVersion"]),
                    "isCurrent": bool(item.get("isCurrent", False)),
                }
                for item in available_snapshots
            ],
        )
        snapshot = self._resolve_iteration_snapshot(session, iteration=iteration, pair_version=pair_version)
        candidate = snapshot[target]
        result = ResolvedPreview({**candidate, "iteration": snapshot["iteration"], "pairVersion": snapshot["pairVersion"], "curveSource": "session_history_23_band" if iteration is not None else "session_current_23_band"})
        if iteration is None:
            pair = session.current_pair
            raw_curve = pair.curve_a if target == "A" and pair is not None else pair.curve_b if target == "B" and pair is not None else session.mapper.map_one(session.state.z_mean)
            result["_tupleFrequencies"] = np.asarray(self._imports["FREQS_23_DEFAULT"], dtype=np.float64)
            result["_tupleEqDb"] = np.asarray(raw_curve, dtype=np.float64)
        return result

    def _new_session(self, payload: dict[str, Any], *, status: str) -> PersonalizationSession:
        profiles = [
            SavedProfile.from_dict(item)
            for item in payload.get("profiles", [])
            if isinstance(item, dict)
        ]
        base_profile_id = str(payload["sessionBaseProfileId"])
        base_profile = next((profile for profile in profiles if profile.profile_id == base_profile_id), None)
        pipeline_config = (
            PipelineConfig.from_dict(payload["pipelineConfig"])
            if payload.get("pipelineConfig")
            else (base_profile.pipeline_config if base_profile is not None else self.default_pipeline_config())
        )
        base_label = str(payload.get("sessionBaseLabel") or (base_profile.name if base_profile is not None else "С нуля"))
        iteration = int(payload.get("iteration", 0))
        progress = int(payload.get("progress", 0))
        pair_version = int(payload.get("pairVersion", 0))

        strategy = self._imports["get_strategy"](RUNTIME_STRATEGY)
        session_cfg = self._imports["ContractSessionConfig"](
            strategy=strategy.contract_strategy,
            experiment_label=strategy.name,
            n_steps=24,
            seed=int(time.time()) % 999999,
            feedback_phase_aware=bool(strategy.phase_aware_feedback),
            min_ready_step=MIN_STEPS_BEFORE_STABILITY_CHECK,
        )
        rng = np.random.default_rng(session_cfg.seed)
        pair_cfg = session_cfg.pair_config or self._imports["ContractPairConfig"](clip_value=session_cfg.clip_value)
        pair_generator = self._imports["ContractPairGenerator"](config=pair_cfg, mapper=self.mapper, rng=rng)
        state = self._imports["init_preference_state"](dim=8, init_std=session_cfg.init_std)
        model = self._imports["LogisticDistancePreferenceModel"](
            dim=8,
            lr=session_cfg.model_lr,
            temperature=session_cfg.model_temperature,
            l2=session_cfg.model_l2,
            clip_value=session_cfg.clip_value,
        )
        session = PersonalizationSession(
            session_id=str(uuid4()),
            base_profile=base_profile,
            base_label=base_label,
            pipeline_config=pipeline_config,
            iteration=iteration,
            progress=progress,
            pair_version=pair_version,
            strategy=strategy,
            session_cfg=session_cfg,
            mapper=self.mapper,
            pair_generator=pair_generator,
            state=state,
            model=model,
            rng=rng,
        )
        session.current_pair = self._make_pair(session, step=1)
        self.session = session
        return session

    def default_pipeline_config(self) -> PipelineConfig:
        return PipelineConfig(
            model_id="logistic-distance-preference-v6",
            eq_id="23-band-eq-v6",
            mapper_id="numpy-model-b-contract-controllable-mlp",
            generator_id="contract-pair-generator-v6",
            strategy_id=RUNTIME_STRATEGY,
        )

    def pipeline_catalog(self) -> dict[str, list[dict[str, str]]]:
        return {
            "models": [{"id": "logistic-distance-preference-v6", "label": "Logistic Distance Preference v6"}],
            "eqs": [{"id": "23-band-eq-v6", "label": "23-band EQ"}],
            "mappers": [{"id": "numpy-model-b-contract-controllable-mlp", "label": "Contract 8D -> 23-band mapper"}],
            "generators": [{"id": "contract-pair-generator-v6", "label": "Contract Pair Generator v6"}],
            "strategies": [{"id": RUNTIME_STRATEGY, "label": "Phase-aware feedback"}],
        }

    def startup_steps(self) -> list[str]:
        return [
            "Инициализация аудиомоста",
            "Загрузка mapper-модели",
            "Запуск real personalization runtime",
            "Генерация A/B-пары",
        ]

    def _make_pair(self, session: PersonalizationSession, *, step: int) -> RuntimePair:
        pair_source = self._imports["_select_pair_source"](
            step=step,
            cfg=session.session_cfg,
            ready_step=session.ready_step,
            distances_z=[],
            distances_db_rms=[],
            rng=session.rng,
        )
        if session.pending_feedback_recovery is not None:
            pair_source = "feedback_recovery"

        if pair_source == "feedback_recovery":
            z_a, z_b, direction, pair_meta = session.pair_generator.feedback_recovery(
                state=session.state,
                feedback_label=str(session.pending_feedback_recovery.get("feedback_label")),
                strength=float(session.pending_feedback_recovery.get("feedback_strength", 1.0)),
            )
            session.pending_feedback_recovery = None
        elif pair_source == "direct":
            z_a, z_b, direction, pair_meta = session.pair_generator.direct_refinement(
                state=session.state,
                model=session.model,
                mode=session.session_cfg.direct_mode,
            )
        elif pair_source == "candidate_pool":
            z_a, z_b, direction, pair_meta = session.pair_generator.candidate_pool(session.state)
        elif pair_source == "axis":
            z_a, z_b, direction, pair_meta = session.pair_generator.axis_refinement(session.state)
        else:
            z_a, z_b, direction, pair_meta = session.pair_generator.semantic_active(session.state)
            pair_source = "semantic"

        curves = session.mapper.map_batch(np.stack([z_a, z_b], axis=0))
        meta = dict(pair_meta)
        meta["strategy"] = session.strategy.name
        meta["step"] = int(step)
        meta["ready_active"] = session.ready_step is not None
        meta["ready_step"] = session.ready_step
        return RuntimePair(
            z_a=np.asarray(z_a, dtype=np.float64),
            z_b=np.asarray(z_b, dtype=np.float64),
            curve_a=np.asarray(curves[0], dtype=np.float64),
            curve_b=np.asarray(curves[1], dtype=np.float64),
            direction=np.asarray(direction, dtype=np.float64),
            meta=meta,
            source=str(pair_source),
        )

    def _pair_data(self, pair: RuntimePair, key: str, session: PersonalizationSession) -> PairData:
        z = pair.z_a if key == "A" else pair.z_b
        curve = pair.curve_a if key == "A" else pair.curve_b
        score = float(session.model.utility(z))
        freqs = _safe_float_list(self._imports["FREQS_23_DEFAULT"])
        return PairData(
            pair_id=key,
            params=_params_from_z(z),
            score=round(score, 4),
            frequencies=freqs,
            eq_db=_safe_float_list(curve),
            z_contract=_safe_float_list(z),
            debug={
                "pairSource": pair.source,
                "sourceGroup": pair.meta.get("source_group"),
                "contractMode": pair.meta.get("contract_mode"),
                "safetyOk": bool(pair.meta.get("safety_ok", True)),
                "safetyShrink": float(pair.meta.get("safety_shrink", 1.0)),
            },
        )

    def _is_soft_stop_candidate(self, session: PersonalizationSession, update_norm: float) -> bool:
        return bool(self._imports["is_soft_stop_candidate"](
            step=session.completed_steps,
            cfg=session.session_cfg,
            state=session.state,
            update_norm=update_norm,
            recent_update_norms=session.recent_update_norms,
        ))

    def _snapshot(self, session: PersonalizationSession, *, status: str, selected_target: str = "base", feedback: str = "none", ready_marker_set: bool = False) -> SessionSnapshot:
        if session.current_pair is None:
            session.current_pair = self._make_pair(session, step=max(1, session.state.step + 1))
        pair = session.current_pair
        base_frequencies = [
            float(value)
            for value in np.asarray(self._imports["FREQS_23_DEFAULT"], dtype=np.float64).reshape(-1)
        ]
        base_curve = [
            float(value)
            for value in np.asarray(session.mapper.map_one(session.state.z_mean), dtype=np.float64).reshape(-1)
        ]
        return SessionSnapshot(
            session_id=session.session_id,
            status=status,
            session_base_profile=session.base_profile,
            session_base_params=_params_from_z(session.state.z_mean),
            session_base_label=session.base_label,
            session_pipeline_config=session.pipeline_config,
            iteration=session.iteration,
            progress=session.progress,
            pair_version=session.pair_version,
            last_feedback=feedback,
            last_selected_target=selected_target,
            pair_a=self._pair_data(pair, "A", session),
            pair_b=self._pair_data(pair, "B", session),
            session_base_frequencies=base_frequencies,
            session_base_eq_db=base_curve,
            soft_stop_triggered=session.ready_step is not None,
            ready_marker_set=ready_marker_set,
            ready_step=session.ready_step,
            feedback_count=session.feedback_count,
            steps_count=int(session.state.step),
            completed_steps=session.completed_steps,
            is_stable=session.is_stable,
            stability_reason="stop-marker" if session.is_stable else None,
            stability_prompt_pending=session.stability_prompt_pending,
            first_stability_detected_at_step=session.first_stability_detected_at_step,
            last_stability_detected_at_step=session.last_stability_detected_at_step,
            last_stability_prompted_at_step=session.last_stability_prompted_at_step,
            last_stability_decision=session.last_stability_decision,
            next_stability_prompt_eligible_at_step=session.next_stability_prompt_eligible_at_step,
            finalized=session.finalized,
            completion_reason=session.completion_reason,
            mapper_version=self.mapper_version,
            strategy=session.strategy.name,
            pair_source=pair.source,
            iteration_history=[*self._to_jsonable_value(session.iteration_snapshots), self._current_iteration_snapshot(session)],
            debug={
                "contractStrategy": session.strategy.contract_strategy,
                "zMean": _safe_float_list(session.state.z_mean),
                "zStd": _safe_float_list(session.state.z_std),
                "zModel": _safe_float_list(session.model.z_pref),
                "pairMeta": self._jsonable(pair.meta),
                "mapper": self.mapper_status(),
            },
        )

    def _jsonable(self, payload: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in payload.items():
            if isinstance(value, np.ndarray):
                out[key] = _safe_float_list(value)
            elif isinstance(value, (np.floating, np.integer)):
                out[key] = value.item()
            else:
                out[key] = value
        return out

    def create_session(self, payload: dict[str, Any]) -> SessionSnapshot:
        if payload.get("resumeExisting") and self.session is not None:
            return self._snapshot(self.session, status="finalized" if self.session.finalized else "started")
        self._clear_persisted_session()
        session = self._new_session(payload, status="created")
        return self._snapshot(session, status="created")

    def start_session(self, payload: dict[str, Any]) -> SessionSnapshot:
        session = self._new_session(payload, status="started")
        snapshot = self._snapshot(session, status="started")
        self._persist_session()
        return snapshot

    def generate_next_pair(self, payload: dict[str, Any]) -> SessionSnapshot:
        session = self.session
        if session is None:
            session = self._new_session(payload, status="started")

        vote_id = str(payload.get("voteId") or "")
        if vote_id and vote_id == session.last_vote_id:
            self.logger.info("duplicate session vote ignored: sessionId=%s completedSteps=%s", session.session_id, session.completed_steps)
            return session.last_vote_snapshot or self._snapshot(session, status="started")
        if session.finalized:
            raise RuntimeError("Personalization session is already finalized")
        if session.stability_prompt_pending:
            raise RuntimeError("Resolve the pending stability prompt before submitting another vote")

        selected_target = str(payload.get("selectedTarget", "base"))
        feedback_raw = str(payload.get("feedback", "none"))
        feedback_label = CLI_FEEDBACK_ALIASES.get(feedback_raw, feedback_raw)
        previous_pair = session.current_pair
        state_before = session.state.copy()
        observed_action = "choice" if selected_target in {"A", "B"} else "feedback" if feedback_label != "none" else "skip"
        model_record: dict[str, Any] = {"loss_before": np.nan, "loss_after": np.nan}
        feedback_record: dict[str, Any] = {"model_delta_norm": 0.0}

        if observed_action == "choice":
            if previous_pair is None:
                raise RuntimeError("No active A/B pair to update from")
            choice = selected_target
            completed_snapshot = self._build_iteration_snapshot(
                session,
                iteration=session.completed_steps + 1,
                pair_version=session.pair_version,
                base_z=state_before.z_mean,
                pair=previous_pair,
                selected_target=choice,
            )
            model_record = session.model.update(previous_pair.z_a, previous_pair.z_b, choice)
            lr = session.session_cfg.semantic_lr if session.ready_step is None else session.session_cfg.semantic_lr * 0.70
            session.state = self._imports["update_state_from_choice"](
                state=session.state,
                z_a=previous_pair.z_a,
                z_b=previous_pair.z_b,
                choice=choice,
                lr=lr,
                std_decay=session.session_cfg.std_decay,
                min_std=session.session_cfg.min_std,
                clip_value=session.session_cfg.clip_value,
                pair_meta=previous_pair.meta,
            )
            session.completed_steps += 1
            session.iteration_snapshots.append(completed_snapshot)
            session.iteration_snapshots = session.iteration_snapshots[-128:]
        elif observed_action == "feedback":
            session.feedback_count += 1
            strength_mult, std_decay, model_mult, feedback_phase = self._imports["_feedback_phase_params"](
                session.session_cfg,
                step=max(1, int(session.state.step) + 1),
                ready_active=session.ready_step is not None,
            )
            effective_strength = float(strength_mult)
            effective_model_lr = float(session.session_cfg.feedback_model_lr) * float(model_mult)
            session.state = self._imports["apply_feedback_to_state"](
                state=session.state,
                label=feedback_label,
                strength=effective_strength,
                clip_value=session.session_cfg.clip_value,
                std_decay=std_decay,
                min_std=session.session_cfg.min_std,
            )
            session.state.step += 1
            feedback_record = self._imports["apply_feedback_to_model"](
                model=session.model,
                state_before=state_before,
                state_after=session.state,
                feedback_model_lr=effective_model_lr,
            )
            session.pending_feedback_recovery = {
                "feedback_label": feedback_label,
                "feedback_strength": effective_strength,
            }
        else:
            session.state.step += 1

        update_norm = float(np.linalg.norm(session.state.z_mean - state_before.z_mean))
        session.recent_update_norms.append(update_norm)
        ready_marker_set = False
        session.is_stable = False
        if observed_action == "choice" and session.completed_steps >= MIN_STEPS_BEFORE_STABILITY_CHECK:
            session.is_stable = self._is_soft_stop_candidate(session, update_norm)
            self.logger.info(
                "session stability check: sessionId=%s completedSteps=%s isStable=%s",
                session.session_id,
                session.completed_steps,
                session.is_stable,
            )
            if session.is_stable:
                if session.ready_step is None:
                    session.ready_step = session.completed_steps
                    session.first_stability_detected_at_step = session.completed_steps
                session.last_stability_detected_at_step = session.completed_steps
                if session.completed_steps >= session.next_stability_prompt_eligible_at_step:
                    ready_marker_set = True
                    session.stability_prompt_pending = True
                    session.last_stability_prompted_at_step = session.completed_steps
                    self.logger.info(
                        "session stability reached: sessionId=%s completedSteps=%s isStable=true",
                        session.session_id,
                        session.completed_steps,
                    )
                    self.logger.info(
                        "session stability prompt shown: sessionId=%s completedSteps=%s isStable=true",
                        session.session_id,
                        session.completed_steps,
                    )

        session.iteration = int(payload.get("iteration", session.iteration)) + 1
        session.progress = min(100, int(payload.get("progress", session.progress)) + 5)
        session.pair_version = int(payload.get("pairVersion", session.pair_version)) + 1
        session.current_pair = self._make_pair(session, step=max(1, int(session.state.step) + 1))
        session.history.append({
            "iteration": session.iteration,
            "selectedTarget": selected_target,
            "feedback": feedback_raw,
            "feedbackLabelRuntime": feedback_label,
            "observedAction": observed_action,
            "pairSource": session.current_pair.source,
            "updateNorm": update_norm,
            "readyMarkerSet": ready_marker_set,
            "readyStep": session.ready_step,
            "lossBefore": float(model_record.get("loss_before", np.nan)),
            "lossAfter": float(model_record.get("loss_after", np.nan)),
            "feedbackModelDeltaNorm": float(feedback_record.get("model_delta_norm", 0.0)),
        })
        session.history = session.history[-128:]
        snapshot = self._snapshot(
            session,
            status="started",
            selected_target=selected_target,
            feedback=feedback_raw,
            ready_marker_set=ready_marker_set,
        )

        session.last_vote_id = vote_id or None
        session.last_vote_snapshot = snapshot
        self._persist_session()
        return snapshot

    def continue_session(self, *, decision_id: str) -> SessionSnapshot:
        session = self.session
        if session is None:
            raise RuntimeError("No active personalization session")
        if decision_id and decision_id == session.last_continue_id:
            return self._snapshot(session, status="started")
        if session.finalized:
            raise RuntimeError("Personalization session is already finalized")
        if session.stability_prompt_pending:
            session.stability_prompt_pending = False
            session.last_stability_decision = "continue"
            session.next_stability_prompt_eligible_at_step = session.completed_steps + STABILITY_DIALOG_COOLDOWN_STEPS
            session.stability_decisions.append({
                "detectedAtStep": session.last_stability_detected_at_step,
                "decision": "continue",
                "decidedAt": datetime.now(timezone.utc).isoformat(),
            })
            self.logger.info(
                "session stability continue selected: sessionId=%s completedSteps=%s decision=continue",
                session.session_id,
                session.completed_steps,
            )
        session.last_continue_id = decision_id or session.last_continue_id
        snapshot = self._snapshot(session, status="started")
        self._persist_session()
        return snapshot

    def save_profile_from_session(self, *, name: str, final_choice: str, completion_reason: str = "manual", finalization_key: str = "", selection_source: str = "current", source_iteration: int | None = None, source_pair_version: int | None = None, source_target: str | None = None, preamp_db: float | None = None, preamp_auto_locked: bool = False) -> dict[str, Any]:
        session = self.session
        if session is None:
            raise RuntimeError("No active personalization session to save")
        if session.finalized_result is not None:
            if finalization_key and finalization_key == session.finalization_key:
                return session.finalized_result
            raise RuntimeError("Personalization session is already finalized")
        if preamp_db is None:
            raise ValueError("preampDb must be calculated from the fitted SOS response before session save")
        if completion_reason == "stable-profile":
            self.logger.info(
                "session stability finish selected: sessionId=%s completedSteps=%s decision=finish",
                session.session_id,
                session.completed_steps,
            )
        resolved_source_target = source_target or final_choice
        if selection_source == "history":
            if source_iteration is None or resolved_source_target not in {"base", "A", "B"}:
                raise ValueError("Historical finalization requires a valid iteration and target")
            historical = next((item for item in session.iteration_snapshots if int(item.get("iteration", -1)) == int(source_iteration)), None)
            if historical is None:
                raise ValueError(f"Unknown completed session iteration: {source_iteration}")
            if source_pair_version is not None and int(historical.get("pairVersion", -1)) != int(source_pair_version):
                raise ValueError("Historical finalization pairVersion does not match")
            candidate = historical[resolved_source_target]
            z_contract = np.asarray(candidate["zContract"], dtype=np.float64)
            curve = np.asarray(candidate["eqDb"], dtype=np.float64)
            source = f"history_{source_iteration}_{resolved_source_target}"
        elif session.current_pair is not None and final_choice == "A":
            z_contract = session.current_pair.z_a
            curve = session.current_pair.curve_a
            source = "current_pair_A"
        elif session.current_pair is not None and final_choice == "B":
            z_contract = session.current_pair.z_b
            curve = session.current_pair.curve_b
            source = "current_pair_B"
        else:
            z_contract = session.state.z_mean
            curve = session.mapper.map_one(session.state.z_mean)
            source = "current_state_best"

        profile = self._imports["SavedEqProfile"].create(
            name=name,
            strategy=session.strategy.name,
            mapper_version=self.mapper_version,
            z_contract=z_contract,
            eq23_db=curve,
            freqs_23=self._imports["FREQS_23_DEFAULT"],
            preamp_db=float(preamp_db),
            preamp_auto_locked=bool(preamp_auto_locked),
            session_id=session.session_id,
            steps_count=int(session.state.step),
            feedback_count=int(session.feedback_count),
            soft_stop_triggered=session.ready_step is not None,
            user_finished_after_soft_stop=session.ready_step is not None,
            profile_source=source,
            source_step=int(session.state.step),
            source_choice=final_choice if final_choice in {"A", "B"} else None,
            final_state_z_contract=session.state.z_mean,
            final_state_eq23_db=session.mapper.map_one(session.state.z_mean),
            saved_at_step=int(session.state.step),
            created_from="personalization-session",
            completion_reason=completion_reason,
            completed_steps=session.completed_steps,
            session_history=self._to_jsonable_value(session.history),
            iteration_snapshots=self._to_jsonable_value(session.iteration_snapshots),
            selection_source=selection_source,
            source_iteration=source_iteration,
            source_target=resolved_source_target,
            source_session_id=session.session_id,
        )
        manager = self._imports["ProfileManager"](self.data_root)
        path = manager.save(profile)
        saved_profile = SavedProfile(
            profile_id=profile.profile_id,
            name=profile.name,
            params=_params_from_z(np.asarray(profile.z_contract, dtype=np.float64)),
            pipeline_config=session.pipeline_config,
            frequencies=_safe_float_list(profile.freqs_23),
            eq_db=_safe_float_list(profile.eq23_db),
            preamp_db=float(profile.preamp_db),
            preamp_auto_locked=bool(profile.preamp_auto_locked),
            metadata={
                "createdFrom": "personalization-session",
                "completionReason": completion_reason,
                "completedSteps": session.completed_steps,
                "sessionId": session.session_id,
                "selectionSource": selection_source,
                "sourceIteration": source_iteration,
                "sourceTarget": resolved_source_target,
                "sourceSessionId": session.session_id,
            },
        )
        payload = saved_profile.to_dict()
        payload.update({
            "sessionId": profile.session_id,
            "strategy": profile.strategy,
            "mapperVersion": profile.mapper_version,
            "zContract": profile.z_contract,
            "frequencies": profile.freqs_23,
            "eqDb": profile.eq23_db,
            "stepsCount": profile.steps_count,
            "completedSteps": session.completed_steps,
            "createdFrom": "personalization-session",
            "completionReason": completion_reason,
            "selectionSource": selection_source,
            "sourceIteration": source_iteration,
            "sourceTarget": resolved_source_target,
            "sourceSessionId": session.session_id,
            "feedbackCount": profile.feedback_count,
            "softStop": profile.soft_stop_triggered,
            "timestamp": profile.created_at,
            "profilePath": str(path),
        })
        result = {
            "profileId": profile.profile_id,
            "savedProfile": payload,
            "profilePath": str(path),
        }
        session.finalized = True
        session.completion_reason = completion_reason
        session.stability_prompt_pending = False
        session.last_stability_decision = "finish" if completion_reason == "stable-profile" else session.last_stability_decision
        session.finalization_key = finalization_key or None
        session.finalized_result = result
        self._persist_session()
        self.logger.info(
            "session finalized: sessionId=%s completedSteps=%s decision=%s completionReason=%s",
            session.session_id,
            session.completed_steps,
            session.last_stability_decision,
            completion_reason,
        )
        return result
