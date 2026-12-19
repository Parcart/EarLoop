from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from earloop.engine.personalization_runtime import DesktopPersonalizationRuntime
from earloop.engine.handlers import EngineCommandRouter


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "research" / "earloop_personalization_cli" / "vendor"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from personalization.contract_session import ContractSessionConfig, is_soft_stop_candidate
from personalization.state import init_preference_state

def test_shared_cli_stop_marker_respects_minimum_step() -> None:
    cfg = ContractSessionConfig(min_ready_step=12)
    state = init_preference_state(dim=8, init_std=0.1)

    assert not is_soft_stop_candidate(
        step=11,
        cfg=cfg,
        state=state,
        update_norm=0.0,
        recent_update_norms=[0.0] * 4,
    )
    assert is_soft_stop_candidate(
        step=12,
        cfg=cfg,
        state=state,
        update_norm=0.0,
        recent_update_norms=[0.0] * 4,
    )


def _vote(runtime: DesktopPersonalizationRuntime, snapshot, step: int):
    return runtime.generate_next_pair({
        "sessionBaseProfileId": "__default__",
        "iteration": snapshot.iteration,
        "progress": snapshot.progress,
        "pairVersion": snapshot.pair_version,
        "selectedTarget": "A",
        "feedback": "none",
        "voteId": f"vote-{step}",
    })


def test_current_pair_identity_comes_from_iteration_history(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("EARLOOP_RUNTIME_ROOT", str(tmp_path))
    runtime = DesktopPersonalizationRuntime()

    first = runtime.start_session({
        "sessionBaseProfileId": "__default__",
        "iteration": 0,
        "pairVersion": 0,
    })
    first_pair = first.iteration_history[-1]
    assert first.iteration == 0
    assert (first_pair["iteration"], first_pair["pairVersion"]) == (1, 0)
    assert runtime.resolve_preview_curve(
        session_id=first.session_id,
        iteration=first_pair["iteration"],
        pair_version=first_pair["pairVersion"],
        target="A",
    )["eqDb"] == first_pair["A"]["eqDb"]

    domain_client = Mock()

    def domain_request(command, payload):
        if command == "get_engine_config":
            return {
                "audio": {
                    "captureSourceType": "render_loopback",
                    "inputDeviceId": "capture",
                    "outputDeviceId": "output",
                    "sampleRate": "48000",
                    "channels": "2",
                },
                "defaults": {"activeProfileId": "none"},
                "runtime": {"processingEnabled": True},
            }
        assert command == "resolve_session_preview_target"
        return runtime.resolve_preview_curve(
            session_id=payload["sessionId"],
            iteration=payload["iteration"],
            pair_version=payload["pairVersion"],
            target=payload["target"],
        )

    domain_client.request.side_effect = domain_request
    audio_runtime = Mock()
    audio_runtime.fit_profile_curve.return_value = {"autoPreampDb": -1.0}
    router = EngineCommandRouter(domain_client=domain_client, audio_runtime=audio_runtime)

    first_prepared = router.handle_prepare_session_previews({
        "sessionId": first.session_id,
        "iteration": first_pair["iteration"],
        "pairVersion": first_pair["pairVersion"],
        "targets": ["A", "B"],
    })
    assert first_prepared["preparedTargets"] == ["A", "B"]
    assert first_prepared["errors"] == []

    second = _vote(runtime, first, 1)
    second_pair = second.iteration_history[-1]
    assert second.iteration == 1
    assert (second_pair["iteration"], second_pair["pairVersion"]) == (2, 1)
    assert runtime.resolve_preview_curve(
        session_id=second.session_id,
        iteration=second_pair["iteration"],
        pair_version=second_pair["pairVersion"],
        target="B",
    )["eqDb"] == second_pair["B"]["eqDb"]
    second_prepared = router.handle_prepare_session_previews({
        "sessionId": second.session_id,
        "iteration": second_pair["iteration"],
        "pairVersion": second_pair["pairVersion"],
        "targets": ["A", "B"],
    })
    assert second_prepared["preparedTargets"] == ["A", "B"]
    assert second_prepared["errors"] == []


def test_stability_prompt_cooldown_and_idempotent_finalize(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("EARLOOP_RUNTIME_ROOT", str(tmp_path))
    runtime = DesktopPersonalizationRuntime()
    monkeypatch.setattr(runtime, "_is_soft_stop_candidate", lambda session, update_norm: True)
    snapshot = runtime.start_session({"sessionBaseProfileId": "__default__"})

    for step in range(1, 12):
        snapshot = _vote(runtime, snapshot, step)
        assert snapshot.completed_steps == step
        assert not snapshot.stability_prompt_pending

    snapshot = _vote(runtime, snapshot, 12)
    assert snapshot.is_stable
    assert snapshot.stability_prompt_pending
    assert not snapshot.finalized

    z_before = runtime.session.state.z_mean.copy()
    snapshot = runtime.continue_session(decision_id="continue-12")
    assert not snapshot.stability_prompt_pending
    assert snapshot.next_stability_prompt_eligible_at_step == 16
    np.testing.assert_allclose(runtime.session.state.z_mean, z_before)
    assert runtime.continue_session(decision_id="continue-12").completed_steps == 12

    for step in range(13, 16):
        snapshot = _vote(runtime, snapshot, step)
        assert not snapshot.stability_prompt_pending
    snapshot = _vote(runtime, snapshot, 16)
    assert snapshot.stability_prompt_pending
    assert not snapshot.finalized

    result = runtime.save_profile_from_session(
        name="Stable",
        final_choice="base",
        completion_reason="stable-profile",
        finalization_key="finish-16",
        preamp_db=-4.2,
    )
    duplicate = runtime.save_profile_from_session(
        name="Stable",
        final_choice="base",
        completion_reason="stable-profile",
        finalization_key="finish-16",
    )
    assert duplicate["profileId"] == result["profileId"]
    assert result["savedProfile"]["completionReason"] == "stable-profile"
    assert result["savedProfile"]["completedSteps"] == 16
    assert len(list((tmp_path / "personalization" / "profiles").glob("*.json"))) == 1


def test_unresolved_prompt_is_restored(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("EARLOOP_RUNTIME_ROOT", str(tmp_path))
    runtime = DesktopPersonalizationRuntime()
    monkeypatch.setattr(runtime, "_is_soft_stop_candidate", lambda session, update_norm: True)
    snapshot = runtime.start_session({"sessionBaseProfileId": "__default__"})
    for step in range(1, 13):
        snapshot = _vote(runtime, snapshot, step)
    assert snapshot.stability_prompt_pending

    restored = DesktopPersonalizationRuntime()
    resumed = restored.create_session({"sessionBaseProfileId": "__default__", "resumeExisting": True})
    assert resumed.session_id == snapshot.session_id
    assert resumed.completed_steps == 12
    assert resumed.stability_prompt_pending


def test_iteration_snapshots_preview_and_historical_finalize(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("EARLOOP_RUNTIME_ROOT", str(tmp_path))
    runtime = DesktopPersonalizationRuntime()
    snapshot = runtime.start_session({"sessionBaseProfileId": "__default__"})
    first_pair_a = list(snapshot.pair_a.eq_db)
    snapshot = _vote(runtime, snapshot, 1)

    history = snapshot.iteration_history
    assert len(history) == 2
    assert history[0]["selectedTarget"] == "A"
    assert history[0]["A"]["eqDb"] == first_pair_a
    assert history[0]["base"]["target"] == "base"

    resolved = runtime.resolve_preview_curve(
        session_id=snapshot.session_id,
        iteration=history[0]["iteration"],
        pair_version=history[0]["pairVersion"],
        target="B",
    )
    assert resolved["eqDb"] == history[0]["B"]["eqDb"]
    assert runtime.session.completed_steps == 1
    assert not runtime.session.finalized

    restored_pending = DesktopPersonalizationRuntime()
    assert restored_pending.session is not None
    assert restored_pending.session.session_id == snapshot.session_id
    assert not restored_pending.session.finalized

    result = runtime.save_profile_from_session(
        name="History B",
        final_choice="B",
        completion_reason="history-selection",
        finalization_key="history-1-B",
        selection_source="history",
        source_iteration=history[0]["iteration"],
        source_pair_version=history[0]["pairVersion"],
        source_target="B",
        preamp_db=-5.1,
    )
    saved = result["savedProfile"]
    assert saved["eqDb"] == history[0]["B"]["eqDb"]
    assert saved["metadata"]["selectionSource"] == "history"
    assert saved["metadata"]["sourceIteration"] == 1
    assert saved["metadata"]["sourceTarget"] == "B"

    duplicate = runtime.save_profile_from_session(
        name="History B",
        final_choice="B",
        completion_reason="history-selection",
        finalization_key="history-1-B",
        selection_source="history",
        source_iteration=history[0]["iteration"],
        source_pair_version=history[0]["pairVersion"],
        source_target="B",
    )
    assert duplicate["profileId"] == result["profileId"]


def test_old_eight_step_active_session_is_migrated(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("EARLOOP_RUNTIME_ROOT", str(tmp_path))
    runtime = DesktopPersonalizationRuntime()
    runtime.start_session({"sessionBaseProfileId": "__default__"})
    path = tmp_path / "personalization" / "active-session.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update({
        "completedSteps": 8,
        "isStable": True,
        "stabilityPromptPending": True,
        "nextStabilityPromptEligibleAtStep": 8,
        "lastStabilityDecision": "continue",
    })
    path.write_text(json.dumps(payload), encoding="utf-8")

    restored = DesktopPersonalizationRuntime()
    assert restored.session is not None
    assert restored.session.completed_steps == 8
    assert not restored.session.stability_prompt_pending
    assert not restored.session.is_stable
    assert restored.session.next_stability_prompt_eligible_at_step == 12
    assert restored.session.last_stability_decision == "continue"
