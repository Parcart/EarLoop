from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import pytest

from earloop.engine.domain_client import DomainWorkerClient
from earloop.engine.domain_worker import DomainCommandRouter
from earloop.engine.handlers import EngineCommandRouter
from earloop.engine.protocol import EngineRequest, parse_request


class _Params:
    def to_dict(self) -> dict[str, float]:
        return {"bass": 0.0}


class _PreviewStorage:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def resolve_session_preview_target(self, *, session_id: str, target: str) -> tuple[_Params, str]:
        self.calls.append((session_id, target))
        return _Params(), f"target-{target}"


class _RichPreviewStorage:
    def resolve_session_preview_target(self, *, session_id: str, target: str) -> dict[str, Any]:
        del session_id
        return {
            "params": _Params(),
            "label": f"target-{target}",
            "frequencies": [100.0, 1000.0, 10000.0],
            "eqDb": [-3.0, 6.0, 1.0],
            "curveSource": "session_pair_23_band",
        }


@pytest.mark.parametrize("target", ["base", "A", "B"])
def test_resolve_preview_accepts_structured_session_id_and_target(target: str) -> None:
    storage = _PreviewStorage()
    router = DomainCommandRouter(storage=storage)  # type: ignore[arg-type]

    response = router.dispatch(
        EngineRequest(
            request_id="request-1",
            command="resolve_session_preview_target",
            payload={"sessionId": "session-1", "target": target},
        )
    )

    assert response.ok is True
    assert storage.calls == [("session-1", target)]
    assert response.result == {"params": {"bass": 0.0}, "label": f"target-{target}"}


def test_domain_client_rejects_non_object_payload_before_starting_worker() -> None:
    client = DomainWorkerClient()

    with pytest.raises(TypeError, match="must be dict"):
        client.request("resolve_session_preview_target", "sessionId:session-1")  # type: ignore[arg-type]


def test_domain_preview_preserves_generated_runtime_curve() -> None:
    router = DomainCommandRouter(storage=_RichPreviewStorage())  # type: ignore[arg-type]

    response = router.dispatch(
        EngineRequest(
            request_id="request-rich",
            command="resolve_session_preview_target",
            payload={"sessionId": "session-1", "target": "A"},
        )
    )

    assert response.ok is True
    assert response.result["frequencies"] == [100.0, 1000.0, 10000.0]
    assert response.result["eqDb"] == [-3.0, 6.0, 1.0]
    assert response.result["curveSource"] == "session_pair_23_band"


def test_preview_session_target_forwards_structured_payload() -> None:
    domain_client = Mock()
    domain_client.request.side_effect = [
        {
            "params": {
                "bass": 0.0,
                "tilt": 0.0,
                "presence": 0.0,
                "air": 0.0,
                "lowmid": 0.0,
                "sparkle": 0.0,
            },
            "label": "Вариант A",
            "frequencies": [100.0, 1000.0, 10000.0],
            "eqDb": [-3.0, 6.0, 1.0],
            "preampDb": 0.0,
            "curveSource": "session_pair_23_band",
        },
        {
            "audio": {
                "inputDeviceId": "input-1",
                "outputDeviceId": "output-1",
                "sampleRate": "48000",
                "channels": "2",
            },
            "defaults": {"activeProfileId": "profile-1"},
        },
    ]
    preview_result = Mock()
    preview_result.to_dict.return_value = {"sessionId": "session-1", "target": "A", "applyStatus": "applied"}
    audio_runtime = Mock()
    audio_runtime.fit_profile_curve.return_value = {"actualPeakDb": 6.4, "autoPreampDb": -6.9}
    audio_runtime.apply_session_preview.return_value = preview_result
    router = EngineCommandRouter(domain_client=domain_client, audio_runtime=audio_runtime)

    result = router.handle_preview_session_target({"sessionId": "session-1", "target": "A"})

    domain_client.request.assert_any_call(
        "resolve_session_preview_target",
        {"sessionId": "session-1", "target": "A"},
    )
    assert result["applyStatus"] == "applied"
    forwarded = audio_runtime.apply_session_preview.call_args.kwargs
    assert forwarded["frequencies"] == [100.0, 1000.0, 10000.0]
    assert forwarded["eq_db"] == [-3.0, 6.0, 1.0]
    assert forwarded["preamp_db"] == -6.9
    assert forwarded["curve_source"] == "session_pair_23_band"


def test_prepare_session_previews_fits_both_targets_without_applying_audio() -> None:
    domain_client = Mock()

    def request(command: str, payload: dict[str, Any]) -> dict[str, Any]:
        if command == "get_engine_config":
            return {
                "audio": {
                    "inputDeviceId": "input-1",
                    "outputDeviceId": "output-1",
                    "sampleRate": "48000",
                    "channels": "2",
                },
                "defaults": {"activeProfileId": "profile-1"},
            }
        assert command == "resolve_session_preview_target"
        target = payload["target"]
        return {
            "sessionId": payload["sessionId"],
            "iteration": payload["iteration"],
            "pairVersion": payload["pairVersion"],
            "frequencies": [100.0, 1000.0, 10000.0],
            "eqDb": [-3.0, 6.0, 1.0] if target == "A" else [2.0, -1.0, 4.0],
        }

    domain_client.request.side_effect = request
    audio_runtime = Mock()
    audio_runtime.fit_profile_curve.return_value = {"autoPreampDb": -6.9}
    router = EngineCommandRouter(domain_client=domain_client, audio_runtime=audio_runtime)

    result = router.handle_prepare_session_previews({
        "sessionId": "session-1",
        "iteration": 3,
        "pairVersion": 7,
        "targets": ["A", "B"],
    })

    assert result == {
        "sessionId": "session-1",
        "iteration": 3,
        "pairVersion": 7,
        "preparedTargets": ["A", "B"],
        "errors": [],
    }
    assert [call.kwargs["eq_db"] for call in audio_runtime.fit_profile_curve.call_args_list] == [
        [-3.0, 6.0, 1.0],
        [2.0, -1.0, 4.0],
    ]
    audio_runtime.apply_session_preview.assert_not_called()


def test_prepare_session_previews_protocol_alias_is_supported() -> None:
    request = parse_request({
        "requestId": "request-prefit",
        "command": "prepareSessionPreviews",
        "payload": {
            "sessionId": "session-1",
            "iteration": 3,
            "pairVersion": 7,
            "targets": ["A", "B"],
        },
    })

    assert request.command == "prepare_session_previews"


def test_resolve_preview_reports_missing_field_name() -> None:
    router = DomainCommandRouter(storage=_PreviewStorage())  # type: ignore[arg-type]

    response = router.dispatch(
        EngineRequest(
            request_id="request-2",
            command="resolve_session_preview_target",
            payload={"sessionId": "session-1"},
        )
    )

    assert response.ok is False
    assert response.error is not None
    assert response.error.message == "Missing payload field: target"
