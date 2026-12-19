from __future__ import annotations

from unittest.mock import Mock

import pytest

import earloop.engine.storage as storage_module
from earloop.engine.audio_bridge_worker import AudioBridgeCommandRouter
from earloop.engine.audio_runtime import AudioRuntimeController
from earloop.engine.protocol import parse_request
from earloop.engine.storage import InMemoryEngineStorage
from earloop.engine.types import DomainState, EngineAudioConfig, EngineConfig


def _config(*, capture_id: str = "capture-endpoint-1", output_id: str = "output-endpoint-1", capture_mode: str = "input") -> dict:
    return {
        "audio": {
            "captureSourceType": capture_mode,
            "captureDeviceId": capture_id,
            "inputDeviceId": capture_id,
            "outputDeviceId": output_id,
            "sampleRate": "48000",
            "channels": "2",
        },
        "defaults": {"activeProfileId": "profile-1"},
        "runtime": {"processingEnabled": True},
    }


@pytest.mark.parametrize("capture_mode", ["input", "render_loopback"])
def test_audio_bridge_applies_stable_endpoint_ids_and_capture_mode(capture_mode: str) -> None:
    status = Mock()
    status.to_dict.return_value = {
        "status": "applied",
        "activeConfig": _config(capture_mode=capture_mode)["audio"],
        "lastError": None,
    }
    audio_runtime = Mock()
    audio_runtime.apply_engine_config.return_value = status
    router = AudioBridgeCommandRouter(audio_runtime=audio_runtime)

    result = router.handle_apply_engine_config({"config": _config(capture_mode=capture_mode)})

    applied_config = audio_runtime.apply_engine_config.call_args.args[0]
    assert applied_config.audio.capture_device_id == "capture-endpoint-1"
    assert applied_config.audio.output_device_id == "output-endpoint-1"
    assert applied_config.audio.capture_source_type == capture_mode
    assert result["status"] == "applied"


def test_audio_bridge_returns_runtime_failure_without_claiming_success() -> None:
    status = Mock()
    status.to_dict.return_value = {
        "status": "device_unavailable",
        "activeConfig": _config(capture_id="previous-capture")["audio"],
        "desiredConfig": _config(capture_id="missing-capture")["audio"],
        "lastError": "Capture device endpoint was not found",
    }
    audio_runtime = Mock()
    audio_runtime.apply_engine_config.return_value = status
    router = AudioBridgeCommandRouter(audio_runtime=audio_runtime)

    result = router.handle_apply_engine_config({"config": _config(capture_id="missing-capture")})

    assert result["status"] == "device_unavailable"
    assert result["lastError"] == "Capture device endpoint was not found"
    assert result["activeConfig"]["captureDeviceId"] == "previous-capture"


def test_audio_bridge_dispatches_live_default_render_endpoint_command() -> None:
    expected = {
        "endpointId": "{render-endpoint-id}",
        "deviceId": "{render-endpoint-id}",
        "label": "CABLE Input (VB-Audio Virtual Cable)",
        "available": True,
        "source": "windows_core_audio_multimedia",
        "error": None,
    }
    audio_runtime = Mock()
    audio_runtime.get_default_render_endpoint.return_value = expected
    router = AudioBridgeCommandRouter(audio_runtime=audio_runtime)

    request = parse_request({
        "requestId": "default-render-1",
        "command": "getDefaultRenderEndpoint",
        "payload": None,
    })
    response = router.dispatch(request)

    assert response.ok is True
    assert response.result == expected
    audio_runtime.get_default_render_endpoint.assert_called_once_with()


def test_audio_runtime_rejects_same_capture_and_output_before_startup() -> None:
    controller = AudioRuntimeController()
    controller._load_audio_runtime = Mock(side_effect=AssertionError("audio runtime must not load"))
    controller._load_windows_loopback_runtime = Mock(side_effect=AssertionError("loopback runtime must not load"))

    status = controller.apply_engine_config(EngineConfig.from_dict(_config(
        capture_id="7",
        output_id="7",
    )))

    assert status.status == "failed"
    assert status.last_error == "Capture and output devices must be different"
    assert status.active_config is None
    assert status.desired_config is not None
    assert status.desired_config.capture_device_id == "7"
    assert status.desired_config.output_device_id == "7"
    controller._load_audio_runtime.assert_not_called()
    controller._load_windows_loopback_runtime.assert_not_called()


def test_audio_runtime_rejects_equivalent_render_endpoint_after_resolution() -> None:
    devices = [{
        "name": "Headphones (Razer USB Sound Card)",
        "hostapi": 0,
        "max_input_channels": 0,
        "max_output_channels": 2,
        "default_samplerate": 48000,
    }]

    class FakeAudioEngine:
        @staticmethod
        def list_devices() -> list[dict]:
            return devices

    controller = AudioRuntimeController()
    controller._load_audio_runtime = Mock(return_value=(FakeAudioEngine, object, None))
    controller._load_windows_loopback_runtime = Mock(return_value=(object, None))
    controller._load_device_catalog = Mock(return_value=(devices, [{"name": "Windows WASAPI"}]))
    controller._resolve_loopback_endpoint_id = Mock(side_effect=AssertionError("loopback lookup must not run"))

    status = controller.apply_engine_config(EngineConfig.from_dict(_config(
        capture_id="Headphones (Razer USB Sound Card)",
        output_id="0",
        capture_mode="render_loopback",
    )))

    assert status.status == "failed"
    assert status.last_error == "Capture render endpoint and output device resolve to the same audio endpoint"
    assert status.diagnostics["validationError"] == status.last_error
    controller._resolve_loopback_endpoint_id.assert_not_called()


def test_legacy_mme_capture_can_pair_with_wasapi_output() -> None:
    controller = AudioRuntimeController()
    controller._build_sample_rate_candidates = Mock(return_value=[48000])
    desired = EngineAudioConfig("input", "0", "1", "48000", "2")
    capture_route = Mock(
        capture_source_type="input",
        capture_runtime_index=0,
        output_index=1,
    )
    devices = [
        {"name": "CABLE Output", "hostapi": 0, "default_samplerate": 44100},
        {"name": "Headphones", "hostapi": 1, "default_samplerate": 48000},
    ]
    hostapis = [{"name": "MME"}, {"name": "Windows WASAPI"}]

    runtime_config, sample_rates = controller._resolve_runtime_audio_config(
        desired=desired,
        devices=devices,
        hostapis=hostapis,
        capture_route=capture_route,
    )

    assert runtime_config.capture_source_type == "input"
    assert runtime_config.capture_device_id == "0"
    assert runtime_config.output_device_id == "1"
    assert sample_rates == [48000]


def test_storage_does_not_persist_same_capture_and_output() -> None:
    storage = object.__new__(InMemoryEngineStorage)
    storage._logger = Mock()
    storage._persist_domain_state = Mock()
    storage._state = DomainState(
        profiles=[],
        config=EngineConfig(
            audio=EngineAudioConfig("input", "capture-1", "output-1", "48000", "2"),
            active_profile_id="profile-1",
        ),
        session=None,
    )

    with pytest.raises(ValueError, match="Capture and output devices must be different"):
        storage.update_engine_config({
            "audio": {
                "captureSourceType": "input",
                "captureDeviceId": "7",
                "inputDeviceId": "7",
                "outputDeviceId": "7",
                "sampleRate": "48000",
                "channels": "2",
            },
        })

    assert storage._state.config.audio.capture_device_id == "capture-1"
    assert storage._state.config.audio.output_device_id == "output-1"
    storage._persist_domain_state.assert_not_called()


def test_persisted_same_device_route_is_sanitized_before_use(monkeypatch: pytest.MonkeyPatch) -> None:
    persisted_state = DomainState(
        profiles=[],
        config=EngineConfig(
            audio=EngineAudioConfig("input", "7", "7", "48000", "2"),
            active_profile_id="profile-1",
        ),
        session=None,
    )
    saved_states: list[DomainState] = []
    monkeypatch.setattr(storage_module, "DesktopPersonalizationRuntime", Mock)
    monkeypatch.setattr(storage_module, "load_or_create_user_identity", lambda: {"appBuildVersion": "test"})
    monkeypatch.setattr(storage_module, "load_persisted_domain_state", lambda: persisted_state)
    monkeypatch.setattr(storage_module, "save_persisted_domain_state", saved_states.append)

    storage = InMemoryEngineStorage()

    assert storage.get_engine_config().audio.capture_device_id == "7"
    assert storage.get_engine_config().audio.output_device_id == ""
    assert saved_states[-1].config.audio.output_device_id == ""
