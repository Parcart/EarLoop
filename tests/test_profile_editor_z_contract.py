from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from earloop.engine.personalization_runtime import DesktopPersonalizationRuntime


def test_profile_editor_maps_exact_eight_dimensional_contract() -> None:
    runtime = DesktopPersonalizationRuntime.__new__(DesktopPersonalizationRuntime)
    runtime.mapper = SimpleNamespace(map_one=lambda z: np.linspace(float(z[0]), float(z[-1]), 23))
    runtime.mapper_version = "test-mapper"
    runtime._imports = {"FREQS_23_DEFAULT": np.geomspace(20, 16000, 23)}

    result = runtime.map_profile_z_contract([0.2, 0.3, -0.4, 0.5, 0.6, -0.7, 0.8, -0.9])

    assert result["zContract"] == [0.2, 0.3, -0.4, 0.5, 0.6, -0.7, 0.8, -0.9]
    assert len(result["frequencies"]) == len(result["eqDb"]) == 23
    assert result["params"]["presence"] == 0.25


def test_profile_editor_rejects_wrong_contract_size() -> None:
    runtime = DesktopPersonalizationRuntime.__new__(DesktopPersonalizationRuntime)
    with pytest.raises(ValueError, match="exactly 8"):
        runtime.map_profile_z_contract([0.0] * 6)
