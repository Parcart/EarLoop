from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile
from scipy.signal import chirp, sosfreqz


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from earloop.audio.dsp import SOSCascade, q_from_neighbors  # noqa: E402
from earloop.audio.processors import EqProfile, EqualizerProcessor  # noqa: E402
from earloop.engine.audio_runtime import AudioRuntimeController  # noqa: E402
from earloop.engine.personalization_runtime import DesktopPersonalizationRuntime  # noqa: E402


SAMPLE_RATE = 48000
CHANNELS = 2
SEED = 424242


def stable_hash(value) -> str:
    array = np.asarray(value, dtype=np.float64)
    return hashlib.sha256(array.tobytes()).hexdigest()


def fixed_pair():
    runtime = DesktopPersonalizationRuntime()
    payload = {
        "profiles": [],
        "sessionBaseProfileId": "none",
        "sessionBaseLabel": "С нуля",
        "pipelineConfig": runtime.default_pipeline_config().to_dict(),
        "pairVersion": 0,
    }
    with patch("earloop.engine.personalization_runtime.time.time", return_value=SEED):
        snapshot = runtime.create_session(payload)
    return runtime, snapshot


def profile_from_raw(side: str, frequencies, gains) -> EqProfile:
    return EqProfile(
        profile_id=1,
        freqs_hz=np.asarray(frequencies, dtype=np.float64),
        gains_db=np.asarray(gains, dtype=np.float64),
        preamp_db=0.0,
        name=side,
    )


def legacy_desktop_profile(pair) -> EqProfile:
    controller = AudioRuntimeController()
    return controller._build_eq_profile_from_params(
        profile_id=pair.pair_id,
        label=pair.pair_id,
        params=pair.params,
    )[0]


def test_signal() -> np.ndarray:
    rng = np.random.default_rng(123)
    frames = SAMPLE_RATE * 2
    time_axis = np.arange(frames) / SAMPLE_RATE
    mono = 0.025 * rng.standard_normal(frames)
    mono += 0.03 * chirp(time_axis, f0=20.0, f1=18000.0, t1=time_axis[-1], method="logarithmic")
    for frequency in (40, 100, 250, 1000, 3200, 8000, 14000):
        mono += 0.02 * np.sin(2.0 * np.pi * frequency * time_axis)
    return np.column_stack([mono, mono]).astype(np.float32)


def runtime_description(profile: EqProfile) -> dict:
    cascade = SOSCascade(SAMPLE_RATE, profile.freqs_hz, profile.gains_db)
    bands = [
        {
            "index": index,
            "type": "peaking",
            "frequencyHz": float(frequency),
            "gainDb": float(gain),
            "q": q_from_neighbors(profile.freqs_hz, index),
            "slope": None,
            "sos": [float(value) for value in cascade.sos[index]],
        }
        for index, (frequency, gain) in enumerate(zip(profile.freqs_hz, profile.gains_db))
    ]
    frequencies = np.geomspace(20.0, 20000.0, 4096)
    _, response = sosfreqz(cascade.sos, worN=frequencies, fs=SAMPLE_RATE)
    response_db = 20.0 * np.log10(np.maximum(np.abs(response), 1.0e-12)) + profile.preamp_db
    return {
        "bandCount": len(bands),
        "frequenciesHz": [float(value) for value in profile.freqs_hz],
        "gainsDb": [float(value) for value in profile.gains_db],
        "preampDb": float(profile.preamp_db),
        "curveHash": stable_hash(np.column_stack([profile.freqs_hz, profile.gains_db])),
        "coefficientsHash": stable_hash(cascade.sos),
        "bands": bands,
        "responseFrequenciesHz": frequencies.tolist(),
        "responseDb": response_db.tolist(),
    }


def difference(left: np.ndarray, right: np.ndarray) -> dict:
    delta = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    return {
        "maxAbs": float(np.max(np.abs(delta))),
        "rms": float(np.sqrt(np.mean(np.square(delta)))),
    }


def output_metrics(left: np.ndarray, right: np.ndarray) -> dict:
    metrics = difference(left, right)
    metrics.update({
        "leftRms": float(np.sqrt(np.mean(np.square(left, dtype=np.float64)))),
        "rightRms": float(np.sqrt(np.mean(np.square(right, dtype=np.float64)))),
        "leftPeak": float(np.max(np.abs(left))),
        "rightPeak": float(np.max(np.abs(right))),
        "correlation": float(np.corrcoef(left[:, 0], right[:, 0])[0, 1]),
    })
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "eq-parity")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    runtime, snapshot = fixed_pair()
    raw_pair = runtime.session.current_pair
    if raw_pair is None:
        raise RuntimeError("Fixed session did not generate a pair")
    raw_frequencies = np.asarray(runtime._imports["FREQS_23_DEFAULT"], dtype=np.float64)
    signal = test_signal()
    report = {"seed": SEED, "sampleRate": SAMPLE_RATE, "channels": CHANNELS, "sides": {}}
    outputs: dict[str, np.ndarray] = {}

    for side, pair in (("A", snapshot.pair_a), ("B", snapshot.pair_b)):
        raw_curve = raw_pair.curve_a if side == "A" else raw_pair.curve_b
        cli_profile = profile_from_raw(side, raw_frequencies, raw_curve)
        desktop_profile = profile_from_raw(side, raw_frequencies, raw_curve)
        legacy_profile = legacy_desktop_profile(pair)
        cli_runtime = runtime_description(cli_profile)
        desktop_runtime = runtime_description(desktop_profile)
        legacy_runtime = runtime_description(legacy_profile)
        cli_output = EqualizerProcessor(SAMPLE_RATE, CHANNELS, cli_profile).process(signal)
        desktop_output = EqualizerProcessor(SAMPLE_RATE, CHANNELS, desktop_profile).process(signal)
        legacy_output = EqualizerProcessor(SAMPLE_RATE, CHANNELS, legacy_profile).process(signal)
        outputs[f"cli-{side.lower()}"] = cli_output
        outputs[f"desktop-{side.lower()}"] = desktop_output
        outputs[f"legacy-{side.lower()}"] = legacy_output
        report["sides"][side] = {
            "params": pair.params.to_dict(),
            "zContract": pair.z_contract,
            "cli": cli_runtime,
            "desktop": desktop_runtime,
            "legacyDesktop": legacy_runtime,
            "parity": {
                "frequencies": difference(cli_profile.freqs_hz, desktop_profile.freqs_hz),
                "curve": difference(cli_profile.gains_db, desktop_profile.gains_db),
                "coefficients": difference(
                    np.asarray([band["sos"] for band in cli_runtime["bands"]]),
                    np.asarray([band["sos"] for band in desktop_runtime["bands"]]),
                ),
                "output": output_metrics(cli_output, desktop_output),
            },
            "legacyOutputVsCli": output_metrics(cli_output, legacy_output),
        }

    for route in ("cli", "desktop"):
        runtime_a = report["sides"]["A"][route]
        runtime_b = report["sides"]["B"][route]
        response_a = np.asarray(runtime_a["responseDb"])
        response_b = np.asarray(runtime_b["responseDb"])
        response_delta = response_a - response_b
        largest_index = int(np.argmax(np.abs(response_delta)))
        report[f"{route}AB"] = {
            "curve": difference(np.asarray(runtime_a["gainsDb"]), np.asarray(runtime_b["gainsDb"])),
            "preampDeltaDb": runtime_a["preampDb"] - runtime_b["preampDb"],
            "response": difference(response_a, response_b),
            "largestDeltaFrequencyHz": runtime_a["responseFrequenciesHz"][largest_index],
            "output": output_metrics(outputs[f"{route}-a"], outputs[f"{route}-b"]),
        }

    legacy_a = report["sides"]["A"]["legacyDesktop"]
    legacy_b = report["sides"]["B"]["legacyDesktop"]
    legacy_response_a = np.asarray(legacy_a["responseDb"])
    legacy_response_b = np.asarray(legacy_b["responseDb"])
    legacy_delta = legacy_response_a - legacy_response_b
    legacy_largest_index = int(np.argmax(np.abs(legacy_delta)))
    report["legacyDesktopAB"] = {
        "curve": difference(np.asarray(legacy_a["gainsDb"]), np.asarray(legacy_b["gainsDb"])),
        "preampDeltaDb": legacy_a["preampDb"] - legacy_b["preampDb"],
        "response": difference(legacy_response_a, legacy_response_b),
        "largestDeltaFrequencyHz": legacy_a["responseFrequenciesHz"][legacy_largest_index],
        "output": output_metrics(outputs["legacy-a"], outputs["legacy-b"]),
    }

    wavfile.write(args.output_dir / "input.wav", SAMPLE_RATE, signal)
    for name, output in outputs.items():
        wavfile.write(args.output_dir / f"{name}.wav", SAMPLE_RATE, output.astype(np.float32))
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "report": str(report_path),
        "cliAB": report["cliAB"],
        "desktopAB": report["desktopAB"],
        "legacyDesktopAB": report["legacyDesktopAB"],
        "parityA": report["sides"]["A"]["parity"],
        "parityB": report["sides"]["B"]["parity"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
