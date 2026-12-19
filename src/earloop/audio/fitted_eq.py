from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import sosfreqz

from .dsp import peaking_eq_sos, q_from_neighbors


AUTO_PREAMP_SAFETY_MARGIN_DB = 0.5
AUTO_PREAMP_MIN_DB = -16.0
AUTO_PREAMP_MAX_DB = 0.0
MANUAL_PREAMP_MIN_DB = -16.0
MANUAL_PREAMP_MAX_DB = 6.0


@dataclass(frozen=True, slots=True)
class FittedEqResult:
    sos: np.ndarray
    section_gains_db: np.ndarray
    q_scale: float
    actual_peak_db: float
    dense_rms_error_db: float
    dense_max_error_db: float
    fit_duration_ms: float
    nfev: int
    optimizer_success: bool
    used_legacy_fallback: bool = False
    failure_reason: str | None = None


def clamp_manual_preamp_db(value: float) -> float:
    return float(np.clip(float(value), MANUAL_PREAMP_MIN_DB, MANUAL_PREAMP_MAX_DB))


def auto_preamp_from_actual_peak(
    actual_peak_db: float,
    *,
    safety_margin_db: float = AUTO_PREAMP_SAFETY_MARGIN_DB,
) -> float:
    peak = float(actual_peak_db)
    value = -(peak + float(safety_margin_db)) if peak > 0.0 else 0.0
    return float(np.clip(value, AUTO_PREAMP_MIN_DB, AUTO_PREAMP_MAX_DB))


def _validated_curve(
    fs: int,
    freqs_hz: np.ndarray,
    target_db: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    sample_rate = int(fs)
    if sample_rate <= 0:
        raise ValueError("sample rate must be positive")
    freqs = np.asarray(freqs_hz, dtype=np.float64).reshape(-1)
    target = np.asarray(target_db, dtype=np.float64).reshape(-1)
    if freqs.size == 0 or freqs.size != target.size:
        raise ValueError("EQ frequencies and target gains must be non-empty matching arrays")
    if np.any(freqs <= 0.0) or np.any(np.diff(freqs) <= 0.0):
        raise ValueError("EQ frequencies must be positive and strictly increasing")
    if not np.all(np.isfinite(target)):
        raise ValueError("EQ target gains must be finite")
    upper_hz = min(20_000.0, sample_rate * 0.5 * 0.999)
    lower_hz = min(20.0, upper_hz * 0.5)
    if upper_hz <= lower_hz:
        raise ValueError("sample rate is too low for EQ response evaluation")
    return freqs, target, lower_hz, upper_hz


def _effective_centers(freqs_hz: np.ndarray, upper_hz: float) -> np.ndarray:
    return np.minimum(np.asarray(freqs_hz, dtype=np.float64), float(upper_hz))


def _build_sos(
    fs: int,
    freqs_hz: np.ndarray,
    section_gains_db: np.ndarray,
    q_scale: float,
    *,
    upper_hz: float,
    max_abs_section_gain_db: float,
) -> np.ndarray:
    original_freqs = np.asarray(freqs_hz, dtype=np.float64).reshape(-1)
    centers = _effective_centers(original_freqs, upper_hz)
    gains = np.clip(
        np.asarray(section_gains_db, dtype=np.float64).reshape(-1),
        -max_abs_section_gain_db,
        max_abs_section_gain_db,
    )
    rows = []
    for index, (center_hz, gain_db) in enumerate(zip(centers, gains)):
        base_q = q_from_neighbors(original_freqs, index)
        q = float(np.clip(base_q * float(q_scale), 0.15, 12.0))
        rows.append(peaking_eq_sos(fs, float(center_hz), q, float(gain_db)))
    return np.vstack(rows) if rows else np.zeros((0, 6), dtype=np.float64)


def _response_db_at(sos: np.ndarray, fs: int, eval_hz: np.ndarray) -> np.ndarray:
    if sos.size == 0:
        return np.zeros_like(eval_hz, dtype=np.float64)
    _, response = sosfreqz(sos, worN=np.asarray(eval_hz, dtype=np.float64), fs=fs)
    return 20.0 * np.log10(np.maximum(np.abs(response), 1.0e-12))


def _target_at(
    freqs_hz: np.ndarray,
    target_db: np.ndarray,
    eval_hz: np.ndarray,
) -> np.ndarray:
    return np.interp(
        np.log10(eval_hz),
        np.log10(freqs_hz),
        target_db,
        left=float(target_db[0]),
        right=float(target_db[-1]),
    )


def _legacy_fallback(
    fs: int,
    freqs_hz: np.ndarray,
    target_db: np.ndarray,
    dense_hz: np.ndarray,
    dense_target_db: np.ndarray,
    started_at: float,
    reason: str,
) -> FittedEqResult:
    sos = _build_sos(
        fs,
        freqs_hz,
        target_db,
        1.0,
        upper_hz=float(dense_hz[-1]),
        max_abs_section_gain_db=24.0,
    )
    response_db = _response_db_at(sos, fs, dense_hz)
    error_db = response_db - dense_target_db
    return FittedEqResult(
        sos=np.asarray(sos, dtype=np.float64).copy(),
        section_gains_db=np.asarray(target_db, dtype=np.float64).copy(),
        q_scale=1.0,
        actual_peak_db=float(np.max(response_db)),
        dense_rms_error_db=float(np.sqrt(np.mean(np.square(error_db)))),
        dense_max_error_db=float(np.max(np.abs(error_db))),
        fit_duration_ms=(time.perf_counter() - started_at) * 1000.0,
        nfev=0,
        optimizer_success=False,
        used_legacy_fallback=True,
        failure_reason=reason,
    )


def build_fitted_eq_sos(
    fs: int,
    freqs_hz: np.ndarray,
    target_db: np.ndarray,
    *,
    dense_points: int = 1536,
    smoothness_weight: float = 0.02,
    q_regularization_weight: float = 0.01,
    q_scale_bounds: tuple[float, float] = (0.35, 1.25),
    max_abs_section_gain_db: float = 24.0,
    max_nfev: int = 400,
) -> FittedEqResult:
    """Build production fitted SOS coefficients outside the realtime audio loop."""
    started_at = time.perf_counter()
    freqs, target, lower_hz, upper_hz = _validated_curve(fs, freqs_hz, target_db)
    dense_hz = np.geomspace(lower_hz, upper_hz, max(128, int(dense_points)))
    dense_target_db = _target_at(freqs, target, dense_hz)
    q_lo, q_hi = (float(q_scale_bounds[0]), float(q_scale_bounds[1]))

    def unpack(values: np.ndarray) -> tuple[np.ndarray, float]:
        return values[:-1], float(values[-1])

    def residual(values: np.ndarray) -> np.ndarray:
        section_gains, q_scale = unpack(values)
        sos = _build_sos(
            fs,
            freqs,
            section_gains,
            q_scale,
            upper_hz=upper_hz,
            max_abs_section_gain_db=max_abs_section_gain_db,
        )
        parts = [_response_db_at(sos, fs, dense_hz) - dense_target_db]
        if smoothness_weight > 0.0 and section_gains.size >= 3:
            parts.append(np.sqrt(smoothness_weight) * np.diff(section_gains, n=2))
        if q_regularization_weight > 0.0:
            parts.append(np.asarray([
                np.sqrt(q_regularization_weight) * (q_scale - 1.0),
            ], dtype=np.float64))
        return np.concatenate(parts)

    initial = np.concatenate([
        np.clip(target, -max_abs_section_gain_db, max_abs_section_gain_db),
        np.asarray([1.0], dtype=np.float64),
    ])
    lower = np.concatenate([
        np.full(target.size, -max_abs_section_gain_db, dtype=np.float64),
        np.asarray([q_lo], dtype=np.float64),
    ])
    upper = np.concatenate([
        np.full(target.size, max_abs_section_gain_db, dtype=np.float64),
        np.asarray([q_hi], dtype=np.float64),
    ])

    try:
        optimized = least_squares(
            residual,
            initial,
            bounds=(lower, upper),
            max_nfev=int(max_nfev),
            xtol=1.0e-8,
            ftol=1.0e-8,
            gtol=1.0e-8,
        )
        section_gains, q_scale = unpack(optimized.x)
        sos = _build_sos(
            fs,
            freqs,
            section_gains,
            q_scale,
            upper_hz=upper_hz,
            max_abs_section_gain_db=max_abs_section_gain_db,
        )
        if not optimized.success or not np.all(np.isfinite(sos)):
            raise RuntimeError(str(optimized.message))
        actual_db = _response_db_at(sos, fs, dense_hz)
        error_db = actual_db - dense_target_db
        return FittedEqResult(
            sos=np.asarray(sos, dtype=np.float64).copy(),
            section_gains_db=np.asarray(section_gains, dtype=np.float64).copy(),
            q_scale=float(q_scale),
            actual_peak_db=float(np.max(actual_db)),
            dense_rms_error_db=float(np.sqrt(np.mean(np.square(error_db)))),
            dense_max_error_db=float(np.max(np.abs(error_db))),
            fit_duration_ms=(time.perf_counter() - started_at) * 1000.0,
            nfev=int(optimized.nfev),
            optimizer_success=True,
        )
    except Exception as exc:
        return _legacy_fallback(
            fs,
            freqs,
            target,
            dense_hz,
            dense_target_db,
            started_at,
            str(exc),
        )
