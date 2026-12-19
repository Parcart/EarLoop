import numpy as np
from scipy.signal import sosfilt, sosfreqz
from scipy.optimize import least_squares


def peaking_eq_coeffs(fs: float, f0: float, q: float, gain_db: float):
    """
    Коэффициенты biquad peaking EQ (RBJ Audio EQ Cookbook).

    fs: sample rate
    f0: center frequency (Hz)
    q: Q-factor
    gain_db: gain in dB
    """
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * (f0 / fs)
    alpha = np.sin(w0) / (2 * q)

    b0 = 1 + alpha * A
    b1 = -2 * np.cos(w0)
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * np.cos(w0)
    a2 = 1 - alpha / A

    b = np.array([b0, b1, b2], dtype=np.float64) / a0
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return b, a


def peaking_eq_sos(fs: float, f0: float, q: float, gain_db: float):
    """
    Возвращает SOS строку: [b0, b1, b2, a0(=1), a1, a2]
    """
    b, a = peaking_eq_coeffs(fs, f0, q, gain_db)
    return np.array([b[0], b[1], b[2], 1.0, a[1], a[2]], dtype=np.float64)


def q_from_neighbors(freqs_hz: np.ndarray, i: int) -> float:
    """
    Приближённо выбираем Q по ширине полосы между соседними частотами (лог-сетка).
    """
    f = np.asarray(freqs_hz, float).ravel()
    if len(f) < 2:
        return 1.0

    if i == 0:
        f_lo = f[0] / np.sqrt(f[1] / f[0])
        f_hi = np.sqrt(f[0] * f[1])
    elif i == len(f) - 1:
        f_lo = np.sqrt(f[-2] * f[-1])
        f_hi = f[-1] * np.sqrt(f[-1] / f[-2])
    else:
        f_lo = np.sqrt(f[i - 1] * f[i])
        f_hi = np.sqrt(f[i] * f[i + 1])

    bw = max(1e-6, f_hi - f_lo)
    q = float(f[i] / bw)
    return float(np.clip(q, 0.3, 12.0))


class SOSCascade:
    """
    Каскад SOS (biquad) фильтров для стерео.

    Важно:
    - строим peaking-фильтры на каждой полосе
    - Q оцениваем из соседей, чтобы получить адекватную ширину полосы
    """

    def __init__(
        self,
        fs: int,
        freqs_hz: np.ndarray,
        gains_db: np.ndarray,
        max_abs_gain_db: float = 24.0,
    ):
        self.fs = int(fs)

        f = np.asarray(freqs_hz, float).ravel()
        g = np.asarray(gains_db, float).ravel()
        g = np.clip(g, -max_abs_gain_db, max_abs_gain_db)

        rows = []
        for i, (f0, gdb) in enumerate(zip(f, g)):
            if float(f0) <= 0.0:
                continue
            q = q_from_neighbors(f, i)
            rows.append(peaking_eq_sos(self.fs, float(f0), float(q), float(gdb)))

        self.sos = np.vstack(rows) if rows else np.zeros((0, 6), dtype=np.float64)

        # zi: (n_sections, 2 states, n_channels=2)
        self.zi = np.zeros((self.sos.shape[0], 2, 2), dtype=np.float64)

    def reset(self):
        self.zi.fill(0.0)

    def process(self, x_stereo: np.ndarray) -> np.ndarray:
        """
        x_stereo: shape [N, 2]
        """
        if self.sos.shape[0] == 0:
            return x_stereo

        x = np.asarray(x_stereo, dtype=np.float64)
        yL, self.zi[:, :, 0] = sosfilt(self.sos, x[:, 0], zi=self.zi[:, :, 0])
        yR, self.zi[:, :, 1] = sosfilt(self.sos, x[:, 1], zi=self.zi[:, :, 1])
        return np.column_stack([yL, yR])


def _response_db(sos: np.ndarray, fs: int, points: int = 65536):
    if sos.size == 0:
        freqs = np.linspace(0.0, fs / 2.0, points, dtype=np.float64)
        return freqs, np.zeros_like(freqs)

    freqs, h = sosfreqz(sos, worN=points, fs=fs)
    response_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
    return freqs, response_db


def _interp_target_db(freqs_hz: np.ndarray, gains_db: np.ndarray, eval_hz: np.ndarray):
    log_src = np.log10(freqs_hz)
    log_eval = np.log10(np.maximum(eval_hz, freqs_hz[0]))
    return np.interp(log_eval, log_src, gains_db, left=gains_db[0], right=gains_db[-1])


def _print_response_report(
    name: str,
    cascade: SOSCascade,
    freqs_hz: np.ndarray,
    gains_db: np.ndarray,
):
    eval_hz, actual_db = _response_db(cascade.sos, cascade.fs)
    valid = eval_hz >= freqs_hz[0]
    eval_hz = eval_hz[valid]
    actual_db = actual_db[valid]

    peak_i = int(np.argmax(actual_db))
    actual_at_bands = np.interp(freqs_hz, eval_hz, actual_db)
    delta_at_bands = actual_at_bands - gains_db

    print()
    print('=' * 78)
    print(name)
    print('=' * 78)
    print(f'Target max band gain : {float(np.max(gains_db)):+.2f} dB')
    print(f'Actual SOS peak      : {float(actual_db[peak_i]):+.2f} dB @ {float(eval_hz[peak_i]):.1f} Hz')
    print(f'Peak overshoot       : {float(actual_db[peak_i] - np.max(gains_db)):+.2f} dB')
    print()
    print('Band comparison:')
    print('   Hz      target      actual       delta')
    for hz, target, actual, delta in zip(freqs_hz, gains_db, actual_at_bands, delta_at_bands):
        print(f'{hz:7.1f}  {target:+9.2f}  {actual:+9.2f}  {delta:+9.2f}')

    return eval_hz, actual_db


def fit_section_gains_control_points(
    fs: int,
    freqs_hz: np.ndarray,
    target_db: np.ndarray,
    iterations: int = 20,
    learning_rate: float = 0.6,
    max_abs_gain_db: float = 24.0,
):
    """
    CASE 3 helper: подгонка только по 23 контрольным точкам.

    Это полезный диагностический вариант: он показывает, что overshoot можно
    компенсировать, но между контрольными точками могут появляться ripple.
    """
    freqs_hz = np.asarray(freqs_hz, dtype=np.float64)
    target_db = np.asarray(target_db, dtype=np.float64)
    section_gains = target_db.copy()
    history = []

    for iteration in range(iterations):
        cascade = SOSCascade(
            fs,
            freqs_hz,
            section_gains,
            max_abs_gain_db=max_abs_gain_db,
        )

        eval_hz, actual_db = _response_db(cascade.sos, fs)
        actual_at_bands = np.interp(freqs_hz, eval_hz, actual_db)
        error = target_db - actual_at_bands

        history.append({
            "iteration": iteration + 1,
            "max_error_db": float(np.max(np.abs(error))),
            "rms_error_db": float(np.sqrt(np.mean(error ** 2))),
        })

        section_gains += learning_rate * error
        section_gains = np.clip(
            section_gains,
            -max_abs_gain_db,
            max_abs_gain_db,
        )

    return section_gains, history


def _response_db_at(sos: np.ndarray, fs: int, eval_hz: np.ndarray):
    """
    АЧХ непосредственно на заданной сетке частот.
    """
    eval_hz = np.asarray(eval_hz, dtype=np.float64)
    if sos.size == 0:
        return np.zeros_like(eval_hz)

    _, h = sosfreqz(sos, worN=eval_hz, fs=fs)
    return 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))


def fit_section_gains_dense(
    fs: int,
    freqs_hz: np.ndarray,
    target_db: np.ndarray,
    *,
    dense_points: int = 1024,
    smoothness_weight: float = 0.02,
    control_point_weight: float = 0.0,
    max_abs_gain_db: float = 24.0,
    max_nfev: int = 300,
):
    """
    CASE 4 helper: dense least-squares fitting.

    Вместо точного попадания только в 23 EQ points оптимизируем итоговую АЧХ
    на плотной логарифмической сетке между 20 Hz и 20 kHz.

    Параметры оптимизации — gain каждого из 23 peaking biquad.
    Q остаётся тем же, что задаёт q_from_neighbors().

    residual:
      1) dense response error;
      2) optional control-point error;
      3) небольшая regularization второй разности section gains.

    smoothness_weight нужен не для сглаживания самой target curve, а чтобы
    внутренние gain biquad не становились неоправданно "зубчатыми".
    """
    freqs_hz = np.asarray(freqs_hz, dtype=np.float64)
    target_db = np.asarray(target_db, dtype=np.float64)

    dense_hz = np.geomspace(
        float(freqs_hz[0]),
        float(freqs_hz[-1]),
        int(dense_points),
    )
    dense_target_db = _interp_target_db(
        freqs_hz,
        target_db,
        dense_hz,
    )

    def build_sos(section_gains: np.ndarray):
        cascade = SOSCascade(
            fs,
            freqs_hz,
            section_gains,
            max_abs_gain_db=max_abs_gain_db,
        )
        return cascade.sos

    def residual(section_gains: np.ndarray):
        sos = build_sos(section_gains)
        dense_actual_db = _response_db_at(sos, fs, dense_hz)

        parts = [
            dense_actual_db - dense_target_db,
        ]

        if control_point_weight > 0.0:
            actual_at_bands = _response_db_at(sos, fs, freqs_hz)
            parts.append(
                np.sqrt(control_point_weight)
                * (actual_at_bands - target_db)
            )

        if smoothness_weight > 0.0 and section_gains.size >= 3:
            parts.append(
                np.sqrt(smoothness_weight)
                * np.diff(section_gains, n=2)
            )

        return np.concatenate(parts)

    initial = np.clip(
        target_db.copy(),
        -max_abs_gain_db,
        max_abs_gain_db,
    )

    result = least_squares(
        residual,
        initial,
        bounds=(-max_abs_gain_db, max_abs_gain_db),
        max_nfev=max_nfev,
        xtol=1e-10,
        ftol=1e-10,
        gtol=1e-10,
    )

    fitted_gains = result.x.astype(np.float64, copy=True)
    fitted_sos = build_sos(fitted_gains)

    dense_actual_db = _response_db_at(fitted_sos, fs, dense_hz)
    dense_error_db = dense_actual_db - dense_target_db

    actual_at_bands = _response_db_at(fitted_sos, fs, freqs_hz)
    band_error_db = actual_at_bands - target_db

    diagnostics = {
        "success": bool(result.success),
        "message": str(result.message),
        "nfev": int(result.nfev),
        "dense_hz": dense_hz,
        "dense_target_db": dense_target_db,
        "dense_actual_db": dense_actual_db,
        "dense_error_db": dense_error_db,
        "dense_rms_error_db": float(
            np.sqrt(np.mean(dense_error_db ** 2))
        ),
        "dense_max_error_db": float(
            np.max(np.abs(dense_error_db))
        ),
        "band_actual_db": actual_at_bands,
        "band_error_db": band_error_db,
        "band_rms_error_db": float(
            np.sqrt(np.mean(band_error_db ** 2))
        ),
        "band_max_error_db": float(
            np.max(np.abs(band_error_db))
        ),
    }

    return fitted_gains, diagnostics


def _print_dense_fit_report(
    name: str,
    target_db: np.ndarray,
    fitted_gains: np.ndarray,
    diagnostics: dict,
):
    print()
    print('=' * 78)
    print(name)
    print('=' * 78)

    print(f"Optimizer success       : {diagnostics['success']}")
    print(f"Function evaluations    : {diagnostics['nfev']}")
    print(f"Dense-grid RMS error    : {diagnostics['dense_rms_error_db']:.3f} dB")
    print(f"Dense-grid max error    : {diagnostics['dense_max_error_db']:.3f} dB")
    print(f"Control-point RMS error : {diagnostics['band_rms_error_db']:.3f} dB")
    print(f"Control-point max error : {diagnostics['band_max_error_db']:.3f} dB")

    dense_actual = diagnostics["dense_actual_db"]
    dense_target = diagnostics["dense_target_db"]
    dense_hz = diagnostics["dense_hz"]

    peak_i = int(np.argmax(dense_actual))
    print(
        f"Actual dense peak       : {dense_actual[peak_i]:+.2f} dB "
        f"@ {dense_hz[peak_i]:.1f} Hz"
    )
    print(
        f"Peak over target max    : "
        f"{dense_actual[peak_i] - float(np.max(target_db)):+.2f} dB"
    )

    print()
    print("Fitted internal biquad gains:")
    print(np.array2string(
        fitted_gains,
        precision=3,
        separator=', ',
        suppress_small=False,
    ))

    print()
    print("Optimizer message:")
    print(diagnostics["message"])


def _build_sos_with_q_scale(
    fs: int,
    freqs_hz: np.ndarray,
    section_gains_db: np.ndarray,
    q_scale: float,
    max_abs_gain_db: float = 24.0,
):
    """
    Строит тот же каскад peaking EQ, но масштабирует базовый Q всех секций
    одним общим коэффициентом q_scale.

    Это сохраняет предсказуемую геометрию полос: оптимизатор не получает
    23 независимых Q, а только один глобальный параметр ширины.
    """
    f = np.asarray(freqs_hz, dtype=np.float64).ravel()
    g = np.asarray(section_gains_db, dtype=np.float64).ravel()
    g = np.clip(g, -max_abs_gain_db, max_abs_gain_db)

    rows = []
    for i, (f0, gain_db) in enumerate(zip(f, g)):
        if float(f0) <= 0.0:
            continue

        base_q = q_from_neighbors(f, i)
        q = float(np.clip(base_q * q_scale, 0.15, 12.0))
        rows.append(
            peaking_eq_sos(
                fs,
                float(f0),
                q,
                float(gain_db),
            )
        )

    return (
        np.vstack(rows)
        if rows
        else np.zeros((0, 6), dtype=np.float64)
    )


def fit_section_gains_dense_with_global_q(
    fs: int,
    freqs_hz: np.ndarray,
    target_db: np.ndarray,
    *,
    dense_points: int = 1024,
    smoothness_weight: float = 0.02,
    control_point_weight: float = 0.0,
    q_regularization_weight: float = 0.01,
    q_scale_bounds: tuple[float, float] = (0.35, 1.25),
    max_abs_gain_db: float = 24.0,
    max_nfev: int = 400,
):
    """
    CASE 5:
    Dense least-squares fitting по всей логарифмической сетке,
    но кроме 23 section gains подбирается ещё один общий q_scale.

    Параметры оптимизатора:
      x[:23]  -> internal biquad gains
      x[23]   -> global q_scale

    Один global Q scale выбран намеренно: это намного стабильнее и
    предсказуемее, чем разрешить каждой полосе свой независимый Q.
    """
    freqs_hz = np.asarray(freqs_hz, dtype=np.float64)
    target_db = np.asarray(target_db, dtype=np.float64)

    dense_hz = np.geomspace(
        float(freqs_hz[0]),
        float(freqs_hz[-1]),
        int(dense_points),
    )
    dense_target_db = _interp_target_db(
        freqs_hz,
        target_db,
        dense_hz,
    )

    q_lo, q_hi = q_scale_bounds

    def unpack(x: np.ndarray):
        return x[:-1], float(x[-1])

    def residual(x: np.ndarray):
        section_gains, q_scale = unpack(x)
        sos = _build_sos_with_q_scale(
            fs,
            freqs_hz,
            section_gains,
            q_scale,
            max_abs_gain_db=max_abs_gain_db,
        )

        dense_actual_db = _response_db_at(sos, fs, dense_hz)
        parts = [dense_actual_db - dense_target_db]

        if control_point_weight > 0.0:
            actual_at_bands = _response_db_at(
                sos,
                fs,
                freqs_hz,
            )
            parts.append(
                np.sqrt(control_point_weight)
                * (actual_at_bands - target_db)
            )

        if smoothness_weight > 0.0 and section_gains.size >= 3:
            parts.append(
                np.sqrt(smoothness_weight)
                * np.diff(section_gains, n=2)
            )

        # Слабая regularization удерживает q_scale около исходной геометрии
        # q_scale=1, если оптимизатору нет смысла сильно её менять.
        if q_regularization_weight > 0.0:
            parts.append(
                np.asarray([
                    np.sqrt(q_regularization_weight) * (q_scale - 1.0)
                ], dtype=np.float64)
            )

        return np.concatenate(parts)

    initial = np.concatenate([
        np.clip(target_db.copy(), -max_abs_gain_db, max_abs_gain_db),
        np.asarray([1.0], dtype=np.float64),
    ])

    lower = np.concatenate([
        np.full(target_db.size, -max_abs_gain_db, dtype=np.float64),
        np.asarray([q_lo], dtype=np.float64),
    ])
    upper = np.concatenate([
        np.full(target_db.size, max_abs_gain_db, dtype=np.float64),
        np.asarray([q_hi], dtype=np.float64),
    ])

    result = least_squares(
        residual,
        initial,
        bounds=(lower, upper),
        max_nfev=max_nfev,
        xtol=1e-10,
        ftol=1e-10,
        gtol=1e-10,
    )

    fitted_gains, fitted_q_scale = unpack(result.x)
    fitted_sos = _build_sos_with_q_scale(
        fs,
        freqs_hz,
        fitted_gains,
        fitted_q_scale,
        max_abs_gain_db=max_abs_gain_db,
    )

    dense_actual_db = _response_db_at(fitted_sos, fs, dense_hz)
    dense_error_db = dense_actual_db - dense_target_db
    band_actual_db = _response_db_at(fitted_sos, fs, freqs_hz)
    band_error_db = band_actual_db - target_db

    diagnostics = {
        "success": bool(result.success),
        "message": str(result.message),
        "nfev": int(result.nfev),
        "q_scale": float(fitted_q_scale),
        "dense_hz": dense_hz,
        "dense_target_db": dense_target_db,
        "dense_actual_db": dense_actual_db,
        "dense_error_db": dense_error_db,
        "dense_rms_error_db": float(
            np.sqrt(np.mean(dense_error_db ** 2))
        ),
        "dense_max_error_db": float(
            np.max(np.abs(dense_error_db))
        ),
        "band_actual_db": band_actual_db,
        "band_error_db": band_error_db,
        "band_rms_error_db": float(
            np.sqrt(np.mean(band_error_db ** 2))
        ),
        "band_max_error_db": float(
            np.max(np.abs(band_error_db))
        ),
        "sos": fitted_sos,
    }

    return fitted_gains, fitted_q_scale, diagnostics


def _print_dense_q_fit_report(
    name: str,
    target_db: np.ndarray,
    fitted_gains: np.ndarray,
    q_scale: float,
    diagnostics: dict,
):
    print()
    print('=' * 78)
    print(name)
    print('=' * 78)
    print(f"Optimizer success       : {diagnostics['success']}")
    print(f"Function evaluations    : {diagnostics['nfev']}")
    print(f"Global Q scale          : {q_scale:.4f}")
    print(f"Dense-grid RMS error    : {diagnostics['dense_rms_error_db']:.3f} dB")
    print(f"Dense-grid max error    : {diagnostics['dense_max_error_db']:.3f} dB")
    print(f"Control-point RMS error : {diagnostics['band_rms_error_db']:.3f} dB")
    print(f"Control-point max error : {diagnostics['band_max_error_db']:.3f} dB")

    dense_actual = diagnostics["dense_actual_db"]
    dense_hz = diagnostics["dense_hz"]
    peak_i = int(np.argmax(dense_actual))

    print(
        f"Actual dense peak       : {dense_actual[peak_i]:+.2f} dB "
        f"@ {dense_hz[peak_i]:.1f} Hz"
    )
    print(
        f"Peak over target max    : "
        f"{dense_actual[peak_i] - float(np.max(target_db)):+.2f} dB"
    )

    print()
    print("Fitted internal biquad gains:")
    print(np.array2string(
        fitted_gains,
        precision=3,
        separator=', ',
        suppress_small=False,
    ))

    print()
    print("Optimizer message:")
    print(diagnostics["message"])

if __name__ == '__main__':
    import matplotlib.pyplot as plt

    fs = 48000
    freqs_hz = np.geomspace(20.0, 20000.0, 23)

    # CASE 1
    single_band_db = np.zeros(23, dtype=np.float64)
    single_i = int(np.argmin(np.abs(freqs_hz - 80.0)))
    single_band_db[single_i] = 12.0

    single = SOSCascade(fs, freqs_hz, single_band_db)
    _print_response_report(
        'CASE 1: isolated +12 dB band near 80 Hz',
        single,
        freqs_hz,
        single_band_db,
    )

    # Shared broad-bass target.
    bass_boost_db = np.array([
        2.0, 4.0, 6.0, 9.0, 12.0, 11.0, 9.0, 7.0,
        5.0, 3.0, 1.5, 0.5, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ], dtype=np.float64)

    # CASE 2
    raw = SOSCascade(fs, freqs_hz, bass_boost_db)
    f_raw, r_raw = _print_response_report(
        'CASE 2: raw overlapping broad bass boost',
        raw,
        freqs_hz,
        bass_boost_db,
    )

    # CASE 3
    point_gains, point_history = fit_section_gains_control_points(
        fs,
        freqs_hz,
        bass_boost_db,
        iterations=20,
        learning_rate=0.6,
    )
    point_fit = SOSCascade(fs, freqs_hz, point_gains)
    f_point, r_point = _print_response_report(
        'CASE 3: control-point fitted broad bass boost',
        point_fit,
        freqs_hz,
        bass_boost_db,
    )
    print()
    print(
        'CASE 3 final control-point fit error: '
        f"max={point_history[-1]['max_error_db']:.3f} dB, "
        f"rms={point_history[-1]['rms_error_db']:.3f} dB"
    )

    # CASE 4
    dense_gains, dense_diag = fit_section_gains_dense(
        fs,
        freqs_hz,
        bass_boost_db,
        dense_points=1024,
        smoothness_weight=0.02,
        control_point_weight=0.0,
        max_abs_gain_db=24.0,
        max_nfev=300,
    )
    _print_dense_fit_report(
        'CASE 4: dense least-squares fitted broad bass boost',
        bass_boost_db,
        dense_gains,
        dense_diag,
    )
    dense_sos = _build_sos_with_q_scale(
        fs,
        freqs_hz,
        dense_gains,
        1.0,
    )
    f_dense, r_dense = _response_db(dense_sos, fs)

    # CASE 5
    q_gains, q_scale, q_diag = fit_section_gains_dense_with_global_q(
        fs,
        freqs_hz,
        bass_boost_db,
        dense_points=1024,
        smoothness_weight=0.02,
        control_point_weight=0.0,
        q_regularization_weight=0.01,
        q_scale_bounds=(0.35, 1.25),
        max_abs_gain_db=24.0,
        max_nfev=400,
    )
    _print_dense_q_fit_report(
        'CASE 5: dense least-squares + optimized global Q scale',
        bass_boost_db,
        q_gains,
        q_scale,
        q_diag,
    )
    f_q, r_q = _response_db(q_diag["sos"], fs)

    # Plot.
    target_curve_db = _interp_target_db(
        freqs_hz,
        bass_boost_db,
        f_raw,
    )

    plt.figure(figsize=(12, 6.5))
    plt.semilogx(
        f_raw,
        target_curve_db,
        '--',
        label='Target EQ23',
    )
    plt.semilogx(
        f_raw,
        r_raw,
        label='Raw SOS cascade',
        alpha=0.65,
    )
    plt.semilogx(
        f_point,
        r_point,
        label='Control-point fitted SOS',
        alpha=0.65,
    )
    plt.semilogx(
        f_dense,
        r_dense,
        label='Dense LS SOS (Q scale = 1)',
        linewidth=1.8,
    )
    plt.semilogx(
        f_q,
        r_q,
        label=f'Dense LS + global Q (scale={q_scale:.3f})',
        linewidth=2.2,
    )
    plt.scatter(
        freqs_hz,
        bass_boost_db,
        s=22,
        label='EQ23 control points',
    )
    plt.axhline(0.0, linewidth=0.8)
    plt.xlim(20.0, 20000.0)
    plt.xlabel('Frequency, Hz')
    plt.ylabel('Gain, dB')
    plt.title('EarLoop EQ23 target vs SOS fitting strategies')
    plt.grid(True, which='both', alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.show()
