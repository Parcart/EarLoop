import numpy as np
from scipy.signal import sosfilt, sosfreqz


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

    @classmethod
    def from_sos(cls, fs: int, sos: np.ndarray) -> "SOSCascade":
        instance = cls.__new__(cls)
        instance.fs = int(fs)
        coefficients = np.asarray(sos, dtype=np.float64)
        if coefficients.ndim != 2 or coefficients.shape[1] != 6:
            raise ValueError("SOS coefficients must have shape [sections, 6]")
        instance.sos = coefficients.copy()
        instance.zi = np.zeros((instance.sos.shape[0], 2, 2), dtype=np.float64)
        return instance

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


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    fs = 48000

    # Replace this with the exact 23-band frequency grid used by EarLoop
    # if it differs from a log-spaced 20 Hz .. 20 kHz grid.
    freqs_hz = np.geomspace(20.0, 20000.0, 23)

    # Case 1: one isolated +12 dB band. This checks whether a single RBJ
    # peaking filter behaves as expected by itself.
    single_band_db = np.zeros(23, dtype=np.float64)
    single_i = int(np.argmin(np.abs(freqs_hz - 80.0)))
    single_band_db[single_i] = 12.0

    single = SOSCascade(fs, freqs_hz, single_band_db)
    f_single, r_single = _print_response_report(
        'CASE 1: isolated +12 dB band near 80 Hz',
        single,
        freqs_hz,
        single_band_db,
    )

    # Case 2: broad bass boost. Neighboring positive bands intentionally
    # overlap, which exposes whether the cascade adds much more gain than
    # the target EQ curve suggests.
    bass_boost_db = np.array([
        2.0, 4.0, 6.0, 9.0, 12.0, 11.0, 9.0, 7.0,
        5.0, 3.0, 1.5, 0.5, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ], dtype=np.float64)

    bass = SOSCascade(fs, freqs_hz, bass_boost_db)
    f_bass, r_bass = _print_response_report(
        'CASE 2: overlapping broad bass boost',
        bass,
        freqs_hz,
        bass_boost_db,
    )

    # Plot only the broad-bass case because this is the behavior we want
    # to inspect. The dashed curve is a log-frequency interpolation through
    # the target EQ23 points; the solid curve is the real SOS cascade.
    target_curve_db = _interp_target_db(freqs_hz, bass_boost_db, f_bass)

    plt.figure(figsize=(11, 6))
    plt.semilogx(f_bass, target_curve_db, '--', label='Target EQ23')
    plt.semilogx(f_bass, r_bass, label='Actual SOS cascade')
    plt.scatter(freqs_hz, bass_boost_db, s=22, label='EQ23 control points')
    plt.axhline(0.0, linewidth=0.8)
    plt.xlim(20.0, 20000.0)
    plt.xlabel('Frequency, Hz')
    plt.ylabel('Gain, dB')
    plt.title('EarLoop EQ23 target vs actual SOS cascade response')
    plt.grid(True, which='both', alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.show()
