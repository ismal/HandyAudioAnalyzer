"""
Harmonic-distortion analysis of sampled data (pure numpy, no Qt, no libtiepie).

    res = analyze(x, fs, f0_hint=1000, n_harmonics=10)
    print(res.thd_pct, res.thdn_pct, res.sinad_db, res.snr_db, res.enob)

Method
------
* Each capture has its mean removed, is multiplied by a high-dynamic-range
  window (7-term Blackman-Harris by default, sidelobes about -180 dB) and
  FFT'd. Several captures are averaged as *power* spectra.
* Power is scaled to V² rms per bin using the window's noise bandwidth
  (sum of w²). Summing the bins of a component's main lobe therefore gives its
  absolute power, wherever it falls between bins, and summing noise bins gives
  absolute noise power.
* The fundamental is the largest peak (near the hint, if given). Its frequency
  is refined with the power-weighted centroid of the main lobe, which is accurate
  to a small fraction of a bin for these windows.
* Harmonic n is the main-lobe power around n*f0. Harmonics whose lobe would
  reach past Nyquist (or the analysis bandwidth) are reported as unavailable;
  they are never folded back.

Definitions (V1 = fundamental rms, Vn = harmonic rms, all within the bandwidth)
    THD    = sqrt(sum Vn², n = 2..N) / V1
    THD+N  = sqrt(all power except DC and fundamental) / V1
    SINAD  = -20 log10(THD+N)
    SNR    = 10 log10(V1² / noise), noise = everything except DC, fundamental
             and harmonics 2..N; the excluded harmonic bins are filled in with
             the mean noise density (as in IEEE 1241).
    ENOB   = (SINAD - 1.76) / 6.02            (for the signal as measured)
    ENOB_FS adds 20 log10(full_scale / Vpeak) to SINAD (signal scaled to full scale).
"""

import math
from dataclasses import dataclass, field

import numpy as np

# Cosine-sum windows: coefficients a_k for w[n] = sum (-1)^k a_k cos(2 pi k n / N).
# The main lobe of a K-term window ends at its first null, K bins from the centre.
WINDOWS = {
    "bh7": (0.27105140069342, 0.43329793923448, 0.21812299954311, 0.06592544638803,
            0.01081174209837, 0.00077658482522, 0.00001388721735),   # ~ -180 dB sidelobes
    "bh4": (0.35875, 0.48829, 0.14128, 0.01168),                       # ~ -92 dB sidelobes
    "hann": (0.5, 0.5),                                                # -31 dB, for comparison
}
WINDOW_NAMES = {"bh7": "Blackman-Harris 7-term", "bh4": "Blackman-Harris 4-term",
                "hann": "Hann"}


def make_window(name, n):
    """Periodic (DFT-even) cosine-sum window of length n."""
    a = WINDOWS[name]
    ph = 2 * np.pi * np.arange(n) / n
    w = np.zeros(n)
    for k, ak in enumerate(a):
        w += (-1) ** k * ak * np.cos(k * ph)
    return w


def lobe_halfwidth(name):
    return len(WINDOWS[name])


@dataclass
class Harmonic:
    order: int
    freq: float
    available: bool
    vrms: float = float("nan")
    dbc: float = float("nan")
    pct: float = float("nan")      # Vn / V1 in %
    near_noise: bool = False       # lobe power < 3x the noise expected in it
    note: str = ""


@dataclass
class ThdResult:
    fs: float
    n_samples: int
    n_averages: int
    window: str
    df: float                      # bin spacing, Hz
    enbw_bins: float               # window equivalent noise bandwidth, bins
    f_low: float
    f_high: float                  # analysis bandwidth edges, Hz
    f0: float
    v1_rms: float
    dc: float
    harmonics: list
    thd_ratio: float
    thdn_ratio: float
    snr_db: float
    noise_rms: float               # noise (no harmonics) in the bandwidth, V rms
    thd_floor_ratio: float         # THD a noise-only spectrum would read
    full_scale: float = None
    freqs: np.ndarray = field(default=None, repr=False)
    spectrum_vrms: np.ndarray = field(default=None, repr=False)  # tone-calibrated, V rms

    # derived quantities
    @property
    def thd_pct(self):
        return 100 * self.thd_ratio

    @property
    def thd_db(self):
        return _db(self.thd_ratio)

    @property
    def thdn_pct(self):
        return 100 * self.thdn_ratio

    @property
    def thdn_db(self):
        return _db(self.thdn_ratio)

    @property
    def sinad_db(self):
        return -self.thdn_db

    @property
    def enob(self):
        return (self.sinad_db - 1.76) / 6.02

    @property
    def enob_fs(self):
        if not self.full_scale:
            return float("nan")
        return (self.sinad_db - 1.76 + _db(self.full_scale / (self.v1_rms * math.sqrt(2)))) / 6.02

    @property
    def thd_floor_pct(self):
        return 100 * self.thd_floor_ratio

    @property
    def v1_dbv(self):
        return _db(self.v1_rms)

    @property
    def v1_peak(self):
        return self.v1_rms * math.sqrt(2)

    def summary(self):
        """Ordered (name, value, unit) rows, e.g. for CSV export."""
        return [
            ("Fundamental frequency", self.f0, "Hz"),
            ("Fundamental", self.v1_rms, "V rms"),
            ("Fundamental", self.v1_dbv, "dBV"),
            ("DC", self.dc, "V"),
            ("THD", self.thd_pct, "%"),
            ("THD", self.thd_db, "dB"),
            ("THD+N", self.thdn_pct, "%"),
            ("THD+N", self.thdn_db, "dB"),
            ("SINAD", self.sinad_db, "dB"),
            ("SNR", self.snr_db, "dB"),
            ("ENOB", self.enob, "bit"),
            ("ENOB (full scale)", self.enob_fs, "bit"),
            ("Noise (excl. harmonics)", self.noise_rms, "V rms"),
            ("THD noise floor", self.thd_floor_pct, "%"),
            ("Harmonics analysed", max((h.order for h in self.harmonics), default=1), ""),
            ("Bandwidth low", self.f_low, "Hz"),
            ("Bandwidth high", self.f_high, "Hz"),
            ("Sample rate", self.fs, "Sa/s"),
            ("Record length", self.n_samples, "samples"),
            ("Averages", self.n_averages, ""),
            ("Bin width", self.df, "Hz"),
            ("Window", WINDOW_NAMES.get(self.window, self.window), ""),
        ]


def _db(ratio):
    return 20 * math.log10(ratio) if ratio > 0 else float("-inf")


def power_spectrum(x, window="bh7"):
    """Averaged one-sided power spectrum.

    x: one capture (1-D) or several equal-length captures (2-D / list).
    Returns (pbin, tone_vrms, n, n_avg, s1, s2): pbin in V² rms per bin (sum a
    component's lobe to get its power), tone_vrms = amplitude a pure tone centred
    on that bin would have (V rms), for display.
    """
    X = np.atleast_2d(np.asarray(x, dtype=float))
    n_avg, n = X.shape
    w = make_window(window, n)
    s1, s2 = w.sum(), np.dot(w, w)
    X = X - (X @ w / s1)[:, None]          # window-weighted mean: no DC lobe leakage
    F = np.fft.rfft(X * w, axis=1)
    p = np.mean(F.real ** 2 + F.imag ** 2, axis=0)      # averaged |X|²
    pbin = p * (2.0 / (n * s2))
    pbin[0] /= 2
    if n % 2 == 0:
        pbin[-1] /= 2
    tone = np.sqrt(2 * p) / s1
    tone[0] /= math.sqrt(2)
    return pbin, tone, n, n_avg, s1, s2


def analyze(x, fs, f0_hint=None, n_harmonics=10, window="bh7", bandwidth=None,
            f_low=0.0, lobe_extra=1, hint_tol=0.1, full_scale=None):
    """Distortion analysis of one capture or the power average of several.

    x            1-D array, or 2-D array / list of equal-length captures (V).
    fs           sample rate, Sa/s.
    f0_hint      expected fundamental (Hz). The peak is searched within
                 +/- hint_tol (relative) of it; None searches the whole band.
    n_harmonics  highest harmonic order included in THD (2..N).
    bandwidth    upper analysis frequency (THD+N, SNR, harmonics). None = fs/2.
    f_low        lower analysis frequency (bins below are ignored for THD+N/SNR).
    lobe_extra   extra bins summed on each side of a component's main lobe.
    full_scale   input range (V peak) for ENOB referred to full scale.
    """
    raw = np.atleast_2d(np.asarray(x, dtype=float))
    dc = float(raw.mean())
    pbin, tone, n, n_avg, s1, s2 = power_spectrum(raw, window)
    nb = len(pbin)
    df = fs / n
    L = lobe_halfwidth(window) + int(lobe_extra)
    f_high = fs / 2 if bandwidth is None else min(float(bandwidth), fs / 2)
    k_hi = min(nb - 1, int(math.floor(f_high / df + 1e-9)))
    k_lo = max(L + 1, int(math.ceil(f_low / df - 1e-9)))          # skip DC lobe

    # ---- fundamental ----
    if f0_hint:
        c = f0_hint / df
        tol = max(L, hint_tol * c)
        a, b = int(math.floor(c - tol)), int(math.ceil(c + tol))
    else:
        a, b = k_lo, k_hi
    a, b = max(a, L + 1), min(b, nb - 1 - L)
    if b <= a:
        raise ValueError("No room to search for the fundamental: record too short, "
                         "or the hint is too close to DC or Nyquist.")
    k = a + int(np.argmax(pbin[a:b + 1]))
    seg = pbin[k - L:k + L + 1]
    kc = (k - L) + float(np.dot(np.arange(len(seg)), seg) / seg.sum())
    f0 = kc * df
    c1 = int(round(kc))
    if c1 - L <= L + 1:
        raise ValueError(f"Fundamental ({f0:.4g} Hz) is only {kc:.1f} bins from DC; "
                         f"need > {2 * L + 2}. Use a longer record or a lower sample rate.")
    if c1 + L > nb - 1:
        raise ValueError("Fundamental is too close to Nyquist.")
    p1 = float(pbin[c1 - L:c1 + L + 1].sum())
    v1 = math.sqrt(p1)

    used = np.zeros(nb, bool)
    used[:L + 1] = True                   # DC lobe
    fund = np.zeros(nb, bool)
    fund[c1 - L:c1 + L + 1] = True
    band = np.zeros(nb, bool)
    band[k_lo:k_hi + 1] = True

    # ---- harmonics ----
    harmonics = []
    harm = np.zeros(nb, bool)
    for order in range(2, int(n_harmonics) + 1):
        fn = order * f0
        cn = int(round(fn / df))
        if cn + L > nb - 1:
            harmonics.append(Harmonic(order, fn, False, note="above Nyquist"))
            continue
        if cn + L > k_hi:
            harmonics.append(Harmonic(order, fn, False, note="above bandwidth"))
            continue
        sl = slice(cn - L, cn + L + 1)
        pn = float(pbin[sl].sum())
        harm[sl] = True
        harmonics.append(Harmonic(order, fn, True, math.sqrt(pn)))

    # ---- noise ----
    rest = band & ~fund
    noise_bins = rest & ~harm
    p_rest = float(pbin[rest].sum())
    if noise_bins.any():
        nb_p = pbin[noise_bins]
        noise_mean = float(nb_p.mean())
        # Robust noise density (ignores spurs and harmonics above N): median of the
        # averaged power, corrected to the mean of a Gamma(n_avg) distribution
        # (Wilson-Hilferty approximation of its median).
        noise_density = float(np.median(nb_p)) / (1 - 1 / (9 * n_avg)) ** 3
    else:
        noise_mean = noise_density = 0.0
    p_noise = noise_mean * int(rest.sum())
    p_harm = 0.0
    floor_p = 0.0
    lobe_bins = 2 * L + 1
    for h in harmonics:
        if h.available:
            p_harm += h.vrms ** 2
            floor_p += noise_density * lobe_bins
            h.dbc = _db(h.vrms / v1)
            h.pct = 100 * h.vrms / v1
            h.near_noise = h.vrms ** 2 < 3 * noise_density * lobe_bins

    freqs = np.arange(nb) * df
    return ThdResult(
        fs=float(fs), n_samples=n, n_averages=n_avg, window=window, df=df,
        enbw_bins=n * s2 / s1 ** 2, f_low=k_lo * df, f_high=k_hi * df,
        f0=f0, v1_rms=v1, dc=dc, harmonics=harmonics,
        thd_ratio=math.sqrt(p_harm) / v1,
        thdn_ratio=math.sqrt(p_rest) / v1,
        snr_db=10 * math.log10(p1 / p_noise) if p_noise > 0 else float("inf"),
        noise_rms=math.sqrt(p_noise),
        thd_floor_ratio=math.sqrt(floor_p) / v1,
        full_scale=full_scale, freqs=freqs, spectrum_vrms=tone,
    )


# --------------------------------------------------------------------------- #
# Acquisition planning
# --------------------------------------------------------------------------- #
def choose_acquisition(f0, n_harmonics, record_length, max_rates, nyq_margin=1.25,
                       t_target=0.5, min_bins=40):
    """Pick (resolution, sample_rate) for a THD measurement.

    max_rates   {resolution_bits: max sample rate} as read from the instrument.
    The highest harmonic must sit at or below Nyquist / nyq_margin, i.e.
    fs >= 2 * nyq_margin * N * f0. The highest resolution that allows this wins.
    Within that, fs is chosen for a capture of about t_target seconds, but kept
    low enough that the fundamental is at least `min_bins` bins from DC.
    Returns (bits, fs, ok); ok is False if even the fastest setting can't reach
    the highest harmonic (then the fastest rate is used).
    """
    need = 2 * nyq_margin * n_harmonics * f0
    ok_res = [b for b in sorted(max_rates, reverse=True) if max_rates[b] >= need]
    if not ok_res:
        bits = max(max_rates, key=lambda b: (max_rates[b], b))
        return bits, max_rates[bits], False
    bits = ok_res[0]
    fs = max(need, record_length / t_target)
    fs = min(fs, record_length * f0 / min_bins)
    fs = max(fs, need)
    return bits, min(fs, max_rates[bits]), True


# --------------------------------------------------------------------------- #
# Synthetic signals (tests and simulated mode)
# --------------------------------------------------------------------------- #
def synth(kind, f0, amplitude, fs, n, harmonics_pct=None, noise_rms=0.0, phase=0.0,
          offset=0.0, bits=None, full_scale=None, rng=None, bandlimit=True):
    """Synthetic test signal.

    kind           'sine', 'square' or 'triangle' (amplitude = V peak).
    harmonics_pct  extra harmonics added to a sine: {order: % of fundamental}
                   or a list [h2 %, h3 %, ...].
    bandlimit      square/triangle built from their Fourier series up to Nyquist
                   (no aliasing). False samples the ideal waveform directly.
    bits/full_scale  quantise to `bits` over +/-full_scale and clip.
    """
    rng = np.random.default_rng() if rng is None else rng
    t = np.arange(n) / fs
    w = 2 * np.pi * f0 * t + phase
    if kind == "sine":
        x = amplitude * np.sin(w)
        if harmonics_pct:
            items = harmonics_pct.items() if isinstance(harmonics_pct, dict) else \
                enumerate(harmonics_pct, start=2)
            for order, pct in items:
                if order * f0 < fs / 2:
                    x += amplitude * pct / 100 * np.sin(order * w + 0.3 * order)
    elif kind in ("square", "triangle"):
        if bandlimit:
            x = np.zeros(n)
            for order in range(1, int((fs / 2) / f0) + 1, 2):
                if order * f0 >= fs / 2:
                    break
                if kind == "square":
                    x += 4 / (math.pi * order) * np.sin(order * w)
                else:
                    x += 8 / (math.pi ** 2 * order ** 2) * (-1) ** ((order - 1) // 2) \
                        * np.sin(order * w)
            x *= amplitude
        else:
            ph = np.mod(w / (2 * np.pi), 1.0)
            if kind == "square":
                x = amplitude * np.where(ph < 0.5, 1.0, -1.0)
            else:
                x = amplitude * (1 - 4 * np.abs(np.mod(ph + 0.25, 1.0) - 0.5))
    else:
        raise ValueError(f"unknown waveform {kind!r}")
    x = x + offset
    if noise_rms:
        x = x + rng.normal(0, noise_rms, n)
    if bits:
        fsv = full_scale if full_scale else np.max(np.abs(x))
        q = 2 * fsv / 2 ** bits
        x = np.clip(np.round(x / q) * q, -fsv, fsv - q)
    return x
