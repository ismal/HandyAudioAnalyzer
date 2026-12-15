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
* Harmonic n is the main-lobe power around n*f0. Each lobe is a unit: a harmonic
  whose centre lies at or below the bandwidth's upper edge counts whole (in THD
  and THD+N, even the bins just above the edge); one above the edge counts in
  neither THD nor THD+N / noise. A harmonic whose lobe reaches past Nyquist counts
  with the part below it (the part above folds back onto the same bins, so the sum
  is still the whole harmonic) when its centre is at least NYQ_MIN_BINS below
  Nyquist; closer, or above, it is reported as unavailable.
* Harmonics are noise-corrected: the noise power expected in the lobe (local
  noise density x lobe width) is subtracted. A harmonic that is not clearly above that
  noise (beyond the 3-sigma point, 0.135 %, of the Gamma distribution of noise power
  summed over a lobe, including the error of the noise estimate) is reported as an
  upper limit, and so is THD.
* The window's own leakage is checked: the spectrum of a pure tone at f0 with
  V1 through the same window is computed, and where its skirt is more than a
  tenth of the measured THD+N or noise power, THD+N / SINAD / ENOB (resp. SNR)
  are flagged as limited by the window (the reading is then an upper limit for
  THD+N and a lower limit for SNR). Only Blackman-Harris 7-term reaches the
  HS3's dynamic range; Hann (~ -55 dB) and BH4 (~ -100 dB) do not.

Definitions (V1 = fundamental rms, Vn = harmonic rms, all within the bandwidth)
    THD    = sqrt(sum Vn², n = 2..N) / V1      (noise-corrected Vn)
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


def lobe_hz(window, df, lobe_extra=1):
    """Half-width (Hz) of the band summed around each component: everything within
    +/- this of the fundamental or a harmonic is counted as part of it (e.g. mains
    sidebands at +/- 50 / 100 Hz when this is wider than that)."""
    return (lobe_halfwidth(window) + int(lobe_extra)) * df


DF_TARGET = 2.0           # Hz: bin width that keeps a BH7 lobe within +/- 16 Hz
LOBE_WARN_HZ = 40.0       # warn when a lobe swallows +/- 50 Hz mains sidebands


@dataclass
class Harmonic:
    order: int
    freq: float
    available: bool
    vrms: float = float("nan")     # noise-corrected; the upper limit if upper_limit
    dbc: float = float("nan")
    pct: float = float("nan")      # Vn / V1 in %
    near_noise: bool = False       # not clearly above the noise in its lobe
    note: str = ""
    upper_limit: bool = False      # vrms is a 3-sigma upper limit, not a measured value
    vrms_raw: float = float("nan")     # lobe power as measured (harmonic + noise)
    noise_vrms: float = float("nan")   # noise expected in the lobe (subtracted)


@dataclass
class MainsLine:
    """A hum line at k x mains (kind 'hum') or a supply sideband at f0 + k x mains
    (kind 'sideband', k = -3 … 3 without 0)."""
    kind: str
    k: int
    freq: float
    available: bool
    vrms: float = float("nan")     # noise-corrected; the upper limit if upper_limit
    upper_limit: bool = False
    note: str = ""                 # why it is not available, or what it may include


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
    n_requested: int = 0           # harmonics asked for (THD over H2..H<n_requested>)
    thd_upper_limit: bool = False  # THD not above the noise: thd_ratio is an upper limit
    thdn_window_limited: bool = False  # THD+N / SINAD / ENOB limited by window leakage
    snr_window_limited: bool = False   # SNR limited by window leakage
    window_leak_db: float = float("-inf")  # window leakage of the fundamental, dBc
    lobe_hz: float = float("nan")  # +/- Hz summed around each component
    mains_nominal: float = float("nan")   # mains asked for (50 / 60 Hz); nan: not analysed
    mains: float = float("nan")           # measured from the strongest of the first 3 lines
    mains_found: bool = False
    mains_lines: list = field(default_factory=list)

    @property
    def hum_lines(self):
        return [m for m in self.mains_lines if m.kind == "hum"]

    @property
    def sidebands(self):
        return [m for m in self.mains_lines if m.kind == "sideband"]

    @property
    def hum_vrms(self):
        """Sum of the hum lines measured above the noise (V rms); 0 when there are none."""
        return math.sqrt(sum(m.vrms ** 2 for m in self.hum_lines
                             if m.available and not m.upper_limit))

    # derived quantities
    @property
    def harmonics_in_thd(self):
        """Orders actually included in THD (within the band and below Nyquist)."""
        return [h.order for h in self.harmonics if h.available]

    @property
    def harmonics_label(self):
        """'H2–H10', or 'H2–H3 of H10' when fewer than requested fit in the band."""
        orders = self.harmonics_in_thd
        req = self.n_requested or max((h.order for h in self.harmonics), default=1)
        if not orders:
            return f"no harmonic in the band (of H{req})"
        txt = f"H2–H{max(orders)}" if max(orders) > 2 else "H2"
        if max(orders) < req:
            txt += f" of H{req}"
        return txt

    @property
    def window_limited(self):
        return self.thdn_window_limited or self.snr_window_limited

    @property
    def thd_pct(self):
        return 100 * self.thd_ratio

    @property
    def thd_db(self):
        return self.thd_ratio if self.thd_ratio != self.thd_ratio else _db(self.thd_ratio)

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
        win = "limited by window leakage (upper limit)"
        return [
            ("Fundamental frequency", self.f0, "Hz"),
            ("Fundamental", self.v1_rms, "V rms"),
            ("Fundamental", self.v1_dbv, "dBV"),
            ("DC", self.dc, "V"),
            ("THD", self.thd_pct, "%"),
            ("THD", self.thd_db, "dB"),
            ("THD reading", "none: no harmonic inside the band" if not self.harmonics_in_thd
             else "upper limit (below the noise)" if self.thd_upper_limit
             else "measured (noise-corrected)", ""),
            ("Harmonics in THD", self.harmonics_label, ""),
            ("Harmonics requested", self.n_requested, ""),
            ("THD+N", self.thdn_pct, "%"),
            ("THD+N", self.thdn_db, "dB"),
            ("THD+N reading", win if self.thdn_window_limited else "measured", ""),
            ("SINAD", self.sinad_db, "dB"),
            ("SNR", self.snr_db, "dB"),
            ("SNR reading", "limited by window leakage (lower limit)"
             if self.snr_window_limited else "measured", ""),
            ("ENOB", self.enob, "bit"),
            ("ENOB (full scale)", self.enob_fs, "bit"),
            ("Noise (excl. harmonics)", self.noise_rms, "V rms"),
            ("THD noise floor", self.thd_floor_pct, "%"),
            ("Window leakage", self.window_leak_db, "dBc"),
            ("Bandwidth low", self.f_low, "Hz"),
            ("Bandwidth high", self.f_high, "Hz"),
            ("Sample rate", self.fs, "Sa/s"),
            ("Record length", self.n_samples, "samples"),
            ("Averages", self.n_averages, ""),
            ("Bin width", self.df, "Hz"),
            ("Lobe half-width", self.lobe_hz, "Hz"),
            ("Window", WINDOW_NAMES.get(self.window, self.window), ""),
        ]


def _norm_quantile(p):
    """Standard normal quantile (Acklam's rational approximation, |error| < 1.2e-9)."""
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)
    if p < 0.02425:
        t = math.sqrt(-2 * math.log(p))
        return (((((c[0] * t + c[1]) * t + c[2]) * t + c[3]) * t + c[4]) * t + c[5]) / \
            ((((d[0] * t + d[1]) * t + d[2]) * t + d[3]) * t + 1)
    if p > 1 - 0.02425:
        return -_norm_quantile(1 - p)
    t = p - 0.5
    r = t * t
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * t / \
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


_RHO_CACHE = {}


def _gamma_quantile(shape, z):
    """Upper quantile / mean of a Gamma distribution with this shape (Wilson-Hilferty)."""
    return max(0.0, 1 - 1 / (9 * shape) + z * math.sqrt(1 / (9 * shape))) ** 3


def gamma_median(k):
    """Median / mean of a Gamma(k) distribution (the power of a noise bin averaged over k
    records): ln 2 for k = 1 (Wilson-Hilferty gave 1.3 % too much there, so the noise
    density read 1.3 % low), else the Choi series (error < 1e-4)."""
    if k <= 1:
        return math.log(2)
    return (k - 1 / 3 + 8 / (405 * k) + 184 / (25515 * k * k)) / k


def median_rel_var(k, n_eff):
    """Relative variance of the sample median of n_eff independent Gamma(k) values (the
    noise density estimate): 1 / (4 n f(m)^2 m^2) at the median m. For k = 1 it is 2.08 / n,
    twice a mean's; for large k it tends to pi/2 / (k n)."""
    m = gamma_median(k)
    logf = k * math.log(k) + (k - 1) * math.log(m) - k * m - math.lgamma(k)
    return 1 / (4 * max(n_eff, 1.0) * math.exp(2 * logf) * m * m)


_CUM_CACHE = {}


def lobe_cumulants(window, n, bins):
    """Variance and third cumulant of the noise power summed over `bins` adjacent bins of a
    `window`ed spectrum of white noise, for one record, relative to its mean. The bins are
    correlated complex Gaussians with covariance rho(i - j) = FFT(w^2)[i - j] / sum(w^2), so
    the sum is sum_i lambda_i |z_i|^2 over the eigenvalues of that matrix (mean-normalised):
    variance sum lambda^2, third cumulant 2 sum lambda^3. A Gamma with the same variance has
    too light a tail (it flagged ~0.3 % of pure-noise lobes instead of 0.135 %)."""
    L = max(1, int(round(bins)))
    key = (window, n, L)
    if key not in _CUM_CACHE:
        W = np.fft.rfft(make_window(window, n) ** 2)[:L]
        r = W / W[0]
        idx = np.arange(L)
        d = idx[:, None] - idx[None, :]
        C = np.where(d >= 0, r[np.abs(d)], np.conj(r[np.abs(d)]))
        lam = np.clip(np.linalg.eigvalsh(C), 0, None)
        lam = lam / lam.sum()
        _CUM_CACHE[key] = (float(np.sum(lam ** 2)), float(2 * np.sum(lam ** 3)))
    return _CUM_CACHE[key]


_GH = np.polynomial.hermite_e.hermegauss(12)


def pearson3_survival(x, var, k3):
    """P(X > x) for X of mean 1 with this variance and third cumulant (shifted Gamma,
    Wilson-Hilferty for its tail; Gaussian when there is no skew)."""
    sd = math.sqrt(var)
    g = k3 / sd ** 3 if k3 > 0 else 0.0
    if g < 1e-6:
        return 0.5 * math.erfc((x - 1) / sd / math.sqrt(2))
    shape, theta = 4 / g ** 2, sd * g / 2
    y = (x - 1) / (theta * shape) + 1              # Gamma(shape) / its mean
    if y <= 0:
        return 1.0
    a = 1 / (9 * shape)
    return 0.5 * math.erfc((y ** (1 / 3) - (1 - a)) / math.sqrt(a) / math.sqrt(2))


def lobe_quantile(window, n, bins, n_avg, rel_var_d, p_false):
    """x with P(pn / e > x) = p_false for the noise in a harmonic lobe. pn: the lobe's noise
    power (mean e), with the variance and skewness of this window's correlated bins averaged
    over n_avg records (lobe_cumulants; checked against a million draws: 2.999 vs 2.999 at
    0.135 % for one record). e: from a noise density with relative variance rel_var_d
    (log-normal), folded in by Gauss-Hermite quadrature: dividing by a noisy estimate
    lifts the tail (it was the rest of the 0.3 % false harmonics)."""
    v1, k3_1 = lobe_cumulants(window, n, bins)
    var, k3 = v1 / n_avg, k3_1 / n_avg ** 2
    sd = math.sqrt(max(rel_var_d, 0.0))
    nodes, w = _GH
    w = w / w.sum()
    u = np.exp(sd * nodes + 0.5 * sd * sd)        # 1 / estimated density, per node

    def survival(x):
        return float(sum(wi * pearson3_survival(x / ui, var, k3) for wi, ui in zip(w, u)))

    lo, hi = 1.0, 2.0
    while survival(hi) > p_false:
        hi = 1 + 2 * (hi - 1)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if survival(mid) > p_false else (lo, mid)
    return 0.5 * (lo + hi)


def pearson3_excess(var, k3, z):
    """Upper quantile minus the mean, for a distribution of mean 1 with this variance and
    third cumulant (a Gamma shifted to match the skewness: Pearson type III)."""
    if var <= 0:
        return 0.0
    sd = math.sqrt(var)
    g = k3 / sd ** 3 if k3 > 0 else 0.0
    if g < 1e-6:
        return z * sd
    shape, theta = 4 / g ** 2, sd * g / 2
    return theta * shape * (_gamma_quantile(shape, z) - 1)


def lobe_rel_sigma(window, n, lobe_bins, n_avg=1):
    """Relative standard deviation of the noise power summed over `lobe_bins` adjacent bins
    of a `window`ed spectrum of white noise, averaged over n_avg records."""
    L = max(1, int(round(lobe_bins)))
    key = (window, n, L)
    if key not in _RHO_CACHE:
        w2 = make_window(window, n) ** 2
        W = np.fft.rfft(w2)
        rho = np.abs(W[:L]) / abs(W[0])
        m = np.arange(L)
        weights = np.where(m == 0, L, 2 * (L - m))
        _RHO_CACHE[key] = math.sqrt(float(np.sum(weights * rho ** 2)) / L ** 2)
    return _RHO_CACHE[key] / math.sqrt(max(1, n_avg))


NYQ_MIN_BINS = 3          # a harmonic closer to Nyquist than this (in bins) is not measured
P_FALSE = 0.00135         # one-sided 3 sigma: chance of calling a harmonic in pure noise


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
    if n % 2 == 0:
        tone[-1] /= math.sqrt(2)        # Nyquist: one bin, not a pair (review DSP6-6)
    return pbin, tone, n, n_avg, s1, s2


def analyze(x, fs, f0_hint=None, n_harmonics=10, window="bh7", bandwidth=None,
            f_low=0.0, lobe_extra=1, hint_tol=0.1, full_scale=None, noise_correct=True,
            mains=None, n_mains=10, n_sidebands=3):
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
    noise_correct  subtract the expected noise from each harmonic lobe (default);
                 False gives the raw lobe power (as before).
    mains        nominal mains frequency (50 / 60 Hz) to look for hum lines at k x mains
                 (k = 1 … n_mains) and supply sidebands at f0 +/- k x mains (k = 1 …
                 n_sidebands); None skips this.
    """
    raw = np.atleast_2d(np.asarray(x, dtype=float))
    if not np.all(np.isfinite(raw)):
        raise ValueError("The record holds invalid samples (NaN or infinite).")
    if not np.any(raw - raw.mean(axis=-1, keepdims=True)):
        raise ValueError("The record is flat: no signal. Check the input and the range.")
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

    fund = np.zeros(nb, bool)
    fund[c1 - L:c1 + L + 1] = True
    band = np.zeros(nb, bool)
    band[k_lo:k_hi + 1] = True
    lobe_bins = 2 * L + 1

    # ---- harmonics ----
    # Every harmonic lobe up to Nyquist is a unit (B3): centre <= f_high -> the whole
    # lobe is in the band, centre above -> none of it (neither THD nor noise).
    harmonics, lobes = [], {}
    harm = np.zeros(nb, bool)          # lobes of H2..HN in THD
    spur = np.zeros(nb, bool)          # lobes of all harmonics (kept out of the noise density)
    order = 2
    while True:
        cn = int(round(order * f0 / df))
        if cn - L > nb - 1:
            break
        lo, hi = cn - L, min(cn + L, nb - 1)
        spur[lo:hi + 1] = True
        # centre within the band (half a bin of slack: a harmonic exactly at the edge,
        # e.g. H10 of 2 kHz at 20 kHz, counts even if its bin rounds up). Near Nyquist
        # the lobe's upper part folds back onto the bins below: the cut lobe still sums
        # to the whole harmonic, unless its centre is within a few bins (the two halves
        # then interfere).
        whole = order * f0 <= f_high + 0.5 * df and cn <= nb - 1 - NYQ_MIN_BINS
        if whole:
            band[max(lo, k_lo):hi + 1] = True
        else:
            band[lo:hi + 1] = False
        if order <= n_harmonics:
            fn = order * f0
            if cn > nb - 1 - NYQ_MIN_BINS:
                harmonics.append(Harmonic(order, fn, False, note="above Nyquist" if cn >= nb - 1
                                          else "at Nyquist"))
            elif not whole:
                harmonics.append(Harmonic(order, fn, False, note="above bandwidth"))
            else:
                harm[lo:hi + 1] = True
                lobes[order] = (lo, hi + 1)
                harmonics.append(Harmonic(order, fn, True))
        order += 1
    for order in range(order, int(n_harmonics) + 1):          # lobe entirely past Nyquist
        harmonics.append(Harmonic(order, order * f0, False, note="above Nyquist"))

    # ---- noise ----
    if k_hi < k_lo:
        # an empty band left p_rest = p_noise = 0: THD+N 0 %, SNR inf, noise 0 V and
        # f_low > f_high (review DSP6-2)
        raise ValueError(f"The analysis band is empty: no bin between "
                         f"{max(k_lo * df, f_low):.4g} Hz and {f_high:.4g} Hz "
                         f"(bin width {df:.4g} Hz).")
    rest = band & ~fund
    if not rest.any() and (band & fund).any():
        # every bin of the band lies in the fundamental's lobe: THD+N, SNR and the noise
        # would all read zero / infinite from an empty set (review DSP4-3). A band that
        # does not hold the fundamental at all is not an error here: no harmonic lies in
        # it, so THD is unavailable and the power ramp stops on "no THD".
        raise ValueError("The THD+N band holds no bin outside the fundamental: widen it "
                         f"(the fundamental is at {f0:.4g} Hz, the band is "
                         f"{k_lo * df:.4g}–{k_hi * df:.4g} Hz).")
    noise_bins = rest & ~harm
    p_rest = float(pbin[rest].sum())
    # Robust noise density: median of the averaged power, corrected to the mean of a
    # Gamma(n_avg) distribution (gamma_median). The
    # harmonic lobes (all orders) are left out so they don't bias it.
    wh = gamma_median(n_avg)
    quiet = ~spur & ~fund
    quiet[:L + 1] = False                                     # DC lobe
    dens_bins = rest & ~spur if (rest & ~spur).any() else noise_bins
    if noise_bins.any():
        noise_mean = float(pbin[noise_bins].mean())
        noise_density = float(np.median(pbin[dens_bins])) / wh
    else:
        noise_mean = noise_density = 0.0
    p_noise = noise_mean * int(rest.sum())

    # ---- harmonic levels, noise-corrected (B15) ----
    # Expected noise in a lobe: local density x lobe width. Its scatter: the bins of a
    # windowed spectrum are correlated (rho(m) = |FFT(w^2)[m]| / sum(w^2)), so the relative
    # variance of a sum of L bins is sum_m (L - |m|) rho(m)^2 / L^2, divided by n_avg.
    enbw = n * s2 / s1 ** 2
    halfwin = max(256, 8 * lobe_bins)
    z_false = -_norm_quantile(P_FALSE)
    p_harm = floor_p = var_tot = p_sum = e_tot = k3_tot = shift_tot = 0.0
    n_corr = lobe_rel_sigma(window, n, 64) ** 2 * 64     # bins per independent bin
    for h in harmonics:
        if not h.available:
            continue
        lo, hi = lobes[h.order]
        bins = hi - lo                             # fewer for a lobe cut at Nyquist
        var1, k3_1 = lobe_cumulants(window, n, bins)
        pn = float(pbin[lo:hi].sum())
        a, b = max(0, lo - halfwin), min(nb, hi + halfwin)
        local = pbin[a:b][quiet[a:b]]
        if len(local) >= 32:
            dens = float(np.median(local)) / wh
            rel_var_d = median_rel_var(n_avg, len(local) / n_corr)
        else:
            dens, rel_var_d = noise_density, 0.0
        e = dens * bins
        # noise power summed over a lobe is skewed: its 3-sigma point (0.135 %) lies
        # further out than a Gaussian's (which flagged ~2 % of pure-noise lobes as
        # harmonics). The test uses its variance and skewness for this window and n_avg,
        # with the noise estimate's own error folded in (lobe_quantile); they also feed
        # the THD sum.
        var_h = var1 / n_avg + rel_var_d
        k3_h = k3_1 / n_avg ** 2
        thr = e * (lobe_quantile(window, n, bins, n_avg, rel_var_d, P_FALSE) - 1)
        floor_p += e
        h.vrms_raw, h.noise_vrms = math.sqrt(pn), math.sqrt(e)
        if not noise_correct:
            h.vrms = math.sqrt(pn)
            h.near_noise = pn < 3 * e
            p_harm += pn
        else:
            pc = pn - e
            var_tot += e * e * var_h
            k3_tot += e ** 3 * k3_h
            e_tot += e
            shift_tot += e * rel_var_d
            p_harm += max(pc, 0.0)
            p_sum += pc
            if pc > thr:
                h.vrms = math.sqrt(pc)
            else:                                  # not clearly above the noise
                # the detection threshold is the upper limit: sqrt(max(pc, 0) + thr)
                # added thr to a positive measured excess, double-counting it and jumping
                # by sqrt(2) at the detection boundary (DSP7-7). Here pc <= thr, so the
                # upper limit is continuous with sqrt(pc) at pc = thr.
                h.vrms = math.sqrt(thr)
                h.upper_limit = h.near_noise = True
        h.dbc = _db(h.vrms / v1)
        h.pct = 100 * h.vrms / v1
    thd_upper = False
    if noise_correct and lobes:
        # the test uses the plain sum: the sum of the clipped (>= 0) values is biased up by
        # about 0.4 sigma per harmonic and would call pure noise "measured" too often
        # the same test for the sum: the lobes are independent, so cumulants add
        thr_tot = (shift_tot + e_tot * pearson3_excess(var_tot / e_tot ** 2,
                                                       k3_tot / e_tot ** 3, z_false)
                   if e_tot > 0 else 0.0)
        if p_sum <= thr_tot:
            thd_upper = True
            # the lobe readings are already clipped at zero; adding the whole threshold to
            # that hybrid sum double-counts the positive part (review DSP4-5)
            p_harm = max(p_sum, 0.0) + thr_tot
        else:
            p_harm = p_sum

    # ---- window leakage (B4) ----
    # A pure tone at f0 / V1 through the same window: the skirt that lands in the noise
    # bins is the window's own floor. Two phases, as the capture's phase is random.
    t = 2 * np.pi * (f0 / fs) * np.arange(n)
    a1 = math.sqrt(2) * v1
    pleak = 0.5 * (power_spectrum(a1 * np.sin(t), window)[0] +
                   power_spectrum(a1 * np.cos(t), window)[0])
    leak_rest = float(pleak[rest].sum())
    leak_noise = float(pleak[noise_bins].mean()) * int(rest.sum()) if noise_bins.any() else 0.0

    # ---- mains: hum lines and supply sidebands (F1) ----
    m_found, m_meas, m_lines = False, float("nan"), []
    if mains:
        # scatter of a full mains lobe, on its own: the harmonic loop's last value may be
        # missing (no harmonic in the band) or belong to a lobe cut at Nyquist
        rel_sigma_m = lobe_rel_sigma(window, n, lobe_bins, n_avg)
        m_found, m_meas, m_lines = _mains_lines(
            pbin, df, L, f0, f_high, fund, spur, quiet, rel_sigma_m, halfwin, noise_density,
            wh, float(mains), int(n_mains), int(n_sidebands), enbw, n_avg)

    freqs = np.arange(nb) * df
    return ThdResult(
        fs=float(fs), n_samples=n, n_averages=n_avg, window=window, df=df,
        enbw_bins=enbw, f_low=k_lo * df, f_high=k_hi * df,
        f0=f0, v1_rms=v1, dc=dc, harmonics=harmonics,
        thd_ratio=math.sqrt(p_harm) / v1 if lobes else float("nan"),   # no harmonic in band
        thdn_ratio=math.sqrt(p_rest) / v1,
        snr_db=10 * math.log10(p1 / p_noise) if p_noise > 0 else float("inf"),
        noise_rms=math.sqrt(p_noise),
        thd_floor_ratio=math.sqrt(floor_p) / v1,
        full_scale=full_scale, freqs=freqs, spectrum_vrms=tone,
        n_requested=int(n_harmonics), thd_upper_limit=thd_upper,
        thdn_window_limited=leak_rest > LEAK_LIMIT * p_rest,
        snr_window_limited=leak_noise > LEAK_LIMIT * p_noise,
        window_leak_db=10 * math.log10(leak_rest / p1) if leak_rest > 0 else float("-inf"),
        lobe_hz=L * df,
        mains_nominal=float(mains) if mains else float("nan"), mains=m_meas,
        mains_found=m_found, mains_lines=m_lines,
    )


def _mains_lines(pbin, df, L, f0, f_high, fund, spur, quiet, rel_sigma, halfwin,
                 noise_density, wh, mains, n_mains, n_sb, enbw=2.0, n_avg=1):
    """Hum lines at k x mains and sidebands at f0 +/- k x mains. Each is the power of its
    lobe less the noise expected there. The noise in a lobe is close to a Gamma
    distribution whose relative sd combines rel_sigma and the error of the noise estimate;
    a line counts as measured above its (1 - 0.005 / n_lines) quantile (Wilson-Hilferty).
    Noise alone then shows a false line in about 1-4 % of the captures, all lines
    together (flat, 1/f and 1/f^2 noise floors)."""
    nb = len(pbin)
    lobe_bins = 2 * L + 1
    taken = fund | spur                    # lobes of the fundamental and every harmonic
    n_lines = max(1, n_mains + 2 * n_sb)
    z = _norm_quantile(1 - 0.005 / n_lines)

    def quantile(rel_sd):
        """(1 - 0.005 / n_lines) quantile / mean of a Gamma with this relative sd."""
        shape = 1 / max(rel_sd, 1e-6) ** 2
        return (1 - 1 / (9 * shape) + z * math.sqrt(1 / (9 * shape))) ** 3

    # bins that may hold a mains line or sideband (a little wider than a lobe): kept out of
    # the noise estimate next to each line
    pad = L + 2
    mmask = np.zeros(nb, bool)
    for f in ([k * mains for k in range(1, n_mains + 2)] +
              [f0 + k * mains for j in range(1, n_sb + 1) for k in (-j, j)]):
        c = int(round(f / df))
        if 0 <= c < nb:
            mmask[max(0, c - pad):min(nb, c + pad + 1)] = True
    free = quiet & ~mmask

    def density(c):
        """(noise density at c, its relative standard error) from the free bins on each
        side of the lobe (mains lobes left out), within about +/- 6 lobes: the HS3's own
        noise rises steeply below a few hundred Hz, and a wide median would call that rise
        hum. The two sides' medians are averaged in log, which on a slope errs high (fewer
        false lines). A median of correlated bins has about len / ENBW independent ones and
        scatters by about 1.44 / sqrt(n x n_avg) of itself."""
        w = 6 * lobe_bins
        sides = []
        for a, b in ((max(L + 1, c - w), c - L), (c + L + 1, min(nb, c + w + 1))):
            if b - a > 0:
                x = pbin[a:b][free[a:b]]
                if len(x) >= 8:
                    se = 1.443 / math.sqrt(max(1.0, len(x) / enbw) * n_avg)
                    sides.append((float(np.median(x)) / wh, se))
        if not sides:
            return noise_density, 0.5
        if len(sides) == 1:
            return sides[0]
        (d1, s1), (d2, s2) = sides
        return math.sqrt(d1 * d2), 0.5 * math.hypot(s1, s2)

    def level(c):
        lo, hi = c - L, c + L + 1
        pn = float(pbin[lo:hi].sum())
        dens, rel_est = density(c)
        e = dens * lobe_bins
        q = quantile(math.hypot(rel_sigma, rel_est))
        thr = (q - 1) * e
        pc = pn - e
        if pc > thr:
            return math.sqrt(pc), False
        # not detected: the detection threshold is the upper limit, sqrt(thr), as for a
        # harmonic below the noise (DSP7-7). Adding max(pc, 0) to thr double-counted a
        # positive excess below the threshold and jumped by sqrt(2) at the boundary.
        return math.sqrt(max(thr, 0.0)), True

    def usable(c):
        return c - L > L and c + L < nb

    # mains frequency: the strongest of the lines at 1-3 x mains that stands above the
    # noise, from the centroid of its lobe less the noise (the mains is not locked to the
    # HS3's clock, but stays within +/- 1 % of nominal)
    best = None
    for k in (1, 2, 3):
        lo = max(L + 1, int(math.floor(k * mains * 0.99 / df)))
        hi = min(nb - L - 1, int(math.ceil(k * mains * 1.01 / df)))
        if hi < lo:
            continue
        seg = np.where(taken[lo:hi + 1], 0.0, pbin[lo:hi + 1])
        c = lo + int(np.argmax(seg))
        if seg.max() <= 0 or taken[c - L:c + L + 1].any():
            continue
        v, ul = level(c)
        if ul:
            continue
        lob = np.maximum(pbin[c - L:c + L + 1] - density(c)[0], 0.0)
        if lob.sum() <= 0:
            continue
        fc = (c - L + float(np.dot(np.arange(len(lob)), lob) / lob.sum())) * df
        if abs(fc / k - mains) <= 0.01 * mains and (best is None or v > best[0]):
            best = (v, fc / k)
    found = best is not None
    fm = best[1] if found else mains

    def on_component(c):
        """Name of the fundamental / harmonic whose lobe the lobe at c overlaps, or ''."""
        if not taken[max(0, c - L):c + L + 1].any():
            return ""
        if fund[max(0, c - L):c + L + 1].any():
            return "on the fundamental"
        return f"on H{max(2, int(round(c * df / f0)))}"

    lines = []
    for k in range(1, n_mains + 1):
        f = k * fm
        c = int(round(f / df))
        if f > f_high + 0.5 * df:
            lines.append(MainsLine("hum", k, f, False, note="above the band"))
        elif not usable(c):
            lines.append(MainsLine("hum", k, f, False, note="too close to DC: longer record"
                                   if c - L <= L else "above Nyquist"))
        elif on_component(c):
            lines.append(MainsLine("hum", k, f, False, note=on_component(c)))
        else:
            v, ul = level(c)
            lines.append(MainsLine("hum", k, f, True, v, ul))
    for k in [s * j for j in range(1, n_sb + 1) for s in (-1, 1)]:
        f = f0 + k * fm
        c = int(round(f / df))
        if f <= 0 or not usable(c) or f > f_high + 0.5 * df:
            lines.append(MainsLine("sideband", k, f, False, note="outside the band"))
            continue
        hit = on_component(c)
        if hit:
            lines.append(MainsLine("sideband", k, f, False, note=hit + ": the record is "
                                   "too short to separate it"))
            continue
        v, ul = level(c)
        km = int(round(f / fm))
        note = (f"may include hum at {km} × mains ({km * fm:.0f} Hz)"
                if km >= 1 and abs(f - km * fm) <= lobe_bins * df else "")
        lines.append(MainsLine("sideband", k, f, True, v, ul, note))
    return found, (fm if found else float("nan")), lines


LEAK_LIMIT = 0.1          # window leakage above 10 % of the measured power (0.4 dB): flagged


def choose_record(fs, record_length, n_max, df_target=DF_TARGET):
    """Record length for automatic acquisition (B2): at least `record_length`, doubled
    until the bin width fs/n is at most df_target, but not above n_max (the instrument's
    longest record). Narrow bins keep mains sidebands (f0 +/- 50 / 100 Hz) out of the
    fundamental and harmonic lobes."""
    n = int(record_length)
    while fs / n > df_target and n * 2 <= n_max:
        n *= 2
    return min(n, int(n_max))


# --------------------------------------------------------------------------- #
# Acquisition planning
# --------------------------------------------------------------------------- #
def choose_acquisition(f0, n_harmonics, record_length, max_rates, nyq_margin=1.25,
                       t_target=0.5, min_bins=40):
    """Pick (resolution, sample_rate) for a distortion (FFT) measurement.

    max_rates   {resolution_bits: max sample rate} as read from the instrument.
    The highest harmonic must sit at or below Nyquist / nyq_margin, i.e.
    fs >= 2 * nyq_margin * N * f0. The highest resolution that allows this wins.
    Within that, fs is chosen for a capture of about t_target seconds, but kept
    low enough that the fundamental is at least `min_bins` bins from DC.

    The rate is on a half-integer multiple of f0 (fs/f0 = k + 1/2), not an integer
    one: at fs = 25*f0 every alias of Hn lands exactly on H(25-n), so a real 4 % H23
    at 230 kHz was reported as H2 = THD (review DSP4-1).

    Returns (bits, fs, ok); ok is False if even the fastest setting can't reach
    the highest harmonic (then the fastest rate is used).
    """
    # Integer + 1/2 multiple of f0: an aliased harmonic then lands halfway between
    # two harmonic lobes instead of on a measured one (review DSP4-1).
    need = 2 * nyq_margin * n_harmonics * f0
    half = math.floor(need / f0) + 0.5 if f0 > 0 else need
    if half * f0 < need:
        half += 1
    half_need = half * f0
    ok_res = [b for b in sorted(max_rates, reverse=True) if max_rates[b] >= half_need]
    if not ok_res:
        bits = max(max_rates, key=lambda b: (max_rates[b], b))
        return bits, max_rates[bits], False
    bits = ok_res[0]
    fs = max(half_need, record_length / t_target)
    fs = min(fs, record_length * f0 / min_bins)
    fs = max(fs, half_need)
    # the length/time and bin limits can also land on an exact multiple of f0
    if f0 > 0 and abs(fs / f0 - round(fs / f0)) < 1e-9:
        fs = (math.floor(fs / f0) + 0.5) * f0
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
