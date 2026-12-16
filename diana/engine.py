"""
DiAna-style averaging distortion analysis. Pure numpy: no GUI, no hardware.

Per capture (path B, separate or unknown clocks):
  windowed DC -> spectral-peak frequency -> golden-section fine search
  (+ Gauss-Newton polish) -> complex harmonic amplitudes in two passes ->
  align to the fundamental's phase -> THD+N / noise / folded residual.
Over captures: average the aligned complex harmonics; decide per harmonic with
a significance margin whether it is really there; THD from the found ones only.
Two-channel reference mode cancels the source's own distortion.
"""

import math
from dataclasses import dataclass, field

import numpy as np

try:
    from . import config
except ImportError:                      # imported as a top-level module
    import config                        # type: ignore

TWO_PI = 2.0 * math.pi


class MeasureError(Exception):
    """The capture can't be measured right (too few periods, no harmonic, tiny signal)."""


# --------------------------------------------------------------------------- #
# basics
# --------------------------------------------------------------------------- #
_WIN = {}


def bh4(N):
    """4-term Blackman-Harris window (periodic), its sum S and sum of squares."""
    w = _WIN.get(N)
    if w is None:
        t = TWO_PI * np.arange(N) / N
        g = 0.35875 - 0.48829 * np.cos(t) + 0.14128 * np.cos(2 * t) - 0.01168 * np.cos(3 * t)
        w = (g, float(g.sum()), float((g * g).sum()))
        _WIN[N] = w
    return w


def dft_at(x, w):
    """Sum x[n] e^{-i w n} (direct, any w)."""
    n = np.arange(len(x))
    return complex(np.dot(x, np.exp(-1j * w * n)))


def goertzel(x, w):
    """Goertzel recurrence for one (non-integer) frequency; same result as dft_at."""
    coeff = 2.0 * math.cos(w)
    s1 = s2 = 0.0
    for v in x:
        s0 = v + coeff * s1 - s2
        s2, s1 = s1, s0
    # y[N-1] = s1 - e^{-iw} s2 ; X(w) = e^{-iw(N-1)} y[N-1]
    N = len(x)
    y = s1 - complex(math.cos(w), -math.sin(w)) * s2
    return y * complex(math.cos(w * (N - 1)), -math.sin(w * (N - 1)))


def kmax(w, N):
    """Highest harmonic that stays at least 2 bins below Nyquist."""
    return int(math.floor((math.pi - 2.0 * TWO_PI / N) / w))


def margin(n, tests=1, p=config.FOUND_P):
    """Significance margin for |mean|^2 / var(mean) with the variance estimated from n captures:
    noise alone passes with probability p / tests per harmonic, i.e. with probability <= p that
    any of `tests` harmonics is a false find (Bonferroni, review B14). For a complex Gaussian
    mean, P(|m|^2 > t var) = (1 + t / (n - 1))^-(n - 1)."""
    if n < 2:
        return float("inf")
    q = max(1, int(tests)) / p
    return (n - 1) * (q ** (1.0 / (n - 1)) - 1.0)


def limit_db(ratio):
    """20 log10(ratio), never -inf (a ratio of 0 is FLOOR_DB)."""
    if ratio == float("inf"):
        return float("inf")
    if not ratio > 0:                     # 0 or nan
        return config.FLOOR_DB
    return max(20.0 * math.log10(ratio), config.FLOOR_DB)


def fmt_db(v, is_limit=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if v <= config.FLOOR_DB:
        return f"< {config.FLOOR_DB:.0f} dB"
    return f"{'< ' if is_limit else ''}{v:.1f} dB"


def is_clipped(raw, lo, hi, margin_codes=config.CLIP_MARGIN_CODES):
    raw = np.asarray(raw)
    return bool(np.any(raw <= lo + margin_codes) or np.any(raw >= hi - margin_codes))


def _golden_max(f, a, b, iters=28):
    gr = (math.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = f(d)
    return (a + b) / 2


def _harm_dfts(y, z, K, S):
    """c_k = 2 sum y z^k / S for k = 1..K  (z = e^{-i w n}, y already windowed)."""
    c = np.empty(K, complex)
    zk = np.ones_like(z)
    for k in range(K):
        zk = zk * z
        c[k] = 2.0 * np.dot(y, zk) / S
    return c


def _fit(c, z, kset):
    """sum over k in kset of Re(c_k e^{i k w n})."""
    out = np.zeros(len(z))
    zk = np.ones_like(z)
    kmax_ = max(kset) if kset else 0
    for k in range(1, kmax_ + 1):
        zk = zk * z
        if k in kset:
            out += (c[k - 1] * np.conj(zk)).real
    return out


def _dfit_dw(c, z, n):
    """d/dw of sum_k Re(c_k e^{i k w n}) = sum_k -k n Im(c_k e^{ikwn})."""
    out = np.zeros(len(z))
    zk = np.ones_like(z)
    for k in range(1, len(c) + 1):
        zk = zk * z
        out += -k * (c[k - 1] * np.conj(zk)).imag
    return out * n


# --------------------------------------------------------------------------- #
# one capture
# --------------------------------------------------------------------------- #
@dataclass
class Capture:
    w: float                 # rad/sample
    N: int
    K: int
    dc: float
    c: np.ndarray            # complex amplitudes (peak), k = 1..K
    a: np.ndarray            # aligned: a_1 real
    phi1: float
    periods: float
    kmax: int
    thdn: float = float("nan")
    noise: float = float("nan")
    thdn_band: float = None
    noise_band: float = None
    band_ignored: bool = False
    fold_sum: np.ndarray = None
    fold_cnt: np.ndarray = None
    hints: list = field(default_factory=list)


def analyse(x, w=None, K=config.DEFAULT_HARMONICS, fs=None, band=None, lsb=None,
            extras=True, refine=True, fold_bins=config.FOLD_BINS):
    """Measure one record x (volts). w: known frequency in rad/sample (skip the search).
    band: THD+N bandwidth in Hz (needs fs). lsb: volts per A/D step (small-signal check)."""
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    g, S, S2 = bh4(N)
    n = np.arange(N, dtype=np.float64)
    hints = []

    dc0 = float(np.dot(g, x) / S)
    xd = x - dc0
    xw = xd * g
    measured = w is None
    if measured:
        X = np.abs(np.fft.rfft(xw))
        hi = N // 2 - 2
        if hi <= 2:
            raise MeasureError("record too short")
        kp = 2 + int(np.argmax(X[2:hi + 1]))
        b = TWO_PI / N
        w0 = TWO_PI * kp / N
        w = _golden_max(lambda ww: abs(dft_at(xw, ww)), max(w0 - 0.6 * b, 1e-9), w0 + 0.6 * b)

    periods = w * N / TWO_PI
    if periods < config.MIN_PERIODS:
        raise MeasureError(f"only {periods:.1f} periods in the record (need >= 4): "
                           "use a slower sample rate or a longer record")
    km = kmax(w, N)
    if km < 2:
        raise MeasureError("no harmonic below half the sample rate: use a faster sample rate")
    K = int(min(K, km))
    if periods < config.WARN_PERIODS:
        hints.append(f"only {periods:.1f} periods: a longer record or slower rate resolves "
                     "the frequency better")

    def two_pass(w):
        z = np.exp(-1j * w * n)
        c = _harm_dfts(xw, z, K, S)                       # pass 1
        allk = set(range(1, K + 1))
        r = xd - _fit(c, z, allk)                         # pass 2: leakage correction
        rdc = float(np.dot(g, r) / S)
        c = c + _harm_dfts((r - rdc) * g, z, K, S)
        return z, c, dc0 + rdc

    z, c, dc = two_pass(w)

    if measured and refine:
        # Gauss-Newton polish of w on the full real harmonic model (removes the small
        # bias of the |DFT| maximum caused by the fundamental's own image at -w).
        for _ in range(3):
            e = x - dc - _fit(c, z, set(range(1, K + 1)))
            cols = [_dfit_dw(c, z, n - N / 2), np.ones(N)]
            zk = np.ones_like(z)
            for _k in range(K):                       # all harmonic amplitudes are free too
                zk = zk * z
                cols += [zk.real, zk.imag]
            J = np.column_stack(cols)
            Jg = J * g[:, None]
            try:
                d = np.linalg.solve(Jg.T @ J, Jg.T @ e)
            except np.linalg.LinAlgError:
                break
            dw = d[0]
            if not abs(dw) < 0.5 * TWO_PI / N:
                break
            w = w + dw
            z, c, dc = two_pass(w)
            if abs(dw) < 1e-13 * w:
                break

    if lsb is not None and abs(c[0]) < config.MIN_FUND_LSB * lsb:
        raise MeasureError(f"fundamental is only {abs(c[0]) / lsb:.1f} A/D steps: "
                           "use a more sensitive range")

    phi1 = float(np.angle(c[0]))
    k = np.arange(1, K + 1)
    a = c * np.exp(-1j * k * phi1)
    cap = Capture(w=float(w), N=N, K=K, dc=dc, c=c, a=a, phi1=phi1,
                  periods=periods, kmax=km, hints=hints)

    if extras:
        a1rms = abs(c[0]) / math.sqrt(2)
        e1 = x - dc - (c[0] * np.conj(z)).real
        eK = e1 - _fit(c, z, set(range(2, K + 1)))
        # window-weighted rms (= the full-band windowed spectral power): unbiased for
        # noise, and free of the partial-period error a plain rms has on harmonics
        g2 = g * g
        cap.thdn = float(math.sqrt(np.dot(g2, e1 * e1) / S2) / a1rms)
        cap.noise = float(math.sqrt(np.dot(g2, eK * eK) / S2) / a1rms)
        if band and fs and math.isfinite(band):
            f2 = 2 * w * fs / TWO_PI
            if band < f2:
                cap.band_ignored = True
                hints.append("THD+N band lies below the 2nd harmonic: ignored")
            else:
                # clamp above Nyquist first: a huge band must not overflow the product
                kb = N // 2 if band >= 0.5 * fs else \
                    min(int(math.floor(band * N / fs)), N // 2)

                def band_rms(e):
                    E = np.abs(np.fft.rfft(e * g)) ** 2
                    P = E[0] + 2.0 * E[1:kb + 1].sum()
                    if kb == N // 2 and N % 2 == 0:
                        P -= E[kb]          # Nyquist: one bin, not a pair (review DSP9-5)
                    return math.sqrt(P / (N * S2))
                cap.thdn_band = band_rms(e1) / a1rms
                cap.noise_band = band_rms(eK) / a1rms
        ph = w * n + phi1
        bins = np.floor(ph * fold_bins / TWO_PI).astype(np.int64) % fold_bins
        cap.fold_sum = np.bincount(bins, weights=e1, minlength=fold_bins)
        cap.fold_cnt = np.bincount(bins, minlength=fold_bins).astype(float)
    return cap


def analyse_coherent(x, M, K=config.DEFAULT_HARMONICS, fs=None, band=None, lsb=None,
                     fold_bins=config.FOLD_BINS):
    """Path A: the record holds exactly M periods (generator and sampling share a clock and
    f = M fs / N). A rectangular FFT is then exact: every harmonic sits on bin k*M."""
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    if M < config.MIN_PERIODS:
        raise MeasureError(f"only {M} periods in the record (need >= 4)")
    w = TWO_PI * M / N
    km = kmax(w, N)
    if km < 2:
        raise MeasureError("no harmonic below half the sample rate")
    K = int(min(K, km))
    X = np.fft.rfft(x)
    dc = X[0].real / N
    c = 2.0 * X[M * np.arange(1, K + 1)] / N
    if lsb is not None and abs(c[0]) < config.MIN_FUND_LSB * lsb:
        raise MeasureError(f"fundamental is only {abs(c[0]) / lsb:.1f} A/D steps")
    phi1 = float(np.angle(c[0]))
    k = np.arange(1, K + 1)
    cap = Capture(w=w, N=N, K=K, dc=dc, c=c, a=c * np.exp(-1j * k * phi1), phi1=phi1,
                  periods=float(M), kmax=km)
    n = np.arange(N, dtype=np.float64)
    z = np.exp(-1j * w * n)
    a1rms = abs(c[0]) / math.sqrt(2)
    e1 = x - dc - (c[0] * np.conj(z)).real
    eK = e1 - _fit(c, z, set(range(2, K + 1)))
    cap.thdn = float(np.sqrt(np.mean(e1 * e1)) / a1rms)        # whole periods: plain rms is exact
    cap.noise = float(np.sqrt(np.mean(eK * eK)) / a1rms)
    if band and fs and math.isfinite(band):
        if band < 2 * w * fs / TWO_PI:
            cap.band_ignored = True
            cap.hints.append("THD+N band lies below the 2nd harmonic: ignored")
        else:
            kb = N // 2 if band >= 0.5 * fs else \
                min(int(math.floor(band * N / fs)), N // 2)

            def band_rms(e):
                E = np.abs(np.fft.rfft(e)) ** 2
                P = E[0] + 2.0 * E[1:kb + 1].sum()
                if kb == N // 2 and N % 2 == 0:
                    P -= E[kb]              # Nyquist: one bin, not a pair (review DSP9-5)
                return math.sqrt(P / N ** 2)
            cap.thdn_band = band_rms(e1) / a1rms
            cap.noise_band = band_rms(eK) / a1rms
    bins = np.floor((w * n + phi1) * fold_bins / TWO_PI).astype(np.int64) % fold_bins
    cap.fold_sum = np.bincount(bins, weights=e1, minlength=fold_bins)
    cap.fold_cnt = np.bincount(bins, minlength=fold_bins).astype(float)
    return cap


def coherence_error_bins(x, M):
    """How far (in bins) the path-B frequency of x lies from the assumed M periods."""
    cap = analyse(x, K=3, extras=False)
    return cap.w * len(x) / TWO_PI - M


# --------------------------------------------------------------------------- #
# averaging
# --------------------------------------------------------------------------- #
def harmonic_stats(sa, sp, n, ref):
    """Mean, variance of the mean, levels and 'found' for summed aligned amplitudes.
    H2..HK are tested together (margin with Bonferroni over K-1 tests). With one capture the
    noise is unknown: no harmonic is 'found', each is marked tested=False (review B14)."""
    m = sa / n
    P = sp / n
    if n >= 2:
        var = np.maximum(0.0, (P - np.abs(m) ** 2) * n / (n - 1)) / n
    else:
        var = np.full(len(m), np.nan)
    mg = margin(n, len(m) - 1)
    out = []
    for i in range(len(m)):
        k = i + 1
        mag = abs(m[i])
        lvl = limit_db(mag / ref) if ref > 0 else float("nan")
        if n >= 2:
            ndb = limit_db(math.sqrt(var[i]) / ref)
            found = bool(mag ** 2 > mg * var[i]) if k > 1 else True
            lim = ndb + 10 * math.log10(mg)
        else:
            ndb, found, lim = float("nan"), k == 1, float("nan")
        out.append({"k": k, "mean": m[i], "var": float(var[i]), "level_db": lvl,
                    "noise_db": ndb, "limit_db": lim, "found": found, "tested": n >= 2,
                    "phase_deg": math.degrees(np.angle(m[i])),
                    "power_avg_db": limit_db(math.sqrt(P[i]) / ref) if ref > 0 else float("nan")})
    return out


def thd_from_stats(h, n, ref):
    """THD from found harmonics with their noise power removed; else an upper limit.
    One capture: the sum of all harmonic bins, noise included (noise_unknown = True)."""
    if n < 2:
        tot = sum(abs(x["mean"]) ** 2 for x in h[1:])
        return math.sqrt(tot) / ref, False, True            # value, is_limit, noise_unknown
    found = [x for x in h[1:] if x["found"]]
    if found:
        tot = sum(max(0.0, abs(x["mean"]) ** 2 - x["var"]) for x in found)
        return math.sqrt(tot) / ref, False, False
    mg = margin(n, len(h) - 1)
    tot = sum(mg * x["var"] for x in h[1:])
    return math.sqrt(tot) / ref, True, False


class Accumulator:
    """Averages captures of one channel (section 3 of the brief)."""

    def __init__(self, fold_bins=config.FOLD_BINS):
        self.fold_bins = fold_bins
        self.reset()

    def reset(self):
        self.n = 0
        self.K = None
        self.sa = self.sp = None
        self.sw = self.sw2 = 0.0
        self.s_thdn = self.s_noise = self.s_dc = 0.0
        self.s_thdn_b = self.s_noise_b = 0.0
        self.n_band = 0
        self.band_ignored = False
        self.fold_s = np.zeros(self.fold_bins)
        self.fold_c = np.zeros(self.fold_bins)
        self.clipped = 0
        self.skipped = 0
        self.fs = None
        self.hints = []

    def change_reason(self, cap):
        """Why this capture doesn't fit the running average (signal changed), or None."""
        if self.n < 1:
            return None
        mw = self.sw / self.n
        if abs(cap.w - mw) > config.RESTART_FREQ_REL * mw:
            return f"frequency changed by {100 * (cap.w - mw) / mw:+.1f} %"
        m1 = abs(self.sa[0]) / self.n
        if m1 > 0 and abs(abs(cap.a[0]) - m1) > config.RESTART_AMPL_REL * m1:
            return f"amplitude changed by {100 * (abs(cap.a[0]) - m1) / m1:+.0f} %"
        return None

    def add(self, cap, fs=None, a=None):
        a = cap.a if a is None else a
        if self.n == 0:
            self.K = len(a)
            self.sa = np.zeros(self.K, complex)
            self.sp = np.zeros(self.K)
            self.fs = fs
        elif len(a) < self.K:                      # keep only harmonics every capture had
            self.K = len(a)
            self.sa = self.sa[:self.K]
            self.sp = self.sp[:self.K]
        a = a[:self.K]
        self.sa += a
        self.sp += np.abs(a) ** 2
        if self.n == 0:
            self.w0 = cap.w                       # deviations: no float cancellation
        self.sw += cap.w
        self.sw2 += (cap.w - self.w0) ** 2
        self.s_thdn += cap.thdn
        self.s_noise += cap.noise
        self.s_dc += cap.dc
        if cap.thdn_band is not None:
            self.s_thdn_b += cap.thdn_band
            self.s_noise_b += cap.noise_band
            self.n_band += 1
        self.band_ignored = cap.band_ignored
        if cap.fold_sum is not None:
            self.fold_s += cap.fold_sum
            self.fold_c += cap.fold_cnt
        self.hints = list(cap.hints)
        self.n += 1

    def results(self):
        n = self.n
        if n == 0:
            return None
        ref = abs(self.sa[0]) / n
        h = harmonic_stats(self.sa, self.sp, n, ref)
        thd, is_lim, unknown = thd_from_stats(h, n, ref)
        mw = self.sw / n
        dm = mw - self.w0
        sdw = math.sqrt(max(0.0, self.sw2 / n - dm * dm) * n / (n - 1)) if n > 1 else float("nan")
        fs = self.fs or float("nan")
        with np.errstate(invalid="ignore", divide="ignore"):
            resid = np.where(self.fold_c > 0, self.fold_s / np.maximum(self.fold_c, 1), np.nan)
        return {
            "n": n, "clipped": self.clipped, "skipped": self.skipped, "K": self.K,
            "freq": mw * fs / TWO_PI, "freq_std": sdw * fs / TWO_PI,
            "fund_vrms": ref / math.sqrt(2), "dc": self.s_dc / n,
            "thd": thd, "thd_db": limit_db(thd), "thd_is_limit": is_lim,
            "noise_unknown": unknown,
            "thdn": self.s_thdn / n, "thdn_db": limit_db(self.s_thdn / n),
            "noise": self.s_noise / n, "noise_db": limit_db(self.s_noise / n),
            "thdn_band": self.s_thdn_b / self.n_band if self.n_band else None,
            "noise_band": self.s_noise_b / self.n_band if self.n_band else None,
            "band_ignored": self.band_ignored,
            "harmonics": h, "margin": margin(n, self.K - 1), "residual": resid,
            "hints": self.hints,
        }


# --------------------------------------------------------------------------- #
# two-channel reference mode
# --------------------------------------------------------------------------- #
def flat_gains(G1, K, polarity):
    """Model gains G_k for k = 1..K: flat gain with a pure delay, polarity +1 / -1."""
    k = np.arange(1, K + 1)
    if polarity > 0:
        return abs(G1) * np.exp(1j * k * np.angle(G1))
    return -abs(G1) * np.exp(1j * k * np.angle(-G1))


def tone_pair(xA, xB, w):
    """Complex amplitudes (peak) of one tone of known frequency w (rad/sample) in two
    simultaneous records: DC removed, 4-term Blackman-Harris window (any w, any N).
    Used for the device gain at the harmonic frequencies (review B10)."""
    out = []
    for x in (xA, xB):
        x = np.asarray(x, dtype=np.float64)
        N = len(x)
        g, S, _ = bh4(N)
        xd = (x - np.dot(g, x) / S) * g
        n = np.arange(N, dtype=np.float64)
        out.append(complex(2.0 * np.dot(xd, np.exp(-1j * w * n)) / S))
    return out[0], out[1]


def model_gains(G1, K, rel_gains=None):
    """Gains G_k (k = 1..K) used to predict the output's harmonics from the input's:
    G1 times the measured relative gain H_k = G(k f) / G(f) where it is known (finite), else the
    flat-gain model with the polarity from G1's phase. Returns (gains, measured mask)."""
    pol = +1 if abs(np.angle(G1)) <= math.pi / 2 else -1
    gk = flat_gains(G1, K, pol)
    meas = np.zeros(K, bool)
    if rel_gains is not None:
        rg = np.asarray(rel_gains, complex)[:K]
        ok = np.isfinite(rg)
        idx = np.nonzero(ok)[0]
        gk[idx] = G1 * rg[idx]
        meas[idx] = True
    gk[0] = G1
    return gk, meas


@dataclass
class PairCapture:
    A: Capture
    B: Capture
    aA: np.ndarray
    aB: np.ndarray
    G1: complex
    d: dict                 # polarity (+1, -1, 'set') -> complex D_k


def analyse_pair(xA, xB, K=config.DEFAULT_HARMONICS, fs=None, band=None,
                 lsbA=None, lsbB=None, gains=None, M=None, rel_gains=None):
    """A = device input, B = device output. B is measured at A's frequency and rotated
    by A's fundamental phase. gains: optional measured complex G_k (k = 1..K).
    rel_gains: optional measured G(k f) / G(f) (k = 1..K, nan = unknown): d['set'] then uses
    this capture's own G1 times them (model_gains), so a slow gain drift is followed.
    M: coherent periods per record (path A) or None (path B)."""
    if M:
        A = analyse_coherent(xA, M, K=K, fs=fs, band=band, lsb=lsbA)
        B = analyse_coherent(xB, M, K=A.K, fs=fs, band=band, lsb=lsbB)
    else:
        A = analyse(xA, K=K, fs=fs, band=band, lsb=lsbA)
        B = analyse(xB, w=A.w, K=A.K, fs=fs, band=band, lsb=lsbB)
    K = min(A.K, B.K)
    k = np.arange(1, K + 1)
    aA = A.a[:K]
    aB = (B.c[:K] * np.exp(-1j * k * A.phi1))
    G1 = complex(B.c[0] / A.c[0])
    d = {p: aB - flat_gains(G1, K, p) * aA for p in (+1, -1)}
    if rel_gains is not None:
        gk, _ = model_gains(G1, K, rel_gains)
        d["set"] = aB - gk * aA
    elif gains is not None:
        gk = np.asarray(gains, complex)[:K]
        d["set"] = aB - gk * aA
    return PairCapture(A=A, B=B, aA=aA, aB=aB, G1=G1, d=d)


class PairAccumulator:
    def __init__(self, fold_bins=config.FOLD_BINS):
        self.accA = Accumulator(fold_bins)
        self.accB = Accumulator(fold_bins)
        self.reset()

    def reset(self):
        self.accA.reset()
        self.accB.reset()
        self.n = 0
        self.K = None
        self.sd = {}
        self.spd = {}
        self.scross = None
        self.sG = 0j

    def change_reason(self, pc):
        return self.accA.change_reason(pc.A) or self.accB.change_reason(pc.B)

    def add(self, pc, fs=None):
        K = len(pc.aA)
        if self.n == 0:
            self.K = K
            self.sd = {p: np.zeros(K, complex) for p in pc.d}
            self.spd = {p: np.zeros(K) for p in pc.d}
            self.scross = np.zeros(K)
        elif K < self.K:
            self.K = K
            for p in self.sd:
                self.sd[p] = self.sd[p][:K]
                self.spd[p] = self.spd[p][:K]
            self.scross = self.scross[:K]
        K = self.K
        for p in self.sd:
            dp = pc.d[p][:K]
            self.sd[p] += dp
            self.spd[p] += np.abs(dp) ** 2
        self.scross += (pc.d[+1][:K] * np.conj(pc.d[-1][:K])).real
        self.sG += pc.G1
        self.accA.add(pc.A, fs)
        self.accB.add(pc.B, fs, a=pc.aB)
        self.n += 1

    def _var(self, s, sp, n):
        m = s / n
        if n < 2:
            return m, np.full(len(m), np.nan)
        return m, np.maximum(0.0, (sp / n - np.abs(m) ** 2) * n / (n - 1)) / n

    def decide(self, polarity="auto"):
        """Returns (p, basis, info). basis in {set, phase, even, conflict, unclear}."""
        n = self.n
        G = self.sG / n
        phase = math.degrees(np.angle(G))
        ang = abs(phase)
        K = self.K
        ev = np.array([k - 1 for k in range(2, K + 1, 2)])
        mp, vp = self._var(self.sd[+1], self.spd[+1], n)
        mm, vm = self._var(self.sd[-1], self.spd[-1], n)
        info = {"phase_deg": phase, "dP": float("nan"), "varP": float("nan"),
                "rp_plus": float("nan"), "rp_minus": float("nan"), "even_says": 0}
        clear = ratio_ok = lean1 = False
        even_says = 0
        if n >= 2 and len(ev):
            delta = mp[ev] - mm[ev]
            sigma = mp[ev] + mm[ev]
            Pd = (self.spd[+1][ev] + self.spd[-1][ev] - 2 * self.scross[ev]) / n
            Ps = (self.spd[+1][ev] + self.spd[-1][ev] + 2 * self.scross[ev]) / n
            vd = np.maximum(0.0, (Pd - np.abs(delta) ** 2) * n / (n - 1)) / n
            vs = np.maximum(0.0, (Ps - np.abs(sigma) ** 2) * n / (n - 1)) / n
            dP = float(np.sum((delta * np.conj(sigma)).real))
            varP = float(np.sum(np.abs(sigma) ** 2 * vd + np.abs(delta) ** 2 * vs) / 2)
            rpp = float(np.sum(np.maximum(0.0, np.abs(mp[ev]) ** 2 - vp[ev])))
            rpm = float(np.sum(np.maximum(0.0, np.abs(mm[ev]) ** 2 - vm[ev])))
            big, small = max(rpp, rpm), min(rpp, rpm)
            # the residual power must itself be significant (guards the pure-noise case)
            sig = margin(n) * float(np.sum(np.maximum(vp[ev], vm[ev])))
            ratio_ok = big > sig and big >= 2 * small
            even_says = -1 if dP > 0 else +1
            clear = n > 2 and dP * dP > 2 * margin(n) * varP and ratio_ok
            lean1 = ratio_ok and dP * dP > varP
            info.update(dP=dP, varP=varP, rp_plus=rpp, rp_minus=rpm, even_says=even_says)
        if polarity == "measured" and "set" in self.sd:
            return "set", "measured", info
        if polarity in ("normal", "inverting"):
            p = {"normal": +1, "inverting": -1}[polarity]
            return p, "set", info
        if ang <= 45:
            return +1, ("conflict" if clear and even_says == -1 else "phase"), info
        if ang >= 135:
            return -1, ("conflict" if clear and even_says == +1 else "phase"), info
        if clear:
            return even_says, "even", info
        if lean1:
            return even_says, "unclear", info
        return (+1 if ang < 90 else -1), "unclear", info

    def results(self, polarity="auto"):
        n = self.n
        if n == 0:
            return None
        p, basis, info = self.decide(polarity)
        rA = self.accA.results()
        rB = self.accB.results()
        refB = abs(self.accB.sa[0]) / n
        K = self.K
        h = harmonic_stats(self.sd[p], self.spd[p], n, refB)
        G = self.sG / n
        # D_1 is zero by construction; report the output's fundamental there, with the
        # device's phase shift: the angle of the ~1e-17 residual was random (-90.00 in the
        # CSV next to a device phase of -0.0001; review DPF3-7), and it has no noise level
        h[0].update(mean=self.accB.sa[0] / n, level_db=0.0, found=True,
                    phase_deg=math.degrees(np.angle(G)), noise_db=float("nan"),
                    limit_db=float("nan"))
        thd, is_lim, unknown = thd_from_stats(h, n, refB)
        pol = p if p in (+1, -1) else (+1 if abs(np.angle(G)) <= math.pi / 2 else -1)
        return {
            "n": n, "K": K, "polarity": pol, "basis": basis,
            "decided": basis in ("set", "phase", "even", "measured"), "info": info,
            "gain": abs(G), "gain_db": limit_db(abs(G)), "phase_deg": math.degrees(np.angle(G)),
            "harmonics": h, "thd": thd, "thd_db": limit_db(thd), "thd_is_limit": is_lim,
            "noise_unknown": unknown,
            "source": rA, "output": rB,
            "freq": rA["freq"], "freq_std": rA["freq_std"],
        }
