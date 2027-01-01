"""
Hum and noise analysis of an amplifier output with no signal (pure numpy, no Qt).

    res = analyze(captures, fs, mains=50)
    res.lines        hum lines at k x mains (k = 1 … n_harmonics), V rms each
    res.hum_rms      all hum lines together (noise under them removed)
    res.noise_rms    noise without the hum lines, unweighted, in the band
    res.total_rms    everything in the band (hum + noise)
    res.a_rms        everything in the band, A-weighted (IEC 61672)

Method
------
Power spectrum with the 7-term Blackman-Harris window (thd_analysis.power_spectrum,
several captures power-averaged), scaled so that summing a line's main lobe gives
its power. The mains frequency is not locked to the HS3's clock, so it is measured:
the strongest of the first three hum lines is located and refined with the
power-weighted centroid of its lobe.

Each hum line is the power in its main lobe minus the noise expected in those bins
(local noise density: median of the neighbouring bins, outside any hum lobe).
A line counts as present when its lobe holds at least 4x the expected noise, and only
if hum was found at 1-3 x mains at all.
"Noise without hum" replaces the lobes of all mains harmonics in the band that are
present (not only the first n_harmonics: rectifier buzz has many) by the local noise.

A-weighting: R_A(f) = 12194² f⁴ / ((f² + 20.6²) sqrt((f² + 107.7²)(f² + 737.9²))
(f² + 12194²)), +2.00 dB so that 1 kHz reads 0 dB; applied to the power per bin.
"""

import math
from dataclasses import dataclass, field

import numpy as np

import thd_analysis as ta

LINE_FACTOR = 4.0          # lobe power / expected noise power for a line to count
# … and for one of the first three to tell the mains frequency. At 40 a hum with peaks 23 dB
# above the floor was "no hum line found" (review HB21-3); below 8 steep noise could pass
MAINS_FACTOR = 8.0
MAINS_RANGE = 0.05         # the mains lies this near the nominal frequency: a small generating
                           # set runs at 62.5 Hz with little load (review HB25-2)
FEW_CODES, FEW_SHARE = 4, 0.999     # see few_steps (review HB19-4)


def a_weight_db(f):
    """IEC 61672 A-weighting in dB (0 dB at 1 kHz)."""
    f = np.asarray(f, dtype=float)
    f2 = f * f
    ra = (12194.0 ** 2 * f2 * f2) / ((f2 + 20.6 ** 2) *
                                    np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) *
                                    (f2 + 12194.0 ** 2))
    with np.errstate(divide="ignore"):
        return 20 * np.log10(ra) + 2.0


def likely_cause(k):
    """What usually causes hum at k x mains in a (tube) amplifier."""
    if k == 1:
        return "heaters (AC), ground loop, magnetic pick-up"
    if k == 2:
        return "rectifier ripple: B+ filtering, filter caps"
    if k % 2 == 1:
        return "power transformer stray field, magnetising current"
    return "ripple harmonics: rectifier buzz, ground return"


@dataclass
class HumLine:
    k: int
    freq: float
    vrms: float                 # noise under the lobe removed (0 if not present)
    present: bool
    floor_vrms: float           # noise expected in the lobe (V rms)
    cause: str = ""
    # a line that is not present may still be up to this large (V rms): it needs an
    # excess of (LINE_FACTOR - 1) x the expected noise to count, so floor_vrms is no
    # upper limit (review HUM-R3-1). For a present line: vrms.
    upper_vrms: float = float("nan")

    @property
    def dbv(self):
        return 20 * math.log10(self.vrms) if self.vrms > 0 else float("-inf")


@dataclass
class HumNoiseResult:
    fs: float
    n_samples: int
    n_averages: int
    df: float
    f_low: float
    f_high: float
    mains_nominal: float
    mains: float                # measured (or nominal if no hum line was found)
    mains_found: bool
    mains_snr: float                  # of the line that told it (0: none found)
    lines: list
    hum_rms: float
    noise_rms: float            # without hum lines, unweighted
    total_rms: float            # hum + noise, unweighted
    a_rms: float                # hum + noise, A-weighted
    a_noise_rms: float          # without hum lines, A-weighted
    dc: float
    peak: float                 # largest |sample| (AC part), V
    freqs: np.ndarray = field(default=None, repr=False)
    spectrum_vrms: np.ndarray = field(default=None, repr=False)

    @property
    def other_mains(self):
        """The hum is that of the other mains frequency than the one set (50 or 60 Hz)."""
        return self.mains_found and abs(self.mains / self.mains_nominal - 1) > MAINS_RANGE

    def mains_note(self):
        """What the figure in mains is when it is not simply measured, or ''."""
        if not self.mains_found:
            return f"no hum found, {self.mains_nominal:g} Hz assumed"
        if self.other_mains:
            return f"Mains is set to {self.mains_nominal:g} Hz on the Amplifier tab: correct it"
        return ""

    def summary(self):
        return [
            ("Mains frequency", self.mains, "Hz"),
            ("Hum (all lines)", self.hum_rms, "V rms"),
            ("Noise without hum, unweighted", self.noise_rms, "V rms"),
            ("Hum + noise, unweighted", self.total_rms, "V rms"),
            ("Hum + noise, A-weighted", self.a_rms, "V rms"),
            ("Noise without hum, A-weighted", self.a_noise_rms, "V rms"),
            ("DC", self.dc, "V"),
            ("Peak (AC)", self.peak, "V"),
            ("Bandwidth low", self.f_low, "Hz"),
            ("Bandwidth high", self.f_high, "Hz"),
            ("Sample rate", self.fs, "Sa/s"),
            ("Record length", self.n_samples, "samples"),
            ("Averages", self.n_averages, ""),
            ("Bin width", self.df, "Hz"),
        ]


def few_steps(captures):
    """Whether a channel's captures hold too few converter codes to measure hum and noise:
    "flat" (one code: no signal, or all of it inside one step), "few" (FEW_CODES of them hold
    FEW_SHARE of the samples: noise below about half a step, and hum of about a step or less)
    or "" (review HB19-4). The figures are then the converter's steps, by where the DC lies
    between two of them: hum read 0 to 1.6 x too large, noise 18 dB too high or none. From 0.6
    step of noise on they are right (hum within 1 %, noise 1 dB). Most captures count, so
    that a pop in one does not hide it."""
    counts = [np.sort(np.unique(x, return_counts=True)[1]) for x in captures]
    if all(len(c) == 1 for c in counts):
        return "flat"
    share = [c[-FEW_CODES:].sum() / c.sum() for c in counts]
    return "few" if np.median(share) >= FEW_SHARE else ""


def _median_correction(n_avg):
    """Mean / median of an averaged noise power bin (Gamma(n_avg)): turns a robust median
    into a mean density, using thd_analysis.gamma_median (exact ln 2 at one capture,
    Choi series above; Wilson–Hilferty was 1.3 % low at 1 and 0.39 % low at 2 averages,
    review DSP4-7, DSP6-5)."""
    return 1.0 / ta.gamma_median(n_avg)


def analyze(x, fs, mains=50.0, n_harmonics=10, f_low=20.0, f_high=20e3, window="bh7"):
    raw = np.atleast_2d(np.asarray(x, dtype=float))
    # one NaN sample used to give NaN results with no error, as thd_analysis.analyze
    # refuses it (review DSP8-4)
    if not np.all(np.isfinite(raw)):
        raise ValueError("The record holds invalid samples (NaN or infinite).")
    dc = float(raw.mean())
    peak = float(np.max(np.abs(raw - raw.mean(axis=1, keepdims=True))))
    pbin, tone, n, n_avg, _s1, _s2 = ta.power_spectrum(raw, window)
    nb = len(pbin)
    df = fs / n
    L = ta.lobe_halfwidth(window) + 1
    if mains / df < 2 * L + 6:
        # the lobes of neighbouring hum lines would overlap: no noise left between them
        raise ValueError(f"Record too short to separate the hum lines: needs at least "
                         f"{(2 * L + 6) / mains:.2f} s ({fs * (2 * L + 6) / mains:.0f} samples "
                         f"at {fs:g} Sa/s).")
    f_high = min(float(f_high), fs / 2)
    k_hi = min(nb - 1, int(math.floor(f_high / df + 1e-9)))
    k_lo = max(L + 1, int(math.ceil(f_low / df - 1e-9)))
    if k_hi <= k_lo:
        raise ValueError("Band too narrow for this record (low edge above high edge).")
    freqs = np.arange(nb) * df
    corr = _median_correction(n_avg)

    # ---- mains frequency: strongest of the first three lines, centroid of its lobe ----
    def lobe_at(f):
        c = int(round(f / df))
        return max(c - L, 1), min(c + L, nb - 1)

    def line_near(mains, ks=(1, 2, 3)):
        """(SNR, mains frequency) of the strongest of the lines ks of a mains near
        this one, or None. Its centre lies within MAINS_RANGE of it: the skirt of a line
        beyond it (Mains set to 50 Hz in a 60 Hz country) read as a mains of 58.1 Hz, with
        most of the hum counted as noise (review HB24-3)."""
        best = None
        for k in ks:
            lo = int(math.floor(k * mains * (1 - MAINS_RANGE) / df))
            hi = int(math.ceil(k * mains * (1 + MAINS_RANGE) / df))
            if hi + L >= nb or lo <= L:
                continue
            c = lo + int(np.argmax(pbin[lo:hi + 1]))
            a, b = max(c - L, 1), min(c + L, nb - 1)
            p = pbin[a:b + 1]
            near = np.r_[pbin[max(a - 6 * L, 1):a], pbin[b + 1:b + 1 + 6 * L]]
            noise = float(np.median(near)) * corr * (b - a + 1) if len(near) else 0.0
            # an empty lobe or noise that is exactly zero (a record quantised to a few LSB, a
            # dead channel) is no line: its centroid would be NaN and its SNR infinite
            if p.sum() <= 0 or noise <= 0:
                continue
            fk = float(np.dot(p, freqs[a:b + 1]) / p.sum())
            snr = p.sum() / noise
            if (math.isfinite(fk) and abs(fk / k / mains - 1) <= MAINS_RANGE
                    and snr > MAINS_FACTOR and (best is None or snr > best[0])):
                best = (snr, fk / k)
        return best

    best, f_mains = line_near(float(mains)), float(mains)
    if best is None:
        # none there: at the other mains frequency? Then the setting is wrong, not the hum
        other = 110.0 - round(mains)            # 50 <-> 60
        if other in (50.0, 60.0) and other / df >= 2 * L + 6:
            # by its first two lines: the fourth of a 47 Hz supply is near the third of 60 Hz
            best = line_near(other, (1, 2))
    found = best is not None
    if found:
        f_mains = best[1]

    # ---- lobes of all mains harmonics up to the band edge (and Nyquist) ----
    lobes = {}
    k = 1
    while True:
        f = k * f_mains
        a, b = lobe_at(f)
        if f > fs / 2 or b >= nb - 1:
            break
        lobes[k] = (a, b)
        k += 1
    in_lobe = np.zeros(nb, dtype=bool)
    for a, b in lobes.values():
        in_lobe[a:b + 1] = True

    def local_density(a, b):
        """Mean noise power per bin around [a, b], outside hum lobes and DC."""
        for span in (8 * L, 20 * L, 60 * L):
            lo, hi = max(a - span, L + 1), min(b + span, nb - 1)
            idx = np.r_[lo:a, b + 1:hi + 1]
            idx = idx[~in_lobe[idx]] if len(idx) else idx
            if len(idx) >= 8:
                return float(np.median(pbin[idx])) * corr
        return float(np.median(pbin[L + 1:])) * corr

    band = slice(k_lo, k_hi + 1)
    wa = 10 ** (a_weight_db(np.maximum(freqs, 1e-9)) / 10)
    lines, hum_p, removed, a_removed = [], 0.0, 0.0, 0.0
    for k, (a, b) in lobes.items():
        nbins = b - a + 1
        p = float(pbin[a:b + 1].sum())
        expect = local_density(a, b) * nbins
        # no line at 1-3 x mains: no hum, so a stray tone at a multiple of the nominal
        # frequency (e.g. 1 kHz = 20 x 50 Hz) is not counted as one
        present = found and p >= LINE_FACTOR * expect
        if present:
            # the part of the lobe inside the band, minus the noise expected there
            ia, ib = max(a, k_lo), min(b, k_hi)
            if ib >= ia:
                excess = float(pbin[ia:ib + 1].sum()) - expect * (ib - ia + 1) / nbins
                # a present line whose lobe is mostly outside the band can have a negative
                # excess inside the band: never subtract it from the noise (DSP7-6)
                exc = max(excess, 0.0)
                a_exc = float(np.dot(pbin[ia:ib + 1], wa[ia:ib + 1])) \
                    - expect / nbins * float(wa[ia:ib + 1].sum())
                hum_p += exc
                removed += exc
                a_removed += max(a_exc, 0.0)
        if k <= n_harmonics:
            vrms = math.sqrt(max(p - expect, 0.0))
            # not present: the measured excess (clamped at 0) plus the excess the test
            # needs. A hum line may still be just under LINE_FACTOR x the noise, so its
            # positive measured excess is included to keep this an upper limit (HUM-R3-1);
            # thd_analysis instead reports sqrt(threshold) alone for a harmonic below its
            # threshold (DSP7-7).
            upper = vrms if present else math.sqrt(max(p - expect, 0.0)
                                                    + (LINE_FACTOR - 1) * expect)
            lines.append(HumLine(k=k, freq=k * f_mains, vrms=vrms if present else 0.0,
                                 present=present, floor_vrms=math.sqrt(expect),
                                 cause=likely_cause(k), upper_vrms=upper))

    total_p = float(pbin[band].sum())
    noise_p = max(total_p - removed, 0.0)
    a_p = float((pbin * wa)[band].sum())
    a_noise_p = max(a_p - a_removed, 0.0)

    return HumNoiseResult(
        fs=fs, n_samples=n, n_averages=n_avg, df=df, f_low=k_lo * df, f_high=k_hi * df,
        mains_nominal=float(mains), mains=f_mains, mains_found=found, lines=lines,
        mains_snr=float(best[0]) if found else 0.0,
        hum_rms=math.sqrt(hum_p), noise_rms=math.sqrt(noise_p), total_rms=math.sqrt(total_p),
        a_rms=math.sqrt(a_p), a_noise_rms=math.sqrt(a_noise_p), dc=dc, peak=peak,
        freqs=freqs, spectrum_vrms=tone)


# --------------------------------------------------------------------------- #
# Simulated amplifier output (tests and the Simulate mode)
# --------------------------------------------------------------------------- #
SIM_HUM = {1: 1.5e-3, 2: 2.5e-3, 3: 0.4e-3, 4: 0.3e-3, 5: 0.15e-3, 6: 0.12e-3, 8: 0.05e-3}


def synth(fs, n, mains=50.03, hum=None, noise_rms=150e-6, scale=1.0, rng=None):
    """A tube-amp output with no signal: hum lines (V rms per harmonic of mains),
    white noise (V rms over 0 … fs/2), a little 1/f noise."""
    rng = np.random.default_rng() if rng is None else rng
    hum = SIM_HUM if hum is None else hum
    t = np.arange(n) / fs
    x = rng.normal(0.0, noise_rms * scale, n)
    pink = np.cumsum(rng.normal(0.0, 1.0, n))
    pink -= np.convolve(pink, np.ones(256) / 256, mode="same")      # crude 1/f below ~fs/256
    x += pink * noise_rms * scale * 0.02
    for k, v in hum.items():
        x += math.sqrt(2) * v * scale * np.cos(2 * np.pi * k * mains * t + rng.uniform(0, 2 * np.pi))
    return x
