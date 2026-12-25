"""
Two-tone intermodulation distortion (IMD), pure numpy.

SMPTE / DIN  a low tone f1 and a high tone f2 at 4:1. Products f2 ± n·f1 (n = 1 … 4) modulate the
             high tone. Per order (n = 1 is 2nd order, n = 2 3rd, …)
                 d(n+1) = (|V(f2 − n·f1)| + |V(f2 + n·f1)|) / |V(f2)|
             total = √(Σ d²) (SMPTE RP120 / IEC 60268-3) and the arithmetic sum. 2·f1 and 3·f1
             (harmonics of the low tone: output-transformer saturation) are reported against f1.
CCIF / DFD   two high tones of equal level, f2 − f1 = 1 kHz. Difference-frequency products
                 d2 = V(f2 − f1),  d3 = V(2f1 − f2) + V(2f2 − f1),  d5 = V(3f1 − 2f2) + V(3f2 − 2f1)
             IEC 60268 DFD relative to the sum of both tones (= twice one tone); CCIF/ITU relative
             to one tone, 6.02 dB higher.
Multitone    27 tones of equal level, linearly spaced from about 36 Hz to 17 kHz (at the
             HS3's 3.125 MHz generator rate; only 2 lie below 1.8 kHz), all on odd multiples
             of the buffer's frequency step. The counts come from a 3-sum-free set (no count is
             a+b−c or 3a of the counts), so difference-frequency third-order products and
             3a harmonics never land on a tone bin. Every product of a periodic signal also
             sits on that grid: the even-order products (sum or difference of two odd
             multiples) on even multiples, the odd-order ones on odd multiples between the
             tones. The power on the empty grid points, less the noise measured just beside
             them, is the total distortion (TD), split into even and odd order; the noise
             in the band is reported on its own. All relative to the total power of the
             tones.

The generator plays a buffer holding whole numbers of cycles of both tones, from the same clock
as the scope, so every component sits exactly on a known frequency. Each capture starts at an
arbitrary point of the buffer: a time shift τ turns a component at a·f1 + b·f2 by
a·Δφ1 + b·Δφ2, where Δφ1, Δφ2 are the shifts of the two tones themselves. Undoing that rotation
lines the captures up, so they can be averaged as complex numbers: noise and hum (not locked to
the tones) average out, the products stay.
"""

import math

import numpy as np

SIGNIFICANCE = 3.0          # a product must exceed this many standard errors to count

METHODS = {
    # key: (label, f1, f2, amplitude ratio f1 : f2)
    "smpte": ("SMPTE (60 Hz + 7 kHz, 4:1)", 60.0, 7000.0, 4.0),
    "din": ("DIN (250 Hz + 8 kHz, 4:1)", 250.0, 8000.0, 4.0),
    "ccif": ("CCIF / DFD (19 + 20 kHz, 1:1)", 19000.0, 20000.0, 1.0),
    # the 27 tones are linearly spaced 36 Hz – 17 kHz since FHI4-1, not 1/3 octave over
    # 20 Hz – 20 kHz as this label said (review DSP8-2); f1, f2 stay the plan's limits
    "multitone": ("Multitone (27 tones, 36 Hz – 17 kHz)", 20.0, 20000.0, None),
}

# labels of older versions, so saved settings files still select the same method
# (review DSP8-2)
OLD_LABELS = {"Multitone (20 Hz – 20 kHz, 1/3 octave)": METHODS["multitone"][0]}

# the figure that sums up a method (IMD vs power)
MAIN = {"smpte": "total", "din": "total", "ccif": "total", "multitone": "td"}


def kind(method):
    if method == "multitone":
        return "multitone"
    return "ccif" if method == "ccif" else "smpte"


# --------------------------------------------------------------------------- #
# Stimulus
# --------------------------------------------------------------------------- #
MAINS_CLEAR_HZ = 4.5        # 6 bins of the 0.745 Hz IMD record: past the BH4 main lobe (±4)
MAINS_ORDERS = 4            # f1 … 4·f1: the offsets of f2 ± n·f1, and 2·f1, 3·f1


def mains_gap(f, mains, orders=MAINS_ORDERS):
    """Smallest distance (Hz) of f, 2·f … orders·f from a harmonic of the mains."""
    return min(abs(n * f - mains * round(n * f / mains)) for n in range(1, orders + 1))


def plan(f1, f2, fa, n_buf, mains=None):
    """Whole numbers of cycles in a buffer of n_buf samples played at fa: (c1, c2, f1 actual,
    f2 actual). The actual frequencies are c·fa / n_buf.

    mains: the supply frequency. The products must not share a window main lobe with a mains
    harmonic: neither with the hum and ripple lines themselves nor with the supply's sidebands
    of a tone (tone ± k·mains). Both are met when the offsets of the products from the tones
    and from 0 Hz clear every mains harmonic by MAINS_CLEAR_HZ:
      a low tone (SMPTE, DIN): f1 … 4·f1 (the offsets of f2 ± n·f1, and 2·f1, 3·f1). On the
        11.92 Hz buffer grid SMPTE's f1 is 59.60 Hz, 0.4 Hz (0.53 bin) from 60 Hz mains (review
        DSP9-3), and DIN's 250.34 Hz is 0.34 Hz from 5 × 50 Hz, its 2·f1 … 4·f1 0.7 … 1.4 Hz
        from 500 … 1000 Hz (review DSP10-2). f1 then moves to the nearest count that clears:
        71.53 Hz for SMPTE on 60 Hz mains (11.5 Hz clear), 214.58 Hz for DIN on 50 Hz mains
        (6.3 Hz clear); f2 stays.
      two high tones (CCIF): f2 − f1 and 2·(f2 − f1) (the d2 product itself, and the offsets
        of d3, d5 from the tones). 1001.36 Hz is 1.36 Hz from 20 × 50 Hz, so on 50 Hz mains
        f2 moves one count down to 19 991.40 Hz (f2 − f1 = 989.44 Hz, 10.6 Hz clear; review
        DSP10-2); f1 stays.
    SMPTE on 50 Hz mains (9.6 Hz clear), DIN and CCIF on 60 Hz mains (10.3 and 18.6 Hz) are
    clear as they are and do not change."""
    c1 = max(1, int(round(f1 * n_buf / fa)))
    c2 = max(1, int(round(f2 * n_buf / fa)))
    step = fa / n_buf
    if mains and mains > 0:
        if f2 - f1 >= f1:
            # a low tone: its multiples are the products' offsets (SMPTE, DIN)
            if mains_gap(c1 * step, mains) < MAINS_CLEAR_HZ:
                span = max(8, c1 // 2)
                for c in sorted(range(max(1, c1 - span), c1 + span + 1),
                                key=lambda k: (abs(k * step - f1), -k)):
                    if c != c2 and mains_gap(c * step, mains) >= MAINS_CLEAR_HZ:
                        c1 = c
                        break
        elif c2 > c1 and mains_gap((c2 - c1) * step, mains, orders=2) < MAINS_CLEAR_HZ:
            # two high tones: the difference frequency is the d2 product and the offset of
            # the odd-order ones (CCIF)
            span = max(8, (c2 - c1) // 2)
            for c in sorted(range(max(c1 + 1, c2 - span), c2 + span + 1),
                            key=lambda k: (abs(k * step - f2), -k)):
                if mains_gap((c - c1) * step, mains, orders=2) >= MAINS_CLEAR_HZ:
                    c2 = c
                    break
    if c2 == c1:
        c2 += 1
    return c1, c2, c1 * fa / n_buf, c2 * fa / n_buf


def peak_equivalent(amps, crest=None):
    """The output peak the tab's level stands for, from the tones' peak amplitudes at the
    output (V pk): the power of a sine with this peak is the "equivalent sine" power. Two
    tones (crest None): |V(f1)| + |V(f2)|, the peak they reach together (the buffer has its
    peak where both are at theirs). Multitone: the tones' rms × the crest factor of the
    played buffer. For a flat amplifier both equal the gain × the generator peak, the level
    the tab sets from the reference tone; with more gain at f1 than at f2 they are higher
    (review HIS10-2)."""
    a = np.abs(np.asarray(amps, dtype=complex))
    if crest is None:
        return float(a[0] + a[1])
    return float(math.sqrt(float(np.sum(a * a)) / 2) * crest)


def two_tone_buffer(c1, c2, ratio, n_buf):
    """One buffer of the two-tone signal, normalised to a peak of exactly 1. Returns
    (samples, a1, a2): the peak amplitudes of the two tones in that normalised signal."""
    k = np.arange(n_buf)
    x = ratio * np.cos(2 * np.pi * c1 * k / n_buf) + np.cos(2 * np.pi * c2 * k / n_buf)
    peak = float(np.max(np.abs(x)))
    return x / peak, ratio / peak, 1.0 / peak


# --------------------------------------------------------------------------- #
# Components
# --------------------------------------------------------------------------- #
def components(method, f1, f2):
    """[(label, a, b)]: the components at a·f1 + b·f2 to measure, the two tones first."""
    comps = [("f1", 1, 0), ("f2", 0, 1)]
    if kind(method) == "smpte":
        comps += [("2·f1", 2, 0), ("3·f1", 3, 0)]
        for n in range(1, 5):
            comps += [(f"f2−{n}·f1" if n > 1 else "f2−f1", -n, 1),
                      (f"f2+{n}·f1" if n > 1 else "f2+f1", n, 1)]
    else:
        comps += [("f2−f1", -1, 1), ("2f1−f2", 2, -1), ("2f2−f1", -1, 2),
                  ("3f1−2f2", 3, -2), ("3f2−2f1", -2, 3)]
    return comps


def bh4(n):
    a = (0.35875, 0.48829, 0.14128, 0.01168)
    k = np.arange(n) * (2 * np.pi / n)
    return a[0] - a[1] * np.cos(k) + a[2] * np.cos(2 * k) - a[3] * np.cos(3 * k)


def phasors(x, fs, freqs, window=None):
    """Complex peak amplitudes of x at the given frequencies (Blackman-Harris windowed DFT
    at exactly those frequencies, so no bin grid is needed)."""
    n = len(x)
    w = bh4(n) if window is None else window
    t = np.arange(n) / fs
    xw = np.asarray(x, dtype=float) * w
    scale = 2.0 / w.sum()
    return np.array([scale * np.dot(xw, np.exp(-2j * np.pi * f * t)) for f in freqs])


def align(per_capture, comps, timing=None):
    """Rotate every capture's phasors onto the first capture's time base. per_capture: list of
    arrays in the order of comps (f1, f2 first). timing: the captures whose tone phases give
    the time shifts (default per_capture itself); pass the other channel's to put both
    channels on one time base."""
    ab = np.array([(a, b) for _, a, b in comps], dtype=float)
    timing = per_capture if timing is None else timing
    p0 = timing[0]
    out = []
    for p, q in zip(per_capture, timing):
        d1 = np.angle(q[0]) - np.angle(p0[0])
        d2 = np.angle(q[1]) - np.angle(p0[1])
        out.append(p * np.exp(-1j * (ab[:, 0] * d1 + ab[:, 1] * d2)))
    return out


FLAT_TOL = 0.02     # gain at f1 and f2 within 2 % (0.17 dB, 1.1°): flat in between


def gain_flat(out_mean, in_mean):
    """True when the complex gain at f1 and at f2 agree within FLAT_TOL. 2·f1 and 3·f1 lie
    between them, so the gain there is then known too: an LF corner moves f1 more than
    2·f1, an HF one f2 more than 3·f1 (review DSP8-3)."""
    h1 = out_mean[0] / in_mean[0]
    h2 = out_mean[1] / in_mean[1]
    return bool(abs(h1 / h2 - 1) <= FLAT_TOL)


def subtract_input(comps, out_mean, out_se, in_mean, in_se):
    """Reference mode (SMPTE / DIN): take the products already present at the amplifier input
    (the generator's own IMD) out of the output. Each input product reaches the output with the
    amplifier's gain at its frequency; the sidebands of f2 lie within ±4·f1 of it, so the gain at
    f2 (output ÷ input, complex) stands for theirs.

    2·f1 and 3·f1 are taken out only when the gain is flat from f1 to f2 (gain_flat), else
    left as measured, generator's harmonics included: the gain there is not measured, and the
    gain at f1 used for them before is off in phase near a low-frequency corner (f_L 20 Hz,
    f1 60 Hz: 18.4° at f1 against 9.5° at 2·f1), so the generator's harmonics were taken out
    only to 8–15 % (review DSP8-3). They are not part of the IMD figures."""
    h1 = out_mean[0] / in_mean[0]
    h2 = out_mean[1] / in_mean[1]
    flat = gain_flat(out_mean, in_mean)
    m, se = out_mean.copy(), out_se.copy()
    for i, (_, a, b) in enumerate(comps):
        if i < 2 or (b == 0 and not flat):
            continue
        h = h2 if b != 0 else h1
        m[i] = out_mean[i] - h * in_mean[i]
        se[i] = math.hypot(out_se[i], abs(h) * in_se[i])
    return m, se


def average(aligned):
    """Mean phasor and standard error per component (0 for one capture)."""
    v = np.array(aligned)
    m = v.mean(axis=0)
    if len(v) < 2:
        return m, np.zeros(len(m))
    se = np.sqrt(np.sum(np.abs(v - m) ** 2, axis=0) / (len(v) - 1) / len(v))
    return m, se


FALSE_MEASURED = 0.00135     # share of pure-noise products that may read "measured"


def significance(n):
    """Standard errors a product must exceed with n captures averaged. The scatter comes from
    the same n captures, so for noise |mean|²/SE² follows F(2, 2(n−1)), not χ²: a fixed 3 SE
    let 1.6 % of noise products through at n = 4 (about 1 IMD result in 4 then showed a
    false "measured" product). k = 27 at n = 2, 4.9 at 4, 3.3 at 8, 2.6 for many captures.
    As crosstalk_tab.significance."""
    return math.sqrt((n - 1) * (FALSE_MEASURED ** (-1 / (n - 1)) - 1))


def magnitudes(mean, se, n=None):
    """|value| per component, and whether it is clearly above its noise. A component in the
    noise gets k × standard error, an upper limit: k = significance(n) for n captures, or
    SIGNIFICANCE when n is not given.

    With one capture there is no scatter to test against (se = 0), so no product can be
    called measured: it used to read every product, noise included, as measured because
    |m| < 3·0 was never true (review DSP4-4)."""
    k = significance(n) if n and n > 1 else SIGNIFICANCE
    single = n is not None and n < 2
    mags, ok = [], []
    for m, s in zip(mean, se):
        if single:
            mags.append(abs(m))                 # shown as an upper limit (no scatter)
            ok.append(False)
        elif s > 0 and abs(m) < k * s:
            mags.append(k * s)
            ok.append(False)
        else:
            mags.append(abs(m))
            ok.append(True)
    return np.array(mags), np.array(ok)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def pct(x):
    return 100.0 * x


def db(x):
    return 20 * math.log10(max(x, 1e-15))


def results(method, comps, mags, ok):
    """Named results (ratios, not %): see the module docstring. Each value comes with a flag:
    True = measured, False = upper limit (one of its products is in the noise)."""
    m = {lab: (v, o) for (lab, _, _), v, o in zip(comps, mags, ok)}
    out = {}
    if kind(method) == "smpte":
        v2 = m["f2"][0]
        orders = []
        for n in range(1, 5):
            lo = m["f2−f1" if n == 1 else f"f2−{n}·f1"]
            hi = m["f2+f1" if n == 1 else f"f2+{n}·f1"]
            d = (lo[0] + hi[0]) / v2
            out[f"d{n + 1}"] = (d, lo[1] and hi[1])
            orders.append(d)
        # an order in the noise enters the sums at its upper limit, so the sums are upper
        # limits too unless every order is measured
        measured = all(out[f"d{n + 1}"][1] for n in range(1, 5))
        out["total"] = (math.sqrt(sum(d * d for d in orders)), measured)
        out["arith"] = (sum(orders), measured)
        v1 = m["f1"][0]
        out["2f1"] = (m["2·f1"][0] / v1, m["2·f1"][1])
        out["3f1"] = (m["3·f1"][0] / v1, m["3·f1"][1])
    else:
        ref = m["f1"][0] + m["f2"][0]           # IEC: re the sum of both tones
        d2 = m["f2−f1"]
        d3 = (m["2f1−f2"][0] + m["2f2−f1"][0], m["2f1−f2"][1] and m["2f2−f1"][1])
        d5 = (m["3f1−2f2"][0] + m["3f2−2f1"][0], m["3f1−2f2"][1] and m["3f2−2f1"][1])
        out["d2"] = (d2[0] / ref, d2[1])
        out["d3"] = (d3[0] / ref, d3[1])
        out["d5"] = (d5[0] / ref, d5[1])
        tot = math.sqrt(d2[0] ** 2 + d3[0] ** 2 + d5[0] ** 2) / ref
        out["total"] = (tot, d2[1] and d3[1] and d5[1])     # upper limit as for SMPTE
        out["ccif_d2"] = (2 * d2[0] / ref, d2[1])  # re one tone: 6.02 dB higher
    return out


def spectrum(captures, fs):
    """Power-averaged Blackman-Harris spectrum: (frequencies, peak amplitude per bin)."""
    n = len(captures[0])
    w = bh4(n)
    acc = np.zeros(n // 2 + 1)
    for x in captures:
        acc += np.abs(np.fft.rfft(np.asarray(x, dtype=float) * w)) ** 2
    amp = np.sqrt(acc / len(captures)) * 2.0 / w.sum()
    return np.fft.rfftfreq(n, 1.0 / fs), amp


# --------------------------------------------------------------------------- #
# Multitone
# --------------------------------------------------------------------------- #
ENBW_BH4 = 2.0044           # equivalent noise bandwidth of the 4-term Blackman-Harris, in bins
MAINLOBE = 4                # its main lobe: +/- 4 bins

# Bose-Chowla Sidon set of order 27 (exponents in Z_728): all 27 cycle counts derived from
# it are odd, no count is a+b-c of the counts and no count is 3a. A difference-frequency
# third-order product or a 3a harmonic therefore never lands on a tone bin, where it would
# be taken for part of the linear tone and lost from the distortion (review FHI4-1:
# log-spaced counts had 9 = 3*3, 11 = 2*3+5, 21 = 3*7; a pure cubic read TD 0.188 % where
# 0.358 % was present).
BOSE27 = (2, 32, 78, 102, 103, 122, 180, 207, 229, 260, 268, 294, 303, 332, 335,
          392, 474, 511, 553, 566, 647, 661, 697, 709, 713, 715, 720)


def multitone_plan(fa, n_buf, f_lo=20.0, f_hi=20000.0, per_octave=3):
    """Buffer cycle counts of the tones: odd counts spanning f_lo … f_hi at the buffer's
    step fa / n_buf, from a 3-sum-free set (no count = a+b-c or 3a of the counts), so the
    difference-frequency third-order products and the 3a harmonics never land on a tone
    bin (review FHI4-1)."""
    step = fa / n_buf
    lo = max(1, math.ceil(f_lo / step))
    hi = int(f_hi / step)
    # even scale factor and odd offset keep every count odd; the affine map preserves the
    # Sidon property. The offset is chosen so the lowest tone just clears f_lo.
    base = lo - 2 * min(BOSE27)
    first = base if base % 2 else base + 1
    for c in range(first, first + 40, 2):
        counts = sorted(x for x in (2 * a + c for a in BOSE27) if lo <= x <= hi)
        if len(counts) < 2:
            continue
        tones = set(counts)
        if any(3 * x in tones for x in counts):
            continue
        return counts
    return []


def multitone_buffer(counts, n_buf, tries=64, seed=1):
    """One buffer of equal tones at the given cycle counts, phases picked (fixed seed, so
    every run plays the same signal) for the lowest crest factor among `tries` random sets.
    Normalised to a peak of exactly 1. Returns (samples, tone amplitude, crest factor)."""
    rng = np.random.default_rng(seed)
    spec = np.zeros(n_buf // 2 + 1, complex)
    best = None
    for _ in range(tries):
        spec[:] = 0
        spec[counts] = np.exp(1j * rng.uniform(0, 2 * np.pi, len(counts)))
        x = np.fft.irfft(spec, n_buf)
        peak = float(np.max(np.abs(x)))
        crest = peak / float(np.sqrt(np.mean(x * x)))
        if best is None or crest < best[2]:
            best = (x, peak, crest)
    x, peak, crest = best
    amp = 2.0 / n_buf / peak                # one tone's peak in the normalised signal
    return x / peak, amp, crest


def _gamma_quantile(shape, z):
    """Upper quantile / mean of a Gamma with this shape (Wilson-Hilferty)."""
    return max(0.0, 1 - 1 / (9 * shape) + z * math.sqrt(1 / (9 * shape))) ** 3


def median_to_mean(n_avg):
    """Mean / median of a Gamma(n_avg) noise-power bin (the noise density is a median).
    At one record the exact value is ln 2; the Wilson-Hilferty form used before was 0.9 %
    low (review DSP4-7)."""
    if n_avg <= 1:
        return math.log(2.0)
    return 1 - 1 / (3 * n_avg) + 0.02 / n_avg ** 2


def multitone_results(power, fs, fa, n_buf, counts, n_avg, mains=50.0, f_lo=20.0,
                      f_hi=20000.0):
    """Analyse a power-averaged spectrum of the multitone signal.

    power   mean |X|^2 per bin of the Blackman-Harris spectrum, scaled to peak amplitude^2
            (so a tone of peak a on its bin reads a^2)
    Returns a dict: res (named ratios with 'measured' flags, as results()), tone_f,
    tone_amp, prod_f, prod_amp, prod_sig (bins clearly above the noise), noise_amp (per
    product bin), ref (mean tone amplitude), crest-independent figures for the table."""
    from thd_analysis import _norm_quantile
    n = 2 * (len(power) - 1)
    dbin = fs / n
    m = n * fa / (fs * n_buf)               # FFT bins per buffer step
    M = int(round(m))
    if M < 2 * MAINLOBE + 4 or abs(m - M) > 1e-6:
        raise ValueError(f"the record does not hold whole buffers ({m:.4f} bins per step)")
    step = fa / n_buf
    f_hi = min(f_hi, 0.45 * fs)
    g_lo, g_hi = max(1, math.ceil(f_lo / step)), int(f_hi / step)
    tones = set(counts)
    # noise per bin: median of the bins between grid points, clear of the main lobes
    offs = np.arange(MAINLOBE + 2, M - MAINLOBE - 1)
    gaps = (np.arange(g_lo - 1, g_hi + 1)[:, None] * M + offs[None, :])
    gaps = gaps[(gaps > 0) & (gaps < len(power))]
    gap_p = power[gaps]
    # median of a gamma(n_avg) sample, relative to its mean
    med_corr = median_to_mean(n_avg)

    def noise_at(b):
        w = 8 * M
        sel = gap_p[np.abs(gaps - b) <= w]
        return float(np.median(sel)) / med_corr if len(sel) else 0.0

    hum = [k * mains for k in range(1, 41)] if mains and mains > 0 else []
    tone_f, tone_amp, prod_f, prod_p, prod_n, prod_even = [], [], [], [], [], []
    floor_b, floor_p = [], []
    t_pow = 0.0
    excluded = 0
    for g in range(g_lo, g_hi + 1):
        b = g * M
        if b >= len(power):
            break
        nb = noise_at(b)
        floor_b.append(b)
        floor_p.append(nb)
        if g in tones:
            a2 = max(power[b] - nb, 0.0)
            tone_f.append(g * step)
            tone_amp.append(math.sqrt(a2))
            t_pow += a2 / 2
            continue
        if any(abs(g * step - h) < (MAINLOBE + 1) * dbin for h in hum):
            excluded += 1                   # a hum line sits on this grid point
            continue
        prod_f.append(g * step)
        prod_p.append(float(power[b]))
        prod_n.append(nb)
        prod_even.append(g % 2 == 0)
    prod_p, prod_n = np.array(prod_p), np.array(prod_n)
    prod_even = np.array(prod_even, bool)
    # a product bin is marked above the (1 - 0.005 / bins) quantile of its noise: a Gamma
    # whose relative variance adds the bin's own (1 / n_avg) and that of the median it is
    # compared with (about 1.44^2 / its independent bins / n_avg)
    n_ind = (16 + 1) * len(offs) / ENBW_BH4
    rel_var = (1 + 1.443 ** 2 / n_ind) / n_avg
    z = _norm_quantile(1 - 0.005 / max(1, len(prod_p)))
    q = _gamma_quantile(1 / rel_var, z)
    prod_sig = prod_p > q * prod_n
    d = (prod_p - prod_n) / 2               # rms^2 per grid point, noise taken out
    sd = prod_n / 2 * math.sqrt(rel_var)    # its scatter (noise only)
    out = {}
    t_pow = max(t_pow, 1e-30)
    for key, sel in (("td", np.ones(len(d), bool)), ("even", prod_even),
                     ("odd", ~prod_even)):
        tot, err = float(d[sel].sum()), float(math.sqrt(np.sum(sd[sel] ** 2)))
        ok = tot > SIGNIFICANCE * err
        out[key] = (math.sqrt(max(tot, 0.0) / t_pow) if ok else
                    math.sqrt(SIGNIFICANCE * err / t_pow), bool(ok))
    # noise in the band: the noise floor (medians, so hum lines do not count) over every
    # bin, the window's ENBW taken out. Hum is measured on the Hum & noise tab.
    band = np.flatnonzero((np.arange(len(power)) * dbin >= f_lo) &
                          (np.arange(len(power)) * dbin <= f_hi))
    n_pow = float(np.interp(band, floor_b, floor_p).sum()) / 2 / ENBW_BH4 if floor_b else 0.0
    out["noise"] = (math.sqrt(n_pow / t_pow), True)
    # an upper limit on TD stays an upper limit when the noise is added (before, TD was
    # set to 0, so TD+N looked measured and the '<' marker was lost; review DSP4-6)
    td, td_ok = out["td"]
    raw = math.sqrt(max(float(d.sum()), 0.0) / t_pow)       # as read, also in the noise
    out["tdn"] = (math.sqrt(td * td + n_pow / t_pow), td_ok)
    ref = float(np.mean(tone_amp)) if tone_amp else 1.0
    return dict(res=out, td_raw=raw, tone_f=np.array(tone_f), tone_amp=np.array(tone_amp),
                prod_f=np.array(prod_f), prod_amp=np.sqrt(np.maximum(prod_p, 0)),
                prod_sig=prod_sig, noise_amp=np.sqrt(prod_n), ref=ref,
                tone_rms=math.sqrt(t_pow), excluded=excluded, n_prod=len(prod_p))
