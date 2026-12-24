"""
Analysis for the XY transfer tab (xy_tab.py): the amplifier's transfer curve (output against
input) with the linear part removed, which shows crossover kinks, soft and hard clipping, and
asymmetric (grid-current) flattening. Pure numpy.

  fold()      averages every cycle of a record into one (the generator and the sampling share a
              clock, so the period in samples is exactly fs / f), the tone's phase removed so
              captures can be averaged
  transfer()  lines the input up with the output (the amplifier's phase shift at f, and its
              polarity), fits the gain over 20 … 60 % of the peak (clear of the crossover region
              and of compression), and returns the linear prediction u = gain·input, the output y
              and the deviation e = y − u − offset
  metrics()   incremental gain at the + and − peaks and the smallest one near zero (relative
              to the fitted gain), the deviation at the peaks, the rms deviation and the loop
              width
"""

import math

import numpy as np

FIT_RANGE = (0.2, 0.6)    # gain fitted over this part of the peak (|u| / peak)
PEAK_ZONE = 0.1           # incremental gain over the top 10 % of each peak
ZERO_ZONE = 0.05          # … and over ±5 % of the peak near zero,
ZERO_REACH = 0.15         # the centre of that window moved up to 15 % of the peak from zero
ZERO_STEPS = 13           # in this many places
ZERO_NOISE = 2.5          # standard errors allowed for the noise in it
LINEAR, HARD = 0.9, 0.2   # incremental gain ≥ 90 %: linear; < 20 %: hard clipping
KINK = 0.95               # gain near zero below 95 % of the fit: crossover kink


def bins_for(fs, f, cap=4096):
    return int(min(cap, max(64, round(fs / f))))


def fold(x, fs, f, m):
    """One cycle of x (m bins, averaged over every cycle in the record)."""
    x = np.asarray(x, float)
    u = (np.arange(len(x)) * (f / fs)) % 1.0
    # the small tolerance puts samples on an exact bin boundary into the later bin and
    # wraps the last bin back to 0 (review DSP6-1)
    b = np.floor(u * m + 1e-6).astype(np.int64) % m
    s = np.bincount(b, weights=x, minlength=m)
    c = np.bincount(b, minlength=m)
    with np.errstate(invalid="ignore"):
        y = s / c
    if np.any(c == 0):
        ok = c > 0
        y = np.interp(np.arange(m), np.where(ok)[0], y[ok], period=m)
    return y


def fundamental(y):
    """Phasor of the fundamental of one folded cycle (peak amplitude, sine phase)."""
    m = len(y)
    return 2 * np.fft.rfft(y)[1] / m


def shift(y, phase):
    """y advanced by `phase` radians of the cycle (circular, band-limited)."""
    m = len(y)
    s = np.fft.rfft(y)
    k = np.arange(len(s))
    return np.fft.irfft(s * np.exp(1j * k * phase), m)


def align_to(y, ref_phasor):
    """y shifted so that the reference's fundamental starts at phase 0 (averageable)."""
    return shift(y, -(np.angle(ref_phasor) + math.pi / 2))


def transfer(x, y, self_ref=False):
    """x: folded input (or None with self_ref: the output's own fundamental is the input),
    y: folded output. Returns dict with u (gain·input, aligned), y, e (deviation), gain,
    phase (deg, after polarity), inverted, offset."""
    y = np.asarray(y, float)
    m = len(y)
    if self_ref or x is None:
        p = fundamental(y)
        ph = np.arange(m) / m * 2 * math.pi
        x = np.abs(p) * np.cos(ph + np.angle(p))     # the fundamental itself
        theta, inverted = 0.0, False
    else:
        x = np.asarray(x, float)
        hx, hy = fundamental(x), fundamental(y)
        theta = float(np.angle(hy / hx))             # output leads the input by theta
        inverted = abs(theta) > math.pi / 2
        if inverted:
            theta = (theta + 2 * math.pi) % (2 * math.pi) - math.pi
        x = shift(x, theta)                          # input lined up with the output
    xr = x - x.mean()
    ax = float(np.max(np.abs(xr)))
    sel = (np.abs(xr) >= FIT_RANGE[0] * ax) & (np.abs(xr) <= FIT_RANGE[1] * ax)
    a = np.column_stack([xr[sel], np.ones(int(sel.sum()))])
    (g, c), *_ = np.linalg.lstsq(a, y[sel], rcond=None)
    u = g * xr
    e = y - u - c
    return dict(u=u, y=y - c, e=e, gain=float(g), offset=float(c), inverted=bool(inverted),
                phase=math.degrees(theta))


def _slope(u, y, sel):
    if sel.sum() < 4 or np.ptp(u[sel]) <= 0:
        return None
    return float(np.polyfit(u[sel], y[sel], 1)[0])


def _zero_gain(u, y, peak):
    """The smallest incremental gain near zero: over a window of ±ZERO_ZONE of the peak whose
    centre moves within ±ZERO_REACH, on the rising and the falling branch separately. The
    input is lined up on the fundamental only: at 20 … 100 Hz the output transformer's phase
    shift is another one for the harmonics and moves a crossover kink to 10 … 20 % of the
    peak, on opposite sides of zero on the two branches; a fixed window at zero then read 100 %
    (review TS19-4). A 2nd harmonic is no dip: a single-ended stage's gain rises steadily from
    one peak to the other, and with that phase shift one branch is steeper than the other. So
    the trend of each branch, between its two parts in the range the gain is fitted over, and
    its mean gain's distance from the other branch's are taken out. Of many windows the lowest
    is also the noisiest: ZERO_NOISE of a window's standard error are added to its gain. The
    noise is what a cubic leaves, as the kink's own bend is none."""
    def gain(sel):
        g = _slope(u, y, sel)
        if g is None:
            return None
        du_ = u[sel] - u[sel].mean()
        v, k = du_ / np.ptp(du_), min(3, len(du_) - 3)
        r = y[sel] - np.polyval(np.polyfit(v, y[sel], k), v)
        se = math.sqrt(np.sum(r * r) / (len(r) - k - 1) / np.sum(du_ * du_))
        return g + ZERO_NOISE * se

    du = np.gradient(u)
    lo, hi = FIT_RANGE[0] * peak, FIT_RANGE[1] * peak
    dips, means = [], []
    for branch in (du > 0, du < 0):
        ends = [_slope(u, y, branch & (s * u >= lo) & (s * u <= hi)) for s in (1, -1)]
        up, down = ends if None not in ends else (1.0, 1.0)      # too few points: no trend
        g = [(gain(branch & (np.abs(u - c) <= ZERO_ZONE * peak)), c)
             for c in np.linspace(-ZERO_REACH, ZERO_REACH, ZERO_STEPS) * peak]
        g = [v - (up - down) / (lo + hi) * c for v, c in g if v is not None]
        if g:
            dips.append(min(g))
            means.append(0.5 * (up + down))
    return min(d - m + sum(means) / len(means) for d, m in zip(dips, means)) if dips else None


def metrics(t):
    """Numbers from transfer()'s result."""
    u, y, e = t["u"], t["y"], t["e"]
    up, un = float(u.max()), float(u.min())
    peak = max(up, -un)
    if not peak > 0:
        raise ValueError("no signal at the output: the transfer is zero (review XY5-1)")
    top = u >= up - PEAK_ZONE * peak
    bot = u <= un + PEAK_ZONE * peak
    mid = np.abs(u) <= ZERO_ZONE * peak
    g_pos, g_neg, g_zero = _slope(u, y, top), _slope(u, y, bot), _zero_gain(u, y, peak)
    m = len(u)
    # loop width at zero: deviation on the rising minus the falling branch
    du = np.gradient(u)
    rising, falling = mid & (du > 0), mid & (du < 0)
    loop = (float(np.mean(e[rising]) - np.mean(e[falling]))
            if rising.any() and falling.any() else 0.0)

    def kind(g):
        if g is None:
            return "–"
        return "linear" if g >= LINEAR else "hard clipping" if g < HARD else "compressing"

    return dict(
        peak_pos=float(y.max()), peak_neg=float(y.min()), gain=t["gain"], phase=t["phase"],
        inverted=t["inverted"], g_pos=g_pos, g_neg=g_neg, g_zero=g_zero,
        kind_pos=kind(g_pos), kind_neg=kind(g_neg),
        kink=g_zero is not None and g_zero < KINK,
        dev_pos=float(e[np.argmax(u)]) / peak * 100, dev_neg=float(e[np.argmin(u)]) / peak * 100,
        dev_rms=float(np.sqrt(np.mean(e ** 2))) / (peak / math.sqrt(2)) * 100,
        loop=loop / peak * 100, bins=m)
