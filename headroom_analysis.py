"""
Dynamic headroom (IHF tone burst): the analysis, pure numpy.

The IHF / EIA burst: a 1 kHz tone at the test level for 20 ms, then 480 ms at -20 dB, over
and over. The supply's reservoir capacitors hold B+ up through a short burst, so the amplifier
reaches a higher power before it clips than with a continuous sine; the ratio of the two is
the dynamic headroom. Longer bursts (50, 100, 200 ms, at 10 % duty) show how fast the supply
sags: the power at clipping falls from the 20 ms value towards the continuous one with the
supply's time constant.

Clipping is judged on THD (H2 … H10, from a least-squares fit of the harmonics over whole
cycles): for a burst over the last cycles before its end, where the supply has sagged most,
for a continuous sine over many cycles of the record. The power at the threshold is
interpolated between the measured levels on log THD against log power.
"""

import math

import numpy as np

IHF_MS = 20                    # the IHF burst
BURSTS_MS = (20, 50, 100, 200)
QUIET_DB = -20.0               # the tone between the bursts, re the burst
QUIET_REL = 10 ** (QUIET_DB / 20)
N_HARM = 10                    # THD: H2 … H10 …
BAND = 0.45                    # … as far as they lie below this part of the sample rate
LAST_CYCLES = 5                # burst: THD and power over the last 5 cycles, at least …
LAST_S = 5e-3                  # … 5 ms (the same at 1 kHz) …
END_GUARD = 2                  # … ending 2 cycles before the burst's end (its taper)
FIRST_SKIP = 1                 # droop: the start level from cycles 1 … 3 of the burst
FIRST_CYCLES = 3
STEADY_CYCLES = 50             # continuous: cycles fitted (at most)
MIN_BURST_CYCLES = 10          # a burst must hold at least this many cycles of the tone
TAU_MIN_RISE = 0.02            # τ: burst powers at least 2 % above the continuous one …
TAU_MIN_POINTS = 3             # … at least three of them


def period_s(burst_s):
    """Repetition period of a burst: 500 ms for the IHF 20 ms (and 50 ms), else 10 × the
    burst (10 % duty: 1 s for 100 ms, 2 s for 200 ms)."""
    return max(0.5, 10 * burst_s)


def awg_rate(burst_s, n_buf, base=50e6, div0=96):
    """Generator sample rate for a buffer of n_buf samples that lasts one period: the HS3's
    50 MHz over a whole divider (div0 = 96 gives 0.503 s for 262 144 samples)."""
    k = max(1, round(period_s(burst_s) / 0.5))
    return base / (div0 * k)


def scope_rate(burst_s, n_rec, rates=(97656.25, 48828.125, 24414.0625)):
    """Highest scope rate whose record of n_rec samples holds a whole period plus the burst
    (one complete burst somewhere in it, wherever the record starts)."""
    need = period_s(burst_s) + burst_s + 0.02
    for fs in rates:
        if n_rec / fs >= need:
            return fs
    return rates[-1]


def common_harmonics(f, rates, n_harm=N_HARM):
    """The highest harmonic (at most n_harm) that fit_harmonics fits at every one of the
    sample rates. The stages of a run judge THD on the same harmonics: with 200 ms bursts at
    48.8 kSa/s and the rest at 97.7 kSa/s, a tone above 2.2 kHz would otherwise reach the
    threshold later there, for want of its highest harmonics (external review, point 6)."""
    top = BAND * min(rates) * 0.999          # the rate and the tone set are a little off
    return max(1, min(n_harm, math.ceil(top / f) - 1))


IMAGE_CLEAR = 0.4              # an image this far (in 1 / record time) from a harmonic can
                               # be told from it …
IMAGE_MAX = 5e-4               # … and one of this part of the tone does no harm on it


def images(fs, fa, f):
    """Where the scope at fs sees the images of a tone f from the generator, which steps at
    fa: m·fa ± f, folded down. In the 200 ms bursts fa is only 131 kSa/s; the images are up to
    3 % of the tone each, and between the harmonics of a 4 kHz tone they read as 4 % THD
    of a perfect amplifier."""
    g = np.array([m * fa + s * f for m in range(1, 5) for s in (-1, 1)]) % fs
    return np.minimum(g, fs - g)


def _last_cycles(f, n):
    """Cycles judged at the end of a burst of n cycles."""
    return max(3, min(max(LAST_CYCLES, round(LAST_S * f)), n // 3))


def clear_tone(f, stages, n_harm=N_HARM, reach=0.03):
    """f, or the nearest frequency within ±3 % none of whose images lies on H2 … Hn (only
    beside one, where fit_harmonics takes it out) in any stage; without one, that where the
    largest such image is smallest. stages: (burst seconds, scope rate, generator rate)."""
    def worst(g):
        n = common_harmonics(g, [fs for _, fs, _ in stages], n_harm)
        w = 0.0
        for burst_s, fs, fa in stages:
            room = 1.1 * IMAGE_CLEAR * g / _last_cycles(g, int(burst_s * g))
            gap = np.abs(images(fs, fa, g)[:, None] - g * np.arange(2, n + 1)).min(axis=1)
            size = g / fa / np.repeat(np.arange(1, 5), 2)            # of m·fa ± f, re the tone
            w = max(w, size[gap < room].max(initial=0.0))
        return w
    best = (math.inf, f)
    for d in np.arange(0, reach + 1e-9, 0.002):
        for g in (f * (1 + d), f * (1 - d)):
            w = worst(g)
            if w < IMAGE_MAX:
                return float(g)
            best = min(best, (w, float(g)), key=lambda b: b[0])
    return best[1]


def fit_harmonics(x, fs, f, n_harm=N_HARM, fa=None):
    """Least-squares fit of DC and harmonics 1 … n_harm of f to x: (peak amplitudes of
    H1 … Hn as an array, DC). Harmonics at or above Nyquist are left out (amplitude 0).
    fa: the generator's sample rate; its images are fitted as well, and dropped."""
    x = np.asarray(x, float)
    t = np.arange(len(x)) / fs
    cols = [np.ones_like(t)]
    ks = [k for k in range(1, n_harm + 1) if k * f < BAND * fs]
    fit = [k * f for k in ks]
    if fa is not None:
        room, taken = IMAGE_CLEAR * fs / max(1, len(x)), [0.0, *fit, fs / 2]
        for g in images(fs, fa, f):
            if min(abs(g - h) for h in taken) >= room:
                fit.append(g)
                taken.append(g)
    for g in fit:
        w = 2 * np.pi * g * t
        cols += [np.cos(w), np.sin(w)]
    a = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(a, x, rcond=None)
    amp = np.zeros(n_harm)
    for i, k in enumerate(ks):
        amp[k - 1] = math.hypot(coef[1 + 2 * i], coef[2 + 2 * i])
    return amp, float(coef[0])


def thd_pct(amp):
    """THD (%) from fit_harmonics' amplitudes."""
    if amp[0] <= 0:
        return float("nan")
    return float(100 * math.sqrt(float(np.sum(amp[1:] ** 2))) / amp[0])


def cycle_peaks(x, fs, f):
    """Per cycle of f: (start time of the cycle, positive peak, negative peak) arrays."""
    x = np.asarray(x, float)
    per = fs / f
    m = int(len(x) // per)
    edges = np.round(np.arange(m + 1) * per).astype(int)
    pos = np.array([x[edges[i]:edges[i + 1]].max() for i in range(m)])
    neg = np.array([x[edges[i]:edges[i + 1]].min() for i in range(m)])
    return edges[:-1] / fs, pos, neg


def find_burst(x, fs, f, burst_s):
    """The first complete burst in the record: (first, last) cycle index into cycle_peaks,
    or None. The burst is where the cycle's peak-to-peak is above the geometric mean of the
    quiet and the burst level (20 dB apart); its length must match burst_s within 25 % and
    a cycle, and it must not touch the record's ends."""
    t, pos, neg = cycle_peaks(x, fs, f)
    pp = pos - neg
    if len(pp) < 4:
        return None
    lo, hi = np.percentile(pp, [20, 98])
    if hi < 3 * lo:
        return None
    on = pp > math.sqrt(lo * hi)
    n_exp = burst_s * f
    i = 1
    while i < len(on):
        if on[i] and not on[i - 1]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            if j + 1 >= len(on):
                return None                    # runs to the end of the record
            n = j - i + 1
            if abs(n - n_exp) <= 0.25 * n_exp + 1:
                return i, j
            i = j + 1
        else:
            i += 1
    return None


def _segment(x, fs, f, c0, c1):
    """Samples of cycles c0 … c1 - 1 (whole cycles)."""
    per = fs / f
    return np.asarray(x, float)[int(round(c0 * per)):int(round(c1 * per))]


def burst_point(x, fs, f, burst_s, n_harm=N_HARM, fa=None):
    """One burst of a record: dict with v1 (fundamental, V pk) and thd (%) over the last
    cycles before its end, h2 / h3 (%), the droop of the fundamental from the start of the
    burst to those cycles (fraction), the droops of the positive and negative peaks, and the
    envelope (t from the burst's start, positive and negative peak per cycle). None when no
    complete burst is found. fa: see fit_harmonics."""
    b = find_burst(x, fs, f, burst_s)
    if b is None:
        return None
    i, j = b
    n = j - i + 1
    k = _last_cycles(f, n)
    c1 = j + 1 - END_GUARD
    c0 = c1 - k
    a_end, _ = fit_harmonics(_segment(x, fs, f, c0, c1), fs, f, n_harm, fa)
    s0 = i + FIRST_SKIP
    a_start, _ = fit_harmonics(_segment(x, fs, f, s0, s0 + FIRST_CYCLES), fs, f, 1)
    t, pos, neg = cycle_peaks(x, fs, f)
    p_start = float(np.mean(pos[s0:s0 + FIRST_CYCLES]))
    n_start = float(np.mean(neg[s0:s0 + FIRST_CYCLES]))
    p_end = float(np.mean(pos[c0:c1]))
    n_end = float(np.mean(neg[c0:c1]))
    t0 = t[i]
    return dict(v1=float(a_end[0]), thd=thd_pct(a_end),
                h2=float(100 * a_end[1] / a_end[0]) if a_end[0] > 0 else float("nan"),
                h3=float(100 * a_end[2] / a_end[0]) if a_end[0] > 0 else float("nan"),
                droop=float(1 - a_end[0] / a_start[0]) if a_start[0] > 0 else float("nan"),
                droop_pos=float(1 - p_end / p_start) if p_start > 0 else float("nan"),
                droop_neg=float(1 - n_end / n_start) if n_start < 0 else float("nan"),
                env=(t - t0, pos, neg), cycles=n)


def steady_point(x, fs, f, n_harm=N_HARM):
    """A continuous sine: v1 (V pk), thd and h2 / h3 (%) over up to STEADY_CYCLES whole
    cycles in the middle of the record; no droop."""
    per = fs / f
    m = int(len(x) // per)
    k = min(STEADY_CYCLES, m)
    c0 = (m - k) // 2
    a, _ = fit_harmonics(_segment(x, fs, f, c0, c0 + k), fs, f, n_harm)
    return dict(v1=float(a[0]), thd=thd_pct(a),
                h2=float(100 * a[1] / a[0]) if a[0] > 0 else float("nan"),
                h3=float(100 * a[2] / a[0]) if a[0] > 0 else float("nan"),
                droop=None, droop_pos=None, droop_neg=None, env=None, cycles=k)


def power_w(v1_pk, load):
    return v1_pk ** 2 / (2 * load)


def valid(points, ch):
    """The points that tell something about channel ch, in order of drive: not those that
    clipped the HS3's input, whose THD is not the amplifier's (R23-06)."""
    return sorted((p for p in points if ch in p["ch"] and not p["ch"][ch].get("clip")),
                  key=lambda p: p["vin"])


def crossing(points, ch, thr):
    """The two neighbouring points (in order of drive) between which THD rises through thr (%):
    the last such pair. At low power crossover distortion or noise can be above thr as well,
    and that is not clipping (review DS25-3). None without a point below and one above it, and
    where THD at the highest level is below thr again or still falling: what rose lower down
    was the crossover distortion then, a few mW (review DS26-4); the same where it fell far
    after that and came back (HUMP). Where THD only wavers about thr (FLAT) the first such pair
    counts: whether a stage saw the dip below thr depended on its steps."""
    pts = valid(points, ch)
    if not pts or pts[-1]["ch"][ch]["thd"] < thr or _falls(pts, ch):
        return None
    thd = [p["ch"][ch]["thd"] for p in pts]
    up = [i for i in range(1, len(pts)) if thd[i - 1] < thr <= thd[i]]
    while up:
        i = up.pop()
        high = 0.0
        for v in thd[i:]:
            high = max(high, v)
            if v < HUMP * high:
                return None
        while up and all(FLAT[0] * thr <= v <= FLAT[1] * thr for v in thd[up[-1]:i]):
            i = up.pop()
        return pts[i - 1], pts[i]
    return None


def power_at(points, ch, thr):
    """Power (W) of channel ch where THD reaches thr (%) by clipping (crossing()): log-log
    interpolation between the point below and the one at or above it. None without one."""
    pair = crossing(points, ch, thr)
    if pair is None:
        return None
    a, d = (p["ch"][ch] for p in pair)
    if not (a["thd"] > 0 and a["p"] > 0 and d["p"] > 0):
        return None
    la, lb = math.log(a["thd"]), math.log(d["thd"])
    if lb <= la:
        return d["p"]
    u = (math.log(thr) - la) / (lb - la)
    return float(math.exp(math.log(a["p"]) + u * (math.log(d["p"]) - math.log(a["p"]))))


def bracket(points, ch, thr):
    """(vin below, vin at/above) around the crossing of thr for channel ch, or None."""
    pair = crossing(points, ch, thr)
    return None if pair is None else (pair[0]["vin"], pair[1]["vin"])


def crossed(points, ch, thr):
    return crossing(points, ch, thr) is not None


HUMP = 0.7                     # THD above thr that falls below this x what it was: a hump, of the
                               # crossover distortion
FLAT = 0.75, 1.5               # x thr: THD that stays within these wavers about it
FALLING = 0.97                 # THD lower than this part of the last level's: it falls
RISING = 1.005                 # a gain larger than this x the last level's: no clipping yet


def _before(pts):
    """The point before the highest one, a real step (0.8 dB) below it: the last step up to a
    limit is a small one, and tells little. None without one."""
    return next((p for p in pts[-2::-1] if p["vin"] < pts[-1]["vin"] / 1.1), None)


def _falls(pts, ch):
    a = _before(pts) if pts else None
    if a is None:
        return False
    a, b = a["ch"][ch]["thd"], pts[-1]["ch"][ch]["thd"]
    return b < FALLING * a or b < a and _gain_rises(pts, ch)


def _gain_rises(pts, ch):
    """Crossover distortion: the gain still goes up with the level. Clipping takes it down."""
    a = _before(pts)
    if a is None or a["ch"][ch].get("p") is None:
        return False
    a, b = (math.sqrt(p["ch"][ch]["p"]) / p["vin"] for p in (a, pts[-1]))
    return b > RISING * a


def steepness(points, ch):
    """How much faster than the drive the output rose in the last step (dB per dB, 1 at least)."""
    pts = valid(points, ch)
    a = _before(pts) if pts else None
    if a is None or not (a["ch"][ch]["p"] > 0 and pts[-1]["ch"][ch]["p"] > 0):
        return 1.0
    return max(1.0, 0.5 * math.log(pts[-1]["ch"][ch]["p"] / a["ch"][ch]["p"])
               / math.log(pts[-1]["vin"] / a["vin"]))


def higher(points, ch, thr):
    """Does a higher level promise the crossing? "below": THD is below thr. "falls": above it,
    but falling with the level, or rising with a gain that rises too (both crossover
    distortion, review DS26-4), or only one level is known. "": it clips, so the crossing, if
    any, lies lower down (review DS25-3)."""
    pts = valid(points, ch)
    if not pts:
        return ""
    last = pts[-1]["ch"][ch]["thd"]
    if last < thr:
        return "below"
    return "falls" if len(pts) < 2 or _falls(pts, ch) or _gain_rises(pts, ch) else ""


def headroom_db(p_burst, p_cont):
    if not p_burst or not p_cont:
        return None
    return 10 * math.log10(p_burst / p_cont)


def supply_tau(lengths_s, powers, p_cont):
    """The supply's time constant from the power at clipping against burst length, as
    P(T) = P_cont + ΔP·exp(-T/τ): a straight-line fit of log(P - P_cont) against T over the
    bursts at least TAU_MIN_RISE above the continuous power. Returns (τ in s, ΔP) or
    (None, None) with fewer than TAU_MIN_POINTS such bursts or no fall with length."""
    if not p_cont:
        return None, None
    pts = [(t, p) for t, p in zip(lengths_s, powers)
           if p is not None and p > p_cont * (1 + TAU_MIN_RISE)]
    if len(pts) < TAU_MIN_POINTS:
        return None, None
    t = np.array([q[0] for q in pts])
    y = np.log(np.array([q[1] for q in pts]) - p_cont)
    slope, icept = np.polyfit(t, y, 1)
    if slope >= 0:
        return None, None
    return float(-1 / slope), float(math.exp(icept))


def fmt_db(v):
    return "–" if v is None else f"{v:+.1f} dB"
