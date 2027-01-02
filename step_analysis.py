"""
Analysis for the Square & stability tab (step_tab.py): square-wave response, the ultrasonic /
parasitic oscillation check and tone-burst overload recovery. Pure numpy, no instrument code.

Square wave
  edges()    rising mid-level crossings with sub-sample interpolation (hysteresis against noise
             and ringing)
  fold()     averages all periods of a record into one, the rising edge at 10 % of the period
  square_metrics()
             10–90 % rise and fall time, overshoot, ringing frequency and damping (ζ from the
             logarithmic decrement of the ringing lobes), LF tilt (droop of the plateaus, from an
             exponential or a line fitted to each one after its ringing) with its
             first-order equivalent corner frequency
             f_L = 2 f atanh(tilt) / π (below a tilt of 99.9 %), and the bandwidth equivalent of
             the rise time 0.35 / t_r. A plateau that decays within a few % of the half period
             (f_L above ≈ 6 f) has no level at the edge: overshoot NaN, no rise time.
             Above 1 kHz a plateau that still rings when the next edge comes is fitted together
             with its ringing (a damped sine); where the half period is too short for that,
             "unsettled": no figures, and the waveform's peak as the level.

Oscillation check
  oscillation()
             spectrum of a wideband capture (BH4 window, V rms per line); the largest line in
             20 kHz … 5 MHz that is not a harmonic of the test tone, the rms of that band without
             the harmonics, and the band-passed residual in time (where in the cycle it happens).
             Only harmonics up to 100 kHz that stand above the noise are masked (their main
             lobe), at the generator's frequency. An oscillation on part of the cycle is spread
             into sidebands spaced by the tone: their sum (±3 tone spacings, widened for short
             gated bursts) is the level that is judged. A driven capture whose output clipped
             gets verdict "clipped" (a clipped tone's harmonics cannot be told from an
             oscillation; they are masked up to Nyquist where they resolve, but the verdict is
             no verdict). Below 763 Hz (10 periods per record) the records are analysed in
             overlapping quarter-length segments, and several records cover more of the cycle.
  waveform_clipped()
             whether a driven waveform itself is clipped (flat-topped or square-like), from
             its crest factor, kurtosis and the fraction of samples at the peaks - so an
             amplifier that clips is caught even when the scope range has headroom.

Overload recovery
  envelope() amplitude and mean of the test tone in short windows (4 cycles, every 0.5 ms);
             envelope_guard() is how long a window reaches across a burst edge
  recovery() the gain after the end of an overload burst, relative to the small-signal gain:
             the dip, the time back to within 1 dB and 0.2 dB, and the LF shift ("thump").
"""

import math

import numpy as np

OSC_BAND = (20e3, 5e6)
OSC_WARN = 10e-3          # V rms: a line this large is an oscillation
OSC_NOTE = 2e-3           # V rms: worth a look (RF pickup, the HS3's own lines are ≈ 1 mV)
EDGE_AT = 0.1             # fold(): rising edge at this fraction of the period


# --------------------------------------------------------------------------- #
# Square wave
# --------------------------------------------------------------------------- #
def square_capture(f, fs_max, n, periods=4):
    """(bits, fs) for a square-wave record of n samples: the fastest rate that still holds
    `periods` periods. 12 bit (10 MSa/s) when that is enough, otherwise 14 bit."""
    for bits in (12, 14):
        if bits in fs_max and n * f / fs_max[bits] >= periods:
            return bits, fs_max[bits]
    bits = 14 if 14 in fs_max else max(fs_max)      # 14 bit, slowed down to fit the periods
    return bits, min(fs_max[bits], n * f / periods)


EDGE_HYST = 0.3           # edges(): hysteresis, fraction of the 2 … 98 % swing


def edges(x, rising=True):
    """Mid-level crossings (fractional sample index) of a square wave, with hysteresis of
    ±EDGE_HYST of the swing. The hysteresis is that wide because of ringing, not noise: a
    lightly damped amplifier (ζ 0.05: 85 % overshoot) swings back by OS² ≈ 73 % of the step
    after its overshoot, well below the mid level, and with ±10 % that trough was taken for a
    falling edge (and the next lobe for another rising one) - the period fit, the fold and
    every metric then came out wrong. The trough stays above mid − 0.3 of the swing down to
    ζ ≈ 0.03, and a real edge always crosses both levels (the 2 and 98 % points are reached
    in every period) (review STEP-R1)."""
    x = np.asarray(x, float)
    lo, hi = np.percentile(x, [2, 98])
    a = hi - lo
    if a <= 0:
        return np.array([])
    mid = 0.5 * (lo + hi)
    state = np.zeros(len(x), dtype=np.int8)
    state[x > mid + EDGE_HYST * a] = 1
    state[x < mid - EDGE_HYST * a] = -1
    idx = np.where(state != 0, np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)           # forward-fill the last decided state
    st = state[idx]
    want = 1 if rising else -1
    hits = np.where((st[1:] == want) & (st[:-1] == -want))[0] + 1
    out = []
    for i in hits:
        j = i                                        # walk back to the mid crossing
        if rising:
            while j > 0 and x[j - 1] >= mid:
                j -= 1
        else:
            while j > 0 and x[j - 1] <= mid:
                j -= 1
        if j == 0:
            continue
        x0, x1 = x[j - 1], x[j]
        out.append(j - 1 + (mid - x0) / (x1 - x0) if x1 != x0 else j)
    return np.array(out)


def period_fit(e, p0=None):
    """(t0, period) from edge positions: a straight line through them. p0: the period in
    samples where the generator's frequency is known. It only numbers the edges; the median
    distance does that without it, but an oscillation of 5 % on the output moves the edges
    by so much at 20 kHz that the numbers slipped and the periods were averaged out of step:
    the level read down to 0.06 of the truth (review TS19-3, second check). Edges in noise may
    all lie within half of it: the median then, or the line had one number for all of them."""
    if len(e) < 2:
        return None, None
    if p0 is None or e[-1] - e[0] <= 0.5 * p0:
        p0 = float(np.median(np.diff(e)))
    k = np.round((e - e[0]) / p0)
    p, t0 = np.polyfit(k, e, 1)
    return float(t0), float(p)


PERIOD_TOL = 0.02         # a fitted period further than this from the generator's is no fit,
EDGES_FOUND = 0.9         # nor one through fewer of the edges than this


def locate(x, p0=None):
    """(the record to fold, t0, period) of a square wave; t0 and period None without one. p0: the
    generator's period in samples. Hum as large as the square wave hides its edges, or moves
    them (a period up to 31 % off): the mean over whole periods, which holds the hum but not the
    square wave, is taken off then (review SQ27-4)."""
    def fit(x):
        e = edges(x)
        t0, p = period_fit(e, p0)
        return t0, p, p is not None and (not p0 or abs(p / p0 - 1) <= PERIOD_TOL
                                         and len(e) >= EDGES_FOUND * (len(x) / p0 - 2))
    x = np.asarray(x, float)
    t0, p, good = fit(x)
    if good or not p0 or len(x) < 3 * p0:
        return x, t0, p
    k = min(range(1, max(2, int(len(x) / p0 / 3) + 1))[:20],
            key=lambda k: abs(k * p0 - round(k * p0)) / k)
    n = max(1, int(round(k * p0)))
    s = np.concatenate([[0.0], np.cumsum(x)])
    y = x[n // 2:n // 2 + len(x) - n + 1] - (s[n:] - s[:-n]) / n
    t1, p1, good = fit(y)
    if good:
        return y, t1, p1
    return x, t0, p


def fold(x, t0, period, m):
    """Average every period of x into m bins; the rising edge (at t0) lands at EDGE_AT·m."""
    x = np.asarray(x, float)
    u = ((np.arange(len(x)) - t0) / period + EDGE_AT) % 1.0
    # tolerance and wrap as in xy_analysis.fold (review DSP6-1)
    b = np.floor(u * m + 1e-6).astype(np.int64) % m
    s = np.bincount(b, weights=x, minlength=m)
    c = np.bincount(b, minlength=m)
    with np.errstate(invalid="ignore"):
        y = s / c
    if np.any(c == 0):                               # few periods: fill empty bins
        ok = c > 0
        y = np.interp(np.arange(m), np.where(ok)[0], y[ok], period=m)
    return y


def fold_bins(period):
    return int(min(65536, max(256, round(period))))


def _crossing(y, i0, i1, level, up):
    """First fractional index in [i0, i1) where y crosses level (upwards if up)."""
    seg = y[i0:i1]
    hit = np.where(seg >= level)[0] if up else np.where(seg <= level)[0]
    if len(hit) == 0 or hit[0] == 0:
        return float(i0 + hit[0]) if len(hit) else None
    j = i0 + hit[0]
    a, b = y[j - 1], y[j]
    return j - 1 + (level - a) / (b - a) if b != a else float(j)


def _ringing(r, noise):
    """Lobes of a decaying ringing residual r: (frequency in 1/bins, zeta) or (None, None)."""
    # a sample exactly at the plateau level (the median is one of the folded values) counts
    # as positive: with np.sign() it was 0, the crossing through it was lost and two lobes
    # merged into one (review STEP-R2)
    s = np.where(np.asarray(r) >= 0, 1, -1)
    zc = np.where(s[1:] != s[:-1])[0] + 1
    bounds = np.concatenate([[0], zc, [len(r)]])
    lobes = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 2:
            continue
        k = a + int(np.argmax(np.abs(r[a:b])))
        lobes.append((k, abs(r[k]), r[k] > 0))
    lobes = [lb for lb in lobes if lb[1] > noise]
    # keep the leading run of alternating, significant lobes, evenly spaced. Lobes below the
    # noise are dropped first (noise wiggles at a zero crossing), so a gap - a real lobe lost
    # in the noise, or the start of the next edge - shows as two lobes of the same sign or a
    # spacing far from the first one, and ends the run: joined across it, the median spacing
    # read 23.8 instead of 60.6 kHz (review STEP-R2)
    run = []
    for lb in lobes:
        if run:
            d = lb[0] - run[-1][0]
            if d < 2 or lb[2] == run[-1][2]:
                break
            if len(run) >= 2 and abs(d / (run[1][0] - run[0][0]) - 1) > 0.35:
                break
            if lb[1] > 1.2 * run[-1][1]:             # ringing decays: this is something else
                break                                # (the bow of a tilted plateau, aliasing)
        run.append(lb)
    if len(run) < 3:
        return None, None
    pos = np.array([lb[0] for lb in run], float)
    amp = np.array([lb[1] for lb in run])
    # the half period from the spacings of the peaks and of the (interpolated) zero crossings
    # between them, their median: the third lobe of a ζ 0.5 step is 0.4 % of it and so flat
    # that the 12-bit steps moved its peak by 6 of 82 bins (+4 %), while an offset of the
    # plateau line moves the crossings (most at low frequencies, few samples per cycle)
    r = np.asarray(r, float)
    zf = zc - 1 + r[zc - 1] / (r[zc - 1] - r[zc])
    cross = [float(np.mean(z)) for z in (zf[(zf > p0) & (zf < p1)] for p0, p1 in
                                           zip(pos[:-1], pos[1:])) if len(z)]
    half = float(np.median(np.concatenate([np.diff(pos), np.diff(cross)])))
    if half < RING_MIN_HALF:
        # fewer than 8 samples per cycle: the lobes' peaks are sampled off their tops, and
        # frequency and ζ are not measured (10 Hz at 327 kSa/s, a 60.6 kHz ring read 63.4
        # kHz). The line fitted to a tilted plateau used to hide such a ring under its bow;
        # the exponential plateau leaves it in the residual (review DSP8-1)
        return None, None
    dec = np.log(amp[:-1] / amp[1:])                 # per half cycle
    delta = 2 * float(np.median(dec))                # per cycle
    if delta <= 0:
        return 1 / (2 * half), 0.0
    zeta = delta / math.sqrt(4 * math.pi ** 2 + delta ** 2)
    return 1 / (2 * half), zeta


GUARD_S = 3.5e-3          # envelope window (4 cycles Hann at 1 kHz) clear of a burst edge
ENV_CYCLES = 4            # envelope(): window length in cycles of the tone
ENV_STEP = 5e-4           # envelope(): s between windows
TILT_MAX_F = 1000.0       # tilt is reported up to this square-wave frequency
RING_LEFT_WARN = 15.0     # % of the step still ringing at the next edge: metrics approximate
RING_MIN_HALF = 4.0       # _ringing(): bins per half cycle needed to measure a ring


PLATEAU_TAU_MIN = 0.25    # _plateau(): shortest LF time constant tried, in half periods,
PLATEAU_TAU_FAST = 0.05   # and when the plateau decays that fast, without ringing (DSP9-2)
PLATEAU_TAU_STEP = 1.12   # _plateau(): τ grid ratio, refined around the best point
PLATEAU_F = 25.0          # _plateau(): the exponential must beat the line by this F ratio
RING_DECAY = 5.0          # _plateau(): fit starts this many ringing time constants after the
RING_START_MAX = 0.5      # edge, but no later than this fraction of the half period
RING_FIND_AT = 0.5        # square_metrics(): line-only plateau to find ringing, from here,
RING_FIND_ZETA = 0.5      # and only ringing damped less than this
RING_TAU_K = 4.0          # _plateau(): with ringing, τ ≥ this many of its decay times,
RING_SEARCH_AT = 0.3      # and its frequency and decay refined from here at the latest
TILT_CAP = 99.9           # %: tilt is reported up to this, f_L only below it
BENT_TILT = 2.0           # %: a tilt above this must show in the late plateau (_bent),
BENT_FALL = 0.1           # which falls at least this part of it over 50 … 95 %, or, when all
BENT_LEFT = 0.1           # has decayed, is below this part of the waveform's peak to peak;
BENT_RING = (4, 0.1, 0.05)    # else ringing has bent the exponential: so many swings, each no
                          # longer than this part of the half period, after this part of it;
BENT_AGAIN = 0.35         # but not when a fit from here on finds the same tilt within
BENT_SAME = 0.25          # this part of it
SLOW_MIN = 0.03           # _slow(): the waveform leaves the fitted plateau by this part of the
SLOW_RISES = 6.0          # step for more than this many rise times
SLOW_RINGS = 2.0          # (and ringing decay times): no overshoot, but a gain step at LF
SLOW_SWING = 0.3          # nor is it one with a swing this large to the other side,
SLOW_STILL = 0.6          # nor while it still swings by more than this × its mean (rms)
SWING_SAME = 0.35         # _swings(): regular ones' lengths are within this part of each other
SWING_FROM = 0.3          # _mean_plateau(): over a cycle, from this part of the half period,
SWING_FIT = 0.08          # its length within this part of _swings()' figure
SWING_REST = 0.6          # square_metrics(): a tilt below this × the ringing left is not told
BENT_REST = 2.0           # a tilt below this × the ringing left at the end is not measured
EDGE_SETTLE = 5.0         # _plateau(): after a slow edge the fit starts this many 10 … 90 % rise
EDGE_END = 1.0            # times after it (at most RING_START_MAX), ends this many before the
EDGE_MIN_FIT = 0.25       # next one, but spans at least this fraction of the half period
EDGE_TAU_K = 3.0          # square_metrics(): a fast-decay refit needs τ above this many rise times
SETTLE_OS = 2.0           # %: a slow edge with less overshoot settles as an exponential, fitted
SETTLE_TAU = (0.15, 1.0)  # with the plateau, its τ within these multiples of the rise time
LEVEL_CURVE = 0.5         # square_metrics(): a plateau line bent more than this is not tilt
LEVEL_OS = 25.0           # %: above this without ringing an "overshoot" is an LF decay
FLAT_MAX = 2.0            # %: above TILT_MAX_F a late plateau that moves more is not flat, and
FLAT_AGREE = 0.01         # its median must be this close to a level fitted with the ringing
RINGFIT_FROM = 0.1        # _ring_plateau(): the window's earliest start and its shortest
RINGFIT_MIN = 0.15        # length, in half periods, and its points;
RINGFIT_N = 200
RINGFIT_GAIN = 2.5        # the fitted level's noise gain up to which it is known (a slow
RINGFIT_SEARCH = 8.0      # sine can stand for a level; searched up to this),
RINGFIT_RMS = 0.03        # the misfit allowed, of the step, and a slope is only taken when it
RINGFIT_TILT = 0.33       # lowers the misfit to this;
RINGFIT_ZETA = 0.55       # damped more than this there is no second cycle to call ringing
RINGFIT_CUT = 0.15        # the fit without this part of the window at either end gives a
RINGFIT_SAME = 0.02       # level within this part of the step, or it is not known;
RINGFIT_HUMP = 0.07       # nor is it when this much of the step stands above it with no turn
RINGFIT_TURN = 0.005      # back up of this much after it: one hump into the next edge
EDGE_PLAIN = 0.45         # a plain edge: its 25 … 75 % take this part of its 10 … 90 % time,
PLAIN_CLEAR = 0.7         # and it is over this many of that time before and after its middle


def _ring_bins(e, dt, zeta_max=1.0):
    """(rad per bin, decay per bin) of an edge's ringing from _edge(), or None (also when its
    ζ is not below zeta_max)."""
    if not e.get("ring_hz") or e.get("zeta") is None or e["zeta"] >= zeta_max:
        return None
    w = 2 * math.pi * e["ring_hz"] * dt
    z = min(float(e["zeta"]), 0.99)
    return w, w * z / math.sqrt(1 - z * z)


def _middle(y2, e0, h):
    """The level in the later half of a plateau of h samples from e0. NaN when edges found in
    noise lie so close that it holds no sample (an open input; review R26-08)."""
    v = y2[int(e0 + 0.5 * h):int(e0 + 0.95 * h)]
    return float(np.median(v)) if len(v) else math.nan


def _plateau(y2, e0, e1, use_line, ring=None, curve=True, at=0.2, tau_min=PLATEAU_TAU_MIN,
             edge=0.0, settle=False):
    """Level of the plateau between edges e0 and e1 as a function of the index, whether the
    fit is an exponential at the τ bound, and its τ in half periods (inf for a line or a
    median): (level, at_bound, tau). Fitted over 20 … 95 % of it (low frequencies: tilt), or
    its median over 50 … 95 % (high frequencies, where ringing would bend a fit).
    edge: the 10 … 90 % rise time in bins of a slow edge (0 for a fast one). Such an edge is
    still settling at 20 % of the half period and the next one has started before 95 %: the
    fit then starts EDGE_SETTLE rise times after the edge (at most RING_START_MAX of the half
    period) and ends EDGE_END rise times before the next one (but spans EDGE_MIN_FIT at
    least), so that the exponential cannot follow the edge's own settling (review DSP10-1).
    settle: the slow edge does not overshoot (overdamped or first-order HF roll-off) and its
    settling is still left there: an exponential of its own time scale is fitted along with
    the plateau and left out of its level (review DSP10-1).
    The fit is a + b·exp(−t/τ) - the plateau of a first-order LF roll-off is an exponential,
    and the straight line through its convex curve, extended back to the edge, sat below the
    true level there: a false overshoot (100 Hz with f_L 20 Hz: 2.9 %, 40 Hz with f_L 10 Hz:
    4.7 %) and a low tilt. τ is searched from tau_min half periods upwards; the line
    (τ → ∞) is kept unless the exponential fits significantly better (F ratio > PLATEAU_F), so
    noise on a flat plateau cannot pick a short τ that would blow up at the edge. ring: the
    edge's ringing (rad/bin, decay/bin, from a first pass): the fit then starts RING_DECAY time
    constants after the edge (at most RING_START_MAX of the half period) and a damped sine of
    that frequency is fitted along with it, so ringing not yet decayed at 20 % no longer bends
    the line (a DC-coupled amplifier with a 20 kHz ζ 0.1 ring read a tilt of 2.9 %, f_L
    18.8 Hz) (review DSP8-1); τ then stays above RING_TAU_K decay times of the ringing.
    curve=False: the line only, fitted from `at` of the half period (square_metrics() finds
    the ringing on it, review DSP9-1).
    τ is refined between its grid neighbours: the extrapolation back over the first 20 %
    multiplies a τ error by 0.2 / τ (50 Hz with f_L 50 Hz read an overshoot of 3.5 % at ζ 1),
    and square_metrics() fits again from PLATEAU_TAU_FAST when a plateau without ringing is
    at PLATEAU_TAU_MIN (review DSP9-2)."""
    h = e1 - e0
    if not use_line:
        v = _middle(y2, e0, h)
        return (lambda i: np.full(np.shape(i), v) if np.ndim(i) else v), False, math.inf
    start = max(at * h, min(EDGE_SETTLE * edge, RING_START_MAX * h))
    if ring is not None:
        w, alpha = ring
        start = max(start, min(RING_START_MAX * h, RING_DECAY / alpha if alpha > 0 else h))
    end = min(0.95 * h, max(h - EDGE_END * edge, start + EDGE_MIN_FIT * h))
    p0, p1 = int(e0 + start), int(e0 + end)
    i = np.arange(p0, p1, dtype=float)
    yy = y2[p0:p1]
    u = (i - p0) / h                                  # half periods from the start of the fit
    one = np.ones_like(u)
    span = (p1 - p0) / h
    swing = float(np.ptp(y2[int(e0):int(e1)])) if e1 > e0 + 1 else 0.0

    # the searches below only need the residual sum of squares: the fixed columns are
    # projected out once (QR), and each trial fits just its own one or two (rows of add) -
    # many times faster than a least-squares fit per trial on up to 12000 points, which took
    # half a second at low frequencies. The τ grid and the ringing search use every k-th
    # point (≈ 2000, still 8 per half cycle of the ringing)
    def basis(cols, rows=slice(None), data=yy):
        qt = np.ascontiguousarray(np.linalg.qr(np.column_stack(cols)[rows])[0].T)
        return qt, data[rows] - (qt @ data[rows]) @ qt

    def rss_add(qt, yp, add):
        a = add - (add @ qt.T) @ qt
        try:
            c = np.linalg.solve(a @ a.T, a @ yp)
        except np.linalg.LinAlgError:
            return math.inf
        r = yp - c @ a
        return float(r @ r)

    def ring_cols(w, alpha, rows=slice(None), idx=i):
        d = np.exp(-alpha * (idx[rows] - p0))         # 1 at the start of the fit
        ph = w * (idx[rows] - e0)
        return [d * np.cos(ph), d * np.sin(ph)]

    def model(extra, tau_lo, stride=math.inf):
        """(level, residual sum of squares, fit at the τ bound, τ) of the line or, if it fits
        significantly better, the exponential (τ ≥ tau_lo), with the columns extra (the τ
        grid on every stride-th point at most)."""
        def fit(col):
            a = np.column_stack([one, col] + extra)
            c, *_ = np.linalg.lstsq(a, yy, rcond=None)
            return c, float(np.sum((a @ c - yy) ** 2))

        c_line, rss_line = fit(u)
        slope, icept = c_line[1] / h, c_line[0] - c_line[1] * p0 / h
        line = lambda j: slope * np.asarray(j, float) + icept  # noqa: E731
        if not curve or len(u) < 8 or span <= 0 or tau_lo >= 25.0:
            return line, rss_line, False, math.inf
        rows = slice(None, None, max(1, int(min(len(u) // 2000, stride))))
        qs, ys = basis([one] + extra, rows)
        taus = np.geomspace(tau_lo, 50.0, 1 + math.ceil(math.log(50.0 / tau_lo)
                                                          / math.log(PLATEAU_TAU_STEP)))
        k = int(np.argmin([rss_add(qs, ys, np.exp(-u[rows] / t)[None]) for t in taus]))
        q, yp = basis([one] + extra)
        rss_t = lambda t: rss_add(q, yp, np.exp(-u / t)[None])  # noqa: E731
        # golden section in log τ between the grid neighbours of the best
        lo, hi = math.log(taus[max(k - 1, 0)]), math.log(taus[min(k + 1, len(taus) - 1)])
        g = (math.sqrt(5) - 1) / 2
        x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
        f1, f2 = rss_t(math.exp(x1)), rss_t(math.exp(x2))
        for _ in range(14):
            if f1 < f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - g * (hi - lo)
                f1 = rss_t(math.exp(x1))
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + g * (hi - lo)
                f2 = rss_t(math.exp(x2))
        tau = math.exp(x1 if f1 < f2 else x2) if min(f1, f2) <= rss_t(taus[k]) \
            else float(taus[k])
        c, rss = fit(np.exp(-u / tau))
        dof = max(1, len(u) - 2 - len(extra))
        # the floor: an exactly flat plateau (synthetic, or every sample on one 12-bit code)
        # leaves only rounding errors, and an exponential "fitted" to them was taken - harmless
        # for the level, but it was a fit at the τ bound (review DSP9-2)
        if not (rss_line - rss > PLATEAU_F * max(rss / dof, 1e-20 * float(np.mean(yy * yy)))):
            return line, rss_line, False, math.inf    # no significant curvature: the line
        if tau >= 0.999 * 50.0 or not np.all(np.isfinite(c)):
            return line, rss_line, False, math.inf    # ill-conditioned: as good as a line
        a0, b0 = float(c[0]), float(c[1])
        # at the bound, and more than a trace (not a 1e-6 ripple on a flat synthetic plateau)
        at_bound = tau < 1.01 * tau_lo and \
            abs(b0) * math.exp((p0 - e0) / h / tau) > 1e-3 * swing
        if at_bound and tau_lo > tau_min:
            return line, rss_line, False, math.inf    # at the ringing's bound: the ringing
        return (lambda j: a0 + b0 * np.exp(-((np.asarray(j, float) - p0) / h) / tau),
                rss, at_bound, tau)

    if ring is None and settle and edge > 0 and curve and len(u) >= 8:
        # the end of a slow, monotonic edge (1 kHz through 8 kHz ζ 1.5: a 3 kHz pole) is still
        # there at 50 % of the half period, and the exponential or the line took it for a
        # rising plateau (tilt −3.8 %; 6 kHz ζ 1.5: −14 %). Its time constant, from the edge's
        # rise time and kept below half the plateau's shortest, is the best of a short grid
        # (review DSP10-1)
        ts_hi = min(SETTLE_TAU[1] * edge, 0.5 * PLATEAU_TAU_MIN * h)
        if ts_hi > SETTLE_TAU[0] * edge:
            q, yp = basis([one, u])
            _, ts = min((rss_add(q, yp, np.exp(-(i - p0) / t)[None]), t)
                        for t in np.geomspace(SETTLE_TAU[0] * edge, ts_hi, 12))
            level, _, at_bound, tau = model([np.exp(-(i - p0) / ts)], tau_min)
            return level, at_bound, tau
    if ring is None or math.exp(-alpha * (p0 - e0)) <= 1e-5:
        level, _, at_bound, tau = model([], tau_min)
        return level, at_bound, tau
    # the first pass's frequency and decay are good to ≈ 0.1 % and 1 % when found on the
    # exponential plateau, but only to a few % on the line (review DSP9-1: 7 kHz ζ 0.2 read
    # 6.54 kHz, ζ 0.16), and the ringing left at the start of the fit is still a few % of the
    # step at ζ 0.1: a local search, coarse to fine (±4 % in frequency and ±40 % in decay,
    # then 0.4× around the best, three times), refines both (on the line model). It starts at
    # RING_SEARCH_AT of the half period if the fit starts later, where more of the ringing is
    # left to measure (1 kHz with 6 kHz ζ 0.3 read ζ 0.28 from 50 %, and a tilt of 2.8 %)
    q0 = min(p0, int(e0 + RING_SEARCH_AT * h))
    ie = np.arange(q0, p1, dtype=float)
    ue = (ie - p0) / h
    stride = math.pi / (1.05 * w) / 8                 # 8 points per half cycle
    rows = slice(None, None, max(1, int(min(len(ue) // 2000, stride))))
    q, yp = basis([np.ones_like(ue), ue], rows, y2[q0:p1])
    kw, ka, dw, da = 1.0, 1.0, 0.04, 0.4
    for _ in range(3):
        _, kw, ka = min((rss_add(q, yp, np.array(ring_cols(w * a, alpha * b, rows, ie))), a, b)
                        for a in kw + np.linspace(-dw, dw, 5) for b in ka + np.linspace(-da, da, 5))
        dw, da = 0.4 * dw, 0.4 * da
    # an exponential not much slower than the ringing's decay follows what is left of the
    # ringing, not the plateau (review DSP9-1)
    level, _, at_bound, tau = model(ring_cols(w * kw, alpha * ka),
                                    max(tau_min, RING_TAU_K / (alpha * ka * h) if alpha > 0
                                        else 25.0), stride)
    return level, at_bound, tau


def _swings(y2, e_r, e_f, m):
    """The length of the swings (bins, half a cycle) that both plateaus make about their late
    part's line, or None: fewer than BENT_RING's, longer ones, or irregular ones (noise)."""
    out = []
    for a, b in ((e_r, e_f), (e_f, e_r + m)):
        h = b - a
        i0, i1, i2 = (int(a + q * h) for q in (BENT_RING[2], 0.5, 0.95))
        v = y2[i0:i2]
        c = np.polyfit(np.arange(i1 - i0, i2 - i0), v[i1 - i0:], 1)
        d = v - np.polyval(c, np.arange(len(v)))
        big = np.flatnonzero(np.abs(d) > max(0.0015 * abs(float(np.median(v[i1 - i0:]))),
                                             3 * float(np.std(np.diff(d[len(d) // 2:])))))
        turn = np.diff(big[1:][np.diff(np.sign(d[big])) != 0])
        if len(turn) < BENT_RING[0] - 1:
            return None
        n = float(np.median(turn))
        if n > BENT_RING[1] * h or np.median(np.abs(turn - n)) > SWING_SAME * n:
            return None
        out.append(n)
    return float(np.mean(out)) if max(out) <= (1 + SWING_SAME) * min(out) else None


def _mean_plateau(y2, e0, e1, mid, cycle, flat=False):
    """A plateau's level (a function of the index) from its mean over one cycle of the
    ringing at a time, taken twice: ringing that the amplifier clips is no damped sine to
    fit, but it is gone from that mean. An LF corner's decay towards mid, or, flat, one
    level."""
    h = e1 - e0
    i = np.arange(int(e0 + SWING_FROM * h), int(e0 + 0.95 * h))
    y = y2[i] - mid
    s = math.copysign(1.0, float(np.median(y)))
    best = None
    for n in np.unique(np.rint(cycle * np.linspace(1 - SWING_FIT, 1 + SWING_FIT, 9)).astype(int)):
        n, v = max(1, int(n)), s * y
        for _ in range(2):
            c = np.cumsum(np.concatenate([[0.0], v]))
            v = (c[n:] - c[:-n]) / n
        k = (i[:len(v)] + (n - 1) - e0) / h
        g = np.log(np.maximum(v, 1e-3 * abs(float(np.median(v)))))
        p = np.array([0.0, float(np.mean(g))]) if flat else np.polyfit(k, g, 1)
        left = float(np.std(g - np.polyval(p, k)))
        if best is None or left < best[0]:
            best = left, p
    p = best[1]
    return lambda j: mid + s * np.exp(np.polyval(p, (np.asarray(j, float) - e0) / h))


def _bent(y2, e_r, e_f, m, claim, all_):
    """Whether the tilt claimed (%, all_: a decay of all of it) by the exponential plateaus is
    no LF roll-off but ringing they followed: one clipped by the amplifier is no damped sine,
    and its rest at 20 % of the half period, extrapolated back to the edge, was up to 60 % of
    the step (1 kHz, 30 kHz ζ 0.05 clipped at 1.2 … 1.8 × the plateau: 11.2 V pk for 7.5, and
    the run stopped above the power limit; review SQ20-1). An LF roll-off's plateau still
    falls in its late part, and one that decays that fast leaves nothing there. The ringing
    is looked for as swings about the late plateau's line: a clipped one has no regular decay
    to measure."""
    fall, level, parts = 0.0, 0.0, []
    for a, b, s in ((e_r, e_f, 1), (e_f, e_r + m, -1)):
        h = b - a
        # (ringing that the exponential took for a decay of all of it is over early)
        i0, i1, i2 = (int(a + q * h) for q in (0 if all_ else BENT_RING[2], 0.5, 0.95))
        if i1 - i0 < 1 or i2 - i1 < 2:           # edges of noise, next to each other (SQ25-2)
            return False
        v = s * y2[i0:i2]
        c = np.polyfit(np.arange(i1 - i0, i2 - i0), v[i1 - i0:], 1)
        fall -= 0.45 * h * c[0]
        level += float(np.median(v[i1 - i0:]))
        parts.append((h, v - np.polyval(c, np.arange(len(v)))))
    if all_:
        # and a gain shelf's decay ends at a lower level, not at nothing: it is the swings
        # that tell clipped ringing here as well (review SQ21-3)
        if level <= BENT_LEFT * float(np.ptp(y2)):
            return False
    elif 100 * fall / claim >= BENT_FALL * level:
        return False
    for h, d in parts:
        big = np.flatnonzero(np.abs(d) > max(0.0015 * level,
                                             3 * float(np.std(np.diff(d[len(d) // 2:])))))
        turn = big[1:][np.diff(np.sign(d[big])) != 0]        # where the next swing begins
        if len(turn) >= BENT_RING[0] and np.median(np.diff(turn)) <= BENT_RING[1] * h:
            return True
    return False


def _slow(res, a, hr, rise, ring):
    """Whether the waveform comes back to the plateau fitted to its later part only long after
    the edge (res: what the plateau leaves, from the edge on; a: the step; hr: the half
    period; rise, in bins, and ring, (cycles per bin, ζ), or None). A gain step at LF (a
    small or dried-out cathode bypass capacitor, a bass boost) has settled where the plateau
    is fitted, and read as overshoot: the level was up to 3.8x below the real peak, and the
    tilt anything (reviews SQ21-2, SQ21-8). HF overshoot is over within a few rise times."""
    rise = max(rise or 0.01 * hr, 2.0)
    n = int(max(3, rise / 2))
    wait = SLOW_RISES * rise
    if ring and ring[0]:
        n = max(n, int(round(1 / ring[0])))              # over one cycle it is gone
        wait = max(wait, SLOW_RINGS / (2 * math.pi * ring[0] * max(ring[1], 0.01)))
    if len(res) < 2 * n + wait:
        return False
    c = np.cumsum(np.concatenate([[0.0], res]))
    d = (c[n:] - c[:-n]) / n / a                         # d[i]: the mean from i on
    i0 = int(2 * rise)
    d = d[i0:max(i0 + 1, int(0.5 * hr))]
    k = int(np.argmax(np.abs(d)))
    top = d[k]
    if abs(top) < SLOW_MIN or float(np.max(-d / math.copysign(1, top))) > SLOW_SWING * abs(top):
        return False                                     # swings to both sides: ringing
    back = np.flatnonzero(d[k:] / top < 0.5)
    end = i0 + k + (int(back[0]) if len(back) else len(d))
    if end <= wait:
        return False
    # ringing that the amplifier clips on one side has a mean of its own for as long as it
    # lasts, but swings by more than that mean (rms 1.2 × it when half is cut off); after a
    # gain step the ringing dies out and the step is left
    w = int(max(n, SLOW_RISES * rise))
    q = np.arange(int(max(wait, i0 + k)), min(end, len(res) - w), max(1, w // 4))
    if len(q) == 0:
        return True
    c2 = np.cumsum(np.concatenate([[0.0], res * res]))
    mean = (c[q + w] - c[q]) / w
    rms = np.sqrt(np.maximum((c2[q + w] - c2[q]) / w - mean * mean, 0.0))
    return bool(np.any(rms < SLOW_STILL * np.abs(mean)))


def _edge(y2, e0, e1, before, after, dt):
    """Rising edge at e0 (plateau up to e1) in the doubled period y2. before / after: levels
    of the plateaus on either side (functions of the index). step: the step at the edge, top:
    the level after it (both without overshoot or ringing)."""
    lo, hi = float(before(e0)), float(after(e0))     # the step, at the edge itself
    a = hi - lo
    hr = e1 - e0
    i_lo = int(max(0, e0 - 0.3 * hr))
    # the 10 and 90 % levels follow the plateaus on either side: with LF tilt the plateau
    # after a slow edge has drooped by the time it is reached, and its 90 % point came late
    # (973 Hz, f_L 129 Hz, 10 kHz ζ 1.5: rise 107 µs for 90). Where the plateaus' gap is not
    # near the step there (a fast decay extrapolated back), the levels at the edge are used
    # (review DSP10-1)
    jw = np.arange(i_lo, int(e0 + 0.5 * hr))
    yw = y2[i_lo:i_lo + len(jw)]
    gap = after(jw) - before(jw)
    if a != 0 and np.all(np.isfinite(gap)) and np.all(gap / a > 0.5):
        yw = lo + (yw - before(jw)) / gap * a
    t90 = _crossing(yw, int(e0) - i_lo, len(yw), lo + 0.9 * a, True)
    t90 = None if t90 is None else t90 + i_lo
    # the 10 % point is the last one before the 90 % point, not before the mid crossing e0 +
    # 2 samples: with f_L ≳ f the step starts from near the zero line (the plateau before it
    # has decayed), the mid crossing is at a few % of it, and the 10 % point came after it -
    # the rise time was not given (100 Hz with f_L 100 Hz) (review DSP9-2)
    i_hi = int(t90) + 1 if t90 is not None else int(e0) + 2
    seg = yw[:i_hi - i_lo]
    below = np.where(seg < lo + 0.1 * a)[0]
    t10 = None
    if len(below):
        t10 = _crossing(yw, below[-1], i_hi - i_lo, lo + 0.1 * a, True)
        t10 = None if t10 is None else t10 + i_lo
    rise = (t90 - t10) * dt if t10 is not None and t90 is not None else None
    # the residual ends before the next edge starts (two rise times ahead of its mid
    # crossing): at 10 kHz 0.95 of the half period already reached into it, which inflated
    # the noise estimate from the tail and added a false lobe (review STEP-R2)
    w = 0.95 * hr
    if t10 is not None and t90 is not None:
        w = min(w, max(0.5 * hr, hr - 2 * (t90 - t10)))
    i1 = int(e0 + w)
    idx = np.arange(int(e0), i1)
    res = y2[int(e0):i1] - after(idx)                # what is left after the plateau
    if a == 0 or len(res) == 0:
        # no step, or no window after it (edges found in a dead channel's noise: the
        # mid crossing at the end of the half period left nothing, and argmax failed)
        return dict(rise=None, overshoot=0.0, ring_hz=None, zeta=None, tilt=0.0, step=a,
                    ring_left=0.0, top=hi, slow=False)
    k_pk = int(np.argmax(res[:max(2, int(0.5 * hr))]))
    over = float(res[k_pk]) / a * 100
    # noise from the sample-to-sample differences of the tail: its std() also held whatever
    # ringing had not died away yet (a 10 kHz square with ζ 0.2 at 45 kHz: 4 std = 7 % of
    # the step), which dropped the later lobes (review STEP-R2)
    tail = res[int(0.8 * (i1 - e0)):]
    sigma = float(np.std(np.diff(tail))) / math.sqrt(2) if len(tail) > 4 else 0.0
    noise = max(4 * sigma, 0.002 * a)
    f_bins, zeta = _ringing(res[k_pk:], noise) if len(res) - k_pk > 8 else (None, None)
    tilt = (float(after(e0)) - float(after(e1))) / a * 100
    # ringing still left at the end of the window, % of the step: a lightly damped amplifier
    # at a high square-wave frequency rings into the next edge, and then the plateau, the
    # overshoot (it holds the previous edge's ringing) and ζ are not those of one step
    left = float(np.max(np.abs(tail))) / abs(a) * 100 if len(tail) else 0.0
    return dict(rise=rise, overshoot=over, ring_hz=f_bins / dt if f_bins else None, zeta=zeta,
                tilt=tilt, step=a, ring_left=left, top=hi,
                slow=_slow(res, a, hr, rise / dt if rise else None,
                           (f_bins, zeta) if f_bins else None))


def _ring_batch(v, k, h, w, a, tilt=None):
    """Least squares of the two half periods v (2, len(k)) as a level (with tilt, the plateau's
    droop at k: and that) and a damped sine each, the ringing's frequency and decay common to
    both, for many of them at once: w, a in radians and 1/e per half period h; k: bins after
    the edge. Returns the residual sums of squares, the coefficients (n, 3 or 4, 2: level,
    [droop,] cos, sin) and the noise gain of the level (1: that of the plain mean)."""
    env, ph = np.exp(-np.outer(a, (k - k[0]) / h)), np.outer(w, k / h)
    one = np.ones_like(env)
    x = np.stack([one] + ([] if tilt is None else [one * tilt])
                 + [env * np.cos(ph), env * np.sin(ph)], 1)
    g, b = x @ x.transpose(0, 2, 1), x @ v.T
    d = np.sqrt(np.einsum("nii->ni", g))
    gn = g / d[:, :, None] / d[:, None, :] + 1e-12 * np.eye(x.shape[1])
    c = np.linalg.solve(gn, b / d[:, :, None]) / d[:, :, None]
    return (np.sum(v * v) - np.einsum("nij,nij->n", b, c), c,
            np.sqrt(np.linalg.inv(gn)[:, 0, 0]))


def _unflat(y2, e_r, e_f, m, edge, step, plain=0.0):
    """How far the late plateaus are from flat: their peak to peak from the middle of the half
    period on, % of the step (smoothed against noise; the larger of the two). plain: the length
    of a plain edge (_plain_edge), then all between the two edges."""
    out = 0.0
    for e0, h in ((e_r, e_f - e_r), (e_f, m - (e_f - e_r))):
        # up to where the next edge starts, 1.2 rise times before its mid crossing
        end = max(0.6 * h, min(0.95 * h, h - 1.2 * edge))
        start = 0.5 * h
        if plain:
            start, end = PLAIN_CLEAR * plain, h - PLAIN_CLEAR * plain
            if end - start < EDGE_MIN_FIT * h:
                return math.inf
        v = y2[int(e0 + start):int(e0 + end)]
        nb = max(1, len(v) // 20)
        if len(v) > nb + 1:
            # 20 averages of noise spread over 4 … 5 of their sigma: 6 are no ringing (a gain
            # capture of 5 mV in 2 mV of noise)
            noise = float(np.std(np.diff(v))) / math.sqrt(2 * nb)
            v = np.convolve(v, np.ones(nb) / nb, mode="valid")
            out = max(out, (float(np.ptp(v)) - 6 * noise) / step * 100)
    return out


def _edge_bins(y2, e_r, e_f, m, r, f, dt):
    """The edges' length in bins, for a plateau that may not be flat: the rise time is measured
    against it and can be far off (a 90 % point on the ringing's back), 0.6 of the time to the
    first peak bounds it."""
    n = max(1, int(0.9 * min(e_f - e_r, m - (e_f - e_r))))      # noise: two edges in one bin
    to_peak = max(int(np.argmax(y2[int(e_r):int(e_r) + n])),
                  int(np.argmin(y2[int(e_f):int(e_f) + n]))) + 1
    return min(max([e["rise"] / dt for e in (r, f) if e["rise"]], default=math.inf),
               0.6 * to_peak)


def _plain_edge(y2, e_r, e_f, m, r, f, dt):
    """The edges' length in bins where both are plain ones, their middle half taking its share
    of the time, or 0. A slow or a slew-limited edge is longer than _edge_bins' bound: the
    fit's window reached into the next edge and found ringing that is not there, 15 … 20 %
    above a level that much too low (review TS19-3, repair)."""
    n = int(0.5 * min(e_f - e_r, m - (e_f - e_r)))
    for e, e0, sign in ((r, e_r + m, 1), (f, e_f, -1)):
        if not e["rise"]:
            return 0.0
        v = (sign * y2[int(e0 - n):int(e0 + n)] - e["top"]) / e["step"] + 1
        up, down = np.where(v[n:] >= 0.75)[0], np.where(v[:n + 1] <= 0.25)[0]
        if not (len(up) and len(down)) or n + up[0] - down[-1] < EDGE_PLAIN * e["rise"] / dt:
            return 0.0
    return max(r["rise"], f["rise"]) / dt


def _droops(y2, e_r, e_f, m, edge, step):
    """True where both plateaus fall in a straight line from the edge to the next one, within
    1 % of the step: LF tilt, not ringing."""
    for e0, h, sign in ((e_r, e_f - e_r, 1), (e_f, m - (e_f - e_r), -1)):
        v = sign * y2[int(e0 + max(edge, RINGFIT_FROM * h)):int(e0 + h - 1.2 * edge)]
        if len(v) < max(EDGE_MIN_FIT * h, 8):
            return False
        c = np.polyfit(np.arange(len(v)), v, 1)
        nb = max(1, len(v) // 20)
        r = np.convolve(v - np.polyval(c, np.arange(len(v))), np.ones(nb) / nb, mode="valid")
        if c[0] >= 0 or np.std(r) > FLAT_AGREE * step:
            return False
    return True


def _ring_plateau(y2, e_r, e_f, m, edge):
    """The plateaus of a square wave that still rings (or settles) when the next edge comes,
    from a level and a damped sine fitted to both half periods, or None where the half period
    does not tell the level (review TS19-3). edge: the edges' length in bins; the window is
    from one of it after the mid crossing to 1.2 of it before the next. Returns the plateaus
    and the ringing on them (high, low, ring_r, ring_f: functions of the bins after the
    edge), the ringing's w, a per bin, its amplitude at the start of the window and whether
    the waveform bears the level out."""
    h = min(e_f - e_r, m - (e_f - e_r))
    k0, k1 = max(edge, RINGFIT_FROM * h), h - 1.2 * edge
    if k1 - k0 < max(RINGFIT_MIN * h, 8):
        return None
    k = np.linspace(k0, k1, min(RINGFIT_N, int(k1 - k0)))
    nb = max(1, int(k[1] - k[0]))                    # the bins between two points: averaged
    ys = np.convolve(y2, np.ones(nb) / nb, mode="same")
    at = np.arange(len(y2)) - 0.5 * ((nb - 1) % 2)   # an even number is centred half a bin off
    v = np.stack([np.interp(e_r + k, at, ys), np.interp(e_f + k, at, ys)])

    def droop(n, q):
        """An LF corner's decay by q per half period: from 0 in the middle of the window, its
        slope there 1 per half period (a straight line read the level at the edge 5 % low with
        a corner at a fifth of the frequency)."""
        u = (np.asarray(n, float) - 0.5 * (k0 + k1)) / h
        return np.expm1(q * u) / q if abs(q) > 1e-6 else u

    def best(kk, vv, w, a, q):
        ww, aa = (x.ravel() for x in np.meshgrid(w, a))
        rss, c, gain = _ring_batch(vv, kk, h, ww, aa, None if q is None else droop(kk, q))
        i = int(np.argmin(np.where(gain > RINGFIT_SEARCH, np.inf, rss)))
        return ww[i], aa[i], c[i], float(gain[i]), max(float(rss[i]), 0.0)

    def refine(kk, vv, w, a, q, dw, da, n):
        for _ in range(n):
            w, a, c, gain, rss = best(kk, vv, np.maximum(w + np.linspace(-dw, dw, 5), 0.3),
                                      a * np.exp(np.linspace(-da, da, 5)), q)
            dw, da = 0.4 * dw, 0.4 * da
        return w, a, c, gain, rss

    def fit(q):
        # up to 15 cycles per half period: faster ringing the late median averages out
        s = max(1, len(k) // 100)
        w, a = best(k[::s], v[:, ::s],
                    np.arange(1.0, min(30 * math.pi, 2 * math.pi * h / 8), 1.2),
                    np.geomspace(0.3, 14.0, 8), q)[:2]
        w, a, c, gain, rss = refine(k, v, w, a, q, 1.2, 0.55, 8)
        step = float(c[0, 0] - c[0, 1])
        rms = math.sqrt(rss / (2 * len(k)))
        return (step > 0 and gain <= RINGFIT_GAIN and rms <= RINGFIT_RMS * step), w, a, c, rms

    # with LF tilt the plateau slopes under the ringing; a slope the window cannot tell from
    # the ringing is left out
    q, (ok, w, a, c, rms) = None, fit(None)
    tilted = fit(0.0)
    if tilted[0] and (not ok or tilted[-1] < RINGFIT_TILT * rms):
        q, (ok, w, a, c, rms) = 0.0, tilted
        for _ in range(2):
            q = float(np.clip((c[1, 0] - c[1, 1]) / (c[0, 0] - c[0, 1]), -6, 6))
            w, a, c = refine(k, v, w, a, q, 0.6, 0.3, 4)[:3]
    if not ok:
        return None

    def level(j):
        slope = 0.0 if q is None else c[1, j]
        return lambda n: c[0, j] + slope * droop(n, q or 0.0)

    # A slow amplifier's half period is one hump that falls into the next edge: a level and a
    # ringing fit that as well, 15 … 20 % below what the output reaches, and the generator was
    # raised by that much. The level counts when the waveform turns back up after its highest
    # point, as ringing does, and when the fit without either end of the window finds the same
    # (review TS19-3, repair)
    step, sure = float(c[0, 0] - c[0, 1]), True
    n = np.arange(int(h))
    nb = max(1, int(h / 25))                         # noise turns up and down as well
    ys = np.convolve(y2, np.ones(nb) / nb, mode="same")
    for e0, j, sign in ((e_r, 0, 1), (e_f, 1, -1)):
        above = sign * (ys[int(e0) + n] - level(j)(n))
        rest = above[int(np.argmax(above)):]
        if np.max(above) > RINGFIT_HUMP * step \
                and np.max(rest - np.minimum.accumulate(rest)) < RINGFIT_TURN * step:
            sure = False
    cut = int(RINGFIT_CUT * len(k))
    for part in (slice(cut, None), slice(None, -cut)) if sure else ():
        c_part = refine(k[part], v[:, part], w, a, q, 0.6, 0.3, 5)[2]
        sure = sure and np.max(np.abs(c_part[0] - c[0])) <= RINGFIT_SAME * step

    def ring(j):
        def at_bin(n):
            n = np.asarray(n, float)
            return np.exp(-a * (n - k0) / h) * (c[-2, j] * np.cos(w * n / h)
                                                 + c[-1, j] * np.sin(w * n / h))
        return at_bin
    return (level(0), level(1), ring(0), ring(1), w / h, a / h,
            float(np.max(np.hypot(c[-2], c[-1]))), sure)


def _single_edges(y2, e_r, e_f, m, fitted, dt):
    """Both edges' metrics from _ring_plateau's levels. What is left of the previous edge's
    ringing goes on under the edge and after it, so it is part of the level on either side:
    the rise time, the overshoot and the ringing are then those of one step."""
    high, low, ring_r, ring_f, w, a, amp, _sure = fitted
    r0, f0 = e_r + m, e_f + m                       # the edges, one period on
    out = (_edge(y2, r0, f0, lambda i: low(i - e_f) + ring_f(i - e_f),
                 lambda i: high(i - r0) + ring_f(i - e_f), dt),
           _edge(-y2, e_f, r0, lambda i: -high(i - e_r) - ring_r(i - e_r),
                 lambda i: -low(i - e_f) - ring_r(i - e_r), dt))
    zeta = a / math.hypot(a, w)
    for e in out:
        if zeta < RINGFIT_ZETA and amp > FLAT_MAX / 100 * e["step"]:
            e.update(ring_hz=w / (2 * math.pi) / dt, zeta=zeta)
    return out


def _peaks(y2, e_r, e_f, m, r, f, dt):
    """Peak to peak of the waveform after its edges, without the noise and the ringing."""
    out = 0.0
    for a, b, s, e in ((e_r, e_f, 1, r), (e_f, e_r + m, -1, f)):
        n = max(3, int((e["rise"] or 0.01 * (b - a) * dt) / dt / 2))
        if e["ring_hz"]:
            n = max(n, int(round(1 / (e["ring_hz"] * dt))))
        i0 = int(a + min(4 * n, 0.05 * (b - a)))
        c = np.cumsum(np.concatenate([[0.0], s * y2[i0:int(b - 0.02 * (b - a))]]))
        out += float(np.max(c[n:] - c[:-n])) / n
    return out


def square_metrics(y, period_s):
    """Metrics of one folded period y (rising edge at EDGE_AT). None if it is no square wave.
    overshoot / undershoot are NaN (and rise / fall None) when the plateau decays faster than
    PLATEAU_TAU_FAST half periods; tilt is at most TILT_CAP, f_l is given only below it.
    pp: from the medians over 50 … 95 % of the plateaus (below the levels at the edges when
    the plateaus tilt). jump: the step at the edges, from the plateaus extrapolated to them
    (without overshoot or ringing; the mean of both edges, twice the midband amplitude).
    edge_pp: peak to peak of the plateaus' levels right after the edges, the output's real
    peak without overshoot. Above TILT_MAX_F jump is pp, and edge_pp from the plateaus' lines
    extended back to the edges, where there is no plateau the highest level after a monotonic
    settling, or pp after ringing (never the ringing itself); after a fast decay jump is pp and
    edge_pp the waveform's peak to peak, an upper estimate. edge_pp ≥ pp always.
    Above TILT_MAX_F the half period can end before the ringing: a plateau that is not flat
    is fitted together with it (_ring_plateau), and all of the above is that of one step.
    one_step: True then. unsettled: True where that is not possible either. Then there is no
    overshoot (NaN), rise time or ringing, and jump and edge_pp are the waveform's peak to
    peak, never too low a level (review TS19-3).
    slow: True where the plateau is no single LF roll-off but a gain step at LF (_slow): no
    tilt (None), overshoot (NaN) or rise time then, and jump and edge_pp are the waveform's
    peak to peak after the edges, without noise and ringing.
    clip_ring: the frequency of ringing that is no damped sine (the amplifier clips it), then
    ring_hz and zeta are None; the plateaus are its mean over whole cycles."""
    y = np.asarray(y, float)
    m = len(y)
    dt = period_s / m
    e_r = EDGE_AT * m
    lo0, hi0 = np.percentile(y, [5, 95])
    if hi0 - lo0 <= 0:
        return None
    mid = 0.5 * (lo0 + hi0)
    # the falling edge: not simply the first dip below mid - after an overshoot above ≈ 71 %
    # (ζ ≲ 0.11) the first ringing trough (OS² of the step) already dips below it, and every
    # plateau, the tilt and the ringing were then taken from the wrong segments. It is where
    # the signal goes below mid − EDGE_HYST of the swing (as in edges()), walked back to the
    # mid crossing, and stays below mid over the next quarter period: a ringing trough is
    # followed by the rest of the high plateau (review STEP-R1).
    y_w = np.concatenate([y, y])
    thr = mid - EDGE_HYST * (hi0 - lo0)
    below = y < thr
    i0 = int(e_r) + 1
    starts = i0 + np.where(below[i0:] & ~below[i0 - 1:-1])[0]
    e_f = None
    for i in starts:
        j = int(i)
        while j > i0 and y[j - 1] <= mid:
            j -= 1
        if j <= i0 or np.median(y_w[j:j + m // 4]) >= mid:
            continue
        e_f = j - 1 + (mid - y[j - 1]) / (y[j] - y[j - 1]) if y[j] != y[j - 1] else float(j)
        break
    if e_f is None:
        return None
    y2 = np.concatenate([y, y, y])
    tilt_ok = 1 / period_s <= TILT_MAX_F * 1.001
    def edges_with(high, low_):
        low = lambda i: low_(np.asarray(i, float) % m + (np.asarray(i, float) % m < e_f) * m)  # noqa: E731
        return (_edge(y2, e_r + m, e_f + m, low, lambda i: high(np.asarray(i, float) - m), dt),
                _edge(-y2, e_f, e_r + m, lambda i: -high(i), lambda i: -low_(i), dt))

    h_hi, h_lo = e_f - e_r, m - (e_f - e_r)

    def passes(use_line, ring_r=None, ring_f=None, **kw):
        """(rising edge, falling edge, a fit at the τ bound, the shorter τ in bins)"""
        (high, fh, th), (low_, fl, tl) = (_plateau(y2, e_r, e_f, use_line, ring_r, **kw),
                                          _plateau(y2, e_f, e_r + m, use_line, ring_f, **kw))
        return edges_with(high, low_) + (fh or fl, min(th * h_hi, tl * h_lo))

    r, f, at_bound, _ = passes(tilt_ok)
    fitted, unsettled, at_edge = None, False, 0.0
    if not tilt_ok:
        edge = _edge_bins(y2, e_r, e_f, m, r, f, dt)
        step = abs(r["step"]) or math.inf
        unflat = _unflat(y2, e_r, e_f, m, edge, step)
        plain = _plain_edge(y2, e_r, e_f, m, r, f, dt)
        if plain > edge:
            # a slow edge: a slew-limited one that starts in the late part is no ringing.
            # Where it leaves no room for a fit, the late part alone is no proof either: the
            # hump of a slow amplifier is flat there
            clear = _unflat(y2, e_r, e_f, m, edge, step, plain)
            room = min(h_hi, h_lo) - 2.2 * plain >= RINGFIT_MIN * min(h_hi, h_lo)
            unflat = min(unflat, clear) if room else clear
        window = max(edge, plain)
        fitted = _ring_plateau(y2, e_r, e_f, m, window)
        if fitted and unflat <= FLAT_MAX and abs(
                (fitted[0](0.7 * h_hi) - fitted[1](0.7 * h_lo)) / step - 1) <= FLAT_AGREE:
            # flat, and the same level: as measured, but not below the fitted level at the edge
            at_edge = float(fitted[0](0.0) - fitted[1](0.0))
            fitted = None
        elif fitted:
            one = _single_edges(y2, e_r, e_f, m, fitted, dt)
            longer = max(_edge_bins(y2, e_r, e_f, m, *one, dt),
                         _plain_edge(y2, e_r, e_f, m, *one, dt))
            if longer > 1.05 * window:
                # against a plateau read far too low the edge was too short, and the window
                # reached into the next one
                again = _ring_plateau(y2, e_r, e_f, m, longer)
                if again:
                    fitted = again
                    one = _single_edges(y2, e_r, e_f, m, fitted, dt)
            if fitted[-1]:
                r, f = one
            else:
                fitted = None
        if not (fitted or at_edge):
            unsettled = unflat > FLAT_MAX and not _droops(y2, e_r, e_f, m, edge, step)
    # rings of a first pass not at the τ bound (at it, its misfit reads as ringing)
    ring0 = (None, None) if at_bound else (_ring_bins(r, dt), _ring_bins(f, dt))
    # a slow edge (HF roll-off: 1 kHz through an 8 kHz ζ 0.7 low-pass rises in 43 µs) is still
    # settling at 20 % of the half period: the exponential followed its settling, and the
    # fast-decay refit below took that for an LF decay (tilt 99.9 %, overshoot NaN, no rise
    # time on a DC-coupled amplifier; 6 kHz ζ 0.7: tilt 61 %). Its plateaus are fitted again
    # from EDGE_SETTLE rise times after it, and if it does not overshoot, with its settling
    # (review DSP10-1)
    rise_b = max([v / dt for v in (r["rise"], f["rise"]) if v], default=0.0)
    edge = rise_b if tilt_ok and EDGE_SETTLE * rise_b > 0.2 * min(h_hi, h_lo) else 0.0
    settle = False
    if edge:
        r, f, at_bound, _ = passes(True, edge=edge)
        settle = max(r["overshoot"], f["overshoot"]) < SETTLE_OS
        if settle:
            r, f, at_bound, _ = passes(True, edge=edge, settle=True)
    tau_min = PLATEAU_TAU_MIN
    if tilt_ok and at_bound and max(r["ring_left"], f["ring_left"]) < RING_LEFT_WARN:
        # a plateau at PLATEAU_TAU_MIN decays faster (f_L above ≈ 1.27 f): the fit stuck at
        # the bound and its extrapolation back to the edge was wrong (50 Hz with f_L 70 … 80
        # Hz: overshoot 26 … 70 %, tilt > 100 %, and its misfit taken for ringing). Fitted
        # again from PLATEAU_TAU_FAST - unless ringing that lasts to the next edge is what
        # bent it, as before (review DSP9-2). Only a decay well slower than the edge itself
        # is the LF roll-off's; a faster one follows the edge's settling (9 kHz ζ 0.6 at 1 kHz:
        # τ 64 µs for a rise of 33 µs; a real f_L of 7 f: 23 µs for 1.7 µs), and the first fit
        # stands - unless it is impossible, a tilt above 100 % (f_L 3 f with an 8 kHz edge:
        # τ 45 µs for a rise of 21 µs, overshoot 73 %) (review DSP10-1)
        r2, f2, at2, tau2 = passes(True, tau_min=PLATEAU_TAU_FAST, edge=edge, settle=settle)
        if tau2 > EDGE_TAU_K * rise_b or r["tilt"] + f["tilt"] > 200:
            tau_min = PLATEAU_TAU_FAST
            r, f, at_bound = r2, f2, at2
    if tilt_ok:
        # ringing that has not decayed by 20 % of the half period can be absorbed by a short
        # exponential plateau: no ring was found, the second pass never ran, and tilt and
        # overshoot were wrong without a warning (1 kHz, 21 kHz ζ 0.05: tilt 19.7 %, overshoot
        # 58.5 % for 88.7 %; 7 kHz ζ 0.2: tilt −68 %). An edge without a ring is looked at
        # again on a line-only plateau fitted over its second half, which cannot follow the
        # ringing. Only light ringing is taken from it: that is what an exponential absorbs,
        # while the bow of a fast LF decay above that line reads as a heavily damped "ring"
        # (ζ ≈ 0.8 at ≈ 2.4 f) (review DSP9-1)
        # (and a ring the first pass found stays found when the refit after a slow edge
        # absorbs it: 888 Hz with 11 kHz ζ 0.54 lost its 9.3 kHz ring, review DSP10-1)
        ring_r, ring_f = _ring_bins(r, dt) or ring0[0], _ring_bins(f, dt) or ring0[1]
        if not (ring_r and ring_f):
            rl, fl, _, _ = passes(True, curve=False, at=RING_FIND_AT, edge=edge)
            ring_r = ring_r or _ring_bins(rl, dt, RING_FIND_ZETA)
            ring_f = ring_f or _ring_bins(fl, dt, RING_FIND_ZETA)
        if ring_r or ring_f:
            # second pass: the plateaus fitted after (and with) the ringing found in the first
            # (review DSP8-1)
            r, f, at_bound, _ = passes(True, ring_r, ring_f, tau_min=tau_min, edge=edge,
                                       settle=settle)
        all_ = at_bound and tau_min < PLATEAU_TAU_MIN
        claim = TILT_CAP if all_ else 0.5 * (r["tilt"] + f["tilt"])
        if abs(claim) > BENT_TILT:
            if _bent(y2, e_r, e_f, m, claim, all_):
                # a real decay (a shelf's) is found again by a fit that starts later
                again = 0.0
                if not all_:
                    r2, f2, _, _ = passes(True, ring_r, ring_f, tau_min=tau_min, edge=edge,
                                          settle=settle, at=BENT_AGAIN)
                    again = 0.5 * (r2["tilt"] + f2["tilt"])
                if abs(again - claim) > BENT_SAME * abs(claim) or _bent(
                        y2, e_r, e_f, m, again, False):
                    # the late half alone, with what is left of the ringing: there it no
                    # longer clips, and is a damped sine
                    r, f, _, _ = passes(True, ring_r, ring_f, curve=False, at=RING_FIND_AT,
                                        edge=edge)
                    if abs(r["tilt"] + f["tilt"]) < BENT_REST * (r["ring_left"]
                                                                 + f["ring_left"]):
                        # its line follows what is left of the ringing: the level is its median
                        r, f, _, _ = passes(False)
                    at_bound = False
    fast = at_bound and tau_min < PLATEAU_TAU_MIN
    clip_ring = None
    if tilt_ok and not (r["ring_hz"] and f["ring_hz"]) and not (r["slow"] and f["slow"]):
        # it swings regularly, but no damped sine was found: ringing that the amplifier clips.
        # The exponentials followed its rest (15 kHz ζ 0.08 at 1 kHz: tilt −75 %; 13 kHz ζ
        # 0.18: the level 26 % high), and "no ringing" was said (review SQ22-4)
        n = _swings(y2, e_r, e_f, m)
        if n:
            for flat in (False, True):
                r, f = edges_with(_mean_plateau(y2, e_r, e_f, mid, 2 * n, flat),
                                  _mean_plateau(y2, e_f, e_r + m, mid, 2 * n, flat))
                if abs(r["tilt"] + f["tilt"]) >= SWING_REST * (r["ring_left"] + f["ring_left"]):
                    break
            clip_ring, fast = 1 / (2 * n * dt), False
            for e in (r, f):
                e.update(ring_hz=None, zeta=None, slow=False)
    hi = _middle(y2, e_r, e_f - e_r)
    lo = _middle(y2, e_f, m - e_f + e_r)
    tilt = 0.5 * (r["tilt"] + f["tilt"]) if tilt_ok else None
    f_l = None
    if fast:
        # the plateau decays faster than PLATEAU_TAU_FAST (f_L above ≈ 6 f): its level at the
        # edge cannot be extrapolated, so the overshoot (NaN), the 10 … 90 % points and f_L
        # are not measured, and the tilt is "all of it" (review DSP9-2)
        tilt = TILT_CAP
        for e in (r, f):
            e.update(overshoot=math.nan, rise=None)
    # a gain step at LF: no one plateau, so no tilt, overshoot or rise time, and the level is
    # the waveform's own peak after the edge (reviews SQ21-2, SQ21-8)
    slow = tilt_ok and not fast and r["slow"] and f["slow"]      # both edges show it
    if slow:
        tilt = None
    if tilt is not None:
        # above 99.9 % f_L = 2 f atanh(tilt) / π cannot be told apart (it was capped at
        # 2.4 f), and a tilt above 100 % is an extrapolation error (review DSP9-2)
        tilt = min(tilt, TILT_CAP)
        if 0.05 < tilt < TILT_CAP:
            f_l = 2 / period_s * math.atanh(tilt / 100) / math.pi
    if fitted:
        hi, lo = float(fitted[0](0.7 * h_hi)), float(fitted[1](0.7 * h_lo))
    pp = hi - lo
    # the step and the output's peak at the edges, for the level and the power check: with LF
    # tilt the late-plateau median pp is below both (40 Hz with f_L 10 Hz: pp 0.78 of the
    # step, the peak 1.37 of it) (contract C2 with step_tab, review HIS10-1)
    if slow:
        jump = edge_pp = _peaks(y2, e_r, e_f, m, r, f, dt)
    elif tilt_ok and tilt < TILT_CAP:
        jump = 0.5 * (r["step"] + f["step"])
        edge_pp = r["top"] + f["top"]
    else:
        jump = pp
        if fitted:
            edge_pp = max(pp, float(fitted[0](0.0) - fitted[1](0.0)))
        elif tilt_ok or unsettled:
            # a fast decay, or a tilt of all of it (no better known; 51 Hz with f_L 320 Hz read
            # an edge_pp of 0.09 for a spike of 3.5): all of it is the decaying spike. Nor is
            # a plateau known that still rings: the median of it was up to 2x too low, and
            # the output was driven that much above the Output level (review TS19-3)
            edge_pp = float(np.ptp(y))
            if unsettled:
                jump = edge_pp               # nor is there a step to measure the gain from
        else:
            def settled(e, h):
                """bins after the edge to its overshoot and ringing's end"""
                ring = _ring_bins(e, dt)
                return min(RING_START_MAX * h, max(
                    0.2 * h, EDGE_SETTLE * e["rise"] / dt if e["rise"] else 0.0,
                    RING_DECAY / ring[1] if ring and ring[1] > 0 else 0.0))

            def extrapolated(e0, e, h, sign):
                """the plateau's level at the edge: its line extended back to it (LF tilt),
                fitted after the overshoot together with the edge's ringing (a damped sine)
                where one was found. None where there is no plateau to extrapolate."""
                start = settled(e, h)
                # up to two rise times before the next edge, which a slow one starts before
                # 95 % of the half period (as _edge's residual)
                end = min(0.95 * h, h - 2 * e["rise"] / dt) if e["rise"] else 0.95 * h
                if end - start < max(EDGE_MIN_FIT * h, 8):
                    # the edge has not settled before the next one starts (10 kHz into 30
                    # kHz ζ 0.7), or too few samples
                    return None
                i = np.arange(int(e0 + start), int(e0 + end))
                v = sign * y2[i]
                k = (i - e0).astype(float)
                ring = _ring_bins(e, dt)
                extra = []
                if ring:
                    if ring[0] * len(i) < 3 * math.pi or ring[1] * start < 0.5 * RING_DECAY \
                            or e["ring_left"] > RING_LEFT_WARN:
                        # under 1.5 of its cycles there, not decayed to below e^-2.5 of it by
                        # then, or ringing into the next edge (10 kHz into 30 kHz ζ 0.1 read
                        # 2.9x, 5 kHz into 40 kHz ζ 0.1 1.05x)
                        return None
                    env = np.exp(-ring[1] * (k - k[0]))
                    extra = [env * np.cos(ring[0] * k), env * np.sin(ring[0] * k)]
                w = k[-1] - k[0]
                u = (k - k.mean()) / w                         # −0.5 … 0.5 over the window
                c = np.linalg.lstsq(np.column_stack([np.ones_like(u), u, u * u] + extra), v,
                                    rcond=None)[0]
                if abs(c[2]) > LEVEL_CURVE * abs(c[1]):
                    # bent like a decay faster than the window (an exponential of τ has a
                    # curvature of W / 2τ of its slope over a window W, an LF roll-off's τ is
                    # several half periods): the edge's own settling, or its ringing not
                    # fitted well (10 kHz into 30 kHz ζ 0.5 … 0.7: the line read 1.09 …
                    # 1.17x, 2 kHz into 30 kHz ζ 0.1 1.19x)
                    return None
                c = np.linalg.lstsq(np.column_stack([np.ones_like(u), u] + extra), v,
                                    rcond=None)[0]
                # an LF corner's decay, not a line: towards the middle of the two plateaus
                mid_ = sign * 0.5 * (hi + lo)
                a = max(c[0] - mid_, 1e-3 * (hi - lo))
                # (the exponent only runs away in noise)
                return float(mid_ + a * math.exp(min(50.0, -c[1] * k.mean() / w / a)))

            def level(e0, e, h, sign):
                """the plateau's level right after the edge, without overshoot or ringing:
                extrapolated(), or where there is no plateau to extrapolate:
                - after ringing, None (the late median, as in pp);
                - after a monotonic settling, the highest level after it (smoothed against
                  noise): no overshoot there to take for the peak (a slow edge with LF tilt
                  that does not settle in the half period);
                - after a monotonic fall from an "overshoot" above LEVEL_OS without a ring,
                  an LF decay too fast for a plateau (f_L ≈ f / 2, which bends the 10 … 90 %
                  points too): the higher of that and its line extended back, as before.
                The plateau's highest level after the overshoot was taken before, and ringing
                not yet decayed at RING_START_MAX of the half period (10 kHz into 50 kHz ζ
                0.2: 1.53x the plateau) or the noise of a small probe capture read as the
                peak: the square wave was driven 20 … 35 % below the Output level (review
                HIS10-1)"""
                lv = extrapolated(e0, e, h, sign)
                if lv is not None or _ring_bins(e, dt):
                    return lv
                i = np.arange(int(e0 + settled(e, h)), int(e0 + 0.95 * h))
                if len(i) < 8:
                    return None
                v = sign * y2[i]
                nb = max(3, len(i) // 50)
                sm = np.convolve(v, np.ones(nb) / nb, mode="valid")
                up = float(np.max(sm - np.minimum.accumulate(sm)))
                down = float(np.max(np.maximum.accumulate(sm) - sm))
                if min(up, down) > 0.2 * float(np.ptp(sm)):
                    return None                       # up and down: ringing not found
                if e["overshoot"] > LEVEL_OS and down >= up:
                    return max(float(np.max(v)), float(np.polyfit(i - e0, v, 1)[1]))
                return float(np.max(sm))

            # where there is no plateau to extrapolate, the late median as in pp
            lv_r, lv_f = level(e_r, r, h_hi, 1), level(e_f, f, h_lo, -1)
            edge_pp = max(at_edge, (hi if lv_r is None else lv_r)
                          + (-lo if lv_f is None else lv_f))
    # neither is above the waveform's own peak to peak: a plateau extrapolated over a slow
    # edge can be (f_L 3 f with an 8 kHz edge: jump 5.3 for 2) (review DSP10-1)
    top = float(np.ptp(y))
    jump = min(jump, top) if math.isfinite(jump) and jump > 0 else pp
    edge_pp = min(edge_pp, top)
    if not edge_pp >= pp:
        edge_pp = pp
    if slow:
        for e in (r, f):
            e.update(overshoot=math.nan, rise=None)
    if unsettled:
        for e in (r, f):
            e.update(overshoot=math.nan, rise=None, ring_hz=None, zeta=None)
    rises = [v for v in (r["rise"], f["rise"]) if v]
    rings = [(e["ring_hz"], e["zeta"]) for e in (r, f) if e["ring_hz"]]
    return dict(
        pp=pp, jump=jump, edge_pp=edge_pp, hi=hi, lo=lo, rise=r["rise"], fall=f["rise"],
        overshoot=r["overshoot"], undershoot=f["overshoot"],
        ring_hz=float(np.mean([v[0] for v in rings])) if rings else None,
        zeta=float(np.mean([v[1] for v in rings])) if rings else None,
        tilt=tilt, f_l=f_l, f_h=0.35 / float(np.mean(rises)) if rises else None,
        e_r=e_r, e_f=e_f, dt=dt, duty=(e_f - e_r) / m,
        ring_left=max(r["ring_left"], f["ring_left"]), one_step=bool(fitted),
        unsettled=unsettled, slow=slow, clip_ring=clip_ring)


# --------------------------------------------------------------------------- #
# Oscillation check
# --------------------------------------------------------------------------- #
def bh4(n):
    k = np.arange(n) / n
    return (0.35875 - 0.48829 * np.cos(2 * np.pi * k) + 0.14128 * np.cos(4 * np.pi * k)
            - 0.01168 * np.cos(6 * np.pi * k))


BH4_LOBE = 4.0            # BH4 main lobe half width, bins (sidelobes below −92 dB)
HARM_SNR = 4.0            # a harmonic is masked when it stands this far above the floor
HARM_TOL = 0.5            # bins: a peak this close to k·f0 (plus CLOCK_PPM) is a harmonic
CLOCK_PPM = 100e-6        # generator against scope clock
HARM_MAX_F = 100e3        # harmonics are masked up to here (see harmonic_mask)
LOCKED_RISE = 1.5         # _locked(): a masked harmonic this much above all those between a
LOCKED_FROM = 0.4         # and this part of its frequency is no distortion


def _peak_pos(spec, m):
    """Fractional bin of the peaks at bins m (parabola through the log spectrum)."""
    a, b, c = (np.log(spec[m + s] + 1e-30) for s in (-1, 0, 1))
    den = a - 2 * b + c
    return m + np.where(den < 0, 0.5 * (a - c) / np.where(den < 0, den, -1), 0.0)


def resolves_harmonics(f0, df):
    """Harmonics of f0 further apart than 2.5 main lobes: they can be told from other lines."""
    return bool(f0) and f0 / df >= 2.5 * BH4_LOBE


def harmonic_mask(spec, df, f0, sel, floor, f_max=HARM_MAX_F):
    """Bins of `sel` within the main lobe of a harmonic of f0 (up to f_max) that stands above
    the floor. Only harmonics actually there are masked: a clean amplifier keeps the whole
    band, and an oscillation's sidebands (offset from the harmonics by f_osc mod f0) stay
    visible. A peak counts as a harmonic when it lies within HARM_TOL bins of k·f0. Tones too
    close for the window to resolve their harmonics are not masked at all. Above f_max the
    distortion of a sine below clipping is negligible, while an oscillation burst that starts
    at the same point of every cycle is periodic with the tone: its lines are harmonics too,
    and must count."""
    mask = np.zeros(len(spec), bool)
    if not resolves_harmonics(f0, df):
        return mask
    idx = np.where(sel)[0]
    if len(idx) == 0:
        return mask
    k = np.arange(max(1, math.ceil((idx[0] - BH4_LOBE) * df / f0)),
                  math.floor((min(idx[-1] * df, f_max) + BH4_LOBE * df) / f0) + 1)
    p = k * f0 / df                                   # fractional bin of each harmonic
    p = p[(p > 1) & (p < len(spec) - 2)]
    if len(p) == 0:
        return mask
    tol = HARM_TOL + CLOCK_PPM * p
    j = np.round(p).astype(np.int64)
    cand = np.clip(np.stack([j - 1, j, j + 1]), 1, len(spec) - 2)
    m = cand[np.argmax(spec[cand], axis=0), np.arange(len(j))]
    real = ((spec[m] > HARM_SNR * floor) & (spec[m] >= spec[m - 1]) & (spec[m] >= spec[m + 1])
            & (np.abs(_peak_pos(spec, m) - p) <= tol))
    if not np.any(real):
        return mask
    pr, tr = p[real], tol[real]
    lo = np.clip(np.ceil(pr - BH4_LOBE - tr).astype(np.int64), 0, len(spec))
    hi = np.clip(np.floor(pr + BH4_LOBE + tr).astype(np.int64) + 1, 0, len(spec))
    cnt = np.zeros(len(spec) + 1, np.int64)           # union of the lobes, no loop
    np.add.at(cnt, lo, 1)
    np.add.at(cnt, hi, -1)
    mask = np.cumsum(cnt[:-1]) > 0
    return mask & sel


def _locked(spec, df, f0, harm, enbw):
    """What harmonic_mask() left out, where it does not look like distortion: dict(rms, f), or
    None. Distortion falls off with the order; a burst of oscillation at the same point of
    every cycle is periodic with the tone, and its harmonics rise again around the frequency
    it oscillates at (review SQ21-5: 23 mV rms at 25 ... 60 kHz read "none")."""
    idx = np.flatnonzero(harm)
    if len(idx) == 0:
        return None
    rms = float(np.sqrt(np.sum(spec[idx] ** 2) / enbw))
    i = int(idx[np.argmax(spec[idx])])
    k = int(round(i * df / f0))
    low = [n for n in range(2, k) if LOCKED_FROM * k <= n <= 0.9 * k]
    if rms < OSC_NOTE or not low:
        return None
    near = [float(np.max(spec[max(0, int(n * f0 / df) - 1):int(n * f0 / df) + 3])) for n in low]
    if spec[i] <= LOCKED_RISE * max(near):
        # rising nowhere: distortion. The burst's lowest harmonics can be its largest ones
        # only when it oscillates below the band
        return None
    return dict(rms=rms, f=k * f0)


def _tukey(n, frac=0.05):
    """Flat window with Hann tapers of frac·n at each end: a flat residual in the middle,
    and the taper keeps the remaining tone's leakage out of the band."""
    w = np.ones(n)
    m = max(1, int(frac * n))
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(m) / m)
    w[:m] = ramp
    w[n - m:] = ramp[::-1]
    return w


def _sideband_window(spec, sel_nh, i, df, f0, floor, base):
    """(lo, hi) of the sideband sum around the line at bin i. Starts at ±max(3 f0, 3 kHz)
    plus the BH4 main-lobe margin, then widens in steps of one tone spacing while the next
    shell around it still holds significant power (needed for short gated bursts, whose
    sidebands reach far beyond ±3 f0; review DSP6-3). Stops at two consecutive shells that
    are no more than 8× the expected noise or 1e-5 of the power collected so far."""
    n = len(spec)
    lo, hi = max(0, i - base), min(n - 1, i + base)

    def power(a, b):
        m = sel_nh[a:b + 1]
        return float(np.sum(spec[a:b + 1][m] ** 2))

    if not f0 or f0 <= 0:
        return lo, hi
    step = max(1, int(round(f0 / df)))
    p_noise = floor * floor / math.log(2.0)       # mean power per noise bin (median -> mean)
    cum, quiet = power(lo, hi), 0
    # probe shells outward without adding a quiet one to the window: a shell with no
    # significant power is only kept if a later shell turns out to hold signal (so that
    # the window stays contiguous). The old code included the first quiet shell, which
    # over-read clean noise by one shell (review DSP7-5).
    plo, phi = lo, hi
    for _ in range(1000):
        nlo, nhi = max(0, plo - step), min(n - 1, phi + step)
        if (nlo == plo and nhi == phi) or i - plo >= n // 4 or phi - i >= n // 4:
            break
        idx = np.r_[np.arange(nlo, plo), np.arange(phi + 1, nhi + 1)]
        idx = idx[sel_nh[idx]]
        sig = float(np.sum(spec[idx] ** 2)) if len(idx) else 0.0
        if sig <= max(8.0 * p_noise * len(idx), 1e-5 * cum):
            quiet += 1
            if quiet >= 2:
                break
        else:
            quiet = 0
            lo, hi = nlo, nhi
            cum += sig
        plo, phi = nlo, nhi
    return lo, hi


def waveform_clipped(x):
    """True when a driven waveform itself looks clipped: flat-topped or square-like.
    x is one record or several (records × samples). Each record is lightly smoothed
    (16 samples) so scope noise and 12-bit quantisation do not turn a plateau into a
    slope: the driven check runs at 10 MSa/s, where 10 kHz still has 1000 samples per
    period. A clean sine has a crest factor of about 1.41, a kurtosis of 1.5 and, in the
    top 1 % band of a peak, only about a third of its samples within 0.1 % of the peak.
    Smooth compression (tanh drives 1.2–3) is still rounded and keeps that share near a
    third; hard clipping flattens the top, so most samples in the top band sit within
    0.1 % of the peak (ratio >= 0.74 at a 1 % clip and >= 0.92 at a 5 % clip), and a
    square wave is near-constant (very low crest and kurtosis). A parasitic oscillation
    on the peaks changes none of these much, while a clipped output does even when the
    scope range has headroom (review HIS7-8)."""
    xs = [x] if np.ndim(x) == 1 else x
    if len(xs) == 0:
        return False
    total = sum(len(v) for v in xs)
    stride = max(1, total // 2_000_000)
    parts = []
    for v in xs:
        z = np.asarray(v, float)[::stride]
        if len(z) >= 32:
            k = np.ones(16) / 16
            z = np.convolve(np.pad(z, (8, 7), mode="edge"), k, mode="valid")
        parts.append(z)
    z = np.concatenate(parts)
    z = z - z.mean()
    # the scope's quantisation step, from the first record's raw samples (0 for unquantised
    # data): a record holding only part of a slow cycle (20 Hz in 6.5 ms) can have a side
    # whose 1 % band below the peak is narrower than one step, and then every sample in it
    # sits on one code and looks flat - a sine with 20 % H3 was taken for clipped. A side
    # whose band is narrower than one step cannot show its shape and is not judged
    # (review DSP8-5).
    lv = np.unique(np.asarray(xs[0], float)[:200_000])
    q = float(np.median(np.diff(lv))) if len(lv) > 1 else 0.0
    rms = float(np.sqrt(np.mean(z * z)))
    if rms <= 0:
        return False
    crest = float(np.max(np.abs(z))) / rms
    kurt = float(np.mean(z ** 4)) / rms ** 4
    if crest < 1.15 and kurt < 1.15:        # square-like (tanh drive 3 is 1.21 / 1.18)
        return True

    def flat(v):
        if len(v) < 16:
            return False
        p = float(np.percentile(v, 99.5))
        if p <= 0 or 0.01 * p < q:
            return False
        broad = float(np.mean(v >= 0.99 * p))
        tight = float(np.mean(v >= 0.999 * p))
        return tight >= 0.04 and tight >= 0.55 * broad

    return flat(z[z > 0]) or flat(-z[z < 0])


def oscillation(x, fs, f0=None, band=OSC_BAND, clipped=False):
    """Wideband check of one channel. f0: the test tone, the generator's actual frequency
    (None or 0 = idle). x: one record, or several (records × samples) whose power spectra are
    averaged. A record holding fewer than 10 periods (2.5 lobes: its harmonics could not be told
    from sidebands anyway) is analysed in quarter-length segments overlapping by 3/4, so that
    an oscillation on part of the cycle counts the same wherever it falls in the record; the
    records then add the rest of the cycle. The residual is that of the first record.
    clipped: the driven capture's output clipped; the verdict is then "clipped" (the
    harmonics of the flattened waveform cannot be told from an oscillation)."""
    xs = [x] if np.ndim(x) == 1 else x
    x = np.asarray(xs[0], float)
    n = len(x)
    seg = n // 4 if f0 and not resolves_harmonics(f0, fs / n) else n
    w = bh4(seg)
    p, cnt = np.zeros(seg // 2 + 1), 0
    for xi in xs:
        xi = np.asarray(xi, float)
        for s0 in range(0, n - seg + 1, max(1, seg // 4)):
            y = xi[s0:s0 + seg]
            p += np.abs(np.fft.rfft((y - y.mean()) * w)) ** 2
            cnt += 1
    spec = np.sqrt(p / cnt) * 2 / w.sum() / math.sqrt(2)   # V rms
    fr = np.fft.rfftfreq(seg, 1 / fs)
    df = fs / seg
    hi = min(band[1], 0.49 * fs)
    sel = (fr >= band[0]) & (fr <= hi)
    above = fr >= band[0]                             # noise floor: not from a narrow band
    floor = float(np.median(spec[above])) if np.any(above) else 0.0
    # a clipped driven waveform's harmonics reach up the whole band; masking them changes
    # only the line / level / masked readings, the verdict is "clipped" either way (DSP6-4)
    harm = harmonic_mask(spec, df, f0, sel, floor,
                         f_max=fs / 2 if (clipped and f0) else HARM_MAX_F)
    sel_nh = sel & ~harm
    enbw = 2.004                                      # BH4 noise bandwidth, bins
    band_rms = float(np.sqrt(np.sum(spec[sel_nh] ** 2) / enbw))
    line_harm = None
    if np.any(sel_nh):
        i = int(np.argmax(np.where(sel_nh, spec, -1.0)))
        line_v, line_f = float(spec[i]), float(fr[i])
        if resolves_harmonics(f0, df) and 0 < i < len(spec) - 1:
            pos = float(_peak_pos(spec, np.array([i]))[0])
            k = round(pos * df / f0)
            if abs(pos - k * f0 / df) <= HARM_TOL + CLOCK_PPM * pos:
                line_harm = k                         # on the tone's comb (locked to it)
        # an oscillation on part of the cycle is spread into sidebands f_osc ± k·f0: add them up
        base = int(math.ceil(max(3 * (f0 or 0), 3e3) / df + BH4_LOBE))
        lo, hi_w = _sideband_window(spec, sel_nh, i, df, f0, floor, base)
        win = sel_nh[lo:hi_w + 1]
        level = float(np.sqrt(np.sum(spec[lo:hi_w + 1][win] ** 2) / enbw))
        level = max(level, line_v)
        verdict = "oscillation" if level >= OSC_WARN else "note" if level >= OSC_NOTE else "ok"
    else:                                             # all of the band is the tone's harmonics
        line_v, line_f, level, verdict = 0.0, None, 0.0, "masked"
    locked = _locked(spec, df, f0, harm, enbw) if f0 and not clipped else None
    if locked and verdict == "ok":
        verdict = "note"
    if clipped and f0:
        verdict = "clipped"
    # band-passed residual in time: the tone fitted at its known frequency and removed (so it
    # does not leak into the band), then an FFT band-pass without the harmonics - shows where
    # in the cycle it oscillates
    r = x - x.mean()
    if f0:
        t = np.arange(n) / fs
        a = np.column_stack([np.cos(2 * np.pi * f0 * t), np.sin(2 * np.pi * f0 * t), np.ones(n)])
        r = x - a @ np.linalg.lstsq(a, x, rcond=None)[0]
    rf = np.fft.rfft(r * _tukey(n))
    fr_n = np.fft.rfftfreq(n, 1 / fs)
    rf[(fr_n < band[0]) | (fr_n > hi)] = 0
    if seg == n:
        rf[harm] = 0
    resid = np.fft.irfft(rf, n)
    return dict(f0=f0, freqs=fr, spectrum=spec, band=(band[0], hi), line_v=line_v, level=level,
                line_f=line_f, line_harm=line_harm, band_rms=band_rms, residual=resid,
                verdict=verdict, locked=locked,
                masked=float(np.sum(harm)) / max(1, int(np.sum(sel))),
                floor=float(np.median(spec[sel_nh])) if np.any(sel_nh) else 0.0)


MB_BAND = (0.2, 20.0)      # motorboating: the band of the slow line, Hz
MB_PUMP_BAND = (0.2, 8.0)  # … and of the envelope's pumping (the envelope is read at 20 Hz)
MB_BLOCK_S = 0.05          # envelope: rms of the record above MB_HP_HZ over 50 ms blocks
MB_HP_HZ = 30.0            # the envelope is that of what lies above the slow band (hum, noise)
MB_PUMP_WARN = 0.20        # envelope pumping (peak modulation) of 20 % or more: motorboating
MB_PUMP_NOTE = 0.05        # 5 %: worth a look
MB_PUMP_MIN_V = 0.5e-3     # an envelope below 0.5 mV rms is too quiet to judge pumping


def motorboating(x, fs):
    """Motorboating check of one channel from a long idle record (DC coupled, ~21 s): the
    largest line between 0.2 and 20 Hz (V rms, with its window lobe; the record is
    detrended first so slow drift does not leak into the band), and the pumping of the
    envelope of what lies above 30 Hz (hum and noise; a supply that motorboats modulates
    them): the rms over 50 ms blocks, whose largest component between 0.2 and 8 Hz is given
    as the peak modulation (a fraction of the mean). Verdict "motorboating" from OSC_WARN or
    MB_PUMP_WARN, "note" from OSC_NOTE or MB_PUMP_NOTE, else "ok"; pumping is not judged
    (None) on an envelope below MB_PUMP_MIN_V."""
    x = np.asarray(x, float)
    n = len(x)
    t = np.arange(n) / fs
    x = x - np.polyval(np.polyfit(t, x, 1), t)              # offset and drift
    w = bh4(n)
    spec = np.abs(np.fft.rfft(x * w)) * 2 / w.sum() / math.sqrt(2)     # V rms of a line
    fr = np.fft.rfftfreq(n, 1 / fs)
    df = fs / n
    sel = (fr >= MB_BAND[0]) & (fr <= MB_BAND[1])
    line_v, line_f = 0.0, None
    if np.any(sel):
        i = int(np.argmax(np.where(sel, spec, -1.0)))
        lo, hi = max(0, i - 2), min(len(spec), i + 3)       # the BH4 lobe (±2 bins)
        line_v = float(math.sqrt(np.sum(spec[lo:hi] ** 2) / 2.004))
        line_f = float(fr[i])
    # envelope of the content above the slow band
    xf = np.fft.rfft(x)
    xf[fr < MB_HP_HZ] = 0
    hp = np.fft.irfft(xf, n)
    blk = max(1, int(round(MB_BLOCK_S * fs)))
    m = n // blk
    env = np.sqrt(np.mean(hp[:m * blk].reshape(m, blk) ** 2, axis=1))
    env_mean = float(np.mean(env)) if m else 0.0
    pump, pump_f = None, None
    if m >= 16 and env_mean >= MB_PUMP_MIN_V:
        fe = 1 / (blk / fs)
        we = np.hanning(m)
        es = np.abs(np.fft.rfft((env - env_mean) * we)) * 2 / we.sum()     # peak amplitude
        fre = np.fft.rfftfreq(m, 1 / fe)
        sel_e = (fre >= MB_PUMP_BAND[0]) & (fre <= min(MB_PUMP_BAND[1], 0.45 * fe))
        if np.any(sel_e):
            k = int(np.argmax(np.where(sel_e, es, -1.0)))
            lobe = es[max(0, k - 1):k + 2]                      # Hann: ±1 bin, ENBW 1.5
            pump_f = float(fre[k])
            # the 50 ms blocks average the envelope: their sinc droop taken out
            pump = float(math.sqrt(np.sum(lobe ** 2) / 1.5) / env_mean
                         / np.sinc(pump_f * blk / fs))
    if line_v >= OSC_WARN or (pump is not None and pump >= MB_PUMP_WARN):
        verdict = "motorboating"
    elif line_v >= OSC_NOTE or (pump is not None and pump >= MB_PUMP_NOTE):
        verdict = "note"
    else:
        verdict = "ok"
    return dict(line_v=line_v, line_f=line_f, pump=pump, pump_f=pump_f, env_rms=env_mean,
                verdict=verdict, df=df, seconds=n / fs)


def log_decimate(freqs, spec, f_lo, f_hi, n_out=1500):
    """Max-hold onto log-spaced bins (keeps narrow lines visible in a plot)."""
    edges_ = np.geomspace(f_lo, f_hi, n_out + 1)
    idx = np.searchsorted(freqs, edges_)
    xs, ys = [], []
    for a, b in zip(idx[:-1], idx[1:]):
        if b > a:
            k = a + int(np.argmax(spec[a:b]))
            xs.append(freqs[k])
            ys.append(spec[k])
    return np.array(xs), np.array(ys)


# --------------------------------------------------------------------------- #
# Overload recovery
# --------------------------------------------------------------------------- #
def burst_buffer(n_buf, fa, f, burst_s, quiet_rel):
    """Generator buffer: a burst of the tone at peak 1 for burst_s seconds, then the tone at
    quiet_rel for the rest. The buffer holds whole cycles (seamless loop); the burst ends at
    the sample nearest a zero crossing of the tone (phase 0 or π), and the burst amplitude
    tapers smoothly to quiet_rel over the last cycle before that sample, so the switch adds
    no step at the edge whose recovery is measured (review DSP6-7). (The HS3 scales every
    buffer to peak 1: a buffer at a lower level plays at full amplitude.)
    Returns (buffer, tone frequency, burst samples)."""
    t_buf = n_buf / fa
    cycles = max(1, round(f * t_buf))
    f_act = cycles / t_buf
    i = np.arange(n_buf)
    tone = np.sin(2 * np.pi * cycles * i / n_buf)
    target = burst_s * fa
    k = int(round(2 * cycles * target / n_buf))          # nearest zero crossing (phase 0/π)
    nb = int(round(k * n_buf / (2 * cycles)))
    nb = min(max(nb, 0), n_buf)
    amp = np.full(n_buf, quiet_rel)
    amp[:nb] = 1.0
    if nb > 0 and quiet_rel != 1.0:
        L = max(1, int(round(n_buf / cycles)))
        m0 = max(0, nb - L)
        u = (np.arange(m0, nb) - m0) / (nb - m0)
        amp[m0:nb] = quiet_rel + (1.0 - quiet_rel) * 0.5 * (1 + np.cos(np.pi * u))
    return tone * amp, f_act, nb


def flat_buffer(n_buf, fa, f, level=1.0):
    buf, f_act, _ = burst_buffer(n_buf, fa, f, 0.0, level)
    return buf, f_act


def envelope(x, fs, f, cycles=ENV_CYCLES, step_s=ENV_STEP):
    """(t, amplitude pk, mean) of the tone f: Hann windows of `cycles` cycles (about half that
    in effective length) every step_s. The window's spectral zeros at f and 2f keep the tone
    out of the mean and the 2f ripple out of the amplitude."""
    x = np.asarray(x, float)
    n = len(x)
    L = max(8, int(round(cycles * fs / f)))
    step = max(1, int(round(step_s * fs)))
    k = np.hanning(L)
    k /= k.sum()
    w = 2 * np.pi * f * np.arange(n) / fs
    s = np.arange(0, n - L, step)

    def smooth(v):
        c = np.convolve(v, k[::-1], mode="valid")
        return c[s]

    i_, q_, dc = smooth(x * np.cos(w)), smooth(x * np.sin(w)), smooth(x)
    amp = 2 * np.sqrt(i_ ** 2 + q_ ** 2)
    return (s + L / 2) / fs, amp, dc


def envelope_guard(f, cycles=ENV_CYCLES, step_s=ENV_STEP):
    """Time from a burst edge until envelope() windows no longer reach across it: half the
    window (2 cycles: 20 ms at 100 Hz) and a step, at least GUARD_S."""
    return max(GUARD_S, cycles / (2 * f) + step_s)


def min_burst(f):
    """Shortest burst at tone f with a window clear of both its edges somewhere inside."""
    return 2 * envelope_guard(f)


def burst_ends(t, amp):
    """Times where the envelope falls from the burst to the quiet level. The record holds at
    least two whole bursts: two of 20 ms are 2.98 % of it, and the 97th percentile, taken for
    their level, missed them at 4 … 5 kHz (review SQ20-3)."""
    lo, hi = np.percentile(amp, [20, 98])
    if hi <= 1.5 * lo:
        return []
    thr = math.sqrt(lo * hi)
    on = amp > thr
    return [float(t[i + 1]) for i in np.where(on[:-1] & ~on[1:])[0]]


def recovery(t, amp, dc, ref_amp, t_end, burst_s, span_s, tail_s=0.05):
    """Gain (dB re ref_amp) and LF shift around one burst end t_end, on the grid
    t_end + (-burst_s - 0.02 … span_s). The LF shift is relative to the mean over the last
    tail_s (same record and range: the HS3's offset differs between ranges). None if the
    record does not hold all of it."""
    grid = np.arange(-burst_s - 0.02, span_s, 5e-4)
    tt = t_end + grid
    if tt[0] < t[0] or tt[-1] > t[-1]:
        return None
    g = 20 * np.log10(np.maximum(np.interp(tt, t, amp), 1e-12) / ref_amp)
    d = np.interp(tt, t, dc)
    d = d - float(np.median(d[grid > span_s - tail_s]))
    return grid, g, d


def recovery_metrics(grid, g, d, burst_s, quiet_rel=1.0, guard_s=GUARD_S):
    """Numbers from an (averaged) recovery curve. quiet_rel: quiet level / burst level of the
    generator buffer, so that burst_db is the gain change during the burst (compression).
    guard_s: envelope_guard() of the tone - points closer to a burst edge are not used, and
    at5ms is None when 5 ms is inside it."""
    after = grid >= guard_s
    ga, ta = g[after], grid[after]
    i_min = int(np.argmin(ga))

    def back_within(db):
        bad = np.where(np.abs(ga) > db)[0]
        if len(bad) == 0:
            return 0.0
        if bad[-1] == len(ga) - 1:
            return None                              # not back inside the record
        return float(ta[bad[-1] + 1])

    during = (grid > -burst_s + max(0.01, guard_s)) & (grid < -max(0.005, guard_s))
    return dict(
        dip_db=float(ga[i_min]), dip_t=float(ta[i_min]),
        at5ms=float(np.interp(5e-3, grid, g)) if guard_s <= 5e-3 else None,
        t_1db=back_within(1.0),
        t_02db=back_within(0.2), lf_shift=float(np.max(np.abs(d[after]))),
        burst_db=(float(np.median(g[during])) + 20 * math.log10(quiet_rel)
                  if np.any(during) else None),
        span=float(grid[-1]))


# --------------------------------------------------------------------------- #
# Synthesis (tests and the simulated amplifier)
# --------------------------------------------------------------------------- #
def pole_figures(ring_hz, zeta):
    """(Q, decay time constant in s) of the least-damped closed-loop pole read from the
    ringing: Q = 1 / (2ζ), τ = 1 / (ζ·ω_n) with ω_n = 2π·f_ring / √(1 − ζ²) (the ringing is
    the damped frequency). (None, None) without a ringing or ζ. How close the amplifier is
    to oscillating - not its phase margin: a loop's ringing depends on more than the
    margin at one crossover (in the feedback toy a PM of 68° rang with ζ 0.17)."""
    if not ring_hz or zeta is None or not 0 < zeta < 1:
        return None, None
    wn = 2 * math.pi * ring_hz / math.sqrt(1 - zeta * zeta)
    return 1 / (2 * zeta), 1 / (zeta * wn)


def amp_response(f, f_l=None, f0=None, zeta=0.7, gain=1.0):
    """Transfer function: first-order high-pass at f_l (an output transformer's LF end) and a
    second-order low-pass at f0 with damping zeta (its HF resonance with the load)."""
    f = np.asarray(f, float)
    h = np.full(f.shape, gain, dtype=complex)
    if f_l:
        h *= (1j * f / f_l) / (1 + 1j * f / f_l)
    if f0:
        u = f / f0
        h /= (1 - u ** 2 + 2j * zeta * u)
    return h


def periodic_square(h, f, fs, n, t0=0.0, mg=65536):
    """Steady-state response to a ±1 square wave of frequency f through the transfer function
    h(freqs), sampled at fs (n samples starting at time t0, rising input edge at t = 0)."""
    u = np.arange(mg) / mg
    sq = np.where(u < 0.5, 1.0, -1.0)
    spec = np.fft.rfft(sq)
    k = np.arange(len(spec))
    spec = spec * h(k * f)
    spec[0] = 0
    y = np.fft.irfft(spec, mg)
    pos = ((t0 + np.arange(n) / fs) * f % 1.0) * mg
    i0 = pos.astype(np.int64)
    fr = pos - i0
    return y[i0] * (1 - fr) + y[(i0 + 1) % mg] * fr
