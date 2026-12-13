"""
Analysis for the Square & stability tab (step_tab.py): square-wave response, the ultrasonic /
parasitic oscillation check and tone-burst overload recovery. Pure numpy, no instrument code.

Square wave
  edges()    rising mid-level crossings with sub-sample interpolation (hysteresis against noise)
  fold()     averages all periods of a record into one, the rising edge at 10 % of the period
  square_metrics()
             10–90 % rise and fall time, overshoot, ringing frequency and damping (ζ from the
             logarithmic decrement of the ringing lobes), LF tilt (droop of the plateaus, from a
             line fitted to each one) with its first-order equivalent corner frequency
             f_L = 2 f atanh(tilt) / π, and the bandwidth equivalent of the rise time 0.35 / t_r.

Oscillation check
  oscillation()
             spectrum of a wideband capture (BH4 window, V rms per line); the largest line in
             20 kHz … 5 MHz that is not a harmonic of the test tone, the rms of that band without
             the harmonics, and the band-passed residual in time (where in the cycle it happens).
             An oscillation on part of the cycle is spread into sidebands spaced by the tone:
             their sum (±3 tone spacings) is the level that is judged.

Overload recovery
  envelope() amplitude and mean of the test tone in short windows (2 cycles, every 0.5 ms)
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


def edges(x, rising=True):
    """Mid-level crossings (fractional sample index) of a square wave, with hysteresis of
    ±10 % of the swing."""
    x = np.asarray(x, float)
    lo, hi = np.percentile(x, [2, 98])
    a = hi - lo
    if a <= 0:
        return np.array([])
    mid = 0.5 * (lo + hi)
    state = np.zeros(len(x), dtype=np.int8)
    state[x > mid + 0.1 * a] = 1
    state[x < mid - 0.1 * a] = -1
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


def period_fit(e):
    """(t0, period) from edge positions: a straight line through them."""
    if len(e) < 2:
        return None, None
    p0 = float(np.median(np.diff(e)))
    k = np.round((e - e[0]) / p0)
    p, t0 = np.polyfit(k, e, 1)
    return float(t0), float(p)


def fold(x, t0, period, m):
    """Average every period of x into m bins; the rising edge (at t0) lands at EDGE_AT·m."""
    x = np.asarray(x, float)
    u = ((np.arange(len(x)) - t0) / period + EDGE_AT) % 1.0
    b = np.minimum((u * m).astype(np.int64), m - 1)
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
    s = np.sign(r)
    zc = np.where(s[1:] * s[:-1] < 0)[0] + 1
    bounds = np.concatenate([[0], zc, [len(r)]])
    lobes = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 2:
            continue
        k = a + int(np.argmax(np.abs(r[a:b])))
        lobes.append((k, abs(r[k])))
    lobes = [lb for lb in lobes if lb[1] > noise]
    # keep the leading run of alternating, significant lobes
    run = []
    for lb in lobes:
        if run and lb[0] - run[-1][0] < 2:
            break
        run.append(lb)
    if len(run) < 3:
        return None, None
    pos = np.array([k for k, _ in run], float)
    amp = np.array([a for _, a in run])
    half = float(np.median(np.diff(pos)))
    dec = np.log(amp[:-1] / amp[1:])                 # per half cycle
    delta = 2 * float(np.median(dec))                # per cycle
    if delta <= 0:
        return 1 / (2 * half), 0.0
    zeta = delta / math.sqrt(4 * math.pi ** 2 + delta ** 2)
    return 1 / (2 * half), zeta


GUARD_S = 3.5e-3          # envelope window (4 cycles Hann at 1 kHz) clear of a burst edge
TILT_MAX_F = 1000.0       # tilt is reported up to this square-wave frequency


def _plateau(y2, e0, e1, use_line):
    """Level of the plateau between edges e0 and e1 as a function of the index: a line fitted
    over 20 … 95 % of it (low frequencies: tilt), or its median over 50 … 95 % (high
    frequencies, where ringing would bend a line)."""
    h = e1 - e0
    if use_line:
        p0, p1 = int(e0 + 0.2 * h), int(e0 + 0.95 * h)
        slope, icept = np.polyfit(np.arange(p0, p1), y2[p0:p1], 1)
        return lambda i: slope * np.asarray(i, float) + icept
    v = float(np.median(y2[int(e0 + 0.5 * h):int(e0 + 0.95 * h)]))
    return lambda i: np.full(np.shape(i), v) if np.ndim(i) else v


def _edge(y2, e0, e1, before, after, dt):
    """Rising edge at e0 (plateau up to e1) in the doubled period y2. before / after: levels
    of the plateaus on either side (functions of the index)."""
    lo, hi = float(before(e0)), float(after(e0))     # the step, at the edge itself
    a = hi - lo
    hr = e1 - e0
    i_lo = int(max(0, e0 - 0.3 * hr))
    seg = y2[i_lo:int(e0) + 2]
    below = np.where(seg < lo + 0.1 * a)[0]
    t10 = None
    if len(below):
        t10 = _crossing(y2, i_lo + below[-1], int(e0) + 2, lo + 0.1 * a, True)
    t90 = _crossing(y2, int(e0), int(e0 + 0.5 * hr), lo + 0.9 * a, True)
    rise = (t90 - t10) * dt if t10 is not None and t90 is not None else None
    i1 = int(e0 + 0.95 * hr)
    idx = np.arange(int(e0), i1)
    res = y2[int(e0):i1] - after(idx)                # what is left after the plateau
    k_pk = int(np.argmax(res[:max(2, int(0.5 * hr))]))
    over = float(res[k_pk]) / a * 100
    tail = res[int(0.8 * hr):]
    noise = max(4 * float(np.std(tail)) if len(tail) > 4 else 0.0, 0.002 * a)
    f_bins, zeta = _ringing(res[k_pk:], noise) if len(res) - k_pk > 8 else (None, None)
    tilt = (float(after(e0)) - float(after(e1))) / a * 100
    return dict(rise=rise, overshoot=over, ring_hz=f_bins / dt if f_bins else None, zeta=zeta,
                tilt=tilt, step=a)


def square_metrics(y, period_s):
    """Metrics of one folded period y (rising edge at EDGE_AT). None if it is no square wave."""
    y = np.asarray(y, float)
    m = len(y)
    dt = period_s / m
    e_r = EDGE_AT * m
    lo0, hi0 = np.percentile(y, [5, 95])
    mid = 0.5 * (lo0 + hi0)
    seg = y[int(e_r) + 1:]
    down = np.where((seg[:-1] > mid) & (seg[1:] <= mid))[0]
    if len(down) == 0 or hi0 - lo0 <= 0:
        return None
    j = int(e_r) + 1 + down[0]
    e_f = j + (mid - y[j]) / (y[j + 1] - y[j])
    y2 = np.concatenate([y, y, y])
    tilt_ok = 1 / period_s <= TILT_MAX_F * 1.001
    high = _plateau(y2, e_r, e_f, tilt_ok)
    low_ = _plateau(y2, e_f, e_r + m, tilt_ok)
    low = lambda i: low_(np.asarray(i, float) % m + (np.asarray(i, float) % m < e_f) * m)  # noqa: E731
    r = _edge(y2, e_r + m, e_f + m, low, lambda i: high(np.asarray(i, float) - m), dt)
    f = _edge(-y2, e_f, e_r + m, lambda i: -high(i), lambda i: -low_(i), dt)
    hi = float(np.median(y2[int(e_r + 0.5 * (e_f - e_r)):int(e_r + 0.95 * (e_f - e_r))]))
    lo = float(np.median(y2[int(e_f + 0.5 * (m - e_f + e_r)):int(e_f + 0.95 * (m - e_f + e_r))]))
    tilt = 0.5 * (r["tilt"] + f["tilt"]) if tilt_ok else None
    f_l = None
    if tilt is not None and tilt > 0.05:
        f_l = 2 / period_s * math.atanh(min(tilt / 100, 0.999)) / math.pi
    rises = [v for v in (r["rise"], f["rise"]) if v]
    rings = [(e["ring_hz"], e["zeta"]) for e in (r, f) if e["ring_hz"]]
    return dict(
        pp=hi - lo, hi=hi, lo=lo, rise=r["rise"], fall=f["rise"], overshoot=r["overshoot"],
        undershoot=f["overshoot"], ring_hz=float(np.mean([v[0] for v in rings])) if rings else None,
        zeta=float(np.mean([v[1] for v in rings])) if rings else None,
        tilt=tilt, f_l=f_l, f_h=0.35 / float(np.mean(rises)) if rises else None,
        e_r=e_r, e_f=e_f, dt=dt, duty=(e_f - e_r) / m)


# --------------------------------------------------------------------------- #
# Oscillation check
# --------------------------------------------------------------------------- #
def bh4(n):
    k = np.arange(n) / n
    return (0.35875 - 0.48829 * np.cos(2 * np.pi * k) + 0.14128 * np.cos(4 * np.pi * k)
            - 0.01168 * np.cos(6 * np.pi * k))


def harmonic_fit(x, fs, f0, f_max):
    """Least-squares fit of the tone f0 and its harmonics up to f_max (plus DC)."""
    n = len(x)
    t = np.arange(n) / fs
    cols = [np.ones(n)]
    for k in range(1, int(f_max // f0) + 1):
        w = 2 * np.pi * k * f0 * t
        cols += [np.cos(w), np.sin(w)]
    a = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(a, x, rcond=None)
    return a @ coef


def tone_freq(x, fs, f_hint):
    """Frequency of the strongest tone near f_hint (parabolic peak of a windowed spectrum)."""
    n = len(x)
    sp = np.abs(np.fft.rfft((x - x.mean()) * bh4(n)))
    k0 = int(round(f_hint * n / fs))
    lo, hi = max(1, k0 - 5), min(len(sp) - 2, k0 + 5)
    k = lo + int(np.argmax(sp[lo:hi + 1]))
    a, b, c = np.log(sp[k - 1:k + 2] + 1e-30)
    d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    return (k + d) * fs / n


def oscillation(x, fs, f0=None, band=OSC_BAND):
    """Wideband check of one channel. f0: the test tone (None or 0 = idle)."""
    x = np.asarray(x, float)
    n = len(x)
    w = bh4(n)
    fr = np.fft.rfftfreq(n, 1 / fs)
    spec = np.abs(np.fft.rfft((x - x.mean()) * w)) * 2 / w.sum() / math.sqrt(2)   # V rms
    hi = min(band[1], 0.49 * fs)
    sel = (fr >= band[0]) & (fr <= hi)
    df = fs / n
    if f0:
        f0 = tone_freq(x, fs, f0)
        harm = np.abs(fr - np.round(fr / f0) * f0) < 3 * df
        sel_nh = sel & ~harm
    else:
        sel_nh = sel
    enbw = 2.004                                      # BH4 noise bandwidth, bins
    band_rms = float(np.sqrt(np.sum(spec[sel_nh] ** 2) / enbw))
    i = int(np.argmax(np.where(sel_nh, spec, 0)))
    line_v, line_f = float(spec[i]), float(fr[i])
    # an oscillation on part of the cycle is spread into sidebands f_osc ± k·f0: add them up
    half = int(round(max(3 * (f0 or 0), 3e3) / df))
    win = sel_nh[max(0, i - half):i + half + 1]
    level = float(np.sqrt(np.sum(spec[max(0, i - half):i + half + 1][win] ** 2) / enbw))
    level = max(level, line_v)
    # band-passed residual in time: tone and harmonics below the band removed, then an FFT
    # band-pass (the tone is gone, so no leakage) - shows where in the cycle it oscillates
    r = x - (harmonic_fit(x, fs, f0, band[0]) if f0 else x.mean())
    rf = np.fft.rfft(r * np.hanning(n) ** 0.25)
    rf[(fr < band[0]) | (fr > hi)] = 0
    if f0:
        rf[harm] = 0
    resid = np.fft.irfft(rf, n)
    verdict = "oscillation" if level >= OSC_WARN else "note" if level >= OSC_NOTE else "ok"
    return dict(f0=f0, freqs=fr, spectrum=spec, band=(band[0], hi), line_v=line_v, level=level,
                line_f=line_f, band_rms=band_rms, residual=resid, verdict=verdict,
                floor=float(np.median(spec[sel_nh])) if np.any(sel_nh) else 0.0)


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
    quiet_rel for the rest. Whole cycles, starting and switching at zero crossings. (The HS3
    scales every buffer to peak 1: a buffer at a lower level plays at full amplitude.)
    Returns (buffer, tone frequency, burst samples)."""
    t_buf = n_buf / fa
    cycles = max(1, round(f * t_buf))
    f_act = cycles / t_buf
    i = np.arange(n_buf)
    tone = np.sin(2 * np.pi * cycles * i / n_buf)
    nb = int(round(round(burst_s * f_act) / f_act * fa))
    amp = np.full(n_buf, quiet_rel)
    amp[:nb] = 1.0
    return tone * amp, f_act, nb


def flat_buffer(n_buf, fa, f, level=1.0):
    buf, f_act, _ = burst_buffer(n_buf, fa, f, 0.0, level)
    return buf, f_act


def envelope(x, fs, f, cycles=4, step_s=5e-4):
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


def burst_ends(t, amp):
    """Times where the envelope falls from the burst to the quiet level."""
    lo, hi = np.percentile(amp, [20, 97])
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
    generator buffer, so that burst_db is the gain change during the burst (compression)."""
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

    during = (grid > -burst_s + 0.01) & (grid < -0.005)
    return dict(
        dip_db=float(ga[i_min]), dip_t=float(ta[i_min]),
        at5ms=float(np.interp(5e-3, grid, g)), t_1db=back_within(1.0),
        t_02db=back_within(0.2), lf_shift=float(np.max(np.abs(d[after]))),
        burst_db=(float(np.median(g[during])) + 20 * math.log10(quiet_rel)
                  if np.any(during) else None),
        span=float(grid[-1]))


# --------------------------------------------------------------------------- #
# Synthesis (tests and the simulated amplifier)
# --------------------------------------------------------------------------- #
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
