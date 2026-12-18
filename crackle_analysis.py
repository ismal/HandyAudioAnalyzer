"""
Crackle hunter / warm-up log analysis (pure numpy, no Qt): the Hum & noise tab's mode that
records an amplifier's outputs with no signal for minutes or hours (crackle.py).

Per record (both channels, DC coupled)
--------------------------------------
* DC offset: the mean.
* Hum and noise: hum_analysis.analyze (hum lines, noise without them).
* Events (clicks, crackles, pops): the record high-passed at HP_HZ (an FFT brick wall: above
  the hum and the rectifier buzz), and every sample beyond factor × the noise there. The noise
  is measured in blocks of BLOCK_S (sigma = 1.4826 × MAD); a block with a peak beyond CLEAN_K
  × its own sigma holds an event and does not count. Each block's noise is the median of the
  clean blocks within LOCAL_BLOCKS of it, so the threshold follows a real change of the noise
  at once (an amplifier switched on, standby to operate: review HN11-1), while crackle,
  however dense, does not raise its own threshold. A noise-like or ringing burst (a frying
  resistor, a parasitic oscillation) peaks at only a few of its own sigmas, so its blocks look
  clean: a run of blocks more than LOUD_K × the noise around it that ends within the record
  and comes back to the noise is a burst, its blocks not clean, its level the noise around it
  (review HB12-1); a run that lasts to the record's end is a new noise level. A record with
  no clean block, or whose
  clean blocks have far more peaks beyond TAIL_K sigmas than noise has (many small pops), is
  held: the noise is the smaller of its own and the running median of the last records'.
  Samples less than GAP_S apart are one event: its time, peak (high-passed), duration; a
  click is shorter than CLICK_MAX_S, a longer one a burst.
* Events in both channels within BOTH_S of each other are "both": a disturbance that reaches
  both channels at once comes from what they share (the mains, the power switch or fuse
  contacts, the rectifier, the B+ capacitors, a heater supply). An event in one channel only
  comes from that channel's parts: carbon resistors (plate resistors above all), coupling
  capacitors, a tube, a solder joint, a switch or pot in its path.

Over the log
------------
* Rates per minute of recorded time (the HS3's dead time between records is not seen: the
  coverage says how much of the time was recorded).
* Warm-up: the time after which the hum (and the noise) stays within SETTLE_DB of its final
  value (the median of the last tenth of the log), and the DC drift from start to end.
"""

import math

import numpy as np

import hum_analysis as ha

HP_HZ = 1000.0              # events: above the hum and the rectifier buzz
GAP_S = 0.005               # samples closer than this are one event
CLICK_MAX_S = 0.002         # a click; longer: a burst
BOTH_S = 0.003              # events in both channels this close: both
MAD_K = 1.4826
SIGMA_HISTORY = 30          # records in the running median of the noise sigma
BLOCK_S = 0.005             # the noise is measured in blocks this long (review HN11-1)
LOCAL_BLOCKS = 4            # ... and taken from the clean blocks within this many of a block
CLEAN_K = 6.0               # a block with a peak beyond this many of its sigmas holds an event
TAIL_K = 4.0                # noise: P(|z| > 4) = 6.3e-5; a record of clean blocks with more
TAIL_P = 6.334e-5           # than TAIL_EXCESS × that (and TAIL_MIN) samples beyond 4 sigmas
TAIL_EXCESS, TAIL_MIN = 10.0, 20    # ... is not noise but many small pops: held
LOUD_K = 2.5                # a block whose sigma is this many times the noise around it is
BASE_BLOCKS = 50            # loud: the BASE_Q percentile of the blocks within this many
BASE_Q = 25                 # (±250 ms); a run of loud blocks that ends before the record does
GAP_BLOCKS = 2              # (runs this close are one) and rises LOUD_K above the noise on
                            # both sides is a burst, not a new noise level (review HB12-1)
DEFAULT_FACTOR = 8.0
SNIP_PRE_S, SNIP_POST_S = 0.010, 0.040
SETTLE_DB = 1.0
PAD_S = 0.020               # the high-pass: the record extended this much at each end
EDGE_S = 0.002              # ... and events this close to an end are not counted
N_HUM = 10


def highpass(x, fs, f_hp=HP_HZ):
    """x above f_hp: in the FFT, a raised-cosine step from f_hp / 2 (0) to f_hp (1). The
    record is extended by PAD_S at each end with its point reflection (the value and the
    slope continue), tapered to 0, so the ends hardly ring."""
    x = np.asarray(x, float)
    x = x - x.mean()
    p = min(len(x) - 1, int(PAD_S * fs))
    xx = np.concatenate([2 * x[0] - x[p:0:-1], x, 2 * x[-1] - x[-2:-p - 2:-1]])
    if p > 0:
        w = 0.5 - 0.5 * np.cos(np.pi * np.arange(p) / p)
        xx[:p] *= w
        xx[-p:] *= w[::-1]
    spec = np.fft.rfft(xx)
    f = np.fft.rfftfreq(len(xx), 1 / fs)
    g = np.clip((f - f_hp / 2) / (f_hp / 2), 0.0, 1.0)
    spec *= 0.5 - 0.5 * np.cos(np.pi * g)
    return np.fft.irfft(spec, len(xx))[p:p + len(x)]


def robust_sigma(y):
    y = np.asarray(y, float)
    return float(MAD_K * np.median(np.abs(y - np.median(y))))


def _median_or_none(v):
    return float(np.median(v)) if len(v) else None


def burst_blocks(bs, sigma_ref=None):
    """The blocks inside a burst (review HB12-1): a noise-like or ringing burst (a frying
    resistor, a parasitic oscillation) peaks at only 1-4.5 × its own sigma, so its blocks
    look clean and would set the threshold to the burst's own level. A block is loud when its
    sigma bs is more than LOUD_K × the noise around it (the BASE_Q percentile of the blocks
    within BASE_BLOCKS). A run of loud blocks is a burst when it ends before the record does
    and rises more than LOUD_K above the noise after it and before it (before the record:
    sigma_ref, the last records' noise; without one it is not a burst). A run that lasts to
    the record's end is a new noise level (an amplifier switched on, warm-up: review HN11-1),
    as is one that does not rise above the level on both sides (a rise in steps).
    Returns (mask, level): the burst blocks and the noise to use for them (the higher of the
    two sides)."""
    bs = np.asarray(bs, float)
    nb = len(bs)
    burst = np.zeros(nb, bool)
    blev = np.full(nb, np.nan)
    ok = bs > 0
    if nb < 3 or not ok.any():
        return burst, blev
    w = BASE_BLOCKS
    v = np.pad(np.where(ok, bs, np.nan), w, constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(v, 2 * w + 1)
    have = np.isfinite(win).any(axis=1)
    base = np.full(nb, np.inf)
    base[have] = np.nanpercentile(win[have], BASE_Q, axis=1)
    loud = ok & (bs > LOUD_K * base)
    idx = np.flatnonzero(loud)
    if idx.size == 0:
        return burst, blev
    quiet = ok & ~loud
    for run in np.split(idx, np.flatnonzero(np.diff(idx) > GAP_BLOCKS + 1) + 1):
        a, b = int(run[0]), int(run[-1]) + 1
        if b >= nb:
            continue                            # lasts to the end: a new noise level
        # the noise after and before the run: the nearest BASE_BLOCKS quiet blocks
        after = _median_or_none(bs[b:][quiet[b:]][:BASE_BLOCKS])
        before = (sigma_ref if a == 0 else
                  _median_or_none(bs[:a][quiet[:a]][-BASE_BLOCKS:]))
        if after is None or before is None or not before > 0:
            continue
        side = max(before, after)
        if bs[a:b].max() > LOUD_K * side:
            burst[a:b] = True
            blev[a:b] = side
    return burst, blev


def noise_level(y, fs, sigma_ref=None):
    """The noise of the high-passed record y at each sample (review HN11-1). Returns (level,
    sigma, held): level an array like y; sigma the record's noise (the median of its clean
    blocks, or the whole record's MAD sigma when no block is clean); held when the record
    looks like crackle rather than noise (no clean block, or too many peaks beyond TAIL_K
    in the clean ones): then the level is at most sigma_ref, the running median of the last
    records', so crackle does not raise its own threshold. The blocks of a burst (see
    burst_blocks, review HB12-1) are not clean: their level is the noise around the burst."""
    y = np.asarray(y, float)
    n = len(y)
    bl = max(16, int(round(BLOCK_S * fs)))
    nb = max(1, n // bl)
    if n < bl:
        bl = n
    b = y[:nb * bl].reshape(nb, bl)
    dev = np.abs(b - np.median(b, axis=1, keepdims=True))
    bs = MAD_K * np.median(dev, axis=1)
    clean = (bs > 0) & (dev.max(axis=1) < CLEAN_K * bs)
    burst, blev = burst_blocks(bs, sigma_ref)
    clean &= ~burst
    if clean.any():
        sigma = float(np.median(bs[clean]))
        w = LOCAL_BLOCKS
        v = np.pad(np.where(clean, bs, np.nan), w, constant_values=np.nan)
        win = np.lib.stride_tricks.sliding_window_view(v, 2 * w + 1)
        have = np.isfinite(win).any(axis=1)
        lev = np.full(nb, sigma)
        if have.any():
            lev[have] = np.nanmedian(win[have], axis=1)
        z = dev[clean] / lev[clean, None]
        tail = int(np.count_nonzero(z > TAIL_K))
        held = tail > max(TAIL_MIN, TAIL_EXCESS * TAIL_P * z.size)
    else:
        sigma = robust_sigma(y)
        lev = np.full(nb, sigma)
        held = True
    lev[burst] = blev[burst]
    if held and sigma_ref is not None:
        lev = np.minimum(lev, sigma_ref)
    level = np.repeat(lev, bl)
    if len(level) < n:
        level = np.concatenate([level, np.full(n - len(level), lev[-1])])
    return level, sigma, held


def find_events(y, fs, thr, gap_s=GAP_S):
    """Runs of |y| > thr (a number, or an array like y), merged when less than gap_s apart:
    list of (i0, i1, i_peak)."""
    idx = np.flatnonzero(np.abs(y) > thr)
    if idx.size == 0:
        return []
    gap = max(1, int(round(gap_s * fs)))
    splits = np.flatnonzero(np.diff(idx) > gap) + 1
    out = []
    for run in np.split(idx, splits):
        i0, i1 = int(run[0]), int(run[-1])
        ip = i0 + int(np.argmax(np.abs(y[i0:i1 + 1])))
        out.append((i0, i1, ip))
    return out


def analyze_record(x, fs, mains=50.0, sigma_ref=None, factor=DEFAULT_FACTOR, t0=0.0,
                   ch=0, rng=None, snippets=True):
    """One channel's record. Returns (stats, events): stats dc, hum, noise, sigma (high-
    passed noise, for the running median), held (see noise_level), clipped; events dicts t (s since the log's start), ch, peak, dur, kind,
    and snippet (the record around it, DC removed) when asked."""
    x = np.asarray(x, float)
    dc = float(np.mean(x))
    res = ha.analyze([x], fs, mains=mains, n_harmonics=N_HUM, f_low=20.0,
                     f_high=min(20e3, 0.45 * fs))
    y = highpass(x, fs)
    level, sigma, held = noise_level(y, fs, sigma_ref)
    thr = factor * np.maximum(level, 1e-9)
    clipped = bool(rng is not None and np.max(np.abs(x)) >= 0.98 * rng)
    events = []
    pre, post = int(SNIP_PRE_S * fs), int(SNIP_POST_S * fs)
    edge = int(EDGE_S * fs)
    for i0, i1, ip in find_events(y, fs, thr):
        if ip < edge or ip >= len(y) - edge:
            continue
        dur = (i1 - i0 + 1) / fs
        e = dict(t=t0 + i0 / fs, ch=ch, peak=float(abs(y[ip])), dur=dur,
                 kind="click" if dur < CLICK_MAX_S else "burst", both=False,
                 clipped=clipped, ratio=float(abs(y[ip]) / thr[ip] * factor))
        if snippets:
            a, b = max(0, i0 - pre), min(len(x), i0 + post)
            e["snippet"] = (x[a:b] - dc).astype(np.float32)
            e["snippet_hp"] = y[a:b].astype(np.float32)
            e["snip_t0"] = (a - i0) / fs
        events.append(e)
    stats = dict(dc=dc, hum=float(res.hum_rms), noise=float(res.noise_rms), sigma=sigma,
                 held=held, clipped=clipped, mains=float(res.mains))
    return stats, events


def mark_both(events, both_s=BOTH_S):
    """Mark events that have one in the other channel within both_s (in place)."""
    by = {0: sorted((e for e in events if e["ch"] == 0), key=lambda e: e["t"]),
          1: sorted((e for e in events if e["ch"] == 1), key=lambda e: e["t"])}
    if not by[0] or not by[1]:
        return events
    t1 = np.array([e["t"] for e in by[1]])
    for e in by[0]:
        j = int(np.searchsorted(t1, e["t"]))
        for k in (j - 1, j):
            if 0 <= k < len(t1) and abs(t1[k] - e["t"]) <= both_s:
                e["both"] = True
                by[1][k]["both"] = True
    return events


class SigmaTracker:
    """The running median of the last records' high-passed noise sigma, per channel."""

    def __init__(self, n=SIGMA_HISTORY):
        self.n = n
        self.hist = {}

    def ref(self, ch):
        h = self.hist.get(ch)
        return float(np.median(h)) if h else None

    def add(self, ch, sigma):
        h = self.hist.setdefault(ch, [])
        h.append(sigma)
        del h[:-self.n]


def settle_time(t, v, tol_db=SETTLE_DB):
    """The time after which v (> 0) stays within tol_db of its final value (the median of the
    last tenth, at least 3 points). None if there are fewer than 10 points, if it never
    settles before the last tenth, or if it still moves within the last tenth (its halves'
    medians more than tol_db / 4 apart)."""
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    ok = np.isfinite(v) & (v > 0)
    t, v = t[ok], v[ok]
    if len(v) < 10:
        return None
    k = max(3, len(v) // 10)
    final = float(np.median(v[-k:]))
    tail = v[-k:]
    h = len(tail) // 2
    if abs(20 * math.log10(np.median(tail[:h]) / np.median(tail[h:]))) > tol_db / 4:
        return None
    db = 20 * np.log10(v / final)
    out = np.flatnonzero(np.abs(db) > tol_db)
    if out.size == 0:
        return float(t[0])
    i = int(out[-1]) + 1
    if i >= len(v) - k:
        return None
    return float(t[i])


def summarize(records, events, channels, elapsed=None, series=None):
    """records: dicts t, dur, ch {ch: stats}; events: all events. Returns per channel counts,
    rates, the biggest event, hum settle time, DC drift; coverage; both-channel count.
    series: optional {ch: dict(t, hum, noise, dc)} already collected from the records (the
    page keeps them), so an hours-long log is not walked again on every redraw."""
    covered = sum(r["dur"] for r in records)
    if elapsed is None:
        elapsed = (records[-1]["t"] + records[-1]["dur"]) if records else 0.0
    minutes = covered / 60 if covered else 0.0
    out = dict(covered=covered, elapsed=elapsed,
               coverage=covered / elapsed if elapsed else None,
               n_both=sum(1 for e in events if e["both"] and e["ch"] == channels[0]),
               ch={})
    for ch in channels:
        ev = [e for e in events if e["ch"] == ch]
        only = [e for e in ev if not e["both"]]
        if series is not None:
            sr = series[ch]
            t, hum, noise, dc = sr["t"], sr["hum"], sr["noise"], sr["dc"]
        else:
            t = [r["t"] for r in records if ch in r["ch"]]
            hum = [r["ch"][ch]["hum"] for r in records if ch in r["ch"]]
            noise = [r["ch"][ch]["noise"] for r in records if ch in r["ch"]]
            dc = [r["ch"][ch]["dc"] for r in records if ch in r["ch"]]
        biggest = max(ev, key=lambda e: e["peak"]) if ev else None
        out["ch"][ch] = dict(
            n=len(ev), n_only=len(only), n_click=sum(1 for e in ev if e["kind"] == "click"),
            n_burst=sum(1 for e in ev if e["kind"] == "burst"),
            rate=len(ev) / minutes if minutes else None,
            rate_only=len(only) / minutes if minutes else None,
            biggest=biggest,
            hum_settle=settle_time(t, hum), noise_settle=settle_time(t, noise),
            hum_first=hum[0] if hum else None, hum_last=hum[-1] if hum else None,
            dc_first=dc[0] if dc else None, dc_last=dc[-1] if dc else None,
            dc_span=(max(dc) - min(dc)) if dc else None)
    return out


def verdict(summary, channels):
    """Lines of (level, text) for the result."""
    lines = []
    chs = summary["ch"]
    if not chs:
        return lines
    rates = {ch: chs[ch]["rate_only"] for ch in channels}
    nb = summary["n_both"]
    minutes = summary["covered"] / 60 if summary["covered"] else 0.0
    for ch in channels:
        r = rates[ch]
        if r is None:
            continue
        if r >= 1.0:
            lines.append(("bad", f"CH{ch + 1} crackles on its own ({r:.1f} per minute): a part "
                          "in that channel — a carbon plate resistor, a coupling capacitor, a "
                          "tube, a solder joint. Tap gently, warm (hair dryer) or cool "
                          "(freezer spray) one part at a time while watching the log."))
        elif r >= 0.1:
            lines.append(("warn", f"CH{ch + 1}: an occasional click of its own ({r:.2f} per "
                          "minute): watch it; a rising rate points at a part going."))
    if nb and minutes:
        rb = nb / minutes
        level = "warn" if rb >= 0.1 else "ok"
        lines.append((level, f"{nb} event{'s' if nb != 1 else ''} in both channels at once "
                      f"({rb:.2f} per minute): from what they share — the mains (a switch, "
                      "a fridge or heater thermostat nearby), the power switch or fuse "
                      "contacts, the rectifier, the B+ capacitors, the heater supply."))
    if not lines and all(chs[ch]["n"] == 0 for ch in channels):
        lines.append(("ok", "No clicks or crackles in the log."))
    for ch in channels:
        c = chs[ch]
        if c["hum_settle"] is not None and c["hum_settle"] > 0:
            lines.append((None, f"CH{ch + 1}: hum settled after "
                          f"{fmt_minutes(c['hum_settle'])}"))
    return lines


def fmt_minutes(s):
    if s is None:
        return "–"
    if s < 60:
        return f"{s:.0f} s"
    if s < 3600:
        return f"{int(s // 60)} min {int(s % 60):02d} s"
    return f"{int(s // 3600)} h {int(s % 3600 // 60):02d} min"


def synth_click(n, fs, i0, amp, kind="click", rng=None):
    """A test event: a click (a damped 6 kHz pulse, ~1 ms) or a burst (clicks over 20 ms)."""
    rng = np.random.default_rng() if rng is None else rng
    y = np.zeros(n)
    starts = [i0] if kind == "click" else [i0 + int(k * 0.004 * fs) for k in range(5)]
    for s in starts:
        m = int(0.0015 * fs)
        if s + m > n:
            continue
        tt = np.arange(m) / fs
        y[s:s + m] += (amp * rng.uniform(0.6, 1.0) * np.exp(-tt / 0.0003)
                       * np.sin(2 * np.pi * 6000 * tt + rng.uniform(0, math.pi)))
    return y
