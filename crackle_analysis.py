"""
Crackle hunter / warm-up log analysis (pure numpy, no Qt): the Hum & noise tab's mode that
records an amplifier's outputs with no signal for minutes or hours (crackle.py).

Per record (both channels, DC coupled)
--------------------------------------
* DC offset: the mean.
* Hum and noise: hum_analysis.analyze (hum lines, noise without them).
* Events (clicks, crackles, pops): the record high-passed at HP_HZ (an FFT brick wall: above
  the hum and the rectifier buzz), and every sample beyond factor × the noise there. The
  noise is measured in blocks of BLOCK_S (sigma = 1.4826 × MAD); a block with a peak beyond
  CLEAN_K × its own sigma holds an event and does not count. Each block's noise is the median
  of the clean blocks within LOCAL_BLOCKS of it, so the threshold follows a real change of
  the noise at once (an amplifier switched on, standby to operate: review HN11-1), while
  crackle does not raise its own threshold. A noise-like or ringing burst (a
  frying resistor, a parasitic oscillation) peaks at only a few of its own sigmas, so its
  blocks look clean: a run of blocks more than LOUD_K × the noise around it (at most the last
  records' noise) that comes back to the noise is a burst, its blocks not clean, its level
  the noise around it (review HB12-1). A run that lasts to the record's end is judged by how
  the next record starts (the worker analyses a record once the next one is in): back at the
  noise, a burst; still loud, judged there. A run longer than MAX_BURST_BLOCKS is a new noise
  level when it is steady from block to block, as noise is (_varies), and else a long burst
  (frying, dense crackle: review HB13-1, HB18-3). Inside a new noise level only that level
  counts, not the noise before it: a pop at the moment the noise rises, or a burst after it,
  is found on it (HB18-1, HB18-2, HB18-5). Loud blocks that alternate with quiet ones are a
  periodic buzz (HB13-2), though a stretch of MIN_BURST_BLOCKS consecutive loud ones in it is
  judged (a burst on the buzz: HB14-1). A buzz or a burst going on into the next record for
  less than MIN_BURST_BLOCKS blocks (loud from its first CONT_S, however it swells) does not
  make it loud (HB14-1, HB14-2, HB16-1), nor does a burst there that comes back to the noise
  and starts after the record's first quiet samples (a separate event, HB15-2); after a loud
  run to the previous record's end, the part loud from the record's first samples is that
  run's last ms, a later one (also after a buzz's ring below the threshold: HB17-3), or a far
  louder one after a dip, a new event (HB14-2, HB15-1, HB16-1, HB17-4). An event going on
  into the next record is one event, from its start, with the peak of the larger part, in the
  record it ends in (analyze_record's carry: HB17-2, HB18-7). In the log's last record a run
  that stops before the last block is judged by the blocks after it (HB14-3). A record with
  no clean block, or whose clean blocks have far more peaks beyond TAIL_K sigmas than noise
  has (many small pops), is held: the noise is the smaller of its own and the running median
  of the last records', except where the noise has risen (FOOT_K above that, in clean blocks
  with no peak beyond TAIL_K, or a new noise level: a buzz's ring makes a record held,
  HB17-1). Samples less than GAP_S apart are one event: its time, peak (high-passed),
  duration; a click is shorter than CLICK_MAX_S, a longer one a burst.
* Events that start within BOTH_S of each other in the two channels are "both", and so are
  events that overlap as one disturbance does that swells in or comes in pieces and is seen
  later, and for less long, in the channel with the poorer signal-to-noise (see mark_both,
  review HB19-1): a disturbance that reaches both channels at once comes from what they share
  (the mains, the power switch or fuse contacts, the rectifier, the B+ capacitors, a heater
  supply). An event in one channel only comes from that channel's parts: carbon resistors
  (plate resistors above all), coupling capacitors, a tube, a solder joint, a switch or pot
  in its path.
* Events in step with the mains, at 1 or 2 x its frequency, are pulses (a rectifier's
  switching, a lamp dimmer), whatever share of them passes the threshold: see PulseFinder
  (review HB19-3). They are counted apart from the crackle.

Over the log
------------
* Rates per minute of recorded time (the HS3's dead time between records is not seen: the
  coverage says how much of the time was recorded). A burst longer than LONG_S is one event,
  so the verdict names it by its seconds, whatever the rate (review HB18-3).
* Warm-up: the time after which the hum (and the noise) stays within SETTLE_DB of its final
  value (the median of the last tenth of the log), and the DC drift from start to end.
"""

import copy
import math
from types import SimpleNamespace

import numpy as np

import hum_analysis as ha

HP_HZ = 1000.0              # events: above the hum and the rectifier buzz
GAP_S = 0.005               # samples closer than this are one event
CLICK_MAX_S = 0.002         # a click; longer: a burst
BOTH_S = 0.003              # events in both channels whose starts are this close: both
SHARED_S = 0.001            # ... and events that overlap, the other channel's this much wider:
SHARED_K, INSIDE_K = 0.5, 0.8   # each covers this share of the other, and one of them that of
                            # the other: the weaker channel's part lies inside the stronger's
                            # (review HB19-1)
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
BASE_Q = 25                 # (±250 ms), at most the last records' noise; a run of loud blocks
GAP_BLOCKS = 2              # (runs this close are one) that comes back to the noise and rises
                            # LOUD_K above the noise on both sides is a burst, not a new noise
                            # level (review HB12-1)
LOUD_SHARE = 0.8            # ... when this share of its blocks are loud: loud blocks between
                            # quiet ones are a periodic buzz, not a burst (review HB13-2)
MAX_BURST_BLOCKS = 100      # ... and when it is at most this long (0.5 s), counting its part
                            # in the previous record: a longer one is a noise level (HB13-1)
MIN_BURST_BLOCKS = 3        # ... and has at least this many loud blocks: a shorter one is
                            # left to the local median (LOCAL_BLOCKS), as a buzz's single
                            # loud blocks are (review HB13-2)
FOOT_K = 1.25               # a held record's level is at most the last records' noise, but
                            # not where it has risen this much above it, in clean blocks with
                            # no peak beyond TAIL_K (review HB17-1)
STEADY_BLOCKS = 20          # a loud run that lasts on is a new noise level only when it is
STEADY_K = 0.9              # steady: ln(sigma) of its blocks, compared STEADY_BLOCKS (100 ms:
STEADY_MIN = 0.12           # whole periods of 50 and 60 Hz) apart, scatters no more than
TONE_Q = 0.5                # noise of its bandwidth does (STEADY_MIN at least), and an
STEADY_TONE = 0.17          # oscillation (TONE_Q) than STEADY_TONE: see _varies; frying and
                            # dense crackle scatter more (review HB18-3)
LONG_S = MAX_BURST_BLOCKS * BLOCK_S     # the verdict names a longer burst whatever the rate
RING_K = 0.01               # the high-pass rings up to 1 ms ahead of a pop, but smoothly: in
                            # 0.25 ms within this share of the pop's peak (review HB18-4)
DEFAULT_FACTOR = 8.0
STEP_K = 3.0                # an event is at least this many steps of the 16-bit converter:
                            # less noise than a step is no noise in the record, but its last
                            # digit toggling (or a constant code, when clipped)
SNIP_PRE_S, SNIP_POST_S = 0.010, 0.040
SETTLE_DB = 1.0
PAD_S = 0.020               # the high-pass: the record extended this much at each end
EDGE_S = 0.002              # ... and events this close to an end are not counted
CONT_S = 0.0005             # a record whose first CONT_S is loud goes on from the record
                            # before (a burst across the dead time), judged by that part's
                            # own level: review HB15-1, HB15-2, HB16-1
N_HUM = 10
PULSE_TOL_S = 0.0006        # pulses in step with the mains keep their place in its half cycle
                            # within this (review HB19-3)
PART_S = 0.001              # judged part by part of an event: samples this close are one part
                            # (two pulses a few ms apart are one event: review HB24-1)
PART_WEAK = 1.5             # a part this near the threshold, seen now and then, needs no step,
PART_MATES = 3              # only so many others at its place in the half cycle (HB25-1)
CLEAR_SHARE = 0.2           # crackle of its own: at least this share of the clicks beyond that,
CLEAR_RATE = 1.0            # or so many of them a minute, however many faint ones (HB27-1)
PULSE_PARTS = 1200          # so many parts of the last events
PULSE_SPAN_S = 10.0         # they are looked for in the last events of a channel within this
PULSE_EVENTS = 400          # time, and at most so many
PULSE_DF = 0.03             # Hz around the mains frequency measured from the hum
MAINS_SURE = 40.0           # a hum line this far above the noise tells it that well
PULSE_DF_FREE = 0.1         # ... without hum around 50 and 60 Hz
POP_K = 3.0                 # an event is no pulse but a pop in both channels when one in the
POP_MORE = 0.2              # other, no pulse, starts with it and it is higher or longer than
POP_LONGER_S = 0.0005       # nearly all pulses (90 %) by POP_K x their own spread (from the
                            # median to there), and by a share POP_MORE or by POP_LONGER_S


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


def block_sigmas(y, fs):
    """The high-passed record y in blocks of BLOCK_S: (bs, dev, bl), bs each block's MAD
    sigma, dev its samples' absolute deviations from the block's median, bl the block length
    (the last n % bl samples are in no block)."""
    y = np.asarray(y, float)
    n = len(y)
    bl = max(16, int(round(BLOCK_S * fs)))
    nb = max(1, n // bl)
    if n < bl:
        bl = n
    b = y[:nb * bl].reshape(nb, bl)
    dev = np.abs(b - np.median(b, axis=1, keepdims=True))
    return MAD_K * np.median(dev, axis=1), dev, bl


def _around(bs):
    """The noise around each block: the BASE_Q percentile of the blocks within BASE_BLOCKS
    (inf where there is none)."""
    bs = np.asarray(bs, float)
    nb = len(bs)
    ok = bs > 0
    base = np.full(nb, np.inf)
    if not ok.any():
        return base
    w = BASE_BLOCKS
    v = np.pad(np.where(ok, bs, np.nan), w, constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(v, 2 * w + 1)
    have = np.isfinite(win).any(axis=1)
    base[have] = np.nanpercentile(win[have], BASE_Q, axis=1)
    return base


def loud_blocks(bs, sigma_ref=None, around=None):
    """The blocks whose sigma bs is more than LOUD_K × the noise around them: the BASE_Q
    percentile of the blocks within BASE_BLOCKS (around: that, if already computed), or, with
    sigma_ref (the last records' noise), the lower of the two, so a long burst, or one at a
    record's end where the window is cut short, does not set its own base (review HB13-1)."""
    bs = np.asarray(bs, float)
    base = _around(bs) if around is None else around
    if sigma_ref is not None and sigma_ref > 0:
        base = np.minimum(base, sigma_ref)
    return (bs > 0) & (bs > LOUD_K * base)


def _dense(n_loud, a, b):
    """A run of blocks a..b with n_loud loud ones may be a burst: at least MIN_BURST_BLOCKS
    and LOUD_SHARE of its blocks are loud (review HB13-2)."""
    return n_loud >= max(MIN_BURST_BLOCKS, LOUD_SHARE * (b - a))


def _runs(loud):
    """The runs of loud blocks that may be bursts, [(a, b)]: the loud blocks joined across
    gaps of up to GAP_BLOCKS, each run that is dense (see _dense). A run that is not (loud
    blocks between quiet ones: a rectifier buzz, HB13-2) gives its dense cores instead: its
    stretches of at least MIN_BURST_BLOCKS consecutive loud blocks (a burst on the buzz,
    whose loud blocks the gaps join to it), joined across GAP_BLOCKS while still dense
    (review HB14-1)."""
    idx = np.flatnonzero(loud)
    out = []
    if idx.size == 0:
        return out
    for run in np.split(idx, np.flatnonzero(np.diff(idx) > GAP_BLOCKS + 1) + 1):
        a, b = int(run[0]), int(run[-1]) + 1
        if _dense(run.size, a, b):
            out.append((a, b))
            continue
        cur = None
        for c in np.split(run, np.flatnonzero(np.diff(run) > 1) + 1):
            if c.size < MIN_BURST_BLOCKS:
                continue
            c0, c1 = int(c[0]), int(c[-1]) + 1
            if (cur is not None and c0 - cur[1] <= GAP_BLOCKS
                    and _dense(int(np.count_nonzero(loud[cur[0]:c1])), cur[0], c1)):
                cur = (cur[0], c1)
                continue
            if cur is not None:
                out.append(cur)
            cur = (c0, c1)
        if cur is not None:
            out.append(cur)
    return out


def _rms(y):
    y = np.asarray(y, float)
    return float(np.sqrt(np.mean(np.square(y)))) if len(y) else 0.0


def _carry(y, fs, noise, thr):
    """The samples at the start of the high-passed record y that are a burst going on from
    the record before, across the dead time (0: none). It goes on when the record's first
    CONT_S is loud, its rms more than LOUD_K × the noise, and lasts while y comes beyond thr
    (a number or an array like y: the threshold) at least every GAP_S, as find_events joins
    an event; a burst that swells as it goes on is one, also when it swells within its
    first ms (it is beyond thr, and loud, from the record's first samples: HB17-4). When it
    is not, a part more than LOUD_K × louder (rms over 2 × CONT_S, or peak) than the
    record's first CONT_S, from the first sample beyond thr on, is a separate click or pop
    (after quiet samples, a buzz's ring below thr or the high-pass's ringing before it:
    HB17-3); so is one that comes after 2 × CONT_S below 1 / LOUD_K of that (the burst's
    last ms, then a pop): the burst ends before it (review HB15-1, HB15-2, HB16-1). So it is
    judged by its own level, not by a louder event that follows."""
    y = np.asarray(y, float)
    n0 = max(1, min(len(y), int(round(CONT_S * fs))))
    start = _rms(y[:n0])
    if not start > LOUD_K * noise:
        return 0
    idx = np.flatnonzero(np.abs(y) > thr)
    if idx.size == 0:
        return 0
    i = int(idx[0])
    head = y[:max(2, n0 // 2)]
    k = np.arange(len(head)) - (len(head) - 1) / 2
    rough = _rms(head - head.mean() - k * (k @ head) / (k @ k))     # off a straight line
    if not (i < max(1, n0 // 4) and _rms(head) > max(start / LOUD_K, LOUD_K * noise)
            and rough > RING_K * np.max(np.abs(y[:4 * n0]))):
        # not beyond thr, and loud, from the record's first samples on (the burst going on,
        # however it swells: HB17-4): what crosses thr first may be a click after quiet
        # samples or a sub-threshold ring (HB17-3), a separate event when louder than the
        # start, in rms or peak
        seg = y[i:i + 2 * n0]
        if (_rms(seg) > LOUD_K * start
                or np.max(np.abs(seg)) > LOUD_K * np.max(np.abs(y[:n0]))):
            return 0
    far = np.flatnonzero(np.diff(np.concatenate(([0], idx))) > max(1, round(GAP_S * fs)))
    if far.size and far[0] == 0:
        return 0                                # nothing beyond thr in its first GAP_S
    end = int(idx[far[0] - 1] if far.size else idx[-1]) + 1
    nw = end // n0                              # its rms in windows of CONT_S
    w = np.sqrt(np.mean(np.square(y[:nw * n0].reshape(nw, n0)), axis=1))
    low, big = w < start / LOUD_K, w > LOUD_K * start
    r = np.flatnonzero(~low[2:] & low[1:-1] & low[:-2]) + 2     # out of a dip of 2 windows
    r = r[big[r] | big[np.minimum(r + 1, nw - 1)]]              # ... into a far louder part
    return int(r[0]) * n0 if r.size else end


def _lead_noise(bs, loud, cont=0, bl=1):
    """The noise at a record's start: the median of its quiet blocks before its first run
    that may be a burst (see _runs; at most BASE_BLOCKS). cont: the samples of a burst
    going on from the record before (see _carry; bl the block length). One that runs on for
    MIN_BURST_BLOCKS blocks or more, as a run that may be a burst, makes the start loud
    (inf): it is found in this record, from its start (HB14-2); its blocks count as before
    when they are not loud (no such run). A shorter one is the last ms
    of the record before's burst: its blocks do not count (HB14-2, HB16-1). Loud blocks
    between quiet ones (a buzz: HB14-1) do not make the start loud. A run that starts with
    the record (within GAP_BLOCKS, after the burst going on if any) and does not go on from
    the record before is a separate burst when it comes back to the noise in this record and
    is at most MAX_BURST_BLOCKS long: the noise is that of the quiet blocks after it, so a
    burst at the end of the record before, ended in the dead time, is not taken for a new
    noise level (review HB15-2); otherwise the start is loud (inf: a new noise level)."""
    runs = _runs(loud)
    bl = max(1, int(bl))
    if cont >= MIN_BURST_BLOCKS * bl:
        if runs and runs[0][0] <= GAP_BLOCKS:
            return math.inf
        cont = 0                                # not loud blocks: they count as before
    skip = -(-int(cont) // bl)
    if skip:
        loud = loud.copy()
        loud[:skip] = False
        runs = _runs(loud)
    quiet = (bs > 0) & ~loud
    quiet[:skip] = False
    j = runs[0][0] if runs else len(bs)
    if not runs or j > skip + GAP_BLOCKS:
        m = min(j, BASE_BLOCKS)
        q = bs[:m][quiet[:m]]
        return float(np.median(q)) if len(q) else math.inf
    a, b = runs[0]
    after = _median_or_none(bs[b:][quiet[b:]][:BASE_BLOCKS])
    if after is None or b - a > MAX_BURST_BLOCKS or not np.median(bs[a:b]) > LOUD_K * after:
        return math.inf
    return after


def head_noise(y, fs, sigma_ref=None, blocks=None):
    """The noise at the start of a record (y: high-passed, see highpass), for the record
    before it (analyze_record's next_noise): inf when the record starts loud (a burst going
    on for MIN_BURST_BLOCKS blocks or more, or a new noise level). Review HB13-1; a burst
    going on for less (its last ms: HB14-2, HB16-1) or a separate burst after the record's
    first quiet ms (HB15-2) does not make it loud. The burst going on is judged against the
    noise of the quiet blocks after the first run that may be a burst, when that starts
    with the record, else before it (at most BASE_BLOCKS), with DEFAULT_FACTOR × it as the
    threshold (see _carry). blocks: (block sigmas, block length, the noise around them:
    _around), if already known."""
    if blocks is None:
        bs, _, bl = block_sigmas(y, fs)
        blocks = bs, bl, _around(bs)
    bs, bl, around = blocks
    loud = loud_blocks(bs, sigma_ref, around)
    quiet = (bs > 0) & ~loud
    runs = _runs(loud)
    if runs and runs[0][0] <= GAP_BLOCKS:
        b = runs[0][1]
        noise = _median_or_none(bs[b:][quiet[b:]][:BASE_BLOCKS])
    else:
        m = min(runs[0][0] if runs else len(bs), BASE_BLOCKS)
        noise = _median_or_none(bs[:m][quiet[:m]])
    cont = 0 if noise is None else _carry(y, fs, noise, DEFAULT_FACTOR * noise)
    return _lead_noise(bs, loud, cont, bl)


def _scatter(parts):
    """How much the noise scatters from block to block (parts: ln(sigma) of a run's blocks,
    one array per record, nan for a block left out): a block's sd, from the differences
    between blocks STEADY_BLOCKS apart (a rectifier buzz is the same there) less their local
    median (a ramp). None with fewer than STEADY_BLOCKS differences."""
    out = []
    for x in parts:
        d = x[STEADY_BLOCKS:] - x[:-STEADY_BLOCKS]
        out.append(d - _local_median(d, np.isfinite(d), np.nan, STEADY_BLOCKS // 2)
                   if d.size else d)
    d = np.concatenate(out) if out else np.empty(0)
    d = d[np.isfinite(d)]
    if len(d) < STEADY_BLOCKS:
        return None
    return float(MAD_K * np.median(np.abs(d)) / math.sqrt(2))


def _varies(b, parts):
    """A run of blocks (b: their samples; parts: see _scatter) is known not to be a steady
    noise or oscillation (review HB18-3): its level scatters from block to block more than
    that of gaussian noise of its spectrum. With q = sqrt(sum p^2) / sum p of the blocks'
    mean power spectrum p that is 0.6 q, in a run of MAX_BURST_BLOCKS nearly always below
    STEADY_K q. A run with nearly all its power in a line or two (q > TONE_Q, a band of less
    than about 700 Hz) is an oscillation, whose level does not scatter by itself. False also
    when there are too few blocks to tell."""
    sd = _scatter(parts)
    if sd is None:
        return False
    p = np.mean(np.square(np.abs(np.fft.rfft(b, axis=1))), axis=0)
    q = math.sqrt(np.sum(p * p)) / max(np.sum(p), 1e-300)
    return sd > max(STEADY_MIN, STEADY_K * q if q < TONE_Q else STEADY_TONE)


def _judge(bs, loud, start, prev_tail, next_noise, varies=None):
    """The runs of loud blocks that may be bursts (see _runs), judged (see burst_blocks):
    (mask, level, tail, end, runs), mask the blocks of bursts, level the noise to use for
    them, tail the length in blocks of the run reaching the record's end (0 if none), end
    the length of the loud blocks (gaps up to GAP_BLOCKS) reaching its end, runs the others,
    [(a, b, kind, noise before it or None)]: "level", a new noise level (longer than a
    burst); "open", one that goes on into the next record and may be a burst in all; "step",
    one that does not come back to the noise, or can't be judged. varies(a, b): whether a
    run is not steady (see _varies); a longer one that varies is a burst all the same."""
    nb = len(bs)
    burst = np.zeros(nb, bool)
    blev = np.full(nb, np.nan)
    others = []
    idx = np.flatnonzero(loud)
    end = 0
    if idx.size and idx[-1] >= nb - 1 - GAP_BLOCKS:
        g = np.flatnonzero(np.diff(idx) > GAP_BLOCKS + 1)
        end = nb - int(idx[g[-1] + 1] if g.size else idx[0])
    quiet = (bs > 0) & ~loud
    tail = 0
    for a, b in _runs(loud):
        at_start, at_end = a <= GAP_BLOCKS, b >= nb - GAP_BLOCKS
        if at_end:
            tail = nb - a
        # the noise before and after the run: the nearest BASE_BLOCKS quiet blocks; before
        # the record, start (a quiet first block may be partly loud); after a run to the
        # record's end, the next record's start against the noise before it (review HB18-6)
        before = _median_or_none(bs[:a][quiet[:a]][-BASE_BLOCKS:])
        if at_start and start is not None:
            before = start if before is None else min(before, start)
        if before is not None and not before > 0:
            before = None
        if at_end and next_noise is not None:
            after = next_noise(before)
        else:       # also in the log's last record (no next one), for a run that comes back
            after = _median_or_none(bs[b:][quiet[b:]][:BASE_BLOCKS])    # (review HB14-3)
        med = np.median(bs[a:b])
        short = b - a + (prev_tail if at_start else 0) <= MAX_BURST_BLOCKS
        side = None
        if short and before is not None and after is not None:
            side = max(before, after)
            if at_end and after == math.inf:
                others.append((a, b, "open", before))
                continue
        elif (not short and before is not None and varies is not None
              and varies(a, b)):
            side = before                       # frying, dense crackle: a long burst
        if side is not None and med > LOUD_K * side:
            burst[a:b] = True
            blev[a:b] = side
        else:
            others.append((a, b, "step" if short else "level", before))
    return burst, blev, tail, end, others


def _bursts(bs, sigma_ref=None, prev_tail=0, next_noise=None, varies=None, start=None,
            lead=None):
    """burst_blocks and what _noise_level needs besides: burst, blev the mask and the level;
    tail the length in blocks of the run that may be a burst reaching the record's end (0 if
    none): the next record's prev_tail; end that of the loud blocks reaching its end; runs
    the runs that are not bursts (see _judge); loud the blocks loud against sigma_ref (see
    loud_blocks; none without it). The runs are judged twice: loud against the noise around
    them (a burst on a noise that has just risen), and against the lower of that and
    sigma_ref (a long burst, one at a record's end: review HB13-1). varies(a, b, burst): see
    _judge, burst the blocks to leave out. What is loud inside a new noise level, judged
    against that level alone, may be a burst on it (a pop at the moment the noise rises:
    review HB18-2, HB18-5); lead: the noise around the next record's first block."""
    bs = np.asarray(bs, float)
    nb = len(bs)
    r = SimpleNamespace(burst=np.zeros(nb, bool), blev=np.full(nb, np.nan), tail=0, end=0,
                        runs=[], loud=np.zeros(nb, bool))
    if nb < 3 or not (bs > 0).any():
        return r
    around = _around(bs)
    start = sigma_ref if start is None else start
    r.burst, r.blev, r.tail, r.end, r.runs = _judge(
        bs, loud_blocks(bs, None, around), start, prev_tail, next_noise)
    if sigma_ref is not None and sigma_ref > 0:
        first = r.burst.copy()
        r.loud = loud_blocks(bs, sigma_ref, around)
        m, lev, r.tail, r.end, r.runs = _judge(
            bs, r.loud, start, prev_tail, next_noise,
            None if varies is None else lambda a, b: varies(a, b, first))
        r.blev = np.where(m, np.fmin(r.blev, lev), r.blev)
        r.burst |= m
    for a, b, kind, before in list(r.runs):
        if kind == "step":
            continue
        # inside a new noise level that alone counts, not the noise before it
        to_end = b >= nb - GAP_BLOCKS
        if not to_end:
            def after(_, v=before):
                return v
        elif next_noise is None or lead is None:
            after = next_noise
        else:
            def after(v):
                return next_noise(max(v or 0.0, lead))
        m, lev, tail, end, runs = _judge(
            bs[a:b], loud_blocks(bs[a:b], lead if to_end else None), before, 0, after)
        m &= ~r.burst[a:b]
        r.burst[a:b] |= m
        r.blev[a:b] = np.where(m, lev, r.blev[a:b])
        if kind == "level" and to_end:
            r.tail = tail + nb - b if tail else 0
            r.runs += [(a + c, a + d, "open", v) for c, d, k, v in runs if k == "open"]
    return r


def burst_blocks(bs, sigma_ref=None, prev_tail=0, next_noise=None):
    """The blocks inside a burst (review HB12-1, HB13-1, HB13-2): a noise-like or ringing
    burst (a frying resistor, a parasitic oscillation) peaks at only 1-4.5 × its own sigma,
    so its blocks look clean and would set the threshold to the burst's own level. A block is
    loud when its sigma bs is more than LOUD_K × the noise around it (loud_blocks), judged
    once against the blocks around it alone (a burst on a noise that has just risen) and once
    against the lower of that and sigma_ref (a long burst, one at a record's end: HB13-1). A
    run of loud blocks (gaps up to GAP_BLOCKS) is a burst when
    - at least LOUD_SHARE of its blocks, and MIN_BURST_BLOCKS, are loud (loud blocks between
      quiet ones are a periodic buzz, a rectifier's ring after each charging pulse: HB13-2;
      a shorter burst is found against the local median of the clean blocks); in a run that
      is not, its stretches of MIN_BURST_BLOCKS or more consecutive loud blocks are judged
      (a burst on a buzz: HB14-1);
    - it is at most MAX_BURST_BLOCKS long, counting prev_tail, the blocks of the previous
      record's loud run to its end, when it starts with the record (a longer one: see
      _varies);
    - it comes back to the noise: within the record, or, for a run to the record's end, at
      the start of the next record (next_noise, see head_noise; inf: the next record starts
      loud, a new noise level: an amplifier switched on, warm-up, HN11-1; a short loud run
      or a buzz there does not count: HB14-1, HB14-2, nor a burst after its first quiet
      samples: HB15-2; None: no next record, the log's last:
      a run to its last block lasts on, one that stops before it is judged by the blocks
      after it, HB14-3);
    - its median block rises more than LOUD_K above the noise after it and before it (before
      the record: sigma_ref, the last records' noise; without one it is not a burst), so a
      rise in steps is a new level.
    Returns (mask, level): the burst blocks and the noise to use for them (the higher of the
    two sides)."""
    r = _bursts(bs, sigma_ref, prev_tail, None if next_noise is None else lambda _: next_noise)
    return r.burst, r.blev


def _foot(core, ext):
    """The blocks of core and those of ext joined to it (stretches of core or ext blocks
    that hold a core block)."""
    m = core | ext
    if not core.any():
        return core
    seg = np.cumsum(m & ~np.concatenate(([False], m[:-1])))
    return m & np.isin(seg, np.unique(seg[core]))


def _local_median(bs, mask, fill, w=LOCAL_BLOCKS, before=np.nan):
    """Each block's median of the blocks of bs in mask within w of it (fill where there is
    none); before: the w values before the first block, if known."""
    v = np.pad(np.where(mask, bs, np.nan), w, constant_values=np.nan)
    v[:w] = before
    win = np.lib.stride_tricks.sliding_window_view(v, 2 * w + 1)
    have = np.isfinite(win).any(axis=1)
    out = np.array(fill, float) * np.ones(len(bs))
    if have.any():
        out[have] = np.nanmedian(win[have], axis=1)
    return out


def _noise_level(y, fs, sigma_ref=None, prev_tail=0, next_noise=None, prev=None):
    """noise_level, and what analyze_record needs besides (a namespace): tail (see _bursts);
    wait the first sample of a loud stretch going on into the next record and not judged
    here (None: none), under the noise level without it, varies whether it is known not to
    be steady; start whether the record starts at a new noise level; risen the new noise
    level the record ends at (None); noise what the next record needs, its prev: x ln(sigma)
    of the blocks of the run reaching the record's end, start the noise there (before an
    event going on), near the sigmas of the last LOCAL_BLOCKS blocks (nan: not clean)."""
    prev = prev or dict(x=None, start=None, near=np.nan)
    bs, dev, bl = block_sigmas(y, fs)
    y = np.asarray(y, float)
    n = len(y)
    nb = len(bs)
    clean = (bs > 0) & (dev.max(axis=1) < CLEAN_K * bs)
    x = np.log(np.where(bs > 0, bs, np.nan))
    yb = y[:nb * bl].reshape(nb, bl)

    def varies(a, b, burst):
        q = ~burst[a:b]
        if not q.any():
            return False
        parts = [np.where(q, x[a:b], np.nan)]
        if a <= GAP_BLOCKS and prev["x"] is not None:
            parts.append(prev["x"])
        return _varies(yb[a:b][q], parts)

    follows = lead = None
    if np.ndim(next_noise):                     # the next record itself
        nbs, _, nbl = block_sigmas(next_noise, fs)
        blocks = nbs, nbl, _around(nbs)
        lead = float(blocks[2][0])
        known = {}

        def judged(before):
            ref = max(before or 0.0, sigma_ref or 0.0) or None
            if ref not in known:
                known[ref] = head_noise(next_noise, fs, ref, blocks)
            return known[ref]

        follows = judged
    elif next_noise is not None:
        follows = lambda _: next_noise

    r = _bursts(bs, sigma_ref, prev_tail, follows, varies, prev["start"], lead)
    burst, end = r.burst, r.end
    goes_on = follows is not None and follows(None) == math.inf
    clean &= ~burst
    tb = np.zeros(nb, int)                      # the clean blocks' peaks beyond TAIL_K
    if clean.any():
        sigma = float(np.median(bs[clean]))
        lev = _local_median(bs, clean, sigma, before=prev["near"])
        z = dev[clean] / lev[clean, None]
        tb[clean] = np.count_nonzero(z > TAIL_K, axis=1)
        held = int(tb[clean].sum()) > max(TAIL_MIN, TAIL_EXCESS * TAIL_P * z.size)
    else:
        sigma = robust_sigma(y)
        lev = np.full(nb, sigma)
        held = True
    lev[burst] = r.blev[burst]
    lasting = np.zeros(nb, bool)
    for a, b, _, _ in r.runs:
        lasting[a:b] = True
    lasting &= ~burst
    if held and sigma_ref is not None:
        # held: at most the last records' noise, but not where the noise has risen (review
        # HB17-1): a buzz's ring makes a record held, and a rise of the noise in it is a
        # level, not events. Risen: the noise of the clean blocks around a block, without
        # the loud ones that are not a new noise level (a buzz's ring, a short burst), more
        # than FOOT_K x sigma_ref, where most of the blocks within LOCAL_BLOCKS (and most of
        # the clean ones) are clean, risen and have no peak beyond TAIL_K (noise, not many
        # small pops), or next to a new noise level. There the level is that noise
        lev2 = np.fmin(lev, _local_median(bs, clean & ~(r.loud & ~lasting), np.nan,
                                          before=prev["near"]))
        up = (lev2 > FOOT_K * sigma_ref) & ~burst
        risen = clean & up & (tb == 0)
        win = np.ones(2 * LOCAL_BLOCKS + 1, int)
        n_up = np.convolve(risen.astype(int), win, "same")
        n_not = np.convolve((clean & ~risen).astype(int), win, "same")
        n_all = np.convolve(np.ones(nb, int), win, "same")
        keep = up & (((2 * n_up > n_all) & (n_up > n_not)) | _foot(lasting, up))
        lev = np.where(keep, lev2, np.minimum(lev, sigma_ref))
    under = lev.copy()
    wait = risen = None
    unsteady = False
    owner = np.full(nb, -1)                     # the innermost run a block is in
    for i, (a, b, _, _) in enumerate(r.runs):
        owner[a:b] = i
    owner[burst] = -1
    for i, (a, b, kind, before) in enumerate(r.runs):
        if kind == "step":
            continue
        # a new noise level: its own noise around each block, without the bursts on it and
        # the noise next to it, also in the blocks it starts and ends in. One that goes on
        # into the next record and may be a burst in all (judged there): each block's own
        # noise too, up to LOUD_K x its median, so the louder stretches of a burst whose
        # level varies are not events in this record, while a pop in it is (review HB17-2)
        q = owner[a:b] == i
        if not q.any():
            continue
        med = float(np.median(bs[a:b][q]))
        own = _local_median(bs[a:b], clean[a:b] & q, med)
        own[:LOCAL_BLOCKS] = own[min(LOCAL_BLOCKS, b - a - 1)]  # not a pop at its start
        if kind == "open":
            own = np.maximum(own, np.minimum(bs[a:b], LOUD_K * med))
            under[a:b] = before
            wait, unsteady = a, varies(a, b, burst)
        elif b >= nb - GAP_BLOCKS and sigma_ref:
            k = np.flatnonzero(clean[a:b] & q)[-BASE_BLOCKS:]
            risen = float(np.median(bs[a:b][k])) if k.size else med
        lev[a:b] = np.where(q, own, lev[a:b])
        if kind == "level":
            under[a:b] = lev[a:b]
        for j, k in ((a - 1, a), (b, b - 1)):
            if 0 <= j < nb and not burst[j]:
                lev[j] = max(lev[j], min(lev[k], LOUD_K * med))
    if end and goes_on and not (
            burst[nb - 1 - GAP_BLOCKS:].any()
            or any(b >= nb - GAP_BLOCKS for _, b, _, _ in r.runs)):
        # too few loud blocks at the record's end for a run, and the next one starts loud:
        # the noise around them is mostly the old noise (review HB13-1)
        a = max(0, nb - min(end, 2 * LOCAL_BLOCKS))
        k = np.arange(max(0, a - 1), nb)
        own = bs[k] if lead is None else np.minimum(bs[k], LOUD_K * lead)
        lev[k] = np.maximum(lev[k], own)    # (a pop there is above that: review HB18-2)
        wait = a

    def samples(v):
        v = np.repeat(v, bl)
        return np.concatenate([v, np.full(n - len(v), v[-1])]) if len(v) < n else v

    near = np.where(clean, bs, np.nan)
    if wait is not None:
        near[wait:] = np.nan
    # the noise before the next record: in the log's first record a burst going on at its end
    # may have set the level there, so at most the record's own noise (review HB18-7)
    start = float(under[-1]) if sigma_ref is not None else min(float(under[-1]), sigma)
    more = SimpleNamespace(
        tail=r.tail, wait=None if wait is None else max(0, wait - 1) * bl,
        under=samples(under), varies=unsteady, risen=risen,
        start=(not burst[:GAP_BLOCKS + 1].any()
               and any(a <= GAP_BLOCKS and kind == "level" for a, _, kind, _ in r.runs)),
        noise=dict(x=x[nb - r.tail:], start=start,
                   near=np.pad(near, (LOCAL_BLOCKS, 0),
                               constant_values=np.nan)[-LOCAL_BLOCKS:]))
    return samples(lev), sigma, held, more


def noise_level(y, fs, sigma_ref=None, prev_tail=0, next_noise=None):
    """The noise of the high-passed record y at each sample (review HN11-1). Returns (level,
    sigma, held): level an array like y; sigma the record's noise (the median of its clean
    blocks, or the whole record's MAD sigma when no block is clean); held when the record
    looks like crackle rather than noise (no clean block, or too many peaks beyond TAIL_K
    in the clean ones): then the level is at most sigma_ref, the running median of the last
    records', so crackle does not raise its own threshold, except where the noise has risen
    (a buzz's ring makes a record held: review HB17-1). The blocks of a burst (see
    burst_blocks, review HB12-1; prev_tail and next_noise: HB13-1) are not clean: their level
    is the noise around the burst."""
    return _noise_level(y, fs, sigma_ref, prev_tail, next_noise)[:3]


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
                   ch=0, rng=None, snippets=True, prev_tail=0, next_noise=None, y=None,
                   carry=None):
    """One channel's record. prev_tail: the previous record's stats["tail"]; next_noise: the
    next record, high-passed (or its head_noise; inf: it starts loud), None when there is
    none (the log's last record), so a burst at a record's end is told from a new noise
    level (review HB13-1); y: x high-passed, if already done. carry: the previous record's
    stats["carry"] ({} for the log's first record), its noise at the end and the event going
    on there: one event with the part that goes on from this record's start (see _carry),
    from its own start, with the larger peak, across the dead time (review HB18-7); it is
    returned with the record it ends in. Without carry each record's part stands alone: one
    of MIN_BURST_BLOCKS blocks or more in the next record is found there, a shorter one is
    the end of the event in this record. Returns (stats, events): stats dc, hum, noise,
    sigma (high-passed noise, for the running median), level (a new noise level the record
    ends at, or None, see SigmaTracker), held (see noise_level), clipped, tail (the blocks
    of a loud run to the record's end) and carry, both for the next record; events dicts t
    (s since the log's start), ch, peak, dur, kind, and snippet (the record around it, DC
    removed) when asked."""
    x = np.asarray(x, float)
    dc = float(np.mean(x))
    res = ha.analyze([x], fs, mains=mains, n_harmonics=N_HUM, f_low=20.0,
                     f_high=min(20e3, 0.45 * fs))
    y = highpass(x, fs) if y is None else np.asarray(y, float)
    n = len(y)
    before = carry or {}
    level, sigma, held, more = _noise_level(y, fs, sigma_ref, prev_tail, next_noise,
                                            before.get("noise"))
    least = 1e-8 if rng is None else STEP_K * rng / 2 ** 15
    thr = np.maximum(factor * level, least)
    clipped = bool(rng is not None and np.max(np.abs(x)) >= 0.98 * rng)
    events, out = [], {}
    pre, post = int(SNIP_PRE_S * fs), int(SNIP_POST_S * fs)
    edge, gap = int(EDGE_S * fs), int(round(GAP_S * fs))

    def event(i0, i1, ip, thr):
        dur = (i1 - i0 + 1) / fs
        e = dict(t=t0 + i0 / fs, ch=ch, peak=float(abs(y[ip])), dur=dur,
                 kind="click" if dur < CLICK_MAX_S else "burst", both=False,
                 clipped=clipped, ratio=float(abs(y[ip]) / thr[ip] * factor),
                 over=float(abs(y[ip]) / thr[ip]))
        if snippets:
            a, b = max(0, i0 - pre), min(len(x), i0 + post)
            e["snippet"] = (x[a:b] - dc).astype(np.float32)
            e["snippet_hp"] = y[a:b].astype(np.float32)
            e["snip_t0"] = (a - i0) / fs
        return e

    def parts(i0, i1):
        """The runs of y beyond the threshold in i0 .. i1, with pauses of PART_S or more
        between them, as rows of (their start in s, peak, length in s, peak / threshold), for
        PulseFinder: what a pulse of the mains is told by. Not those cut by the record's
        ends."""
        runs = [(i0 + a, i0 + b, i0 + p) for a, b, p in
                find_events(y[i0:i1 + 1], fs, thr[i0:i1 + 1], PART_S)]
        whole = [r for r in runs if r[0] >= edge and r[1] < n - edge] or runs
        return np.array([(t0 + a / fs, abs(y[p]), (b - a + 1) / fs, abs(y[p]) / thr[p])
                         for a, b, p in whole]).reshape(-1, 4)

    def add(e, i1):
        """e is done, or waits for the next record: it reaches this one's end (i1)."""
        if carry is not None and next_noise is not None and more.tail and i1 >= n - gap:
            out.update(event=e, other=[e], varies=True)
        else:
            events.append(e)

    # the part of this record that goes on from the one before (see _carry): of the event
    # waiting there, unless this record starts at a new noise level, which it then was; with
    # no carry, of a loud run judged there as a burst (this record's start is not loud:
    # head_noise), whose last ms it is (HB14-2)
    cont = 0
    if "event" in before:
        e = before["event"]
        if not more.start:
            cont = _carry(y, fs, level[0], thr)
        if cont:
            ip = min(edge, cont - 1) + int(np.argmax(np.abs(y[min(edge, cont - 1):cont])))
            if cont > edge and abs(y[ip]) > e["peak"]:
                e.update(peak=float(abs(y[ip])), ratio=float(abs(y[ip]) / thr[ip] * factor),
                         over=float(abs(y[ip]) / thr[ip]))
            e.update(dur=t0 + cont / fs - e["t"], kind="burst",
                     clipped=e["clipped"] or clipped,
                     parts=np.vstack([e["parts"], parts(0, cont - 1)]))
            add(e, cont)
        else:
            events += [e] if before["varies"] and not more.start else before["other"]
    elif carry is None and prev_tail and math.isfinite(head_noise(y, fs, sigma_ref)):
        cont = _carry(y, fs, level[0], thr)
    found = []                                  # in a stretch judged in the next record
    for i0, i1, ip in find_events(y, fs, thr):
        if i0 < cont:
            if i1 < cont:
                continue                        # the burst going on: counted before
            i0 = cont + int(np.flatnonzero(np.abs(y[cont:i1 + 1]) > thr[cont:i1 + 1])[0])
            ip = i0 + int(np.argmax(np.abs(y[i0:i1 + 1])))   # what follows it: its own
        if ip < edge or ip >= n - edge:
            # the high-pass rings at the record's ends: a burst running to one end counts by
            # its part away from them, if that is longer than a click (review HB13-1)
            a, b = max(i0, edge), min(i1, n - edge - 1)
            if (b - a + 1 < CLICK_MAX_S * fs or (i0 < edge and i1 >= n - edge)
                    or not np.any(np.abs(y[a:b + 1]) > thr[a:b + 1])):
                continue
            ip = a + int(np.argmax(np.abs(y[a:b + 1])))
        e = event(i0, i1, ip, thr)
        e["parts"] = parts(i0, i1)
        if carry is not None and more.wait is not None and i0 >= more.wait:
            found.append(e)
        else:
            add(e, i1)
    if carry is not None and more.wait is not None and "event" not in out:
        # a loud stretch going on into the next record, which tells a burst (then it is one
        # event, from here) from a new noise level (then only what was found on it is); not
        # when an event from before it already goes on over it
        w = more.wait
        thr = np.maximum(factor * more.under, least)
        i = w + np.flatnonzero(np.abs(y[w:n - edge]) > thr[w:n - edge])
        if i.size:
            ip = int(i[0]) + int(np.argmax(np.abs(y[i[0]:n - edge])))
            e = event(int(i[0]), n - 1, ip, thr)
            e["parts"] = parts(int(i[0]), n - 1)
            out.update(event=e, other=found, varies=more.varies)
        else:
            events += found
    out["noise"] = more.noise
    stats = dict(dc=dc, hum=float(res.hum_rms), noise=float(res.noise_rms), sigma=sigma,
                 level=more.risen, held=held, clipped=clipped, mains=float(res.mains),
                 mains_found=bool(getattr(res, "mains_found", False)),
                 mains_sure=bool(getattr(res, "mains_snr", math.inf) >= MAINS_SURE),
                 tail=more.tail, carry=out)
    return stats, events


def waiting(carry):
    """The events in a stats["carry"], for hold_back."""
    return [carry["event"], *carry["other"]] if "event" in carry else []


def touch(e, w, s=BOTH_S):
    """The events e and w overlap, or are at most s apart."""
    return (w["t"] - s <= e["t"] + e.get("dur", 0.0)
            and e["t"] <= w["t"] + w.get("dur", 0.0) + s)


def hold_back(events, wait):
    """(the events to give out, those to keep for the next record) of events: kept are those
    that one of wait (see waiting) in the other channel may make "both": overlapping it, or
    within BOTH_S of it. The next record tells whether that is an event at all, and how long:
    marked "both" before, an event kept the mark when the other channel's stretch was only a
    new noise level (review HB18-7, HB19-1)."""
    out, kept = [], []
    for e in events:
        if any(w["ch"] != e["ch"] and touch(e, w) for w in wait):
            e["both"] = False                   # judged again with the next record
            kept.append(e)
        else:
            out.append(e)
    return out, kept


def still_near(events, wait):
    """Those of events (given out before) that events still to come may overlap: what the
    marks of the ones in wait (kept back, or waiting) need, see mark_both's others."""
    t0 = min((w["t"] for w in wait), default=math.inf) - BOTH_S
    return [e for e in events if e["t"] + e["dur"] >= t0]


def _covered(t, u, a, b):
    """The length of each span t .. u covered by the spans a .. b (sorted by a)."""
    a = np.maximum(a, np.r_[-np.inf, np.maximum.accumulate(b)[:-1]])
    b = np.maximum(a, b)                        # not overlapping, in turn
    x = np.column_stack([a, b]).ravel()
    c = np.cumsum(np.column_stack([np.zeros(len(a)), b - a]).ravel())
    return np.interp(u, x, c) - np.interp(t, x, c)


def mark_both(events, others=()):
    """Mark (in place) which events are in both channels: one that starts within BOTH_S of one
    in the other channel, or that overlaps the other channel's events as the two halves of
    one disturbance do. One that swells in, or comes in pieces, crosses the threshold of the
    channel with the poorer signal-to-noise later and leaves it earlier, so its part there
    lies inside the other's: the events there, SHARED_S wider, cover at least SHARED_K of
    this one, this channel's cover as much of them, and one of the two shares is INSIDE_K or
    more (review HB19-1). Not just one of the shares: a click inside the other channel's own
    frying is covered whole. others: events that count for this but are not marked themselves
    (given out before, or waiting for the next record)."""
    by = [sorted((e for e in (*events, *others) if e["ch"] == ch), key=lambda e: e["t"])
          for ch in (0, 1)]
    both = set()
    if by[0] and by[1]:
        t = [np.array([e["t"] for e in v]) for v in by]
        u = [a + np.maximum([e["dur"] for e in v], 1e-6) for a, v in zip(t, by)]
        share = [_covered(t[c], u[c], t[1 - c] - SHARED_S, u[1 - c] + SHARED_S)
                 for c in (0, 1)]               # the length of each covered by the others
        for c in (0, 1):
            o = 1 - c
            k = np.searchsorted(t[o], t[c])
            near = np.minimum(np.abs(t[c] - t[o][np.maximum(k - 1, 0)]),
                              np.abs(t[c] - t[o][np.minimum(k, len(t[o]) - 1)])) <= BOTH_S
            # the other channel's events that overlap each one, together
            i = np.searchsorted(np.maximum.accumulate(u[o]) + SHARED_S, t[c])
            j = np.maximum(i, np.searchsorted(t[o] - SHARED_S, u[c], side="right"))
            of = np.r_[0.0, np.cumsum(u[o] - t[o])]
            cov = np.r_[0.0, np.cumsum(share[o])]
            y = (cov[j] - cov[i]) / np.where(j > i, of[j] - of[i], 1.0)
            x = share[c] / (u[c] - t[c])
            in_both = near | ((np.minimum(x, y) >= SHARED_K) & (np.maximum(x, y) >= INSIDE_K))
            both.update(id(e) for e, k in zip(by[c], in_both) if k)
    for e in events:
        e["both"] = id(e) in both
    return events


def _in_step(t, mains, df):
    """_steps' names alone."""
    return _steps(t, mains, df)[0]


def _steps(t, mains, df):
    """(names, score, frequency). Names: which of the events at the times t (s, sorted) are
    pulses in step with the mains, whose frequency is within df of mains: their rate in Hz, 1 or 2 x that, or 0. A pulse has far
    more others at the same place in the mains' half cycle (within PULSE_TOL_S) than events
    at random times do, by 5 sigmas and 3: at least 11, all in step; of 400 one in five.
    Score: how many of the others each of them has there, in all: 60 pulses a second are in
    step with 50 Hz too, at three places."""
    n = len(t)
    out = np.zeros(n, int)
    chance = (n - 1) * 4 * mains * PULSE_TOL_S
    need = chance + 5 * math.sqrt(chance) + 3
    if need > n - 1 or not t[-1] > t[0]:
        return out, 0, mains
    t = t - (t[0] + t[-1]) / 2
    m = int(math.ceil(df * 2 * t[-1] / 0.04))   # steps of 0.04 cycles at the ends

    def others(f, cycles=1):
        """How many others are in the same place of so many half cycles."""
        p = 2 * f * t % cycles
        w = 2 * mains * PULSE_TOL_S
        q = np.sort(p)
        q = np.concatenate([q - cycles, q, q + cycles])
        return np.searchsorted(q, p + w, side="right") - np.searchsorted(q, p - w) - 1

    f = max((mains + np.linspace(-df, df, 2 * m + 1)).tolist(), key=lambda f: others(f).sum())
    at, c = 2 * f * t, others(f)
    out[c >= need] = round(2 * f)
    out[(c >= need) & (others(f, 2) >= 0.9 * c)] = round(f)
    # what ticks by itself, by chance once in so many half cycles, does so at the same
    # distance nearly always; pulses of which only a few pass the threshold come at any
    apart = np.round(np.diff(at[c >= need / 2])).astype(int)
    if apart.size and np.median(apart) > 2 and 2 * np.bincount(apart).max() > apart.size:
        out[:] = 0
    return out, int(c[out > 0].sum()), f


def _parts(e):
    """The parts of an event (see analyze_record), or the event itself as one."""
    p = e.get("parts")
    return p if p is not None and len(p) else np.array(
        [(e["t"], e["peak"], e["dur"], math.inf)])


class PulseFinder:
    """Names the events that are pulses in step with the mains, 1 or 2 a cycle (a rectifier's
    switching, a lamp dimmer: review HB19-3), record by record: add gives every event its
    "pulse": the rate in Hz (see _in_step), or 0. An event is one when all its parts are: a
    rectifier that switches on and off, or one and a dimmer, gives pulses a few ms apart,
    joined into one event, up to a whole record of them, which begins at either (review
    HB24-1); a part near the threshold (PART_WEAK) does not count against the others when it
    keeps its place as well, seen now and then (PART_MATES): a faint click beside a pulse is
    crackle (review HB25-1). A part
    far larger or longer than the
    pulses it is in step with (more than 3 x the peak of nearly all, or 2.5 ms longer) is not
    one: crackle that hides one. Nor is one less far beyond them (POP_K) that starts within
    BOTH_S of an event in the other channel that is no pulse: a pop in both channels, whose
    half here is in step by chance or on top of a pulse. A faint event (PART_WEAK) at the
    place of the other channel's pulses is theirs, however few come through there (review
    HB26-4). Events that came before are named too, once there are enough."""

    def __init__(self):
        self.last = {0: [], 1: []}
        self.mains = []                         # as measured from the hum, either channel
        self.known = {}                         # the last pulses: {ch: (frequency, times)}

    def _step(self, t):
        """(_in_step, the frequency) at the mains frequency found in the hum and at the nominal one near it:
        the one that fits best. In one short record a weak line reads up to 1.5 Hz off, and
        with that alone the pulses of a rectifier were crackle again (review HB22-1). Without
        a clear hum at 50 and 60 Hz; with one the other of the two is not the mains, and what
        ticks by itself 120 times a second is no pulse of a 50 Hz rectifier (HB23-1)."""
        at = [(50.0, PULSE_DF_FREE), (60.0, PULSE_DF_FREE)]
        if self.mains:
            m = float(np.median(self.mains))
            at = [(m, PULSE_DF), min(at, key=lambda a: abs(a[0] - m))]
        names, _, f = max((_steps(t, *a) for a in at), key=lambda s: s[1])
        return names, f

    def add(self, stats, events):
        """stats: the record's {channel: stats}; events: those that came with it. Returns
        whether an event that came before has another name now."""
        self.mains += [st["mains"] for st in stats.values()
                       if st.get("mains_found") and st.get("mains_sure", True)]
        del self.mains[:-SIGMA_HISTORY]
        renamed = False
        for e in events:
            e["pulse"] = 0
        new = set(map(id, events))
        found = []
        for ch, last in self.last.items():
            add = [e for e in events if e["ch"] == ch]
            if not add:
                continue
            ev = sorted(last + add, key=lambda e: e["t"])[-PULSE_EVENTS:]
            ev = [e for e in ev if e["t"] >= ev[-1]["t"] - PULSE_SPAN_S]
            part = [_parts(e) for e in ev]
            # the newest PULSE_PARTS parts, this record's all the same
            many = np.cumsum([len(p) for p in part[::-1]])[::-1] > PULSE_PARTS
            k = next((i for i, e in enumerate(ev) if not many[i] or id(e) in new), 0)
            ev, part = ev[k:], part[k:]
            kept = set(map(id, ev))
            for e in last:                      # (hours of frying would fill the memory)
                if id(e) not in kept:
                    e.pop("parts", None)
            self.last[ch] = ev
            of = np.repeat(np.arange(len(ev)), [len(p) for p in part])
            part = np.concatenate(part)
            order = np.argsort(part[:, 0], kind="stable")
            of, (t, pk, dur, over) = of[order], part[order].T
            step, f = self._step(t)
            # … or in step with those of its own record: nothing there depends on when the
            # record began, and one that began a few ms later than t says (the driver, a busy
            # PC) was the channel's own crackle (review HB20-4)
            own = np.array([id(e) in new for e in ev])[of]
            step[own] = np.where(step[own] > 0, step[own], self._step(t[own])[0])
            if not step.any():
                continue
            self.known[ch] = f, t[step > 0]
            (pk5, pk9), (dur5, dur9) = (np.percentile(v[step > 0], (50, 90))
                                        for v in (pk, dur))
            step[(pk > 3 * pk9) | (dur > dur9 + 0.0025)] = 0
            pop = ((pk > pk9 + max(POP_MORE * pk9, POP_K * (pk9 - pk5)))
                   | (dur > dur9 + max(POP_LONGER_S, POP_K * (dur9 - dur5)))) & (step > 0)
            # the event: the rate of its largest part, 0 with one that is no pulse
            hz = np.zeros(len(ev), int)
            big = np.lexsort((pk, of))          # (its largest part comes last)
            hz[of[big]] = step[big]
            off = np.flatnonzero(step == 0)
            place = 2 * f * (t - t[-1]) % 1
            apart = np.abs(np.subtract.outer(place[off], place))
            mates = (np.minimum(apart, 1 - apart) < 2 * f * PULSE_TOL_S).sum(1) - 1
            hz[of[off[(over[off] >= PART_WEAK) | (mates < PART_MATES)]]] = 0
            found.append((ch, ev, hz, [(i, t[(of == i) & pop]) for i in
                                       np.unique(of[pop]).tolist() if hz[i]]))
        named = {id(e) for _, ev, step, _ in found for e, s in zip(ev, step) if s}
        for ch, ev, step, pop in found:
            for i, at in pop:
                e = ev[i]
                half = [o for o in self.last[1 - ch]
                        if touch(o, dict(t=at[0], dur=at[-1] - at[0]))
                        and np.min(np.abs(np.subtract.outer(_parts(o)[:, 0], at))) <= BOTH_S]
                if half:                        # (else as before: it is no longer kept there)
                    e["pop"] = not all(o["pulse"] or id(o) in named for o in half)
                if e.get("pop"):
                    step[i] = 0
            for e, s in zip(ev, step.tolist()):
                if s and not e["pulse"]:        # (once named, it keeps the name)
                    e["pulse"] = s
                    renamed |= id(e) not in new
        for ch in self.last:
            renamed |= self._faint(ch, new)
        if any(e["both"] and not e["pulse"] for e in events) and any(
                e["pulse"] for e in events):
            # a pulse and something else at the same moment are not one disturbance
            for part in ([e for e in events if e["pulse"]],
                         [e for e in events if not e["pulse"]]):
                was = [e["both"] for e in part]
                mark_both(part, [e for v in self.last.values() for e in v
                                 if id(e) not in new and bool(e["pulse"])
                                 == bool(part[0]["pulse"])])
                for e, b in zip(part, was):
                    e["both"] = b and e["both"]
        return renamed


    def _faint(self, ch, new):
        """Names the faint events of ch at the place in the mains' half cycle of the other
        channel's pulses, which reach it weakly: too few come through to be told by
        themselves, and they were "crackles on its own" (review HB26-4). Returns whether one
        not in new (ids) was named."""
        f, at = self.known.get(1 - ch, (0.0, ()))
        todo = [e for e in self.last[ch] if not e["pulse"] and e.get("over", 9) < PART_WEAK]
        if not len(at) or not todo or todo[-1]["t"] - at[-1] > PULSE_SPAN_S:
            return False
        others = [o for o in self.last[1 - ch] if not o["pulse"]]
        renamed = False
        for e in todo:
            p = np.abs(np.subtract.outer(2 * f * (_parts(e)[:, 0] - at[-1]),
                                         2 * f * (at - at[-1]))) % 1
            near = np.minimum(p, 1 - p) < 2 * f * PULSE_TOL_S
            if (near.sum(1) >= max(PART_MATES, 0.1 * len(at))).all() and not any(
                    touch(o, e) for o in others):
                e["pulse"] = round(f) if len(at) < 1.5 * f * (at[-1] - at[0]) else round(2 * f)
                renamed |= id(e) not in new
        return renamed


def name_pulses(records, events):
    """PulseFinder over a whole log's events, those without a "pulse" yet."""
    if all("pulse" in e for e in events):
        return
    ev = sorted(events, key=lambda e: e["t"])
    find, i = PulseFinder(), 0
    for r in [*records, dict(t=math.inf, dur=0.0, ch={})]:
        j = i
        while j < len(ev) and (ev[j]["t"] < r["t"] + r["dur"] or r["t"] == math.inf):
            j += 1
        find.add(r["ch"], ev[i:j])
        i = j


def tally(events, into=None):
    """The counts summarize needs, of events (each with its "pulse"), added to those in into:
    dict(n_both, ch={0, 1: dict(n, n_click, n_burst, n_pulse {rate in Hz: number}, n_only,
    n_clear (of those, the ones PART_WEAK beyond the threshold), n_long, long_s, biggest)}). n_both counts disturbances, not events: what overlaps, or is
    within BOTH_S, in the two channels is one, whichever channel it is in more pieces in."""
    out = into or dict(n_both=0, ch={ch: dict(
        n=0, n_click=0, n_burst=0, n_pulse={}, n_only=0, n_clear=0, n_long=0, long_s=0.0,
        biggest=None) for ch in (0, 1)})
    end = -math.inf
    for e in sorted((e for e in events if e["both"] and not e["pulse"]),
                    key=lambda e: e["t"]):
        out["n_both"] += e["t"] > end + BOTH_S
        end = max(end, e["t"] + e["dur"])
    for e in events:
        c = out["ch"][e["ch"]]
        c["n"] += 1
        if c["biggest"] is None or e["peak"] > c["biggest"]["peak"]:
            c["biggest"] = e
        if e["pulse"]:
            c["n_pulse"][e["pulse"]] = c["n_pulse"].get(e["pulse"], 0) + 1
            continue
        c["n_click" if e["kind"] == "click" else "n_burst"] += 1
        if not e["both"]:
            c["n_only"] += 1
            c["n_clear"] += e.get("over", math.inf) >= PART_WEAK
            if e["dur"] > LONG_S:
                c["n_long"] += 1
                c["long_s"] += e["dur"]
    return out


class SigmaTracker:
    """The last records' high-passed noise sigma, per channel: the running median, or the new
    noise level the noise has risen to (level: stats["level"]) while it stays there, so the
    records after a rise are not judged against the old noise until the median follows, 10 s
    later (review HB18-1, HB18-6)."""

    def __init__(self, n=SIGMA_HISTORY):
        self.n = n
        self.hist = {}
        self.risen = {}

    def ref(self, ch):
        h, r = self.hist.get(ch), self.risen.get(ch)
        if not h:
            return None
        ref = float(np.median(h))
        return max(ref, min(float(np.median(r)), r[-1])) if r else ref

    def add(self, ch, sigma, level=None):
        if level is not None:
            self.risen[ch] = []                 # the records since the rise
        for h, v in ((self.hist.setdefault(ch, []), sigma),
                     (self.risen.get(ch), sigma if level is None else level)):
            if h is not None:
                h.append(v)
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


def summarize(records, events, channels, elapsed=None, series=None, more=None):
    """records: dicts t, dur, ch {ch: stats}; events: all events, or those kept one by one,
    and more the tally of the rest (review HB19-3). Returns per channel counts, rates, the
    biggest event, hum settle time, DC drift; coverage; both-channel count.
    series: optional {ch: dict(t, hum, noise, dc)} already collected from the records (the
    page keeps them), so an hours-long log is not walked again on every redraw."""
    name_pulses(records, events)
    counts = tally(events, None if more is None else copy.deepcopy(more))
    covered = sum(r["dur"] for r in records)
    if elapsed is None:
        elapsed = (records[-1]["t"] + records[-1]["dur"]) if records else 0.0
    minutes = covered / 60 if covered else 0.0
    out = dict(covered=covered, elapsed=elapsed,
               coverage=covered / elapsed if elapsed else None,
               n_both=counts["n_both"], ch={})
    for ch in channels:
        c = counts["ch"][ch]
        if series is not None:
            sr = series[ch]
            t, hum, noise, dc = sr["t"], sr["hum"], sr["noise"], sr["dc"]
        else:
            t = [r["t"] for r in records if ch in r["ch"]]
            hum = [r["ch"][ch]["hum"] for r in records if ch in r["ch"]]
            noise = [r["ch"][ch]["noise"] for r in records if ch in r["ch"]]
            dc = [r["ch"][ch]["dc"] for r in records if ch in r["ch"]]
        out["ch"][ch] = dict(
            n=c["n"], n_only=c["n_only"], n_clear=c["n_clear"], n_click=c["n_click"], n_burst=c["n_burst"],
            n_pulse=sum(c["n_pulse"].values()),
            pulse_hz=max(c["n_pulse"], key=c["n_pulse"].get, default=None),
            rate=c["n"] / minutes if minutes else None,
            rate_only=c["n_only"] / minutes if minutes else None,
            n_long=c["n_long"], long_s=c["long_s"], biggest=c["biggest"],
            hum_settle=settle_time(t, hum), noise_settle=settle_time(t, noise),
            hum_first=hum[0] if hum else None, hum_last=hum[-1] if hum else None,
            dc_first=dc[0] if dc else None, dc_last=dc[-1] if dc else None,
            dc_span=(max(dc) - min(dc)) if dc else None)
    return out


def verdict(summary, channels, lowest=False):
    """Lines of (level, text) for the result. With one channel logged nothing tells its own
    crackle from what both channels share: no verdict on its parts then (review HB20-3).
    lowest: "Event at" is as low as it goes."""
    lines = []
    chs = summary["ch"]
    if not chs:
        return lines
    nb = summary["n_both"]
    minutes = summary["covered"] / 60 if summary["covered"] else 0.0
    # pulses at the mains' rate are no crackle, whichever channels they reach (HB19-3)
    pulses = [ch for ch in channels if chs[ch]["n_pulse"]]
    if pulses:
        n = " and ".join(f"{chs[ch]['n_pulse']} in CH{ch + 1}" for ch in pulses)
        hz = " and ".join(str(f) for f in sorted({chs[ch]["pulse_hz"] for ch in pulses}))
        lines.append(("warn", f"Pulses at {hz} Hz, in step with the mains ({n}): no crackle, "
                      "but the rectifier's switching or a lamp dimmer on the same mains. "
                      "Switch dimmers off; try a snubber across the rectifier or the HT "
                      "winding."))
    for ch in channels:
        c = chs[ch]
        r = c["rate_only"]
        if r is None:
            continue
        short = (c["n_only"] - c["n_long"]) / minutes
        if r >= 0.1 and not c["n_long"] and c["n_clear"] < CLEAR_SHARE * c["n_only"] \
                and c["n_clear"] < CLEAR_RATE * minutes:
            # pulses of which a few only pass the threshold look the same (review HB26-4)
            lines.append(("warn", f"CH{ch + 1}: faint clicks ({r:.2g} per minute), hardly any "
                          f"more than {PART_WEAK:g} × the level of “Event at”: crackle, or pulses of the "
                          "rectifier or a dimmer of which only a few pass it. "
                          + ("“Event at” is at its lowest: switch dimmers off and log again while "
                             "tapping the parts gently; crackle answers to it." if lowest else
                             "Measure again with a lower “Event at”: pulses in step with the "
                             "mains are then recognised.")))
            continue
        if len(channels) == 1:
            if r >= 0.1 or c["n_long"]:
                long_ = (f", and {c['long_s']:.1f} s of frying or dense crackle"
                         if c["n_long"] else "")
                lines.append(("warn", f"CH{ch + 1} crackles ({r:.2g} per minute{long_}). With "
                              "one channel logged this is either a part in it (a carbon plate "
                              "resistor, a coupling capacitor, a tube, a solder joint) or "
                              "something both channels share (the mains, the rectifier, the B+ "
                              "capacitors, the heater supply): log CH1 + CH2 to tell which."))
            continue
        if r >= 1.0:
            lines.append(("bad", f"CH{ch + 1} crackles on its own ({r:.1f} per minute): a part "
                          "in that channel — a carbon plate resistor, a coupling capacitor, a "
                          "tube, a solder joint. Tap gently, warm (hair dryer) or cool "
                          "(freezer spray) one part at a time while watching the log."))
        elif short >= 0.1:
            lines.append(("warn", f"CH{ch + 1}: an occasional click of its own ({short:.2f} "
                          "per minute): watch it; a rising rate points at a part going."))
        if c["n_long"]:         # one event, however long: the rate does not show it
            n = f"{c['n_long']} burst{'s' if c['n_long'] != 1 else ''}"
            lines.append(("warn", f"CH{ch + 1}: {c['long_s']:.1f} s of frying or dense "
                          f"crackle of its own ({n} longer than {LONG_S:g} s): a part in that "
                          "channel, or an oscillation that comes and goes."))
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
