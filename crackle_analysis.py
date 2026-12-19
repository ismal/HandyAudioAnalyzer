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
  clean: a run of blocks more than LOUD_K × the noise around it (at most the last records'
  noise) that comes back to the noise is a burst, its blocks not clean, its level the noise
  around it (review HB12-1). A run that lasts to the record's end is judged by how the next
  record starts (the worker analyses a record once the next one is in): back at the noise, a
  burst; still loud, a new noise level, as is a run longer than MAX_BURST_BLOCKS or one whose
  loud blocks alternate with quiet ones (a periodic buzz: review HB13-1, HB13-2), though a
  stretch of MIN_BURST_BLOCKS consecutive loud blocks in it is judged (a burst on the buzz:
  HB14-1). A buzz or a burst going on into the next record for less than MIN_BURST_BLOCKS
  blocks (loud from its first CONT_S, however it swells) does not make it loud (HB14-1,
  HB14-2, HB16-1), nor does a burst there that comes back to the noise and starts after the
  record's first quiet samples (a separate event, HB15-2); after a loud run to the previous
  record's end, the part loud from the record's first samples is that run's last ms, a
  later one (also after a buzz's ring below the threshold: HB17-3), or a far louder one
  after a dip, a new event (HB14-2, HB15-1, HB16-1, HB17-4). A burst going on for longer is
  found in the next record from its start, its part in this record not an event however
  its level varies (HB17-2). In the log's last record
  a run that stops before the last block is judged by the blocks after it (HB14-3). A
  record with no clean block, or whose clean blocks have far more peaks beyond TAIL_K sigmas
  than noise has (many small pops), is held: the noise is the smaller of its own and the
  running median of the last records', except where the noise has risen (FOOT_K above that,
  in clean blocks with no peak beyond TAIL_K, or a new noise level: a buzz's ring makes a
  record held, HB17-1). Samples less than GAP_S apart are one event: its
  time, peak (high-passed), duration; a click is shorter than CLICK_MAX_S, a longer one a
  burst.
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
DEFAULT_FACTOR = 8.0
SNIP_PRE_S, SNIP_POST_S = 0.010, 0.040
SETTLE_DB = 1.0
PAD_S = 0.020               # the high-pass: the record extended this much at each end
EDGE_S = 0.002              # ... and events this close to an end are not counted
CONT_S = 0.0005             # a record whose first CONT_S is loud goes on from the record
                            # before (a burst across the dead time), judged by that part's
                            # own level: review HB15-1, HB15-2, HB16-1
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
    if not (i < max(1, n0 // 4) and _rms(y[:max(1, n0 // 2)]) > max(start / LOUD_K,
                                                                    LOUD_K * noise)):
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


def head_noise(y, fs, sigma_ref=None):
    """The noise at the start of a record (y: high-passed, see highpass), for the record
    before it (analyze_record's next_noise): inf when the record starts loud (a burst going
    on for MIN_BURST_BLOCKS blocks or more, or a new noise level). Review HB13-1; a burst
    going on for less (its last ms: HB14-2, HB16-1) or a separate burst after the record's
    first quiet ms (HB15-2) does not make it loud. The burst going on is judged against the
    noise of the quiet blocks after the first run that may be a burst, when that starts
    with the record, else before it (at most BASE_BLOCKS), with DEFAULT_FACTOR × it as the
    threshold (see _carry)."""
    bs, _, bl = block_sigmas(y, fs)
    loud = loud_blocks(bs, sigma_ref)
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


def _judge(bs, loud, sigma_ref, prev_tail, next_noise):
    """The runs of loud blocks that are bursts (see burst_blocks): (mask, level, tail, end,
    lasting), tail the length in blocks of the run that may be a burst (see _runs) reaching
    the record's end (0 if none), end the length of the loud blocks (gaps up to GAP_BLOCKS)
    reaching its end, lasting the blocks of the runs that are not bursts (a new noise
    level)."""
    nb = len(bs)
    burst = np.zeros(nb, bool)
    lasting = np.zeros(nb, bool)
    blev = np.full(nb, np.nan)
    idx = np.flatnonzero(loud)
    end = 0
    if idx.size and idx[-1] >= nb - 1 - GAP_BLOCKS:
        g = np.flatnonzero(np.diff(idx) > GAP_BLOCKS + 1)
        end = nb - int(idx[g[-1] + 1] if g.size else idx[0])
    runs = _runs(loud)
    quiet = (bs > 0) & ~loud
    tail = 0
    for a, b in runs:
        at_start, at_end = a <= GAP_BLOCKS, b >= nb - GAP_BLOCKS
        if at_end:
            tail = nb - a
        lasting[a:b] = True                     # unless it is a burst, below
        if b - a + (prev_tail if at_start else 0) > MAX_BURST_BLOCKS:
            continue                            # too long for a burst: a noise level
        # the noise after and before the run: the nearest BASE_BLOCKS quiet blocks; after a
        # run to the record's end, the next record's start; before the record, sigma_ref
        after = (next_noise if at_end else
                 _median_or_none(bs[b:][quiet[b:]][:BASE_BLOCKS]))
        if at_end and next_noise is None and b < nb:
            # the log's last record (no next one): a run that comes back to the noise before
            # its last block is judged by its quiet blocks after it (review HB14-3)
            after = _median_or_none(bs[b:][quiet[b:]])
        before = (sigma_ref if a == 0 else
                  _median_or_none(bs[:a][quiet[:a]][-BASE_BLOCKS:]))
        if after is None or before is None or not before > 0:
            continue                            # lasts on, or nothing before: a level
        side = max(before, after)
        if np.median(bs[a:b]) > LOUD_K * side:
            burst[a:b] = True
            lasting[a:b] = False
            blev[a:b] = side
    return burst, blev, tail, end, lasting


def _bursts(bs, sigma_ref=None, prev_tail=0, next_noise=None):
    """burst_blocks, the length in blocks of the run that may be a burst reaching the
    record's end (0 if none): the next record's prev_tail, the blocks of the loud blocks
    reaching its end, the blocks of the runs loud against sigma_ref that are not bursts
    (a new noise level: HB17-1), and the blocks loud against sigma_ref (see loud_blocks;
    none without it). The runs are judged twice: loud against the noise around
    them (a burst on a noise that has just risen), and against the lower of that and
    sigma_ref (a long burst, one at a record's end: review HB13-1)."""
    bs = np.asarray(bs, float)
    nb = len(bs)
    if nb < 3 or not (bs > 0).any():
        return (np.zeros(nb, bool), np.full(nb, np.nan), 0, 0, np.zeros(nb, bool),
                np.zeros(nb, bool))
    around = _around(bs)
    burst, blev, tail, end, _ = _judge(bs, loud_blocks(bs, None, around), sigma_ref,
                                       prev_tail, next_noise)
    lasting = loud = np.zeros(nb, bool)
    if sigma_ref is not None and sigma_ref > 0:
        loud = loud_blocks(bs, sigma_ref, around)
        m, lev, tail, end, lasting = _judge(bs, loud, sigma_ref, prev_tail, next_noise)
        blev = np.where(m, np.fmin(blev, lev), blev)
        burst |= m
    return burst, blev, tail, end, lasting & ~burst, loud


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
      record's loud run to its end, when it starts with the record;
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
    return _bursts(bs, sigma_ref, prev_tail, next_noise)[:2]


def _foot(core, ext):
    """The blocks of core and those of ext joined to it (stretches of core or ext blocks
    that hold a core block)."""
    m = core | ext
    if not core.any():
        return core
    seg = np.cumsum(m & ~np.concatenate(([False], m[:-1])))
    return m & np.isin(seg, np.unique(seg[core]))


def _local_median(bs, mask, fill):
    """Each block's median of the blocks of bs in mask within LOCAL_BLOCKS of it (fill
    where there is none)."""
    w = LOCAL_BLOCKS
    v = np.pad(np.where(mask, bs, np.nan), w, constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(v, 2 * w + 1)
    have = np.isfinite(win).any(axis=1)
    out = np.array(fill, float) * np.ones(len(bs))
    if have.any():
        out[have] = np.nanmedian(win[have], axis=1)
    return out


def _noise_level(y, fs, sigma_ref=None, prev_tail=0, next_noise=None):
    bs, dev, bl = block_sigmas(y, fs)
    y = np.asarray(y, float)
    n = len(y)
    nb = len(bs)
    clean = (bs > 0) & (dev.max(axis=1) < CLEAN_K * bs)
    burst, blev, tail, end, lasting, loud = _bursts(bs, sigma_ref, prev_tail, next_noise)
    clean &= ~burst
    tb = np.zeros(nb, int)                      # the clean blocks' peaks beyond TAIL_K
    if clean.any():
        sigma = float(np.median(bs[clean]))
        lev = _local_median(bs, clean, sigma)
        z = dev[clean] / lev[clean, None]
        tb[clean] = np.count_nonzero(z > TAIL_K, axis=1)
        held = int(tb[clean].sum()) > max(TAIL_MIN, TAIL_EXCESS * TAIL_P * z.size)
    else:
        sigma = robust_sigma(y)
        lev = np.full(nb, sigma)
        held = True
    lev[burst] = blev[burst]
    if held and sigma_ref is not None:
        # held: at most the last records' noise, but not where the noise has risen (review
        # HB17-1): a buzz's ring makes a record held, and a rise of the noise in it is a
        # level, not events. Risen: the noise of the clean blocks around a block, without
        # the loud ones that are not a new noise level (a buzz's ring, a short burst), more
        # than FOOT_K × sigma_ref, where most of the blocks within LOCAL_BLOCKS (and most of
        # the clean ones) are clean, risen and have no peak beyond TAIL_K (noise, not many
        # small pops), or in a run loud against sigma_ref that is not a burst (a new noise
        # level: HB17-2) and the risen blocks next to it. There the level is that noise
        lev2 = np.fmin(lev, _local_median(bs, clean & ~(loud & ~lasting), np.nan))
        up = (lev2 > FOOT_K * sigma_ref) & ~burst
        risen = clean & up & (tb == 0)
        win = np.ones(2 * LOCAL_BLOCKS + 1, int)
        n_up = np.convolve(risen.astype(int), win, "same")
        n_not = np.convolve((clean & ~risen).astype(int), win, "same")
        n_all = np.convolve(np.ones(nb, int), win, "same")
        keep = up & (((2 * n_up > n_all) & (n_up > n_not)) | _foot(lasting, up))
        lev = np.where(keep, lev2, np.minimum(lev, sigma_ref))
    if end and next_noise == math.inf:
        # a new noise level from near the record's end on (the next record starts at it):
        # the clean blocks around its first blocks, and the block it starts in, are mostly
        # the old noise (review HB13-1)
        k = np.arange(max(0, nb - min(end, 2 * LOCAL_BLOCKS) - 1), nb)
        run = np.flatnonzero(lasting)
        if run.size and run[-1] >= nb - 1 - GAP_BLOCKS:
            # a burst going on into the next record, found there from its start: over the
            # whole run, each block's own noise up to LOUD_K × the level (at least the
            # run's median block), so the louder stretches of a burst whose level varies
            # are not events in this record, while a pop in it is (review HB17-2)
            g = np.flatnonzero(np.diff(run) > 1)
            a = int(run[g[-1] + 1] if g.size else run[0])
            r = np.arange(max(0, a - 1), nb)
            cap = LOUD_K * np.maximum(lev[r], np.median(bs[a:]))
            lev[r] = np.maximum(lev[r], np.minimum(bs[r], cap))
            k = np.union1d(k, r[:1])
        lev[k] = np.maximum(lev[k], bs[k])
    level = np.repeat(lev, bl)
    if len(level) < n:
        level = np.concatenate([level, np.full(n - len(level), lev[-1])])
    return level, sigma, held, tail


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
                   ch=0, rng=None, snippets=True, prev_tail=0, next_noise=None, y=None):
    """One channel's record. prev_tail: the previous record's stats["tail"]; next_noise:
    head_noise of the next record (inf: it starts loud; None: there is none, the log's last
    record), so a burst at a record's end is told from a new noise level (review HB13-1);
    y: x high-passed, if already done (the worker does it for head_noise). Returns (stats,
    events): stats dc, hum, noise, sigma (high-passed noise, for the running median), held
    (see noise_level), clipped, tail (the blocks of a loud run to the record's end, for the
    next record; after one, the part of this record that goes on from it, when it was judged
    there as a burst (see head_noise, _carry), is its end, not a new event: HB14-2, HB15-1,
    HB16-1);
    events dicts t (s since the log's start), ch, peak, dur, kind, and snippet (the record
    around it, DC removed) when asked."""
    x = np.asarray(x, float)
    dc = float(np.mean(x))
    res = ha.analyze([x], fs, mains=mains, n_harmonics=N_HUM, f_low=20.0,
                     f_high=min(20e3, 0.45 * fs))
    y = highpass(x, fs) if y is None else np.asarray(y, float)
    level, sigma, held, tail = _noise_level(y, fs, sigma_ref, prev_tail, next_noise)
    thr = factor * np.maximum(level, 1e-9)
    # after a loud run to the previous record's end, judged there as a burst (this record's
    # start is not loud: head_noise), the part that goes on from this record's first samples
    # is that run's last ms (HB14-2), however it swells (HB16-1); a click or pop after the
    # record's first quiet samples (the run ended in the dead time), or far louder after a
    # quieter stretch, is a new event (review HB15-1)
    cont = (_carry(y, fs, level[0], thr)
            if prev_tail and math.isfinite(head_noise(y, fs, sigma_ref)) else 0)
    clipped = bool(rng is not None and np.max(np.abs(x)) >= 0.98 * rng)
    events = []
    pre, post = int(SNIP_PRE_S * fs), int(SNIP_POST_S * fs)
    edge = int(EDGE_S * fs)
    for i0, i1, ip in find_events(y, fs, thr):
        if i0 < cont:
            if i1 < cont:
                continue                        # the burst going on: counted before
            i0 = cont + int(np.flatnonzero(np.abs(y[cont:i1 + 1]) > thr[cont:i1 + 1])[0])
            ip = i0 + int(np.argmax(np.abs(y[i0:i1 + 1])))   # what follows it: its own
        if ip < edge or ip >= len(y) - edge:
            # the high-pass rings at the record's ends: a burst running to one end counts by
            # its part away from them, if that is longer than a click (review HB13-1)
            a, b = max(i0, edge), min(i1, len(y) - edge - 1)
            if (b - a + 1 < CLICK_MAX_S * fs or (i0 < edge and i1 >= len(y) - edge)
                    or not np.any(np.abs(y[a:b + 1]) > thr[a:b + 1])):
                continue
            ip = a + int(np.argmax(np.abs(y[a:b + 1])))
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
                 held=held, clipped=clipped, mains=float(res.mains), tail=tail)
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
