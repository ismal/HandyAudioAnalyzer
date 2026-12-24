"""
Microphonics tap test (Hum & noise tab): the analysis of one tap, pure numpy.

A tap on a tube with a pencil gives a short thump at the amplifier's output. A microphonic
tube (a loose grid or plate) rings on at its mechanical resonance (often 1 … 5 kHz) for
tens to hundreds of milliseconds; a cracked solder joint, a loose socket contact or a
tube with a loose electrode gives crackle: separate broadband bursts. Per tap:

- peak level (V pk, and dB above the idle noise rms),
- decay time: how long the envelope (10 ms rms windows, 1 ms steps: half a period of 50 Hz
  hum) stays within 20 dB of its maximum (or 6 dB above the idle noise, when the tap was
  less than 26 dB above it): its longest stretch there, dips of up to 10 ms bridged, so the
  second touch of a pencil that bounces does not count as decay. For a tap that rises at
  once and decays this is the time to fall 20 dB; for a crackle it is the time over which
  it crackles, from the first burst to the last,
- ring frequency: the strongest line of the tail (from 10 ms after the envelope's rise to
  its last time above the decay target, at least 40 ms) and how much of the tail's energy
  lies within ±6 % of it (the tonal fraction),
- bursts: 1 ms blocks within 20 dB of the loudest one (and 12 dB above the noise), counted
  as separate bursts when they are 5 ms or more apart and the level fell 6 dB below that
  in between,
- verdict: rings (decays in 50 ms or more, tonal fraction ≥ 0.5, 8 periods or more: fewer
  is a tap that bounced), crackle (3 bursts or more, not tonal), slow (decays in 50 ms or
  more, no clear tone) or quiet. A tap whose envelope stays within 12 dB of the idle noise
  is quiet: too small to ring audibly.

The record is band-limited to 20 Hz … 20 kHz first with gentle (second- and fourth-order)
zero-phase slopes, so a subsonic recovery of the coupling capacitors after a thump does not
count as ringing and the filter itself adds no ringing.
"""

import math

import numpy as np

FS = 97656.25               # 16 bit, 97.7 kSa/s ...
N_REC = 131072              # ... the full record: 1.34 s
PRE_S = 0.1                 # pre-trigger
BAND = (20.0, 20e3)
ENV_WIN_S = 0.010           # envelope: rms over 10 ms ...
ENV_HOP_S = 0.001           # ... every 1 ms
DECAY_DB = 20.0             # decay time: to 20 dB below the envelope's maximum
NOISE_MARGIN_DB = 6.0       # ... or to 6 dB above the idle noise, if that is higher
QUIET_DB = 12.0             # an envelope within 12 dB of the idle noise: quiet
TAIL_SKIP_S = 0.010         # the ring frequency: from 10 ms after the maximum on
TAIL_MIN_S = 0.040
RING_MIN_S = 0.050          # decays in 50 ms or more ...
TONAL_MIN = 0.5             # ... with half of its tail's energy within ±TONE_REL: rings,
RING_MIN_PERIODS = 8        # ... for this many periods: a pencil that bounces after 25 … 50 ms
                            # gave a "ring" at 40 … 150 Hz of 2 … 7 (a tube's: 50 and more)
TONE_REL = 0.06
BURST_BLOCK_S = 0.001       # crackle: 1 ms blocks ...
BURST_DB = 20.0             # ... within 20 dB of the loudest ...
BURST_NOISE_DB = 12.0       # ... and 12 dB above the idle noise ...
BURST_GAP_S = 0.005         # ... are separate bursts when 5 ms or more apart ...
BURST_DIP_DB = 6.0          # ... and the level fell 6 dB below that in between
DECAY_DIP_S = 0.010         # the decay: the longest stretch above the target, dips up to 10 ms
                            # bridged. A pencil that bounces gives two short thumps, not one
                            # long decay (review HB20-1)
CRACKLE_MIN_BURSTS = 3
PEAK_MARGIN = 1.25          # trigger level: at least 1.25 x the idle record's peak
KINDS = ("quiet", "slow", "ring", "crackle")


def _db(v):
    return 20 * math.log10(v) if v > 0 else float("-inf")


def band_limit(x, fs, band=BAND):
    """x limited to band (Hz) with zero-phase slopes: 2nd order (12 dB/octave) below,
    4th order above. Gentle on purpose: a brick-wall edge would ring for a long time."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 8:
        return x - x.mean() if n else x
    f = np.fft.rfftfreq(n, 1 / fs)
    lo, hi = band
    r = f / lo
    h = r ** 2 / np.sqrt(1 + r ** 4)
    h /= np.sqrt(1 + (f / hi) ** 8)
    return np.fft.irfft(np.fft.rfft(x - x.mean()) * h, n)


def idle_noise(x, fs):
    """(rms, peak) of an idle record, band-limited; the peak also of the raw record (what
    the trigger sees)."""
    x = np.asarray(x, dtype=float)
    y = band_limit(x, fs)
    raw = x - x.mean()
    return float(np.sqrt(np.mean(y ** 2))), float(np.max(np.abs(raw)))


def trigger_level(noise_rms, noise_peak, factor):
    """The trigger level (V): factor x the idle noise rms, but at least PEAK_MARGIN x the
    idle record's peak, so the noise itself (a hum peak, a noise spike) does not trigger."""
    return max(factor * noise_rms, PEAK_MARGIN * noise_peak)


def envelope(y, fs, i0, trig, win=ENV_WIN_S, hop=ENV_HOP_S):
    """(t, rms): the rms of y over `win` every `hop` from sample i0 on; t of each window's
    centre in s from the trigger sample."""
    y = np.asarray(y, dtype=float)
    w = max(1, int(round(win * fs)))
    h = max(1, int(round(hop * fs)))
    if len(y) - i0 < w:
        return np.zeros(0), np.zeros(0)
    c = np.concatenate([[0.0], np.cumsum(y * y)])
    s = np.arange(i0, len(y) - w + 1, h)
    e = np.sqrt(np.maximum(c[s + w] - c[s], 0.0) / w)
    return (s + w / 2 - trig) / fs, e


def ring_frequency(seg, fs, band=BAND):
    """(frequency, tonal fraction) of a segment: its strongest line in band (Hann window,
    zero-padded, parabolic interpolation) and the fraction of its in-band energy within
    ±TONE_REL (at least ±2 bins of the segment's own resolution) of that line."""
    seg = np.asarray(seg, dtype=float)
    m = len(seg)
    if m < 64:
        return float("nan"), 0.0
    seg = seg - seg.mean()
    nfft = max(16384, 1 << (m - 1).bit_length())
    p = np.abs(np.fft.rfft(seg * np.hanning(m), nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / fs)
    sel = (f >= band[0]) & (f <= band[1])
    if not np.any(sel) or p[sel].sum() <= 0:
        return float("nan"), 0.0
    idx = np.flatnonzero(sel)
    k = int(idx[np.argmax(p[idx])])
    fk = f[k]
    if 0 < k < len(p) - 1 and p[k - 1] > 0 and p[k + 1] > 0:
        a, b, c = np.log(p[k - 1]), np.log(p[k]), np.log(p[k + 1])
        den = a - 2 * b + c
        if den < 0:
            fk = f[k] + 0.5 * (a - c) / den * (f[1] - f[0])
    half = max(TONE_REL * fk, 2 * fs / m)
    near = sel & (np.abs(f - fk) <= half)
    return float(fk), float(p[near].sum() / p[sel].sum())


def count_bursts(y, fs, i0, trig, noise_rms):
    """(bursts, span s): runs of 1 ms blocks within BURST_DB of the loudest block and
    BURST_NOISE_DB above the noise, runs less than BURST_GAP_S apart merged, and so are those
    between which the level did not fall BURST_DIP_DB below that: the tail of a slow decay
    flickers around it (review HB20-6)."""
    t, e = envelope(y, fs, i0, trig, BURST_BLOCK_S, BURST_BLOCK_S)
    if not len(e) or e.max() <= 0:
        return 0, 0.0
    thr = max(e.max() * 10 ** (-BURST_DB / 20), noise_rms * 10 ** (BURST_NOISE_DB / 20))
    on = np.flatnonzero(e >= thr)
    if not len(on):
        return 0, 0.0
    gap = max(1, int(round(BURST_GAP_S / BURST_BLOCK_S)))
    low = thr * 10 ** (-BURST_DIP_DB / 20)
    bursts = 1 + sum(float(e[a + 1:b].min()) < low
                     for a, b in zip(on[:-1], on[1:]) if b - a > gap)
    return bursts, float(t[on[-1]] - t[on[0]] + BURST_BLOCK_S)


def _longest_run(on, gap):
    """(first, last) of the longest run in the sorted indices on, gaps of up to `gap` bridged
    (the first of equals)."""
    cut = np.flatnonzero(np.diff(on) > gap)
    a = np.concatenate([[0], cut + 1])
    b = np.concatenate([cut, [len(on) - 1]])
    i = int(np.argmax(on[b] - on[a]))
    return int(on[a[i]]), int(on[b[i]])


def analyze(x, fs, trig, noise_rms=None):
    """The metrics of one tap: x the record (V), trig the trigger sample, noise_rms the
    idle noise (band-limited, V rms; None: from the pre-trigger part). Returns a dict:
    peak_v, peak_db (re the noise), t_peak, decay_s, decay_open (still above the target at
    the record's end), decay_to ('-20 dB' or 'noise'), ring_hz, tonal, bursts, span_s,
    kind (KINDS), score (for 'the worst tap': its kind, then its decay)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    trig = int(min(max(trig, 0), max(n - 1, 0)))
    pre = x[:trig]
    x = x - (pre.mean() if len(pre) >= 256 else x.mean())
    y = band_limit(x, fs)
    s0 = max(0, trig - int(round(0.005 * fs)))         # a little before the trigger
    if noise_rms is None or not noise_rms > 0:
        guard = int(round(0.01 * fs))
        p = y[:max(0, trig - guard)]
        noise_rms = float(np.sqrt(np.mean(p ** 2))) if len(p) >= 1024 else 0.0
    noise_rms = max(float(noise_rms), 1e-9)
    post = x[s0:]
    peak_v = float(np.max(np.abs(post))) if len(post) else 0.0
    t_pk_i = s0 + int(np.argmax(np.abs(post))) if len(post) else trig
    out = dict(peak_v=peak_v, peak_db=_db(peak_v / noise_rms) if peak_v > 0 else float("-inf"),
               t_peak=(t_pk_i - trig) / fs, noise_rms=noise_rms, decay_s=0.0,
               decay_open=False, decay_to="-20 dB", ring_hz=float("nan"), tonal=0.0,
               bursts=0, span_s=0.0, kind="quiet", score=0.0)
    t, e = envelope(y, fs, s0, trig)
    if not len(e) or e.max() <= 0:
        return out
    ip = int(np.argmax(e))
    e_pk = float(e[ip])
    target = e_pk * 10 ** (-DECAY_DB / 20)
    floor = noise_rms * 10 ** (NOISE_MARGIN_DB / 20)
    if floor > target:
        target, out["decay_to"] = floor, "noise"
    above = np.flatnonzero(e >= target)
    if not len(above):                                                          # no tap
        above = np.array([ip])
    h = int(round(ENV_HOP_S * fs))
    w = int(round(ENV_WIN_S * fs))

    def stretch(first, last):
        """The decay from first to last, and the ring frequency of its tail: from 10 ms after
        the envelope's rise until it decayed. Returns whether that is a tone."""
        out["decay_open"] = bool(last >= len(e) - 1)
        out["decay_s"] = float(t[last] - t[first])
        a = s0 + first * h + w // 2 + int(round(TAIL_SKIP_S * fs))
        dur = min(max(out["decay_s"] - TAIL_SKIP_S, TAIL_MIN_S), 1.0)
        b = min(n, a + int(round(dur * fs)))
        out["ring_hz"], out["tonal"] = (ring_frequency(y[a:b], fs) if b - a >= 256
                                        else (float("nan"), 0.0))
        return out["tonal"] >= TONAL_MIN and out["ring_hz"] == out["ring_hz"]

    out["bursts"], out["span_s"] = count_bursts(y, fs, s0, trig, noise_rms)
    loud = e_pk >= noise_rms * 10 ** (QUIET_DB / 20)
    whole = (int(above[0]), int(above[-1]))
    run = _longest_run(above, max(1, int(round(DECAY_DIP_S / ENV_HOP_S))))
    tonal = stretch(*whole)
    if loud and out["bursts"] >= CRACKLE_MIN_BURSTS and not tonal:
        out["kind"] = "crackle"                 # over the time it crackles
    else:
        if run != whole:
            tonal = stretch(*run)
        if loud and out["decay_s"] >= RING_MIN_S:
            if not tonal:
                out["kind"] = "slow"
            elif out["ring_hz"] * out["decay_s"] >= RING_MIN_PERIODS:
                out["kind"] = "ring"            # fewer periods: the tap bounced, quiet
    # the worst tap: a ringing one before a crackle before a slow one, then the longest
    if out["kind"] != "quiet":
        out["score"] = {"ring": 3.0, "crackle": 2.0, "slow": 1.0}[out["kind"]] \
            + min(out["decay_s"], 0.999)
    return out


def fmt_hz(f):
    if f != f:
        return "–"
    return f"{f / 1e3:.3g} kHz" if f >= 1e3 else f"{f:.0f} Hz"


def fmt_ms(s, open_=False):
    v = f"{s * 1e3:.0f} ms" if s < 1 else f"{s:.2f} s"
    return f"> {v}" if open_ else v


def verdict(m):
    """The verdict in words, e.g. 'rings at 2.3 kHz for 180 ms'."""
    k = m["kind"]
    d = fmt_ms(m["decay_s"], m["decay_open"])
    if k == "ring":
        return f"rings at {fmt_hz(m['ring_hz'])} for {d}"
    if k == "crackle":
        return f"crackle ({m['bursts']} bursts in {fmt_ms(m['span_s'])})"
    if k == "slow":
        return f"decays slowly ({d}, no clear tone)"
    return "quiet"


def spectrogram(x, fs, trig, nfft=4096, hop=512, band=BAND, log=True, rows=240):
    """Short-time spectrum of a record for display: dict(t0, t1 (s from the trigger, the
    image's edges), f0, f1, log, img (frames x rows, dBV rms of a sine in that bin)). With
    log the rows are spaced logarithmically from band[0] to band[1]: a row wider than a bin
    holds the largest of its bins (no line is lost), a narrower one is interpolated; else
    the FFT bins up to band[1]."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    if len(x) < nfft:
        x = np.concatenate([x, np.zeros(nfft - len(x))])
    frames = np.lib.stride_tricks.sliding_window_view(x, nfft)[::hop]
    w = np.hanning(nfft)
    amp = np.abs(np.fft.rfft(frames * w, axis=1)) * (2 / w.sum() / math.sqrt(2))
    db = 20 * np.log10(np.maximum(amp, 1e-9))
    f = np.fft.rfftfreq(nfft, 1 / fs)
    m = len(frames)
    t0 = (nfft / 2 - hop / 2 - trig) / fs
    t1 = t0 + m * hop / fs
    if log:
        fr = np.geomspace(band[0], band[1], rows)
        edges = np.sqrt(fr[:-1] * fr[1:])
        edges = np.concatenate([[fr[0] ** 2 / edges[0]], edges, [fr[-1] ** 2 / edges[-1]]])
        idx = np.searchsorted(f, edges)
        lo, hi = idx[:-1], idx[1:]
        img = np.empty((m, rows), dtype=np.float32)
        for i in range(m):
            img[i] = np.interp(fr, f, db[i])
        full = hi > lo
        if np.any(full):
            # empty rows have lo == hi, so each full row ends where the next full one starts
            starts = lo[full]
            img[:, full] = np.maximum.reduceat(db[:, :hi[full][-1]], starts, axis=1)
        return dict(t0=t0, t1=t1, f0=band[0], f1=band[1], log=True, img=img)
    k = int(np.searchsorted(f, band[1])) + 1
    df = f[1] - f[0]
    return dict(t0=t0, t1=t1, f0=-df / 2, f1=f[k - 1] + df / 2, log=False,
                img=db[:, :k].astype(np.float32))
