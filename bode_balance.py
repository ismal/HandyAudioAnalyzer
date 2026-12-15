"""
Response summary of a Bode sweep: per channel the gain at a reference frequency,
polarity, −1 / −3 dB points and low/high-frequency peaking; for a stereo sweep the
balance between the channels (CH1 − CH2 in dB and degrees). Pure numpy, no Qt.

All frequencies in Hz, gains in dB, phases in degrees. Points are taken in sweep order
and sorted by frequency here; NaN values (clipped points) are skipped.
"""

import math
from dataclasses import dataclass, field

import numpy as np

BALANCE_TOL_DB = 0.5              # |CH1 − CH2| within this is "balanced"
PEAK_MIN_DB = 0.25                # smaller bumps above the reference are not peaking
BALANCE_BAND = (20.0, 20e3)       # audio band for the balance figures


def _clean(freqs, *series):
    """Sorted by frequency, points with a NaN in any series removed."""
    f = np.asarray(freqs, float)
    cols = [np.asarray(s, float) for s in series]
    ok = np.isfinite(f) & (f > 0)
    for c in cols:
        ok &= np.isfinite(c)
    order = np.argsort(f[ok])
    return [f[ok][order]] + [c[ok][order] for c in cols]


def interp_logf(freqs, values, f):
    """Value at f, linear in log f between the sweep points; None outside the sweep."""
    freqs, values = _clean(freqs, values)
    if len(freqs) == 0 or not freqs[0] * 0.999 <= f <= freqs[-1] * 1.001:
        return None
    return float(np.interp(math.log10(f), np.log10(freqs), values))


def wrap_deg(d):
    """Angle in (−180°, 180°]."""
    d = (d + 180.0) % 360.0 - 180.0
    return 180.0 if d == -180.0 else d


def _crossing(f0, v0, f1, v1, level):
    """Frequency where the line (log f0, v0)–(log f1, v1) crosses level."""
    if v1 == v0:
        return f1
    a = (level - v0) / (v1 - v0)
    return 10 ** (math.log10(f0) + a * (math.log10(f1) - math.log10(f0)))


@dataclass
class ChannelSummary:
    ref_hz: float                      # the reference actually used
    gain_db: float                     # gain at the reference
    phase_deg: float                   # phase at the reference, wrapped
    inverted: bool                     # |phase| > 90° at the reference
    # level (1, 3) -> (f_low, f_high); None = not reached inside the sweep
    edges: dict = field(default_factory=dict)
    lf_peak: tuple = None              # (f, dB above the reference) or None
    hf_peak: tuple = None
    f_min: float = 0.0                 # sweep range used
    f_max: float = 0.0


def channel_summary(freqs, gain_db, phase_deg, ref_hz=1e3, levels=(1.0, 3.0),
                    peak_min_db=PEAK_MIN_DB):
    """Summary of one channel, or None with fewer than two valid points. A reference
    outside the sweep is moved to the nearest end."""
    f, g, p = _clean(freqs, gain_db, phase_deg)
    if len(f) < 2:
        return None
    ref = min(max(ref_hz, f[0]), f[-1])
    lf = np.log10(f)
    # unwrap before interpolating: a phase curve crossing ±180° (e.g. 170° → −170°)
    # otherwise interpolates through 0° at the reference (DSP7-4)
    pu = np.degrees(np.unwrap(np.radians(p)))
    g_ref = float(np.interp(math.log10(ref), lf, g))
    p_ref = wrap_deg(float(np.interp(math.log10(ref), lf, pu)))
    n = g - g_ref                                     # normalised to the reference
    s = ChannelSummary(ref, g_ref, p_ref, abs(p_ref) > 90.0, f_min=float(f[0]),
                       f_max=float(f[-1]))
    hi = [(float(a), float(b)) for a, b in zip(f, n) if a > ref]
    lo = [(float(a), float(b)) for a, b in zip(f[::-1], n[::-1]) if a < ref]
    for level in levels:
        edge = []
        for side in (lo, hi):
            prev, found = (ref, 0.0), None
            for fa, va in side:
                if va <= -level:
                    found = _crossing(prev[0], prev[1], fa, va, -level)
                    break
                prev = (fa, va)
            edge.append(found)
        s.edges[level] = tuple(edge)
    for side, attr in ((lo, "lf_peak"), (hi, "hf_peak")):
        if side:
            fa, va = max(side, key=lambda t: t[1])
            if va >= peak_min_db:
                setattr(s, attr, (fa, va))
    return s


@dataclass
class BalanceSummary:
    ref_hz: float
    diff_ref_db: float                 # CH1 − CH2 at the reference
    max_db: float                      # largest |CH1 − CH2| in the band, signed
    f_max_db: float
    max_deg: float                     # largest phase difference in the band, signed
    f_max_deg: float
    band: tuple                        # (f_low, f_high) actually covered
    opposite_polarity: bool

    @property
    def balanced(self):
        return abs(self.max_db) <= BALANCE_TOL_DB


def difference(freqs, g1, p1, g2, p2, opposite_polarity=False):
    """CH1 − CH2 per point: (freqs, dB, degrees). With opposite polarity the 180° is
    taken out of the phase difference, so it shows the remaining mismatch."""
    f, a, b, c, d = _clean(freqs, g1, p1, g2, p2)
    dp = np.array([wrap_deg(x - y - (180.0 if opposite_polarity else 0.0))
                   for x, y in zip(b, d)])
    return f, a - c, dp


def balance_summary(freqs, g1, p1, g2, p2, ref_hz=1e3, band=BALANCE_BAND):
    """Balance of a stereo sweep, or None with fewer than two common valid points."""
    s1 = channel_summary(freqs, g1, p1, ref_hz)
    s2 = channel_summary(freqs, g2, p2, ref_hz)
    if s1 is None or s2 is None:
        return None
    # decide polarity from the relative phase at the reference, not from separate ±90°
    # classifications of both channels: −91.6° and −88.4° are only 3.2° apart (DSP7-1)
    opposite = abs(wrap_deg(s1.phase_deg - s2.phase_deg)) > 90.0
    f, dg, dp = difference(freqs, g1, p1, g2, p2, opposite)
    if len(f) < 2:
        return None
    inside = (f >= band[0] * 0.98) & (f <= band[1] * 1.02)    # HS3 frequencies are not exact
    if not inside.any():
        inside = np.ones_like(f, bool)
    fi, gi, pi = f[inside], dg[inside], dp[inside]
    k, m = int(np.argmax(np.abs(gi))), int(np.argmax(np.abs(pi)))
    ref = s1.ref_hz
    return BalanceSummary(ref, float(np.interp(math.log10(ref), np.log10(f), dg)),
                          float(gi[k]), float(fi[k]), float(pi[m]), float(fi[m]),
                          (float(fi[0]), float(fi[-1])), opposite)
