"""
Gain compression from a THD vs power sweep (no instrument, no GUI).

An amplifier's gain falls as it runs out of swing. The gain at every point (output
fundamental / generator level) is compared with the small-signal gain, and the output power
where it has fallen by 0.1, 0.5, 1 and 3 dB is interpolated; the 1 dB one is the usual
"1 dB compression point" (P1dB).

The input voltage is the generator's setting, not a measurement: both inputs of the HS3 are
on the two outputs. A steady loading of the generator scales the gain of every point alike and
cancels here; it does not cancel in the gain itself (gain_db).
"""

import math
import statistics

MARKS = (0.1, 0.5, 1.0, 3.0)   # dB below the small-signal gain
# Small-signal gain: from the points from the lowest level up, until there are REF_MIN of
# them over REF_SPAN_DB of drive. A fixed number of points alone spans next to nothing with
# many steps per decade, a fixed span alone holds too few with few steps
REF_MIN = 3
REF_SPAN_DB = 3.0
REF_LEVER = 4.0                # power ratio of these points from which a line through them is
                               # drawn back to no power; closer together: their median
REF_FLAT_DB = 0.15             # they may differ by this much; more: no small-signal gain
FLOOR_DB = 0.02                # interpolation: less than this counts as this (noise)
OK, FEW, NOT_FLAT = "ok", "too few points", "not flat"


def _db(x):
    return 20 * math.log10(x)


def _sample(p, ch):
    """(drive V rms, output V rms, power W) of channel `ch`, or None when it can't be used."""
    if ch not in p.get("chs", (0, 1)) or p.get("clip", (False, False))[ch]:
        return None
    try:
        s = float(p["vin"]), float(p["v1"][ch]), float(p["power"][ch])
    except (KeyError, TypeError):
        return None
    return s if all(math.isfinite(x) and x > 0 for x in s) else None


class Compression:
    """Gain of channel `ch` over the points of one test frequency, in the order measured.

    state     OK, FEW (no reference yet) or NOT_FLAT (the gain already changes at the lowest
              levels: there is no small-signal gain, and no power at a mark is given)
    gain_db   the small-signal gain (None with FEW)
    rows      [(point, drive V rms, power W, gain dB, change dB)]; change is NaN with FEW
    """

    def __init__(self, points, ch):
        self.ch = ch
        data = []
        for p in points:
            s = _sample(p, ch)
            # a clipped or missing record ends it: nothing is interpolated across a gap. So
            # does a drive that does not rise (the same frequency swept a second time)
            if s is None or data and s[0] <= data[-1][1]:
                break
            data.append((p, s[0], s[2], _db(s[1] / s[0])))
        ref = [(v, w, g) for _, v, w, g in data]
        probe = data[0][0].get("probe") if data else None
        if probe:
            # the gain the sweep read at 10 mV, before the start power: a sweep that starts
            # where the amplifier already compresses shows in it
            s = _sample(probe, ch)
            if s and s[0] < ref[0][0]:
                ref.insert(0, (s[0], s[2], _db(s[1] / s[0])))
        self.state, self.gain_db = FEW, None
        n = next((i for i in range(REF_MIN, len(ref) + 1)
                  if _db(ref[i - 1][0] / ref[0][0]) >= REF_SPAN_DB), 0)
        if n:
            w, g = [r[1] for r in ref[:n]], [r[2] for r in ref[:n]]
            self.gain_db = statistics.median(g)
            if max(w) >= REF_LEVER * min(w):
                # the gain falls about as the power rises: the line's end at no power. The
                # median of a sweep from 0.3 W was a point 0.1 dB down already, and the
                # 0.5 dB power read up to 16 % high (review DS24-1)
                self.gain_db = statistics.linear_regression(w, g).intercept
            self.state = OK if max(g) - min(g) <= REF_FLAT_DB else NOT_FLAT
        g0 = math.nan if self.gain_db is None else self.gain_db
        self.rows = [(p, v, w, g, g - g0) for p, v, w, g in data]

    def at(self, mark):
        """Where the gain first falls `mark` dB below small signal: dict(power, vin, thd), or
        None. thd is None where the noise hides it at one of the two points."""
        if self.state != OK or self.below_start(mark):
            return None
        for (pa, va, wa, _, a), (pb, _, wb, _, b) in zip(self.rows, self.rows[1:]):
            if a > -mark >= b:
                if wb <= wa:
                    # the output fell at that step (blocking, foldback): the last point before
                    return dict(power=wa, vin=va, thd=self._thd(pa, pa, 0.0))
                # log-log, as the powers at a THD: compression grows about as the power, and
                # a straight line in dB read the 1 dB power up to 23 % low at 2 steps a decade
                lo = max(-a, FLOOR_DB)
                t = math.log(mark / lo) / math.log(-b / lo)
                # the generator level follows from that power and the gain at the mark
                return dict(power=wa * (wb / wa) ** t,
                            vin=va * (wb / wa) ** (t / 2) * 10 ** ((a + mark) / 20),
                            thd=self._thd(pa, pb, t))
        return None

    def _thd(self, pa, pb, t):
        a, b = (p["thd"][self.ch] if "thd" in p else math.nan for p in (pa, pb))
        if not (a > 0 and b > 0) or any(p.get("thd_limit", (False, False))[self.ch]
                                        for p in (pa, pb)):
            return None
        return a * (b / a) ** t

    def below_start(self, mark):
        """The gain is `mark` dB down at the first point already."""
        return self.state == OK and self.rows[0][4] <= -mark

    def highest(self):
        """The highest power measured: what '> x' may say for a mark that was not reached."""
        return max((w for _, _, w, _, _ in self.rows), default=None)

    def text(self, mark, fmt):
        """Table cell for a mark; fmt formats a power in W."""
        if self.state != OK:
            return "–" if self.state == FEW else NOT_FLAT
        hit = self.at(mark)
        return (fmt(hit["power"]) if hit else "< start" if self.below_start(mark)
                else f"> {fmt(self.highest())}")
