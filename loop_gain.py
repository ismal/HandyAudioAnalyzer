"""
Loop gain of an amplifier's global feedback loop (Feedback-loop tab, loop_tab.py): stability
margins, Nyquist / Nichols plot data, closed-loop estimates and compensation / load what-if.
Pure numpy, no Qt, no instrument code. All frequencies in Hz, phases in degrees, gains in dB,
impedances in Ω (complex), capacitances in F.

Convention
  T(f) is the return ratio: closed loop = A / (1 + T). For negative feedback T is real and
  positive at mid-band. Three wirings measure it:
  - the loop opened at the secondary end of Rfb (X, driven by the generator, CH1 = X, CH2 =
    the secondary tap): T = −CH2/CH1 = −H (t_from_points). Rfb no longer loads the secondary,
    so T reads high by (1 + Zs∥ZL/Zin) (correct_loading).
  - series injection (Middlebrook), the loop closed: a transformer's secondary in series
    between the secondary tap (Y, CH2) and the end of Rfb (X, CH1); Vx = Vy + Vinj and
    T = −Vy/Vx = −H as above. Exact but for Zs∥ZL/Zin (the impedance ratio at the injection
    point), and Rfb still loads the secondary: no correction needed.
  - injection at the divider foot, the loop closed, no transformer: the end of Rk away from
    the cathode (the foot, F) lifted from ground and driven, CH1 = F, CH2 = the secondary tap.
    The cathode node sums the foot through Zk and the secondary through Zfb, whatever the
    valve does, so H = −(Zfb/Zk)·T/(1 + T) exactly: X = −H·Zk/Zfb = T/(1 + T) and
    T = X/(1 − X) (t_from_foot). Zk (Rk, from the cathode to the foot) and Zfb must be known:
    a relative error e in Zk/Zfb puts an error of about |1 + T|·e on T, small at the
    crossover (|1 + T| ~ 1) and large where |T| ≫ 1 (|T| = 20 dB: 1 % → 0.9 dB).

Margins (margins)
  The phase of T is unwrapped from the point nearest f_ref (1 kHz), where it is wrapped into
  (−180°, 180°]. Points above f_ref are the HF side, the others the LF side.
  - polarity: negative feedback when |T(f_ref)| ≥ 1 and |∠T(f_ref)| ≤ 90°, positive when the
    phase is further out (the loop latches or oscillates when closed: swap the feedback leads;
    the margins after the swap are given too), unknown when |T(f_ref)| < 1.
  - feedback amount 20·log|1 + T(f_ref)|.
  - crossover fc (|T| = 1) and phase crossings (∠T = ±180° + k·360°), interpolated linearly
    in log f between the points (gain in dB, phase in degrees).
  - PM_HF = 180° + ∠T(fc_HF), PM_LF = 180° − ∠T(fc_LF): the angle between T(fc) and −1,
    wrapped into (−180°, 180°], taken at the crossover where |T| falls going away from
    mid-band; with several, the smallest. (Wrapped, an OPT resonance that lifts |T| above 1
    again near ∠T = −360° does not read as a negative margin; on an unstable side the
    unwrapped value is kept so the margin stays negative.)
  - GM: −20·log|T| at the phase crossing closest to −1 from inside (|T| < 1, the largest
    |T|); on an unstable side the (negative) gain change that brings the nearest outer
    crossing back inside.
  - stability by the Nyquist criterion (T itself stable): every crossing of the negative real
    axis left of −1 (|T| > 1) counts one clockwise encirclement when the phase falls with
    frequency there, minus one when it rises; the mirror image at negative frequencies doubles
    it. A side with a net clockwise crossing is unstable; one with crossings left of −1 that
    cancel is conditionally stable (it oscillates when its gain drops by gm_low_db, e.g. in
    clipping or during warm-up). The total is told only when |T| is below −10 dB at both
    ends of the sweep and no step of the phase there is too large to unwrap.
  - Ms = max 1/|1+T| (1 over the shortest distance to −1), Mt = max |T/(1+T)|, peaks
    interpolated parabolically in dB against log f.
  - verdict per side: good for PM ≥ 45° and GM ≥ 10 dB, marginal for PM 30 … 45° or
    GM 6 … 10 dB, poor otherwise (TI: "usually 45° to 60°"; Venable: 30° PM gives about 5 dB
    GM, 10 dB GM needs about 60°); conditional stability is at best marginal.

What-if (all small-signal and linear; T as measured with the loop opened at the Rfb end)
  β = Zk/(Zk + Zfb), Zfb = Rfb ∥ Cfb:        T' = T·β'/β               (whatif_feedback)
  step network N = (1 + jωRsCs)/(1 + jω(R+Rs)Cs) on the node of resistance R (with the
  node's capacitance if known, fit_step_node):  T' = T·N'/N            (whatif_step)
  load: the secondary is a Thevenin source Zs, so T(ZL) = T_open·ZL/(ZL + Zs) exactly for
  the open-loop wiring; Zs = ZL·(T_open/T_ZL − 1) from two runs (zs_from_two_loads, or any
  two loads with zs_from_loads). Zs/(1 + T_open) is the closed-loop output impedance
  (Blackman), for a check against the Zout tab.
  closed loop: A_cl' = A_cl·fwd·(1 + T)/(1 + T'), fwd = A'/A the change of the forward gain:
  1 for a change of Rfb / Cfb (A∞ = 1/β moves the other way, A∞·T stays), N'/N for a step
  network, ZL'(ZL + Zs)/(ZL(ZL' + Zs)) for a load (closed_loop_ratio; whatif() returns fwd).
  The proposal's A_cl·(1+T)/(1+T') holds for the feedback network only.

Limits
  The what-if assumes the forward gain does not change when Zfb does; Cfb lowers the cathode
  node's impedance a little (in LoopModel T' is off by 0.03 dB / 1.7° at 200 kHz and
  0.55 dB / 6° at 1 MHz for 470 pF; the predicted PM is 0.2 … 1.3° pessimistic, GM within
  0.15 dB). Zk is the cathode resistor network only, not the valve's own cathode impedance.
  The opened loop reads T high by (1 + Zs∥ZL/Zin), Zin = Zfb + Zk (correct_loading undoes it
  with Zs). Both load runs must use the same tap and level, with the feedback taken from the
  loaded node. A Zobel on the primary, or any change inside the forward path, must be
  measured. Square-wave and closed-loop predictions take the ratio as 1 outside the sweep.

LoopModel is a nodal model of a valve amplifier (a triode with cathode feedback, a plate step
network, an output transformer with a resonance and a load-dependent Thevenin source, three
LF poles) for loop_tab's simulator and the tests; its numbers illustrate the methods and
predict no real amplifier.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from bode_balance import _crossing, wrap_deg
from bode_hs3 import unwrap_deg
from si_units import fmt_freq

ZS_REACH = 10.0           # zs_known(): the error of the runs may grow by this much, or
ZS_DIFF = 0.03            # the two runs differ by at least this part
REF_MAX = 10.0            # the polarity is not told from a point above this × f_ref
F_REF = 1000.0              # Hz: mid-band reference (polarity, feedback amount, phase turn)
PM_GOOD = 45.0              # deg: verdict "good" from here (with GM_GOOD) …
PM_MARGINAL = 30.0          # … "marginal" from here, "poor" below
GM_GOOD = 10.0              # dB, as PM_GOOD
GM_MARGINAL = 6.0           # dB, as PM_MARGINAL
COVERAGE_DB = -10.0         # |T| above this at a sweep end: a margin may lie outside the sweep
PHASE_STEP_MAX = 120.0      # deg between neighbouring points: the unwrapping is uncertain there
REFINE_DB = -20.0           # refine_points: phase crossings / jumps refined only above this |T|
REFINE_MIN_RATIO = 1.002    # refine_points: brackets narrower than this frequency ratio are done
MAG_FLOOR = 1e-12           # |T| floor for the dB scale (a point at exactly 0)
M_CONTOURS_DB = (0.0, 1.0, 3.0, 6.0)   # Nichols chart: closed-loop |T/(1+T)| contours
NICHOLS_MAX_DB = 40.0       # the open 0 dB contour is drawn up to this |T|
NYQUIST_RINGS_DB = (-20.0, -10.0, 10.0, 20.0, 30.0, 40.0)   # |T| rings of the compressed plot
E12 = (1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2)
RESONANCE_RISE_DB = 1.0     # what-if: |T| rising more than this at the HF resonance warns …
GM_DROP_DB = 0.5            # … when the HF gain margin falls by more than this as well
STEP_FIT_MIN = 0.05         # fit_step_r: points where the network changes T by at least this
GAP_RATIO = 1.3             # wide_gaps: several points missing over more than this …
GAP_RATIO_1 = 2.5           # … or a single one over more than this are not drawn across
OPEN = math.inf             # the impedance of an open load (no load)

_LEVELS = ("good", "unknown", "marginal", "poor")    # verdict severity, worst last


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _db(x):
    return 20 * np.log10(np.maximum(np.abs(x), MAG_FLOOR))


def _clean(f, T):
    """Sorted by frequency, NaN / non-positive points removed (a dead channel or a failed
    point from measure_point), duplicate frequencies averaged."""
    f = np.asarray(f, float).ravel()
    T = np.asarray(T, complex).ravel()
    if f.shape != T.shape:
        raise ValueError("f and T must have the same length")
    ok = np.isfinite(f) & (f > 0) & np.isfinite(T)
    f, T = f[ok], T[ok]
    order = np.argsort(f, kind="stable")
    f, T = f[order], T[order]
    if len(f) > 1 and np.any(np.diff(f) <= 0):
        # a refinement point that landed on a grid point
        uf, inv = np.unique(f, return_inverse=True)
        cnt = np.bincount(inv)
        T = (np.bincount(inv, T.real) + 1j * np.bincount(inv, T.imag)) / cnt
        f = uf
    return f, T


def t_from_points(points):
    """(f, T) from Bode transfer results (measure_point dicts, CH1 = X, CH2 = the secondary
    tap): T = −H. Dead-channel, NaN and clipped points are NaN (margins skips them)."""
    f, T = [], []
    for p in points:
        g, ph = p.get("gain_db"), p.get("phase_deg")
        bad = (g is None or ph is None or not (math.isfinite(g) and math.isfinite(ph))
               or p.get("clip_ch1") or p.get("clip_ch2") or p.get("dead_ch1"))
        f.append(float(p["freq_hz"]))
        T.append(complex(math.nan, math.nan) if bad else
                 -10 ** (g / 20) * complex(math.cos(math.radians(ph)), math.sin(math.radians(ph))))
    return np.array(f), np.array(T, complex)


def t_from_foot(H, zk, zfb):
    """T from the divider-foot wiring: H = CH2/CH1 (secondary over foot), zk the impedance
    from the cathode to the foot, zfb = Rfb ∥ Cfb (scalars or one per point):
    X = −H·Zk/Zfb = T/(1 + T), T = X/(1 − X)."""
    H = np.asarray(H, complex)
    X = -H * np.asarray(zk, complex) / np.asarray(zfb, complex)
    with np.errstate(divide="ignore", invalid="ignore"):
        return X / (1 - X)


def known_range(f, v):
    """(lowest, highest) frequency at which v (Zs, a predicted T) is known, i.e. not NaN; None
    when it is known on all of f. (nan, nan): nowhere."""
    f, ok = np.asarray(f, float), np.isfinite(np.asarray(v, complex))
    if ok.all():
        return None
    return (float(f[ok].min()), float(f[ok].max())) if ok.any() else (math.nan, math.nan)


def known_gap(f, v):
    """(from, to): the known frequencies on either side of where v is NaN within its known
    range (from before the first such place to after the last one), or None."""
    f, ok = np.asarray(f, float), np.isfinite(np.asarray(v, complex))
    order = np.argsort(f)
    f, ok = f[order], ok[order]
    i = np.flatnonzero(ok)
    far = np.flatnonzero(np.diff(i) > 1)
    return (float(f[i[far[0]]]), float(f[i[far[-1] + 1]])) if len(far) else None


def wide_gaps(f, T):
    """[(from, to)]: the valid points on either side of each place where T was measured but
    is not valid (NaN), too wide to be drawn across: more than one point is missing over
    more than GAP_RATIO, or one over more than GAP_RATIO_1 (R23-09)."""
    f = np.asarray(f, float).ravel()
    ok = np.isfinite(np.asarray(T, complex).ravel()) & np.isfinite(f) & (f > 0)
    good, bad = np.unique(f[ok]), np.unique(f[~ok & np.isfinite(f) & (f > 0)])
    n = np.searchsorted(bad, good[1:]) - np.searchsorted(bad, good[:-1], side="right")
    return [(float(a), float(b)) for a, b, k in zip(good[:-1], good[1:], n)
            if k and b > a * (GAP_RATIO_1 if k == 1 else GAP_RATIO)]


def break_at(f, holes, *ys):
    """(f, *ys) with a NaN put into each y inside every hole (from, to), so that a curve is
    not drawn across it (review FL23-7)."""
    f = np.asarray(f, float)
    at = [int(np.searchsorted(f, b * (1 - 1e-9))) for _, b in holes]
    return (np.insert(f, at, [math.sqrt(a * b) for a, b in holes]),
            *(np.insert(np.asarray(y, float), at, np.nan) for y in ys))


def interp_t(f, T, f_new, outside=np.nan, gaps=False):
    """T at f_new: |T| in dB and the unwrapped phase, each linear in log f between the valid
    points; `outside` (NaN) beyond the sweep. gaps: NaN inside wide_gaps, not a line across
    them."""
    holes = wide_gaps(f, T) if gaps else ()
    f, T = _clean(f, T)
    f_new = np.asarray(f_new, float)
    out = np.full(f_new.shape, outside, dtype=complex)
    if len(f) < 2:
        return out
    inside = (f_new >= f[0] * (1 - 1e-9)) & (f_new <= f[-1] * (1 + 1e-9)) & (f_new > 0)
    x = np.log10(f_new[inside])
    lf = np.log10(f)
    mag = np.interp(x, lf, _db(T))
    ph = np.interp(x, lf, np.unwrap(np.angle(T)))
    out[inside] = 10 ** (mag / 20) * np.exp(1j * ph)
    for a, b in holes:
        out[(f_new > a * (1 + 1e-9)) & (f_new < b * (1 - 1e-9))] = np.nan
    return out


def lost_runs(f_new, T_new):
    """[(from, to)]: the valid points on either side of each place where more than one point in
    a row of a pass gave no valid T (the pass's own end where there is none)."""
    f_new, T_new = np.asarray(f_new, float), np.asarray(T_new, complex)
    order = np.argsort(f_new)
    f_new, T_new = f_new[order], T_new[order]
    ok = np.isfinite(T_new) & (np.abs(T_new) > 0)
    out, i = [], 0
    while i < len(ok):
        k = i
        while k < len(ok) and not ok[k]:
            k += 1
        if k - i > 1:
            out.append((float(f_new[i - 1] if i else f_new[0] * (1 - 1e-9)),
                        float(f_new[k] if k < len(ok) else f_new[-1] * (1 + 1e-9))))
        i = k + 1
    return out


def lose_margins(m, full, runs):
    """Take the HF margins away from m (margins()) that a live-trim pass cannot tell: the f180
    or fc, of this pass or of the full sweep, lies where the pass lost its points (runs, see
    lost_runs). The line across them gave a GM up to 22 dB too high, and 2.8 dB for a loop that
    oscillates (review FL27-2)."""
    s, o = m["hf"], full["hf"]
    for at, val in (("fc_hz", "pm_deg"), ("f180_hz", "gm_db")):
        if any(x and a < x < b for x in (s[at], o[at]) for a, b in runs):
            s[at] = s[val] = s["ms_db"] = s["f_ms_hz"] = None
            m["ms"] = m["ms_db"] = m["f_ms_hz"] = m["stable"] = None
            poor = (s["pm_deg"] is not None and s["pm_deg"] < PM_MARGINAL
                    or s["gm_db"] is not None and s["gm_db"] < GM_MARGINAL)
            s["verdict"] = m["verdict"] = "poor" if poor else "unknown"


def update_t(f, T, f_new, T_new):
    """A sweep T(f) brought up to date with a few points of a later, shorter one, as the live
    trim measures it: (f, T) with the change T_new / T, which is smooth, interpolated over the
    sweep's own points and held beyond the new ones. The new points alone lost a narrow
    resonance between them, with the gain margin several dB too high (review FL24-1). NaN where
    more than one new point in a row is not valid (review FL24-5), and in the sweep's own wide
    gaps, as far as the new points do not fill them (review FL25-2)."""
    f0, lost = np.asarray(f, float), ~np.isfinite(np.asarray(T, complex))
    gone = np.zeros(len(f0), bool)
    for a, b in wide_gaps(f, T):
        gone |= lost & (f0 > a) & (f0 < b)
    gone = f0[gone]
    f, T = _clean(f, T)
    f_new, T_new = np.asarray(f_new, float), np.asarray(T_new, complex)
    order = np.argsort(f_new)
    f_new, T_new = f_new[order], T_new[order]
    ok = np.isfinite(T_new) & (np.abs(T_new) > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = T_new / interp_t(f, T, f_new)
    use = np.isfinite(r) & ok
    if not use.any():
        return np.concatenate([f, f_new]), np.concatenate([T, T_new])
    x, lx = np.log(f), np.log(f_new[use])
    out = T * np.exp(np.interp(x, lx, np.log(np.abs(r[use])))
                     + 1j * np.interp(x, lx, np.unwrap(np.angle(r[use]))))
    for lo, hi in lost_runs(f_new, T_new):
        out[(f > lo) & (f < hi)] = np.nan
    # a single lost point is drawn across: its neighbours and the sweep's shape tell enough
    lone = ~ok & np.r_[True, ok[:-1]] & np.r_[ok[1:], True]
    gone = gone[~np.isin(gone, f_new[ok])]
    # the new reading in place of the sweep's at the same frequency, not beside it
    both = np.isin(f, f_new[ok])
    f, out = f[~both], out[~both]
    f_all = np.concatenate([f, f_new[~lone], gone])
    T_all = np.concatenate([out, T_new[~lone], np.full(len(gone), np.nan, complex)])
    order = np.argsort(f_all, kind="stable")
    return f_all[order], T_all[order]


def peak_parabolic(f, db, mask=None):
    """(peak dB, f) of db over the points in mask: a parabola in dB against log f through the
    highest point and its neighbours (the highest point itself at an end). (None, None) when
    there is no point."""
    f = np.asarray(f, float)
    db = np.asarray(db, float)
    ok = np.isfinite(db) & np.isfinite(f) & (f > 0)
    if mask is not None:
        ok &= np.asarray(mask, bool)
    idx = np.nonzero(ok)[0]
    if len(idx) == 0:
        return None, None
    i = int(idx[np.argmax(db[idx])])
    best = (float(db[i]), float(f[i]))
    if 0 < i < len(db) - 1 and ok[i - 1] and ok[i + 1]:
        x = np.log10(f[i - 1:i + 2]) - math.log10(f[i])
        a, b, c = np.polyfit(x, db[i - 1:i + 2], 2)
        if a < 0:
            xv = -b / (2 * a)
            if x[0] <= xv <= x[2]:
                best = (float(c - b * b / (4 * a)), float(f[i] * 10 ** xv))
    return best


def _level_segments(v, level):
    """Segments i (between points i and i+1) where v crosses level: level in (min, max], so a
    point that only touches the level is no crossing."""
    a, b = v[:-1], v[1:]
    return np.nonzero((np.minimum(a, b) < level) & (level <= np.maximum(a, b)))[0]


def _odd180(a, b):
    """The odd multiples of 180° in (min(a, b), max(a, b)]."""
    lo, hi = min(a, b), max(a, b)
    j0 = math.floor((lo - 180.0) / 360.0) + 1
    j1 = math.floor((hi - 180.0) / 360.0)
    return [180.0 + 360.0 * j for j in range(j0, j1 + 1)]


def _fmt_db(x):
    return f"{x:.1f} dB"


# --------------------------------------------------------------------------- #
# Margins
# --------------------------------------------------------------------------- #
def _near_one(f, mag, holes):
    """{i: hole} for the holes (from, to) = f[i], f[i + 1] inside which |T| may pass 1."""
    out = {}
    for a, b in holes:
        i = int(np.searchsorted(f, a * (1 - 1e-9)))
        if min(mag[i], mag[i + 1]) < 6.0 and max(mag[i], mag[i + 1]) > COVERAGE_DB:
            out[i] = (a, b)
    return out


def _empty_side():
    return dict(fc_hz=None, pm_deg=None, f180_hz=None, gm_db=None, gm_low_db=None,
                f180_low_hz=None, ms_db=None, f_ms_hz=None, unstable=False,
                conditional=False, coverage_ok=False, end_db=None, end_hz=None, unseen=[],
                verdict="unknown", reasons=[], crossovers=[], phase_crossings=[])


def _empty_result(f_ref):
    e = np.array([])
    return dict(f=e, T=e.astype(complex), mag_db=e, phase_deg=e, f_ref=f_ref, t_ref=None,
                t_ref_db=None, t_ref_deg=None, polarity="unknown", feedback_db=None,
                hf=_empty_side(), lf=_empty_side(), ms=None, ms_db=None, f_ms_hz=None,
                mt=None, mt_db=None, f_mt_hz=None, encirclements=None, stable=None,
                conditional=False, crossovers=[], phase_crossings=[], verdict="unknown",
                reasons=[], warnings=[], swapped=None, holes=[])


def _judge_unseen(name, s):
    """A side with a wide part without valid points where |T| may pass 1 (s["unseen"]): what a
    line drawn across it gave is taken away, and the verdict is 'unknown' unless the points
    outside it show a poor loop. Returns the warnings."""
    def seen(x):
        return x is not None and not any(a <= x <= b for a, b in s["unseen"])
    whys = [f"{name.upper()}: no valid points between {fmt_freq(a)} and {fmt_freq(b)}, where "
            "|T| passes near 1: the margins there cannot be told. Measure again."
            for a, b in s["unseen"]]
    if s["unstable"]:
        poor = sum(p["cw"] for p in s["phase_crossings"]
                   if p["mag_db"] > 0 and seen(p["f_hz"])) > 0
    else:
        poor = (seen(s["fc_hz"]) and s["pm_deg"] < PM_MARGINAL
                or seen(s["f180_hz"]) and s["gm_db"] < GM_MARGINAL)
    if not poor:
        s.update(verdict="unknown", reasons=whys[:1], unstable=False)
    s["ms_db"] = s["f_ms_hz"] = None                    # its peak may lie there
    for at, val in (("fc_hz", "pm_deg"), ("f180_hz", "gm_db"), ("f180_low_hz", "gm_low_db")):
        if not seen(s[at]):
            s[at] = s[val] = None
    s["conditional"] = s["conditional"] and s["f180_low_hz"] is not None
    return whys


def _side(name, f, mag, s_db, xs, pcs, f_ref):
    """Margins of one side ('hf' above f_ref, 'lf' at and below it)."""
    hf = name == "hf"
    sel = f > f_ref if hf else f <= f_ref
    out = _empty_side()
    xs = [x for x in xs if x["side"] == name]
    pcs = [p for p in pcs if p["side"] == name]
    out.update(crossovers=xs, phase_crossings=pcs)
    left = [p for p in pcs if p["mag_db"] > 0]           # crossings left of −1
    right = [p for p in pcs if p["mag_db"] <= 0]
    out["unstable"] = sum(p["cw"] for p in left) > 0
    # the crossover where |T| falls going away from mid-band (an OPT resonance can add a
    # rising and a falling one further out)
    away = [x for x in xs if x["rising"] != hf] or xs
    if away:
        key = "pm_unwrapped" if out["unstable"] else "pm_deg"
        x = min(away, key=lambda c: c[key])
        out.update(fc_hz=x["f_hz"], pm_deg=float(x[key]))
    if out["unstable"]:
        p = min((p for p in left if p["cw"] > 0), key=lambda c: c["mag_db"])
        out.update(gm_db=-p["mag_db"], f180_hz=p["f_hz"])
    elif right:
        p = max(right, key=lambda c: c["mag_db"])
        out.update(gm_db=-p["mag_db"], f180_hz=p["f_hz"])
    if left and not out["unstable"]:
        p = min(left, key=lambda c: c["mag_db"])
        out.update(conditional=True, gm_low_db=p["mag_db"], f180_low_hz=p["f_hz"])
    if sel.any():
        out["ms_db"], out["f_ms_hz"] = peak_parabolic(f, s_db, sel)
    i_end = -1 if hf else 0
    out.update(end_db=float(mag[i_end]), end_hz=float(f[i_end]),
               coverage_ok=bool(mag[i_end] <= COVERAGE_DB))
    out["max_db"] = float(np.max(mag[sel])) if sel.any() else None
    return out


def _side_verdict(name, s):
    """Verdict level and reasons in plain words for one side."""
    tag = name.upper()
    end = f"{_fmt_db(s['end_db'])} at {fmt_freq(s['end_hz'])}"
    edge = "top" if name == "hf" else "bottom"
    reasons = []
    if s["max_db"] is None and s["end_db"] > 0:
        # no point on this side: 'no loop gain above 1' was not measured (review FL24-2)
        return "unknown", [f"{tag}: not measured, |T| is still {end}, the {edge} of the sweep."]
    if s["max_db"] is None or (s["max_db"] < 0 and not s["crossovers"]):
        return "none", [f"{tag}: no loop gain above 1 on this side."]
    pm, gm = s["pm_deg"], s["gm_db"]
    if s["unstable"]:
        reasons.append(
            f"{tag}: unstable - the loop gain is still {_fmt_db(-gm)} above 1 where its "
            f"phase reaches ±180° (at {fmt_freq(s['f180_hz'])}): the amplifier oscillates "
            "there when the loop is closed.")
        if pm is not None:
            reasons.append(f"{tag}: phase margin {pm:.0f}° at {fmt_freq(s['fc_hz'])}.")
        return "poor", reasons
    if pm is None:
        return "unknown", [f"{tag}: no |T| = 1 crossover in the sweep (|T| is still {end}, "
                           f"the {edge} of the sweep): the margins lie outside it."]
    levels = []
    txt = f"phase margin {pm:.0f}° at {fmt_freq(s['fc_hz'])}"
    if pm >= PM_GOOD:
        levels.append("good")
    elif pm >= PM_MARGINAL:
        levels.append("marginal")
        txt += f" (below {PM_GOOD:.0f}°: expect peaking and ringing)"
    else:
        levels.append("poor")
        txt += f" (below {PM_MARGINAL:.0f}°: strong peaking and ringing, close to oscillation)"
    if gm is None:
        if s["coverage_ok"]:
            txt += (f"; no ±180° phase crossing in the sweep (|T| ends at {end}), so the "
                    f"gain margin is at least {-s['end_db']:.0f} dB")
            levels.append("good")
        else:
            txt += (f"; the gain margin lies outside the sweep (|T| is still {end})")
            levels.append("unknown")
    else:
        txt += f"; gain margin {gm:.1f} dB at {fmt_freq(s['f180_hz'])}"
        if gm >= GM_GOOD:
            levels.append("good")
        elif gm >= GM_MARGINAL:
            levels.append("marginal")
            txt += f" (below {GM_GOOD:.0f} dB)"
        else:
            levels.append("poor")
            txt += f" (below {GM_MARGINAL:.0f} dB: close to oscillation)"
    reasons.append(f"{tag}: {txt}.")
    if s["conditional"]:
        levels.append("marginal")
        reasons.append(
            f"{tag}: conditionally stable - the phase passes ±180° at "
            f"{fmt_freq(s['f180_low_hz'])} while |T| is {_fmt_db(s['gm_low_db'])}: a gain "
            f"drop of that much (overload, warm-up, a weak valve) makes it oscillate.")
    if not s["coverage_ok"] and gm is not None:
        reasons.append(f"{tag}: |T| is still {end}, the {edge} of the sweep: a further "
                       "crossing may lie outside it.")
    return max(levels, key=_LEVELS.index), reasons


def margins(f, T, f_ref=F_REF, _swap=True, polarity_check=True):
    """Stability margins of a measured loop gain T(f) (complex, any order; NaN points are
    skipped). Returns a dict:
      f, T, mag_db, phase_deg   the valid points sorted by f, |T| in dB, ∠T unwrapped from
                                f_ref (arrays)
      f_ref, t_ref, t_ref_db, t_ref_deg   T at f_ref (interpolated; the nearest point when
                                f_ref is outside the sweep), its dB and wrapped phase
      polarity                  'negative', 'positive' or 'unknown' (|T(f_ref)| < 1)
      feedback_db               20·log|1 + T(f_ref)|
      hf, lf                    per side: fc_hz, pm_deg, f180_hz, gm_db, gm_low_db and
                                f180_low_hz (conditional stability: the gain drop that makes
                                it oscillate, and where), ms_db / f_ms_hz (that side's Ms),
                                unstable, conditional, coverage_ok, end_db / end_hz (|T| at the
                                sweep end), max_db, verdict, reasons, crossovers (f_hz,
                                phase_deg, rising, pm_deg, pm_unwrapped, fragile) and
                                phase_crossings (f_hz, level_deg, mag_db, cw, fragile);
                                unseen: the holes [(from, to)] where |T| may pass 1
      holes                     all wide parts without valid points (wide_gaps)
      ms, ms_db, f_ms_hz        max 1/|1+T| and where; mt, mt_db, f_mt_hz the same of |T/(1+T)|
      encirclements             clockwise encirclements of −1 over −∞ … +∞ (closed-loop poles
                                in the right half-plane when T itself is stable), None when it
                                cannot be told
      stable                    False when a side is unstable, True when encirclements == 0,
                                else None
      conditional               a side is conditionally stable
      crossovers, phase_crossings   all of them
      verdict                   'good', 'marginal', 'poor', 'unknown' or 'none' (no loop gain
                                above 1), with reasons (plain words) and warnings
      swapped                   for positive feedback: margins(f, −T), the loop after the
                                leads are swapped (else None)
    Values that do not exist are None. polarity_check=False (the divider foot, where the phase
    at f_ref can come from an Rk/Rfb error; review FL11-2): a positive polarity is reported
    but does not make the verdict 'poor' or ask to swap the leads."""
    holes = wide_gaps(f, T)
    f_raw, T_raw = np.asarray(f, float), np.asarray(T, complex)
    f, T = _clean(f, T)
    out = _empty_result(f_ref)
    out["holes"] = holes
    if len(f) < 2:
        out["reasons"] = ["Fewer than two valid points: no margins."]
        return out
    mag = _db(T)
    ph = unwrap_deg(np.degrees(np.angle(T)), f, f_ref, 180.0)
    lf = np.log10(f)
    out.update(f=f, T=T, mag_db=mag, phase_deg=ph)
    warnings = []

    # mid-band reference
    if f[0] <= f_ref <= f[-1]:
        m_ref = float(np.interp(math.log10(f_ref), lf, mag))
        p_ref = float(np.interp(math.log10(f_ref), lf, ph))
        f_used = f_ref
    else:
        i = int(np.argmin(np.abs(lf - math.log10(f_ref))))
        m_ref, p_ref, f_used = float(mag[i]), float(ph[i]), float(f[i])
        warnings.append(f"{fmt_freq(f_ref)} is outside the sweep: the nearest point "
                        f"({fmt_freq(f_used)}) is the mid-band reference.")
    t_ref = 10 ** (m_ref / 20) * complex(math.cos(math.radians(p_ref)),
                                         math.sin(math.radians(p_ref)))
    p_wrap = wrap_deg(p_ref)
    # a reference far above mid-band is near the crossover, where the phase of a right loop is
    # beyond −90° as well: 'swap the leads' was wrong there (review FL22-4)
    far = f_used > REF_MAX * f_ref * (1 + 1e-9)
    polarity = ("unknown" if m_ref < 0 or far else
                "positive" if abs(p_wrap) > 90 else "negative")
    out.update(f_ref=f_used, t_ref=t_ref, t_ref_db=m_ref, t_ref_deg=p_wrap,
               polarity=polarity, feedback_db=float(_db(1 + t_ref)))

    # crossovers |T| = 1 and phase crossings ±180° + k·360°
    dph = np.abs(np.diff(ph))
    fragile = dph > PHASE_STEP_MAX
    # a wide part without valid points where |T| may pass 1: no verdict from a line drawn across
    # it (R23-09)
    unseen = {"hf": [], "lf": []}
    for i, (a, b) in _near_one(f, mag, holes).items():
        fragile[i] = True
        for side, there in (("hf", b > f_ref), ("lf", a < f_ref)):
            if there:
                unseen[side].append((a, b))
    xs = []
    for i in _level_segments(mag, 0.0):
        t = -mag[i] / (mag[i + 1] - mag[i])
        p = float(ph[i] + t * (ph[i + 1] - ph[i]))
        side = "hf" if _crossing(f[i], mag[i], f[i + 1], mag[i + 1], 0.0) > f_ref else "lf"
        pm_u = 180.0 + p if side == "hf" else 180.0 - p
        xs.append(dict(f_hz=float(_crossing(f[i], mag[i], f[i + 1], mag[i + 1], 0.0)),
                       phase_deg=p,
                       rising=bool(mag[i + 1] > mag[i]), side=side, pm_deg=wrap_deg(pm_u),
                       pm_unwrapped=pm_u, fragile=bool(fragile[i])))
    pcs = []
    lo, hi = np.minimum(ph[:-1], ph[1:]), np.maximum(ph[:-1], ph[1:])
    has = np.floor((hi - 180.0) / 360.0) >= np.floor((lo - 180.0) / 360.0) + 1
    for i in np.nonzero(has)[0]:
        for level in _odd180(ph[i], ph[i + 1]):
            t = (level - ph[i]) / (ph[i + 1] - ph[i])
            fx = float(_crossing(f[i], ph[i], f[i + 1], ph[i + 1], level))
            pcs.append(dict(f_hz=fx, level_deg=level,
                            mag_db=float(mag[i] + t * (mag[i + 1] - mag[i])),
                            cw=1 if ph[i + 1] < ph[i] else -1,
                            side="hf" if fx > f_ref else "lf", fragile=bool(fragile[i])))
    out.update(crossovers=xs, phase_crossings=pcs)

    # sensitivity peaks
    with np.errstate(divide="ignore", invalid="ignore"):
        s_db = -_db(1 + T)
        t_db = mag + s_db
    out["ms_db"], out["f_ms_hz"] = peak_parabolic(f, s_db)
    out["mt_db"], out["f_mt_hz"] = peak_parabolic(f, t_db)
    out["ms"] = 10 ** (out["ms_db"] / 20)
    out["mt"] = 10 ** (out["mt_db"] / 20)

    hf = _side("hf", f, mag, s_db, xs, pcs, f_ref)
    lf_side = _side("lf", f, mag, s_db, xs, pcs, f_ref)
    out.update(hf=hf, lf=lf_side)
    for name, s in (("hf", hf), ("lf", lf_side)):
        s["verdict"], s["reasons"] = _side_verdict(name, s)
        s["unseen"] = unseen[name]
        if s["unseen"]:
            warnings += _judge_unseen(name, s)
            # the overall peaks may lie there too (review FL23-7)
            out.update(ms=None, ms_db=None, f_ms_hz=None, mt=None, mt_db=None, f_mt_hz=None)

    # encirclements: crossings left of −1, doubled by the mirror image; told only when the
    # sweep reaches |T| < −10 dB at both ends, the phase there is unwrapped safely
    near1 = np.maximum(mag[:-1], mag[1:]) > -6.0
    risky = fragile & near1
    if risky.any():
        for i in np.nonzero(risky)[0]:
            if any(a <= f[i] * (1 + 1e-9) and f[i + 1] <= b * (1 + 1e-9) for a, b in holes):
                continue                        # said below
            warnings.append(f"The phase changes by {dph[i]:.0f}° between {fmt_freq(f[i])} and "
                            f"{fmt_freq(f[i + 1])} where |T| is near 1: add points there "
                            "(the unwrapping is uncertain).")
    n_cw = sum(p["cw"] for p in pcs if p["mag_db"] > 0)
    # … and only when no hole hides a crossing: the line drawn across one gave "stable: yes"
    # beside the verdict 'unknown' (review R24-08)
    if (hf["coverage_ok"] and lf_side["coverage_ok"] and not risky.any()
            and not hf["unseen"] and not lf_side["unseen"]):
        out["encirclements"] = 2 * n_cw
        if n_cw < 0:
            warnings.append("The curve encircles −1 counter-clockwise: T itself has unstable "
                            "poles (an oscillating local loop?) or the data are inconsistent.")
    unstable = hf["unstable"] or lf_side["unstable"]
    out["stable"] = (False if unstable else
                     None if out["encirclements"] is None else out["encirclements"] == 0)
    out["conditional"] = hf["conditional"] or lf_side["conditional"]
    for s in (lf_side, hf):
        if not s["coverage_ok"]:
            tag = "HF" if s is hf else "LF"
            warnings.append(f"{tag}: |T| is {_fmt_db(s['end_db'])} at {fmt_freq(s['end_hz'])}, "
                            f"above {COVERAGE_DB:.0f} dB: a margin may lie outside the sweep.")

    # verdict
    reasons = []
    if float(np.max(mag)) < 0 and not (hf["unseen"] or lf_side["unseen"]):
        # inside the unit circle everywhere: it cannot encircle −1
        out.update(verdict="none", warnings=warnings, encirclements=0, stable=True,
                   reasons=["No feedback loop gain above 1 (|T| < 0 dB everywhere): check the "
                            "wiring, the feedback connection and that the amplifier is on."])
        for s in (hf, lf_side):
            s["verdict"], s["reasons"] = "none", []
        return out
    levels = []
    for name, s in (("hf", hf), ("lf", lf_side)):
        reasons += s["reasons"]
        if s["verdict"] != "none":
            levels.append(s["verdict"])
    verdict = max(levels, key=_LEVELS.index) if levels else "none"
    if polarity == "positive" and polarity_check:
        # the margins of this T mean nothing: say what to do, and what the swap will give
        verdict = "poor"
        reasons = [f"Positive feedback: T at {fmt_freq(f_used)} has a phase of {p_wrap:.0f}° "
                   f"with |T| = {_fmt_db(m_ref)}. Closed, the loop latches or oscillates: swap "
                   "the feedback leads (secondary or OPT primary) before closing it."]
        if _swap:
            sw = margins(f_raw, -T_raw, f_ref, _swap=False)     # with its holes (FL23-3)
            out["swapped"] = sw
            reasons.append(f"After the swap ({sw['verdict']}):")
            reasons += ["  " + r for r in sw["reasons"]]
    elif polarity == "unknown":
        warnings.append(
            f"|T| at {fmt_freq(f_used)} is below 1 ({_fmt_db(m_ref)}): the polarity and the "
            "amount of feedback cannot be told." if m_ref < 0 else
            f"The sweep starts at {fmt_freq(f_used)}, too close to the crossover to tell the "
            f"polarity and the amount of feedback: sweep from {fmt_freq(f_ref)} for these.")
    out.update(verdict=verdict, reasons=reasons, warnings=warnings)
    return out


def refine_points(f, T, n=3, gaps=False):
    """Extra frequencies (sorted, log-spaced, strictly inside the sweep) for the worker's
    bisection: n in each bracket of neighbouring valid points that holds a crossover
    (|T| = 1), a phase crossing (±180° + k·360°, where |T| > −20 dB) or a phase step too
    large to unwrap safely (where |T| > −20 dB). Brackets narrower than REFINE_MIN_RATIO are
    left alone, so repeated passes converge. gaps: two points also in each of the wide_gaps
    where |T| may pass 1, so that a lost point of a coarse sweep is measured again (FL23-8)."""
    holes = wide_gaps(f, T) if gaps else []
    f, T = _clean(f, T)
    if len(f) < 2 or n < 1:
        return np.array([])
    mag = _db(T)
    ph = np.degrees(np.unwrap(np.angle(T)))
    seg = set(int(i) for i in _level_segments(mag, 0.0))
    loud = np.maximum(mag[:-1], mag[1:]) > REFINE_DB
    for i in np.nonzero(loud)[0]:
        if _odd180(ph[i], ph[i + 1]) or abs(ph[i + 1] - ph[i]) > PHASE_STEP_MAX:
            seg.add(int(i))
    pts = []
    k = np.arange(1, n + 1) / (n + 1)
    for i in sorted(seg):
        if f[i + 1] / f[i] > REFINE_MIN_RATIO:
            pts.extend(f[i] * (f[i + 1] / f[i]) ** k)
    for i in _near_one(f, mag, holes):
        if i not in seg:
            pts.extend(f[i] * (f[i + 1] / f[i]) ** np.array([1 / 3, 2 / 3]))
    return np.unique(np.array(pts, float))


# --------------------------------------------------------------------------- #
# Plot helpers
# --------------------------------------------------------------------------- #
def compress(z):
    """Compressed Nyquist coordinates of complex z: radius ρ = log2(1 + |z|), angle kept.
    |z| = 1 stays on the unit circle and −1 stays at −1."""
    z = np.asarray(z, complex)
    with np.errstate(invalid="ignore"):
        return np.log2(1 + np.abs(z)) * np.exp(1j * np.angle(z))


def nyquist_compressed(T, ms=None, n=361):
    """Compressed Nyquist plot data: dict with x, y (T mapped by compress, NaN kept), unit
    (x, y of the unit circle, unchanged by the mapping), minus1 (−1.0, 0.0), ms_circle (x, y of
    the circle of radius 1/ms around −1, mapped; None without ms, ms linear, not dB) and
    rings ([(dB, radius)] for |T| circles to label the radial scale)."""
    z = compress(T)
    th = np.linspace(0, 2 * np.pi, n)
    out = dict(x=z.real, y=z.imag, unit=(np.cos(th), np.sin(th)), minus1=(-1.0, 0.0),
               ms_circle=None,
               rings=[(db, float(math.log2(1 + 10 ** (db / 20)))) for db in NYQUIST_RINGS_DB])
    if ms is not None and ms > 0 and math.isfinite(ms):
        c = compress(-1 + np.exp(1j * th) / ms)
        out["ms_circle"] = (c.real, c.imag)
    return out


def nichols(T, f=None, f_ref=F_REF):
    """(phase deg, |T| dB) for a Nichols chart, T in frequency order; the phase unwrapped
    from the point nearest f_ref when f is given (else from the first point). NaN kept."""
    T = np.asarray(T, complex)
    ph = unwrap_deg(np.degrees(np.angle(T)), f, f_ref, 180.0)
    with np.errstate(invalid="ignore"):
        mag = np.where(np.isfinite(T), _db(T), np.nan)
    return ph, mag


def nichols_contours(m_db=M_CONTOURS_DB, centres=(-180.0, 180.0), n=721,
                     max_db=NICHOLS_MAX_DB):
    """Closed-loop contours |T/(1+T)| = M for the Nichols chart: {M dB: [(phase deg, |T| dB)
    per centre]}. M > 0 dB are closed curves around (centre, 0 dB); 0 dB is open (|T| from
    −6 dB at the centre up to max_db)."""
    out = {}
    for mdb in m_db:
        m = 10 ** (mdb / 20)
        curves = []
        for c in centres:
            if abs(m - 1) < 1e-9:
                # |T| = |1 + T|: r = −1/(2 cos φ) for |φ − c| < 90°
                phi = c + np.linspace(-90, 90, n)[1:-1]
                r = -1 / (2 * np.cos(np.radians(phi)))
                ok = _db(r) <= max_db
                curves.append((phi[ok], _db(r[ok])))
                continue
            if m < 1:
                continue
            # real roots where cos²φ ≥ 1 − 1/M², cos φ < 0: |φ − c| ≤ span
            span = math.degrees(math.acos(math.sqrt(1 - 1 / m ** 2)))
            th = np.linspace(0, np.pi, n)
            phi = c - span * np.cos(th)
            cs = np.cos(np.radians(phi))
            d = np.sqrt(np.maximum(m * m * cs * cs + 1 - m * m, 0.0))
            r1 = (m * m * cs + m * d) / (1 - m * m)
            r2 = (m * m * cs - m * d) / (1 - m * m)
            ph_c = np.concatenate([phi, phi[::-1]])
            db_c = np.concatenate([_db(r1), _db(r2)[::-1]])
            curves.append((ph_c, db_c))
        out[mdb] = curves
    return out


# --------------------------------------------------------------------------- #
# Estimates from closed-loop data
# --------------------------------------------------------------------------- #
def margin_bounds_from_peak(peak_db):
    """Lower bounds of the margins from the closed-loop peak Mt (dB, the response
    normalised to its ideal 1/β, or to its mid-band value, which is more conservative):
    PM ≥ 2·arcsin(1/(2Mt)), GM ≥ 20·log(1 + 1/Mt). dict(mt, pm_min_deg, gm_min_db)."""
    mt = 10 ** (peak_db / 20)
    return dict(mt=mt, pm_min_deg=math.degrees(2 * math.asin(min(1.0, 1 / (2 * mt)))),
                gm_min_db=20 * math.log10(1 + 1 / mt))


def margin_bounds_from_ms(ms_db):
    """The same from the sensitivity peak Ms (dB): PM ≥ 2·arcsin(1/(2Ms)), GM ≥ Ms/(Ms − 1)
    (inf for Ms ≤ 1). dict(ms, pm_min_deg, gm_min_db)."""
    ms = 10 ** (ms_db / 20)
    gm = 20 * math.log10(ms / (ms - 1)) if ms > 1 else math.inf
    return dict(ms=ms, pm_min_deg=math.degrees(2 * math.asin(min(1.0, 1 / (2 * ms)))),
                gm_min_db=gm)


def closed_loop_peak(f, gain_db, f_ref=F_REF):
    """Peak of a closed-loop Bode relative to its value at f_ref (the Mt of the margin
    bounds): dict(peak_db, f_peak_hz, ref_db), the peak parabolic in dB against log f.
        end_db: the higher of the two sweep ends, re f_ref: a peak may lie beyond an end where the
    response has not fallen (review FL21-3). None without valid points or when f_ref is
    outside the sweep."""
    f = np.asarray(f, float)
    g = np.asarray(gain_db, float)
    ok = np.isfinite(f) & np.isfinite(g) & (f > 0)
    if ok.sum() < 2:
        return None
    order = np.argsort(f[ok])
    fs, gs = f[ok][order], g[ok][order]
    if not fs[0] <= f_ref <= fs[-1]:
        return None
    ref = float(np.interp(math.log10(f_ref), np.log10(fs), gs))
    pk, fpk = peak_parabolic(fs, gs)
    return dict(peak_db=pk - ref, f_peak_hz=fpk, ref_db=ref, f_lo=float(fs[0]),
                f_hi=float(fs[-1]), lo_db=float(gs[0]) - ref, hi_db=float(gs[-1]) - ref,
                end_db=float(max(gs[0], gs[-1])) - ref)


def loop_from_open_closed(H_ol, H_cl):
    """T = H_ol/H_cl − 1 from an open-loop sweep (the Rfb end grounded) and a closed-loop
    sweep of the same path (complex). Good near crossover, poor where |T| ≪ 1. NaN where
    H_cl is 0."""
    H_ol = np.asarray(H_ol, complex)
    H_cl = np.asarray(H_cl, complex)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(H_cl != 0, H_ol / H_cl - 1, np.nan + 0j)


# --------------------------------------------------------------------------- #
# What-if: feedback network, step network, load
# --------------------------------------------------------------------------- #
def z_fb(f, rfb, cfb=0.0):
    """Zfb = Rfb ∥ Cfb."""
    w = 2 * np.pi * np.asarray(f, float)
    return rfb / (1 + 1j * w * rfb * (cfb or 0.0))


def z_k(f, rk, rk2=None, ck=None):
    """Zk of a split cathode resistor: rk unbypassed plus rk2 ∥ ck (both optional)."""
    w = 2 * np.pi * np.asarray(f, float)
    z = np.full(w.shape, complex(rk))
    if rk2:
        z = z + (rk2 / (1 + 1j * w * rk2 * ck) if ck else rk2)
    return z


def beta(f, zk, rfb, cfb=0.0):
    """Feedback divider β = Zk/(Zk + Zfb); zk is Rk or a complex Zk (scalar or one per f)."""
    return zk / (zk + z_fb(f, rfb, cfb))


def whatif_feedback(f, T, rk, rfb, cfb, rfb_new=None, cfb_new=None):
    """T' = T·β'/β for a new Rfb and / or Cfb (None: unchanged); rk may be a complex Zk."""
    b0 = beta(f, rk, rfb, cfb)
    b1 = beta(f, rk, rfb if rfb_new is None else rfb_new, cfb if cfb_new is None else cfb_new)
    return np.asarray(T, complex) * b1 / b0


def lead_info(rk, rfb, cfb):
    """The lead of Cfb across Rfb: dict(beta0, fz_hz, fp_hz, f_max_hz, max_lead_deg) with
    fz = 1/(2π·Rfb·Cfb), fp = fz/β₀, the largest lead arcsin((1−β₀)/(1+β₀)) at √(fz·fp)."""
    b0 = rk / (rk + rfb)
    out = dict(beta0=b0, max_lead_deg=math.degrees(math.asin((1 - b0) / (1 + b0))),
               fz_hz=None, fp_hz=None, f_max_hz=None)
    if cfb:
        fz = 1 / (2 * math.pi * rfb * cfb)
        out.update(fz_hz=fz, fp_hz=fz / b0, f_max_hz=fz / math.sqrt(b0))
    return out


def cfb_start(rfb, fc_hf):
    """Starting value of Cfb: its zero at the HF crossover, 1/(2π·Rfb·fc)."""
    return 1 / (2 * math.pi * rfb * fc_hf)


def step_n(f, r, rs, cs, c_node=0.0):
    """Plate step (lag-lead) network Rs + Cs to ground on a node of resistance R (and
    capacitance c_node, the next stage's Miller C; 0 gives the textbook
    N = (1 + jωRsCs)/(1 + jω(R+Rs)Cs)): N = Y0/(Y0 + Ys), Y0 = 1/R + jωC_node,
    Ys = 1/(Rs + 1/(jωCs)). Without c_node it is good up to about a third of the node's own
    pole 1/(2πR·C_node)."""
    jw = 2j * np.pi * np.asarray(f, float)
    y0 = 1 / r + jw * c_node
    return y0 / (y0 + jw * cs / (1 + jw * rs * cs))


def _n(f, r, net, c_node):
    return 1.0 if net is None else step_n(f, r, *net, c_node=c_node)


def whatif_step(f, T, r, old, new, c_node=0.0):
    """T' = T·N'/N for a step network changed from old to new ((Rs, Cs) or None = none) on a
    node of resistance r (≈ R_L ∥ r_p ∥ R_g) and capacitance c_node."""
    return np.asarray(T, complex) * _n(f, r, new, c_node) / _n(f, r, old, c_node)


def fit_step_node(f, T_without, T_with, rs, cs):
    """(R, C_node) of the step network's node from one trial with a known network (Rs, Cs):
    from N = T_with/T_without = Y0/(Y0 + Ys), Y0 = Ys·N/(1 − N) = 1/R + jωC; medians over
    the points where the network acts (|1 − N| ≥ STEP_FIT_MIN). None when it never acts."""
    f = np.asarray(f, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        N = np.asarray(T_with, complex) / np.asarray(T_without, complex)
        jw = 2j * np.pi * f
        y0 = jw * cs / (1 + jw * rs * cs) * N / (1 - N)
    ok = np.isfinite(y0) & (np.abs(1 - N) >= STEP_FIT_MIN)
    if not ok.any():
        return None
    g = float(np.median(y0[ok].real))
    return (1 / g if g > 0 else None), float(np.median(y0[ok].imag / (2 * np.pi * f[ok])))


def fit_step_r(f, T_without, T_with, rs, cs):
    """The node resistance R alone (fit_step_node); None when the network never acts."""
    fit = fit_step_node(f, T_without, T_with, rs, cs)
    return None if fit is None else fit[0]


def speaker_curve(points):
    """(f, |Z|, phase deg) arrays from impedance_tab.load_speaker's list of (f, complex Z)."""
    f = np.array([p[0] for p in points], float)
    z = np.array([p[1] for p in points], complex)
    return f, np.abs(z), np.degrees(np.unwrap(np.angle(z)))


def speaker_z(f, curve):
    """Speaker impedance at f from a curve (f, |Z|, phase deg): log |Z| and the phase linear
    in log f. Outside the curve the end phase is held and |Z| follows it as a constant-phase
    element, |Z| ∝ f^(φ/90°) (a voice coil above its curve rises, below the resonance it is
    resistive) - an extrapolation: the curve should reach the frequencies that matter."""
    fs, mag, ph = (np.asarray(c, float) for c in curve)
    order = np.argsort(fs)
    fs, mag, ph = fs[order], mag[order], ph[order]
    f = np.asarray(f, float)
    x, xs = np.log10(f), np.log10(fs)
    lm = np.interp(x, xs, np.log10(mag))
    p = np.interp(x, xs, ph)
    for end, sel in ((0, x < xs[0]), (-1, x > xs[-1])):
        k = min(max(ph[end] / 90.0, -1.0), 1.0)
        lm = np.where(sel, math.log10(mag[end]) + k * (x - xs[end]), lm)
    return 10 ** lm * np.exp(1j * np.radians(p))


def load_z(f, r=None, c=None, zobel=None, speaker=None):
    """Impedance (complex, one per f) of a load made of parallel parts: a resistor r, a
    capacitor c, a Zobel (Rz, Cz) = Rz + 1/(jωCz) and a speaker curve (f, |Z|, phase deg).
    All None: open (OPEN = inf)."""
    w = 2 * np.pi * np.asarray(f, float)
    y = np.zeros(w.shape, complex)
    if r:
        y = y + 1 / r
    if c:
        y = y + 1j * w * c
    if zobel:
        rz, cz = zobel
        y = y + 1 / (rz + 1 / (1j * w * cz))
    if speaker is not None:
        y = y + 1 / speaker_z(f, speaker)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(y == 0, complex(OPEN, 0), 1 / y)


def _fmt_c(c):
    return f"{c * 1e6:.3g} µF" if c >= 1e-8 else f"{c * 1e9:.3g} nF" if c >= 1e-9 else \
        f"{c * 1e12:.3g} pF"


@dataclass(frozen=True, eq=False)
class Load:
    """A load for the what-if: parallel parts as load_z (all None = open)."""
    r: float = None             # Ω
    c: float = None             # F across the load
    zobel: tuple = None         # (Rz Ω, Cz F) across the load
    speaker: tuple = None       # (f, |Z|, phase deg) arrays
    name: str = ""

    def z(self, f):
        return load_z(f, self.r, self.c, self.zobel, self.speaker)

    @property
    def label(self):
        if self.name:
            return self.name
        parts = []
        if self.r:
            parts.append(f"{self.r:g} Ω")
        if self.speaker is not None:
            parts.append("speaker")
        if self.c:
            parts.append(_fmt_c(self.c) + ("" if parts else " alone"))
        if self.zobel:
            parts.append(f"Zobel {self.zobel[0]:g} Ω + {_fmt_c(self.zobel[1])}")
        return " ∥ ".join(parts) if parts else "open"


def _load_factor(zs, z):
    """ZL/(ZL + Zs) = 1/(1 + Zs/ZL), 1 for an open load."""
    z = np.asarray(z, complex)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1 / (1 + np.where(np.isinf(z), 0, zs / z))


def zs_from_two_loads(T_open, T_load, z_load):
    """Open-loop source impedance at the secondary, Zs = ZL·(T_open/T_load − 1), from runs
    with the load open and with ZL (a resistor, or any complex load, one per f)."""
    return np.asarray(z_load) * (np.asarray(T_open, complex) / np.asarray(T_load, complex) - 1)


def zs_from_loads(T_a, z_a, T_b, z_b):
    """(Zs, T_open) from runs at any two different loads (OPEN allowed), without opening the
    load: T_x = T_open/(1 + Zs/Z_x)."""
    T_a = np.asarray(T_a, complex)
    T_b = np.asarray(T_b, complex)
    ya = np.where(np.isinf(np.asarray(z_a, complex)), 0, 1 / np.where(np.isinf(z_a), 1, z_a))
    yb = np.where(np.isinf(np.asarray(z_b, complex)), 0, 1 / np.where(np.isinf(z_b), 1, z_b))
    zs = (T_b - T_a) / (T_a * ya - T_b * yb)
    return zs, T_a * (1 + zs * ya)


def zs_known(zs, z_a, z_b, loads):
    """Per frequency: whether zs, from runs at the loads z_a and z_b, tells T at each of the
    loads (impedances, one per f). Two runs that differ only by a capacitor are the same load
    at low frequencies: there zs is noise divided by noise (review FL21-2). T at a load Y,
    from the run at Yn, has the relative error of the two runs times
    |Y − Yn|/|Ya − Yb| · |1 + Zs·Yo|/|1 + Zs·Y| (Yo the other run's): at most ZS_REACH. At a
    run's own load T needs no Zs, whatever the difference. The last factor is largest where
    the load resonates with Zs, at the peak of T that matters most: zs is known there too
    when the runs themselves differ clearly (ZS_DIFF; review FL22-1)."""
    zs = np.asarray(zs, complex)

    def y(z):
        z = np.asarray(z, complex)
        return np.where(np.isinf(z), 0, 1 / np.where(np.isinf(z), 1, z))
    ya, yb = y(z_a), y(z_b)
    d = np.abs(ya - yb)
    with np.errstate(divide="ignore", invalid="ignore"):
        apart = np.abs((1 + zs * yb) / (1 + zs * ya) - 1) >= ZS_DIFF        # |Ta/Tb − 1|
    ok = np.ones(d.shape, bool)
    for z in loads:
        yl = y(z)
        near_a = np.abs(yl - ya) <= np.abs(yl - yb)
        yn, yo = np.where(near_a, ya, yb), np.where(near_a, yb, ya)
        ok &= (np.abs(yl - yn) * np.abs(1 + zs * yo)
               <= ZS_REACH * d * np.abs(1 + zs * yl) + 1e-12)
    return ok | apart


def zout_closed(zs, T_open):
    """Closed-loop output impedance Zs/(1 + T_open) (Blackman; with T measured unloaded)."""
    return np.asarray(zs, complex) / (1 + np.asarray(T_open, complex))


def t_for_load(T_open, zs, z_load):
    """T at load z_load (complex, one per f, OPEN allowed): T_open·ZL/(ZL + Zs)."""
    return np.asarray(T_open, complex) * _load_factor(zs, z_load)


def correct_loading(T, zs, z_load, zk, rfb, cfb=0.0, f=None):
    """The return ratio from T measured with the loop opened at the Rfb end, which reads
    high by (1 + Zs∥ZL/Zin), Zin = Zfb + Zk (needs f for Cfb)."""
    zfb = rfb if not cfb else z_fb(f, rfb, cfb)
    zp = np.asarray(zs, complex) * _load_factor(zs, z_load)       # Zs ∥ ZL
    with np.errstate(invalid="ignore"):                              # (NaN: Zs not known there)
        return np.asarray(T, complex) / (1 + zp / (zfb + zk))


def whatif(f, T, *, zs=None, z_from=OPEN, z_to=None, zk=None, rfb=None, cfb=0.0,
           rfb_new=None, cfb_new=None, step_r=None, step_from=None, step_to=None,
           step_c=0.0):
    """Combined what-if T' = T·[L(z_to)/L(z_from)]·(β'/β)·(N'/N), L(z) = z/(z + Zs).
    T was measured at load z_from (OPEN by default) with Rfb ∥ cfb and step network
    step_from; z_to None keeps the load (else needs zs), rfb_new / cfb_new None keep the
    network (else needs zk and rfb), step_r None keeps the step network (else step_from →
    step_to, (Rs, Cs) or None, on a node of step_r Ω and step_c F). Returns
    dict(T, fwd, beta, load, step): T' and the factors;
    fwd = load·step is the forward-gain change for closed_loop_ratio."""
    T = np.asarray(T, complex)
    one = np.ones(T.shape, complex)
    load = one
    if z_to is not None:
        if zs is None:
            raise ValueError("a load change needs Zs (two load runs)")
        with np.errstate(invalid="ignore"):                  # (NaN: Zs not known there)
            load = _load_factor(zs, z_to) / _load_factor(zs, z_from)
    b = one
    if rfb_new is not None or cfb_new is not None:
        if zk is None or rfb is None:
            raise ValueError("a feedback-network change needs Zk and Rfb")
        b = whatif_feedback(f, one, zk, rfb, cfb, rfb_new, cfb_new)
    n = one
    if step_r is not None:
        n = whatif_step(f, one, step_r, step_from, step_to, step_c)
    return dict(T=T * load * b * n, fwd=load * n, beta=b, load=load, step=n)


def closed_loop_ratio(T, T_new, fwd=1.0):
    """A_cl'/A_cl = fwd·(1 + T)/(1 + T'): multiply a measured closed-loop Bode (complex)
    by it. fwd = A'/A (whatif's 'fwd'): 1 when only Rfb / Cfb change."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return fwd * (1 + np.asarray(T, complex)) / (1 + np.asarray(T_new, complex))


def predict_square(y, period_s, f, ratio, metrics=True):
    """Predicted square-wave period from a measured folded one (step tab, any length m):
    harmonic k (at k/period_s) times the closed-loop ratio interpolated from (f, ratio),
    1 outside the sweep and at DC. dict(y, metrics) with step_analysis.square_metrics of the
    prediction (None when metrics is False or it is no square wave)."""
    y = np.asarray(y, float)
    m = len(y)
    spec = np.fft.rfft(y)
    fk = np.arange(len(spec)) / period_s
    r = interp_t(f, ratio, fk, outside=1.0)
    r[0] = 1.0
    r = np.where(np.isfinite(r), r, 1.0)
    y_new = np.fft.irfft(spec * r, m)
    met = None
    if metrics:
        import step_analysis
        met = step_analysis.square_metrics(y_new, period_s)
    return dict(y=y_new, metrics=met)


def loop_only_square(f, T, f0, m=4096, beta_rel=None, f_ref=F_REF):
    """Square-wave period with the closed loop T/(1+T) only ('loop only': no measured square
    wave), normalised to f_ref, times β₀/β (beta_rel = β/β₀, one per f, for a lead Cfb).
    Rising edge at step_analysis.EDGE_AT of the m samples, like a folded period; T → 0
    outside the sweep."""
    import step_analysis
    T = np.asarray(T, complex)
    h = T / (1 + T)
    if beta_rel is not None:
        h = h / np.asarray(beta_rel, complex)
    ref = interp_t(f, h, [f_ref])[0]
    if not np.isfinite(ref) or ref == 0:
        ref = 1.0

    def resp(fq):
        return interp_t(f, h, fq, outside=0.0) / ref
    return step_analysis.periodic_square(resp, f0, m * f0, m, t0=-step_analysis.EDGE_AT / f0)


# --------------------------------------------------------------------------- #
# Comparison and Cfb search
# --------------------------------------------------------------------------- #
def resonance_rise(f, T, T_new, f_from, f_gm=None):
    """(f, rise dB): how much a change raises |T| at the HF resonance - the highest-frequency
    peak of |T_new| above f_from, or, without a peak (a well damped OPT), at f_gm (the present
    phase crossing of the gain margin). None when neither exists. T and T_new on the same f;
    NaN points skipped."""
    f = np.asarray(f, float)
    T, T_new = np.asarray(T, complex), np.asarray(T_new, complex)
    ok = np.isfinite(f) & (f > 0) & np.isfinite(T) & np.isfinite(T_new)
    order = np.argsort(f[ok])
    f, m0, m1 = f[ok][order], _db(T[ok][order]), _db(T_new[ok][order])
    if len(f) < 3:
        return None
    pk = np.nonzero((m1[1:-1] >= m1[:-2]) & (m1[1:-1] > m1[2:]) & (f[1:-1] > f_from))[0] + 1
    if len(pk):
        i = int(pk[-1])
        return float(f[i]), float(m1[i] - m0[i])
    if f_gm is None or not f[0] <= f_gm <= f[-1]:
        return None
    x = math.log10(f_gm)
    return float(f_gm), float(np.interp(x, np.log10(f), m1) - np.interp(x, np.log10(f), m0))


def summary(m):
    """The compact numbers of a margins() result for a table row."""
    return dict(fc_hf_hz=m["hf"]["fc_hz"], pm_hf_deg=m["hf"]["pm_deg"],
                f180_hf_hz=m["hf"]["f180_hz"], gm_hf_db=m["hf"]["gm_db"],
                ms_hf_db=m["hf"]["ms_db"], fc_lf_hz=m["lf"]["fc_hz"],
                pm_lf_deg=m["lf"]["pm_deg"], gm_lf_db=m["lf"]["gm_db"],
                ms_lf_db=m["lf"]["ms_db"], ms_db=m["ms_db"], stable=m["stable"],
                conditional=m["conditional"], verdict=m["verdict"],
                covered_hf=m["hf"]["coverage_ok"], covered_lf=m["lf"]["coverage_ok"],
                unseen_hf=m["hf"]["unseen"], unseen_lf=m["lf"]["unseen"],
                end_hf_hz=m["hf"]["end_hz"], feedback_db=m["feedback_db"])


def _gm_warn(rise, g0, g1):
    return rise > RESONANCE_RISE_DB and (g0 is None or g1 is None or g1 < g0 - GM_DROP_DB)


def compare(f, T, T_new, f_ref=F_REF, polarity_check=True):
    """Margins before and after a what-if, with a warning when the change raises |T| at the
    HF resonance (its gain margin drops). dict(before, after, resonance (f, rise dB) or None,
    warnings). polarity_check as in margins()."""
    before = margins(f, T, f_ref, polarity_check=polarity_check)
    after = margins(f, T_new, f_ref, polarity_check=polarity_check)
    warns = []
    fc = before["hf"]["fc_hz"] or f_ref
    res = resonance_rise(f, T, T_new, fc, before["hf"]["f180_hz"])
    g0, g1 = before["hf"]["gm_db"], after["hf"]["gm_db"]
    if res and _gm_warn(res[1], g0, g1):
        gtxt = (f": the HF gain margin goes from {g0:.1f} to {g1:.1f} dB"
                if g0 is not None and g1 is not None else "")
        warns.append(f"The change raises |T| by {res[1]:.1f} dB at the {fmt_freq(res[0])} "
                     f"resonance{gtxt}.")
    return dict(before=before, after=after, resonance=res, warnings=warns)


def e12_values(lo=10e-12, hi=1e-9, zero=True):
    """E12 capacitor values from lo to hi (F), with 0 (no capacitor) first."""
    out = [0.0] if zero else []
    for d in range(int(math.floor(math.log10(lo))) - 1, int(math.ceil(math.log10(hi))) + 1):
        for v in E12:
            c = round(v * 10 ** d, 15)
            if lo * (1 - 1e-9) <= c <= hi * (1 + 1e-9):
                out.append(c)
    return out


def search_cfb(f, T_open, zs, rk, rfb, cfb_now, loads=None, values=None, f_ref=F_REF,
               pm_min=PM_GOOD):
    """Cfb across Rfb over a list of values (E12, 0 … 1 nF): the margins at every load and the
    worst case of each candidate. With zs (two load runs) T_open is T measured unloaded and
    loads a list of Load (or complex impedance arrays, or OPEN), the first one nominal; without
    zs T_open is the one measured T and the loads are only that one. rk may be a complex Zk.
    Where zs is NaN T is not known (review FL20-1). A value is judged only when |T| at every
    load has fallen to COVERAGE_DB at the highest known frequency (a large Cfb looks best in a
    sweep that ends before the gain margin it spoils; review FL23-2) and no hole lies where |T|
    may pass 1 on the HF side (known False, worst: None, otherwise).
    Proposed: the lowest worst-case Ms of the HF side (Cfb does not change the LF side) among
    the values with PM_HF ≥ pm_min and a stable loop at the nominal load. Returns dict(values, loads (labels), rows, current, proposed (F or
    None), proposed_row, reason, warnings); a row is dict(cfb, per_load [summary], known, worst
    (pm_hf_deg, gm_hf_db, ms_db, stable), resonance_rise_db, warnings)."""
    f = np.asarray(f, float)
    T_open = np.asarray(T_open, complex)
    if values is None:
        values = e12_values()
    zs_top = None                # Zs known only up to here, short of the sweep's top
    if zs is None:
        bases, labels = [T_open], ["as measured"]
    else:
        zs = np.broadcast_to(np.asarray(zs, complex), f.shape)
        rng = known_range(f, zs)
        if rng is not None and not rng[1] >= f.max():
            zs_top = rng[1]
        loads = loads if loads else [OPEN]
        bases, labels = [], []
        for ld in loads:
            if isinstance(ld, Load):
                z, lab = ld.z(f), ld.label
            elif np.isscalar(ld) and np.isinf(ld):
                z, lab = OPEN, "open"
            else:
                z, lab = np.asarray(ld, complex), "load"
            bases.append(t_for_load(T_open, zs, z))
            labels.append(lab)

    def row(c):
        per, trs = [], []
        for tb in bases:
            tn = whatif_feedback(f, tb, rk, rfb, cfb_now, cfb_new=c)
            per.append(summary(margins(f, tn, f_ref)))
            trs.append(tn)
        pms = [p["pm_hf_deg"] for p in per if p["pm_hf_deg"] is not None]
        gms = [p["gm_hf_db"] for p in per if p["gm_hf_db"] is not None]
        # Cfb acts on the HF side only: the HF side's Ms (an LF-side Ms would tie them all)
        mss = [p["ms_hf_db"] if p["ms_hf_db"] is not None else p["ms_db"] for p in per
               if p["ms_hf_db"] is not None or p["ms_db"] is not None]
        worst = dict(pm_hf_deg=min(pms) if pms else None, gm_hf_db=min(gms) if gms else None,
                     ms_db=max(mss) if mss else None,
                     stable=all(p["stable"] is not False for p in per))
        known = all(p["covered_hf"] and not p["unseen_hf"]
                    and (p["stable"] is not None or not p["covered_lf"] or p["unseen_lf"])
                    for p in per)
        if not known:
            worst.update(pm_hf_deg=None, gm_hf_db=None, ms_db=None)
        return dict(cfb=c, per_load=per, known=known, worst=worst, t_nominal=trs[0],
                    resonance_rise_db=None, warnings=[])

    current = row(cfb_now)
    rows = [row(c) for c in values]
    fc0 = current["per_load"][0]["fc_hf_hz"] or f_ref
    f180 = current["per_load"][0]["f180_hf_hz"]
    for r in rows:
        res = resonance_rise(f, current["t_nominal"], r["t_nominal"], fc0, f180)
        if res:
            r["resonance_rise_db"] = res[1]
            g0, g1 = current["per_load"][0]["gm_hf_db"], r["per_load"][0]["gm_hf_db"]
            if _gm_warn(res[1], g0, g1):
                gtxt = (f" from {g0:.1f} to {g1:.1f} dB" if g0 is not None and g1 is not None
                        else "")
                r["warnings"].append(f"{_fmt_c(r['cfb']) if r['cfb'] else 'No Cfb'} raises |T| "
                                     f"by {res[1]:.1f} dB at the {fmt_freq(res[0])} resonance: "
                                     f"the gain margin at {labels[0]} drops{gtxt}.")
    ok = [r for r in rows if r["known"] and r["per_load"][0]["pm_hf_deg"] is not None
          and r["per_load"][0]["pm_hf_deg"] >= pm_min and r["per_load"][0]["stable"] is not False
          and r["worst"]["ms_db"] is not None]
    out = dict(values=list(values), loads=labels, rows=rows, current=current, proposed=None,
               proposed_row=None, reason="", warnings=[])
    blind = sum(not r["known"] for r in rows)
    gap = next((h for r in rows for p in r["per_load"] for h in p["unseen_hf"]), None)
    if gap is not None:
        in_zs = zs is not None and not np.isfinite(zs[(f > gap[0]) & (f < gap[1])]).all()
        why = (f"Zs is not known between {fmt_freq(gap[0])} and {fmt_freq(gap[1])} (the loads "
               "of the two runs differ too little there, or points are missing): measure one run "
               "open and one at 8 Ω" if in_zs else
               f"The sweep has no valid points between {fmt_freq(gap[0])} and "
               f"{fmt_freq(gap[1])}, where |T| passes near 1: measure again")
    elif blind and zs_top is None:
        why = (f"|T| is still above {COVERAGE_DB:.0f} dB at the top of the sweep "
               f"({fmt_freq(rows[0]['per_load'][0]['end_hf_hz'] or f.max())}), so the gain "
               "margin may lie beyond it: sweep further up (Stop 2 MHz)")
    elif blind:
        top = (f"up to {fmt_freq(zs_top)} only" if math.isfinite(zs_top) else
               "nowhere in this sweep")
        why = (f"Zs is known {top}, and at some load |T| is still above {COVERAGE_DB:.0f} dB "
               "there: the margins lie outside that range. Measure both load runs with the "
               "same Start and Stop")
    if not ok:
        out["reason"] = (f"{why}." if blind else
                         f"No value keeps PM_HF ≥ {pm_min:.0f}° at the nominal load "
                         f"({labels[0]}).")
        return out
    # a loop that is unstable at some load has no meaningful Ms: stable ones first
    best = min(ok, key=lambda r: (not r["worst"]["stable"], r["worst"]["ms_db"], r["cfb"]))
    w = best["worst"]
    if blind and not w["stable"]:
        # a better value may be among those that could not be judged
        out["reason"] = (f"The values that could be judged are unstable at some load, and "
                         f"{blind} of the {len(rows)} could not be judged. {why}.")
        return out
    out.update(proposed=best["cfb"], proposed_row=best, warnings=list(best["warnings"]),
               reason=(f"{_fmt_c(best['cfb']) if best['cfb'] else 'No Cfb'}: the lowest "
                       f"worst-case HF Ms ({w['ms_db']:.1f} dB) over {len(labels)} load(s) with "
                       f"PM_HF ≥ {pm_min:.0f}° at {labels[0]}"
                       + ("" if w["stable"] else "; unstable at some load") + "."))
    if blind:
        out["warnings"].append(f"{blind} of the {len(rows)} values could not be judged. {why}.")
    return out


# --------------------------------------------------------------------------- #
# Simulated amplifier
# --------------------------------------------------------------------------- #
@dataclass
class LoopModel:
    """Nodal model of a valve amplifier's global loop (after the lead designer's model2.py):
    V1 a triode (gm, rp) with plate load rl1 ∥ cp and a step network (Rs, Cs) on its plate,
    cathode resistor rk and feedback Rfb ∥ Cfb from the secondary; the rest of the forward
    path (driver, phase splitter, output stage, OPT) is F(s): three LF high-pass poles, a
    driver pole, the OPT resonance and optional extra (fz, fp) zero / pole pairs, sign
    inverting, behind a Thevenin source Zs = r_out + jω·l_leak into the load (r_load ∥ c_load ∥
    Zobel; r_load None = open). feedback_db sets k for that much feedback at 1 kHz."""
    gm: float = 1.6e-3                 # S, V1 transconductance (µ = gm·rp = 100)
    rp: float = 62.5e3                 # Ω, V1 plate resistance
    rl1: float = 100e3                 # Ω, V1 plate load
    cp: float = 330e-12                # F, V1 plate node (the next stage's Miller C)
    step: tuple = (33e3, 150e-12)      # (Rs Ω, Cs F) plate step network, None = none
    rk: float = 220.0                  # Ω
    rfb: float = 4.7e3                 # Ω
    cfb: float = 0.0                   # F across Rfb
    r_load: float = 8.0                # Ω, None = open
    c_load: float = 0.0                # F across the load
    zobel: tuple = None                # (Rz, Cz) across the load
    k: float = 4.4007                  # forward scale of F: 20.0 dB of feedback by default
    feedback_db: float = None          # if set: k for this much feedback at 1 kHz (then None)
    lf_poles: tuple = (35.0, 2.2, 1.8)   # Hz: coupling capacitors, OPT primary inductance
    f_hf: float = 300e3                # Hz: driver / splitter pole
    f_res: float = 600e3               # Hz: OPT leakage / winding resonance …
    q_res: float = 0.9                 # … and its Q
    r_out: float = 1.5                 # Ω: open-loop source resistance at the secondary
    l_leak: float = 4e-6               # H: leakage inductance referred to the secondary
    extra: tuple = ()                  # ((fz, fp), …) extra zero / pole pairs in F
    positive: bool = False             # feedback leads swapped: positive feedback
    vy_clip: float = 15.0              # V pk: the output clips here (CH2)

    def __post_init__(self):
        if self.feedback_db is not None:
            # T is proportional to k: solve |1 + k·T1| = g for k
            t1 = complex(replace(self, k=1.0, feedback_db=None).T([F_REF])[0])
            g = 10 ** (self.feedback_db / 20)
            a, b = abs(t1) ** 2, t1.real
            self.k = (-b + math.sqrt(b * b - a * (1 - g * g))) / a
            self.feedback_db = None

    @classmethod
    def variant(cls, name, **kw):
        """A named variant (VARIANTS) with further changes."""
        p = dict(VARIANTS[name])
        p.update(kw)
        return cls(**p)

    def with_(self, **kw):
        return replace(self, **kw)

    def z_load(self, f):
        return load_z(f, self.r_load, self.c_load, self.zobel)

    def zs(self, f):
        """Open-loop Thevenin impedance at the secondary (what zs_from_two_loads finds)."""
        return self.r_out + 2j * np.pi * np.asarray(f, float) * self.l_leak

    def forward(self, f):
        """F(jω): V1 plate → secondary EMF."""
        s = 2j * np.pi * np.asarray(f, float)
        w = 2 * np.pi
        h = np.ones(s.shape, complex)
        for p in self.lf_poles:
            h = h * s / (s + w * p)
        h = h / (1 + s / (w * self.f_hf))
        w0 = w * self.f_res
        h = h * w0 ** 2 / (s * s + s * w0 / self.q_res + w0 * w0)
        for fz, fp in self.extra:
            h = h * (1 + s / (w * fz)) / (1 + s / (w * fp))
        return (1 if self.positive else -1) * self.k * h

    def _solve(self, f, closed, vg=0.0, vx=0.0, inject=False, i_out=0.0, loaded=True,
               vinj=0.0, vf=0.0):
        """Node voltages (plate, cathode, secondary), one row per f. vinj: a source in series
        between the secondary and Rfb (closed loop, + towards Rfb); vf: the foot of Rk driven
        instead of grounded."""
        f = np.atleast_1d(np.asarray(f, float))
        s = 2j * np.pi * f
        n = len(f)
        zfb = z_fb(f, self.rfb, self.cfb)
        zk = complex(self.rk)
        zl = self.z_load(f) if loaded else np.full(n, complex(OPEN))
        yl = np.where(np.isinf(zl), 0, 1 / np.where(np.isinf(zl), 1, zl))
        yp = 1 / self.rl1 + s * self.cp
        if self.step:
            rs, cs = self.step
            yp = yp + 1 / (rs + 1 / (s * cs))
        F = self.forward(f)
        zs = self.zs(f)
        A = np.zeros((n, 3, 3), complex)
        b = np.zeros((n, 3), complex)
        A[:, 0, 0] = yp + 1 / self.rp
        A[:, 0, 1] = -self.gm - 1 / self.rp
        b[:, 0] = -self.gm * vg
        A[:, 1, 0] = 1 / self.rp
        A[:, 1, 1] = -self.gm - 1 / self.rp - 1 / zk - 1 / zfb
        b[:, 1] = -self.gm * vg - vf / zk
        if closed:
            A[:, 1, 2] = 1 / zfb
            A[:, 2, 1] = -1 / zfb
            A[:, 2, 2] = 1 / zfb
            b[:, 1] -= vinj / zfb
            b[:, 2] -= vinj / zfb
        else:
            b[:, 1] -= vx / zfb
        A[:, 2, 2] += 1 / zs + yl
        if inject:
            b[:, 2] = F / zs                   # the controlled source replaced by F·1
        else:
            A[:, 2, 0] = -F / zs
        b[:, 2] += i_out
        return np.linalg.solve(A, b[..., None])[..., 0]

    def T(self, f):
        """The true return ratio of the loop (Blackman, with respect to F): closed loop
        = A/(1 + T)."""
        return -self._solve(f, True, inject=True)[:, 0]

    def measured_t(self, f):
        """What the open-at-Rfb-end wiring measures: −Vy/Vx with X driven (Rfb no longer loads
        the secondary: T·(1 + Zs∥ZL/Zin))."""
        return -self._solve(f, False, vx=1.0)[:, 2]

    def series_xy(self, f):
        """Series injection (1 V between the secondary and Rfb, loop closed): (Vx at the Rfb
        end, Vy at the secondary)."""
        vy = self._solve(f, True, vinj=1.0)[:, 2]
        return vy + 1.0, vy

    def series_t(self, f):
        """What the series-injection wiring measures: −Vy/Vx."""
        vx, vy = self.series_xy(f)
        return -vy / vx

    def foot_h(self, f):
        """The divider-foot wiring (loop closed): secondary / foot, H = CH2/CH1."""
        return self._solve(f, True, vf=1.0)[:, 2]

    def closed_loop(self, f):
        """Closed-loop gain Vout/Vgrid (complex)."""
        return self._solve(f, True, vg=1.0)[:, 2]

    def zout(self, f):
        """Closed-loop output impedance at the secondary (the load removed)."""
        return self._solve(f, True, i_out=1.0, loaded=False)[:, 2]

    def clips(self, f, vx_pk):
        """Whether the output (CH2) clips with X driven at vx_pk."""
        return bool(abs(self.measured_t([f])[0]) * vx_pk > self.vy_clip)

    def vy(self, f, vx_pk, t, phase=0.0):
        """CH2 waveform for X = vx_pk·cos(2πft + phase) with the loop open, hard-clipped at
        ±vy_clip (the level-dependent part of the simulator)."""
        h = -complex(self.measured_t([f])[0])
        w = 2 * np.pi * f * np.asarray(t, float) + phase
        y = vx_pk * abs(h) * np.cos(w + np.angle(h))
        return np.clip(y, -self.vy_clip, self.vy_clip)


# Named variants (LoopModel.variant), margins with T over 1 Hz … 2 MHz:
#   default      20 dB feedback, 8 Ω: HF fc 83 kHz, PM 68°, GM 10.8 dB at 232 kHz; LF fc 4.6 Hz,
#                PM 51°, GM 12.8 dB at 1.9 Hz; Ms 4.7 dB - good
#   marginal     24 dB feedback: HF PM 42°, GM 6.4 dB; LF PM 32°, GM 8.4 dB
#   unstable     8 Ω ∥ 1 µF: HF PM −17°, GM −1.7 dB (oscillates near 81 kHz)
#   open         no load: HF PM 73°, GM 12.8 dB
#   positive     the feedback leads swapped
#   conditional  a dominant plate pole, four lag shelves 1 → 2.5 kHz and 36 dB of feedback:
#                HF PM 41° at 6.5 kHz, GM 34.8 dB, conditionally stable (a gain drop of
#                20.5 dB makes it oscillate near 2 kHz); mid-band is below the shelves, so
#                analyse it with f_ref = 100 Hz, and sweep it from 1 mHz (one LF pole at 2 Hz)
#   model2       the lead designer's model2.py (HF PM 118°, GM 6.4 dB; LF crossover 0.46 Hz)
VARIANTS = {
    "default": {},
    "marginal": dict(feedback_db=24.0),
    "unstable": dict(c_load=1e-6),
    "open": dict(r_load=None),
    "positive": dict(positive=True),
    "conditional": dict(lf_poles=(2.0,), extra=((2500.0, 1000.0),) * 4, k=279.066,
                        cp=10e-9, step=None),
    "model2": dict(cp=30e-12, step=(4.7e3, 1e-9), lf_poles=(4.0, 0.25, 0.15), f_res=400e3,
                   k=5.0),
}
