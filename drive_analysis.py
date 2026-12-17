"""
Output stage under drive: the analysis of the two cathode currents of a push-pull output
stage while the amplifier is driven with a sine (Bias & balance, "Output stage under drive").

CH1 and CH2 sit across a sense resistor (1–10 Ω, unbypassed) in each output tube's cathode,
DC coupled. Per drive step the record is folded onto one period of the drive (the generator and
the scope share a clock, so the fold is coherent) and from the two current cycles come:

  mean currents and their shift from idle   the DC the tubes draw under drive (class AB: it
                                            rises; a fall points to grid current / bias shift)
  DC difference Ī_A − Ī_B                   the DC flux imbalance in the output transformer
  AC balance |I_B1| / |I_A1| − 1            the tubes' share of the drive (gm match)
  phase error 180° − |∠(I_B1 / I_A1)|       the phase splitter / grid drive
  H2, H3 of i_d = i_A − i_B                 the difference current is what the transformer
                                            passes on: its H2 is the mismatch that reaches the
                                            load, so the AC-balance trim goes for minimum H2
                                            under drive (not for equal idle currents)
  conduction angle per tube                 360° × the part of the period the tube conducts
                                            (above 2 % of its idle current, at least 0.5 mA);
                                            the stage is in class A while both are at 360°
  power from the currents                   P = ((n/2)·I_d1,rms)²·R_L with n = Np/Ns; it reads
                                            a little high by the screen current

SimPushPull is a two-tube model (3/2-power law, fixed bias) used by Simulate and the tests.
"""

import math

import numpy as np

FOLD_BINS = 360            # one period folded into this many bins (a coherent record has
                           # tens of thousands of distinct sample phases)
CUT_FRACTION = 0.02        # a tube conducts above 2 % of its idle current …
CUT_MIN_A = 0.5e-3         # … and above 0.5 mA
CLASS_A_DEG = 358.0        # both tubes at least this: conducting the whole period (class A)
IMBALANCE_OK = 0.05        # |AC balance| within 5 % at the top step: matched …
IMBALANCE_WARN = 0.10      # … above 10 %: a weak or mismatched tube
PHASE_WARN_DEG = 5.0       # phase error above 5°: phase splitter / grid drive
H2_WARN_PCT = 2.0          # H2 of the difference current above 2 %: trim the AC balance
DC_DIFF_WARN = 0.10        # DC difference above 10 % of the mean idle current
SHIFT_WARN = 0.15          # mean current changing more than 15 % from idle
IN_PHASE_DEG = 90.0        # the two AC currents within 90° of each other: not push-pull


def coherent_freq(f, fs, n):
    """The frequency nearest f with an odd number of periods in an n-sample record at fs:
    the record then holds whole periods and (n a power of two) every sample falls on a
    different phase of the period, so the fold has no empty bins."""
    k = max(1, int(round(f * n / fs)))
    if k % 2 == 0:
        k += 1 if f * n / fs >= k else -1
    return k * fs / n


def fold(x, fs, f, m=FOLD_BINS):
    """One period of x (m bins), averaged over every period of the record."""
    x = np.asarray(x, float)
    u = (np.arange(len(x)) * (f / fs)) % 1.0
    b = np.floor(u * m + 1e-6).astype(np.int64) % m
    s = np.bincount(b, weights=x, minlength=m)
    c = np.bincount(b, minlength=m)
    with np.errstate(invalid="ignore", divide="ignore"):
        y = s / c
    if np.any(c == 0):
        ok = c > 0
        y = np.interp(np.arange(m), np.where(ok)[0], y[ok], period=m)
    return y


def harmonics(cycle, k_max=5):
    """Phasors (peak amplitude, cosine reference) of harmonics 1 … k_max of one period."""
    m = len(cycle)
    s = np.fft.rfft(np.asarray(cycle, float))
    return [2 * s[k] / m if k < len(s) else 0j for k in range(1, k_max + 1)]


def conduction_deg(cycle, idle):
    """Conduction angle of one tube's current cycle: 360° × the part of the period above
    the cut-off level (2 % of the idle current, at least 0.5 mA)."""
    cut = max(CUT_FRACTION * abs(idle), CUT_MIN_A)
    return float(360.0 * np.mean(np.asarray(cycle) > cut))


def idle_reading(va, vb, ra, rb):
    """Idle (no drive) mean currents from the two sense-resistor voltages."""
    return dict(v_a=float(np.mean(va)), v_b=float(np.mean(vb)),
                i_a=float(np.mean(va)) / ra, i_b=float(np.mean(vb)) / rb)


def align(ca, cb):
    """Both cycles turned (by whole bins) so the difference current's fundamental is a
    sine starting at 0°: tube A's peak near 90°, B's near 270°, the same for every step
    (each record starts at an arbitrary phase of the drive)."""
    d1 = harmonics(np.asarray(ca) - np.asarray(cb), 1)[0]
    if abs(d1) == 0:
        return np.asarray(ca), np.asarray(cb)
    m = len(ca)
    k = int(round((np.angle(d1) + np.pi / 2) / (2 * np.pi) * m)) % m
    return np.roll(ca, k), np.roll(cb, k)


def step_metrics(va, vb, fs, f, ra, rb, idle, turns=None, load=None):
    """Everything for one drive step. va, vb: sense-resistor voltages (V, probe factor
    applied); ra, rb: the sense resistors (Ω); idle: idle_reading(); turns: Np/Ns of the
    output transformer (None: no power from the currents); load: R_L (Ω)."""
    ca, cb = align(fold(va, fs, f) / ra, fold(vb, fs, f) / rb)
    ha, hb = harmonics(ca, 3), harmonics(cb, 3)
    d = ca - cb
    hd = harmonics(d, 3)
    ia0, ib0 = idle["i_a"], idle["i_b"]
    mean_a, mean_b = float(np.mean(ca)), float(np.mean(cb))
    a1, b1 = ha[0], hb[0]
    if abs(a1) > 0 and abs(b1) > 0:
        ratio = b1 / a1
        bal = abs(ratio) - 1.0
        rel = math.degrees(abs(np.angle(ratio)))          # 0 … 180°
        phase_err = 180.0 - rel
    else:
        bal = phase_err = rel = float("nan")
    d1 = abs(hd[0])
    h2 = 100 * abs(hd[1]) / d1 if d1 > 0 else float("nan")
    h3 = 100 * abs(hd[2]) / d1 if d1 > 0 else float("nan")
    p_ct = None
    if turns and load:
        p_ct = ((turns / 2) * d1 / math.sqrt(2)) ** 2 * load
    idle_mean = 0.5 * (ia0 + ib0)
    return dict(
        f=f, cycle_a=ca, cycle_b=cb,
        mean_a=mean_a, mean_b=mean_b,
        shift_a=mean_a - ia0, shift_b=mean_b - ib0,
        shift_a_pct=100 * (mean_a - ia0) / ia0 if ia0 else float("nan"),
        shift_b_pct=100 * (mean_b - ib0) / ib0 if ib0 else float("nan"),
        dc_diff=mean_a - mean_b,
        dc_diff_pct=100 * (mean_a - mean_b) / idle_mean if idle_mean else float("nan"),
        ac_a=abs(a1), ac_b=abs(b1), ac_balance_pct=100 * bal,
        phase_err_deg=phase_err, rel_phase_deg=rel,
        d1=d1, h2_pct=h2, h3_pct=h3,
        cond_a=conduction_deg(ca, ia0), cond_b=conduction_deg(cb, ib0),
        peak_a=float(np.max(ca)), peak_b=float(np.max(cb)),
        p_ct=p_ct)


def in_phase(m):
    """True when the two AC currents are (nearly) in phase: not a push-pull pair - one
    shared cathode resistor read twice, or a probe on the wrong tube or node."""
    rel = m.get("rel_phase_deg")
    return rel is not None and math.isfinite(rel) and rel < IN_PHASE_DEG


def power_gain(gain, vgen_pk, load):
    """Output power from the small-signal gain (V out / V in) and the drive: the linear
    prediction, too high once the stage compresses or clips."""
    if gain and vgen_pk is not None and load:
        return (gain * vgen_pk) ** 2 / (2 * load)
    return None


def power(m, gain=None, vgen_pk=None, load=None):
    """(shown, limit) power of a step. Shown: from the difference current and the turns
    ratio when known (measured, it follows compression), else from the gain. Limit: the
    larger of the two, so Max. output power is never judged on the lower estimate.
    (None, None) if neither is known."""
    pg = power_gain(gain, vgen_pk, load)
    pc = m.get("p_ct")
    est = [p for p in (pg, pc) if p is not None]
    if not est:
        return None, None
    return (pc if pc is not None else pg), max(est)


def class_a_limit(points):
    """Power up to which both tubes conduct the whole period: interpolated (in log power)
    between the last step at ≥ CLASS_A_DEG and the first below it. Returns (W, kind):
    kind "limit" (crossed), "above" (class A at every step: ≥ the top power), "below" (not
    in class A even at the lowest step) or None (no steps)."""
    pts = [p for p in points if p.get("power") and p["power"] > 0]
    if not pts:
        return None, None
    pts.sort(key=lambda p: p["power"])
    ang = [min(p["cond_a"], p["cond_b"]) for p in pts]
    if ang[0] < CLASS_A_DEG:
        return pts[0]["power"], "below"
    for i in range(1, len(pts)):
        if ang[i] < CLASS_A_DEG:
            p0, p1 = math.log(pts[i - 1]["power"]), math.log(pts[i]["power"])
            a0, a1 = ang[i - 1], ang[i]
            t = (a0 - CLASS_A_DEG) / (a0 - a1) if a0 != a1 else 0.0
            return math.exp(p0 + t * (p1 - p0)), "limit"
    return pts[-1]["power"], "above"


def fmt_w(p):
    if p is None or not math.isfinite(p):
        return "–"
    if p >= 10:
        return f"{p:.0f} W"
    if p >= 1:
        return f"{p:.1f} W"
    if p >= 0.01:
        return f"{p * 1e3:.0f} mW"
    return f"{p * 1e3:.1f} mW"


def fmt_ma(i):
    return "–" if i is None or not math.isfinite(i) else f"{i * 1e3:.1f} mA"


def less_ac(bal):
    """How much less AC current the weaker tube gives, as a fraction of the stronger one's:
    1 − min(|A1|, |B1|) / max(|A1|, |B1|) from the AC balance bal = |B1| / |A1| − 1. The same
    mismatch reads the same whichever channel holds the weaker tube (review OS11-4)."""
    if not math.isfinite(bal):
        return float("nan")
    return -bal if bal < 0 else bal / (1 + bal)


def verdict(points, idle, names=("A (CH1)", "B (CH2)")):
    """Plain-language findings from the steps (sorted by power). Returns a list of
    (level, text) with level "ok", "warn" or "info"."""
    out = []
    pts = sorted([p for p in points if p.get("power")], key=lambda p: p["power"])
    if not pts:
        return out
    top = pts[-1]
    pw = fmt_w(top["power"])
    bal = top["ac_balance_pct"] / 100
    weak = names[1] if bal < 0 else names[0]
    short = less_ac(bal)
    if math.isfinite(short) and short > IMBALANCE_WARN:
        out.append(("warn", f"Tube {weak} gives {short * 100:.0f} % less AC current at "
                            f"{pw}: a weak or mismatched tube (or an unequal drive)."))
    elif math.isfinite(short) and short > IMBALANCE_OK:
        out.append(("info", f"Tube {weak} gives {short * 100:.1f} % less AC current at "
                            f"{pw}: fair; a better-matched pair would be within "
                            f"{IMBALANCE_OK * 100:.0f} %."))
    elif math.isfinite(short):
        out.append(("ok", f"AC currents match within {short * 100:.1f} % at {pw}."))
    ph = top["phase_err_deg"]
    if math.isfinite(ph) and abs(ph) > PHASE_WARN_DEG:
        out.append(("warn", f"Phase error {ph:.1f}° at {pw}: the drive of the two grids is "
                            f"not in antiphase (phase splitter, coupling capacitors)."))
    # H2 of the difference current: at the middle step (in class A or near it the cleanest
    # measure of mismatch; at the top clipping adds its own)
    mid = pts[len(pts) // 2]
    h2 = mid["h2_pct"]
    if math.isfinite(h2):
        if h2 > H2_WARN_PCT:
            out.append(("warn", f"H2 of the difference current {h2:.1f} % at "
                                f"{fmt_w(mid['power'])}: trim the AC balance for minimum H2 "
                                f"under drive (Live trim)."))
        else:
            out.append(("ok", f"H2 of the difference current {h2:.2f} % at "
                              f"{fmt_w(mid['power'])}."))
    idle_mean = 0.5 * (idle["i_a"] + idle["i_b"])
    dd = top["dc_diff"]
    if idle_mean > 0 and abs(dd) > DC_DIFF_WARN * idle_mean:
        out.append(("warn", f"DC difference {fmt_ma(dd)} at {pw} (idle "
                            f"{fmt_ma(idle['i_a'] - idle['i_b'])}): the output transformer "
                            f"carries a DC flux offset under drive."))
    for tube, key, i0 in ((names[0], "shift_a", idle["i_a"]),
                          (names[1], "shift_b", idle["i_b"])):
        s = top[key]
        if i0 > 0 and s < -SHIFT_WARN * i0:
            out.append(("warn", f"Tube {tube}: mean current falls {abs(s) / i0 * 100:.0f} % at "
                                f"{pw}: grid current charging the coupling capacitor, or the "
                                f"bias supply moving under drive."))
    rise = [top[k] / i0 for k, i0 in (("shift_a", idle["i_a"]), ("shift_b", idle["i_b"]))
            if i0 > 0]
    if rise and min(rise) > SHIFT_WARN:
        out.append(("info", f"Mean currents rise {min(rise) * 100:.0f}–{max(rise) * 100:.0f} % "
                            f"at {pw}: normal for class AB."))
    lim, kind = class_a_limit(pts)
    if kind == "limit":
        out.append(("info", f"Class A up to about {fmt_w(lim)}; above it a tube cuts off "
                            f"(conduction {min(top['cond_a'], top['cond_b']):.0f}° at {pw})."))
    elif kind == "above":
        out.append(("info", f"Class A at every step (up to {fmt_w(lim)})."))
    elif kind == "below":
        out.append(("info", f"Not in class A even at the lowest step ({fmt_w(lim)}): "
                            f"class AB / B bias."))
    return out


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class PushPullModel:
    """Two output tubes in push-pull on fixed bias, i = K·max(0, u)^1.5 with u the effective
    grid voltage: u_A = g0_A + v·sin(ωt), u_B = g0_B − v·sin(ωt + φ). Tube B can have a
    lower K with the same idle current (gm mismatch hidden at idle), the grid drive can
    clip (driver), and bias_shift lowers both g0 by bias_shift · v² (grid current charging
    the coupling capacitors). Secondary current (n/2)·(i_A − i_B) into R_L."""

    def __init__(self, idle=(0.035, 0.035), g0=10.0, k_ratio_b=1.0, phase_deg=0.0,
                 grid_gain=30.0, v_clip=28.0, bias_shift=0.0, turns=25.0, load=8.0):
        self.idle = idle
        self.k_a = idle[0] / g0 ** 1.5
        self.k_b = self.k_a * k_ratio_b
        self.g0_a = g0
        self.g0_b = (idle[1] / self.k_b) ** (2 / 3)
        self.phase = math.radians(phase_deg)
        self.grid_gain = grid_gain
        self.v_clip = v_clip
        self.bias_shift = bias_shift
        self.turns = turns
        self.load = load

    def grid_swing(self, vgen_pk):
        v = self.grid_gain * vgen_pk
        return self.v_clip * math.tanh(v / self.v_clip) if self.v_clip else v

    def currents(self, vgen_pk, f, t):
        v = self.grid_swing(vgen_pk)
        sh = self.bias_shift * v * v
        w = 2 * np.pi * f * np.asarray(t, float)
        ua = self.g0_a - sh + v * np.sin(w)
        ub = self.g0_b - sh - v * np.sin(w + self.phase)
        return (self.k_a * np.maximum(ua, 0.0) ** 1.5, self.k_b * np.maximum(ub, 0.0) ** 1.5)

    def gm(self):
        """Mean small-signal transconductance of the two tubes (A/V)."""
        return 0.75 * (self.k_a * self.g0_a ** 0.5 + self.k_b * self.g0_b ** 0.5)

    def gain(self):
        """Small-signal voltage gain V out / V in: V_out = (n/2)·(i_A − i_B)·R_L."""
        return self.turns * self.gm() * self.grid_gain * self.load

    def conduction_b(self, vgen_pk, cut=0.0):
        """Exact conduction angle of tube B (degrees) for a cut-off current `cut`."""
        v = self.grid_swing(vgen_pk)
        g = self.g0_b - self.bias_shift * v * v - (cut / self.k_b) ** (2 / 3)
        if v <= g:
            return 360.0
        if g <= -v:
            return 0.0
        return 180.0 + 360.0 * math.asin(g / v) / math.pi
