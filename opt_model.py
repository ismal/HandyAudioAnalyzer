"""Output transformer model (Bias & balance tab, mode "Output transformer model").

The impedance of the secondary is measured with the primary open (amplifier off): generator →
series resistor → secondary, CH1 on the generator side, CH2 on the secondary. Referred to the
secondary, a transformer with its primary open is

    Z = Rw + jω·Ll + (jω·Lm ∥ Rc ∥ 1 / jω·C)

    Rw  the winding resistance (the secondary's plus the primary's / n²)
    Ll  the leakage inductance
    Lm  the magnetising (primary) inductance
    Rc  the core loss
    C   the winding capacitance (mostly the primary's, × n²)

At low frequencies Z is Rw + jωLm (the primary inductance); Lm and C make a peak (the shunt's
parallel resonance, a few hundred Hz to a few kHz) and Ll and C a dip (the series resonance,
the peak of the turns-ratio sweep, tens of kHz). The five values are fitted to the measured Z
(magnitude and phase, Levenberg-Marquardt on their logarithms) and referred to the primary
with the turns ratio: L·n², C / n², R·n².

The model then predicts the response of the output stage: the tubes as a source of ra
(plate to plate) driving the primary, the load on the secondary. The low −3 dB point is set
by Lm against ra ∥ the reflected load, the high one by Ll and C.

The HS3 drives the primary to only a few volts: the primary inductance is that at a low flux
(the core's initial permeability), typically 2-5 × below its value at a moderate level and
far above it near saturation.

The same model gives the amplifier's open-loop source impedance at the secondary, Zs (the
Feedback loop tab's load what-if, Zs from "Output transformer model"): the tubes (ra plate
to plate, ra / n² at the secondary) in parallel with the shunt, through the leakage and the
windings: Zs = Rw + jωLl + (jωLm ∥ Rc ∥ 1/jωC ∥ ra/n²) (source_z).
"""
import math

import numpy as np

KEYS = ("rw", "ll", "lm", "c", "rc")
NAMES = {"rw": "winding resistance", "ll": "leakage inductance",
         "lm": "primary inductance", "c": "winding capacitance", "rc": "core loss"}
MIN_POINTS = 8
FIT_ITERS = 300
GOOD_FIT_DB = 1.5          # rms misfit of |Z| above this: the model does not describe it
GOOD_FIT_DEG = 10.0        # … and of the phase (the same log residual as 1.5 dB): a Zobel left
                           # on fits |Z| to 1.2 dB but its phase to 19° rms, with C +63 % and
                           # Rw +90 % (review OT11-3). A clean or 5 %-noise fit is below 3°
LM_MIN_LL = 25.0           # Lm below this x the leakage: no transformer winding with its core (2000 to
                           # 20 000 when healthy), but a shorted primary or turn (review OD26-5)
RC_MIN_LOAD = 10.0         # core loss Rc at the secondary below this × the load: a shorted turn
                           # or a load left on. Both sit across the magnetising branch, where
                           # Rc is, and fit perfectly as a low Rc (5 Ω on SIM: 0.00 dB): only
                           # Rc tells (review OT11-2). Healthy: 60 × (SIM), 112 × (SE example);
                           # a shorted turn or a 4–16 Ω load reads 0.1–2.5 ×
RESP_F = (1.0, 1e6)        # the predicted response is computed over this range
REF_F = 1e3                # … relative to its value here
SIM = dict(rw=0.54, ll=19.2e-6, lm=40e-3, c=0.65e-6, rc=480.0)   # 25 : 1 on 8 Ω, see SimBalance
SIM_N = 25.0


def z_secondary(f, p):
    """The model's impedance at the secondary (primary open), complex, for f (Hz); with rl in
    p a load across the secondary (series_f)."""
    s = 2j * np.pi * np.asarray(f, float)
    ysh = 1 / (s * p["lm"]) + 1 / p["rc"] + s * p["c"]
    z = p["rw"] + s * p["ll"] + 1 / ysh
    return 1 / (1 / z + 1 / p["rl"]) if "rl" in p else z


def z_from_h(h, rs, y_scope=0.0):
    """Impedance at the secondary from H = V2 / V1 and the series resistor, the HS3 input
    (admittance y_scope) taken out. None when no current flows (H = 1) or the rest is open."""
    h = complex(h)
    if not (math.isfinite(h.real) and math.isfinite(h.imag)) or abs(1 - h) < 1e-9:
        return None
    zn = rs * h / (1 - h)
    if zn == 0:
        return 0j
    y = 1 / zn - y_scope
    if abs(y) < 1e-12:
        return None
    return 1 / y


def source_z(f, p, n, ra):
    """The open-loop source impedance at the secondary, complex on f: the output tubes as a
    source of ra (plate to plate) on the primary, seen through the transformer. A load ZL
    then takes ZL / (ZL + Zs) of the open-circuit voltage."""
    s = 2j * np.pi * np.asarray(f, float)
    ysh = 1 / (s * p["lm"]) + 1 / p["rc"] + s * p["c"] + n * n / ra
    return p["rw"] + s * p["ll"] + 1 / ysh


def resonances(p):
    """(f_p, f_s): the shunt's parallel resonance (Lm with C) and the series one (Ll with
    C; the turns-ratio peak)."""
    fp = 1 / (2 * math.pi * math.sqrt(p["lm"] * p["c"]))
    lpar = p["ll"] * p["lm"] / (p["ll"] + p["lm"])
    fs = 1 / (2 * math.pi * math.sqrt(lpar * p["c"]))
    return fp, fs


def _clean(f, z, *more):
    """The usable points of f and z in order of frequency (and the same ones of more)."""
    f = np.asarray(f, float)
    z = np.asarray([complex(v) if v is not None else complex("nan") for v in z])
    ok = np.isfinite(f) & np.isfinite(z.real) & np.isfinite(z.imag) & (np.abs(z) > 0)
    order = np.argsort(f[ok])
    return tuple(np.asarray(a)[ok][order] for a in (f, z, *more))


def _first_peak(z):
    """Where the phase first goes from + to − for good (the next point too): the peak of Lm
    with C, or None."""
    ph = np.angle(z)
    for i in range(1, len(z) - 1):
        if ph[i - 1] > 0 >= ph[i] and ph[i + 1] < 0:
            return i if abs(z[i]) >= abs(z[i - 1]) else i - 1
    return None


def initial(f, z, ip=None):
    """Starting values from the curve's features: Lm from the low end, the peak (Lm with
    C, its height Rc; at the index ip, None: the highest), the dip above it (Ll with C)."""
    w = 2 * np.pi * f
    k = max(2, len(f) // 10)
    lm = float(np.median(z.imag[:k] / w[:k]))
    if not lm > 0:
        raise ValueError("no inductance at the low end: the secondary does not read as a "
                         "transformer winding (is CH2 on the secondary, the primary open?)")
    rw = max(float(np.median(z.real[:k])), 1e-3)
    mag = np.abs(z)
    ip = int(np.argmax(mag)) if ip is None else ip
    rc = max(float(mag[ip]), 2 * rw)
    fp = f[ip]
    c = 1 / ((2 * math.pi * fp) ** 2 * lm)
    ph = np.angle(z)
    fs = None
    for i in range(ip, len(f) - 1):
        if ph[i] < 0 <= ph[i + 1]:
            a, b = ph[i], ph[i + 1]
            fs = math.exp(math.log(f[i]) + (math.log(f[i + 1]) - math.log(f[i])) * (-a) / (b - a))
            break
    ll = 1 / ((2 * math.pi * (fs or 1.5 * f[-1])) ** 2 * c)
    return dict(rw=rw, ll=ll, lm=lm, c=c, rc=rc)


def _resid(x, f, z, keys=KEYS, fixed=None, weight=None):
    p = dict(fixed) if fixed else {}
    p.update(zip(keys, np.exp(x)))
    r = np.log(z_secondary(f, p) / z)
    r = np.concatenate([r.real, r.imag])
    return r if weight is None else r * weight


def _lm(f, z, x, keys=KEYS, fixed=None, weight=None):
    """Levenberg-Marquardt on the logarithms x of the values keys (the others fixed), the
    residual multiplied by weight: (x, the residual, its sum of squares)."""
    r = _resid(x, f, z, keys, fixed, weight)
    cost = float(r @ r)
    lam = 1e-2
    for _ in range(FIT_ITERS):
        jac = np.empty((len(r), len(x)))
        for j in range(len(x)):
            dx = np.zeros_like(x)
            dx[j] = 1e-6
            jac[:, j] = (_resid(x + dx, f, z, keys, fixed, weight) - r) / 1e-6
        a = jac.T @ jac
        g = jac.T @ r
        improved = False
        for _ in range(12):
            step = np.linalg.solve(a + lam * np.diag(np.diag(a)) + 1e-12 * np.eye(len(x)), -g)
            xn = x + np.clip(step, -3, 3)
            rn = _resid(xn, f, z, keys, fixed, weight)
            cn = float(rn @ rn)
            if np.isfinite(cn) and cn < cost:
                done = cost - cn < 1e-10 * max(cost, 1e-30)
                x, r, cost = xn, rn, cn
                lam = max(lam / 3, 1e-9)
                improved = True
                break
            lam *= 4
        if not improved or done:
            break
    return x, r, cost


def fit(f, z):
    """Fit the model to measured impedances. Returns dict(p, rms_db, rms_deg, fp, fs,
    n_points, f_lo, f_hi, fs_inside) or raises ValueError (too few points, no winding)."""
    f, z = _clean(f, z)
    if len(f) < MIN_POINTS:
        raise ValueError(f"too few points ({len(f)}; at least {MIN_POINTS})")
    # from the highest peak, and from the first one where that is another: with a second
    # resonance higher than Lm with C the fit ended far off, with an Rc like that of a shorted
    # turn (review OD22-1)
    starts = [initial(f, z)]
    ip = _first_peak(z)
    if ip is not None and ip != int(np.argmax(np.abs(z))):
        starts.append(initial(f, z, ip))
    x, r, _ = min((_lm(f, z, np.log([p0[k] for k in KEYS])) for p0 in starts),
                  key=lambda s: s[2])
    p = dict(zip(KEYS, (float(v) for v in np.exp(x))))
    n = len(f)
    fp, fs = resonances(p)
    return dict(p=p, rms_db=20 / math.log(10) * math.sqrt(float(r[:n] @ r[:n]) / n),
                rms_deg=math.degrees(math.sqrt(float(r[n:] @ r[n:]) / n)),
                fp=fp, fs=fs, n_points=n, f_lo=float(f[0]), f_hi=float(f[-1]),
                fs_inside=bool(f[0] <= fs <= f[-1]))


PARALLEL_ONLY = dict(rw=1e-12, ll=1e-15, c=1e-18)   # series_f: only Lm and Rc left
LOAD_KEYS = ("rw", "ll", "lm", "c", "rl")           # … or a load across all of the winding
SERIES_LEFT = 3.0          # … a winding leaves at most this × the points' uncertainty (rms) of
                           # the misfit it explains; hum on some of the points, read as if they
                           # were sure, leaves more (review OD19-1). Simulated shorted turns
                           # close to pickup's shape (eddy currents, a core that depends on the
                           # level, up to 30 mV of hum on CH2) leave 0.2-2.6 ×, a floating tip
                           # with 10-400 mV of hum mostly 3.5-80 ×. A load of 2-7 Ω left on,
                           # read through a ×10 probe, leaves up to 7.6 × as a low Rc (of 32
                           # taken for pickup half over 4 ×), but 0.5-4.4 × as the load it is
                           # (half below 1.7 ×): hence LOAD_KEYS


def series_f(f, z, sigma=None):
    """How much better the secondary's model fits z than Lm ∥ Rc alone, which is what pickup
    through a picofarad reads (H / (1 - H), a first-order high pass): the improvement its
    winding resistance, leakage and winding capacitance bring, per value, over the misfit
    left. An F statistic: about 1 where they only absorb noise, far more for a winding. 0
    where they explain less than half of the misfit, or leave more than SERIES_LEFT × the
    uncertainty: a winding explains nearly all of it, hum on some of the points is no winding
    (review OD19-1). A load left on counts as a winding too, where it reads the dip that the
    leakage and the winding capacitance make across it. sigma: each point's relative
    uncertainty (real and imaginary part), so that a point counts as well as it was read; only
    what exceeds it is misfit then, and what is left counts as sigma at least. None: every
    point alike (review OD17-2, OD18-1). ValueError without an inductance at the low end or
    with too few points."""
    f, z, s = _clean(f, z, np.ones(len(f)) if sigma is None else sigma)
    if len(f) < MIN_POINTS:
        raise ValueError(f"too few points ({len(f)}; at least {MIN_POINTS})")
    w = np.concatenate([1 / s, 1 / s])
    p0 = initial(f, z)
    x0, _, c0 = _lm(f, z, np.log([p0["lm"], p0["rc"]]), ("lm", "rc"), PARALLEL_ONLY, w)
    lm, rc = np.exp(x0)
    # from the curve's own features, and from Lm ∥ Rc with a little of the other three: a
    # start with none of them stays there (the fit is on logarithms)
    p1 = dict(rw=0.03 * abs(z[0]), ll=0.03 * rc / (2 * math.pi * f[-1]), lm=lm, rc=rc,
              c=0.03 / (2 * math.pi * f[-1] * rc))
    c1 = min(_lm(f, z, np.log([p[k] for k in KEYS]), weight=w)[2] for p in (p0, p1))
    # a load of a few ohms left on is not Rc: it sits across the leakage as well, whose series
    # resonance with C cuts a dip into the flat part. It was taken for pickup (the check of
    # OD19-1). The start has the dip at the lowest reading there. A fit whose leakage is not
    # well below Lm is no load: hum on pickup can fit so, mostly with the "dip" at 4-90 Hz
    flat = f > 3 * rc / (2 * math.pi * lm)
    if flat.any():
        wd = 2 * math.pi * f[flat][np.argmin(np.abs(z[flat]))]
        x, _, cl = _lm(f, z, np.log([0.03 * rc, rc / wd, lm, 1 / (wd * rc), rc]), LOAD_KEYS,
                       dict(rc=math.inf), w)
        if x[1] < x[2] - math.log(10):
            c1 = min(c1, cl)
    dof = 2 * len(f) - len(KEYS)
    left, gain, misfit = c1 / dof, max(0.0, c0 - c1), c0
    if sigma is not None:
        if left > SERIES_LEFT ** 2:
            return 0.0
        left, misfit = max(left, 1.0), c0 - dof
    if gain < 0.5 * misfit:
        return 0.0
    gain /= len(KEYS) - 2
    return gain / left if left > 0 else math.inf if gain > 0 else 0.0


def primary(p, n):
    """The model referred to the primary (n = Np : Ns, whole primary to the tap)."""
    n2 = n * n
    return dict(rw=p["rw"] * n2, ll=p["ll"] * n2, lm=p["lm"] * n2, c=p["c"] / n2,
                rc=p["rc"] * n2)


def _gain(fr, p, n, ra, rl):
    """Output voltage of the stage per open-circuit source volt referred to the secondary,
    complex (not normalised)."""
    s = 2j * np.pi * np.asarray(fr, float)
    rsrc = ra / (n * n)
    ysh = 1 / (s * p["lm"]) + 1 / p["rc"] + s * p["c"]
    if rl:
        zl = p["rw"] + s * p["ll"] + rl
        zp = 1 / (ysh + 1 / zl)
        return zp / (rsrc + zp) * rl / zl
    zp = 1 / ysh
    return zp / (rsrc + zp)


def response(f, p, n, ra, rl):
    """Output voltage of the stage, complex, for a source of ra (plate to plate) on the
    primary and rl on the secondary (None: no load), relative to its value at REF_F."""
    return _gain(f, p, n, ra, rl) / _gain(REF_F, p, n, ra, rl)


def insertion_loss_db(p, n, ra, rl):
    """The transformer's loss at REF_F (dB, ≥ 0 for a passive one): the output against an
    ideal transformer's, rl / (ra / n² + rl). The response is normalised to REF_F and hides
    it; a shorted turn or a load left on shows here (review OT11-2)."""
    ideal = rl / (ra / (n * n) + rl) if rl else 1.0
    return float(-20 * math.log10(abs(complex(_gain(REF_F, p, n, ra, rl))) / ideal))


def bandwidth(p, n, ra, rl):
    """(f_lo, f_hi, peak_db, f_peak): the −3 dB points around REF_F (None outside
    RESP_F) and the highest point above REF_F if it rises (else 0 dB, None)."""
    f = np.geomspace(*RESP_F, 3000)
    db = 20 * np.log10(np.abs(response(f, p, n, ra, rl)))
    lo = hi = None
    below = np.where((f < REF_F) & (db < -3))[0]
    if len(below):
        i = below[-1]
        lo = _cross(f, db, i, i + 1)
    above = np.where((f > REF_F) & (db < -3))[0]
    if len(above):
        i = above[0]
        hi = _cross(f, db, i - 1, i)
    m = f > REF_F
    j = int(np.argmax(db[m]))
    pk = float(db[m][j])
    return lo, hi, (pk if pk > 0.1 else 0.0), (float(f[m][j]) if pk > 0.1 else None)


def _cross(f, db, i, j):
    a, b = db[i] + 3, db[j] + 3
    if a == b:
        return float(f[i])
    t = a / (a - b)
    return float(math.exp(math.log(f[i]) + t * (math.log(f[j]) - math.log(f[i]))))


# ------------------------------------------------------------------------ report
# the unit is chosen from the value as it is printed, rounded to three digits: 0.9998 mH reads
# '1 mH', not '1e+03 µH' (review OD19-3)
def fmt_h(v):
    if v >= 0.9995:
        return f"{v:.3g} H"
    if v >= 0.9995e-3:
        return f"{v * 1e3:.3g} mH"
    return f"{v * 1e6:.3g} µH"


def fmt_c(v):
    if v >= 0.9995e-6:
        return f"{v * 1e6:.3g} µF"
    if v >= 0.9995e-9:
        return f"{v * 1e9:.3g} nF"
    return f"{v * 1e12:.3g} pF"


def fmt_r(v):
    if v >= 0.9995e6:
        return f"{v / 1e6:.3g} MΩ"
    if v >= 0.9995e3:
        return f"{v / 1e3:.3g} kΩ"
    if v >= 0.9995:
        return f"{v:.3g} Ω"
    return f"{v * 1e3:.3g} mΩ"


def fmt_f(v):
    if v is None:
        return "–"
    if v >= 0.9995e6:                # a leakage resonance estimated above the sweep
        return f"{v / 1e6:.3g} MHz"
    if v >= 0.9995e3:
        return f"{v / 1e3:.3g} kHz"
    return f"{v:.3g} Hz"


GOOD, WARN, BAD = "#2ca02c", "#b35900", "#cc0000"


def fit_colour(res):
    """GOOD, WARN or BAD for the fit: the misfit of |Z| and of the phase (review OT11-3)."""
    db, deg = res["rms_db"], res.get("rms_deg", 0.0)
    if db > GOOD_FIT_DB or deg > GOOD_FIT_DEG:
        return BAD
    if db > GOOD_FIT_DB / 2 or deg > GOOD_FIT_DEG / 2:
        return WARN
    return GOOD


def rc_low(p, rl):
    """Rc at the secondary over the load, when below RC_MIN_LOAD (else None): a shorted turn
    or a load left on the secondary (review OT11-2)."""
    if not rl or rl <= 0:
        return None
    k = p["rc"] / rl
    return k if k < RC_MIN_LOAD else None


def shorted(p):
    """Whether Lm is far too low against the leakage: see LM_MIN_LL."""
    return p["lm"] < LM_MIN_LL * p["ll"]


def model_warnings(res, rl):
    """The Result box's warnings on the model as plain text (for the Result box and the
    CSV, review OD14-4): a fit shown in red, and an Rc low against the load rl."""
    out = []
    if fit_colour(res) == BAD:
        # the phase counts as well (review OT11-3), and Lm that changes along the sweep with
        # the core's flux fits badly too (review OD19-2); a shorted turn fits, see Rc below
        out.append("The model does not fit well: a load or a Zobel left on the secondary, a "
                   "second resonance, or a core whose permeability depends on the level (a "
                   "sweep at a lower generator level then fits better). The values are rough.")
    k = rc_low(res["p"], rl)
    if k is not None:
        # a shorted turn or a load fits perfectly as a low Rc (review OT11-2)
        out.append(f"Core loss Rc is only {k:.2g} × the {rl:g} Ω load (a healthy "
                   f"transformer: well above {RC_MIN_LOAD:g} ×): a shorted turn, or a load "
                   "left on the secondary"
                   + (". With a fit this poor that is no proof." if out else "."))
    if shorted(res["p"]):
        out.append("The primary inductance is hardly larger than the leakage inductance (usual: "
                   "2000 to 20 000 ×): is the primary shorted, or still tied to B+ or a tube, or "
                   "is there a shorted turn? Lp, the capacitance and the core loss mean nothing "
                   "then.")
    return out


def summary_html(res, n, n_note, ra, rl):
    """The Result box: the model (at the primary when n is known), its fit, and the
    predicted bandwidth for ra and rl."""
    p = res["p"]
    lines = []
    if n:
        q = primary(p, n)
        lines.append(f"<b>At the primary</b> (n = {n:.3g} : 1, {n_note}):")
        lines += [f"&nbsp;&nbsp;primary inductance Lp <b>{fmt_h(q['lm'])}</b>",
                  f"&nbsp;&nbsp;leakage inductance <b>{fmt_h(q['ll'])}</b>",
                  f"&nbsp;&nbsp;winding capacitance <b>{fmt_c(q['c'])}</b>",
                  f"&nbsp;&nbsp;core loss {fmt_r(q['rc'])}, windings {fmt_r(q['rw'])}",
                  f"&nbsp;&nbsp;Lp / leakage {q['lm'] / q['ll']:,.0f}"]
    else:
        why = f"{n_note}. " if n_note else ""
        lines.append("<b>At the secondary</b> (no turns ratio: " + why + "enter it, or run "
                     "<i>Output transformer (unpowered)</i> for the values at the primary):")
    lines.append(f"<span style='color:#666666'>at the secondary: Lm {fmt_h(p['lm'])}, leakage "
                 f"{fmt_h(p['ll'])}, C {fmt_c(p['c'])}, Rc {fmt_r(p['rc'])}, "
                 f"Rw {fmt_r(p['rw'])}</span>")
    fs_txt = fmt_f(res["fs"]) + ("" if res["fs_inside"] else " (above the sweep: estimated)")
    lines.append(f"resonances: {fmt_f(res['fp'])} (Lp with C), {fs_txt} (leakage with C)")
    col = fit_colour(res)
    lines.append(f"<span style='color:{col}'>fit: {res['rms_db']:.2f} dB, {res['rms_deg']:.1f}° "
                 f"rms over {res['n_points']} points</span>")
    lines += [f"<span style='color:{BAD}'>{w}</span>" for w in model_warnings(res, rl)]
    if n and ra:
        lo, hi, pk, fpk = bandwidth(p, n, ra, rl)
        # lo None: the response stays within 3 dB down to RESP_F[0] (review OT11-6)
        c_lo = GOOD if lo is None or lo <= 20 else WARN if lo <= 40 else BAD
        c_hi = GOOD if hi is None or hi >= 50e3 else WARN if hi >= 25e3 else BAD
        lines.append(f"<b>Predicted</b>, {fmt_r(ra)} plate to plate into {rl:g} Ω, without "
                     "feedback:")
        lines.append(f"&nbsp;&nbsp;−3 dB <span style='color:{c_lo}'>"
                     f"{fmt_f(lo) if lo else f'below {RESP_F[0]:g} Hz'}</span> … "
                     f"<span style='color:{c_hi}'>"
                     f"{fmt_f(hi) if hi else 'above 1 MHz'}</span>"
                     + (f", peak +{pk:.1f} dB at {fmt_f(fpk)}" if pk else ""))
        loss = insertion_loss_db(p, n, ra, rl)
        c_loss = GOOD if loss <= 1.0 else WARN if loss <= 2.0 else BAD
        lines.append(f"&nbsp;&nbsp;loss at {fmt_f(REF_F)} <span style='color:{c_loss}'>"
                     f"{loss:.2f} dB</span> (windings and core)")
        lo0, hi0, pk0, fpk0 = bandwidth(p, n, ra, None)
        if pk0 > 1:
            lines.append(f"&nbsp;&nbsp;without load: +{pk0:.1f} dB at {fmt_f(fpk0)}")
        if res["fs_inside"] and res["fs"] < 40e3:
            lines.append(f"<span style='color:{WARN}'>The leakage resonance is low "
                         f"({fmt_f(res['fs'])}): little room for feedback; the "
                         "amplifier's compensation must keep the loop gain small "
                         "there.</span>")
    lines.append("<span style='color:#666666'>Lp is at a low flux (a few volts): at a working "
                 "level it is usually 2–5 × higher, so the low end reads pessimistic.</span>")
    return "<br>".join(lines)


def csv_rows(res, n):
    """Rows for the CSV: the fitted model, at the secondary and (with n) the primary."""
    p = res["p"]
    rows = [[], ["# model", "at the secondary"] + (["at the primary"] if n else [])]
    q = primary(p, n) if n else None
    for k, unit in (("lm", "H"), ("ll", "H"), ("c", "F"), ("rc", "ohm"), ("rw", "ohm")):
        rows.append([f"{NAMES[k]} ({unit})", f"{p[k]:.6g}"] + ([f"{q[k]:.6g}"] if q else []))
    rows.append(["turns ratio", f"{n:.6g}" if n else ""])
    rows.append(["resonance Lp-C (Hz)", f"{res['fp']:.6g}"])
    rows.append(["resonance leakage-C (Hz)", f"{res['fs']:.6g}"])
    rows.append(["fit rms (dB)", f"{res['rms_db']:.4g}"])
    rows.append(["fit rms (deg)", f"{res['rms_deg']:.4g}"])
    return rows
