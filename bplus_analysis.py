"""
B+ supply analysis (pure numpy, no Qt): the ripple map along the B+ chain (Hum & noise tab,
"B+ ripple map") and the sag of B+ under load (THD vs power tab, "B+ sag").

Ripple map
----------
Each node of the B+ chain (reservoir, after the choke, after each RC stage) is measured in
turn: its DC voltage and the ripple on it (DC coupled), split into the mains harmonics by
hum_analysis.analyze. The rectifier's ripple frequency is fr = 2 × mains with a full-wave
rectifier (centre-tapped or bridge), mains with a half-wave one.

Between two neighbouring nodes the filter stage's attenuation at fr is A = V_prev / V_node.
With the stage's components entered, the expected attenuation (unloaded: the stage feeds DC
current and the high audio impedance of the next stage, small against Xc) is

    RC:          A = |1 + jωRC|
    LC (choke):  A = |1 − ω²LC|

and the measured A gives the capacitance that actually works there:

    RC:  C = sqrt(A² − 1) / (ωR)         LC:  C = (A + 1) / (ω²L)   (above the LC resonance)

An electrolytic that has lost capacity (dried out) shows as a C far below its marking; an
open one as almost no attenuation. A node with more ripple than the one before it means the
probe order is wrong, the node's capacitor is open, or ripple arrives another way (a ground
return shared with the reservoir).

Rectifier: with a full-wave rectifier the two halves deliver alternate half-cycles, so the
ripple is at 2 × mains and the reservoir carries almost no mains-frequency component. One
weak half (a tired section of a rectifier tube, a failing diode) or unequal HT winding halves
add a component at mains: above 20 % of the 2 × mains ripple it is worth a look, above 50 %
one half is weak or open.

Sag
---
B+ (DC coupled, through a 1:10 probe) against the output power of a continuous sine, both
channels driven: in class AB the supply current, and with it the drop across the rectifier,
the HT winding and the choke, rises with the output. Sag = (B+ idle − B+) / B+ idle at the
highest power measured: up to 5 % is a stiff supply (solid-state rectifier, large reservoir,
regulation, or a class-A amplifier whose current hardly changes), 5–15 % normal with a tube
rectifier, 15–25 % soft (a tired rectifier tube, a high-resistance winding, a small
reservoir), above 25 % worth a look. The ripple at fr rises with the current.
"""

import math

import numpy as np

import hum_analysis as ha

RECTIFIERS = ["Full-wave (centre tap or bridge)", "Half-wave"]
FULL, HALF = 0, 1
FILTERS = ["First node (reservoir)", "RC", "LC (choke)", "Other (no values)",
           "Same node again (branch)"]
FIRST, RC, LC, OTHER, AGAIN = range(5)      # the settings keep the number: new ones at the end
N_LINES = 6                 # mains harmonics analysed (to 300 / 360 Hz)
F_LOW, F_HIGH = 20.0, 2000.0
IMBAL_WARN, IMBAL_BAD = 0.2, 0.5        # mains / 2 × mains at the reservoir (full-wave)
C_WARN, C_BAD = 0.75, 0.5               # effective C / marked C
MIN_ATTEN_DB = 6.0                      # a stage without values: less is "hardly filters"
STEADY_BLOCKS = 8       # B+ sag: a record is judged in this many blocks …
STEADY = 0.1            # … and its level may change by this share between them
BREAK_N = 3             # so many samples near 0 in it: a contact that opens for moments
SAG_FULL = 0.7          # the sag is judged only at the THD limit or this × Max. output power
SAG_THD = 0.25          # … at the THD limit without the output clipping from this × it up
THD_HARMONICS, THD_TOP = 20, 20e3       # the THD of a sag level: harmonics, up to this (Hz)
RES_RIPPLE_WARN = 0.05                  # ripple (V rms) / B+ at the reservoir
SAG_OK, SAG_WARN, SAG_BAD = 5.0, 15.0, 25.0     # %
SAG_RISE = -3.0         # %: below it B+ rose under load, a wrong reading

LEVEL_COLORS = {"ok": "#1d7a1d", "warn": "#a85400", "bad": "#c62828"}


def ripple_k(rectifier):
    """The mains harmonic of the rectifier's ripple: 2 full-wave, 1 half-wave."""
    return 1 if rectifier == HALF else 2


DITHER = 0.45       # of a step: with less noise than this the converter's steps falsify a small line
TWO_CODES = 0.99    # ... also when B+ lies on the edge between two codes, which hold this share of
                    # the samples: the record then moves half a step whatever its noise (HB26-1)


def below_step(records, flat, step):
    """0, or the largest line (V rms) the converter's steps can hide in the records (and flat,
    the same without their slope): see DITHER and TWO_CODES. A sine of one step peak about the
    edge between two codes still gives only these two (review HB27-3)."""
    if not step:
        return 0.0
    if max(float(np.std(x)) for x in flat) < DITHER * step:
        return step / 2
    share = []
    for x in records:
        n = np.sort(np.unique(np.asarray(x), return_counts=True)[1])
        share.append(n[-2:].sum() / n.sum())
    return step / math.sqrt(2) if float(np.median(share)) >= TWO_CODES else 0.0


def analyze_node(records, fs, dc, mains=50.0, step=0.0):
    """One node: records of its ripple (V at the probe tip, with or without the DC; each
    detrended), its DC voltage; step: the converter's step there (V). Records that say nothing
    about a ripple below one step (below_step) give an upper bound only: no total and no lines
    (0; review HB26-2). Returns a dict with dc, mains (measured), total (all its mains lines, rms, in
    20 Hz … 2 kHz: without the noise of the input's range),
    lines {k: V rms}, present {k: bool}, upper {k: V rms, the most a line below the noise
    may be}."""
    recs = []
    for x in records:
        x = np.asarray(x, float)
        t = np.arange(len(x))
        recs.append(x - np.polyval(np.polyfit(t, x, 1), t))     # B+ drifting
    res = ha.analyze(recs, fs, mains=mains, n_harmonics=N_LINES, f_low=F_LOW,
                     f_high=min(F_HIGH, 0.4 * fs))
    total = float(res.hum_rms)
    hidden = below_step(records, recs, step)
    if hidden:
        for ln in res.lines:
            ln.upper_vrms = max(ln.vrms, ln.upper_vrms or 0.0, hidden)
            ln.present, ln.vrms = False, 0.0
        total = 0.0
    return dict(dc=float(dc), mains=float(res.mains), mains_found=bool(res.mains_found),
                mains_note=res.mains_note() if res.other_mains else "",          # HB24-3
                total=total, hum=total, peak=float(res.peak),
                lines={ln.k: float(ln.vrms) for ln in res.lines},
                present={ln.k: bool(ln.present) for ln in res.lines},
                upper={ln.k: float(ln.vrms if ln.present else ln.upper_vrms)
                       for ln in res.lines})


def line(meas, k):
    """(V rms, present, upper bound) of the k × mains line of a node."""
    return (meas["lines"].get(k, 0.0), meas["present"].get(k, False),
            meas["upper"].get(k, float("nan")))


def expected_atten(kind, f, value, c_uf, load=0.0):
    """The attenuation of an RC (value = R in Ω) or LC (value = L in H) stage with C in µF at
    f; None without values. load: what the next stage's R (or L) and C take from its output,
    as an admittance (complex, 1/Ω; see stage_load)."""
    if kind not in (RC, LC) or not value or not c_uf or value <= 0 or c_uf <= 0:
        return None
    w = 2 * math.pi * f
    c = c_uf * 1e-6
    z = value if kind == RC else 1j * w * value
    return abs(1 + z * (1j * w * c + load))


def stage_load(kind, f, value, c_uf, load=0.0):
    """The admittance (1/Ω) at f of a stage seen from the node before it: its R or L, then its
    capacitor with the load behind it; 0 when it is no RC or LC stage with values. Behind a
    small series resistor the next capacitor filters the node before as well: an open 16 µF
    before 100 Ω and 100 µF worked "as 16 µF" (review HB24-2)."""
    if kind not in (RC, LC) or not value or not c_uf or value <= 0 or c_uf <= 0:
        return 0.0
    w = 2 * math.pi * f
    z = value if kind == RC else 1j * w * value
    return 1 / (z + 1 / (1j * w * c_uf * 1e-6 + load))


def c_effective(kind, f, atten, value, load=0.0):
    """The capacitance (µF) that gives the measured attenuation with that load (see
    stage_load); None if it cannot be told (no value, an RC stage that does not attenuate, an
    LC stage below its resonance). 0: the load alone attenuates as much."""
    if atten is None or not value or value <= 0:
        return None
    w = 2 * math.pi * f
    if load and kind in (RC, LC) and atten > 1:
        a = 1 + (value if kind == RC else 1j * w * value) * load
        # the capacitor adds j·w·R·C to a, or takes w²·L·C from it
        if kind == RC:
            return max(math.sqrt(max(atten ** 2 - a.real ** 2, 0.0)) - a.imag, 0.0) \
                / (w * value) * 1e6
        return max(math.sqrt(max(atten ** 2 - a.imag ** 2, 0.0)) + a.real, 0.0) \
            / (w * w * value) * 1e6
    if kind == RC:
        return math.sqrt(atten * atten - 1) / (w * value) * 1e6 if atten > 1 else None
    if kind == LC:
        return (atten + 1) / (w * w * value) * 1e6 if atten > 1 else None
    return None


def _worst(levels):
    for lv in ("bad", "warn", "ok"):
        if lv in levels:
            return lv
    return None


def fmt_uf(c):
    """'47 µF', '1200 µF': three digits, but no 1.2e+03 (review OD19-3)."""
    return f"{c:.0f} µF" if c >= 999.5 else f"{c:.3g} µF"


def ripple_map(nodes, rectifier=FULL, mains=50.0):
    """nodes: list of dicts name, kind (FILTERS index), value (R Ω or L H), c_uf, meas
    (analyze_node or None), unread ({"R", "L" or "C": a text typed there that is no value},
    may be left out). Returns one dict per node: f_r, atten_db (None if unknown), lower (the
    attenuation is a lower bound: no ripple left above the noise), expected_db, c_eff (µF),
    c_lower, missing (what an RC or LC stage's verdict lacks: 'R', 'C', 'R and C'; ''), level
    ('ok' / 'warn' / 'bad' / None), notes (list of str)."""
    k = ripple_k(rectifier)
    out = []
    loads = _loads(nodes, k, mains)
    for i, n in enumerate(nodes):
        m = n.get("meas")
        kind = n.get("kind", OTHER)
        fm = m["mains"] if m is not None and m.get("mains_found") else mains
        f_r = k * fm
        r = dict(f_r=f_r, atten_db=None, lower=False, expected_db=None, c_eff=None,
                 c_lower=False, missing="", level=None, notes=[])
        if kind in (RC, LC):
            r["missing"] = " and ".join(
                nm for nm, q in (("R" if kind == RC else "L", "value"), ("C", "c_uf"))
                if not n.get(q))
        load, span = loads[i]
        exp = expected_atten(kind, f_r, n.get("value"), n.get("c_uf"), load)
        if exp is not None and exp > 0:
            r["expected_db"] = 20 * math.log10(exp)
        out.append(r)
        for cell, text in (n.get("unread") or {}).items():
            r["notes"].append(f"can't read {cell} “{text}”")
        if m is None:
            continue
        if m.get("mains_note"):
            r["notes"].append(f"mains {m['mains']:.1f} Hz: {m['mains_note']}")
        levels = []
        if kind == AGAIN:
            # the source of the branch below it. The rectifier's limits hold at the reservoir:
            # a choke lowers 100 Hz about 4 x more than 50 Hz, and 62 of 100 good supplies
            # were blamed here (review SH27-2)
            r["notes"].append("the start of a branch: no verdict of its own")
        elif i == 0 or kind == FIRST:
            levels += _reservoir(m, rectifier, r["notes"])
        else:
            prev = nodes[i - 1].get("meas")
            if prev is None:
                r["notes"].append("the node before is not measured: no attenuation")
            elif bool(prev.get("simulated")) != bool(m.get("simulated")):
                # one node from Simulate, the other from the HS3: nothing to compare
                # (review BP11-3)
                r["notes"].append("one of this node and the node before was measured in "
                                  "Simulate: no attenuation")
            else:
                levels += _stage_sure(prev, m, n, k, f_r, r, load, span,
                                      i + 1 < len(nodes) and nodes[i + 1].get("meas") is None)
        r["level"] = _worst(levels)                 # None: nothing to judge
    return out


def _loads(nodes, k, mains):
    """What the stage after each node takes from it (see stage_load), from the last one back:
    with its capacitor at the value it works at, where that can be told, else as marked. Per
    node (load, (least, most)): the two ends are equal where the load is known. A node not
    measured yet may have an open capacitor, and behind a small resistor two readings that
    differ by LEVEL_ERR can mean any value: a good capacitor before an open one was "replace
    it" (review HB25-3)."""
    loads = [(0.0, (0.0, 0.0))] * len(nodes)
    for i in range(len(nodes) - 1, 0, -1):
        n, m, prev = nodes[i], nodes[i].get("meas"), nodes[i - 1].get("meas")
        kind, value, c = n.get("kind", OTHER), n.get("value"), n.get("c_uf")
        f = k * (m["mains"] if m is not None and m.get("mains_found") else mains)
        load, (least, most) = loads[i]
        lo, hi = 0.0, c
        if m and prev and c and bool(m.get("simulated")) == bool(prev.get("simulated")):
            (vp, pp, _), (vn, pn, _) = line(prev, k), line(m, k)
            if pp and pn and vn >= GROUND_V:
                works = c_effective(kind, f, vp / vn, value, load)
                c = min(works, c) if works else c
                lo = min(c_effective(kind, f, vp / vn * (1 - LEVEL_ERR), value, most) or 0.0, hi)
                hi = min(c_effective(kind, f, vp / vn * (1 + LEVEL_ERR), value, least) or 0.0, hi)
            elif pp and vp > 0 and not pn:
                lo = c                  # hardly any ripple there: it filters
        loads[i - 1] = (stage_load(kind, f, value, c, load),
                        (stage_load(kind, f, value, lo, least),
                         stage_load(kind, f, value, hi, most)))
    return loads


def _stage_sure(prev, m, n, k, f_r, r, load, span, unmeasured):
    """_stage, but a capacitor is called worn or open only when both ends of the next stage's
    load say so (review HB25-3)."""
    said = len(r["notes"])
    levels = _stage(prev, m, n, k, f_r, r, load)
    if r["c_eff"] is None or _worst(levels) not in ("warn", "bad") or span[0] == span[1]:
        return levels
    ends = []
    for ld in span:
        e = dict(r, notes=[], c_eff=None)
        ends.append((_worst(_stage(prev, m, n, k, f_r, e, ld)), e["c_eff"]))
    if all(lv in ("warn", "bad") for lv, _ in ends):
        return levels
    r["notes"][said:] = ["no verdict: the next stage's capacitor filters this node too, and "
                         + ("its node is not measured yet. Measure it next" if unmeasured else
                            "what it works as cannot be told from the two readings")]
    r["c_eff"], r["c_lower"] = None, False
    return []


def _reservoir(m, rectifier, notes):
    levels = []
    v1, p1, _ = line(m, 1)
    v2, p2, _ = line(m, 2)
    vr = v2 if rectifier == FULL else v1
    if m["dc"] and vr:
        pct = vr / abs(m["dc"])
        if pct > RES_RIPPLE_WARN:
            levels.append("warn")
            notes.append(f"ripple {100 * pct:.1f} % of B+: a small or tired reservoir "
                         "capacitor, or a heavy load")
    if rectifier == FULL and p2 and v2 > 0:
        ratio = (v1 if p1 else 0.0) / v2
        if ratio > IMBAL_BAD:
            levels.append("bad")
            notes.append(f"mains component {100 * ratio:.0f} % of the 2 × mains ripple: one "
                         "half of the rectifier is weak or open (a tired rectifier tube "
                         "section, a diode), or the HT winding halves differ")
        elif ratio > IMBAL_WARN:
            levels.append("warn")
            notes.append(f"mains component {100 * ratio:.0f} % of the 2 × mains ripple: the "
                         "rectifier halves differ (a tiring rectifier tube section)")
        else:
            levels.append("ok")
            notes.append(f"rectifier halves balanced (mains component {100 * ratio:.0f} %)")
    elif rectifier == FULL and not p2:
        notes.append("no 2 × mains ripple found: a regulated supply, or the probe is not "
                     "on the reservoir")
    return levels


LOAD_NOTE, LOAD_MOST = 0.15, 3.0    # what the next stage takes from a node, against its own
                           # capacitor: said from the one on, no verdict beyond the other
LEVEL_ERR = 0.02           # two nodes' readings may be this far off each other (drift)
GROUND_V = 1e-3            # V rms: ripple below this can come through the ground
GROUND = ("or this little ripple comes through the ground: measure again with the probe's ground "
          "clip at this capacitor's minus lead, and replace it if the ripple stays")


def _stage(prev, m, n, k, f_r, r, load=0.0):
    """The levels of one filter stage. A ripple below GROUND_V that should have been lower
    still is no proof against the capacitor: behind a choke and an RC stage a healthy node
    carries less than the 5 ... 500 µV between two points of the chassis (review HB22-2: 42 of
    153 good capacitors were "replace it")."""
    levels = []
    kind = n.get("kind", OTHER)
    vp, pp, _ = line(prev, k)
    vn, pn, un = line(m, k)
    if not pp or vp <= 0:
        r["notes"].append("no ripple above the noise at the node before: no attenuation")
        return levels
    if pn and vn > 0:
        a = vp / vn
    elif un and un > 0 and math.isfinite(un):
        a = vp / un
        r["lower"] = True
    else:
        return levels
    r["atten_db"] = 20 * math.log10(a)
    if r["atten_db"] < 0 and not r["lower"]:
        levels.append("warn" if vn < GROUND_V else "bad")
        r["notes"].append("more ripple than the node before: the probe order, a branch fed "
                          "from another node than the row above, an open "
                          "capacitor at this node, or ripple coupled in through a shared "
                          "ground return"
                          + (" (measure again with the probe's ground clip at this capacitor's "
                             "minus lead)" if vn < GROUND_V else ""))
        return levels
    c_eff = c_effective(kind, f_r, a, n.get("value"), load)
    c_uf = n.get("c_uf")
    share = abs(load) / (2 * math.pi * f_r * c_uf * 1e-6) if c_uf else 0.0
    if c_eff is not None and share > LOAD_MOST:
        r["notes"].append("the next stage's capacitor filters this node far more than its own "
                          "does: it cannot be judged from the ripple")
        return levels
    if c_eff is not None and share > LOAD_NOTE:
        r["notes"].append("the next stage's capacitor filters this node too: counted")
    if c_eff is not None:
        r["c_eff"] = c_eff
        r["c_lower"] = r["lower"]
    if c_eff is not None and c_uf:
        ratio = c_eff / c_uf
        if r["lower"]:
            if ratio >= C_WARN:
                levels.append("ok")
                r["notes"].append("ripple below the noise: the capacitor works as at least "
                                  f"{fmt_uf(c_eff)} ({c_uf:g} µF fitted)")
            else:
                r["notes"].append(f"ripple below the noise (at least {r['atten_db']:.0f} dB): "
                                  "too little left to judge the capacitor")
        elif C_BAD <= ratio < C_WARN and vn < GROUND_V:
            levels.append("warn")                       # (review HB23-4)
            r["notes"].append(f"the capacitor works as {fmt_uf(c_eff)} of the {c_uf:g} µF "
                              "fitted: ageing (tolerance is usually −20 %), or part of this "
                              "little ripple comes through the ground (measure again with the "
                              "probe's ground clip at this capacitor's minus lead)")
        elif ratio < C_WARN and vn < GROUND_V:
            levels.append("warn")
            r["notes"].append(f"the capacitor works as {fmt_uf(c_eff)} of the {c_uf:g} µF "
                              f"fitted: lost capacity (dried out) or open, {GROUND}")
        elif ratio < C_BAD:
            levels.append("bad")
            r["notes"].append(f"the capacitor works as {fmt_uf(c_eff)} of the {c_uf:g} µF "
                              "fitted: lost capacity (dried out) or open — replace it")
        elif ratio < C_WARN:
            levels.append("warn")
            r["notes"].append(f"the capacitor works as {fmt_uf(c_eff)} of the {c_uf:g} µF "
                              "fitted: ageing (tolerance is usually −20 %)")
        else:
            levels.append("ok")
            r["notes"].append(f"the capacitor works as {fmt_uf(c_eff)} ({c_uf:g} µF fitted)")
    else:
        levels += _atten_level(r)
        if r["missing"]:
            # enough attenuation says nothing about the capacitor: 31 dB can be a quarter of
            # the 47 µF fitted (review HB19-2)
            levels = [lv for lv in levels if lv != "ok"]
            r["notes"].append(f"enter {r['missing']} for the expected attenuation and the "
                              "capacitor's working value"
                              + ("" if levels else ": no verdict without"))
    return levels


def _atten_level(r):
    """The verdict of a stage from its attenuation alone. A lower bound (the ripple here
    below the noise) under MIN_ATTEN_DB leaves too little to judge: no verdict, where it
    was 'OK' however small, even negative (review BP11-4)."""
    if r["atten_db"] >= MIN_ATTEN_DB:
        return ["ok"]
    if r["lower"]:
        r["notes"].append(f"ripple below the noise (at least {r['atten_db']:.1f} dB): too "
                          "little left to judge")
        return []
    r["notes"].append(f"only {r['atten_db']:.1f} dB: this stage hardly filters")
    return ["warn"]


# --------------------------------------------------------------------------- #
# Sag
# --------------------------------------------------------------------------- #
def sine_fit(x, fs, f):
    """Amplitude (V pk) of the sine at f, its offset, and the rms of what is left (THD+N)."""
    x = np.asarray(x, float)
    t = np.arange(len(x)) / fs
    a = np.column_stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t),
                         np.ones_like(t)])
    coef, *_ = np.linalg.lstsq(a, x, rcond=None)
    resid = x - a @ coef
    return float(math.hypot(coef[0], coef[1])), float(coef[2]), float(np.sqrt(np.mean(resid ** 2)))


def spread(x, fs, f=None):
    """How far the level changes within a record, as a share of it: the sine at f (or the
    mean, f None) in STEADY_BLOCKS blocks. A lead that loses contact for part of the record
    leaves hardly any harmonics, only a sine that reads too low (review HB21-1), or a B+ that
    reads as sag (HB21-2). What the noise and the hum of the record can do is taken off."""
    x = np.asarray(x, float)
    m = len(x) // STEADY_BLOCKS
    blocks = [x[i * m:(i + 1) * m] for i in range(STEADY_BLOCKS)]
    if f is None:
        v = np.array([np.mean(b) for b in blocks])
        slack = 0.0
    else:
        fits = [sine_fit(b, fs, f) for b in blocks]
        v = np.array([a for a, _, _ in fits])
        slack = 6 * float(np.median([r for _, _, r in fits])) * math.sqrt(2 / m)
    top = float(np.max(np.abs(v)))
    return max(float(np.ptp(v)) - slack, 0.0) / top if top > 0 else 0.0


def breaks(x, fs, f=None):
    """Whether a contact opens for moments within a record: samples near 0 where the level is
    high. Many short breaks spread over the record lower all the blocks of spread() alike, so
    B+ read up to half, and the sag was wrong (review HB23-2). f None: a DC voltage, which no
    ripple takes below half of its high level (the median is 0 with it open half the time); else
    the sine at f, where it is above 0.7 of its peak, with noise and hum far below it."""
    x = np.asarray(x, float)
    if f is None:
        high = float(np.percentile(np.abs(x), 95))
        return high > 0 and int(np.sum(np.abs(x) < 0.5 * high)) >= BREAK_N
    t = 2 * np.pi * f * np.arange(len(x)) / fs
    a = np.column_stack([np.sin(t), np.cos(t), np.ones_like(t)])
    c = np.linalg.lstsq(a, x, rcond=None)[0]
    amp = float(math.hypot(c[0], c[1]))
    if amp <= 0:
        return False
    unit = a[:, :2] @ c[:2] / amp                # the phase is right, the breaks lower amp
    at = np.abs(unit) > 0.7
    each = (x[at] - c[2]) / unit[at]             # the amplitude as each sample there tells it
    on = each[each > 0.5 * np.percentile(each, 95)]
    level = float(np.median(on))
    return level > 10 * float(np.std(on)) and int(np.sum(np.abs(each) < 0.2 * level)) >= BREAK_N


def harmonic_rms(x, fs, f, n=THD_HARMONICS, top=THD_TOP):
    """V rms of the harmonics 2 … n of f (below top) in x: the distortion alone. What
    sine_fit leaves holds the amplifier's hum and noise as well, which at a small output
    pass for distortion (review HB20-2)."""
    x = np.asarray(x, float)
    w = 2 * np.pi * f * np.arange(len(x)) / fs
    ks = [k for k in range(1, n + 1) if k == 1 or k * f <= min(top, 0.45 * fs)]
    a = np.column_stack([np.ones_like(w)] + [g(k * w) for k in ks for g in (np.sin, np.cos)])
    c = np.linalg.lstsq(a.T @ a, a.T @ x, rcond=None)[0][3:]
    return float(np.sqrt(0.5 * np.sum(c * c)))


def sag_pct(b0, b):
    """How far B+ fell from b0 to b, in % of b0: a negative supply sags towards 0 as well.
    One formula for the result, the table and the CSV (review HB20-8)."""
    return 100 * (b0 - b) / b0


def supply_point(x, fs, mains=50.0, f_signal=None):
    """B+ from a DC-coupled record (V at the probe tip): mean, and its ripple lines at
    1 … N_LINES × mains (below the signal frequency)."""
    x = np.asarray(x, float)
    dc = float(np.mean(x))
    f_high = min(F_HIGH, 0.4 * fs)
    if f_signal:
        f_high = min(f_high, 0.8 * f_signal)
    res = ha.analyze([x - dc], fs, mains=mains, n_harmonics=N_LINES, f_low=F_LOW,
                     f_high=f_high)
    return dict(b_plus=dc, mains=float(res.mains),
                lines={ln.k: float(ln.vrms) for ln in res.lines},
                present={ln.k: bool(ln.present) for ln in res.lines})


# review HB21-5
CHOKE_INPUT = (". With a choke-input filter: when most of the fall is at the first, small levels, "
               "the idle current is below the choke's critical current (bleeder, choke), and the "
               "rectifier is not to blame")


def sag_summary(points, idle, rectifier=FULL):
    """points: the loaded steps (p_w, b_plus, lines, thdn_pct, clipped, capped, max_power),
    idle: the B+ with no signal. Returns b_idle, b_last, p_last, sag_v, sag_pct, ripple_idle,
    ripple_last (the fr line), p_clip (first step over the THD limit, or None), full (the
    last step is at the THD limit or near Max. output power), level, text. A step over the
    THD limit at a small share of Max. output power whose gain has not fallen (compressed
    False) is distortion of a small signal, not full power (review HB20-2)."""
    k = ripple_k(rectifier)
    out = dict(b_idle=idle["b_plus"] if idle else None, b_last=None, p_last=None, sag_v=None,
               sag_pct=None, ripple_idle=idle["lines"].get(k) if idle else None,
               ripple_last=None, p_clip=None, full=False, level=None, text="")
    if not idle or not points:
        return out
    last = points[-1]
    out["b_last"], out["p_last"] = last["b_plus"], last["p_w"]
    out["ripple_last"] = last["lines"].get(k)
    clip = next((p for p in points if p.get("clipped")), None)
    out["p_clip"] = clip["p_w"] if clip else None
    b0 = idle["b_plus"]
    if not b0:
        return out
    pct = sag_pct(b0, last["b_plus"])
    out["sag_v"], out["sag_pct"] = pct * abs(b0) / 100, pct
    # the thresholds are for full power: a run cut short (generator limit, Stop, a lost
    # signal) called a tube-rectifier supply "stiff" (review BP11-5)
    mp = last.get("max_power")
    clipped = bool(last.get("clipped"))
    out["full"] = (mp is None or last["p_w"] >= SAG_FULL * mp
                   or clipped and (last.get("compressed", True) or last["p_w"] >= SAG_THD * mp))
    if not out["full"] and clipped:
        out["text"] = ("THD over the limit at a small output that does not clip yet, or only "
                       "just, ended the run: no verdict. It may be crossover distortion (see XY "
                       "transfer) or the 2nd harmonic of a single-ended stage: raise Max. THD "
                       "(Amplifier tab) to go on to full power. Or Max. output power is set far "
                       "above what the amplifier gives")
    elif not out["full"]:
        out["text"] = ("the generator limit (Amplifier tab) ended the run below Max. output "
                       "power: no verdict" if last.get("capped") else
                       "the run ended below Max. output power and the THD limit: no verdict")
    elif pct < SAG_RISE:
        out["text"] = (f"B+ reads {-pct:.1f} % higher under load than with no signal, which no "
                       "supply does: no verdict. A loose probe at CH2, or a B+ still coming up "
                       "after switch-on? Measure again")
    elif pct < SAG_OK:
        out["level"] = "ok"
        out["text"] = ("stiff supply: a solid-state rectifier, a large reservoir, a regulated "
                       "supply, or a class-A amplifier whose current hardly changes")
    elif pct < SAG_WARN:
        out["level"] = "ok"
        out["text"] = "normal for a tube rectifier"
    elif pct < SAG_BAD:
        out["level"] = "warn"
        out["text"] = ("soft: a tired rectifier tube, a high-resistance HT winding or choke, "
                       "or a small reservoir" + CHOKE_INPUT)
    else:
        out["level"] = "bad"
        out["text"] = ("very soft: check the rectifier (tube emission, a diode), the HT "
                       "winding and the reservoir capacitor" + CHOKE_INPUT)
    if out["full"] and mp is not None and last["p_w"] < SAG_THD * mp:
        # the gain has fallen, but maybe not by clipping: that of output tubes in class AB is
        # lower beyond their class-A region. The sag there is not that of full power
        out["text"] += (f". Read at {100 * last['p_w'] / mp:.0f} % of Max. output power, where "
                        "the THD limit ended the run: if the amplifier gives more, raise Max. "
                        "THD (Amplifier tab), as the sag rises with the power")
    return out
