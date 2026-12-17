"""Feedback-loop analysis core: loop_gain.py (margins, refinement, plot data, closed-loop
estimates, what-if and the nodal LoopModel)."""

import math

import numpy as np
import pytest

import loop_gain as lg
import step_analysis as sa


def _grid(f0, f1, per_decade=12):
    n = int(round(math.log10(f1 / f0) * per_decade)) + 1
    return np.geomspace(f0, f1, n)


# --------------------------------------------------------------------------- #
# Analytic loop: three LF high-pass poles, three HF poles and a delay. Its phase is known in
# closed form (no unwrapping), so the reference margins come from bisection on it.
# --------------------------------------------------------------------------- #
K, LFP, HFP, TAU = 10.0, (30.0, 1.5, 1.0), (10e3, 300e3, 600e3), 0.2e-6


def t_an(f, k=K):
    f = np.asarray(f, float)
    t = np.full(f.shape, k, complex)
    for p in LFP:
        t = t * (1j * f / p) / (1 + 1j * f / p)
    for p in HFP:
        t = t / (1 + 1j * f / p)
    return t * np.exp(-2j * np.pi * f * TAU)


def ph_an(f):
    """Exact continuous phase of t_an (degrees, 0 at mid-band)."""
    return (sum(90 - math.degrees(math.atan(f / p)) for p in LFP)
            - sum(math.degrees(math.atan(f / p)) for p in HFP) - 360 * f * TAU)


def _bisect(g, a, b, n=200):
    ga = g(a)
    for _ in range(n):
        m = math.sqrt(a * b)
        if (g(m) > 0) == (ga > 0):
            a, ga = m, g(m)
        else:
            b = m
    return math.sqrt(a * b)


def ref_margins():
    mag = lambda x: abs(complex(t_an([x], 1.0)[0])) * K       # noqa: E731
    fc_hf = _bisect(lambda x: mag(x) - 1, 1e3, 1e7)
    fc_lf = _bisect(lambda x: mag(x) - 1, 1e-3, 1e3)
    f180_hf = _bisect(lambda x: ph_an(x) + 180, 1e3, 1e7)
    f180_lf = _bisect(lambda x: ph_an(x) - 180, 1e-3, 1e3)
    return dict(fc_hf=fc_hf, pm_hf=180 + ph_an(fc_hf), fc_lf=fc_lf, pm_lf=180 - ph_an(fc_lf),
                gm_hf=-20 * math.log10(mag(f180_hf)), gm_lf=-20 * math.log10(mag(f180_lf)),
                f180_hf=f180_hf, f180_lf=f180_lf)


def _refined(f, fn, passes=1):
    T = fn(f)
    for _ in range(passes):
        extra = lg.refine_points(f, T)
        f = np.concatenate([f, extra])
        T = np.concatenate([T, fn(extra)])
    return f, T


def test_analytic_margins_after_refinement():
    ref = ref_margins()
    f, T = _refined(_grid(0.1, 5e6), t_an)
    m = lg.margins(f, T)
    assert m["polarity"] == "negative"
    assert m["feedback_db"] == pytest.approx(20 * math.log10(abs(1 + t_an([1e3])[0])), abs=0.01)
    assert m["hf"]["pm_deg"] == pytest.approx(ref["pm_hf"], abs=0.1)
    assert m["lf"]["pm_deg"] == pytest.approx(ref["pm_lf"], abs=0.1)
    assert m["hf"]["gm_db"] == pytest.approx(ref["gm_hf"], abs=0.05)
    assert m["lf"]["gm_db"] == pytest.approx(ref["gm_lf"], abs=0.05)
    assert m["hf"]["fc_hz"] == pytest.approx(ref["fc_hf"], rel=2e-3)
    assert m["lf"]["f180_hz"] == pytest.approx(ref["f180_lf"], rel=2e-3)
    assert m["stable"] is True and m["encirclements"] == 0 and not m["conditional"]
    assert m["hf"]["coverage_ok"] and m["lf"]["coverage_ok"]
    # 63.1° / 13.3 dB on the HF side, 56.7° / 14.7 dB on the LF side
    assert m["hf"]["verdict"] == "good" and m["lf"]["verdict"] == "good"
    assert m["verdict"] == "good" and len(m["reasons"]) == 2 and not m["warnings"]
    # 6 dB more loop gain: marginal (HF PM 34°, GM 7.3 dB)
    m6 = lg.margins(f, 2 * T)
    assert m6["hf"]["verdict"] == "marginal" and m6["verdict"] in ("marginal", "poor")
    assert any("below 45°" in r for r in m6["reasons"])


def test_unsorted_and_duplicate_points_give_the_same_margins():
    f = _grid(0.1, 5e6, 24)
    T = t_an(f)
    a = lg.margins(f, T)
    idx = np.random.default_rng(1).permutation(len(f))
    f2 = np.concatenate([f[idx], f[:5]])
    T2 = np.concatenate([T[idx], T[:5]])
    b = lg.margins(f2, T2)
    for side in ("hf", "lf"):
        for k in ("pm_deg", "gm_db", "fc_hz"):
            assert b[side][k] == pytest.approx(a[side][k], rel=1e-12)


def test_polarity_and_swapped_margins():
    f = _grid(0.1, 5e6, 24)
    T = t_an(f)
    pos = lg.margins(f, -T)
    assert pos["polarity"] == "positive" and pos["verdict"] == "poor"
    assert "Positive feedback" in pos["reasons"][0]
    sw = pos["swapped"]
    ok = lg.margins(f, T)
    assert sw["polarity"] == "negative" and sw["swapped"] is None
    assert sw["hf"]["pm_deg"] == pytest.approx(ok["hf"]["pm_deg"], abs=1e-9)
    assert sw["lf"]["gm_db"] == pytest.approx(ok["lf"]["gm_db"], abs=1e-9)
    assert ok["swapped"] is None
    # |T(f_ref)| < 1: no polarity
    weak = lg.margins(f, 0.05 * T)
    assert weak["polarity"] == "unknown"


def test_no_crossover():
    f = _grid(1, 2e6)
    T = 0.5 / (1 + 1j * f / 1e4) ** 3
    m = lg.margins(f, T)
    assert m["verdict"] == "none" and m["polarity"] == "unknown"
    assert m["hf"]["fc_hz"] is None and m["lf"]["fc_hz"] is None
    assert "No feedback loop gain above 1" in m["reasons"][0]
    assert m["stable"] is True                    # inside the unit circle: cannot encircle −1


def test_nan_points_are_skipped():
    f = _grid(0.1, 5e6, 24)
    T = t_an(f)
    bad = np.zeros(len(f), bool)
    bad[[3, 40, 41, 77, 100]] = True
    Tn = T.copy()
    Tn[bad] = np.nan
    a = lg.margins(f, Tn)
    b = lg.margins(f[~bad], T[~bad])
    for side in ("hf", "lf"):
        for k in ("pm_deg", "gm_db", "fc_hz", "f180_hz"):
            assert a[side][k] == pytest.approx(b[side][k], rel=1e-12)
    # t_from_points: T = −H; dead, NaN and clipped points are NaN
    pts = [dict(freq_hz=100.0, gain_db=20.0, phase_deg=180.0),
           dict(freq_hz=200.0, gain_db=float("nan"), phase_deg=float("nan"), dead_ch1=True),
           dict(freq_hz=300.0, gain_db=10.0, phase_deg=0.0, clip_ch2=True)]
    ff, tt = lg.t_from_points(pts)
    assert tt[0] == pytest.approx(10.0 + 0j)
    assert np.isnan(tt[1]) and np.isnan(tt[2]) and list(ff) == [100.0, 200.0, 300.0]
    assert lg.margins([1.0, 2.0], [np.nan, np.nan])["verdict"] == "unknown"


def test_coverage_warnings():
    f = _grid(5, 50e3)                            # |T| still high at both ends
    m = lg.margins(f, t_an(f))
    assert not m["hf"]["coverage_ok"] and not m["lf"]["coverage_ok"]
    assert m["encirclements"] is None and m["stable"] is None
    assert sum("may lie outside the sweep" in w for w in m["warnings"]) == 2
    assert m["hf"]["verdict"] == "unknown"        # no HF crossover inside the sweep
    assert "outside" in m["hf"]["reasons"][0]


def test_phase_crossing_on_a_grid_point():
    ref = ref_margins()
    f = np.sort(np.concatenate([_grid(0.1, 5e6, 24), [ref["f180_hf"]]]))
    m = lg.margins(f, t_an(f))
    assert m["hf"]["gm_db"] == pytest.approx(ref["gm_hf"], abs=0.01)
    assert len([p for p in m["phase_crossings"] if p["side"] == "hf"
                and p["level_deg"] == -180]) == 1


def test_unstable_loop_and_sparse_phase():
    f = _grid(0.1, 5e6, 24)
    m = lg.margins(f, t_an(f, 80.0))             # +18 dB: beyond both gain margins
    assert m["stable"] is False and m["encirclements"] == 4
    assert m["hf"]["unstable"] and m["lf"]["unstable"]
    assert m["hf"]["pm_deg"] < 0 and m["hf"]["gm_db"] < 0 and m["verdict"] == "poor"
    assert "oscillates" in m["hf"]["reasons"][0]
    # a sharp resonance on a sparse grid: the phase jump is flagged and refined
    fs = _grid(1, 2e6, 3)
    Tr = 10 / ((1 + 1j * fs / 1e3) * (1 - (fs / 2e5) ** 2 + 1j * fs / 2e5 / 30))
    mr = lg.margins(fs, Tr)
    assert any("unwrapping is uncertain" in w for w in mr["warnings"])


def test_ms_mt_against_dense_reference():
    f = _grid(0.1, 5e6, 24)
    m = lg.margins(f, t_an(f))
    fd = np.geomspace(0.1, 5e6, 200001)
    td = t_an(fd)
    ms, mt = np.max(1 / abs(1 + td)), np.max(abs(td / (1 + td)))
    assert m["ms_db"] == pytest.approx(20 * math.log10(ms), abs=0.05)
    assert m["mt_db"] == pytest.approx(20 * math.log10(mt), abs=0.05)
    assert m["f_ms_hz"] == pytest.approx(fd[np.argmax(1 / abs(1 + td))], rel=0.03)
    # the sensitivity bounds hold
    b = lg.margin_bounds_from_ms(m["ms_db"])
    assert min(m["hf"]["pm_deg"], m["lf"]["pm_deg"]) >= b["pm_min_deg"] - 0.1
    assert min(m["hf"]["gm_db"], m["lf"]["gm_db"]) >= b["gm_min_db"] - 0.05
    b = lg.margin_bounds_from_peak(m["mt_db"])
    assert min(m["hf"]["pm_deg"], m["lf"]["pm_deg"]) >= b["pm_min_deg"] - 0.1
    assert min(m["hf"]["gm_db"], m["lf"]["gm_db"]) >= b["gm_min_db"] - 0.05


def test_random_loops_respect_the_mt_bounds():
    rng = np.random.default_rng(5)
    f = _grid(1, 1e7, 200)
    n = 0
    for _ in range(400):
        p = 10 ** rng.uniform(3, 6.5, 3)
        T = 10 ** rng.uniform(0.5, 2) / np.prod([1 + 1j * f / x for x in p], axis=0)
        m = lg.margins(f, T)
        if m["hf"]["unstable"] or m["hf"]["gm_db"] is None or m["hf"]["gm_db"] < 1:
            continue
        n += 1
        b = lg.margin_bounds_from_peak(m["mt_db"])
        assert m["hf"]["pm_deg"] >= b["pm_min_deg"] - 0.2
        assert m["hf"]["gm_db"] >= b["gm_min_db"] - 0.05
    assert n >= 40


def test_margin_bounds_from_peak_toy_numbers():
    b = lg.margin_bounds_from_peak(2.31)          # the proposal's toy: PM ≥ 45°, GM ≥ 4.9 dB
    assert b["pm_min_deg"] == pytest.approx(45.0, abs=0.1)
    assert b["gm_min_db"] == pytest.approx(4.94, abs=0.01)
    assert lg.margin_bounds_from_peak(-10)["pm_min_deg"] == pytest.approx(180.0)
    f = _grid(10, 1e6, 24)
    g = -20 * np.log10(np.abs(1 + 1j * f / 1e5 / 2 - (f / 1e5) ** 2))   # Q 2 peak at 100 kHz
    pk = lg.closed_loop_peak(f, g)
    assert pk["peak_db"] == pytest.approx(20 * math.log10(2 / math.sqrt(1 - 1 / 16)), abs=0.05)
    assert pk["f_peak_hz"] == pytest.approx(1e5 * math.sqrt(1 - 2 / 16), rel=0.01)


def test_loop_from_open_closed():
    f = _grid(1, 1e6)
    T = t_an(f)
    A = 30 / (1 + 1j * f / 3e5)
    assert np.allclose(lg.loop_from_open_closed(A, A / (1 + T)), T)
    assert np.isnan(lg.loop_from_open_closed([1.0], [0.0])[0])


def test_refine_points_brackets_fc():
    ref = ref_margins()
    f = _grid(0.1, 5e6)
    pts = lg.refine_points(f, t_an(f))
    assert len(pts) and np.all((pts > f[0]) & (pts < f[-1]))
    assert len(pts) % 3 == 0 and not np.isin(pts, f).any()
    f1, T1 = _refined(f, t_an, 1)
    assert lg.margins(f1, T1)["hf"]["fc_hz"] == pytest.approx(ref["fc_hf"], rel=0.005)
    f3, _ = _refined(f, t_an, 3)
    fs = np.sort(f3)
    i = np.searchsorted(fs, ref["fc_hf"])
    assert fs[i - 1] < ref["fc_hf"] < fs[i]
    assert fs[i] / fs[i - 1] < 1.005                 # bracket within 0.5 %
    assert len(lg.refine_points(fs[i - 1:i + 1] * [1, 1.0005 / (fs[i] / fs[i - 1])],
                                t_an(fs[i - 1:i + 1]))) == 0   # narrow brackets are done


# --------------------------------------------------------------------------- #
# Conditional stability (LoopModel variant)
# --------------------------------------------------------------------------- #
def test_conditionally_stable_loop():
    f = _grid(1e-3, 2e6, 24)
    T = lg.LoopModel.variant("conditional").T(f)
    m = lg.margins(f, T, f_ref=100.0)
    hf = m["hf"]
    assert m["polarity"] == "negative" and m["stable"] is True and m["encirclements"] == 0
    assert hf["conditional"] and m["conditional"] and not hf["unstable"]
    assert hf["gm_low_db"] == pytest.approx(20.5, abs=0.3)
    assert hf["verdict"] in ("marginal", "poor")
    assert any("conditionally stable" in r for r in m["reasons"])
    # a gain drop a little below gm_low keeps it stable, a little beyond it is unstable
    g = hf["gm_low_db"]
    assert lg.margins(f, T * 10 ** (-(g - 1) / 20), 100.0)["stable"] is True
    lo = lg.margins(f, T * 10 ** (-(g + 1) / 20), 100.0)
    assert lo["stable"] is False and lo["encirclements"] == 2
    # and a gain rise beyond the upper gain margin as well
    assert lg.margins(f, T * 10 ** ((hf["gm_db"] + 1) / 20), 100.0)["stable"] is False


# --------------------------------------------------------------------------- #
# LoopModel
# --------------------------------------------------------------------------- #
F = _grid(1, 2e6, 48)


def test_model_variants():
    m = lg.margins(F, lg.LoopModel().T(F))
    assert m["verdict"] == "good" and m["feedback_db"] == pytest.approx(20.0, abs=0.01)
    assert 50 < m["hf"]["pm_deg"] < 75 and 8 < m["hf"]["gm_db"] < 12
    assert 1 < m["lf"]["fc_hz"] < 10 and 1 < m["lf"]["f180_hz"] < m["lf"]["fc_hz"]
    assert m["lf"]["pm_deg"] > 45 and m["lf"]["gm_db"] > 10 and m["encirclements"] == 0
    mm = lg.margins(F, lg.LoopModel.variant("marginal").T(F))
    assert mm["verdict"] == "marginal" and mm["feedback_db"] == pytest.approx(24.0, abs=0.01)
    mu = lg.margins(F, lg.LoopModel.variant("unstable").T(F))
    assert mu["verdict"] == "poor" and mu["stable"] is False and mu["encirclements"] == 2
    mp = lg.margins(F, lg.LoopModel.variant("positive").measured_t(F))
    assert mp["polarity"] == "positive" and mp["swapped"]["verdict"] == "good"
    assert lg.LoopModel(feedback_db=26.0).k > lg.LoopModel().k
    assert lg.margins(F, lg.LoopModel(feedback_db=26.0).T(F))["feedback_db"] == \
        pytest.approx(26.0, abs=1e-3)


def test_measured_t_loading_error_and_correction():
    for m in (lg.LoopModel(), lg.LoopModel(r_load=None, cfb=220e-12)):
        e = m.measured_t(F) / m.T(F)
        band = F < 1e6
        assert np.max(np.abs(20 * np.log10(np.abs(e[band])))) < 0.3
        # the reading is high by (1 + Zs∥ZL/Zin), with Zin = Zfb + Rk
        tc = lg.correct_loading(m.measured_t(F), m.zs(F), m.z_load(F), m.rk, m.rfb, m.cfb, F)
        e = tc / m.T(F)
        assert np.max(np.abs(20 * np.log10(np.abs(e[band])))) < 0.03


def test_model_clip_helper():
    m = lg.LoopModel()
    vx = 0.5 * m.vy_clip / abs(m.measured_t([1e3])[0])
    t = np.arange(1000) / 1e6
    assert not m.clips(1e3, vx) and m.clips(1e3, 3 * vx)
    y = m.vy(1e3, 3 * vx, t)
    assert np.max(np.abs(y)) == pytest.approx(m.vy_clip)
    y1 = m.vy(1e3, vx, t)
    assert np.max(np.abs(y1)) == pytest.approx(0.5 * m.vy_clip, rel=0.01)
    # T is real and positive at mid-band: −Vy is in phase with Vx
    assert np.corrcoef(-y1, vx * np.cos(2 * np.pi * 1e3 * t))[0, 1] > 0.99


# --------------------------------------------------------------------------- #
# What-if
# --------------------------------------------------------------------------- #
def test_whatif_identities():
    f = F
    T = lg.LoopModel().T(f)
    assert np.allclose(lg.whatif_feedback(f, T, 220, 4.7e3, 100e-12), T, rtol=1e-14)
    assert np.allclose(lg.whatif_feedback(f, T, 220, 4.7e3, 100e-12, 4.7e3, 100e-12), T,
                       rtol=1e-14)
    t1 = lg.whatif_feedback(f, T, 220, 4.7e3, 0.0, cfb_new=220e-12)
    assert np.allclose(lg.whatif_feedback(f, t1, 220, 4.7e3, 220e-12, cfb_new=0.0), T)
    assert np.allclose(lg.whatif_step(f, T, 45e3, None, None), T)
    t2 = lg.whatif_step(f, T, 45e3, None, (4.7e3, 1e-9))
    assert np.allclose(lg.whatif_step(f, t2, 45e3, (4.7e3, 1e-9), None), T)
    zk = lg.z_k(f, 220.0)
    w = lg.whatif(f, T, zs=lg.LoopModel().zs(f), z_from=8.0, z_to=lg.load_z(f, 8.0, 1e-7),
                  zk=zk, rfb=4.7e3, cfb_new=100e-12, step_r=45e3, step_to=(4.7e3, 1e-9))
    assert np.allclose(w["T"], T * w["load"] * w["beta"] * w["step"])
    assert np.allclose(w["fwd"], w["load"] * w["step"])
    assert np.allclose(lg.whatif(f, T)["T"], T)
    with pytest.raises(ValueError):
        lg.whatif(f, T, z_to=8.0)
    li = lg.lead_info(220, 4.7e3, 220e-12)
    assert li["max_lead_deg"] == pytest.approx(66.1, abs=0.1)
    assert li["fp_hz"] == pytest.approx(li["fz_hz"] / li["beta0"])
    ph = np.degrees(np.angle(lg.beta(np.array([li["f_max_hz"]]), 220, 4.7e3, 220e-12)))[0]
    assert ph == pytest.approx(li["max_lead_deg"], abs=0.01)
    assert lg.cfb_start(4.7e3, 100e3) == pytest.approx(338.6e-12, rel=1e-3)


def test_step_network_fit_and_whatif():
    f = _grid(100, 2e6, 24)
    T = 10 / (1 + 1j * f / 2e5)
    r, rs, cs = 45e3, 4.7e3, 1e-9
    t_with = lg.whatif_step(f, T, r, None, (rs, cs))
    assert lg.fit_step_r(f, T, t_with, rs, cs) == pytest.approx(r, rel=1e-9)
    assert lg.fit_step_r(f, T, T, rs, cs) is None
    assert lg.fit_step_node(f, T, lg.whatif_step(f, T, r, None, (rs, cs), 30e-12), rs, cs) == \
        pytest.approx((r, 30e-12), rel=1e-9)
    # on the model: a step network added to a model without one; R and the node's C fitted
    m0 = lg.LoopModel(step=None, cp=30e-12)
    m1 = m0.with_(step=(rs, cs))
    t0, t1 = m0.T(f), m1.T(f)
    r_fit, c_fit = lg.fit_step_node(f, t0, t1, rs, cs)
    assert 40e3 < r_fit < 50e3                        # ≈ rl1 ∥ (rp + (µ+1)·Rk∥Rfb) = 45.6 kΩ
    assert c_fit == pytest.approx(30e-12, rel=0.05)
    for c_node, band, tol in ((0.0, f < 1e4, 0.5), (c_fit, f < 1e6, 0.05)):
        tp = lg.whatif_step(f, t0, r_fit, None, (rs, cs), c_node)
        assert np.max(np.abs(20 * np.log10(np.abs(tp[band] / t1[band])))) < tol
    # a changed network
    m2 = m0.with_(step=(10e3, 470e-12))
    tp = lg.whatif_step(f, t1, r_fit, (rs, cs), (10e3, 470e-12), c_fit)
    assert np.max(np.abs(20 * np.log10(np.abs(tp[f < 1e6] / m2.T(f)[f < 1e6])))) < 0.05


def test_load_whatif_is_exact_on_the_model():
    m = lg.LoopModel()
    t_open, t8 = m.with_(r_load=None).measured_t(F), m.measured_t(F)
    zs = lg.zs_from_two_loads(t_open, t8, 8.0)
    assert np.allclose(zs, m.zs(F), rtol=1e-9)
    for c in (0.1e-6, 0.47e-6, 2.2e-6):
        tp = lg.t_for_load(t_open, zs, lg.load_z(F, 8.0, c))
        assert np.allclose(tp, m.with_(c_load=c).measured_t(F), rtol=1e-9)
        tc = lg.t_for_load(t_open, zs, lg.Load(c=c).z(F))          # a capacitor alone
        assert np.allclose(tc, m.with_(r_load=None, c_load=c).measured_t(F), rtol=1e-9)
    zob = (10.0, 0.1e-6)
    tz = lg.t_for_load(t_open, zs, lg.Load(r=8.0, zobel=zob).z(F))
    assert np.allclose(tz, m.with_(zobel=zob).measured_t(F), rtol=1e-9)
    assert np.allclose(lg.t_for_load(t_open, zs, lg.OPEN), t_open)
    # from two loaded runs, without the open one
    t47 = m.with_(c_load=0.47e-6).measured_t(F)
    zs2, to2 = lg.zs_from_loads(t8, 8.0, t47, lg.load_z(F, 8.0, 0.47e-6))
    assert np.allclose(zs2, m.zs(F), rtol=1e-8) and np.allclose(to2, t_open, rtol=1e-8)
    # by-product: the closed-loop output impedance (Blackman)
    zo = lg.zout_closed(zs, t_open)
    band = F < 1e5
    assert np.allclose(zo[band], m.zout(F)[band], rtol=5e-3)


def test_cfb_whatif_against_model_truth():
    m = lg.LoopModel()
    t0 = m.T(F)
    j200, j1m = np.argmin(abs(F - 2e5)), np.argmin(abs(F - 1e6))
    for c in (100e-12, 220e-12, 470e-12):
        tp = lg.whatif_feedback(F, t0, m.rk, m.rfb, 0.0, cfb_new=c)
        t1 = m.with_(cfb=c).T(F)
        e = tp / t1
        assert abs(20 * np.log10(abs(e[j200]))) < 0.05 and abs(np.degrees(np.angle(e[j200]))) < 2
        assert abs(20 * np.log10(abs(e[j1m]))) < 0.6 and abs(np.degrees(np.angle(e[j1m]))) < 6.5
        a, b = lg.margins(F, t1)["hf"], lg.margins(F, tp)["hf"]
        assert -2.5 < b["pm_deg"] - a["pm_deg"] < 0.1             # pessimistic, by ≤ 2.5°
        assert abs(b["gm_db"] - a["gm_db"]) < 0.4


def test_closed_loop_prediction():
    m = lg.LoopModel()
    t0, h0 = m.T(F), m.closed_loop(F)
    band = F < 2e5
    for c in (100e-12, 220e-12):
        tp = lg.whatif_feedback(F, t0, m.rk, m.rfb, 0.0, cfb_new=c)
        e = h0 * lg.closed_loop_ratio(t0, tp) / m.with_(cfb=c).closed_loop(F)
        assert np.max(np.abs(20 * np.log10(np.abs(e[band])))) < 0.1
        assert np.max(np.abs(np.degrees(np.angle(e[band])))) < 1.0
    # a load change: the forward gain changes too (fwd)
    zs = m.zs(F)
    w = lg.whatif(F, t0, zs=zs, z_from=8.0, z_to=lg.load_z(F, 8.0, 0.1e-6))
    e = h0 * lg.closed_loop_ratio(t0, w["T"], w["fwd"]) / m.with_(c_load=0.1e-6).closed_loop(F)
    assert np.max(np.abs(20 * np.log10(np.abs(e[band])))) < 0.02
    assert np.max(np.abs(np.degrees(np.angle(e[band])))) < 0.1


def test_square_wave_prediction():
    m, c = lg.LoopModel(), 100e-12
    m1 = m.with_(cfb=c)
    t0 = m.T(F)
    tp = lg.whatif_feedback(F, t0, m.rk, m.rfb, 0.0, cfb_new=c)
    g = abs(m.closed_loop([1e3])[0])
    f0, n = 1e3, 4096
    t0s = -sa.EDGE_AT / f0
    y0 = sa.periodic_square(lambda x: m.closed_loop(np.maximum(x, 1e-3)) / g, f0, n * f0, n, t0s)
    y1 = sa.periodic_square(lambda x: m1.closed_loop(np.maximum(x, 1e-3)) / g, f0, n * f0, n, t0s)
    p = lg.predict_square(y0, 1 / f0, F, lg.closed_loop_ratio(t0, tp))
    assert np.max(np.abs(p["y"] - y1)) < 0.01 * np.ptp(y1)
    assert p["metrics"] is not None
    assert p["metrics"]["overshoot"] == pytest.approx(sa.square_metrics(y1, 1 / f0)["overshoot"],
                                                      abs=0.5)
    # no change: the same period back
    same = lg.predict_square(y0, 1 / f0, F, np.ones(len(F)), metrics=False)
    assert np.allclose(same["y"], y0) and same["metrics"] is None
    lo = lg.loop_only_square(F, t0, f0, n)
    assert len(lo) == n
    assert np.median(lo[n // 4:n // 2]) == pytest.approx(1.0, abs=0.03)       # high plateau
    assert np.median(lo[3 * n // 4:]) == pytest.approx(-1.0, abs=0.03)


def test_search_cfb_on_the_model():
    m = lg.LoopModel()
    t_open, t8 = m.with_(r_load=None).measured_t(F), m.measured_t(F)
    zs = lg.zs_from_two_loads(t_open, t8, 8.0)
    loads = [lg.Load(r=8.0), lg.Load(r=8.0, c=0.1e-6), lg.Load(r=8.0, c=0.47e-6), lg.Load()]
    s = lg.search_cfb(F, t_open, zs, m.rk, m.rfb, 0.0, loads)
    assert s["loads"] == ["8 Ω", "8 Ω ∥ 0.1 µF", "8 Ω ∥ 0.47 µF", "open"]
    assert len(s["values"]) == 26 and s["values"][0] == 0.0
    # without Cfb the model oscillates at 8 Ω ∥ 0.47 µF; a value near 150 pF fixes it
    assert s["current"]["worst"]["stable"] is False
    assert s["proposed"] is not None and 82e-12 <= s["proposed"] <= 270e-12
    best = s["proposed_row"]
    assert best["worst"]["stable"] and best["per_load"][0]["pm_hf_deg"] >= 45
    # the prediction agrees with the model at that value and load
    mt = lg.margins(F, m.with_(cfb=s["proposed"], c_load=0.47e-6).measured_t(F))
    assert mt["stable"] is True
    assert any(r["warnings"] for r in s["rows"])     # larger values cost gain margin
    # one measured T only
    s1 = lg.search_cfb(F, t8, None, m.rk, m.rfb, 0.0)
    assert s1["loads"] == ["as measured"] and s1["proposed"] is not None
    assert s1["proposed_row"]["per_load"][0]["pm_hf_deg"] >= 45
    none = lg.search_cfb(F, t8, None, m.rk, m.rfb, 0.0, pm_min=179)
    assert none["proposed"] is None and "No value" in none["reason"]


def test_compare_warns_when_the_resonance_rises():
    m = lg.LoopModel.variant("model2")
    f = _grid(0.05, 2e6, 48)
    t0 = m.T(f)
    c = lg.compare(f, t0, lg.whatif_feedback(f, t0, m.rk, m.rfb, 0.0, cfb_new=220e-12))
    # the proposal's toy: 220 pF lowers PM_HF from 118° to about 40° and GM from 6.4 to 3.7 dB
    assert c["before"]["hf"]["pm_deg"] == pytest.approx(117.6, abs=0.3)
    assert c["after"]["hf"]["pm_deg"] == pytest.approx(40.1, abs=1.0)
    assert c["warnings"] and "resonance" in c["warnings"][0]
    assert not lg.compare(f, t0, t0)["warnings"]


# --------------------------------------------------------------------------- #
# Loads, values, plot data
# --------------------------------------------------------------------------- #
def test_loads_and_speaker_curve():
    f = np.array([10.0, 100.0, 1e3, 1e5])
    assert np.all(np.isinf(lg.load_z(f)))
    assert np.allclose(lg.load_z(f, 8.0), 8.0)
    z = lg.load_z(f, 8.0, 1e-6, (10.0, 0.1e-6))
    y = 1 / 8.0 + 2j * np.pi * f * 1e-6 + 1 / (10 + 1 / (2j * np.pi * f * 0.1e-6))
    assert np.allclose(z, 1 / y)
    assert lg.Load(r=8.0, c=0.47e-6).label == "8 Ω ∥ 0.47 µF"
    assert lg.Load(c=2.2e-6).label == "2.2 µF alone" and lg.Load().label == "open"
    assert lg.Load(r=8, zobel=(10, 1e-7), name="x").label == "x"
    pts = [(20.0, 6.0 + 0j), (60.0, 30.0 + 5j), (1e3, 6.5 + 1j), (2e4, 20 * np.exp(0.9j))]
    curve = lg.speaker_curve(pts)
    zs = lg.speaker_z([p[0] for p in pts], curve)
    assert np.allclose(zs, [p[1] for p in pts])
    hi = lg.speaker_z([2e5], curve)[0]              # above the curve: |Z| ∝ f^(φ/90°)
    assert abs(hi) == pytest.approx(20 * 10 ** (math.degrees(0.9) / 90), rel=1e-6)
    assert np.angle(hi) == pytest.approx(0.9)
    assert np.allclose(lg.load_z([1e3], speaker=curve), 6.5 + 1j)


def test_e12_values():
    v = lg.e12_values()
    assert v[0] == 0.0 and v[1] == pytest.approx(10e-12) and v[-1] == pytest.approx(1e-9)
    assert len(v) == 26 and np.all(np.diff(v) > 0)
    assert 220e-12 in [round(x, 15) for x in v]


def test_nyquist_compressed():
    th = np.linspace(-3, 3, 50)
    z = lg.compress(np.exp(1j * th))
    assert np.allclose(np.abs(z), 1.0) and np.allclose(np.angle(z), th)
    assert lg.compress(-1.0) == pytest.approx(-1.0)
    f = _grid(0.1, 5e6, 24)
    T = t_an(f)
    m = lg.margins(f, T)
    d = lg.nyquist_compressed(T, ms=m["ms"])
    assert d["minus1"] == (-1.0, 0.0) and np.allclose(np.hypot(*d["unit"]), 1.0)
    # at the crossovers the mapped curve lies on the unit circle
    for x in m["crossovers"]:
        tz = lg.interp_t(f, T, [x["f_hz"]])
        assert abs(lg.compress(tz)[0]) == pytest.approx(1.0, abs=1e-3)
    # the 1/Ms circle touches the curve (mapped), and stays clear of it elsewhere
    circ = d["ms_circle"][0] + 1j * d["ms_circle"][1]
    dmin = np.min(np.abs(circ[:, None] - (d["x"] + 1j * d["y"])[None, :]))
    assert dmin < 0.02
    rings = dict(d["rings"])
    assert rings[20.0] == pytest.approx(math.log2(11.0))
    assert lg.nyquist_compressed(T)["ms_circle"] is None


def test_nichols_and_contours():
    f = _grid(1, 1e6)
    T = t_an(f)
    ph, db = lg.nichols(T, f)
    assert ph[np.argmin(abs(f - 1e3))] == pytest.approx(np.degrees(np.angle(T[np.argmin(
        abs(f - 1e3))])), abs=1e-9)
    assert np.allclose(db, 20 * np.log10(np.abs(T)))
    c = lg.nichols_contours()
    assert set(c) == {0.0, 1.0, 3.0, 6.0}
    for mdb, curves in c.items():
        assert len(curves) == 2
        for p, g in curves:
            t = 10 ** (g / 20) * np.exp(1j * np.radians(p))
            assert np.allclose(20 * np.log10(np.abs(t / (1 + t))), mdb, atol=1e-6)
    p, g = c[6.0][0]
    assert np.min(np.abs(p + 180)) < 1
    assert g.min() == pytest.approx(20 * math.log10(2 / 3), abs=0.01)


def test_interp_t():
    f = _grid(1, 1e6, 24)
    T = t_an(f)
    fn = np.array([0.5, 1e3, 3.3e4, 2e6])
    v = lg.interp_t(f, T, fn, outside=1.0)
    assert v[0] == 1.0 and v[-1] == 1.0
    assert v[1] == pytest.approx(t_an([1e3])[0], rel=1e-3)
    assert v[2] == pytest.approx(t_an([3.3e4])[0], rel=2e-3)


# ---- closed-loop wirings: series injection and the divider foot ----
@pytest.mark.parametrize("name", ["default", "unstable", "open", "model2"])
def test_closed_loop_wirings_read_the_true_t(name):
    """Series injection (−Vy/Vx) and the divider foot (X = −H·Zk/Zfb, T = X/(1 − X)) read the
    true T with the loop closed: within 0.05 dB / 0.5° wherever |T| is above −15 dB. Further
    below, towards the OPT resonance, series injection drifts (0.13 dB / 1° at −19 dB, the
    rising Zs against Rfb's input) and both meet the passive path through Rfb into Zs."""
    m = lg.LoopModel.variant(name)
    T = m.T(F)
    band = np.abs(T) > 10 ** (-15 / 20)
    for t in (m.series_t(F), lg.t_from_foot(m.foot_h(F), m.rk, lg.z_fb(F, m.rfb, m.cfb))):
        e = t[band] / T[band]
        assert np.max(np.abs(20 * np.log10(np.abs(e)))) < 0.05, name
        assert np.max(np.abs(np.degrees(np.angle(e)))) < 0.5, name
    # the margins are the same as from the true T
    mt, ms = lg.margins(F, T), lg.margins(F, m.series_t(F))
    for side in ("hf", "lf"):
        if mt[side]["pm_deg"] is not None:
            assert ms[side]["pm_deg"] == pytest.approx(mt[side]["pm_deg"], abs=0.2)


def test_series_injection_voltages():
    """Vx − Vy is the injected 1 V; with |T| ≫ 1 nearly all of it appears at the output
    (Vy ≈ −Vinj·T/(1 + T)) and Vx ≈ Vinj/(1 + T) is small."""
    m = lg.LoopModel()
    vx, vy = m.series_xy([1e3])
    assert complex(vx[0] - vy[0]) == pytest.approx(1.0)
    T = m.T([1e3])[0]
    assert abs(vy[0]) == pytest.approx(abs(T / (1 + T)), rel=1e-3)
    assert abs(vx[0]) == pytest.approx(abs(1 / (1 + T)), rel=1e-2)


def test_t_from_foot_formula_and_its_sensitivity():
    """t_from_foot inverts H = −(Zfb/Zk)·T/(1 + T); an error e in Zk/Zfb moves T by about
    |1 + T|·e: small at the crossover, large where |T| ≫ 1."""
    zk, zfb = 220.0, 4700.0
    for T in (10.0, 1.0 * np.exp(-1j * 2.0), 0.1j):
        H = -(zfb / zk) * T / (1 + T)
        assert complex(lg.t_from_foot(H, zk, zfb)) == pytest.approx(T)
        t1 = complex(lg.t_from_foot(H, zk * 1.01, zfb))
        assert abs(t1 / T - 1) == pytest.approx(abs(1 + T) * 0.01, rel=0.15)
