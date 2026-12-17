"""Output stage under drive, the analysis (drive_analysis.py), checked against the two-tube
model PushPullModel (3/2-power law, fixed bias): a gm mismatch hidden at idle shows as dynamic
imbalance, the conduction angle and class-A limit match the model's exact values, a known
bias shift is read, the fold is coherent, and the power estimates and verdict behave.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402

import drive_analysis as da                                           # noqa: E402

FS, N = 97656.25, 65536
R = 10.0


def record(model, vgen, f, t0=0.0, noise=0.0, seed=1):
    t = t0 + np.arange(N) / FS
    ia, ib = model.currents(vgen, f, t)
    rng = np.random.default_rng(seed)
    return ia * R + rng.normal(0, noise, N), ib * R + rng.normal(0, noise, N)


def idle_of(model, f):
    va, vb = record(model, 0.0, f)
    return da.idle_reading(va, vb, R, R)


def measure(model, vgen, f=None, **kw):
    f = f or da.coherent_freq(1000.0, FS, N)
    idle = idle_of(model, f)
    va, vb = record(model, vgen, f, **kw)
    m = da.step_metrics(va, vb, FS, f, R, R, idle, turns=model.turns, load=model.load)
    m["power"], m["power_limit"] = da.power(m, model.gain(), vgen, model.load)
    return m, idle


def test_coherent_freq_odd_periods_and_full_fold():
    for f in (40.0, 1000.0, 10000.0):
        fc = da.coherent_freq(f, FS, N)
        k = fc * N / FS
        assert abs(k - round(k)) < 1e-9 and round(k) % 2 == 1
        assert abs(fc - f) <= FS / N               # within one bin
        # every bin of the fold gets samples: the folded sine equals the sine
        t = np.arange(N) / FS
        y = da.fold(np.sin(2 * np.pi * fc * t), FS, fc)
        x = (np.arange(da.FOLD_BINS) + 0.5) / da.FOLD_BINS
        assert np.max(np.abs(y - np.sin(2 * np.pi * x))) < 0.02


def test_gm_mismatch_hidden_at_idle_shows_under_drive():
    model = da.PushPullModel(idle=(0.035, 0.035), k_ratio_b=0.9)
    m, idle = measure(model, 0.1)
    assert abs(idle["i_a"] - idle["i_b"]) < 1e-5            # equal idle currents
    gm_ratio = (model.k_b * model.g0_b ** 0.5) / (model.k_a * model.g0_a ** 0.5)
    assert m["ac_balance_pct"] == pytest.approx(100 * (gm_ratio - 1), abs=0.6)
    assert m["ac_balance_pct"] < -5
    # matched tubes: no imbalance, (almost) no H2 in the difference current
    m0, _ = measure(da.PushPullModel(idle=(0.035, 0.035)), 0.1)
    assert abs(m0["ac_balance_pct"]) < 0.2
    assert m0["h2_pct"] < 0.05
    assert m["h2_pct"] > 5 * m0["h2_pct"]


def test_verdict_names_the_weak_tube():
    model = da.PushPullModel(idle=(0.035, 0.035), k_ratio_b=0.8)
    pts = []
    idle = None
    for v in (0.05, 0.1, 0.2):
        m, idle = measure(model, v)
        pts.append(m)
    text = " ".join(t for _, t in da.verdict(pts, idle))
    assert "Tube B (CH2) gives" in text and "weak or mismatched" in text
    model_a = da.PushPullModel(idle=(0.035, 0.035), k_ratio_b=1 / 0.8)
    pts = [measure(model_a, v)[0] for v in (0.05, 0.1, 0.2)]
    text = " ".join(t for _, t in da.verdict(pts, idle))
    assert "Tube A (CH1) gives" in text


def test_conduction_angle_and_class_a_limit_match_the_model():
    model = da.PushPullModel()
    f = da.coherent_freq(1000.0, FS, N)
    pts = []
    for v in np.geomspace(0.05, 1.0, 14):
        m, idle = measure(model, float(v), f=f)
        cut = max(da.CUT_FRACTION * idle["i_b"], da.CUT_MIN_A)
        exact = model.conduction_b(float(v), cut)
        assert m["cond_b"] == pytest.approx(exact, abs=2.0)
        pts.append(m)
    lim, kind = da.class_a_limit(pts)
    assert kind == "limit"
    # exact: tube B cuts off once the grid swing exceeds g0 minus the cut-off level
    cut = max(da.CUT_FRACTION * model.idle[1], da.CUT_MIN_A)
    v_edge = model.g0_b - (cut / model.k_b) ** (2 / 3)
    vgen = math.atanh(v_edge / model.v_clip) * model.v_clip / model.grid_gain
    m_edge, _ = measure(model, vgen, f=f)
    assert lim == pytest.approx(m_edge["power"], rel=0.25)
    # all in class A / none in class A
    assert da.class_a_limit(pts[:2])[1] == "above"
    assert da.class_a_limit(pts[-2:])[1] == "below"
    assert da.class_a_limit([]) == (None, None)


def test_known_bias_shift_is_read():
    plain = da.PushPullModel()
    shifted = da.PushPullModel(bias_shift=0.004)
    v = 0.6
    f = da.coherent_freq(1000.0, FS, N)
    m0, idle0 = measure(plain, v, f=f)
    m1, idle1 = measure(shifted, v, f=f)
    t = np.arange(N) / FS
    truth = [float(np.mean(x)) for x in shifted.currents(v, f, t)]
    assert m1["mean_a"] == pytest.approx(truth[0], rel=1e-3)
    assert m1["mean_b"] == pytest.approx(truth[1], rel=1e-3)
    assert m1["shift_a"] < m0["shift_a"]
    # a large shift makes the mean current fall below idle: the verdict says so
    big = da.PushPullModel(bias_shift=0.04)
    pts = [measure(big, x, f=f)[0] for x in (0.1, 0.3, 0.6)]
    assert pts[-1]["shift_a_pct"] < -30
    text = " ".join(t for _, t in da.verdict(pts, measure(big, 0.1, f=f)[1]))
    assert "mean current falls" in text


def test_alignment_same_for_every_start_phase():
    model = da.PushPullModel(k_ratio_b=0.9)
    f = da.coherent_freq(1000.0, FS, N)
    a = measure(model, 0.4, f=f, t0=0.0)[0]
    b = measure(model, 0.4, f=f, t0=0.000377)[0]
    assert np.max(np.abs(a["cycle_a"] - b["cycle_a"])) < 0.01 * np.max(a["cycle_a"])
    # tube A peaks in the first half of the period, B in the second
    assert 45 <= np.argmax(a["cycle_a"]) * 360 / da.FOLD_BINS <= 135
    assert 225 <= np.argmax(a["cycle_b"]) * 360 / da.FOLD_BINS <= 315
    # the metrics do not depend on the phase either
    for k in ("ac_balance_pct", "h2_pct", "mean_a"):
        assert a[k] == pytest.approx(b[k], rel=1e-3, abs=1e-3)
    for k in ("cond_a", "cond_b"):                      # 1° bins
        assert a[k] == pytest.approx(b[k], abs=1.5)


def test_phase_error_and_in_phase():
    m, _ = measure(da.PushPullModel(phase_deg=4.0), 0.1)
    assert m["phase_err_deg"] == pytest.approx(4.0, abs=0.2)
    assert not da.in_phase(m)
    # one shared resistor read twice: both channels the same signal
    model = da.PushPullModel()
    f = da.coherent_freq(1000.0, FS, N)
    t = np.arange(N) / FS
    ia, ib = model.currents(0.2, f, t)
    v = (ia + ib) * R
    idle = da.idle_reading(v, v, R, R)
    va = v + 0.002 * np.sin(2 * np.pi * f * t)          # an AC unbalance in phase
    m = da.step_metrics(va, va, FS, f, R, R, idle)
    assert da.in_phase(m)


def test_power_estimates_agree_at_small_signal_and_limit_is_the_larger():
    model = da.PushPullModel()
    m, _ = measure(model, 0.05)
    p_gain = da.power_gain(model.gain(), 0.05, model.load)
    assert m["p_ct"] == pytest.approx(p_gain, rel=0.03)
    shown, lim = da.power(m, model.gain(), 0.05, model.load)
    assert shown == m["p_ct"] and lim == max(m["p_ct"], p_gain)
    # near clipping the gain over-estimates: shown follows the currents, the limit the gain
    m, _ = measure(model, 1.0)
    shown, lim = da.power(m, model.gain(), 1.0, model.load)
    assert shown == m["p_ct"] and lim > 1.5 * shown
    # only the gain, only the turns, neither
    assert da.power({"p_ct": None}, 30, 0.1, 8)[0] == pytest.approx((3.0) ** 2 / 16)
    assert da.power({"p_ct": 2.0}, None, None, 8) == (2.0, 2.0)
    assert da.power({"p_ct": None}, None, 0.1, 8) == (None, None)


def test_formatting():
    assert da.fmt_w(None) == "–" and da.fmt_w(float("nan")) == "–"
    assert da.fmt_w(25.3) == "25 W" and da.fmt_w(2.34) == "2.3 W"
    assert da.fmt_w(0.12) == "120 mW" and da.fmt_w(0.0021) == "2.1 mW"
    assert da.fmt_ma(0.0352) == "35.2 mA" and da.fmt_ma(None) == "–"
