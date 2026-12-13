"""Review 2026-12 fixes: B10 (device gain at the harmonics), B12 (record length at low
frequencies), B14 (one capture, multiple testing). Synthetic signals and FakeScope only."""
import cmath
import math
import os

import numpy as np
import pytest

from diana import config, engine as E, runner as R
from diana.scope import FakeScope as _FakeScope, choose_rate


class FakeScope(_FakeScope):
    """FakeScope without the simulated capture time (records of 1-2 s here)."""
    def start(self):
        self._pending = True
        self._t_ready = 0.0

FS = 48828.125
N = 8192


# --------------------------------------------------------------------------- #
# B10: a device whose response is not flat at the harmonics
# --------------------------------------------------------------------------- #
def _hp(f, fc):
    u = 1j * f / fc
    return u / (1 + u)


def _filtered_pair(rng, f, src, resp, amp=0.8, noise=2e-6, fs=FS, n=N):
    """A = source (fundamental + src harmonics); B = A through a linear device with the complex
    response resp(f) (no distortion of its own)."""
    t = np.arange(n) / fs
    th = rng.uniform(0, 2 * math.pi)
    comps = [(1, 1.0, 0.0)] + [(k, 10 ** (d / 20), p) for k, (d, p) in src.items()]
    A = sum(r * np.cos(k * (2 * math.pi * f * t + th) + p) for k, r, p in comps) * amp
    B = sum(r * abs(resp(k * f)) * np.cos(k * (2 * math.pi * f * t + th) + p + cmath.phase(resp(k * f)))
            for k, r, p in comps) * amp
    return A + rng.normal(0, noise, n), B + rng.normal(0, noise, n)


def _pair_avg(n_caps, f, src, resp, rel_gains=None, K=6, seed=1):
    rng = np.random.default_rng(seed)
    acc = E.PairAccumulator()
    for _ in range(n_caps):
        A, B = _filtered_pair(rng, f, src, resp)
        acc.add(E.analyse_pair(A, B, K=K, fs=FS, rel_gains=rel_gains), FS)
    return acc.results("measured" if rel_gains is not None else "auto")


def test_b10_engine_measured_gains_remove_false_harmonics():
    """20 Hz coupling high-pass tested at 250 Hz, source H2 -60 / H3 -65 dBc: the flat-gain
    model reports device harmonics that are not there; the measured G(kf)/G(f) removes them."""
    f = 250.3
    src = {2: (-60.0, 0.4), 3: (-65.0, 1.1)}

    def resp(x):
        return _hp(x, 20.0)
    flat = _pair_avg(16, f, src, resp)
    h = flat["harmonics"]
    assert h[1]["found"] and h[1]["level_db"] > -82, h[1]["level_db"]      # false H2
    rel = np.array([resp(k * f) / resp(f) for k in range(1, 7)])
    meas = _pair_avg(16, f, src, resp, rel_gains=rel)
    hm = meas["harmonics"]
    assert meas["basis"] == "measured" and meas["polarity"] == +1
    assert not any(x["found"] for x in hm[1:]), [(x["k"], x["level_db"]) for x in hm[1:]]
    assert hm[1]["level_db"] < -120, hm[1]["level_db"]
    print(f"\n[B10] H2 with the flat model {h[1]['level_db']:.1f} dB (found), with the measured "
          f"gain {hm[1]['level_db']:.1f} dB (not found)")


def test_b10_model_gains_fallback_and_tone_pair():
    G1 = 2.0 * cmath.exp(-1j * 0.3)
    rel = np.array([1.0, 0.9 * cmath.exp(-0.5j), np.nan])
    gk, meas = E.model_gains(G1, 4, rel)
    flat = E.flat_gains(G1, 4, +1)
    assert abs(gk[0] - G1) < 1e-12 and abs(gk[1] - G1 * rel[1]) < 1e-12
    assert abs(gk[2] - flat[2]) < 1e-12 and abs(gk[3] - flat[3]) < 1e-12      # unknown -> flat
    assert list(meas) == [True, True, False, False]
    # an inverting device: the flat fallback takes the polarity from G1's phase
    gk, _ = E.model_gains(-G1, 3)
    assert np.allclose(gk, E.flat_gains(-G1, 3, -1))
    # tone_pair: ratio of a non-coherent tone of known frequency, short record
    rng = np.random.default_rng(3)
    n, f = 1024, 1234.567
    w = 2 * math.pi * f / FS
    t = np.arange(n)
    G = 0.7 * cmath.exp(1j * 0.9)
    xa = 0.3 * np.cos(w * t + 0.2) + 0.05 + rng.normal(0, 1e-5, n)
    xb = 0.3 * abs(G) * np.cos(w * t + 0.2 + cmath.phase(G)) - 0.02 + rng.normal(0, 1e-5, n)
    cA, cB = E.tone_pair(xa, xb, w)
    assert abs(cB / cA - G) < 1e-4 and abs(abs(cA) - 0.3) < 1e-3


def _ref_run(dev, n, f=250.0, K=5, NN=8192, seed=7, **kw):
    sc = FakeScope(device=dev, seed=seed)
    run = R.Runner(sc)
    steps = []
    run.progress = steps.append
    run.begin(R.AnaSettings(reference=True, channel=1, gen_freq=f, K=K, N=NN, **kw))
    got = 0
    for _ in range(3 * n):
        sc.start()
        got += run.process(sc.fetch())
        if got >= n:
            break
    return run, run.results(), steps


def test_b10_runner_measures_gain_and_false_h2_disappears():
    """FakeScope device with a 20 Hz coupling high-pass, 250 Hz: review B10's case."""
    dev = dict(G=1.0, hp_hz=20.0)
    run0, r0, _ = _ref_run(dev, 24, measure_gains=False)
    run1, r1, steps = _ref_run(dev, 24)
    h0, h1 = r0["harmonics"][1], r1["harmonics"][1]
    # flat model: a false H2 around -90 dB, "found"
    assert h0["found"] and h0["level_db"] > -95, h0["level_db"]
    # measured gain: the gain steps were shown, the gains match the simulated device
    assert r1["gains_measured"] and r1["basis"] == "measured"
    assert len(steps) == run1.gain_info["K"] == 5 and "H2" in steps[1]
    f0 = run1.cur["gf"]
    true = np.array([run1.scope.response(k * f0) for k in range(1, 6)])
    assert np.max(np.abs(run1.gains - true / true[0])) < 2e-3
    assert r1["device_gains"][1]["measured"]
    # what is left of H2 is the HS3 reference input's own front-end H2 (-82 dB re its
    # fundamental) times the device's phase change, ~-101 dB: >= 8 dB below the false one
    assert h1["level_db"] < h0["level_db"] - 8, (h0["level_db"], h1["level_db"])
    assert not r1["harmonics"][2]["found"], r1["harmonics"][2]["level_db"]   # H3 was false too
    assert any("device gain measured" in x for x in r1["hints"])
    print(f"\n[B10] FakeScope 20 Hz HP at 250 Hz: H2 flat model {h0['level_db']:.1f} dB, measured "
          f"gain {h1['level_db']:.1f} dB; gain steps took {run1.gain_info['secs']:.2f} s")


def test_b10_no_generator_or_option_off_uses_flat_model():
    run, r, steps = _ref_run(dict(G=1.0), 3, measure_gains=False)
    assert run.gains is None and not steps and not r["gains_measured"]
    assert any("not measured" in x for x in r["hints"])
    # switching the option on while running measures the gain (restart)
    s = run.s
    from dataclasses import replace
    msg = run.update_settings(replace(s, measure_gains=True))
    assert run.gains is not None and "gain" in msg


def test_b10_csv_has_gain_columns(tmp_path):
    run, r, _ = _ref_run(dict(G=1.0, hp_hz=20.0), 4)
    p = os.path.join(tmp_path, "ref.csv")
    R.export_csv(r, p)
    text = open(p, encoding="utf-8").read()
    assert "gain_used_dB" in text and ",measured" in text and "gain_at_harmonics,measured" in text
    assert "THD+N_dB_output_total" in text and "device only" in text


# --------------------------------------------------------------------------- #
# B12: records at low frequencies
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("NN", [4096, 16384, 65536])
def test_b12_auto_rate_keeps_records_short(NN):
    fm = config.SAMPLE_RATE_MAX
    for f in (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 250.0, 1000.0):
        for K in (5, 23):
            res, fs = choose_rate(f, K, NN, fm)
            T = NN / fs
            periods = f * T
            k = math.log2(fm[res] / fs)
            assert abs(k - round(k)) < 1e-9                          # still on the 2^k grid
            assert periods >= config.AUTO_MIN_PERIODS - 1e-9, (f, K, periods)
            if f >= 2 * config.AUTO_MIN_PERIODS / config.RECORD_MAX_S:
                assert T <= config.RECORD_MAX_S + 1e-9, (f, K, NN, T)
            else:                                                   # < 5 Hz: 10-20 periods
                assert periods <= 2 * config.AUTO_MIN_PERIODS + 1e-9, (f, periods)
            assert fs >= 2.0 * K * f                                 # harmonics still covered
    # review B12's cases: 20 Hz / K = 5 took 43 s per capture, 1 Hz 344 s
    assert 16384 / choose_rate(20.0, 5, 16384, fm)[1] <= 2.0
    assert 16384 / choose_rate(1.0, 23, 16384, fm)[1] <= 20.0


def test_b12_low_frequency_measures():
    sc = FakeScope(seed=12)
    run = R.Runner(sc)
    run.begin(R.AnaSettings(gen_freq=20.0, K=5, N=4096, auto_range=False, range_v=2.0))
    assert run.cur["N"] / run.cur["fs"] <= config.RECORD_MAX_S
    got = 0
    for _ in range(8):
        sc.start()
        got += run.process(sc.fetch())
    r = run.results()
    assert got >= 3 and abs(r["freq"] - 20.0) < 0.5 and r["thd_db"] < -60


# --------------------------------------------------------------------------- #
# B14: one capture, many harmonics tested
# --------------------------------------------------------------------------- #
def test_b14_one_capture_is_not_tested():
    rng = np.random.default_rng(14)
    t = np.arange(4096)
    acc = E.Accumulator()
    x = np.cos(2 * math.pi * 101 * t / 4096) + rng.normal(0, 1e-4, 4096)
    acc.add(E.analyse_coherent(x, 101, K=10), FS)
    r = acc.results()
    assert r["n"] == 1 and r["noise_unknown"]
    assert not any(h["found"] for h in r["harmonics"][1:])
    assert not any(h["tested"] for h in r["harmonics"]) and r["harmonics"][0]["found"]
    acc.add(E.analyse_coherent(x + rng.normal(0, 1e-4, 4096), 101, K=10), FS)
    r = acc.results()
    assert all(h["tested"] for h in r["harmonics"]) and not r["noise_unknown"]


def test_b14_one_capture_csv_marks_untested(tmp_path):
    sc = FakeScope(seed=15)
    run = R.Runner(sc)
    run.begin(R.AnaSettings(K=5, N=4096))
    while run.acc.n < 1:
        sc.start()
        run.process(sc.fetch())
    r = run.results()
    p = os.path.join(tmp_path, "one.csv")
    R.export_csv(r, p)
    lines = open(p, encoding="utf-8").read().splitlines()
    i = next(j for j, ln in enumerate(lines) if ln.startswith("harmonic,"))
    rows = lines[i + 2:i + 2 + 4]                          # H2..H5
    assert lines[i + 1].endswith(",1") and all(ln.endswith(",?") for ln in rows), rows
    with pytest.raises(ValueError):
        R.export_csv(None, p)


def _false_find_rate(n, K, trials, bonferroni, seed=0):
    """Pure noise at H2..HK: how often does at least one harmonic come out 'found'?"""
    rng = np.random.default_rng(seed)
    z = (rng.normal(size=(trials, n, K)) + 1j * rng.normal(size=(trials, n, K))) * 1e-6
    z[:, :, 0] = 1.0                                    # the fundamental
    hits = 0
    for i in range(trials):
        sa, sp = z[i].sum(0), (np.abs(z[i]) ** 2).sum(0)
        if bonferroni:
            h = E.harmonic_stats(sa, sp, n, 1.0)
            hits += any(x["found"] for x in h[1:])
        else:                                            # the old rule: p = 0.001 per harmonic
            m, var = sa / n, np.maximum(0, (sp / n - np.abs(sa / n) ** 2) * n / (n - 1)) / n
            hits += bool(np.any(np.abs(m[1:]) ** 2 > E.margin(n) * var[1:]))
    return hits / trials


def test_b14_bonferroni_false_harmonics():
    """23 harmonics (22 tests) per update: the old per-harmonic p = 0.001 gives a false harmonic
    in ~2 % of the updates (flicker); shared over the harmonics it is <= 0.1 %."""
    assert E.margin(8, 22) > E.margin(8) and E.margin(8, 1) == E.margin(8)
    old = _false_find_rate(8, 23, 4000, False)
    new = _false_find_rate(8, 23, 4000, True)
    print(f"\n[B14] false-harmonic updates, 8 captures, H2-H23: {100 * old:.2f} % per-harmonic "
          f"test, {100 * new:.3f} % Bonferroni")
    assert 0.01 < old < 0.04, old
    assert new <= 0.003, new
