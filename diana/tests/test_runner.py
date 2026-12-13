"""Headless measurement-loop tests with FakeScope."""
import os
from dataclasses import replace

import pytest

from diana import runner as R
from diana.scope import FakeScope


def _run(scope, s, n):
    run = R.Runner(scope)
    run.begin(s)
    got = 0
    for _ in range(n * 3):
        scope.start()
        fr = scope.fetch()
        got += run.process(fr)
        if got >= n:
            break
    return run, run.results()


def test_loopback_single_channel_path_a():
    run, r = _run(FakeScope(seed=1), R.AnaSettings(K=15, N=8192), 12)
    assert r["path"].startswith("A")
    assert run.cur["ranges"][0] == 2.0                      # 1 V peak -> 2 V range (60 % rule)
    assert -76 < r["thd_db"] < -68, r["thd_db"]
    assert r["harmonics"][1]["found"] and r["clipped_n"] == 0
    assert abs(r["fund_vrms"] - 0.7071) < 0.01


@pytest.mark.parametrize("measure_gains,basis", [(False, "phase"), (True, "measured")])
def test_reference_mode_with_device(measure_gains, basis):
    dev = dict(G=2.0, lag_deg=30.0, harm={3: (-80.0, 0.2)})
    s = R.AnaSettings(K=9, N=8192, reference=True, channel=1, measure_gains=measure_gains)
    run, r = _run(FakeScope(device=dev, seed=2), s, 16)
    assert abs(r["gain"] - 2.0) < 0.01 and r["polarity"] == +1 and r["basis"] == basis
    assert abs(r["harmonics"][2]["level_db"] - (-80)) < 1.0, r["harmonics"][2]["level_db"]
    # the source's H2 (-72 dBc) is cancelled in the device column
    assert r["harmonics"][1]["level_db"] < -84, r["harmonics"][1]["level_db"]
    assert r["source"]["harmonics"][1]["level_db"] > -74


def test_clipping_counted_and_auto_range_recovers():
    s = R.AnaSettings(K=9, N=4096, auto_range=False, range_v=0.4)
    run, r = _run(FakeScope(seed=3), s, 3)
    assert r is None and run.clipped >= 3                   # every capture clipped, none used
    s = replace(s, auto_range=True)
    run = R.Runner(FakeScope(seed=3))
    run.begin(s)
    run.hw = replace(run.hw, ranges=(0.4, 0.4))            # force a clipping range mid-run
    run.cur = run.scope.configure(run.hw)
    for _ in range(12):
        run.scope.start()
        run.process(run.scope.fetch())
    assert run.cur["ranges"][0] >= 2.0 and run.acc.n > 0 and "raised" in run.restart_reason


def test_settings_change_drop_logic():
    sc = FakeScope(seed=4)
    run = R.Runner(sc)
    s = R.AnaSettings(K=9, N=4096)
    run.begin(s)
    for _ in range(4):
        sc.start()
        run.process(sc.fetch())
    n0 = run.acc.n
    assert n0 >= 3
    msg = run.update_settings(replace(s, band=20000.0))     # analysis only: no drop
    assert "analysis" in msg and run.acc.n == 0 and run.drop == 0
    msg = run.update_settings(replace(s, band=20000.0, gen_freq=2000.0))   # hardware: drop next
    assert run.drop == 1
    sc.start()
    assert not run.process(sc.fetch())                       # dropped
    sc.start()
    assert run.process(sc.fetch())


def test_export_csv(tmp_path):
    run, r = _run(FakeScope(seed=5), R.AnaSettings(K=9, N=4096, band=20000.0), 6)
    p = os.path.join(tmp_path, "x.csv")
    R.export_csv(r, p)
    text = open(p).read()
    assert "THD_dB," in text and "harmonic,frequency_Hz" in text and "phase_bin" in text
    assert "inf" not in text.lower() and "nan" not in text.lower()
    s = R.AnaSettings(K=7, N=4096, reference=True)
    run, r = _run(FakeScope(device=dict(G=1.0), seed=6), s, 6)
    R.export_csv(r, p)
    assert "polarity_basis," in open(p).read()


def test_auto_rate_on_binary_grid_at_every_resolution():
    """Review B11: the Auto rate is max / 2^k at 16, 14 and 12 bit, the slowest that
    covers the K harmonics, so a coherent generator frequency can be found."""
    import math
    from diana import config
    from diana.scope import choose_rate
    fm = config.SAMPLE_RATE_MAX
    for f, want_res in ((1e3, 16), (5e3, 14), (10e3, 14), (20e3, 14), (100e3, 12)):
        res, fs = choose_rate(f, 23, 16384, fm)
        assert res == want_res, (f, res)
        k = math.log2(fm[res] / fs)
        assert abs(k - round(k)) < 1e-9, (f, fs)                 # on the 2^k grid
        need = 2.0 * 23 * f / (1 - 4.0 / 16384) * 1.02
        assert fs >= need or fs == fm[res]                       # covers the harmonics ...
        assert fs / 2 < need                                     # ... and is the slowest
