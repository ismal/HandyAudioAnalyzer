"""Eighth review, gain test (amp_tab.GainWorker):
AMP8-1: the 1 W stage terminates for an amplifier that compresses or clips below the
target (bounded re-levels, capped raises, "Output compresses/clips" stop);
AMP8-2: a NaN gain (stereo trigger failure) is an invalid capture: bounded retries, then
a stop; never a raise after it, never set_amplitude(nan); the table survives it;
AMP8-3: Max. output power <= 1 W with a gain that rises with level: the point lowered
for the power limit is accepted and the loop is bounded.

Synthetic measure_point models and Simulate only: the HS3 is never opened.
"""

import math
import os
import sys
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _cfg(**kw):
    cfg = SimpleNamespace(freq=1000.0, level_rms=0.01, at_1w=True, load=8.0,
                          max_power=15.0, gen_limit=12.0, mains=50.0, simulate=True,
                          sim_gain=20.0, f_act=1000.0, resolution=16)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _setup(monkeypatch, cfg, model, cap=60):
    """GainWorker with a synthetic measure_point: model(pk) -> dict overrides or a gain.
    Records every drive measured and every amplitude set on the (simulated) device."""
    import amp_tab
    w = amp_tab.GainWorker(cfg)
    monkeypatch.setattr(amp_tab, "wait", lambda *a, **k: None)
    drives, amps = [], []

    def measure(dev, f, args, rng):
        drives.append(args.amplitude)
        if len(drives) > cap:
            raise AssertionError("the gain test did not terminate")
        out = model(args.amplitude, len(drives))
        if not isinstance(out, dict):
            db = 20.0 * math.log10(out) if out > 0 else float("nan")
            out = dict(gain_db=db, gain2_db=db)
        r = dict(phase_deg=0.0, phase2_deg=0.0, clip_ch1=False, clip_ch2=False, freq_hz=f)
        r.update(out)
        return r

    monkeypatch.setattr(amp_tab.bode_hs3, "measure_point", measure)
    orig_set = amp_tab.bode_hs3.Simulated.set_amplitude

    def set_amplitude(self, a):
        amps.append(a)
        return orig_set(self, a)

    monkeypatch.setattr(amp_tab.bode_hs3.Simulated, "set_amplitude", set_amplitude)
    steps, statuses, failed = [], [], []
    w.step.connect(steps.append)
    w.status.connect(statuses.append)
    w.failed.connect(failed.append)
    return w, SimpleNamespace(drives=drives, amps=amps, steps=steps, statuses=statuses,
                              failed=failed)


def _tanh_amp(vc, g=20.0):
    """Amplifier with gain g that clips softly at vc V pk output."""
    return lambda pk, n: vc * math.tanh(g * pk / vc) / pk


# --------------------------------------------------------------------------- #
# AMP8-1
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("vc", [3.35, 3.99, 5.0])
def test_amp8_1_clipping_amp_stops_with_compression_message(monkeypatch, vc):
    """Clipping at 0.7 W (3.35 V pk), 0.99 W (3.99 V pk) or strongly compressing (5 V pk)
    into 8 ohm: the stage drove up to 11.2-12 V pk in 24-1,170 measurements. It must stop
    in a few, never far above the 1 W drive, and keep the last point under its real
    power."""
    import amp_tab
    w, rec = _setup(monkeypatch, _cfg(), _tanh_amp(vc))
    w.run()
    assert not rec.failed, rec.failed
    assert len(rec.drives) <= 8, len(rec.drives)
    drive_1w = math.sqrt(8.0) / 20.0 * math.sqrt(2)        # 0.2 V pk at the small gain
    assert max(rec.drives) <= drive_1w * amp_tab.RAISE_MAX ** 2
    st = rec.statuses[-1]
    assert st.startswith("Output compresses/clips at") and "no 1 W point" in st, st
    last = rec.steps[-1]
    assert last["label"] == amp_tab.fmt_w(max(last["power"]))
    assert max(last["power"]) < 1.0
    assert "Done" not in rec.statuses


def test_amp8_1_mild_compression_still_gives_the_1w_point(monkeypatch):
    """Gain about 9 % down at 1 W (8 V pk soft clip): the 1 W point within 2 % in a few
    measurements, each raise at most 1.25x."""
    import amp_tab
    w, rec = _setup(monkeypatch, _cfg(), _tanh_amp(8.0))
    w.run()
    assert not rec.failed, rec.failed
    assert rec.statuses[-1] == "Done"
    hit = rec.steps[-1]
    assert hit["label"] == "1 W"
    assert max(hit["power"]) == pytest.approx(1.0, rel=amp_tab.TARGET_TOL)
    assert len(rec.drives) <= 6
    # the corrections after the first 1 W attempt raise by at most RAISE_MAX each
    first = next(i for i, a in enumerate(rec.drives) if a > 0.15)
    for a, b in zip(rec.drives[first:], rec.drives[first + 1:]):
        assert b <= a * amp_tab.RAISE_MAX * (1 + 1e-9)


def test_amp8_1_relevels_are_bounded(monkeypatch):
    """A gain that jumps +-6 % between measurements (never within 2 %, never a 10 %
    drop): at most MAX_RELEVELS corrections, then a non-halting 'Not measured' stop with
    the last point under its real power."""
    import amp_tab

    def model(pk, n):
        return 20.0 * (1.06 if n % 2 else 0.94) if pk > 0.1 else 20.0

    w, rec = _setup(monkeypatch, _cfg(), model)
    w.run()
    assert not rec.failed, rec.failed
    n_1w = sum(1 for a in rec.drives if a > 0.1)
    assert n_1w <= 1 + amp_tab.MAX_RELEVELS + 1, rec.drives
    st = rec.statuses[-1]
    assert "1 W" in st and "not reached" in st, st
    assert max(rec.steps[-1]["power"]) <= 15.0


# --------------------------------------------------------------------------- #
# AMP8-2
# --------------------------------------------------------------------------- #
def _nan_after(n_ok, gain=20.0):
    def model(pk, n):
        if n > n_ok:
            return dict(gain_db=float("nan"), gain2_db=float("nan"), trigger_failed=True)
        return gain
    return model


@pytest.mark.parametrize("n_ok", [0, 1, 2])
def test_amp8_2_nan_gain_stops_without_raising(monkeypatch, n_ok):
    """The trigger fails from the n_ok+1-th capture on: the step-up raised x4 unchecked
    (62x the limit) and then called set_amplitude(nan) without end. It must stop with
    'no valid capture', never set a non-finite amplitude and never raise after a NaN."""
    import amp_tab
    w, rec = _setup(monkeypatch, _cfg(level_rms=0.5, max_power=15.0), _nan_after(n_ok))
    w.run()
    assert not rec.failed, rec.failed
    assert all(math.isfinite(a) for a in rec.amps), rec.amps
    st = rec.statuses[-1]
    assert "no valid capture" in st and "trigger failed" in st, st
    assert len(rec.drives) <= n_ok + amp_tab.INVALID_RETRIES + 1
    # no drive raised after the first invalid capture
    bad = rec.drives[n_ok:]
    assert max(bad) <= bad[0] * (1 + 1e-9)
    for r in rec.steps:
        assert all(math.isfinite(x) for x in r["gain"] + r["power"])
        assert max(r["power"]) <= 15.0 * (1 + 1e-6)


def test_amp8_2_single_failed_capture_is_retried(monkeypatch):
    """One failed capture among good ones: retried at the same drive, the test completes."""
    def model(pk, n):
        if n == 2:
            return dict(gain_db=float("nan"), gain2_db=float("nan"), trigger_failed=True)
        return 20.0

    w, rec = _setup(monkeypatch, _cfg(), model)
    w.run()
    assert not rec.failed, rec.failed
    assert rec.statuses[-1] == "Done"
    assert rec.drives[2] == pytest.approx(rec.drives[1])
    assert rec.steps[-1]["label"] == "1 W"


def test_amp8_2_nan_in_1w_stage_stops(monkeypatch):
    """The trigger fails at the 1 W stage: no endless loop, a 'no valid capture' stop."""
    def model(pk, n):
        if pk > 0.03:
            return dict(gain_db=float("nan"), gain2_db=20.0 * math.log10(20.0),
                        trigger_failed=True)
        return 20.0

    w, rec = _setup(monkeypatch, _cfg(), model)
    w.run()
    assert not rec.failed, rec.failed
    assert all(math.isfinite(a) for a in rec.amps)
    assert "no valid capture" in rec.statuses[-1] and "CH1" in rec.statuses[-1]
    assert len(rec.drives) <= 8


def test_amp8_2_fill_table_survives_nan_result(app):
    """_fill_table raised on a NaN result (max() of an empty sequence)."""
    import amp_tab
    tab = amp_tab.AmpTab()
    nan = float("nan")
    tab.results = [dict(label="small signal", vin=0.01, gain=[nan, nan],
                        gain_db=[nan, nan], phase=[nan, nan], vout=[nan, nan],
                        power=[nan, nan], clip=[False, False], freq=1000.0, load=8.0)]
    tab._fill_table()
    assert "No valid gain" in tab.note.text()


# --------------------------------------------------------------------------- #
# AMP8-3
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("k,maxp", [(1.0, 0.5), (2.0, 1.0), (4.0, 0.3), (0.5, 0.2)])
def test_amp8_3_expanding_gain_with_low_power_limit_terminates(monkeypatch, k, maxp):
    """Gain 20 (1 + k pk) (crossover expansion), Max. output power <= 1 W: each pass
    landed ~6 % over the limit, was lowered to 0.98x and driven again for ever (442
    set_amplitude calls). The lowered point must be accepted as the limit point."""
    import amp_tab
    w, rec = _setup(monkeypatch, _cfg(max_power=maxp),
                    lambda pk, n: 20.0 * (1 + k * pk))
    w.run()
    assert not rec.failed, rec.failed
    # a capture above 1.05x Max. is named in the final status (review AMP10-1)
    assert rec.statuses[-1].startswith("Done"), rec.statuses
    hit = rec.steps[-1]
    assert hit["label"] == amp_tab.fmt_w(maxp)
    assert maxp * (1 - amp_tab.LIMIT_TOL) <= max(hit["power"]) <= maxp * (1 + 1e-6)
    assert len(rec.drives) <= 14
    assert all(max(r["power"]) <= maxp * (1 + 1e-6) for r in rec.steps)
