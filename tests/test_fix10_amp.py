"""Tenth review (2026-12), Amplifier tab (amp_tab.py):
AMP10-1: in the 1 W stage one low gain reading set the next drive with no cap on the raise
(a x20 amplifier was driven to 56 W, 3.75x Max. 15 W, and the run still ended "Done"); every
raise is now at most STEP_MAX x the last drive, the quarter-level point gets the gain-drop
check, and a capture lowered from above OVER_WARN x Max. output power is named in the final
status; a gain drop in the 1 W stage is measured once more before it is judged, a drop seen
twice at no more than half the drive for the target halts the sequence, and the Input rows
never come from a gain that fell (verifier); a small-signal gain more than COMPRESS_DROP below
the previous small-signal point is measured once more, and before a drop ends the 1 W stage
small signal is measured once more at its own drive and the drop judged against that fresh
gain, its row replacing the first (verifier residuals);
AMP10-2: the small-signal stage looped for ever when _measure lowered a point for the power
limit below the First level (every second capture at 1.41x Max.); it stops now, and its steps
are bounded;
AMP10-3: with a First level at or above the quarter level the first attempt at the target
assumed constant gain (1.69x Max. for a gain rising with level), and so did the x4
small-signal steps (1.34x); both follow the trend of the points measured;
AMP10-4: an output that died at the quarter level ended with the benign "Not measured at 1 W:
needs 200 V pk"; it stops with "Hardly any signal at the output", the point shown;
SH10-1 (field side): Device and Notes turn line breaks and control characters into a space as
they are typed or pasted;
SH10-5: the CH1/CH2 probe fields take a typed value on Enter only (retyping "10" over x10 sent
x1 first, which clamped the Oscilloscope's trigger level for good);
SH10-6 (amp_tab side of contract C1): the Load box names the load in use in its
"committedText" property, so Ctrl+S during typing saves that one.

Synthetic measure_point models, Simulate and offscreen Qt only: the HS3 is never opened;
settings and QSettings go to a temporary folder.
"""

import math
import os
import random
import sys
import xml.etree.ElementTree as ET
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


def _setup(monkeypatch, cfg, model, cap=80):
    """GainWorker with a synthetic amplifier. model(pk, n) -> (true output V pk, gain the
    capture reads): the true output gives the power the amplifier really delivered, the
    read gain is what the worker sees (a low reading: volume moved, a scratchy pot)."""
    import amp_tab
    w = amp_tab.GainWorker(cfg)
    monkeypatch.setattr(amp_tab, "wait", lambda *a, **k: None)
    rec = SimpleNamespace(drives=[], amps=[], true_w=[], steps=[], statuses=[], failed=[])

    def measure(dev, f, args, rng):
        rec.drives.append(args.amplitude)
        if len(rec.drives) > cap:
            raise AssertionError("the gain test did not terminate")
        out_pk, g = model(args.amplitude, len(rec.drives))
        rec.true_w.append(out_pk ** 2 / 2.0 / cfg.load)
        db = 20.0 * math.log10(g) if g > 0 else float("nan")
        return dict(gain_db=db, gain2_db=db, phase_deg=0.0, phase2_deg=0.0,
                    clip_ch1=False, clip_ch2=False, freq_hz=f)

    monkeypatch.setattr(amp_tab.bode_hs3, "measure_point", measure)
    orig_set = amp_tab.bode_hs3.Simulated.set_amplitude

    def set_amplitude(self, a):
        rec.amps.append(a)
        return orig_set(self, a)

    monkeypatch.setattr(amp_tab.bode_hs3.Simulated, "set_amplitude", set_amplitude)
    w.step.connect(rec.steps.append)
    w.status.connect(rec.statuses.append)
    w.failed.connect(rec.failed.append)
    return w, rec


def _gain_model(gain_of_pk, rail=1e9, low=None):
    """True gain gain_of_pk(pk), output clipped at `rail` V pk; low = {n: gain read} makes
    capture n read that gain instead."""
    low = low or {}

    def model(pk, n):
        out = min(gain_of_pk(pk) * pk, rail)
        return out, low.get(n, out / pk)
    return model


def _expand(g0, g1, v0):
    return lambda pk: g0 + (g1 - g0) * (1 - math.exp(-pk / v0))


def _raises_capped(rec, factor):
    """No measured drive is more than `factor` x the drive before it."""
    d = rec.drives
    return all(b <= a * factor * (1 + 1e-9) for a, b in zip(d, d[1:]))


# --------------------------------------------------------------------------- #
# AMP10-1
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("maxp", [1.0, 15.0])
@pytest.mark.parametrize("read", [5.0, 2.0, 0.5])
def test_amp10_1_low_reading_at_the_small_level_does_not_overdrive(monkeypatch, maxp, read):
    """Gain 20, 30 V pk rails (56 W into 8 Ω). The 10 mV capture reads a low gain (above
    MIN_GAIN): the quarter level was set from it alone, up to 141x the drive, 56 W. Every
    raise is now capped at STEP_MAX x, so the true gain is seen first; 1 W is still
    measured and no capture goes above it."""
    import amp_tab
    model = _gain_model(lambda pk: 20.0, rail=30.0, low={1: read})
    w, rec = _setup(monkeypatch, _cfg(max_power=maxp), model)
    w.run()
    assert not rec.failed, rec.failed
    assert _raises_capped(rec, amp_tab.STEP_MAX), rec.drives
    assert max(rec.true_w) <= 1.0 * (1 + 1e-6), rec.true_w
    assert rec.statuses[-1] == "Done", rec.statuses
    assert rec.steps[-1]["label"] == "1 W"
    assert 0.98 <= max(rec.steps[-1]["power"]) <= 1.02


@pytest.mark.parametrize("maxp", [1.0, 15.0])
@pytest.mark.parametrize("read", [10.0, 5.0, 2.0, 0.5])
def test_amp10_1_low_reading_at_the_quarter_level_is_measured_again(monkeypatch, maxp,
                                                                    read):
    """The quarter-level capture reads 6-32 dB low: the first attempt at the target came
    from that reading alone, 1.95 V pk = 56 W, and the run ended "Done". With the gain-drop
    check alone it ended "Output compresses/clips" (a mere 'check') with the low gain as the
    last row, and the sequence levelled Bode from it: 4-56 W for 1 W (verifier). The point
    is now measured once more at the same drive: the true gain is seen, 1 W is measured
    and nothing is driven above it."""
    import amp_tab
    model = _gain_model(lambda pk: 20.0, rail=30.0, low={2: read})
    w, rec = _setup(monkeypatch, _cfg(max_power=maxp), model)
    w.run()
    assert not rec.failed, rec.failed
    # one capture more than without the low reading (with Max. 1 W the first attempt is
    # aimed at 95 % of it, then one re-level)
    assert len(rec.drives) == (5 if maxp <= 1.0 else 4), rec.drives
    assert rec.drives[2] == pytest.approx(rec.drives[1])        # the same drive again
    assert max(rec.true_w) <= 1.0 * (1 + 1e-6), rec.true_w
    assert rec.statuses[-1] == "Done", rec.statuses
    assert [s["label"] for s in rec.steps] == ["small signal", "1 W"]
    assert max(rec.steps[-1]["gain"]) == pytest.approx(20.0)
    assert _raises_capped(rec, amp_tab.STEP_MAX), rec.drives


@pytest.mark.parametrize("read", [10.0, 2.0, 0.5])
def test_amp10_1_low_reading_twice_at_the_quarter_level_halts_the_sequence(monkeypatch,
                                                                           read):
    """Two low readings in a row at the quarter level (a scratchy pot): the test stops,
    the point shown, with a status the sequence halts on, so no Bode step is levelled from
    that gain (verifier)."""
    import sequence_tab
    model = _gain_model(lambda pk: 20.0, rail=30.0, low={2: read, 3: read})
    w, rec = _setup(monkeypatch, _cfg(), model)
    w.run()
    assert not rec.failed, rec.failed
    # small signal, the quarter level twice, then small signal once more at its own,
    # lower drive: the drop is judged against that fresh gain (verifier residual)
    assert len(rec.drives) == 4, rec.drives
    assert rec.drives[3] == pytest.approx(rec.drives[0])
    assert max(rec.true_w) <= 0.07, rec.true_w
    st = rec.statuses[-1]
    assert st.startswith("Stopped: the gain fell"), st
    assert "on two captures, small signal measured again" in st, st
    assert sequence_tab.step_halts(st) and not sequence_tab.step_ok(st)
    assert [s["label"] for s in rec.steps] == ["small signal", "¼ level"]


def _seq_gain_and_bode(monkeypatch, read_at):
    """What the sequence does after the gain test: halt, or level Bode at 1 W into 8 Ω from
    max(results[-1]["gain"]) (sequence_tab, the gain step) -> (halts, true Bode power W)."""
    import sequence_tab
    model = _gain_model(lambda pk: 20.0, rail=30.0, low=read_at)
    w, rec = _setup(monkeypatch, _cfg(), model)
    w.run()
    st = rec.statuses[-1]
    if sequence_tab.step_halts(st):
        return True, None
    g = max(rec.steps[-1]["gain"])
    vin_pk = min(math.sqrt(2 * 1.0 * 8.0) / g, 12.0)
    out = min(20.0 * vin_pk, 30.0)
    return False, out ** 2 / 16.0


@pytest.mark.parametrize("low", [{2: 5.0}, {2: 0.5}, {2: 2.0, 3: 2.0}, {3: 5.0}])
def test_amp10_1_a_low_quarter_reading_never_levels_bode_above_1w(monkeypatch, low):
    """Verifier's sequence scenario (gain 20, 30 V pk rails, Bode at P = 1 W): a low
    quarter-level reading made the sequence drive Bode at 4-56 W. Now the sequence either
    halts or levels Bode at 1 W."""
    halts, p = _seq_gain_and_bode(monkeypatch, low)
    assert halts or p <= 1.0 * (1 + 1e-6), p


def test_amp10_1_overshoot_is_named_in_the_final_status(monkeypatch):
    """Max. 1 W; the gain jumps from 20 to 26 at 0.15 V pk, so the first attempt at 1 W
    gives 1.61 W for one capture, which _measure lowers. The run ended a plain "Done": the
    status now names the capture, and the sequence marks the step 'check' (no halt)."""
    import amp_tab
    import sequence_tab
    model = _gain_model(lambda pk: 26.0 if pk >= 0.15 else 20.0)
    w, rec = _setup(monkeypatch, _cfg(max_power=1.0), model)
    w.run()
    assert not rec.failed, rec.failed
    over = [p for p in rec.true_w if p > 1.0 * (1 + 1e-6)]
    assert len(over) == 1 and over[0] > amp_tab.OVER_WARN, rec.true_w
    st = rec.statuses[-1]
    assert st.startswith("Done · ⚠ a capture reached 1.61 W, above the limit of 1 W"), st
    assert not sequence_tab.step_ok(st) and not sequence_tab.step_halts(st)
    assert rec.steps[-1]["label"] == "1 W"


@pytest.mark.parametrize("g1,over,named", [(20.83, 1.0305, False), (21.0, 1.0474, False),
                                            (21.3, 1.0775, True), (21.52, 1.0999, True)])
def test_amp10_1_overshoot_warning_threshold_is_5_percent(monkeypatch, g1, over, named):
    """OVER_WARN pinned (verifier): Max. 1 W, the gain jumps from 20 to g1 at 0.15 V pk, so
    the first attempt at 1 W gives one capture of 1.03-1.10 W. Up to 5 % above the limit
    the run ends a plain "Done"; above it the capture is named."""
    import amp_tab
    model = _gain_model(lambda pk: g1 if pk >= 0.15 else 20.0)
    w, rec = _setup(monkeypatch, _cfg(max_power=1.0), model)
    w.run()
    assert not rec.failed, rec.failed
    assert max(rec.true_w) == pytest.approx(over, abs=2e-4), rec.true_w
    st = rec.statuses[-1]
    if named:
        assert st.startswith(f"Done · ⚠ a capture reached {amp_tab.fmt_w(max(rec.true_w))}, "
                             "above the limit of 1 W"), st
    else:
        assert st == "Done", st
    assert rec.steps[-1]["label"] == "1 W"


@pytest.mark.parametrize("maxp", [0.5, 1.0, 15.0])
def test_amp10_1_linear_amplifier_still_ends_plain_done(monkeypatch, maxp):
    """No false warning: a linear amplifier, also with Max. at the target itself."""
    w, rec = _setup(monkeypatch, _cfg(max_power=maxp), _gain_model(lambda pk: 20.0))
    w.run()
    assert rec.statuses[-1] == "Done", rec.statuses
    assert max(rec.true_w) <= min(1.0, maxp) * (1 + 1e-6)


def test_amp10_1_overshoot_named_when_the_run_ends_not_measured(monkeypatch):
    """Verifier, fuzz seed 393: gain 1.74 below 2.06 V pk and 3.22 above, Max. 1.3 W. Two
    captures reach 3.4 W and 3.1 W (2.6x Max.), and the run ends "Not measured at 1 W: not
    reached after 3 corrections": the overshoot was named only after a plain "Done"."""
    import sequence_tab
    model = _gain_model(lambda pk: 3.2226 if pk >= 2.0554 else 1.7381)
    w, rec = _setup(monkeypatch, _cfg(max_power=1.3, gen_limit=5.0, level_rms=0.005), model)
    w.run()
    assert not rec.failed, rec.failed
    assert max(rec.true_w) > 2.5 * 1.3, rec.true_w
    st = rec.statuses[-1]
    assert st.startswith("Not measured at 1 W: not reached after 3 corrections"), st
    assert "⚠ a capture reached 3.44 W, above the limit of 1.3 W" in st, st
    assert not sequence_tab.step_ok(st) and not sequence_tab.step_halts(st)


@pytest.mark.parametrize("msg", [
    "Done",
    "Not measured at 1 W: not reached after 3 corrections (last point 264 mW).",
    "Not measured at 1 W: not reached in 4 steps (last point 300 mW).",
    "Not measured at 1 W: needs 20 V pk from the generator, above the limit of 12 V pk.",
    "Not measured at 1 W: generator limit of 2 V pk reached at 500 mW.",
    "Output compresses/clips at 600 mW: no 1 W point (gain -1.5 dB from small signal).",
    "Hardly any signal at the output (gain 0.02 at 10 mV rms input): check the wiring.",
    "Stopped: an input clipped (output above ±80 V?).",
    "Stopped",
])
def test_amp10_1_overshoot_named_on_every_ending(msg):
    """Every final status names the overshoot; it never turns a halting ending into a
    non-halting one or the reverse, and every ending with it is at least a 'check'."""
    import amp_tab
    import sequence_tab
    w = amp_tab.GainWorker(_cfg())
    got = []
    w.status.connect(got.append)
    w._end(msg)
    assert got == [msg]                                 # no overshoot: unchanged
    w._over = (3.84, 1.02)
    w._end(msg)
    st = got[-1]
    assert st == (f"{msg} · ⚠ a capture reached 3.84 W, above the limit of 1.02 W (the gain "
                  "rose with the level, or a reading was low): the level was lowered at once.")
    assert sequence_tab.step_halts(st) == sequence_tab.step_halts(msg)
    assert not sequence_tab.step_ok(st)


def test_amp10_1_overshoot_named_in_an_error_and_a_user_stop(monkeypatch):
    """The same after a capture above the limit when the run then fails or is stopped."""
    import amp_tab
    for how in ("error", "stop"):
        model = _gain_model(lambda pk: 26.0 if pk >= 0.15 else 20.0)
        w, rec = _setup(monkeypatch, _cfg(max_power=1.0), model)
        orig = amp_tab.bode_hs3.measure_point

        def measure(dev, f, args, rng, w=w, orig=orig, how=how):
            if w._over is not None:
                if how == "error":
                    raise RuntimeError("USB transfer failed")
                raise amp_tab.Aborted
            return orig(dev, f, args, rng)

        monkeypatch.setattr(amp_tab.bode_hs3, "measure_point", measure)
        w.run()
        if how == "error":
            assert len(rec.failed) == 1, (rec.failed, rec.statuses)
            assert "⚠ a capture reached 1.61 W, above the limit of 1 W" in rec.failed[0]
        else:
            assert not rec.failed, rec.failed
            assert rec.statuses[-1].startswith("Stopped · ⚠ a capture reached 1.61 W"), \
                rec.statuses


def test_amp10_1_overshoot_measured_against_the_limit_it_ran_under(monkeypatch):
    """A capture above the limit is compared with the limit in force while it was taken,
    not with one lowered during it (that is a limit change, not an overshoot)."""
    import amp_tab
    w = amp_tab.GainWorker(_cfg(max_power=15.0))
    monkeypatch.setattr(amp_tab, "wait", lambda *a, **k: None)
    calls = []

    def measure(dev, f, args, rng):
        calls.append(args.amplitude)
        if len(calls) == 1:
            w.set_limits(None, 0.5)               # lowered by the user during the capture
        db = 20 * math.log10(20.0)
        return dict(gain_db=db, gain2_db=db, phase_deg=0.0, phase2_deg=0.0,
                    clip_ch1=False, clip_ch2=False, freq_hz=f)

    monkeypatch.setattr(amp_tab.bode_hs3, "measure_point", measure)
    dev = amp_tab.bode_hs3.Simulated(gain=20.0)
    w._applied_pk = 0.2                           # 1 W at x20 into 8 Ω
    res, vin = w._measure(dev, 1000.0, 0.2 / math.sqrt(2), None, "1 W")
    assert res is not None and max(res["power"]) <= 0.5 * (1 + 1e-6)
    assert w._over is None


@pytest.mark.parametrize("maxp", [1.0, 15.0])
@pytest.mark.parametrize("read", [10.0, 2.0, 0.5])
def test_amp10_1_low_reading_on_the_last_small_signal_point_is_measured_again(
        monkeypatch, maxp, read):
    """Verifier residual: First level 0.1 V rms (above the quarter level), gain 20, 30 V pk
    rails. The 100 mV capture, the last small-signal point, reads low: it alone set the
    first 1 W-stage drive, capped at 4x, 3.8-8 W for Max. 1 W. A small-signal gain more
    than COMPRESS_DROP below the previous point is now measured once more at the same
    drive: the true gain is used, nothing goes above 1 W and the run ends "Done"."""
    import amp_tab
    model = _gain_model(lambda pk: 20.0, rail=30.0, low={3: read})
    w, rec = _setup(monkeypatch, _cfg(level_rms=0.1, max_power=maxp), model)
    w.run()
    assert not rec.failed, rec.failed
    assert rec.drives[3] == pytest.approx(rec.drives[2])        # the same drive again
    assert max(rec.true_w) <= 1.0 * (1 + 1e-6), rec.true_w
    assert w._over is None
    assert rec.statuses[-1] == "Done", rec.statuses
    assert any(s.startswith("Measuring again at 100 mV") for s in rec.statuses), rec.statuses
    assert [s["label"] for s in rec.steps] == ["small signal", "1 W"]
    assert max(rec.steps[0]["gain"]) == pytest.approx(20.0)     # the repeat, not the glitch
    assert _raises_capped(rec, amp_tab.STEP_MAX), rec.drives


def test_amp10_1_small_signal_points_that_agree_are_not_measured_again(monkeypatch):
    """No extra capture for a linear amplifier, nor for a gain that falls by less than
    COMPRESS_DROP between small-signal points."""
    model = _gain_model(lambda pk: 20.0 if pk < 0.1 else 18.5, rail=30.0)
    w, rec = _setup(monkeypatch, _cfg(level_rms=0.1, max_power=15.0), model)
    w.run()
    assert not any(s.startswith("Measuring again") for s in rec.statuses), rec.statuses
    assert len(rec.drives) == len(set(round(d, 9) for d in rec.drives)), rec.drives


@pytest.mark.parametrize("maxp", [1.0, 15.0, 0.5])
@pytest.mark.parametrize("read", [22.5, 24.0, 40.0])
def test_amp10_1_high_reading_at_the_small_level_does_not_halt(monkeypatch, maxp, read):
    """Verifier residual: defaults (First level 10 mV), a linear x20 amplifier, the 10 mV
    capture reads high (+1 to +6 dB). Both quarter-level captures read the true 20, so the
    run stopped "the gain fell … on two captures" and the sequence halted, though the
    outlier was the reference. Small signal is measured once more at its own (lower) drive
    and the drop judged against that fresh gain: no drop, 1 W (or Max.) is measured, the
    small-signal row is replaced by the fresh one, and the sequence goes on."""
    import amp_tab
    import sequence_tab
    model = _gain_model(lambda pk: 20.0, rail=30.0, low={1: read})
    w, rec = _setup(monkeypatch, _cfg(max_power=maxp), model)
    w.run()
    assert not rec.failed, rec.failed
    st = rec.statuses[-1]
    assert st == "Done", rec.statuses
    assert not sequence_tab.step_halts(st)
    assert rec.drives[3] == pytest.approx(rec.drives[0])        # small signal again
    assert max(rec.drives[:4]) == pytest.approx(rec.drives[1])  # never above the ¼ level
    assert max(rec.true_w) <= min(1.0, maxp) * (1 + 1e-6), rec.true_w
    again = [s for s in rec.steps if s.get("replaces")]
    assert len(again) == 1 and again[0]["replaces"] == "small signal"
    assert max(again[0]["gain"]) == pytest.approx(20.0)
    assert rec.steps[-1]["label"] == amp_tab.fmt_w(min(1.0, maxp))
    assert max(rec.steps[-1]["gain"]) == pytest.approx(20.0)


def test_amp10_1_a_point_measured_again_replaces_its_row(app):
    """The tab puts a step with "replaces" in place of the row with that label (the
    small-signal reading that was the outlier), so the table, 'Gain change small → 1 W'
    and the sequence's results[-1] use the fresh reading; other steps are appended."""
    import amp_tab
    tab = amp_tab.AmpTab()

    def res(label, gains, **kw):
        return dict(label=label, vin=0.01, gain=list(gains),
                    gain_db=[20 * math.log10(g) for g in gains], phase=[0.0, 0.0],
                    vout=[g * 0.01 for g in gains],
                    power=[(g * 0.01) ** 2 / 8.0 for g in gains], clip=[False, False],
                    freq=1000.0, load=8.0, **kw)
    tab._on_step(res("small signal", (22.5, 22.5)))
    tab._on_step(res("small signal", (20.0, 20.0), replaces="small signal"))
    tab._on_step(res("1 W", (20.0, 20.0)))
    assert [r["label"] for r in tab.results] == ["small signal", "1 W"]
    assert tab.results[0]["gain"] == [20.0, 20.0]
    assert "replaces" not in tab.results[0]
    assert _row(tab, "Gain change small → 1 W") == ["+0.00 dB", "+0.00 dB"]


# --------------------------------------------------------------------------- #
# AMP10-2
# --------------------------------------------------------------------------- #
def test_amp10_2_small_signal_stage_ends_when_the_limit_lowered_the_point(monkeypatch):
    """First level 0.1 V rms, Max. 0.6 W; the gain is 20 below 0.12 V pk and 26 above. The
    raise to the First level gives 0.845 W and _measure lowers it below the First level;
    the loop raised again for ever (every second capture at 1.41x Max.). It stops now,
    with the point measured, and the sequence halts on it."""
    import sequence_tab
    model = _gain_model(lambda pk: 26.0 if pk >= 0.12 else 20.0)
    w, rec = _setup(monkeypatch, _cfg(level_rms=0.1, max_power=0.6), model)
    w.run()
    assert not rec.failed, rec.failed
    assert len(rec.drives) <= 5, rec.drives
    assert sum(p > 0.6 * (1 + 1e-6) for p in rec.true_w) <= 1, rec.true_w
    st = rec.statuses[-1]
    assert st.startswith("Stopped: the output went above the limit of 600 mW below the "
                         "First level"), st
    assert sequence_tab.step_halts(st)
    assert rec.steps and max(rec.steps[-1]["power"]) <= 0.6 * (1 + 1e-6)


def test_amp10_2_small_signal_steps_are_bounded(monkeypatch):
    """Whatever the gain does, the small-signal stage takes at most SMALL_STEPS_MAX raises."""
    import amp_tab
    monkeypatch.setattr(amp_tab, "SMALL_STEPS_MAX", 2)
    w, rec = _setup(monkeypatch, _cfg(level_rms=5.0, at_1w=False, max_power=500.0),
                    _gain_model(lambda pk: 1.0))
    w.run()
    assert len(rec.drives) == 3, rec.drives
    assert "not reached after 2 steps" in rec.statuses[-1], rec.statuses


@pytest.mark.parametrize("level,maxp,gain", [(1.0, 100.0, 20.0), (5.0, 500.0, 4.0),
                                             (0.2, 15.0, 20.0), (0.5, 15.0, 20.0)])
def test_amp10_2_large_first_level_still_reached(monkeypatch, level, maxp, gain):
    """No false stop: a linear amplifier, First level below Max. output power (0.5 V rms
    at x20 is 12.5 W of 15 W)."""
    w, rec = _setup(monkeypatch, _cfg(level_rms=level, max_power=maxp, at_1w=False),
                    _gain_model(lambda pk: gain))
    w.run()
    assert rec.statuses[-1] == "Done", rec.statuses
    assert rec.steps[-1]["vin"] == pytest.approx(level)


# --------------------------------------------------------------------------- #
# AMP10-3
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("level", [0.05, 0.1])
def test_amp10_3_rising_gain_from_a_larger_first_level(monkeypatch, level):
    """Gain 10 -> 40 over 0.1 V pk, Max. 1 W. From 50 mV the quarter level is skipped and
    the first attempt at 1 W assumed constant gain: 1.69x Max.; from 100 mV the x4 small-
    signal step gave 1.34x. Both now follow the trend of the points measured."""
    model = _gain_model(_expand(10.0, 40.0, 0.1))
    w, rec = _setup(monkeypatch, _cfg(level_rms=level, max_power=1.0), model)
    w.run()
    assert not rec.failed, rec.failed
    assert max(rec.true_w) <= 1.0 * 1.02, (max(rec.true_w), rec.drives)


@pytest.mark.parametrize("level", [0.03, 0.04, 0.05])
def test_amp10_3_three_db_rise(monkeypatch, level):
    """Gain 20 -> 28.3 over 0.1 V pk, Max. 1 W: 1.29x / 1.22x / 1.15x Max. before. The 1 W
    point is still measured."""
    model = _gain_model(_expand(20.0, 28.3, 0.1))
    w, rec = _setup(monkeypatch, _cfg(level_rms=level, max_power=1.0), model)
    w.run()
    assert not rec.failed, rec.failed
    assert max(rec.true_w) <= 1.0 * 1.06, (max(rec.true_w), rec.drives)
    assert rec.statuses[-1].startswith("Done"), rec.statuses
    assert rec.steps[-1]["label"] == "1 W"


def test_amp10_3_trend_skips_steps_of_a_few_percent():
    import amp_tab
    pts = [(0.01, 0.005), (0.035, 0.07), (0.036, 0.075)]
    k = amp_tab.GainWorker._trend(pts)
    assert k == pytest.approx(math.log(0.075 / 0.005) / math.log(0.036 / 0.01))
    assert amp_tab.GainWorker._trend(pts[:1]) is None


# --------------------------------------------------------------------------- #
# AMP10-4
# --------------------------------------------------------------------------- #
def test_amp10_4_output_dead_at_the_quarter_level(monkeypatch):
    """Gain 20 at 10 mV, 0.02 at the quarter level (a fuse, the protection, a lead): it
    ended "Not measured at 1 W: needs 200 V pk" (a 'check'), the point not shown, and the
    sequence went on with the gain of 20."""
    import sequence_tab
    model = _gain_model(lambda pk: 20.0 if pk < 0.02 else 0.02)
    w, rec = _setup(monkeypatch, _cfg(), model)
    w.run()
    assert not rec.failed, rec.failed
    st = rec.statuses[-1]
    assert st.startswith("Hardly any signal at the output"), st
    assert sequence_tab.step_halts(st) and not sequence_tab.step_ok(st)
    assert [s["label"] for s in rec.steps] == ["small signal", "¼ level"]
    assert max(rec.steps[-1]["gain"]) == pytest.approx(0.02)
    assert len(rec.drives) == 2


def test_amp10_4_gain_drop_at_the_quarter_level_halts(monkeypatch):
    """Gain 20 -> 12 (-4.4 dB) at the quarter level, seen twice: a fault or an output that
    clips far below 1 W. The test stops there, point shown, and the sequence halts (it
    ended "compresses", a 'check', and the sequence levelled Bode from gain 12)."""
    import sequence_tab
    model = _gain_model(lambda pk: 20.0 if pk < 0.02 else 12.0)
    w, rec = _setup(monkeypatch, _cfg(), model)
    w.run()
    st = rec.statuses[-1]
    assert st.startswith("Stopped: the gain fell -4.4 dB from small signal"), st
    assert sequence_tab.step_halts(st)
    assert rec.steps[-1]["label"] == "¼ level"
    assert len(rec.drives) == 4, rec.drives                     # + small signal again
    assert rec.drives[3] == pytest.approx(rec.drives[0])


@pytest.mark.parametrize("vc", [3.35, 3.99, 5.0])
def test_amp10_1_compression_at_the_target_still_ends_compresses(monkeypatch, vc):
    """A gain drop at (or near) the drive for the target (AMP8-1, a clipping amplifier) is
    a result: measured once more at the same drive, then still "Output compresses/clips",
    not a halt."""
    import sequence_tab
    model = _gain_model(lambda pk: vc * math.tanh(20.0 * pk / vc) / pk)
    w, rec = _setup(monkeypatch, _cfg(), model)
    w.run()
    st = rec.statuses[-1]
    assert st.startswith("Output compresses/clips"), st
    assert not sequence_tab.step_halts(st)
    assert rec.drives[-2] == pytest.approx(rec.drives[-3])     # the one repeat
    assert rec.drives[-1] == pytest.approx(rec.drives[0])      # small signal again
    assert len(rec.drives) == len(set(round(d, 9) for d in rec.drives)) + 2, rec.drives


def test_amp10_1_a_low_reading_at_the_target_is_measured_again(monkeypatch):
    """The first attempt at 1 W reads 12 dB low: it ended "compresses" with that gain as
    the last row, and the sequence levelled Bode at 16 W for 1 W. Measured again: Done."""
    model = _gain_model(lambda pk: 20.0, rail=30.0, low={3: 5.0})
    w, rec = _setup(monkeypatch, _cfg(), model)
    w.run()
    assert rec.statuses[-1] == "Done", rec.statuses
    assert max(rec.steps[-1]["gain"]) == pytest.approx(20.0)
    assert max(rec.true_w) <= 1.0 * (1 + 1e-6), rec.true_w


def _row(tab, name):
    for r in range(tab.table.rowCount()):
        if tab.table.item(r, 0).text() == name:
            return [tab.table.item(r, c).text() for c in (1, 2)]
    raise AssertionError(name)


@pytest.mark.parametrize("last_gain,expect", [
    ((5.0, 20.0), (20.0, 20.0)),          # a low reading / a stop on a gain drop: CH1 safe
    ((18.5, 19.0), (18.5, 19.0)),         # mild compression at 1 W (< 10 %): the last gain
    ((26.0, 20.0), (26.0, 20.0)),         # gain rising with level: the last (largest)
])
def test_amp10_1_input_rows_never_from_a_gain_that_fell(app, last_gain, expect):
    """'Input for 1 W', 'Input for rated W' and the generator-limit tip came from the last
    gain: after a stop on a low reading 4-40x too much input (verifier). They now use the
    largest gain of the channel when the last fell more than COMPRESS_DROP below it."""
    import amp_tab
    tab = amp_tab.AmpTab()
    tab.rated.setValue(10.0)

    def res(label, vin, gains):
        return dict(label=label, vin=vin, gain=list(gains),
                    gain_db=[20 * math.log10(g) for g in gains], phase=[0.0, 0.0],
                    vout=[g * vin for g in gains],
                    power=[(g * vin) ** 2 / 8.0 for g in gains], clip=[False, False],
                    freq=1000.0, load=8.0)
    tab.results = [res("small signal", 0.01, (20.0, 20.0)), res("¼ level", 0.035, last_gain)]
    tab._fill_table()
    for p, name in ((1.0, "Input for 1 W"), (10.0, "Input for 10 W (extrapolated)")):
        want = [amp_tab.fmt_v(math.sqrt(p * 8.0) / g) for g in expect]
        got = _row(tab, name)
        assert [t.split(" rms")[0] for t in got] == want, (got, want)
    need = max(math.sqrt(10.0 * 8.0) / g for g in expect) * math.sqrt(2)
    assert f"about {need * 1.2:.2g} V pk" in tab.note.text(), tab.note.text()


@pytest.mark.parametrize("seed", range(6))
def test_amp10_4_gain_noise_gives_no_false_stop(monkeypatch, seed):
    """±2 % gain noise on every capture of a linear amplifier: still measured at 1 W."""
    rnd = random.Random(seed)

    def model(pk, n):
        g = 20.0 * (1 + rnd.uniform(-0.02, 0.02))
        return 20.0 * pk, g
    w, rec = _setup(monkeypatch, _cfg(), model)
    w.run()
    assert rec.statuses[-1] == "Done", rec.statuses
    assert rec.steps[-1]["label"] == "1 W"


@pytest.mark.parametrize("gain", [0.5, 2.0, 60.0])
def test_amp10_4_low_and_high_gain_amplifiers_still_measured(monkeypatch, gain):
    w, rec = _setup(monkeypatch, _cfg(), _gain_model(lambda pk: gain))
    w.run()
    assert rec.statuses[-1] == "Done", rec.statuses
    assert rec.steps[-1]["label"] == "1 W"


# --------------------------------------------------------------------------- #
# fuzz: the invariants of reviews 8-10
# --------------------------------------------------------------------------- #
def test_amp10_fuzz_terminates_and_stays_bounded(monkeypatch):
    """Random amplifiers (linear, soft/hard clip, rising gain, gain step, dead), First
    levels, limits and noise: the test always ends, never sets NaN, <= 0 or above the
    generator limit, and a capture above Max. output power is followed by a lowered one."""
    rnd = random.Random(10)
    for case in range(300):
        kind = rnd.choice(["lin", "tanh", "hard", "expand", "step", "low"])
        g0 = 10 ** rnd.uniform(math.log10(0.3), math.log10(80))
        if kind == "lin":
            def gf(pk, g0=g0): return g0
            rail = 1e9
        elif kind == "tanh":
            vs = rnd.uniform(0.5, 40)
            def gf(pk, g0=g0, vs=vs): return vs * math.tanh(g0 * pk / vs) / pk
            rail = 1e9
        elif kind == "hard":
            def gf(pk, g0=g0): return g0
            rail = rnd.uniform(0.5, 40)
        elif kind == "expand":
            gf = _expand(g0, g0 * rnd.uniform(1.0, 2.5), 10 ** rnd.uniform(-3, 0))
            rail = 1e9
        elif kind == "step":
            g1, thr = g0 * rnd.uniform(0.5, 2.0), 10 ** rnd.uniform(-2.5, 0.5)
            def gf(pk, g0=g0, g1=g1, thr=thr): return g1 if pk >= thr else g0
            rail = 1e9
        else:
            g0 = rnd.uniform(0.01, 0.2)
            def gf(pk, g0=g0): return g0
            rail = 1e9
        noise = rnd.choice([0.0, 0.003, 0.02])
        maxp = rnd.choice([0.05, 0.5, 1.0, 1.3, 5.0, 15.0, 100.0])
        gen = rnd.choice([0.5, 2.0, 12.0])
        level = min(rnd.choice([0.001, 0.01, 0.05, 0.2, 1.0, 5.0]), gen / math.sqrt(2) * 0.99)

        def model(pk, n, gf=gf, rail=rail, noise=noise):
            out = min(gf(pk) * pk, rail)
            return out, out / pk * (1 + rnd.uniform(-noise, noise))
        cfg = _cfg(max_power=maxp, gen_limit=gen, level_rms=level)
        with monkeypatch.context() as m:
            w, rec = _setup(m, cfg, model, cap=60)
            w.run()
        assert not rec.failed, (case, rec.failed)
        assert rec.statuses and not rec.statuses[-1].startswith("Measuring"), case
        for a in rec.amps:
            assert math.isfinite(a) and 0 < a <= gen * (1 + 1e-9), (case, a)
        over = [i for i, p in enumerate(rec.true_w) if p > maxp * 1.05]
        for i in over:                            # each lowered at once
            assert i + 1 >= len(rec.drives) or rec.drives[i + 1] < rec.drives[i], (case, i)
        assert len(rec.drives) <= 30, (case, kind, rec.drives)


# --------------------------------------------------------------------------- #
# SH10-1 (field side)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("field", ["dut", "notes"])
def test_sh10_1_pasted_control_characters_become_spaces(app, field):
    from PySide6.QtGui import QGuiApplication
    import amp_tab
    tab = amp_tab.AmpTab()
    le = getattr(tab, field)
    QGuiApplication.clipboard().setText("EL84 PP\x0bserial 1234")
    le.setFocus()
    le.paste()
    assert le.text() == "EL84 PP serial 1234"
    assert le.cursorPosition() == len(le.text())
    # every line break and control character, in the middle of the text
    le.setText("abc")
    le.setCursorPosition(1)
    le.insert("X\r\nY\x0cZ W\x85V\x00U\tT")
    assert le.text() == "aX Y Z W V U Tbc"
    assert le.cursorPosition() == len("aX Y Z W V U T")    # after what was inserted
    assert le.hasAcceptableInput()
    tab.deleteLater()


def test_sh10_1_typed_line_break_and_set_text(app):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    import amp_tab
    tab = amp_tab.AmpTab()
    QTest.keyClicks(tab.notes, "new caps")
    tab.notes.insert("\n")
    QTest.keyClicks(tab.notes, "bias 32 mA")
    QTest.keyClick(tab.notes, Qt.Key_Return)
    assert tab.dut_notes() == "new caps bias 32 mA"
    tab.dut.setText("Mullard\n5-10\x0b")                  # from code (settings load)
    assert tab.dut_name() == "Mullard 5-10"
    # the text writes into XML and reads back
    el = ET.Element("p")
    el.text = tab.dut.text() + tab.notes.text()
    assert ET.fromstring(ET.tostring(el)).text == el.text
    tab.deleteLater()


def test_sh10_1_cursor_counts_emoji_as_qt_does(app):
    import amp_tab
    tab = amp_tab.AmpTab()
    le = tab.notes
    le.insert("\U0001F600\U0001F600")
    le.insert("\n")
    assert le.text() == "\U0001F600\U0001F600 "
    assert le.cursorPosition() == 5                         # UTF-16 units
    le.clear()
    le.insert("\U0001F600\U0001F600")
    le.setCursorPosition(2)
    le.insert("\x0bq")
    assert le.text() == "\U0001F600 q\U0001F600"
    assert le.cursorPosition() == 4
    tab.deleteLater()


def test_sh10_1_plain_text_untouched(app):
    import amp_tab
    tab = amp_tab.AmpTab()
    s = "Mullard 5-10 · 2×EL84, 300 V \"rev. B\" <test> & Ω µ \U0001F600"
    tab.dut.setText(s)
    assert tab.dut.text() == s
    tab.deleteLater()


# --------------------------------------------------------------------------- #
# SH10-5
# --------------------------------------------------------------------------- #
def _type(widget, text):
    from PySide6.QtTest import QTest
    widget.selectAll()
    QTest.keyClicks(widget, text)


def _enter(widget):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    QTest.keyClick(widget, Qt.Key_Return)


@pytest.mark.parametrize("ch", [0, 1])
@pytest.mark.parametrize("typed,final", [("10", 10.0), ("10.04", 10.04), ("100", 100.0)])
def test_sh10_5_typed_probe_factor_reaches_the_tabs_on_enter_only(app, ch, typed, final):
    """Retyping "10" over x10 sent x1 first: the Oscilloscope rebuilt its ranges and
    clamped its trigger level for good."""
    import amp_tab
    tab = amp_tab.AmpTab()
    spin = tab.probe[ch]
    spin.setValue(10.0)
    seen = []
    tab.changed.connect(lambda: seen.append(tab.probe_factors()[ch]))
    _type(spin.lineEdit(), typed)
    assert seen == [] and spin.value() == 10.0
    _enter(spin.lineEdit())
    assert spin.value() == pytest.approx(final)
    assert all(v == pytest.approx(final) for v in seen)
    assert bool(seen) == (final != 10.0)
    tab.deleteLater()


def test_sh10_5_arrows_and_set_value_still_act_at_once(app):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    import amp_tab
    tab = amp_tab.AmpTab()
    spin = tab.probe[0]
    spin.setValue(10.0)
    seen = []
    tab.changed.connect(lambda: seen.append(tab.probe_factors()[0]))
    spin.setValue(1.0)
    assert seen == [1.0]
    QTest.keyClick(spin, Qt.Key_Up)
    assert len(seen) == 2 and seen[-1] > 1.0
    tab.deleteLater()


@pytest.fixture
def sandbox(app, tmp_path, monkeypatch):
    import settings_store
    import tiepie_gui
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(tiepie_gui, "QSettings",
                        lambda *a, **k: QSettings(str(tmp_path / "q.ini"), QSettings.IniFormat))
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.No))
    wins = []

    def make():
        w = tiepie_gui.MainWindow()
        w._offer_save = lambda *a: True
        wins.append(w)
        return w
    yield make
    for w in wins:
        w.stop_all()
        w.close()
        w.deleteLater()
    app.processEvents()


def test_sh10_5_scope_trigger_level_survives_retyping_the_probe(app, sandbox):
    """The reviewer's case: CH1 x10, scope range ±80 V, trigger on CH1 at 50 V; "10" typed
    over the probe factor left the trigger at 8 V."""
    w = sandbox()
    amp, scope = w.amp, w.scope
    amp.probe[0].setValue(10.0)
    app.processEvents()
    c = scope.ch_range[0]
    c.setCurrentIndex(c.findText("±80 V"))
    scope.trig_source.setCurrentIndex(0)
    app.processEvents()
    scope.trig_level.setValue(50.0)
    app.processEvents()
    assert scope.trig_level.value() == pytest.approx(50.0)
    for typed in ("10", "10.04"):
        _type(amp.probe[0].lineEdit(), typed)
        _enter(amp.probe[0].lineEdit())
        app.processEvents()
        assert scope.trig_level.value() == pytest.approx(50.0), typed
    assert amp.probe_factors()[0] == pytest.approx(10.04)
    assert c.currentText().startswith("±80")


# --------------------------------------------------------------------------- #
# SH10-6 (contract C1, amp_tab side)
# --------------------------------------------------------------------------- #
def test_sh10_6_committed_text_follows_the_load_in_use(app):
    from PySide6.QtTest import QTest
    import amp_tab
    import settings_store
    tab = amp_tab.AmpTab()
    tab.show()
    le = tab.load.lineEdit()
    assert tab.load.property("committedText") == "8" == tab._load_text
    le.setFocus()
    app.processEvents()
    le.selectAll()
    QTest.keyClicks(le, "1")                                # starting '16', no Enter
    assert tab.load.currentText() != "8"
    assert tab.load.property("committedText") == "8"
    assert settings_store._get(tab.load, "choice") == "8"   # what Ctrl+S stores
    le.editingFinished.emit()                               # Enter / focus out
    assert tab.load.property("committedText") == tab._load_text == tab.load.currentText()
    assert settings_store._get(tab.load, "choice") == tab._load_text
    tab.load.setCurrentText("4.7")                          # settings load, reset
    assert tab.load.property("committedText") == "4.7" == tab._load_text
    tab.load.setCurrentIndex(0)                             # chosen from the list
    assert tab.load.property("committedText") == "4"
    tab.hide()
    tab.deleteLater()


def test_sh10_6_ctrl_s_while_typing_saves_the_load_in_use(app, sandbox, tmp_path):
    from PySide6.QtTest import QTest
    w = sandbox()
    amp = w.amp
    committed = amp._load_text
    w.show()
    le = amp.load.lineEdit()
    le.setFocus()
    app.processEvents()
    le.selectAll()
    QTest.keyClicks(le, "1")
    app.processEvents()
    assert amp._load_text == committed != amp.load.currentText()
    path = str(tmp_path / "s.xml")
    assert w._write(path)
    amp_el = next(t for t in ET.parse(path).getroot().iter("tab")
                  if t.get("name") == "Amplifier")
    vals = {p.get("name"): p.text for p in amp_el.iter("param")}
    assert vals["load"] == committed
