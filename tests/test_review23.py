"""Twenty-third review (FL23, HB23, OD23, SQ23, DS23, SH23, on 55f6cb1).

FL23-1 … 8  Feedback loop: a wide part without valid points is judged by one rule everywhere,
            and only where |T| may pass 1 there; Suggest Cfb needs a sweep down to −10 dB.
HB23-1  ticks at another rate than the mains hum in the same record are no rectifier pulses.
HB23-2  B+ sag: a contact that opens for moments; B+ that rises under load has no verdict.
HB23-3  tap test: idle noise within a few converter steps is refused.
HB23-4  ripple map: a capacitor at 50 … 75 % has aged, also below 1 mV of ripple.
OD23-1  output stage under drive: a cathode lead that comes off ends the run.
OD23-2 … 4  output transformer model, open calibration with another probe, its simulation.
OD23-5  crosstalk: a generator limit lowered to a tenth is no lost signal.
SQ23-1, 2  ringing at Max. output power; a limit raised during or after the climb.
SQ23-3 … 5  oscillation check (CSV, input range on low tones), grid recovery with hum.
DS23-1  more than Max. output power ends the sequence, whatever else the point shows.
DS23-2 … 6  references of other settings, files in dB, percent or volts, the old result.
DS23-8  THD at a fixed power next to Max. output power does not overshoot.
SH23-1 … 4  a stuck generator tried again, simulated CSVs, --help, status colours.

(DS23-7, one clipping channel ends the headroom stage of both, is as documented.)
"Guard" cases passed before the change too. Simulated devices only, no HS3.
"""
import csv
import math
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import test_fix9_power_freq as f9
import test_drive_mode as tdm
import test_fix21_step_xy as f21s
from test_fix19_hum import _records, _train
from test_fix19_shell import _mp, _sequence, app, dialogs, until      # noqa: F401
from test_fix21_files_fft_hum import _file, _sag
from test_review22_loop import M, F, _load, _points, _show, quick, tab           # noqa: F401
from test_review22_shell_fft import _Gen, _close, win                 # noqa: F401
import balance_tab
import bplus_analysis as ba
import crackle_analysis as ca
import crosstalk_tab
import drive_mode
import freq_tab
import grid_block as gb
import headroom as hr
import hs3_common
import loop_gain as lg
import power_tab
import sequence_tab as st
import spectrum_csv
import step_tab
import tap_test
import theme
import tiepie_gui
import xy_tab


# ---------------------------------------------------------------------- Feedback loop
BAD = lg.LoopModel(feedback_db=24.0, c_load=0.33e-6)      # oscillates
F4 = np.geomspace(1, 2e6, 4000)


def _hole(pts, lo, hi):
    return [dict(p, gain_db=math.nan, phase_deg=math.nan) if lo < p["freq_hz"] < hi else p
            for p in pts]


def _holed(f, T, lo, hi):
    return np.where((f > lo) & (f < hi), np.nan, T)


def test_fl23_1_what_if_and_cfb_know_of_the_hole(tab):
    """'Predicted: good' and 'Proposed: 120 pF, stable: yes' for an amplifier that
    oscillates: only the Result tab knew that the points at the crossover are missing."""
    tab.load_c.setValue(0.33)
    _show(tab, _hole(_points(BAD, (8.0, 0.33e-6)), 30e3, 400e3))
    assert tab.margins["hf"]["verdict"] == "unknown"
    tab.cfb_new.setValue(47)
    tab.load_to.setCurrentIndex(0)
    tab.predict()
    for k in ("before", "after"):
        s = tab.pred["compare"][k]
        assert s["hf"]["verdict"] == "unknown" and s["hf"]["pm_deg"] is None
        assert s["stable"] is not True
    tab.suggest_cfb()
    assert tab.search["proposed"] is None and "no valid points" in tab.cfb_reason.text()


@pytest.mark.parametrize("top, known", [(1e5, False), (2e6, True)])
def test_fl23_2_cfb_needs_a_sweep_far_enough_up(tab, top, known):
    """A sweep to 100 kHz: the largest capacitor won, whose effect above it is not seen
    (560 pF, phase margin −11° in truth)."""
    m = lg.LoopModel(feedback_db=20.0, f_res=400e3, q_res=1.5)
    _show(tab, [p for p in _points(m, (8.0, 0.0)) if p["freq_hz"] <= top])
    tab.suggest_cfb()
    assert (tab.search["proposed"] is not None) == known
    if not known:
        assert "sweep further up" in tab.cfb_reason.text()


def test_fl23_3_after_the_swap_too():
    """Reversed leads: 'After the swap: phase margin 145°' for an amplifier that oscillates."""
    m = lg.margins(F, _holed(F, -BAD.measured_t(F), 30e3, 400e3))
    assert m["swapped"]["hf"]["verdict"] == "unknown" and m["swapped"]["hf"]["pm_deg"] is None


@pytest.mark.parametrize("lo, hi", [(1.9e3, 3.3e3), (1.1e6, 1.7e6)])
def test_fl23_4_lost_points_far_from_the_crossover(tab, lo, hi):
    """Points of the second run missing where |T| is +17 or −60 dB: HF 'unknown', and no Cfb."""
    _show(tab, _points(M, (8.0, 0.0), seed=2),
          _hole(_points(M.with_(r_load=None), (0.0, 0.0)), lo, hi))
    after = _load(tab, 4.0, 0.0)
    true = lg.margins(F4, M.with_(r_load=4.0).measured_t(F4))
    assert after["hf"]["verdict"] == true["hf"]["verdict"]
    assert after["hf"]["pm_deg"] == pytest.approx(true["hf"]["pm_deg"], abs=4)
    tab.suggest_cfb()
    assert tab.search["proposed"] is not None


def test_fl23_5_no_square_wave_across_a_gap(tab):
    """'predicted overshoot 3.5 %' beside 'unknown', for a load that makes it oscillate."""
    m = lg.LoopModel(r_out=1.0, l_leak=6e-6)
    _show(tab, _points(m, (8.0, 0.0), seed=2),
          _hole(_points(m.with_(r_load=None), (0.0, 0.0)), 50e3, 400e3))
    assert _load(tab, 8.0, 0.33e-6)["hf"]["verdict"] == "unknown"
    assert "not predicted" in tab._sq_note
    x = tab.sq_new.getData()[0]
    assert x is None or not len(x)


@pytest.mark.parametrize("which", [0, 1])
def test_fl23_6_references_with_lost_points(tab, which):
    """T from two Bode sweeps: a hole in either was joined by a straight line ('good, 121°'
    for an amplifier that oscillates)."""
    cl = BAD.closed_loop(F)
    pts = [[dict(freq_hz=float(f), gain_db=20 * math.log10(abs(v)),
                 phase_deg=math.degrees(np.angle(v)), mode="transfer") for f, v in zip(F, H)]
           for H in (cl * (1 + BAD.measured_t(F)), cl)]
    pts[which] = _hole(pts[which], 30e3, 400e3)
    tab.bode_tab = SimpleNamespace(results=[], refs=SimpleNamespace(
        slots=[SimpleNamespace(points=p) for p in pts]))
    tab.ol_src.setCurrentIndex(0)
    tab.cl_src.setCurrentIndex(1)
    tab.t_from_bode()
    m = tab.margins
    assert m["hf"]["verdict"] == "unknown" and m["stable"] is not True, m["hf"]


def test_fl23_7_no_overall_ms_and_no_line_across_the_hole(tab):
    """'Ms 4.7 dB' from the points left, for 14.4 dB; curves drawn straight across."""
    tab.load_c.setValue(0.22)
    m = lg.LoopModel(c_load=0.22e-6)
    _show(tab, _hole(_points(m, (8.0, 0.22e-6)), 30e3, 400e3))
    assert tab.margins["ms_db"] is None and tab.margins["mt_db"] is None
    f, y = lg.break_at(F, tab.margins["holes"], np.ones(len(F)))
    assert np.isnan(y).any()


@pytest.mark.parametrize("n", [3, 4, 5])
def test_fl23_8_a_lost_point_is_measured_again(n):
    """At 5 points a decade one lost point leaves a wide gap: 'unknown' beside 68° of phase
    margin. The refinement now goes into such gaps."""
    f = np.geomspace(1, 2e6, int(6.3 * n))
    T = M.measured_t(f)
    fc = lg.margins(F4, M.measured_t(F4))["hf"]["fc_hz"]
    lost = int(np.argmin(np.abs(np.log(f / fc))))
    T[lost] = np.nan
    ok = np.isfinite(T)
    for k in range(3):
        new = lg.refine_points(f, T, gaps=k == 0) if k == 0 else lg.refine_points(f, T)
        f = np.r_[f, new]
        T = np.r_[T, M.measured_t(np.array(new, float))]
        i = np.argsort(f)
        f, T = f[i], T[i]
    assert ok.sum() < len(f)
    got = lg.margins(f, T)
    assert got["hf"]["verdict"] == "good", got["hf"]


# ---------------------------------------------------------------------- hum and B+
@pytest.mark.parametrize("hz, pulses", [(119.95, 0), (119.88, 0), (100.04, 1), (50.02, 1)])
def test_hb23_1_ticks_at_another_rate_than_the_mains(hz, pulses):
    """119.95 ticks a second beside clear 50.02 Hz hum: 'Pulses at 120 Hz, in step with the
    mains', a rectifier's."""
    ev, recs = _train(20.0, hz), _records(20.0, 50.02)
    c = ca.summarize(recs, ev, [0, 1])["ch"][0]
    assert c["n_pulse"] == (c["n"] if pulses else 0)


@pytest.mark.parametrize("n, share", [(20, 0.004), (60, 0.004), (12, 0.05)])
def test_hb23_2_a_contact_that_opens_for_moments(n, share):
    """20 breaks spread over the record lower all its parts alike: B+ read 9 % low."""
    fs, m = 97656.25, 65536
    t = np.arange(m) / fs
    rng = np.random.default_rng(1)
    dc = 400 + 3 * np.sin(2 * np.pi * 100 * t) + rng.normal(0, 0.01, m)
    ac = 10 * np.sin(2 * np.pi * 1000 * t) + rng.normal(0, 0.05, m)
    assert not ba.breaks(dc, fs) and not ba.breaks(ac, fs, 1000.0)
    assert not ba.breaks(-dc, fs) and not ba.breaks(rng.normal(0, 0.01, m), fs, 1000.0)
    for a in np.linspace(0, m * 0.95, n).astype(int):
        dc[a:a + int(share * m)] = ac[a:a + int(share * m)] = 0.0
    assert ba.breaks(dc, fs) and ba.breaks(ac, fs, 1000.0)


def test_hb23_2_the_run_reads_such_a_record_again(monkeypatch):
    def chatter(n, ch, x):
        if ch == 1 and n in (1, 2, 9):
            x = x.copy()
            for a in range(0, len(x), len(x) // 40):
                x[a:a + len(x) // (90 if n == 9 else 60)] = 0.0
        return x
    good = _sag(monkeypatch)[0]
    pts, stat, fail, _ = _sag(monkeypatch, chatter)
    assert not fail, fail
    assert pts[0]["b_plus"] == pytest.approx(good[0]["b_plus"], rel=0.01)
    assert [p["b_plus"] for p in pts] == pytest.approx([p["b_plus"] for p in good], rel=0.02)
    assert any("reading again" in s for s in stat)


@pytest.mark.parametrize("load_v, level", [(400.0, None), (302.0, "ok"), (290.0, "ok")])
def test_hb23_2_b_plus_does_not_rise_under_load(load_v, level):
    """'sag −100 %: stiff supply' for an idle B+ read at half its value."""
    idle = dict(b_plus=300.0, lines={})
    s = ba.sag_summary([dict(b_plus=load_v, p_w=10.0, lines={}, max_power=10.0)], idle)
    assert s["level"] == level
    assert ("no verdict" in s["text"]) == (level is None)


@pytest.mark.parametrize("rng, refused", [(8.0, True), (0.2, False), (None, False)])
def test_hb23_3_idle_noise_of_a_few_converter_steps(monkeypatch, rng, refused):
    """±80 V with a 1:10 probe: the idle noise read 0, the trigger level was 0 V, and the last
    step passed for crackle at CH2."""
    class Coarse(tap_test.SimTap):
        def free_capture(self, stop=None):
            out = super().free_capture(stop)
            return [np.round(x / (2 * self.range[ch] / 65536)) * (2 * self.range[ch] / 65536)
                    for ch, x in zip((0, 1), out)]
    monkeypatch.setattr(tap_test, "SimTap", Coarse)
    monkeypatch.setattr(tap_test, "SIM_NOISE", 20e-6)
    monkeypatch.setattr(tap_test, "SIM_HUM", ((50.0, 15e-6),))
    w = tap_test.TapWorker(SimpleNamespace(
        simulate=True, channels=[0, 1], range=rng, factor=5.0, holdoff=0.0, max_taps=1, run=1,
        open_timeout=1.0))
    armed, fail = [], []
    w.armed.connect(lambda a: (armed.append(a), w.stop()))
    w.failed.connect(fail.append)
    w.run()
    assert bool(fail) == refused, fail
    if refused:
        assert "smaller range or Auto" in fail[0] and not armed
    else:
        a = armed[0]
        assert a["level"] >= 4 * 2 * 0.2 / 65536


@pytest.mark.parametrize("v", [0.9e-3, 1.1e-3])
def test_hb23_4_an_aged_capacitor_below_1_mv(v):
    """34 of 47 µF: 'ageing' at 1.1 mV of ripple, 'lost capacity, replace it' at 0.9 mV."""
    att = ba.expected_atten(ba.RC, 100.0, 10e3, 47 * 0.73)

    def meas(x):
        return dict(dc=300.0, mains=50.0, mains_found=True, total=x, hum=x, peak=x,
                    lines={1: 0.0, 2: x}, present={1: False, 2: True}, upper={1: 1e-5, 2: x})
    r = ba.ripple_map([dict(name="a", kind=0, meas=meas(v * att)),
                       dict(name="b", kind=1, value=10e3, c_uf=47.0, meas=meas(v))])[1]
    text = " ".join(r["notes"])
    assert r["level"] == "warn" and "ageing" in text and "replace" not in text


# ---------------------------------------------------------------------- balance, crosstalk
@pytest.mark.parametrize("which", [(1,), (0, 1)])
@pytest.mark.parametrize("gain", [0.0, 29.6])
def test_od23_1_a_cathode_lead_that_comes_off(monkeypatch, which, gain):
    """The power from the difference current read a quarter: up to 3.3 times Max. output
    power."""
    pts = []
    base = drive_mode.SimPushPull

    class Off(base):
        def _channel(self, ch, fs, n, t0):
            v = super()._channel(ch, fs, n, t0)
            return v * 0 if len(pts) >= 5 and ch in which else v
    monkeypatch.setattr(drive_mode, "SimPushPull", Off)
    w = drive_mode.DriveWorker(tdm._cfg(max_power=5.0, gain=gain, turns=25.0, gen_limit=2.0))
    fail = []
    w.point.connect(pts.append)
    w.failed.connect(fail.append)
    w.run()
    assert len(pts) == 5 and fail
    assert "no cathode current any more" in fail[0] and "KeyError" not in fail[0]
    assert "mA at idle" in fail[0]


def test_od23_2_the_model_is_of_the_shown_sweep(app):
    """A new sweep's list at the address of the one before showed that sweep's transformer."""
    import opt_model as om
    t = balance_tab.BalanceTab()
    t.mode.setCurrentIndex(balance_tab.OPTM)
    f = np.geomspace(20, 100e3, 40)
    pts = t.points[balance_tab.OPTM]
    got = []
    for lm in (40e-3, 20e-3):
        q = dict(om.SIM, lm=lm)
        pts[:] = [dict(freq=float(x), z=complex(om.z_secondary(x, q)), live=True, H=0.5,
                       calibrating=False) for x in f]            # the same list object
        r = t._opt_fit()
        assert isinstance(r, dict), r
        got.append(r["p"]["lm"])
    assert got == pytest.approx([40e-3, 20e-3], rel=0.05)
    t.deleteLater()


def test_od23_3_a_calibration_with_another_probe_is_said():
    assert balance_tab.cal_probe_note(10.0, 10.0) == ""
    assert "only approximate" in balance_tab.cal_probe_note(10.0, 1.0)


@pytest.mark.parametrize("probe", [1.0, 10.0])
def test_od23_4_the_simulated_input_with_a_probe(probe):
    """91.7 kΩ ∥ 210 pF for the simulator's 100 kΩ ∥ 120 pF with a 1:10 probe at CH2."""
    c = SimpleNamespace(resolution=14, mode=2, calibrating=False, rs=100e3, probe1=1.0,
                        probe2=probe)
    f = 1e3
    h = balance_tab.SimBalance(c).transfer_h(f) * probe
    y = (1 / h - 1) / c.rs - balance_tab.scope_admittance(f, 100e-12, None, probe)
    assert 1 / y.real == pytest.approx(100e3, rel=0.01)
    assert y.imag / (2 * math.pi * f) == pytest.approx(120e-12, rel=0.02)


@pytest.mark.parametrize("limit", [0.05, 0.01])
def test_od23_5_a_low_limit_is_no_lost_signal(app, monkeypatch, limit):
    monkeypatch.setattr(crosstalk_tab, "wait", lambda *a, **k: None, raising=False)
    c = SimpleNamespace(run=1, direction=0, simulate=True, freqs=list(np.geomspace(20, 2e4, 9)),
                        power=1.0, load=8.0, max_power=10.0, gen_limit=2.0, averages=2,
                        resolution=14, record_length=10000, periods=20, mains=50.0)
    w = crosstalk_tab.CrosstalkWorker(c)
    pts, stat = [], []

    def on(p):
        pts.append(p)
        if len(pts) == 4:
            w.set_gen_limit(limit)
    w.point.connect(on)
    w.status.connect(stat.append)
    w.failed.connect(lambda m: stat.append("FAIL " + m))
    w.run()
    assert len(pts) == 9 and "No signal" not in stat[-1], stat[-1]


# ---------------------------------------------------------------------- square, XY
class _Notch(step_tab.SimStep):
    """Gain 20, 40 % of it in the crossover notch around 0; the output powers are logged."""
    LOG = []

    def _channel(self, ch, fs, n, t0):
        t = t0 + np.arange(n) / fs
        if self.kind == "Square":
            v = self.amp * np.where((t * self.f) % 1 < 0.5, 20.0, -20.0)
        else:
            v = 20.0 * self.amp * np.sin(2 * np.pi * self.f * t)
        v = v - 0.6 * np.tanh(v)
        if ch == 0:
            pk = float(np.max(np.abs(v)))
            type(self).LOG.append(pk * pk / 8.0)
        return v


@pytest.mark.parametrize("at", [2, 3, 5, 8])
@pytest.mark.parametrize("mode", ["square", "xy"])
def test_sq23_2_a_raised_limit_is_climbed_to(monkeypatch, mode, at):
    """The generator limit raised from 0.06 to 12 V: one jump with the gain read inside the
    crossover notch, up to 2.6 times Max. output power."""
    n = [0]

    class Dev(_Notch):
        LOG = []

        def acquire(self, fs, m):
            n[0] += 1
            if n[0] == at:
                w.set_gen_limit(12.0)
            return super().acquire(fs, m)
    c = f21s._cfg(gen_limit=0.06, max_power=5.0, repeat=True, averages=2, power=5.0,
                  level=math.sqrt(40.0))
    if mode == "xy":
        monkeypatch.setattr(xy_tab, "SimXY", Dev)
        w = xy_tab.XYWorker(c)
    else:
        monkeypatch.setattr(step_tab, "SimStep", Dev)
        w = step_tab.StepWorker(c)
    w.result.connect(lambda r: r["round"] >= 4 and w.stop())
    res, fail, _ = f21s._run(w)
    assert not fail, fail
    lim = 5.0 * (2 if mode == "xy" else 1)             # (a sine's peak)
    assert max(Dev.LOG) <= 1.12 * lim, max(Dev.LOG)
    assert Dev.LOG[-1] >= 0.85 * lim                   # and it is followed


def test_sq23_1_the_share_of_ringing_only_goes_down(monkeypatch):
    """An amplifier that clips the ringing: the plateau read as the waveform's peak, and the
    climb's last step drove 1.4 times Max. output power."""
    import step_analysis as sa
    p = []

    class Amp(step_tab.SimStep):
        def _channel(self, ch, fs, n, t0):
            h = lambda fr: sa.amp_response(fr, 2.0, 30e3, 0.05, 20.0)        # noqa: E731
            v = self.amp * sa.periodic_square(h, self.f, fs, n, t0)
            return np.clip(v, -1.4 * math.sqrt(80), 1.3 * math.sqrt(80))

        def acquire(self, fs, n):
            r = super().acquire(fs, n)
            p.append(float(np.std(r[1])) ** 2 / 8)
            return r
    monkeypatch.setattr(step_tab, "SimStep", Amp)
    for f in (1e4, 2e4):
        res, fail, _ = f21s._run(step_tab.StepWorker(
            f21s._cfg(freq=f, level=math.sqrt(80), max_power=10.0)))
        assert not fail and res, fail
    assert max(p) <= 11.0, max(p)


@pytest.mark.parametrize("tone", [50.0, 1000.0])
def test_sq23_4_a_strong_oscillation_on_a_low_tone(monkeypatch, tone):
    """3 V pk at 50 Hz (4 V range) with 1.05 V of parasitic: 'no verdict: the output clipped',
    though only the HS3's input did."""
    class Osc(step_tab.SimStep):
        def _channel(self, ch, fs, n, t0):
            t = t0 + np.arange(n) / fs
            v = 20 * self.amp * np.sin(2 * np.pi * self.f * t)
            return v + (1.05 * np.sin(2 * np.pi * 730e3 * t) if self.amp > 0.1 else 0.0)

        def acquire(self, fs, n):
            fs, a, b = super().acquire(fs, n)
            return fs, *(np.clip(x, -self.now[ch], self.now[ch]) for ch, x in ((0, a), (1, b)))

        def set_range(self, ch, v):
            got = super().set_range(ch, v)
            self.now = {**getattr(self, "now", {0: 8.0, 1: 8.0}), ch: got}
            return got
    monkeypatch.setattr(step_tab, "SimStep", Osc)
    res, fail, _ = f21s._run(step_tab.StepWorker(f21s._cfg(mode=1, osc_freq=tone, level=3.0)))
    assert not fail, fail
    d = res[0]["chans"][0]
    assert not d["clip"] and d["driven"]["verdict"] == "oscillation"


def test_sq23_3_the_csv_has_what_the_verdict_is_on(app, monkeypatch, tmp_path):
    """'15.1 mV (with sidebands)' in the box, 6.6 mV in the CSV; nothing of a locked burst."""
    t = step_tab.StepTab()
    o = dict(verdict="oscillation", line_v=0.0066, line_f=1.25e6, band_rms=0.016, level=0.0151,
             line_harm=3, locked=dict(rms=0.04, f=43e3))
    t.result = dict(mode=1, f=1000.0, fs=5e6, amp=0.1, gain=20.0, load="8", round=1, dead=[],
                  chans={0: dict(idle=dict(o, locked=None), driven=o)}, motorboat=None)
    path = str(tmp_path / "o.csv")
    monkeypatch.setattr(step_tab.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (path, "")))
    t.export_csv()
    rows = list(csv.reader(open(path, encoding="utf-8")))
    i = next(i for i, r in enumerate(rows) if r[:2] == ["channel", "state"])
    d = dict(zip(rows[i], rows[i + 2]))
    assert d["state"] == "driven" and float(d["level_v_rms"]) == 0.0151
    assert d["harmonic_of_tone"] == "3" and float(d["locked_v_rms"]) == 0.04
    assert float(d["locked_freq_hz"]) == 43e3 and float(d["band_rms_v"]) == 0.016
    t.deleteLater()


@pytest.mark.parametrize("hum", [0.0, 0.3])
@pytest.mark.parametrize("phase", [0.0, 1.0, 2.5])
def test_sq23_5_the_time_back_with_hum(hum, phase):
    """0.3 V of hum on a shift of 3 V: 'back within 10 % after 0.44 s' for 35 ms."""
    g = np.arange(-0.12, 0.5, 5e-4)
    dc = np.where(g < 0, -3.0, -3.0 * np.exp(-np.maximum(g, 0) / 0.015)) - 20.0
    dc = dc + hum * np.sin(2 * np.pi * 50 * g + phase)
    sw = np.where(g < 0, 20.0, 2.0)
    m = gb.grid_metrics(g, dc, dc + sw, dc - sw, 0.1, 0.002, -20.0, 2.0, 0.1)
    assert m["blocked"] and m["tau"] == pytest.approx(0.015, rel=0.2)
    assert m["t_back"] is not None and 0.02 < m["t_back"] < 0.055, m["t_back"]


# ---------------------------------------------------------------------- distortion tabs
@pytest.mark.parametrize("mode", ["power", "bandwidth"])
def test_ds23_1_too_much_power_is_the_reason_that_counts(app, monkeypatch, mode):
    """14 W with Max. output power 5 W and THD over its limit: 'Max. THD reached', and the
    sequence went on."""
    class Jump(f9.SeededAmp):
        def capture(self, should_stop=None):
            amp = self.amp
            self.amp = amp * (4.0 if amp > 0.25 else 1.0)
            try:
                return super().capture(should_stop)
            finally:
                self.amp = amp
    k = dict(freqs=[997.0], max_power=5.0, max_thd=3.0, gen_limit=12.0)
    top = []

    class Seen(Jump):
        def capture(self, should_stop=None):
            xs = super().capture(should_stop)
            top.append(float(np.std(xs[0])) ** 2 / 8)
            return xs
    if mode == "power":
        w = power_tab.PowerSweepWorker(f9._cfg(**k))
    else:
        w = freq_tab.FreqSweepWorker(f9._cfg(mode=1, **k))
    _, stat = f9._run(w, monkeypatch, Seen)
    assert max(top) > 6.0                                  # (the case is there)
    assert w.safety_stop and "above the max. output power" in w.safety_stop, stat[-1]


def _snap(**k):
    return dict(dict(thr=1.0, load=8.0, f=1000.0, channels=[0], stages=[], dead=[], capped={}),
                **k)


def test_ds23_2_the_headroom_reference_names_its_settings():
    text, other = hr.ref_settings(_snap(), _snap(thr=10.0, load=16.0))
    assert other and "10 % THD" in text and "16 Ω" in text
    assert not hr.ref_settings(_snap(), _snap(f=999.4))[1]


def test_ds23_3_the_reference_names_its_load(app):
    t = freq_tab.FreqTab() if hasattr(freq_tab, "FreqTab") else freq_tab.ThdFreqTab()
    t.cfg = f9._cfg(load=8.0)
    t.reference = (0, [])                # as the tab stores it: {} failed at the next redraw,
                                         # a theme change in another test (review R24-16)
    t.ref_settings = t._settings_snapshot()
    assert "into 8 Ω" in t._reference_text()
    t.cfg = f9._cfg(load=4.0)
    assert "into 8 Ω" in t._reference_text() and not t._reference_mismatch()
    t.deleteLater()


def _table(head, sep=",", third=False):
    return head + "\n" + "".join(
        sep.join([str(100 * i), "0.5", "-60.25"] if third else [str(100 * i), "-60.25"]) + "\n"
        for i in range(1, 60))


@pytest.mark.parametrize("head", ["Frequency (Hz) Voltage (dBV)", "Frequency (Hz) V out (dB)",
                                  "Frequency (Hz) V(out) dB", "Hz V dB"])
def test_ds23_4_levels_in_db_under_a_name_with_voltage(tmp_path, head):
    d = spectrum_csv.load(_file(tmp_path, _table(head, " ")))
    assert d["dbv"][0] == -60.25


@pytest.mark.parametrize("name", [
    "Amplitude (Vp)", "Amplitude (Vpeak)", "Level mVp", "Pegel (Vss)", "Spannung", "Power (W)",
    "Power (mW)", "Level (%)", "% of H1", "SPL (Pa)", "Amplitude linear"])
def test_ds23_5_other_units_are_refused(tmp_path, name):
    with pytest.raises(ValueError, match="needs them in dB"):
        spectrum_csv.load(_file(tmp_path, _table("Frequency (Hz)," + name)))


@pytest.mark.parametrize("name", ["Level", "Magnitude", "Level (dBV)", "dB(A)", "Level vs f"])
def test_ds23_5_guard_levels_in_db(tmp_path, name):
    d = spectrum_csv.load(_file(tmp_path, _table("Frequency (Hz)," + name)))
    assert d["dbv"][0] == -60.25


def test_ds23_5_the_column_in_db_is_taken(tmp_path):
    text = _table("Frequency (Hz),Amplitude (V),Level (dBV)", third=True)
    assert spectrum_csv.load(_file(tmp_path, text))["dbv"][0] == -60.25


def test_ds23_6_the_old_result_stays_unexported(app, win):
    t = next(w for w in win._measuring_tabs() if type(w).__name__ == "DistortionTab")
    t.simulate.setChecked(True)
    t.start()
    try:
        assert until(app, lambda: t.latest is not None and t.save_btn.isEnabled(), 20.0)
        t.range.setCurrentIndex(1)                       # 0.2 V: every capture clips
        assert until(app, lambda: t._stale, 20.0)
    finally:
        t.stop_measurement()
        until(app, lambda: not t.is_running() and t.start_btn.isEnabled(), 10.0)
    assert not t.save_btn.isEnabled()
    t.range.setCurrentIndex(4)


@pytest.mark.parametrize("a0, limit", [(0.2, 1.0), (0.4, 1.0), (0.1, 0.1)])
def test_ds23_8_a_rising_gain_next_to_the_limit(app, monkeypatch, a0, limit):
    """THD at 1 W with Max. output power 1 W and a gain that rises with level: 5 … 20 % above
    it, and a safety stop."""
    w = freq_tab.FreqSweepWorker(f9._cfg(freqs=[997.0, 3000.0], power=limit, max_power=limit,
                                         bandwidth=80e3))
    pts, stat = f9._run(w, monkeypatch, f9._expanding(a0, 0.6))
    assert len(pts) == 2 and not w.safety_stop, stat[-1]
    for p in pts:
        assert 0.95 * limit <= max(p["power"]) <= 1.05 * limit


# ---------------------------------------------------------------------- shell
@pytest.fixture
def stuck(monkeypatch):
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.0)
    assert _close(_Gen()) is False and hs3_common.generator_stuck()
    yield
    good = _Gen()
    good.ok = True
    _close(good)
    assert not hs3_common.generator_stuck()


class _Dev:
    def __init__(self, ok):
        self.gen = _Gen()
        self.gen.ok = ok

    def close(self):
        return _close(self.gen)


@pytest.mark.parametrize("sim, dev, goes", [(False, "ok", True), (False, "bad", False),
                                            (False, "none", False), (True, "none", True)])
def test_sh23_1_a_sequence_after_the_cable_was_out(app, tmp_path, monkeypatch, stuck, sim, dev,
                                                   goes):
    """The USB cable pulled and plugged in again: the generator is off, but every sequence,
    a simulated one too, stopped at its first step."""
    import settings_store

    def opened():
        if dev == "none":
            raise RuntimeError("No HS3 found")
        return _Dev(dev == "ok")
    monkeypatch.setattr(st, "_open_hs3", opened)
    monkeypatch.setattr(settings_store, "default_folder", lambda *a: str(tmp_path))
    s = _sequence([st.STEPS[0]], tmp_path)
    s._active = False
    asked = []
    s._ask_wiring = lambda *a: asked.append(1) or "stop"
    s.simulate.setChecked(sim)
    for cb in s.steps:
        cb.setChecked(cb is s.steps[0])
    try:
        s.start()
        assert until(app, lambda: not s._active, 5.0)
        assert bool(asked) == goes
        if not goes:
            assert "next measurement or test sequence" in s.log.toPlainText()
    finally:
        s._poll.stop()
        s.deleteLater()


def test_sh23_2_simulated_files_say_so(app, tmp_path):
    s = _sequence([st.STEPS[0]], tmp_path)
    try:
        assert ["# Simulated", "yes"] in s._rows()
        s._sim = False
        assert ["# Simulated", "yes"] not in s._rows()
    finally:
        s.deleteLater()


def test_sh23_3_help_into_a_file():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
    r = subprocess.run([sys.executable, "-B", os.path.join(root, "bode_hs3.py"), "--help"],
                       capture_output=True, env=dict(env, PYTHONIOENCODING="cp1252"), cwd=root,
                       timeout=60)
    assert r.returncode == 0 and b"--fstart" in r.stdout, r.stderr[-300:]


def _contrast(a, b):
    def lum(h):
        v = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        v = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
    a, b = sorted((lum(a), lum(b)), reverse=True)
    return (a + 0.05) / (b + 0.05)


@pytest.mark.parametrize("dark", [False, True])
def test_sh23_4_status_texts_can_be_read(dark):
    back = theme.DARK["window"] if dark else "#f3f4f6"
    for c in (tiepie_gui.STATE_READY, tiepie_gui.STATE_BUSY, ba.LEVEL_COLORS["ok"],
              ba.LEVEL_COLORS["warn"]):
        shown = theme.DARK_MAP.get(c.lower(), c) if dark else c
        assert _contrast(shown, back) >= 4.5, (c, shown)
