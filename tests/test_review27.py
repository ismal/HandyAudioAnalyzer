"""Twenty-seventh review (HB27, SH27, DS27, SQ27, FL27, OD27, on 4a8ca89).

HB27-1 … 4  crackle among faint clicks; AC coupling on B+ seen through a probe; the largest
            ripple the converter hides; curves of the ripple map at a node without a figure.
SH27-2, 3   the same node again above a branch gets no verdict; a low gain is no dead channel.
DS27-1 … 4  multitone power behind an output transformer; the quieter channel of a headroom run;
            an IMD sweep of cold output tubes; files that say they are simulated.
SQ27-1 … 4  the volume turned while the level is set or held; hum as large as the square wave.
FL27-1 … 4  live trim with lost points, more than one crossover, the closed-loop curves.
OD27-1 … 4  LTspice files, columns in volts, phase before gain; crosstalk in a dead channel.

"Guard" cases passed before the change too. Simulated devices only, no HS3.
"""
import csv
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

import test_fix10_imd as f10i
import test_fix21_step_xy as f21s
import test_review24 as r24
import test_review25 as r25
import test_review26 as r26
from test_fix19_shell import app, until                                 # noqa: F401
from test_review22_loop import quick, tab                               # noqa: F401
import bode_refs
import bplus
import bplus_analysis as ba
import crackle_analysis as ca
import headroom
import imd_tab
import loop_tab
import step_tab
import xy_tab

NAN = math.nan


# -------------------------------------------------------------------------- hum pages (HB27, SH27)
def _clicks(per_min, clear, seconds=120.0):
    """CH2's own clicks at random times: per_min a minute, `clear` of them a minute at 3 x the
    level, the rest just above it."""
    rng = np.random.default_rng(1)
    recs, ev = r24._records(seconds, 50.01), []
    n = int(per_min * seconds / 60)
    t = np.sort(rng.uniform(1.0, seconds - 1.0, n))
    over = rng.uniform(1.05, 1.4, n)
    over[rng.choice(n, int(clear * seconds / 60), replace=False)] = 3.0
    for r in recs:
        for a, o in zip(t, over):
            if r["t"] + .003 < a < r["t"] + r["dur"] - .003:
                e = dict(r24._ev(a, peak=o * 1e-3), ch=1, ratio=8 * o, over=o, both=False)
                e["parts"] = np.array([(a, o * 1e-3, 3e-4, o)])
                ev.append(e)
    return ca.summarize(recs, ev, [0, 1])


def _text(s, *a):
    return " ".join(t for lv, t in ca.verdict(s, [0, 1], *a) if "CH2" in t)


def test_hb27_1_clear_clicks_among_many_faint_ones_are_crackle():
    assert "CH2 crackles" in _text(_clicks(100, 8))


def test_hb27_1_guard_hardly_any_clear_one():
    s = _clicks(100, 0)
    assert "faint clicks" in _text(s) and "lower “Event at”" in _text(s)


def test_hb27_1_no_lower_event_at_at_the_lowest():
    text = _text(_clicks(100, 0), True)
    assert "at its lowest" in text and "Measure again with a lower" not in text


@pytest.mark.parametrize("dc", [4.2, 42.0, -3.5])
@pytest.mark.parametrize("steps", ["few", "flat"])
def test_hb27_2_b_plus_behind_a_probe_whose_factor_is_off(dc, steps):
    text = r26._advice(dc, steps)
    assert "never use it on B+" in text and "probe factor" in text
    assert ": use AC coupling" not in text and "check the lead" not in text


def test_hb27_2_guard_no_signal_at_all():
    assert "no signal arrives" in r26._advice(0.0, "flat")


@pytest.mark.parametrize("true", [0.55, 0.65, 0.69])
def test_hb27_3_the_largest_ripple_two_codes_can_hide(true):
    step = 800.0 / 32768
    m = ba.analyze_node(r26._quantised(true * step, step, 0.02, 17121.5 * step), 97656.25, 418.0,
                        50.0, step=step)
    assert m["present"][2] or m["upper"][2] >= true * step


def test_hb27_4_no_line_across_a_node_without_a_figure(app):                            # noqa
    step = 800.0 / 32768

    def meas(v, noise):
        return dict(ba.analyze_node(r26._quantised(v, step, noise, 17121.5 * step), 97656.25,
                                    418.0, 50.0, step=step), simulated=True)
    p = bplus.RipplePage()
    try:
        p.set_rows_text(json.dumps([["Res", 0, "", "47"], ["Screen", 1, "4.7k", "47"],
                                    ["Input", 1, "22k", "22"]]))
        p.meas = [meas(0.5, 0.5), meas(1e-3, 0.1), meas(0.05, 0.5)]
        p.recompute()
        lines = [it.getData() for it in p.plot.getPlotItem().listDataItems()
                 if it.opts["pen"] is not None and len(it.getData()[0]) > 1]
    finally:
        p.close()
    assert lines
    for x, y in lines:
        assert 1 in np.round(x) and np.isnan(y[list(np.round(x)).index(1)])


def _node(kind, v1, v2, name="", value=None):
    return dict(name=name, kind=kind, value=value, c_uf=47.0, meas=dict(
        dc=300.0, mains=50.0, mains_found=True, mains_note="", total=v2,
        lines={1: v1, 2: v2}, present={1: True, 2: True}, upper={1: v1, 2: v2}))


def test_sh27_2_the_start_of_a_branch_gets_no_rectifier_verdict():
    """A choke lowers 100 Hz four times more than 50 Hz: 15 % there says nothing."""
    nodes = [_node(ba.FIRST, 0.05, 2.0), _node(ba.LC, 0.015, 0.05, value=10.0)]
    again = ba.ripple_map([*nodes, _node(ba.AGAIN, 0.015, 0.05)])[2]
    assert again["level"] not in ("warn", "bad")
    assert any("no verdict of its own" in n for n in again["notes"])
    second = ba.ripple_map([*nodes, _node(ba.FIRST, 0.015, 0.05)])[2]   # guard: another supply
    assert second["level"] in ("warn", "bad")


def test_sh27_3_a_low_gain_beside_a_lower_one_is_not_dead(app):                         # noqa
    note, cells = r26._gain_page([r25._gain_result(0.14, 0.097)])
    assert "dead" not in note and "Hardly any signal" not in note and "–" not in cells["Gain"]


def test_sh27_3_both_gone_at_the_second_level(app):                                     # noqa
    note, _ = r26._gain_page([r25._gain_result(20.0, 20.0), r25._gain_result(7e-5, 2e-4)])
    assert "there was at the one before" in note and "the volume up" not in note


# ------------------------------------------------------------------------- IMD, headroom (DS27)
def _imd(**k):
    out = f10i._run_worker(f10i._cfg(**k))
    assert not out["failed"]
    return [r["point"] for r in out["res"]], out["st"]


@pytest.mark.parametrize("fc", [30e3, 18e3])
def test_ds27_1_multitone_power_behind_an_output_transformer(monkeypatch, fc):
    f10i.fast_time(monkeypatch)

    class Sim(imd_tab.SimImd):
        def load(self, buf):
            super().load(buf)
            r = np.fft.rfftfreq(len(self.buf), 1 / self.fa) / fc
            self.buf = np.fft.irfft(np.fft.rfft(self.buf) / (1 - r * r + 1j * r / 0.65),
                                    len(self.buf))
        amplifier = staticmethod(lambda x, ch: 20 * x)
    monkeypatch.setattr(imd_tab, "SimImd", Sim)
    pts, _ = _imd(method="multitone", power=1.0)
    assert max(pts[-1]["p"]) == pytest.approx(1.0, rel=0.02)
    assert not pts[-1]["at_limit"]


@pytest.mark.parametrize("at_limit", [True, False])
def test_ds27_1_what_a_low_power_is_put_down_to(app, at_limit):                         # noqa
    t = imd_tab.ImdTab()
    try:
        t.setup = f10i.FakeSetup()
        t.update_from_setup()
        t.simulate.setChecked(True)
        t.power.setValue(1.0)
        t.repeat.setChecked(False)
        t.start()
        assert until(app, lambda: not t.is_running() and t.last, 60)
        t.level = (*t.level[:2], 0.5, *t.level[3:])
        t.last["point"]["at_limit"] = at_limit
        t.status.setText("Done")
        t._on_finished()
        text = t.status.text()
    finally:
        t.close()
    assert ("generator limit" in text) == at_limit
    assert ("the output changed after" in text) != at_limit


def _cold(x, ch):
    """Output tubes cut off at idle: a notch of ±0.6 V, clipping at 16 V."""
    y = 20 * x
    y = np.sign(y) * np.maximum(np.abs(y) - 0.6, 0.1 * np.minimum(np.abs(y), 0.6))
    return np.clip(y, -16.0, 16.0)


def test_ds27_3_a_sweep_goes_on_while_the_crossover_distortion_falls(monkeypatch):
    f10i.fast_time(monkeypatch)
    f10i._sim(monkeypatch, _cold)
    levels = imd_tab.sweep_levels(0.1, 10.0, 5)
    pts, st = _imd(sweep=True, power=0.1, levels=levels)
    imd = [p["main"][0][0] for p in pts]
    assert imd[0] > imd_tab.SWEEP_STOP and max(pts[-1]["p"]) > 5.0
    assert min(imd) < 0.5 * imd[0]


def test_ds27_3_guard_it_ends_past_clipping(monkeypatch):
    f10i.fast_time(monkeypatch)
    f10i._sim(monkeypatch, lambda x, ch: np.clip(20 * x, -8.0, 8.0))
    levels = imd_tab.sweep_levels(0.5, 100.0, 5)
    pts, st = _imd(sweep=True, power=0.5, max_power=200.0, levels=levels)
    assert "past clipping" in st[-1] and len(pts) < len(levels)
    assert pts[-2]["main"][0][0] <= imd_tab.SWEEP_STOP


def test_ds27_2_the_quieter_channel_did_not_reach_the_cap(monkeypatch):
    monkeypatch.setattr(headroom, "SIM", [dict(gain=14.0, v0=20.0), dict(gain=11.0, v0=22.0)])
    monkeypatch.setattr(headroom, "SAG", dict(sigma=0.0, tau=0.08))
    monkeypatch.setattr(step_tab.time, "sleep", lambda s: None)
    monkeypatch.setattr(headroom.HeadroomWorker, "_settle",
                        lambda s, x, dev=None: s._adopt_limit())
    res = []
    w = headroom.HeadroomWorker(SimpleNamespace(
        run=1, f=1000.0, channels=[0, 1], thr=3.0, lengths=False, load=8.0, max_power=10.0,
        gen_limit=12.0, simulate=True, probes=None))
    w.result.connect(res.append)
    w.run()
    html = headroom.summary_html(res[-1])
    ch1, ch2 = html.split("<b style=")[1:3]
    assert "not reached up to 10 W" in ch1 and "the other channel" not in ch1
    assert "not reached up to 10 W" not in ch2 and "the other channel came to the limit first" in ch2
    top = max(p["ch"][1]["p"] for p in res[-1]["stages"][0]["points"])
    assert headroom.fmt_w(top) in ch2 and top < 8.0


def _first_rows(path):
    return list(csv.reader(open(path, encoding="utf-8")))


@pytest.mark.parametrize("sim", [True, False])
def test_ds27_4_ripple_and_sag_files_say_simulated(app, tmp_path, sim):                 # noqa
    setup = SimpleNamespace(dut_name=lambda: "Amp", dut_notes=lambda: "")
    p = bplus.RipplePage()
    try:
        p.set_meas(0, dict(_node(ba.FIRST, 0.05, 2.0)["meas"], simulated=sim, hum=2.0, peak=3.0))
        bplus.write_ripple_csv(tmp_path / "r.csv", p, setup)
    finally:
        p.close()

    class Point(dict):
        def __missing__(self, k):
            return 0.0
    lines = dict.fromkeys(range(1, 7), 0.1)
    bplus.write_sag_csv(tmp_path / "s.csv", [
        Point(kind="idle", b_plus=400.0, lines=lines),
        Point(kind="sine", p_w=5.0, b_plus=380.0, lines=lines)],
        SimpleNamespace(f=1000.0, settle=2.0, load=8.0, simulate=sim), setup)
    for name in ("r.csv", "s.csv"):
        assert (["# Simulated", "yes"] in _first_rows(tmp_path / name)) == sim


# ------------------------------------------------------------------------ square wave, XY (SQ27)
def test_sq27_1_the_output_seen_is_used_once(monkeypatch):
    """Volume up and the limit raised, then lowered again before the next capture."""
    vol = [1.0]

    def out(a):
        return 20 * vol[0] * a
    w, drives, read = r24._climber(monkeypatch, out)
    gain = w._climb(None, 20.0, 0.05, 0, lambda: 4.0, read)
    gain = r26._follow(w, gain, 4.0, read)
    w._seen = w._driven, lambda: 4.0                            # the last capture, before it
    vol[0] = 1.3
    gain = r26._follow(w, gain, 6.0, read)
    assert out(w._driven) == pytest.approx(6.0, rel=0.1)
    n = len(drives)
    r26._follow(w, gain, 5.0, read)
    assert out(w._driven) == pytest.approx(5.0, rel=0.1)
    assert max(out(a) for a in drives[n:]) < 1.1 * 5.0


@pytest.mark.parametrize("vol", [0.25, 0.5])
def test_sq27_2_the_volume_turned_down_as_the_limit_is_raised(monkeypatch, vol):
    """Both before the next capture: the climb starts from an output that is no longer there."""
    now = [1.0]

    def out(a):
        return 20 * a * now[0]
    w, drives, read = r24._climber(monkeypatch, out)
    gain = w._climb(None, 20.0, 0.05, 0, lambda: 4.0, read)
    gain = r26._follow(w, gain, 4.0, read)
    w._seen = w._driven, lambda: 4.0
    now[0], n = vol, len(drives)
    r26._follow(w, gain, 4.9, read)
    assert out(w._driven) == pytest.approx(4.9, rel=0.1)
    assert max(out(a) for a in drives[n:]) < 1.1 * 4.9


class _Volume:
    """A simulated amplifier whose gain is G x the volume V, the same for both channels."""
    V = 1.0


def _turning(monkeypatch, worker, run, when):
    """Runs the worker; when: {results so far: volume}."""
    monkeypatch.setattr(step_tab.time, "sleep", lambda s: None)
    got = []

    def on(r):
        got.append(r)
        _Volume.V = when.get(len(got), _Volume.V)
        if len(got) == 7:
            worker.stop()
    worker.result.connect(on)
    worker._dead = []
    _Volume.V = 1.0
    try:
        run()
    except step_tab.Aborted:
        pass
    return got


def test_sq27_3_the_square_waves_gain_is_that_of_the_round(monkeypatch):
    class Sim(step_tab.SimStep):
        def _channel(self, ch, fs, n, t0):
            x = self.amp * np.sign(np.sin(2 * np.pi * self.f * (t0 + np.arange(n) / fs)))
            return 20 * _Volume.V * x if self.kind else 0 * x
    c = f21s._cfg(mode=0, level=4.0, repeat=True, averages=1)
    w = step_tab.StepWorker(c)
    got = _turning(monkeypatch, w, lambda: w._square(Sim(c)), {2: 0.5, 4: 1.0})
    assert got[1]["gain"] == pytest.approx(20.0, rel=0.05)
    assert got[3]["gain"] == pytest.approx(10.0, rel=0.05)
    assert got[3]["gain_peak"] == pytest.approx(10.0, rel=0.05)
    assert got[-1]["gain"] == pytest.approx(20.0, rel=0.05)


def test_sq27_3_xy_says_that_the_output_is_another_one(app, monkeypatch):               # noqa
    from test_fix10_xy_hum import _xy_cfg
    real = xy_tab.SimXY

    class Sim(real):
        def acquire(self, *a, **k):
            got = super().acquire(*a, **k)
            return (*got[:-2], *(x * _Volume.V for x in got[-2:]))
    c = _xy_cfg(repeat=True, averages=1)
    w = xy_tab.XYWorker(c)
    dev = Sim(c)
    dev.should_stop = lambda: False
    w._p_actual = None
    got = _turning(monkeypatch, w, lambda: w._measure(dev), {2: 0.5})
    assert not got[1]["other_amp"] and got[-1]["other_amp"]
    assert got[-1]["gain"] == pytest.approx(0.5 * got[1]["gain"], rel=0.05)
    assert got[-1]["power_achieved"] == pytest.approx(0.25, rel=0.1)


@pytest.mark.parametrize("hum", [0.0, 0.3, 1.0, 1.5, 3.0, 6.0])
def test_sq27_4_hum_as_large_as_the_square_wave(hum):
    fs, f, n = 200e3, 1000.0, 40000
    t = np.arange(n) / fs + 1.3e-4
    rng = np.random.default_rng(2)
    x = (0.5 * np.sign(np.sin(2 * np.pi * f * t)) + hum * np.sin(2 * np.pi * 50 * t + 1)
         + 0.3 * hum * np.sin(2 * np.pi * 100 * t) + rng.normal(0, 5e-3, n))
    assert step_tab.StepWorker._square_rms(x, fs, f) == pytest.approx(0.5, rel=0.06)


def test_sq27_4_one_channel_in_the_hum_does_not_end_the_run(monkeypatch):
    class Sim(step_tab.SimStep):
        def _channel(self, ch, fs, n, t0):
            t = t0 + np.arange(n) / fs
            x = self.amp * np.sign(np.sin(2 * np.pi * self.f * t))
            y = (20.0, 1.5)[ch] * x if self.kind else 0 * x
            return y + (0.0, 1.0)[ch] * np.sin(2 * np.pi * 50 * t) + self.rng.normal(0, 3e-3, n)
    c = f21s._cfg(mode=0, level=2.0, averages=2, channels=[0, 1])
    monkeypatch.setattr(step_tab, "SimStep", Sim)
    monkeypatch.setattr(step_tab.time, "sleep", lambda s: None)
    res, fail, _ = f21s._run(step_tab.StepWorker(c))
    assert not fail and set(res[-1]["chans"]) == {0, 1}
    assert np.ptp(res[-1]["chans"][1]["y"]) == pytest.approx(0.3, rel=0.25)


# ------------------------------------------------------------------------------ live trim (FL27)
def _sharp(f, cfb=0.0):
    r = 1j * np.asarray(f, float) / 2.2e5
    return (30 / ((1 + 1j * f / 4e3) * (1 + 1j * f / 3e5)) * (1 + 0.6 * r / (1 + r / 25 + r * r))
            * (1 + 1j * f / 4e5 * cfb) / (1 + 1j * f / 4e6 * cfb))


def test_fl27_1_the_levels_after_two_lost_points(monkeypatch):
    """The two points on either side of a resonance lost in the second pass."""
    monkeypatch.setattr(r24, "_peaky", _sharp)
    real = loop_tab.points_t
    lost = [0]

    def points_t(pts):
        f, T = real(pts)
        lost[0] += 1
        if lost[0] == 2:                            # the second pass
            k = np.argsort(np.abs(np.log(f / 2.2e5)))[:3]
            T = np.where(np.isin(np.arange(len(f)), k), complex(NAN, NAN), T)
        return f, T
    monkeypatch.setattr(loop_tab, "points_t", points_t)
    seen, c = r26._trim_run(monkeypatch, passes=4, turned=0.0)
    assert lost[0] >= 3 and max(v for _, v in seen) < 1.5 * c.vy_target_pk


def test_fl27_1_a_new_point_beyond_the_sweep_starts_lower(monkeypatch):
    """Above it nothing is known of a resonance between two points: 2.5 x the target."""
    monkeypatch.setattr(r24, "_peaky", lambda f, cfb=0.0: 30 / (
        (1 + 1j * f / 4e3) * (1 + 1j * f / 3e5)) * (
        1 + 0.1 * (1j * f / 2.9e5) / (1 + 1j * f / 2.9e5 / 60 + (1j * f / 2.9e5) ** 2)))
    real = loop_tab.trim_extra
    monkeypatch.setattr(loop_tab, "trim_extra", lambda *a: [*real(*a), 2.9e5])
    seen, c = r26._trim_run(monkeypatch, passes=3, cut=1.5e5, turned=0.0)
    new = [v for f, v in seen if f == 2.9e5]
    assert len(new) == 2 and max(new) < 1.5 * c.vy_target_pk


def test_fl27_2_lost_points_at_f180_give_no_gain_margin(tab, monkeypatch):              # noqa
    import test_review22_loop as r22
    real = r22._points
    monkeypatch.setattr(r22, "_points", lambda m, *a: [     # f180 far below |T| = 1
        dict(p, gain_db=p["gain_db"] - 14.0) for p in real(m, *a)])
    hf = r26._trim_pass(tab)
    assert tab.trim["margins"]["hf"]["gm_db"] is not None
    f = np.array(sorted(p["freq_hz"] for p in tab.trim["points"]))
    i = int(np.searchsorted(f, hf["f180_hz"]))
    r26._trim_pass(tab, lost=(f[i - 2] * 1.001, f[i + 1] * 0.999))
    now = tab.trim["margins"]["hf"]
    assert now["f180_hz"] is None and now["gm_db"] is None
    assert now["verdict"] in ("unknown", "poor")
    assert "points lost: no valid T" in tab.big.text() and "moved" not in tab.big.text()
    rows = {q: v for q, v, _ in loop_tab.results_rows(tab.margins, trim=tab.trim)}
    assert "points lost" in rows["live trim warning"]


def test_fl27_2_lost_points_elsewhere_are_named_too(tab):                               # noqa
    hf = r26._trim_pass(tab)
    f = np.array(sorted(p["freq_hz"] for p in tab.trim["points"]))
    i = int(np.searchsorted(f, 1.2 * hf["f180_hz"])) + 1
    r26._trim_pass(tab, lost=(f[i - 1] * 1.001, f[i + 2] * 0.999))
    assert tab.trim["margins"]["hf"]["gm_db"] is not None
    assert "points lost" in tab.big.text()


def test_fl27_2_a_gap_of_the_full_sweep_is_not_f180_that_moved():
    now, full = r26._hf(2.3e5), dict(r26._hf(3.1e5), holes=[(2.0e5, 3.0e5)], f_ref=1000.0)
    text = loop_tab.trim_warning(now, full)
    assert "moved" not in text and "the full sweep has no valid T" in text
    full["holes"] = [(30.0, 60.0)]                              # guard: on the other side
    assert "f180 has moved" in loop_tab.trim_warning(now, full)


def test_fl27_3_the_predicted_closed_loop_breaks_with_the_measured_one(tab):            # noqa
    f = np.geomspace(20, 5e5, 60)
    gap = (f > 6e4) & (f < 1.5e5)
    tab.bode_tab = SimpleNamespace(results=[
        dict(freq_hz=float(x), gain_db=NAN if g else 26.0, phase_deg=NAN if g else -1.0)
        for x, g in zip(f, gap)])
    tab.pred = dict(f=f, ratio=np.ones(len(f), complex))
    try:
        tab._draw_closed_loop()
        for c in (tab.cl_meas, tab.cl_new):
            assert np.isnan(c.getData()[1]).sum() == 1
            assert c.opts["symbol"] is not None                 # a single point between two gaps
    finally:
        tab.pred = None


def test_fl27_4_points_at_every_crossing():
    hf = dict(f180_hz=5e5, fc_hz=2e5, crossovers=[dict(f_hz=x) for x in (2e5, 6.9e5, 7.9e5)])
    extra = loop_tab.trim_extra([], [1e5, 3e5, 1e6], hf)
    for x in (2e5, 5e5, 6.9e5, 7.9e5):
        assert any(abs(e / x - 1) < 0.01 for e in extra)
    assert loop_tab.trim_extra(extra, [1e5, 3e5, 1e6], hf) == extra
    assert len(extra) <= sum(n for n, _ in loop_tab.TRIM_AT) + 2 * loop_tab.TRIM_AT[1][0]


def test_fl27_4_an_uncertain_phase_is_said():
    now = dict(r26._hf(2.3e5), warnings=["The phase changes by 168° between 733 kHz and 989 kHz"])
    assert "PM is uncertain" in loop_tab.trim_warning(now, r26._hf(2.3e5))
    assert loop_tab.trim_warning(dict(now, warnings=["LF: other"]), r26._hf(2.3e5)) == ""


# --------------------------------------------------------------------- Bode files, channels (OD27)
def _load(tmp_path, text, encoding="utf-8"):
    path = tmp_path / "b.txt"
    path.write_bytes(text.encode(encoding))
    return [(p["freq_hz"], p["gain_db"], p["phase_deg"])
            for p in bode_refs.load_bode_csv(str(path))]


def _cell(g, p):
    return f"({g:.6e}dB,{p:.6e}°)"


WANT = [(10.0, -3.5, 20.5), (1000.0, -1.5, 10.5)]


@pytest.mark.parametrize("encoding", ["utf-8", "cp1252"])
def test_od27_1_ltspice_with_two_traces(tmp_path, encoding):
    text = "Freq.\tV(out)\tV(mid)\n" + "".join(
        f"{f:.6e}\t{_cell(g, p)}\t{_cell(g - 20, p - 90)}\n" for f, g, p in WANT)
    assert _load(tmp_path, text, encoding) == WANT


def test_od27_1_ltspice_runs_of_a_step(tmp_path):
    rows = "".join(f"{f:.6e}\t{_cell(g, p)}\n" for f, g, p in WANT)
    one = "Freq.\tV(out)\nStep Information: C=1n  (Run: 1/2)\n" + rows
    with pytest.raises(ValueError, match="several runs"):
        _load(tmp_path, one + "Step Information: C=2n  (Run: 2/2)\n" + rows)
    assert _load(tmp_path, one) == WANT                         # guard


@pytest.mark.parametrize("unit", ["Vrms", "mVrms", "Vpp", "Vpk", "Vp", "Veff", "mV"])
def test_od27_3_volts_are_no_phase(tmp_path, unit):
    got = _load(tmp_path, f"Frequency;Left ({unit});Right ({unit})\n10;-3,5;20,5\n1000;-1,5;10,5\n")
    assert got == [(f, g, None) for f, g, _ in WANT]


@pytest.mark.parametrize("head", ["Frekvens;Fas;Nivå dB", "Frequenz;Winkel °;Pegel (dB)",
                                  "Frekvence;Fáze;Úroveň", "Messung;A;B\nHz;deg;dB"])
def test_od27_4_the_phase_before_the_gain(tmp_path, head):
    assert _load(tmp_path, head + "\n10;20,5;-3,5\n1000;10,5;-1,5\n") == WANT


def test_od27_3_two_channels_by_name_alone(tmp_path):
    got = _load(tmp_path, "Frequency;Left;Right\n10;-3,5;20,5\n1000;-1,5;10,5\n")
    assert got == [(f, g, None) for f, g, _ in WANT]


def _stereo(rise, filt=None):
    """Raw results of a stereo sweep: CH1 x 20, CH2 noise but for what rises above it."""
    out = []
    for f in np.geomspace(10, 1e6, 26):
        g2 = rise + 20 * math.log10(f / 1e6) if filt is None else filt(f)
        out.append(dict(freq_hz=float(f), gain_db=26.0, phase_deg=0.0, gain2_db=max(g2, -62.0),
                        phase2_deg=0.0, captures=2, noise_only_ch2=2 * int(g2 < -62.0)))
    return out


@pytest.mark.parametrize("rows, weak", [
    (_stereo(-20.0), True),                                                 # crosstalk
    (_stereo(0, lambda f: -40 * math.log10(max(f / 30, 1))), False),        # a steep low-pass
    (_stereo(26.0), False)])
def test_od27_2_crosstalk_in_a_dead_channel_is_named(app, rows, weak):                  # noqa
    import tiepie_gui
    t = tiepie_gui.BodeTab()
    try:
        t.mode.setCurrentText(tiepie_gui.MODE_STEREO)
        t.raw_results = t.results = rows
        t._update_summary()
        text = t.summary.text()
    finally:
        t.close()
    assert "only noise at CH2" not in text
    assert ("crosstalk" in text) == weak
