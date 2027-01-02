"""Twenty-sixth review (FL26, HB26, OD26, SQ26, DS26, SH26, on 3d0ff80).

SQ26-1 … 3  square wave and XY: a volume turned down during the run, a limit lowered while the
            level is climbed to, the gain shown at a small level.
DS26-1, 4, 5  headroom: output tubes almost cut off at idle, crossover distortion above the
            threshold, THD that wavers about it.
DS26-2, 3   IMD follows a limit that is raised; a Distortion file says that it is simulated.
SH26-1 … 3  no advice to use AC coupling on B+; two dead channels; the words for a low one.
HB26-1 … 4  ripple below a converter step; a branch; weak mains pulses are no crackle.
FL26-1 … 7  live trim: levels at new points, the texts, broken curves, the results file.
OD26-1 … 6  Bode files, a steep low-pass is no dead channel, a shorted primary.

"Guard" cases passed before the change too. Simulated devices only, no HS3.
"""
import csv
import math
from types import SimpleNamespace

import numpy as np
import pytest

import test_fix10_imd as f10i
import test_fix21_step_xy as f21s
import test_review24 as r24
import test_review25 as r25
from test_fix19_shell import app, until                                 # noqa: F401
from test_review22_loop import quick, tab                               # noqa: F401
import bode_hs3
import bode_refs
import bplus
import bplus_analysis as ba
import crackle_analysis as ca
import headroom
import headroom_analysis as hra
import hum_tab
import imd_tab
import loop_gain as lg
import loop_tab
import opt_model
import step_tab


# ------------------------------------------------------------------------ square wave, XY (SQ26)
def _soft(a, g=20.0, v=18.0):
    return g * a / math.sqrt(1 + (g * a / v) ** 2)


def _follow(w, gain, target, read):
    gain, _ = w._follow_up(None, gain, w._driven, 0, lambda: target, read)
    w._set_amp(None, min(w._drive_to(target, gain), w.cfg.gen_limit))
    return gain


def test_sq26_1_a_volume_turned_down_during_the_run(monkeypatch):
    vol = [1.0]

    def out(a):
        return _soft(a, 20 * vol[0])
    w, drives, read = r24._climber(monkeypatch, out)
    gain = w._climb(None, 20.0, 0.05, 0, lambda: 14.0, read)
    gain = _follow(w, gain, 14.0, read)
    vol[0] = 0.25
    w._seen = w._driven, lambda: out(w._driven)                 # the last round saw it
    n = len(drives)
    _follow(w, gain, 11.0, read)
    assert out(w._driven) > 0.8 * 11.0
    assert max(out(a) for a in drives[n:]) < 1.1 * 11.0


def test_sq26_1_guard_nothing_turned(monkeypatch):
    w, drives, read = r24._climber(monkeypatch, _soft)
    gain = w._climb(None, 20.0, 0.05, 0, lambda: 14.0, read)
    gain = _follow(w, gain, 14.0, read)
    w._seen = w._driven, lambda: _soft(w._driven)
    n = len(drives)
    _follow(w, gain, 8.0, read)
    assert 0.75 * 8.0 < _soft(w._driven) < 1.1 * 8.0
    assert max(_soft(a) for a in drives[n:]) < 1.1 * 8.0


@pytest.mark.parametrize("new", [3.3, 2.0])
def test_sq26_2_a_limit_lowered_during_the_climb(monkeypatch, new):
    def out(a):
        return _soft(a, v=10.0)
    w, drives, read = r24._climber(monkeypatch, out)
    goal, cut = [9.0], []

    def reading():
        got = read()
        if got[0] > 6.0 and not cut:
            goal[0] = new
            cut.append(len(drives))
        return got
    w._climb(None, 20.0, 0.05, 0, lambda: goal[0], reading)
    assert cut and max(out(a) for a in drives[cut[0]:]) < 1.1 * new
    assert out(w._driven) > 0.75 * new


def test_sq26_3_the_gain_shown_at_a_small_level(monkeypatch):
    """An output stage biased cold: at 0.3 V its gain is half of that at 8 V."""
    monkeypatch.setattr(step_tab.time, "sleep", lambda s: None)
    got = []

    class Sim(step_tab.SimStep):
        def _channel(self, ch, fs, n, t0):
            x = self.amp * np.sign(np.sin(2 * np.pi * self.f * (t0 + np.arange(n) / fs)))
            y = 20 * x if self.kind else 0 * x
            return np.sign(y) * np.where(np.abs(y) < 1.0, 0.4 * np.abs(y), np.abs(y) - 0.6)
    c = f21s._cfg(mode=0, level=8.0, repeat=True, averages=1)
    w = step_tab.StepWorker(c)

    def on(r):
        got.append(r)
        if len(got) == 2:
            w.set_setup(level=0.3)
        elif len(got) == 6:
            w.stop()
    w.result.connect(on)
    w._dead = []
    try:
        w._square(Sim(c))
    except step_tab.Aborted:
        pass
    assert got[0]["gain"] == pytest.approx(19.0, rel=0.1)
    last = got[-1]
    assert last["amp"] * last["gain"] == pytest.approx(0.3, rel=0.15)
    assert last["gain"] == pytest.approx(8.0, rel=0.15)


# ------------------------------------------------------------------------------- headroom (DS26)
def _headroom(monkeypatch, law, max_power, thr=3.0):
    """One run on two amplifiers y = law(x); returns (result, every drive written in V pk)."""
    drives = []

    class Sim(headroom.SimHeadroom):
        def _channel(self, ch, fs, n, t0):
            t = t0 + np.arange(n) / fs
            u = self.amp * self.buf[(t * self.fa).astype(np.int64) % len(self.buf)]
            return law(u) + self.rng.normal(0, 3e-4, n)

        def set_amplitude(self, a):
            drives.append(a)
            return super().set_amplitude(a)

        def arbitrary(self, b, fa, a):
            drives.append(a)
            return super().arbitrary(b, fa, a)
    monkeypatch.setattr(headroom, "SimHeadroom", Sim)
    monkeypatch.setattr(step_tab.time, "sleep", lambda s: None)
    monkeypatch.setattr(headroom.HeadroomWorker, "_settle",
                        lambda s, x, dev=None: s._adopt_limit())
    res, failed = [], []
    w = headroom.HeadroomWorker(SimpleNamespace(
        run=1, f=1000.0, channels=[0, 1], thr=thr, lengths=False, load=8.0, max_power=max_power,
        gen_limit=12.0, simulate=True, probes=None))
    w.result.connect(res.append)
    w.failed.connect(failed.append)
    w.run()
    assert not failed
    return res[-1], drives


def _power(law, a):
    y = law(a * np.sin(2 * np.pi * np.arange(4096) / 4096))
    return (2 * abs(np.fft.rfft(y)[1]) / 4096) ** 2 / 16


def _cold(x, half, small, g=20.0, clip=30.0):
    """Push-pull tubes cut off at idle: within ±half (V at the output) the gain is small × g."""
    y = g * np.abs(x)
    y = np.where(y < half, small * y, y - (1 - small) * half)
    return np.sign(x) * np.minimum(y, clip)


@pytest.mark.parametrize("half, small", [(2.0, 0.05), (3.0, 0.1)])
def test_ds26_1_cold_tubes_get_no_more_than_allowed(monkeypatch, half, small):
    def law(x):
        return _cold(x, half, small)
    res, drives = _headroom(monkeypatch, law, 5.0)
    first = next(a for a in drives if _power(law, a) > 0.05)
    assert _power(law, first) < 1.1 * headroom.CONT_START * 5.0
    assert max(_power(law, a) for a in drives) < 1.1 * headroom.BURST_CAP * 5.0


def test_ds26_4_no_threshold_of_a_few_milliwatts():
    assert hra.crossing(r25._levels([0.1, 5.0, 8.0, 3.0, 0.5]), 0, 1.0) is None
    assert hra.crossing(r25._levels([0.1, 5.0, 8.0, 4.0, 2.0]), 0, 1.0) is None       # it falls
    assert hra.crossing(r25._levels([0.1, 5.0, 8.0, 2.0, 2.5]), 0, 1.0) is None       # a hump
    pts = r25._levels([0.1, 5.0, 0.5, 4.0])
    assert hra.crossing(pts, 0, 1.0) == (pts[2], pts[3])                              # guard


def test_ds26_4_the_clipping_is_found_above_the_notch(monkeypatch):
    def law(x):
        return _cold(x, 0.6, 0.05, clip=14.0)
    res, _ = _headroom(monkeypatch, law, 15.0)
    for st in res["stages"]:
        for ch in (0, 1):
            assert st["p_thr"][ch] == pytest.approx(13.0, rel=0.15)


def test_ds26_5_thd_that_wavers_about_the_threshold():
    """Small steps see that it dips below the threshold again, large ones do not: the same
    power for both, not a headroom of some dB."""
    fine = r25._levels([0.4, 0.9, 1.1, 1.2, 0.9, 1.2, 4.0], [1, 2, 3, 4, 5, 6, 7])
    coarse = [fine[i] for i in (0, 1, 3, 5, 6)]
    for pts in (fine, coarse):
        assert 2.0 < hra.power_at(pts, 0, 1.0) < 3.0


# ------------------------------------------------------------------------ IMD, Distortion (DS26)
def test_ds26_2_a_raised_generator_limit_is_followed(monkeypatch):
    f10i.fast_time(monkeypatch)
    monkeypatch.setattr(imd_tab.SimImd, "amplifier", staticmethod(lambda x, ch: 20 * x))
    c = f10i._cfg(power=10.0, max_power=50.0, gen_limit=0.3, repeat=True)
    w = imd_tab.ImdWorker(c)
    got, failed = [], []

    def on(r):
        got.append(r["point"])
        if len(got) == 2:
            w.set_limits(gen_limit=12.0)
        elif len(got) == 6:
            w.stop()
    w.result.connect(on)
    w.failed.connect(failed.append)
    w.run()
    assert not failed
    assert got[0]["at_limit"] and max(got[0]["p"]) < 5.0
    assert max(got[-1]["p"]) == pytest.approx(10.0, rel=0.05)
    assert not got[-1]["at_limit"] and not got[-1]["compressed"]


def test_ds26_3_a_simulated_distortion_file_says_so(app, tmp_path, monkeypatch):        # noqa
    from diana import distortion_tab as dt
    path = tmp_path / "d.csv"
    monkeypatch.setattr(dt.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(path), "")))
    t = dt.DistortionTab()
    try:
        t.simulate.setChecked(True)
        t.start()
        assert until(app, lambda: t.latest is not None, 60)
        t.stop_measurement()
        assert until(app, lambda: not t.is_running(), 20)
        t.simulate.setChecked(False)                # what counts is how it was measured
        t.export()
    finally:
        t.close()
    assert ["# Simulated", "yes"] in list(csv.reader(open(path, encoding="utf-8")))


# ------------------------------------------------------------------- hum page, gain test (SH26)
def _advice(dc, steps="few", ac=False, rng=None):
    return hum_tab.HumTab._steps_warning(dict(ch=0, steps=steps, range=400.0, dc=dc),
                                         SimpleNamespace(range=rng, coupling_ac=ac))


@pytest.mark.parametrize("steps", ["few", "flat"])
@pytest.mark.parametrize("rng", [None, 400.0])
def test_sh26_1_no_ac_coupling_on_b_plus(steps, rng):
    for dc in (320.0, -250.0):
        text = _advice(dc, steps, rng=rng)
        assert "Do NOT use AC coupling" in text and "lead" not in text
    assert "only there AC coupling helps" in _advice(0.2)       # guard (words: HB27-2)
    assert "check the lead" in _advice(0.0, "flat")


def test_sh26_1_the_dc_comes_with_the_result(monkeypatch):
    class Dc(hum_tab.SimBackend):
        def capture(self, should_stop=None):
            return [np.full(self.n, 62.0) for _ in self.chs]
    monkeypatch.setattr(hum_tab, "SimBackend", Dc)
    monkeypatch.setattr(hum_tab.time, "sleep", lambda s: None)
    got = []
    w = hum_tab.HumWorker(SimpleNamespace(
        run=1, channels=[0], coupling_ac=False, simulate=True, divider=1, f_low=20.0,
        f_high=20e3, floor=False, range=None, continuous=False, n_avg=1, mains=50.0, n_lines=10,
        open_timeout=1.0))
    w.result.connect(got.append)
    w.run()
    x = got[0]["chans"][0]
    assert x["steps"] and x["dc"] == pytest.approx(62.0, abs=0.1)
    assert "Do NOT" in hum_tab.HumTab._steps_warning(x, got[0]["cfg"])


def test_sh26_1_every_coupling_box_carries_the_warning(app):                            # noqa
    import thd_tab
    for cls in (hum_tab.HumTab, thd_tab.ThdTab):
        t = cls()
        try:
            assert "Never AC on a point above 200 V DC" in t.coupling.toolTip()
        finally:
            t.close()


def _gain_page(results):
    import amp_tab
    a = amp_tab.AmpTab()
    try:
        a.results = results
        a._fill_table()
        cells = {a.table.item(r, 0).text().strip(): a.table.item(r, 1).text()
                 for r in range(a.table.rowCount()) if a.table.item(r, 1)}
        return a.note.text(), cells
    finally:
        a.close()


def test_sh26_2_two_dead_channels_give_no_figures(app):                                 # noqa
    note, cells = _gain_page([r25._gain_result(7e-5, 2e-4, 90.0)])
    assert "Hardly any signal at either output" in note
    assert "polarity:" not in note and "differ by" not in note and "generator limit" not in note
    assert all(v == "–" for k, v in cells.items() if not k.startswith(("Input (", "Output")))


def test_sh26_3_a_low_channel_is_named_with_its_level(app):                             # noqa
    note, _ = _gain_page([r25._gain_result(20.0, 0.5)])
    assert "CH2 is 32 dB below CH1" in note and "noise" not in note


# ------------------------------------------------------------------------------ hum pages (HB26)
def _quantised(true, step, noise, dc, seed=0, n=131072, fs=97656.25):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    return [np.round((dc + math.sqrt(2) * true * np.sin(2 * np.pi * 100.02 * t + k)
                      + rng.normal(0, noise * step, n)) / step) * step for k in range(3)]


@pytest.mark.parametrize("noise", [0.1, 0.2, 0.3])
def test_hb26_1_2_ripple_below_a_step_at_a_code_edge(noise):
    step = 800.0 / 32768
    m = ba.analyze_node(_quantised(1.6e-3, step, noise, 17121.5 * step), 97656.25, 418.0, 50.0,
                        step=step)
    assert not any(m["present"].values()) and m["upper"][2] >= 1.6e-3
    assert m["total"] == 0 and not any(m["lines"].values())


@pytest.mark.parametrize("noise", [0.5, 1.0])
def test_hb26_1_guard_ripple_read_with_the_converters_noise(noise):
    step = 800.0 / 32768
    m = ba.analyze_node(_quantised(1.6e-3, step, noise, 17121.5 * step), 97656.25, 418.0, 50.0,
                        step=step)
    assert m["present"][2] and m["lines"][2] == pytest.approx(1.6e-3, rel=0.15)


def test_hb26_2_no_figure_in_the_table_and_the_file(app, tmp_path):                     # noqa
    step = 800.0 / 32768
    t = hum_tab.HumTab()
    try:
        page = t.ripple.page
        m = ba.analyze_node(_quantised(1.6e-3, step, 0.1, 17121.5 * step), 97656.25, 418.0, 50.0,
                            step=step)
        page.set_meas(1, dict(m, simulated=True))
        assert page.table.item(1, bplus.C_TOT).text() == "–"
        bplus.write_ripple_csv(tmp_path / "r.csv", page)
    finally:
        t.close()
    rows = list(csv.reader(open(tmp_path / "r.csv", encoding="utf-8")))
    at = rows.index(bplus.RIPPLE_CSV_HEADER)
    row = dict(zip(rows[at], rows[at + 2]))
    assert row["ripple_total_Vrms"] == row["line_2x_Vrms"] == ""


def test_hb26_3_a_second_branch_below_its_own_source_node():
    """Two good branches from one node: the source node repeated above the second one."""
    w = 2 * math.pi * 100.0

    def meas(v):
        return dict(dc=300.0, mains=50.0, mains_found=True, total=v, lines={1: 0.0, 2: v},
                    present={1: False, 2: True}, upper={1: 1e-6, 2: v})

    def rc(r, c):
        return dict(name="", kind=ba.RC, value=r, c_uf=c,
                    meas=meas(0.2 / abs(1 + 1j * w * r * c * 1e-6)))
    src = dict(name="", kind=ba.FIRST, value=0, c_uf=50.0, meas=meas(0.2))
    good = ba.ripple_map([src, rc(220.0, 22.0), dict(src), rc(2200.0, 10.0)])
    assert [r["level"] for r in (good[1], good[3])] == ["ok", "ok"]
    wrong = ba.ripple_map([src, rc(2200.0, 10.0), rc(220.0, 22.0)])
    assert any("branch" in n for n in wrong[2]["notes"])


def _weak(seed, level, mains=50.01, seconds=40.0, real=0):
    """A rectifier whose pulses are clear in CH1 and about the threshold × level in CH2, of which
    a few only pass it; real: clicks of CH2's own."""
    rng = np.random.default_rng(seed)
    recs, ev = r24._records(seconds, mains), []
    own = np.sort(rng.uniform(1.0, seconds - 1.0, real))
    for r in recs:
        new = []
        k = np.arange(math.ceil((r["t"] + .003) * 2 * mains), (r["t"] + r["dur"] - .003) * 2 * mains)
        for ch, lv in ((0, 4.0), (1, level)):
            t = k / 2 / mains + 0.002 + rng.normal(0, 4e-5, len(k))
            over = lv * (1 + rng.normal(0, 0.1, len(k))) + rng.normal(0, 0.1, len(k))
            pts = [(a, o) for a, o in zip(t, over) if o > 1]
            if ch:
                pts += [(a, 3.0) for a in own if r["t"] + .003 < a < r["t"] + r["dur"] - .003]
            for a, o in sorted(pts):
                e = dict(r24._ev(a, peak=o * 1e-3), ch=ch, ratio=8 * o, over=o)
                e["parts"] = np.array([(a, o * 1e-3, 3e-4, o)])
                new.append(e)
        ca.mark_both(new)
        ev += new
    return recs, ev


@pytest.mark.parametrize("seed", range(4))
def test_hb26_4_weak_pulses_of_the_rectifier_are_no_crackle(seed):
    recs, ev = _weak(seed, 0.7)
    s = ca.summarize(recs, ev, [0, 1])
    weak = s["ch"][1]
    assert weak["n"] >= 3 and weak["n_pulse"] == weak["n"]
    assert not [t for lv, t in ca.verdict(s, [0, 1]) if "CH2" in t and "crackles" in t]


def test_hb26_4_guard_real_crackle_beside_them():
    recs, ev = _weak(1, 0.7, real=30)
    s = ca.summarize(recs, ev, [0, 1])
    assert s["ch"][1]["n"] - s["ch"][1]["n_pulse"] >= 20
    assert any(lv == "bad" and "CH2 crackles" in t for lv, t in ca.verdict(s, [0, 1]))


def test_hb26_4_only_faint_clicks_are_no_red_verdict():
    """Weak in the only channel, or in both: nothing tells them from crackle."""
    recs, ev = _weak(4, 0.65)
    ev = [dict(e, both=False) for e in ev if e["ch"] == 1]
    assert len(ev) >= 5
    s = ca.summarize(recs, ev, [0, 1])
    lines = ca.verdict(s, [0, 1])
    assert not any(lv == "bad" for lv, _ in lines)
    assert any("faint clicks" in t and "Event at" in t for _, t in lines)


# ------------------------------------------------------------------------------ live trim (FL26)
def _trim_run(monkeypatch, passes=5, top=2e6, cut=None, turned=1.0):
    """The worker's live trim on an amplifier with a narrow resonance near f180; Cfb turned
    after the first pass. cut: where the full sweep ended. Returns [(f, output V pk)] and the
    targets."""
    f = np.geomspace(10, top, 200)
    T = r24._peaky(f)
    hf = lg.margins(f, T)["hf"]
    c = SimpleNamespace(
        vx_max=5.0, vy_target_pk=0.4, gen_limit=12.0, wiring=0, rk=220.0, rfb=4700.0, cfb=0.0,
        sweep_f=f, sweep_T=T, level_f=f, level_T=T, trim=True, trim_freqs=loop_tab.trim_grid(
            hf["fc_hz"] / 3, 3 * hf["f180_hz"], hf["f180_hz"], f, T))
    if cut:
        c.sweep_f = c.level_f = f[f <= cut]
        c.sweep_T = c.level_T = T[f <= cut]
    w = loop_tab.LoopWorker(c)
    seen, n = [], [0]

    def measure(dev, fq, d, kind, rng, t_exp=None, **k):
        t = r24._peaky(np.array([fq]), turned if n[0] else 0.0)[0]
        seen.append((fq, abs(t) * d))
        return dict(freq_hz=fq, gain_db=20 * math.log10(abs(t)),
                    phase_deg=math.degrees(np.angle(t)))

    def on(p):
        n[0] = p["n"]
        if n[0] >= passes:
            w._stop = True
    monkeypatch.setattr(w, "_measure", measure)
    monkeypatch.setattr(w, "_idle_check", lambda *a: None)
    w.trim_pass.connect(on)
    w._run_trim(SimpleNamespace(start_generator=lambda *a: None), None)
    return seen, c


def test_fl26_1_new_points_are_levelled_with_the_sweep(monkeypatch):
    """A sharp resonance near f180, between the 12 points: a straight line across it drove the
    new point 2.6 x above the target."""
    def sharp(f, cfb=0.0):
        s, r = 1j * f, 1j * f / 3e5
        return (30 / ((1 + s / 4e3) * (1 + s / 3e5)) * (1 + 0.5 * r / (1 + r / 30 + r * r))
                * (1 + s / 4e5 * cfb) / (1 + s / 4e6 * cfb))
    monkeypatch.setattr(r24, "_peaky", sharp)
    seen, c = _trim_run(monkeypatch)
    new = [v for f, v in seen if f not in c.trim_freqs]
    assert new and max(new) < 2.0 * c.vy_target_pk


def test_fl26_7_no_frequency_beyond_the_generator(monkeypatch):
    real = loop_tab.trim_grid
    monkeypatch.setattr(loop_tab, "trim_grid", lambda *a: [*real(*a), 2.3e6, 3.9e6])
    seen, c = _trim_run(monkeypatch, passes=1)
    assert max(f for f, _ in seen) == loop_tab.GEN_FMAX
    assert len({f for f, _ in seen}) == len(seen)


def _hf(f180, unseen=()):
    return dict(hf=dict(f180_hz=f180, unseen=list(unseen)))


@pytest.mark.parametrize("now, full, want", [
    (_hf(2.3e5), _hf(2.3e5), ""),
    (_hf(3.0e5), _hf(2.3e5), "f180 has moved"),
    (_hf(None), _hf(2.3e5), "f180 has moved"),
    (_hf(2.3e5), _hf(None), "no f180"),                                          # not "moved"
    (_hf(None), _hf(None), ""),
    (_hf(None, [(1.2e5, 2.3e5)]), _hf(2.3e5), "points lost: no valid T 12"),     # only that
])
def test_fl26_2_what_limits_a_pass(now, full, want):
    text = loop_tab.trim_warning(now, full)
    assert want in text and bool(want) == bool(text)
    assert ("moved" in text) == ("moved" in want)


def _trim_pass(tab, lost=None, move=1.0):                                        # noqa: F811
    from test_review22_loop import _points, _show
    _show(tab, _points(lg.LoopModel(), (0.0, 0.0)))
    f, _ = loop_tab.points_t(tab.points)
    hf = tab.margins["hf"]
    near = np.geomspace(hf["fc_hz"] / 3, 3 * hf["f180_hz"], 14)
    at = np.unique(np.argmin(np.abs(np.log(np.divide.outer(near, f))), axis=1))
    pts = [dict(tab.points[i]) for i in at]
    for p in pts:
        if lost and lost[0] < p["freq_hz"] < lost[1]:
            p["gain_db"] = p["phase_deg"] = math.nan
        elif move != 1.0:
            p["phase_deg"] += move * p["freq_hz"] / hf["f180_hz"]
    tab.cfg = tab.cfg or SimpleNamespace(run=1)
    tab._on_trim(dict(n=3, points=pts), tab.cfg.run)
    return hf


def test_fl26_4_the_trim_curve_breaks_at_lost_points(tab):                              # noqa
    _trim_pass(tab, lost=(1.2e5, 3.2e5))
    for c in (tab.trim_mag, tab.trim_ph):
        assert np.isnan(c.getData()[1]).sum() == 1
    _trim_pass(tab)
    assert not np.isnan(tab.trim_mag.getData()[1]).any()


@pytest.mark.parametrize("lost, move, want", [((1.2e5, 3.2e5), 1.0, "points lost"),
                                              (None, 60.0, "f180 has moved"), (None, 1.0, "")])
def test_fl26_5_the_file_has_the_reservations(tab, lost, move, want):                   # noqa
    _trim_pass(tab, lost, move)
    rows = {q: v for q, v, _ in loop_tab.results_rows(tab.margins, trim=tab.trim)}
    assert "live trim f180_HF" in rows
    assert want in rows.get("live trim warning", "") and \
        ("live trim warning" in rows) == bool(want)
    assert want in tab.big.text()


def test_fl26_4_the_measured_closed_loop_breaks_too(tab, monkeypatch):                  # noqa
    _trim_pass(tab)
    f = np.geomspace(20, 5e5, 60)
    res = [dict(freq_hz=float(x), gain_db=math.nan if 6e4 < x < 1.5e5 else 26.0,
                phase_deg=math.nan if 6e4 < x < 1.5e5 else -1.0) for x in f]
    tab.bode_tab = SimpleNamespace(results=res)
    tab.pred = dict(f=f, ratio=np.ones(len(f), complex))
    try:
        tab._draw_closed_loop()
        assert np.isnan(tab.cl_meas.getData()[1]).sum() == 1
    finally:
        tab.pred = None


def test_fl26_6_a_trim_brings_its_figures_to_the_front(app):                            # noqa
    import test_loop_tab as tl
    t = tl.make_tab()
    try:
        tl.run(app, t)
        t.out_tabs.setCurrentIndex(1)
        t.mode.setCurrentIndex(1)
        t.start()
        assert t.out_tabs.currentIndex() == 0
        t.stop()
        tl.wait_done(app, t)
    finally:
        t.close()


# ------------------------------------------------------------- Bode files, channels, transformer
@pytest.mark.parametrize("sep", [";", "\t"])
@pytest.mark.parametrize("head", [
    "Frekvens (Hz);Förstärkning (dB);Fas (°)", "Frekvens (Hz);Gain (dB);Fas (°)",
    "Hz;Förstärkning;Fas", "Frekvence (Hz);Zisk (dB);Fáze (°)",
    "Frekvencia (Hz);Zisk (dB);Fáza (°)", "Frekvencia (Hz);Erősítés (dB);Fázis (°)",
    "Frequency (log) (Hz);Gain (dB);Phase (deg)", "Log Frequency;Gain;Phase",            # OD26-2
    "F;db(v(OUT));ph(v(OUT))", "Freq (Hz);Gain (dB);Ph (deg)",                          # OD26-6
    "f (Hz);Gain (dB);Phase (deg)", "Frequenz (Hz);Verstärkung (dB);Phase (°)"])         # guard
def test_od26_1_2_6_headers(tmp_path, head, sep):
    pts = r25._bode(tmp_path, head.replace(";", sep) + "\n", sep=sep)
    assert [p["freq_hz"] for p in pts] == pytest.approx(r25.FREQS, rel=1e-4)
    assert [p["gain_db"] for p in pts] == pytest.approx([20 - f / 1e4 for f in r25.FREQS], abs=1e-3)
    assert [p["phase_deg"] for p in pts] == pytest.approx([-f / 400 for f in r25.FREQS], abs=1e-3)


@pytest.mark.parametrize("head, cells", [
    ("Frequency (Hz),Left (dBV),Right (dBV)\n", lambda f: (f, 20 - f / 1e4, 19.0)),
    ("X,Y,X,Y\nHz,dB,Hz,dB\n", lambda f: (f, 20 - f / 1e4, f, 19.0))])
def test_od26_6_a_second_level_is_no_phase(tmp_path, head, cells):
    pts = r25._bode(tmp_path, head, cells=cells, sep=",")
    assert [p["gain_db"] for p in pts] == pytest.approx([20 - f / 1e4 for f in r25.FREQS], abs=1e-3)
    assert all(p["phase_deg"] is None for p in pts)


def test_od26_6_ltspices_own_export(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes("Freq.\tV(out)\n1.0e+01\t(-2.9e+01dB,8.8e+01°)\n"
                     "1.0e+03\t(-1.5e+00dB,-3.0e+01°)\n".encode("cp1252"))
    pts = bode_refs.load_bode_csv(str(path))
    assert [(p["freq_hz"], p["gain_db"], p["phase_deg"]) for p in pts] == [
        (10.0, -29.0, 88.0), (1000.0, -1.5, -30.0)]


@pytest.mark.parametrize("what", ["lowpass", "dead", "crosstalk"])
def test_od26_3_a_steep_low_pass_is_not_dead(app, monkeypatch, what):                   # noqa
    import tiepie_gui
    monkeypatch.setattr(tiepie_gui, "wait", lambda *a, **k: None)
    real = bode_hs3.Simulated.acquire

    def acquire(s, fs, n):
        fs, a, _ = real(s, fs, n)
        spec, f = np.fft.rfft(a), np.fft.rfftfreq(n, 1 / fs)
        h = {"lowpass": 1 / (1 + 1j * f / 100) ** 8, "dead": 0 * f, "crosstalk": 1e-9j * f}[what]
        return fs, a, np.fft.irfft(spec * h, n) + s.rng.normal(0, 3e-4, n)
    monkeypatch.setattr(bode_hs3.Simulated, "acquire", acquire)
    t = tiepie_gui.BodeTab()
    try:
        t.simulate.setChecked(True)
        t.fstart.setText("10")
        t.fstop.setText("1M")
        t.points.setValue(5)
        t.start_sweep()
        assert until(app, lambda: not t.is_running() and t.start_btn.isEnabled(), 60)
        assert ("only noise at CH2" in t.status.text()) == (what != "lowpass")
    finally:
        t.close()


def test_od26_5_a_shorted_primary_is_said():
    p = dict(rw=0.54, ll=11.2e-6, lm=4.8e-6, c=191e-12, rc=86.0)
    res = dict(p=p, rms_db=0.01, rms_deg=0.2)
    assert any("primary shorted" in w for w in opt_model.model_warnings(res, 8.0))
    for lm in (0.04, 11.2e-6 * 200):                            # guard: healthy, small single-ended
        assert not opt_model.model_warnings(dict(res, p=dict(p, lm=lm)), 8.0)


def test_od26_4_the_resolution_box_names_push_pull_balance(app):                        # noqa
    import balance_tab
    t = balance_tab.BalanceTab()
    try:
        assert "Push-pull balance: 16 bit" in t.resolution.toolTip()
    finally:
        t.close()
