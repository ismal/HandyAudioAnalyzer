"""Twenty-fourth review (FL24, HB24, OD24, SQ24, DS24, SH24, on b4f655d).

FL24-1, 4 … 6  live trim: what changed is applied to the sweep's own points; Ms of the high
            end; lost points; rows for lost points in the Bode CSV.
FL24-2, 3   a side that was not measured is unknown; no square wave from a sweep that is short.
HB24-1  crackle hunter: two mains pulses a few ms apart are pulses, part by part.
HB24-2  ripple map: the next stage's capacitor counts as a load.
HB24-3 … 5  hum of the other mains frequency than the one set, the CSV, the simulated supply.
OD24-1 … 3  kHz in the header, its units row or a '#' line of Bode and speaker files.
SQ24-1, 2   square wave and XY: the level ends where the output is the one asked for.
SQ24-3 … 5  their CSV files; the first level with a small Max. output power.
DS24-1, 2   the small-signal gain; an external source away from the Frequency box.
SH24-1 … 4  module names, the IMD level of an amplifier that compresses, drop-downs.

"Guard" cases passed before the change too. Simulated devices only, no HS3.
"""
import csv
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import test_fix10_imd as f10i
import test_fix10_xy_hum as f10x
from test_fix10_imd import fast_time                                    # noqa: F401
from test_fix19_hum import _ev, _records
from test_fix19_shell import app                                        # noqa: F401
from test_review22_loop import _load, _points, _show, quick, tab        # noqa: F401
import bode_refs
import bplus
import bplus_analysis as ba
import crackle_analysis as ca
import hum_analysis as ha
import imd_tab
import impedance_tab
import loop_gain as lg
import step_tab
import xy_tab

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------- Feedback loop
def _peaky(f, cfb=0.0):
    """T with a narrow resonance near f180; cfb: a lead that changes it smoothly."""
    s = 1j * f
    t = 30 / ((1 + s / 4e3) * (1 + s / 3e5))
    r = 1 + 1.2 * (s / 2.2e5) / (1 + s / 2.2e5 / 12 + (s / 2.2e5) ** 2)
    return t * r * (1 + s / 4e5 * cfb) / (1 + s / 4e6 * cfb)


@pytest.mark.parametrize("cfb", [0.0, 0.5])
def test_fl24_1_live_trim_keeps_a_narrow_resonance(cfb):
    f = np.geomspace(10, 2e6, 200)
    few = np.geomspace(1e4, 1e6, 12)
    got = lg.margins(*lg.update_t(f, _peaky(f), few, _peaky(few, cfb)))["hf"]
    true = lg.margins(f, _peaky(f, cfb))["hf"]
    assert got["gm_db"] == pytest.approx(true["gm_db"], abs=1.0)
    assert got["pm_deg"] == pytest.approx(true["pm_deg"], abs=3)
    assert got["ms_db"] == pytest.approx(true["ms_db"], abs=1.0)


def test_fl24_1_the_trim_uses_the_sweeps_frequencies():
    import loop_tab
    f = np.geomspace(10, 2e6, 120)
    x = np.array(loop_tab.trim_grid(2e4, 9e5, 3e5, f))
    assert len(x) == loop_tab.TRIM_POINTS and np.all(np.diff(x) > 0)
    assert all(np.min(np.abs(f / v - 1)) < 1e-9 for v in x)
    assert np.any((x > 3e5) & (x < 4e5))


@pytest.mark.parametrize("lost, holes", [((5,), False), ((5, 6), True)])
def test_fl24_5_points_the_trim_lost(lost, holes):
    f = np.geomspace(10, 2e6, 200)
    few = np.geomspace(1e4, 1e6, 12)
    t = _peaky(few)
    t[list(lost)] = np.nan
    T = lg.update_t(f, _peaky(f), few, t)[1]
    assert np.isnan(T).any() == holes


def test_fl24_2_a_side_that_was_not_measured_is_unknown():
    f = np.geomspace(2e3, 2e6, 80)
    m = lg.margins(f, 10 / (1 + 1j * f / 2e4))
    assert m["lf"]["verdict"] == "unknown"
    assert "LF: not measured" in str(m)


@pytest.mark.parametrize("lo, hi, drawn", [(1.0, 2e6, True), (2e3, 2e6, False),
                                           (1.0, 1e5, False)])
def test_fl24_3_the_square_wave_needs_the_whole_band(tab, lo, hi, drawn):               # noqa
    m = lg.LoopModel()
    pts = [p for p in _points(m, (8.0, 0.0)) if lo <= p["freq_hz"] <= hi]
    _show(tab, pts, [p for p in _points(m.with_(r_load=None), (0.0, 0.0))
                     if lo <= p["freq_hz"] <= hi])
    _load(tab, 8.0, 0.1e-6)
    assert ("not predicted" in tab._sq_note) != drawn


# ------------------------------------------------------------------ files (FL24-6, OD24)
def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("head, k", [
    ("Frequency,Gain (dB)\nkHz,dB\n", 1e3), ("# Frequency in kHz\n", 1e3),
    ("Frequency (kHz),Gain (dB)\n", 1e3),
    ("Frequency,Gain at 1 kHz (dB)\n", 1.0), ("Frequency (Hz),Gain rel. 1 kHz\n", 1.0)])
def test_od24_1_2_the_unit_of_the_frequencies(tmp_path, head, k):
    rows = "".join(f"{f},{20 - f / 100}\n" for f in (1, 2, 5, 10, 20))
    pts = bode_refs.load_bode_csv(_write(tmp_path / "a.csv", head + rows))
    assert [p["freq_hz"] for p in pts] == pytest.approx([k * f for f in (1, 2, 5, 10, 20)])


@pytest.mark.parametrize("head, k", [("Freq (kHz)  Z (Ohm)  Phase\n", 1e3),
                                     ("* freq in kHz\n", 1e3), ("Freq (Hz) Z Phase\n", 1.0)])
def test_od24_3_a_speaker_file_in_khz(tmp_path, head, k):
    pts, _ = impedance_tab.load_speaker(
        _write(tmp_path / "s.zma", head + "0.02 7 10\n0.1 20 -5\n1 6.5 3\n10 9 20\n"))
    assert [f for f, _z in pts] == pytest.approx([k * v for v in (0.02, 0.1, 1, 10)])


def test_fl24_6_lost_points_stay_a_gap(tmp_path):
    pts = [dict(freq_hz=100.0 * 2 ** i, gain_db=20.0 - i, phase_deg=-5.0 * i) for i in range(8)]
    pts[3]["gain_db"] = pts[3]["phase_deg"] = float("nan")
    path = str(tmp_path / "r.csv")
    bode_refs.save_bode_csv(pts, path)
    assert "nan" not in Path(path).read_text(encoding="utf-8").lower()
    back = bode_refs.load_bode_csv(path)
    assert len(back) == 8 and math.isnan(back[3]["gain_db"])
    assert back[4]["gain_db"] == pytest.approx(16.0)


# ------------------------------------------------------------------------------- crackle
def _pairs(mains, gap, seconds, seed=3):
    """The events of two pulses per half cycle, gap s apart, as analyze_record joins them:
    in records with a dead time, so that one may begin between the two."""
    rng = np.random.default_rng(seed)
    recs, ev = _records(seconds, mains), []
    for r in recs:
        k = np.arange(math.floor(r["t"] * 2 * mains) - 1, (r["t"] + r["dur"]) * 2 * mains + 1)
        t = np.sort(np.r_[k / 2 / mains, k / 2 / mains + gap]) + 0.003
        t = t[(t > r["t"] + 0.002) & (t < r["t"] + r["dur"] - 0.002)]
        t = np.sort(t + rng.normal(0, 2e-5, len(t)))
        for run in np.split(t, np.flatnonzero(np.diff(t) > ca.GAP_S) + 1):
            e = _ev(run[0], peak=1e-3)
            e["dur"] = run[-1] - run[0] + 3e-4
            e["parts"] = np.array([(x, 1e-3, 3e-4, 5.0) for x in run])
            ev.append(e)
    return recs, ev


@pytest.mark.parametrize("mains, gap", [(50.02, 3.5e-3), (50.02, 2.5e-3), (60.03, 3.5e-3)])
def test_hb24_1_two_pulses_per_half_cycle(mains, gap):
    recs, ev = _pairs(mains, gap, 20.0)
    ca.name_pulses(recs, ev)
    assert all(e["pulse"] == round(2 * mains) for e in ev)


def test_hb24_1_a_crack_between_the_pulses_is_still_one():
    recs, ev = _pairs(50.02, 3.5e-3, 20.0)
    e = ev[len(ev) // 2]
    p = e["parts"]
    e["parts"] = np.insert(p, 1, (p[0, 0] + 1.6e-3, 1.5e-3, 3e-4, 7.0), axis=0)
    ca.name_pulses(recs, ev)
    assert not e["pulse"] and sum(not x["pulse"] for x in ev) == 1


def test_hb24_1_the_parts_come_from_the_record():
    fs, n = 195312.5, 131072
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1e-5, n)
    at = (0.1, 0.1035)
    for t in at:
        i = int(t * fs)
        x[i:i + 60] += 5e-3 * np.exp(-np.arange(60) / 20) * np.cos(np.arange(60) * 0.3)
    _, ev = ca.analyze_record(x, fs, t0=10.0)
    assert len(ev) == 1
    assert ev[0]["parts"][:, 0] - 10 == pytest.approx(at, abs=3e-4)


# ----------------------------------------------------------------------------- ripple map
def _chain(true, f=100.0):
    """50 µF / 3 H / 16 µF / 100 ohm / 100 µF with the 16 µF one at true µF."""
    w = 2 * math.pi * f
    y2 = 1j * w * 100e-6
    z2 = 100 + 1 / y2
    y1 = 1j * w * true * 1e-6 + 1 / z2
    v1 = 3.0 / abs(1 + 1j * w * 3.0 * y1)
    v2 = v1 / abs(1 + 100 * y2)

    def meas(v):
        return dict(dc=300.0, mains=50.0, mains_found=True, total=v, lines={1: 0.0, 2: v},
                    present={1: False, 2: True}, upper={1: 1e-6, 2: v})
    return [dict(name="", kind=ba.FIRST, value=0, c_uf=50.0, meas=meas(3.0)),
            dict(name="", kind=ba.LC, value=3.0, c_uf=16.0, meas=meas(v1)),
            dict(name="", kind=ba.RC, value=100.0, c_uf=100.0, meas=meas(v2))]


@pytest.mark.parametrize("share, level", [(1.0, "ok"), (0.35, "bad"), (0.01, "bad")])
def test_hb24_2_the_next_capacitor_hides_a_dead_one(share, level):
    r = ba.ripple_map(_chain(16 * share))
    assert r[1]["level"] == level
    assert r[1]["c_eff"] == pytest.approx(16 * share, abs=0.5)
    assert r[2]["c_eff"] == pytest.approx(100, rel=0.02)
    assert any("next stage's capacitor" in n for n in r[1]["notes"])


def test_hb24_2_no_verdict_where_the_next_one_does_it_all():
    nodes = _chain(16.0)
    nodes[1]["c_uf"] = 2.0
    r = ba.ripple_map(nodes)[1]
    assert r["level"] is None and any("cannot be judged" in n for n in r["notes"])


# ----------------------------------------------------------------------------------- mains
@pytest.mark.parametrize("real, nominal", [(60.02, 50.0), (49.98, 60.0)])
@pytest.mark.parametrize("div", [1, 2, 4])
def test_hb24_3_hum_of_the_other_mains(real, nominal, div):
    fs = 195312.5 / div
    rng = np.random.default_rng(div)
    hum = {1: 2e-4, 2: 3e-3, 4: 8e-4}
    x = [ha.synth(fs, 131072, mains=real, hum=hum, noise_rms=1e-4, rng=rng) for _ in range(2)]
    r = ha.analyze(x, fs, mains=nominal)
    assert r.mains == pytest.approx(real, abs=0.02) and r.other_mains
    assert r.hum_rms == pytest.approx(math.sqrt(sum(v * v for v in hum.values())), rel=0.02)
    assert f"set to {nominal:g} Hz" in r.mains_note()
    r = ha.analyze(x, fs, mains=110 - nominal)
    assert not r.other_mains and r.mains_note() == ""


def test_hb24_4_no_hum_is_said():
    x = np.random.default_rng(0).normal(0, 1e-4, (2, 131072))
    r = ha.analyze(x, 97656.25)
    assert not r.mains_found and "50 Hz assumed" in r.mains_note()


@pytest.mark.parametrize("simulate", [True, False])
def test_hb24_4_the_csv_says_simulated(app, tmp_path, monkeypatch, simulate):           # noqa
    import hum_tab
    monkeypatch.setattr(hum_tab.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(tmp_path / "h.csv"), "")))
    x = np.random.default_rng(0).normal(0, 1e-4, (2, 131072))
    t = hum_tab.HumTab()
    try:
        cfg = SimpleNamespace(load=8.0, ref_power=1.0, simulate=simulate)
        t.last = dict(cfg=cfg, chans=[dict(ch=0, res=ha.analyze(x, 97656.25), range=0.2,
                                           clipped=False)])
        monkeypatch.setattr(t, "_floor_correction", lambda x, d: (None, "", None))
        t.export_csv()
    finally:
        t.close()
    rows = {r[0]: r[1:] for r in csv.reader(open(tmp_path / "h.csv", encoding="utf-8")) if r}
    assert rows["Simulated"][0] == ("yes" if simulate else "no")
    assert "assumed" in rows["Mains"][0]


@pytest.mark.parametrize("mains", [50.0, 60.0])
def test_hb24_5_the_simulated_supply_follows_the_mains(monkeypatch, mains):
    monkeypatch.setattr(bplus, "_wait", lambda *a, **k: None)
    s = bplus.SimSupply(SimpleNamespace(row=0, mains=mains))
    m = ba.analyze_node([s.capture()[0] for _ in range(2)], s.fs, 432.0, mains)
    assert m["mains"] == pytest.approx(mains * 1.0004, abs=0.01)
    assert m["lines"][2] == pytest.approx(3.2, rel=0.05)


# ------------------------------------------------------------------------ square wave, XY
def _notch(depth, width, gain=20.0, top=25.0):
    def out(a):
        s = np.sin(2 * np.pi * (np.arange(256) + 0.5) / 256)
        y = gain * a * s
        y = y - depth * width * np.tanh(y / width)
        y = top * np.tanh(np.abs(y / top) ** 3) ** (1 / 3) * np.sign(y)
        return 2 * float(np.mean(y * s))
    return out


def _climber(monkeypatch, out, limit=12.0, start=0.05):
    w = step_tab.StepWorker(SimpleNamespace(gen_limit=limit, load=8.0))
    drives = [start]
    w._driven = start

    def drive(dev, a):
        drives.append(a)
        w._driven = a
    monkeypatch.setattr(w, "_adopt_limit", lambda: None)
    monkeypatch.setattr(w, "_settle", lambda *a: None)
    monkeypatch.setattr(w, "_set_amp", drive)
    return w, drives, lambda: (out(w._driven), w._driven)


@pytest.mark.parametrize("depth, width", [(0.0, 1.0), (0.5, 2.0), (0.8, 3.0), (0.9, 1.0)])
@pytest.mark.parametrize("target", [3.0, 8.0, 15.0])
def test_sq24_1_the_climb_ends_at_the_level(monkeypatch, depth, width, target):
    out = _notch(depth, width)
    w, drives, read = _climber(monkeypatch, out)
    gain = w._climb(None, out(0.05) / 0.05, 0.05, 0, lambda: target, read)
    assert out(target / gain) == pytest.approx(target, rel=0.02)
    assert max(out(a) for a in drives) < 1.1 * target


def test_sq24_1_clipping_is_not_made_up_for(monkeypatch):
    def out(a):
        return min(20 * a, 10.0)
    w, drives, read = _climber(monkeypatch, out)
    gain = w._climb(None, 20.0, 0.05, 0, lambda: 15.0, read)
    assert gain == pytest.approx(20.0) and max(drives) <= 0.76


@pytest.mark.parametrize("target", [4.4, 2.0])
def test_sq24_2_any_other_level_is_read_again(monkeypatch, target):
    out = _notch(0.8, 3.0)
    w, drives, read = _climber(monkeypatch, out)
    gain = w._climb(None, out(0.05) / 0.05, 0.05, 0, lambda: 3.3, read)
    gain, amp = w._follow_up(None, gain, w._driven, 0, lambda: target, read)
    amp = min(w._drive_to(target, gain), 12.0)
    assert out(amp) == pytest.approx(target, rel=0.02)
    assert max(out(a) for a in drives) < 1.1 * max(target, 3.3)


def test_sq24_4_the_xy_csv_says_input_clipped(app, tmp_path, monkeypatch):              # noqa
    w, dev, res = f10x._xy_worker(f10x._xy_cfg(averages=1))
    w._measure(dev)
    res[-1]["chans"][1]["clip"] = True
    monkeypatch.setattr(xy_tab.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(tmp_path / "x.csv"), "")))
    t = xy_tab.XYTab()
    try:
        t.result = res[-1]
        t.export_csv()
    finally:
        t.close()
    assert "input_clipped=yes" in (tmp_path / "x.csv").read_text(encoding="utf-8")


def test_sq24_3_4_the_recovery_csv_is_the_screen(app, tmp_path, monkeypatch):           # noqa
    monkeypatch.setattr(step_tab.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(tmp_path / "r.csv"), "")))
    grid = np.array([-0.02, 0.0, 0.02])
    plot = np.array([-7.0, np.nan, -0.1])
    t = step_tab.StepTab()
    try:
        t.result = dict(mode=2, f=1000.0, load=8.0, amp=1.0, gain=20.0, overdrive=6.0, chans={
            0: dict(grid=grid, gain_db=np.array([19.0, 5.0, -0.1]), lf=np.ones(3),
                    gain_plot=plot, lf_plot=plot, burst_w=4.0, metrics={}, clip=True)})
        t.export_csv()
    finally:
        t.close()
    text = (tmp_path / "r.csv").read_text(encoding="utf-8")
    rows = [r.split(",") for r in text.splitlines()][-3:]
    assert [r[1] for r in rows] == ["-7", "", "-0.1"]
    assert "input_clipped=yes" in text


@pytest.mark.parametrize("probe, v, ok", [(0.0014, 0.0011, True), (0.0014, 0.0002, False),
                                          (0.05, 0.0019, False), (0.05, 0.003, True)])
def test_sq24_5_a_small_first_level(probe, v, ok):
    w = step_tab.StepWorker(SimpleNamespace(channels=[0]))
    if ok:
        assert w._check_gain([v, 0.0], probe) == pytest.approx(v / probe)
        assert w._no_signal([v, 0.0], probe) == []
    else:
        with pytest.raises(RuntimeError, match="Hardly any signal"):
            w._check_gain([v, 0.0], probe)


# ------------------------------------------------------------------- THD tabs, Distortion
def test_ds24_1_the_gain_is_that_of_no_power():
    import gain_compression as cp
    from test_compression import point
    # 0.12 dB per W from the start on: at the start power it is down by 0.06 dB already
    pts = [point(p, -0.12 * p) for p in (0.1, 0.3, 0.5, 1.0, 2.0, 4.0, 8.0)]
    c = cp.Compression(pts, 0)
    assert c.gain_db == pytest.approx(20 * math.log10(20), abs=0.003)
    assert c.at(0.5)["power"] == pytest.approx(0.5 / 0.12, rel=0.01)


@pytest.mark.parametrize("typed, said", [(1000.0, True), (4775.0, False)])
def test_ds24_2_a_source_away_from_the_box(typed, said):
    from diana import runner
    r = runner.Runner.__new__(runner.Runner)
    single = dict(freq=4775.4, K=6, hints=[])
    r.s = runner.AnaSettings(K=6, gen_on=False, gen_freq=typed)
    r.acc = SimpleNamespace(results=lambda *a: dict(single))
    r.cur = dict(ranges=(0.2, 0.2), fs=24414.0, N=16384)
    r.channels = lambda: []
    r.last_hint = r.clip_msg = r.restart_reason = ""
    r.dropped = r.skipped = r.clipped = r.restarts = 0
    r.gain_info = None
    out = r.result() if hasattr(r, "result") else r.results()
    assert any("4775.4 Hz, the Frequency box says" in h for h in out["hints"]) == said


# ---------------------------------------------------------------------------------- shell
def test_sh24_1_no_module_hides_one_of_python():
    names = {p.stem for d in (ROOT, ROOT / "diana") for p in d.glob("*.py*")}
    assert not names & set(sys.stdlib_module_names)


def test_sh24_1_the_command_line_sweep_draws_its_plot(tmp_path):
    pytest.importorskip("matplotlib")
    r = subprocess.run([sys.executable, "-B", str(ROOT / "bode_hs3.py"), "--simulate", "--points",
                        "3", "--no-show", "--out", str(tmp_path / "b")], capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    assert (tmp_path / "b.csv").exists() and (tmp_path / "b.png").exists()


@pytest.mark.parametrize("name, amp, top", [
    ("tanh", lambda x, ch: 12 * np.tanh(20 * x / 12), 2.0),
    ("hard", lambda x, ch: np.clip(20 * x, -12, 12), 2.0),
    ("linear", lambda x, ch: 20 * x, 1.0)])
def test_sh24_2_no_more_drive_for_an_amplifier_that_compresses(monkeypatch, name, amp, top):
    monkeypatch.setattr(imd_tab.time, "sleep", lambda s: None)
    drives, real = [], imd_tab.SimImd.set_amplitude
    monkeypatch.setattr(imd_tab.SimImd, "set_amplitude",
                        lambda s, a: (drives.append(a), real(s, a))[1])
    monkeypatch.setattr(imd_tab.SimImd, "amplifier", staticmethod(amp))
    cfg = f10i._cfg(method="smpte", power=15.0, max_power=20.0, gen_limit=12.0)
    res = f10i._run_worker(cfg)["res"]
    assert max(drives) < top
    assert bool(res[-1]["point"]["compressed"]) == (name != "linear")


def test_sh24_4_the_whole_entry_can_be_read(app):                                       # noqa
    import balance_tab
    t = balance_tab.BalanceTab()
    try:
        for i in range(t.mode.count()):
            t.mode.setCurrentIndex(i)
            assert t.mode.toolTip().startswith(t.mode.itemText(i))
    finally:
        t.close()
