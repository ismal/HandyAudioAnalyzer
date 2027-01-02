"""Twenty-fifth review (OD25, SQ25, DS25, SH25, FL25, HB25, on b4f655d and the working tree).

SH25-1  Push-pull balance and the B+ ripple map are DC coupled: a 1:10 probe divides the DC.
OD25-1 … 5, 8, 9   titles, units and logarithms in Bode and speaker files.
OD25-6, 7   no value at a clipped point; a dead channel in a Bode sweep is named.
SQ25-1, 2   limits lowered while the amplifier compresses; an open channel with HF pickup.
DS25-1 … 5  the gain an IMD level is stated with; headroom with crossover distortion; files
            that say they are simulated; the line of the run before.
SH25-2 … 5  a dead channel in the gain test; the sequence's picture; one warning; the guide.
FL25-1 … 3  live trim: points at the crossings, the sweep's gaps, the loading correction.
HB25-1 … 5  faint crackle beside pulses, a generating set, the next stage's open capacitor,
            the table after a theme switch, the lowest "Event at".

"Guard" cases passed before the change too. Simulated devices only, no HS3.
"""
import csv
import math
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import test_fix10_imd as f10i
import test_review24 as r24
from test_fix19_shell import app, until                                 # noqa: F401
from test_review22_loop import quick, tab                               # noqa: F401
import balance_tab
import bode_hs3
import bode_refs
import bplus
import bplus_analysis as ba
import crackle
import crackle_analysis as ca
import dut_info
import headroom
import headroom_analysis as hra
import hs3_common
import hum_analysis as ha
import imd_tab
import impedance_tab
import loop_gain as lg
import loop_tab
import step_analysis as sa
import step_tab

ROOT = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------- high voltage (SH25-1)
def test_sh25_1_the_modes_for_b_plus_never_choose_ac():
    for name in ("bplus.py", "balance_tab.py"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "CK_ACV" not in text and "set_ac(" not in text and "set_coupling(" not in text
    assert not hasattr(bplus.RippleHS3, "set_ac")


def test_sh25_1_the_inputs_are_left_dc_coupled(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "libtiepie", SimpleNamespace(CK_DCV="DC", CK_ACV="AC"))
    scp = SimpleNamespace(channels=[SimpleNamespace(coupling="AC"), SimpleNamespace(coupling="AC")])
    hs3_common.dc_coupling(scp)
    assert [c.coupling for c in scp.channels] == ["DC", "DC"]
    hs3_common.dc_coupling(None)                                # nothing open


@pytest.mark.parametrize("row", [0, 1, 2])
def test_sh25_1_the_ripple_is_read_beside_the_dc(monkeypatch, row):
    monkeypatch.setattr(bplus, "_wait", lambda *a, **k: None)
    got = []
    w = bplus.RippleWorker(SimpleNamespace(run=1, row=row, simulate=True, mains=50.0))
    w.result.connect(got.append)
    w.run()
    m = got[0]["meas"]
    assert m["dc"] == pytest.approx(bplus.SIM_CHAIN[row][5], abs=0.5)
    assert m["range"] >= m["dc"]                                # it holds the DC
    want = bplus.sim_lines(row)[2]
    if want > 1e-3:
        assert m["lines"][2] == pytest.approx(want, rel=0.1)


def test_sh25_1_ripple_below_a_step_is_an_upper_limit():
    fs, n, step = 97656.25, 131072, 0.0244
    x = np.full(n, 268.0)
    m = ba.analyze_node([x, x], fs, 268.0, 50.0, step=step)
    assert not any(m["present"].values()) and m["upper"][2] >= step / 2


def test_sh25_1_a_weak_half_at_12_bit_gets_the_advice():
    assert "16 bit" in balance_tab.no_ch2_advice(1, False, 12)
    assert "16 bit" not in balance_tab.no_ch2_advice(1, False, 16)


# ------------------------------------------------------------- Bode and speaker files (OD25)
FREQS = (20.0, 100.0, 1000.0, 5000.0, 20000.0)


def _bode(tmp_path, head, k=1.0, cells=lambda f: (f, 20 - f / 1e4, -f / 400), sep=" "):
    rows = "".join(sep.join(f"{v:.6g}" for v in (cells(f)[0] / k, *cells(f)[1:])) + "\n" for f in FREQS)
    path = tmp_path / "a.txt"
    path.write_text(head + rows, encoding="utf-8")
    return bode_refs.load_bode_csv(str(path))


@pytest.mark.parametrize("head, k", [
    ("Left channel gain\nFrequency (Hz) Gain (dB) Phase (deg)\n", 1.0),         # OD25-1
    ("Gain vs frequency\nFrequency (Hz) Gain (dB) Phase (deg)\n", 1.0),
    ("My amplifier\nFrequency (Hz) Gain (dB) Phase (deg)\n", 1.0),
    ("Fréquence (kHz) Gain (dB) Phase (deg)\n", 1e3),                            # OD25-2
    ("Frecuencia (kHz) Ganancia (dB) Fase (gr)\n", 1e3),
    ("X (kHz)\n", 1e3),
    ("# Frequency range (kHz): 0.02 - 20\nFrequency Gain Phase\n", 1.0),         # OD25-3
    ("# Frequency (kHz) Gain (dB) Phase (deg)\n", 1e3),                          # OD25-4
])
def test_od25_1_to_4_space_separated_files(tmp_path, head, k):
    pts = _bode(tmp_path, head, k)
    assert [p["freq_hz"] for p in pts] == pytest.approx(FREQS, rel=1e-4)
    assert [p["gain_db"] for p in pts] == pytest.approx([20 - f / 1e4 for f in FREQS], abs=1e-3)
    assert [p["phase_deg"] for p in pts] == pytest.approx([-f / 400 for f in FREQS], abs=1e-3)


def test_od25_9_phase_before_gain(tmp_path):
    pts = _bode(tmp_path, "Frequency (Hz) Phase (deg) Gain (dB)\n",
                cells=lambda f: (f, -f / 400, 20 - f / 1e4))
    assert pts[2]["gain_db"] == pytest.approx(19.9) and pts[2]["phase_deg"] == pytest.approx(-2.5)


def test_od25_8_a_column_of_logarithms(tmp_path):
    pts = _bode(tmp_path, "Frequency Log(Hz),Gain (dB),Phase (deg)\n", sep=",",
                cells=lambda f: (math.log10(f), 20 - f / 1e4, 0.0))
    assert [p["freq_hz"] for p in pts] == pytest.approx(FREQS, rel=1e-3)


@pytest.mark.parametrize("head, k", [
    ("8 ohm woofer, 15 inch\nFreq (kHz) Z (Ohm) Phase\n", 1e3),
    ("Fréquence (kHz) Impédance Phase\n", 1e3), ("8 ohm woofer, 15 inch\nFreq (Hz) Z Phase\n", 1.0)])
def test_od25_5_speaker_files(tmp_path, head, k):
    path = tmp_path / "s.zma"
    path.write_text(head + "0.02 7 10\n0.1 20 -5\n1 6.5 3\n10 9 20\n", encoding="utf-8")
    pts, _ = impedance_tab.load_speaker(str(path))
    assert [f for f, _z in pts] == pytest.approx([k * v for v in (0.02, 0.1, 1, 10)])


# --------------------------------------------------------------- cursors, dead channels (OD25)
def _clip_one(monkeypatch, lo, hi):
    real = bode_hs3.measure_point

    def point(dev, f, a, rng):
        p = real(dev, f, a, rng)
        if lo < f < hi:
            p.update(clip_ch2=True, clip_ch1=True)
        return p
    monkeypatch.setattr(bode_hs3, "measure_point", point)


def _hover(plot, x):
    from PySide6.QtCore import QPointF
    vb = plot.getPlotItem().vb
    return vb.mapViewToScene(QPointF(x, vb.viewRange()[1][0] + 1))


def test_od25_6_no_cursor_value_at_a_clipped_crosstalk_point(app, monkeypatch):         # noqa
    import crosstalk_tab
    _clip_one(monkeypatch, 900, 990)
    t = crosstalk_tab.CrosstalkTab()
    try:
        t.simulate.setChecked(True)
        t.resize(1200, 800)
        t.show()
        t.start()
        assert until(app, lambda: not t.is_running() and t.start_btn.isEnabled(), 60)
        bad = [p for p in t.data[0] if p["clip"]]
        assert bad
        t._on_mouse(_hover(t.plot, math.log10(bad[0]["freq"])))
        shown = re.findall(r"([\d.]+) (k?)Hz", t.cursor.text())
        assert shown and float(shown[0][0]) * (1e3 if shown[0][1] else 1) != pytest.approx(
            bad[0]["freq"], rel=0.01)
    finally:
        t.close()


@pytest.mark.parametrize("stereo, dead", [(True, 0), (True, 1), (False, 1), (True, None)])
def test_od25_7_a_dead_channel_is_named(app, monkeypatch, stereo, dead):                # noqa
    import tiepie_gui
    monkeypatch.setattr(tiepie_gui, "wait", lambda *a, **k: None)
    real = bode_hs3.Simulated.acquire

    def acquire(s, fs, n):
        fs, a, b = real(s, fs, n)
        noise = s.rng.normal(0, 3e-4, n)
        return fs, noise if dead == 0 else a, noise if dead == 1 else b
    monkeypatch.setattr(bode_hs3.Simulated, "acquire", acquire)
    t = tiepie_gui.BodeTab()
    try:
        t.simulate.setChecked(True)
        t.mode.setCurrentText(tiepie_gui.MODE_STEREO if stereo else tiepie_gui.MODE_TRANSFER)
        t.fstart.setText("100")
        t.fstop.setText("10k")
        t.points.setValue(3)
        t.start_sweep()
        assert until(app, lambda: not t.is_running() and t.start_btn.isEnabled(), 40)
        text = t.status.text()
        assert ("only noise at CH" in text) == (dead is not None)
        if dead is not None:
            assert f"only noise at CH{dead + 1}" in text
            assert f"only noise at CH{dead + 1}" in t.summary.text()
    finally:
        t.close()


# ------------------------------------------------------------------------ square wave, XY (SQ25)
def test_sq25_1_the_largest_gain_is_kept_when_the_limit_is_lowered(monkeypatch):
    def out(a):
        return 20.0 * a / (1 + (20 * a / 18.0) ** 2) ** 0.5     # compresses towards 18 V
    w, drives, read = r24._climber(monkeypatch, out)
    gain = w._climb(None, out(0.05) / 0.05, 0.05, 0, lambda: 16.0, read)
    for target in (14.0, 11.0, 8.0, 5.0):
        n = len(drives)
        gain, amp = w._follow_up(None, gain, w._driven, 0, lambda t=target: t, read)
        w._set_amp(None, min(w._drive_to(target, gain), 12.0))
        assert max(out(a) for a in drives[n:]) < 1.1 * target


@pytest.mark.parametrize("n", [0, 1, 3])
def test_sq25_2_a_plateau_of_a_few_samples_is_not_bent(n):
    assert not sa._bent(np.zeros(2 * n + 2), 0, n, 2 * n, 5.0, False)


def test_sq25_2_an_open_channel_with_hf_pickup_ends_no_run():
    for seed in range(12):
        r = np.random.default_rng(seed)
        f = (40.0, 100.0, 200.0)[seed % 3]
        bits, fs = sa.square_capture(f, hs3_common.HS3_FS_MAX, 131072)
        t = np.arange(131072) / fs
        x = (10 ** r.uniform(-3.7, -2.5) * np.sin(2 * np.pi * 10 ** r.uniform(4.5, 6) * t)
             + 2e-4 * np.sin(2 * np.pi * 50 * t) + r.normal(0, 3e-4, len(t)))
        q = 0.4 / 2 ** bits
        step_tab.StepWorker._square_readings(np.round(x / q) * q, fs, f)      # no exception


# ---------------------------------------------------------------------------- IMD (DS25-1, 2)
@pytest.mark.parametrize("amp", [
    lambda x, ch: np.clip(20 * x, -12.6, 12.6),
    lambda x, ch: 20 * x / (1 + np.abs(20 * x / 12.6) ** 4) ** .25], ids=["hard", "soft"])
@pytest.mark.parametrize("power", [8.0, 15.0, 30.0])
def test_ds25_1_the_level_is_stated_with_its_own_gain(monkeypatch, amp, power):
    f10i.fast_time(monkeypatch)
    monkeypatch.setattr(imd_tab.SimImd, "amplifier", staticmethod(amp))
    out = f10i._run_worker(f10i._cfg(power=power, max_power=50.0))
    assert not out["failed"]
    said = out["lv"][-1][2]
    real = max(out["res"][-1]["point"]["p"])
    assert said == pytest.approx(real, rel=0.05)


# ------------------------------------------------------------------------------ headroom (DS25-3)
def _levels(thds, powers=None):
    powers = powers or [0.01 * 4 ** i for i in range(len(thds))]
    return [dict(vin=0.01 * 2 ** i, ch={0: dict(thd=t, p=p, v=1.0, clip=False, ok=True, valid=True)})
            for i, (t, p) in enumerate(zip(thds, powers))]


def test_ds25_3_the_clipping_counts_not_the_notch():
    pts = _levels([5.0, 2.0, 0.6, 0.3, 4.0])
    assert hra.crossing(pts, 0, 1.0) == (pts[3], pts[4])
    assert pts[3]["ch"][0]["p"] < hra.power_at(pts, 0, 1.0) < pts[4]["ch"][0]["p"]


@pytest.mark.parametrize("thds, want", [([5.0], "falls"), ([5.0, 2.0], "falls"),
                                        ([5.0, 0.5], "below"), ([2.0, 5.0], "")])
def test_ds25_3_when_a_higher_level_promises_more(thds, want):
    assert hra.higher(_levels(thds), 0, 1.0) == want


def test_ds25_3_headroom_with_a_crossover_notch(app, monkeypatch):                      # noqa
    monkeypatch.setattr(headroom.HeadroomWorker, "_settle",
                        lambda s, x, dev=None: s._adopt_limit())
    base = headroom.SimHeadroom._channel

    def notch(s, ch, fs, n, t0, nd=.1):
        y = base(s, ch, fs, n, t0)
        return np.sign(y) * np.maximum(np.abs(y) - nd, 0) + .2 * np.clip(y, -nd, nd)
    import power_tab
    t = power_tab.PowerTab()
    got = []
    try:
        t.simulate.setChecked(True)
        t.mode.setCurrentIndex(1)
        t.acq_label.setText("the sweep before")                 # DS25-5
        monkeypatch.setattr(headroom.SimHeadroom, "_channel", notch)
        t.start()
        assert t.acq_label.text() != "the sweep before"
        t.worker.result.connect(got.append)
        assert until(app, lambda: not t.is_running(), 60)
    finally:
        t.stop()                        # (a failed check leaves it running)
        until(app, lambda: not t.is_running(), 20)
        t.close()
    st = got[-1]["stages"][0]
    assert st["p_thr"][0] == pytest.approx(5.1, rel=0.15)
    assert got[-1] and "–" not in headroom.summary_html(got[-1]).split("<br>")[0]


# --------------------------------------------------------------------- files from Simulate (DS25-4)
@pytest.mark.parametrize("sim, want", [(False, []), (True, [["# Simulated", "yes"]]),
                                       ("CH1", [["# Simulated", "CH1"]])])
def test_ds25_4_the_row(sim, want):
    assert dut_info.dut_rows(None, sim) == want


@pytest.mark.parametrize("flags, want", [({}, False), ({"CH1": True, "CH2": True}, True),
                                         ({"CH1": True, "CH2": False}, "CH1")])
def test_ds25_4_which_part(flags, want):
    assert (dut_info.sim_of(flags) or False) == want


def test_ds25_4_a_simulated_bode_file_says_so_and_loads(app, tmp_path, monkeypatch):    # noqa
    import tiepie_gui
    monkeypatch.setattr(tiepie_gui, "wait", lambda *a, **k: None)
    path = tmp_path / "b.csv"
    monkeypatch.setattr(tiepie_gui.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(path), "")))
    t = tiepie_gui.BodeTab()
    try:
        t.simulate.setChecked(True)
        t.fstart.setText("100")
        t.fstop.setText("10k")
        t.points.setValue(3)
        t.start_sweep()
        assert until(app, lambda: not t.is_running() and t.start_btn.isEnabled(), 40)
        t.save_csv()
        n = len(t.results)
    finally:
        t.close()
    assert ["# Simulated", "yes"] in list(csv.reader(open(path, encoding="utf-8")))
    assert len(bode_refs.load_bode_csv(str(path))) == n


# ------------------------------------------------------------------------- gain test (SH25-2)
def _gain_result(g1, g2, ph2=180.0):
    g = [g1, g2]
    return dict(label="1 kHz small", vin=0.05, vout=[0.05 * x for x in g], gain=g, freq=1000.0,
                power=[(0.05 * x) ** 2 / 8 for x in g], clip=[False, False], load=8.0,
                gain_db=[20 * math.log10(x) for x in g], phase=[0.0, ph2])


@pytest.mark.parametrize("g2, dead", [(0.01, True), (18.0, False)])
def test_sh25_2_a_dead_channel_in_the_gain_test(app, g2, dead):                         # noqa
    import amp_tab
    a = amp_tab.AmpTab()
    try:
        a.results = [_gain_result(20.0, g2)]
        a._fill_table()
        note = a.note.text()
        cells = [a.table.item(r, 2).text() for r in range(a.table.rowCount())]
    finally:
        a.close()
    assert ("dB below CH1: is that channel dead" in note) == dead
    assert ("opposite polarity" in note) == (not dead)
    assert ("–" in cells) == dead
    if dead:
        assert "generator limit of about" in note               # from the live channel


# ------------------------------------------------------------------ sequence, hum page, guide (SH25)
def test_sh25_3_the_picture_is_taken_after_the_layout():
    text = (ROOT / "sequence_tab.py").read_text(encoding="utf-8")
    body = text[text.index("    def _record(self"):]
    assert body[:body.index("\n    def ", 10)].count(".grab()") == 2


def test_sh25_4_the_other_mains_is_said_once(app):                                      # noqa
    text = (ROOT / "hum_tab.py").read_text(encoding="utf-8")
    assert re.search(r"not in warnings", text)


def test_sh25_5_numbered_lists_of_the_guide_start_at_1():
    inside = False
    for line in (ROOT / "docs" / "AMPLIFIER_TESTING_GUIDE.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"(\d+)\. ", line)
        if m:
            assert inside or m[1] == "1", line
            inside = True
        elif line and not line.startswith(" "):
            inside = False


# ---------------------------------------------------------------------------- live trim (FL25)
def test_fl25_1_a_point_at_the_crossing_of_the_pass_before():
    freqs = list(np.geomspace(1e4, 1e6, 12))
    hf = dict(f180_hz=2.2e5, fc_hz=3e4)
    extra = loop_tab.trim_extra([], freqs, hf)
    assert extra == [2.2e5, 3e4]
    assert loop_tab.trim_extra(extra, freqs, hf) == extra                       # no second one
    far = loop_tab.trim_extra(extra, freqs, dict(f180_hz=5e5, fc_hz=3e4))
    assert far[0] == 5e5 and 2.2e5 not in far                                    # moved on
    assert loop_tab.trim_extra(extra, freqs, None) == []


def test_fl25_1_a_new_lead_beside_a_narrow_resonance():
    """The gain margin after a few passes, as the worker takes them."""
    f = np.geomspace(10, 2e6, 200)
    T = r24._peaky(f)
    before = lg.margins(f, T)["hf"]
    freqs = loop_tab.trim_grid(before["fc_hz"] / 3, 3 * before["f180_hz"], before["f180_hz"], f, T)
    true = lg.margins(np.geomspace(10, 2e6, 4000), r24._peaky(np.geomspace(10, 2e6, 4000), 1.0))["hf"]
    extra = []
    for _ in range(5):
        at = np.array(sorted([*freqs, *extra]))
        got = lg.margins(*lg.update_t(f, T, at, r24._peaky(at, 1.0)))["hf"]
        extra = loop_tab.trim_extra(extra, freqs, got)
    assert got["gm_db"] == pytest.approx(true["gm_db"], abs=1.0)


def test_fl25_2_a_gap_of_the_sweep_stays_one_until_it_is_measured():
    f = np.geomspace(10, 2e6, 120)
    T = r24._peaky(f)
    hole = (f > 1.8e5) & (f < 3.2e5)
    T = np.where(hole, np.nan, T)
    at = np.array(loop_tab.trim_grid(2e4, 9e5, 2.2e5, f, T))
    assert np.sum((at > 1.8e5) & (at < 3.2e5)) >= 2                              # it looks there
    back = lg.margins(*lg.update_t(f, T, at, r24._peaky(at)))["hf"]
    lost = lg.margins(*lg.update_t(f, T, at, np.where((at > 1.8e5) & (at < 3.2e5), np.nan,
                                                      r24._peaky(at))))["hf"]
    assert back["verdict"] != "unknown" and lost["verdict"] == "unknown"
    assert lost["unseen"]


def test_fl25_3_nothing_changed_shows_no_change_with_the_correction(tab):               # noqa
    """Through the tab: a pass that reads just what the sweep did, loading correction on."""
    from test_review22_loop import _points, _show
    _show(tab, _points(lg.LoopModel(), (0.0, 0.0)))
    tab.zs_ohm.setValue(300.0)
    tab.correct.setChecked(True)
    f, raw = loop_tab.points_t(tab.points)
    assert np.nanmax(np.abs(tab._base[1] / raw - 1)) > 0.01                      # it corrects
    want = tab.margins["hf"]
    near = np.geomspace(want["fc_hz"] / 3, 3 * want["f180_hz"], 12)
    at = np.unique(np.argmin(np.abs(np.log(np.divide.outer(near, f))), axis=1))
    tab.cfg = tab.cfg or SimpleNamespace(run=1)
    tab._on_trim(dict(n=1, points=[tab.points[i] for i in at]), tab.cfg.run)
    got = tab.trim["margins"]["hf"]
    assert got["gm_db"] == pytest.approx(want["gm_db"], abs=0.02)
    assert got["pm_deg"] == pytest.approx(want["pm_deg"], abs=0.05)


# ------------------------------------------------------------------------------- hum pages (HB25)
def test_hb25_1_a_faint_click_beside_the_pulses_is_crackle():
    recs, ev = r24._pairs(50.02, 3.5e-3, 20.0)
    e = ev[len(ev) // 2]
    p = e["parts"]
    e["parts"] = np.insert(p, 1, (p[0, 0] + 1.6e-3, 2e-4, 3e-4, 1.2), axis=0)
    ca.name_pulses(recs, ev)
    assert not e["pulse"] and sum(not x["pulse"] for x in ev) == 1


def test_hb25_1_guard_a_faint_part_of_the_pulses_themselves():
    """A part that comes and goes near the threshold, always at its place, is the rectifier."""
    recs, ev = r24._pairs(50.02, 3.5e-3, 20.0)
    for e in ev[::9]:
        p = e["parts"]
        e["parts"] = np.insert(p, 1, (p[0, 0] + 1.6e-3, 2e-4, 3e-4, 1.2), axis=0)
    ca.name_pulses(recs, ev)
    assert sum(not x["pulse"] for x in ev) <= 2


@pytest.mark.parametrize("nominal, real", [(50.0, 48.0), (50.0, 52.0), (60.0, 57.5), (60.0, 62.5),
                                           (50.0, 50.02)])
def test_hb25_2_a_generating_set(nominal, real):
    fs, n = 97656.25, 131072
    hum = {1: 5e-4, 2: 3e-3, 3: 3e-4, 4: 8e-4}
    r = ha.analyze([ha.synth(fs, n, mains=real, hum=hum, noise_rms=1e-4,
                             rng=np.random.default_rng(i)) for i in range(2)], fs, mains=nominal)
    assert r.mains_found and r.mains == pytest.approx(real, abs=0.1)
    assert r.noise_rms < 1.1e-4                                  # no hum in it


def test_hb25_3_no_fault_while_the_next_node_is_not_measured():
    nodes = r24._chain(16.0)
    w = 2 * math.pi * 100
    v = 3.0 / abs(1 + 1j * w * 3.0 * 1j * w * 16e-6)            # the 100 µF one is open
    for k in ("lines", "upper"):
        nodes[1]["meas"][k] = {1: nodes[1]["meas"][k][1], 2: v}
    nodes[2]["meas"] = None
    r = ba.ripple_map(nodes)[1]
    assert r["level"] not in ("warn", "bad") and any("Measure it next" in n for n in r["notes"])


def test_hb25_4_the_cells_follow_the_theme(app):                                        # noqa
    """No colour of the theme is kept in a cell: the table's own text colour shows."""
    import hum_tab
    from PySide6.QtCore import Qt
    t = hum_tab.HumTab()
    try:
        t.mode.setCurrentIndex(2)
        table = t.ripple.page.table
        for text, kept in (("10", False), ("47/450", True), ("10", False)):
            table.item(1, bplus.C_VAL).setText(text)
            app.processEvents()
            assert (table.item(1, bplus.C_VAL).data(Qt.ForegroundRole) is not None) == kept
    finally:
        t.close()


def test_hb25_5_the_lowest_event_at(app):                                               # noqa
    import hum_tab
    t = hum_tab.HumTab()
    try:
        assert t.crk_factor.minimum() == crackle.FACTOR_MIN == 6.0
    finally:
        t.close()
