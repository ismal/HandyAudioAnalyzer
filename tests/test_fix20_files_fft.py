"""Twentieth review: reference files, the FFT tab with an external signal, saving, the test
sequence and the settings (OD20-2, DS20-1 … DS20-3, SH20-1, SH20-2, SH20-5).

OD20-2  a Bode reference or a loudspeaker file saved as 'ANSI' or 'Unicode text' loads.
DS20-1  FFT tab, External signal, Continuous: a source that changes its frequency is followed;
        one that is off, or a small line, is said to be that.
DS20-2  this program's other CSV files are refused as references also with an amplifier's name.
DS20-3  a spectrum whose numbers a spreadsheet changed is refused, not read 1000x too high.
SH20-1  a file name with an Ω or Cyrillic letters does not end in an error.
SH20-2  a crossover kink makes the XY step of the test sequence 'check'.
SH20-5  the unused trigger level of a scope on Free run survives saving and loading.

Simulated devices only, no HS3. "Guard" cases passed before the change too.
"""
import csv
import os
import re
import subprocess
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox               # noqa: E402

import bode_hs3                                                       # noqa: E402
import bode_refs                                                      # noqa: E402
import impedance_tab                                                  # noqa: E402
import scope_tab                                                      # noqa: E402
import sequence_tab                                                   # noqa: E402
import settings_store                                                 # noqa: E402
import spectrum_csv                                                   # noqa: E402
import thd_tab                                                        # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def boxes(monkeypatch, tmp_path):
    msgs = []
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: msgs.append(a[2])))
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    return msgs


# --------------------------------------------------------------------------- #
# OD20-2
# --------------------------------------------------------------------------- #
F, G, P = [20, 100, 1000, 10000, 20000], [-0.52, 0.0, 0.1, -1.25, -3.0], [12.5, 3.0, 0.0, -20.5, -45.0]


def _table(head, sep, comma):
    num = (lambda x: f"{x:g}".replace(".", ",")) if comma else (lambda x: f"{x:g}")
    return "\r\n".join([head] + [sep.join(map(num, r)) for r in zip(F, G, P)]) + "\r\n"


@pytest.mark.parametrize("enc", ["cp1252", "utf-16", "utf-8-sig", "utf-8"])
@pytest.mark.parametrize("head, sep, comma", [("Frequenz (Hz);Verstärkung (dB);Phase (°)", ";", True),
                                              ("Freq (Hz),Gain (dB),Phase (°)", ",", False)])
def test_od20_2_bode_reference_in_any_encoding(tmp_path, enc, head, sep, comma):
    # cp1252 and utf-16 ended in a UnicodeDecodeError; the others are the guard
    p = tmp_path / "a.csv"
    p.write_bytes(_table(head, sep, comma).encode(enc))
    pts = bode_refs.load_bode_csv(str(p))
    assert [q["freq_hz"] for q in pts] == F and [q["gain_db"] for q in pts] == G
    assert [q["phase_deg"] for q in pts] == P


@pytest.mark.parametrize("enc", ["cp1252", "utf-16", "utf-8-sig"])
def test_od20_2_loudspeaker_file_in_any_encoding(tmp_path, enc):
    p = tmp_path / "l.zma"
    p.write_bytes("* Böhm 8 Ohm °\r\n20 12.5 30\r\n100 8.1 -5\r\n1000 7.2 3\r\n".encode(enc))
    pts, has_phase = impedance_tab.load_speaker(str(p))
    assert has_phase and [f for f, _ in pts] == [20, 100, 1000]
    assert [abs(z) for _, z in pts] == pytest.approx([12.5, 8.1, 7.2], rel=1e-6)


@pytest.mark.parametrize("space", ["\u00a0", "\u202f"])
def test_od20_2_a_loudspeaker_file_with_grouped_thousands(tmp_path, space):
    """'1 000,5' with a no-break space, as a spreadsheet writes it: 1 Hz with 0.5 Ω."""
    p = tmp_path / "l.csv"
    p.write_text(f"20;12,5;30\n100;8,1;-5\n1{space}000;7,2;3\n10{space}000,5;9,1;20\n",
                 encoding="utf-8")
    pts, _ = impedance_tab.load_speaker(str(p))
    assert [f for f, _ in pts] == [20, 100, 1000, 10000.5]
    assert [abs(z) for _, z in pts] == pytest.approx([12.5, 8.1, 7.2, 9.1], rel=1e-6)


# --------------------------------------------------------------------------- #
# DS20-1
# --------------------------------------------------------------------------- #
H = [0.01, 0.002]                       # true THD 1.02 %
MUTE = (0.0, 0.0)


def _external(monkeypatch, steps, hint=None, per=2, hum=5e-4, chan=None, low=None, **kw):
    """The worker on an external source: steps [(Hz, V pk)], each for `per` results; hum: V pk
    at 100 Hz. chan: both channels, CH1 with the hum only (its lead is off); low: the low edge
    of the THD+N band. Returns the last result dict of each step and the status messages."""
    g = np.random.default_rng(3)
    at = [0]

    class Source(thd_tab.SimBackend):
        def capture(self, should_stop=None):
            f, a = steps[at[0]]
            t = np.arange(self.n) / self.fs
            ph = g.uniform(0, 6.28)
            x = sum((a * h * np.cos(k * (2 * np.pi * f * t + ph))
                     for k, h in enumerate([1.0] + H, 1) if a and k * f < self.fs / 2),
                    np.zeros(self.n))
            pick = g.normal(0, 3e-4, self.n) + hum * np.cos(2 * np.pi * 100.02 * t + 1)
            x = x + pick
            out = []
            for ch in self.chs:
                r = self.range[ch]
                q = 2 * r / 2 ** self.bits
                v = pick if chan and ch == 0 else x
                out.append(np.clip(np.round(v / q) * q, -r, r - q))
            return out
    monkeypatch.setattr(thd_tab, "SimBackend", Source)
    tab = thd_tab.ThdTab()
    tab.simulate.setChecked(True)
    tab.source.setCurrentText("External signal")
    tab.n_avg.setValue(1)
    if hint:
        tab.hint.setText(hint)
    if chan:
        tab.channel.setCurrentText(chan)
    if low:
        tab.band_low.setText(low)
    c = tab._read_settings(True)
    c.continuous = c.simulate = True
    for k, v in kw.items():
        setattr(c, k, v)
    w = thd_tab.ThdWorker(c)
    got, st = {}, []

    def result(d):
        got.setdefault(at[0], []).append(d)
        if len(got[at[0]]) >= per:
            if at[0] + 1 < len(steps):
                at[0] += 1
            else:
                w.stop()
    w.result.connect(result)
    w.status.connect(st.append)
    w.failed.connect(lambda m: st.append("FAILED " + m))
    t0 = time.monotonic()
    monkeypatch.setattr(w, "_stopping", lambda: w._stop or time.monotonic() - t0 > 60)
    w.run()
    tab.deleteLater()
    return [got[i][-1] for i in sorted(got)], st


def _read(d):
    r = d["chans"][0]["res"]
    return r.f0, r.v1_rms, r.thd_pct


@pytest.mark.parametrize("f1, f2", [(1000, 1500), (1000, 500), (1000, 2000), (67, 25),
                                    (15000, 30), (30, 15000), (400, 9000)])
def test_ds20_1_a_source_with_another_frequency_is_followed(monkeypatch, f1, f2):
    """It stayed on the highest noise bin within ±10 % of the old frequency; an octave down
    it read H2 as the fundamental with a plausible 0.04 % THD."""
    d, st = _external(monkeypatch, [(f1, 1.0), (f2, 1.0)])
    assert len(d) == 2, st
    for res, f in zip(d, (f1, f2)):
        f0, v1, thd = _read(res)
        assert f0 == pytest.approx(f, rel=1e-3) and v1 == pytest.approx(0.7071, rel=0.01)
        assert thd == pytest.approx(1.02, abs=0.05) and not res["note"]
    # looked for at the start and once more
    assert sum("another frequency" in s or "Looking for the fundamental" in s for s in st) == 2


def test_ds20_1_the_hint_typed_in_does_not_hold_it_back(monkeypatch):
    d, _ = _external(monkeypatch, [(1000, 1.0), (1500, 1.0), (1000, 1.0)], hint="1000")
    assert [round(_read(r)[0]) for r in d] == [1000, 1500, 1000]


def test_ds20_1_a_drift_is_followed_without_a_new_start(monkeypatch):
    # guard
    d, st = _external(monkeypatch, [(1000 * 1.05 ** k, 1.0) for k in range(4)])
    assert [_read(r)[0] for r in d] == pytest.approx([1000 * 1.05 ** k for k in range(4)], rel=1e-3)
    assert not any("another frequency" in s for s in st) and not any(r["note"] for r in d)


def test_ds20_1_a_mute_is_said_and_the_tone_is_found_again(monkeypatch):
    """Without hum: noise only is left. It walked through the noise and lost the tone."""
    d, _ = _external(monkeypatch, [(1000, 1.0), MUTE, (1000, 1.0), MUTE, (1300, 1.0)], hum=0.0, per=4)
    assert [bool(r["note"]) for r in d] == [False, True, False, True, False]
    assert "is the source on? These readings are noise" in d[1]["note"]
    assert [round(_read(r)[0]) for r in d[::2]] == [1000, 1000, 1300]


def test_ds20_1_a_small_tone_in_hum_is_measured_with_a_note(monkeypatch):
    """1 mV with 3 mV of hum and a hint: read rightly before, and still is; the note asks
    whether it is the fundamental."""
    d, _ = _external(monkeypatch, [(1000, 1e-3)], hint="1000", hum=3e-3, per=3)
    f0, v1, _ = _read(d[0])
    assert f0 == pytest.approx(1000, rel=1e-3) and v1 == pytest.approx(0.7071e-3, rel=0.02)
    assert "is that the fundamental?" in d[0]["note"]


def test_ds20_1_a_level_below_the_hum_keeps_its_frequency(monkeypatch):
    """1 V turned down to 3 mV under 5 mV of hum: the hum, there all the time, was taken as
    the source's new frequency."""
    d, st = _external(monkeypatch, [(1000, 1.0), (1000, 3e-3), (1000, 1.0)], hum=5e-3)
    assert [_read(r)[0] for r in d] == pytest.approx([1000] * 3, rel=1e-3)
    assert _read(d[1])[1] == pytest.approx(3e-3 * 0.7071, rel=0.03)
    assert not any("another frequency" in s for s in st)


@pytest.mark.parametrize("hint, low", [(None, None), ("1000", None), (None, "400")])
def test_ds20_1_a_mute_with_hum_does_not_measure_the_hum(monkeypatch, hint, low):
    """The hum is left: "100 Hz, THD 4 %" as if it were the source. With a low edge above it
    the run ended with an error."""
    d, st = _external(monkeypatch, [(1000, 1.0), MUTE, (1000, 1.0)], hum=5e-3, hint=hint, low=low)
    assert len(d) == 3 and not any("FAILED" in s for s in st), st
    assert "is the source on?" in d[1]["note"] and "100" in d[1]["note"]
    assert _read(d[2])[0] == pytest.approx(1000, rel=1e-3) and not d[2]["note"]


def test_ds20_1_channel_1_open_does_not_lead(monkeypatch):
    """CH1 + CH2 with CH1's lead off: its hum gave the fundamental of both."""
    d, _ = _external(monkeypatch, [(1000, 1.0)], hum=2e-2, hint="1000", chan="CH1 + CH2", per=3)
    r = d[0]["chans"][1]["res"]
    assert r.f0 == pytest.approx(1000, rel=1e-3) and r.thd_pct == pytest.approx(1.02, abs=0.05)
    assert "CH2" in d[0]["note"]


def test_ds20_1_no_record_of_a_minute_in_a_mute(monkeypatch):
    """The source is off and a slow wander of 0.3 Hz is left: the search for the tone took
    records of up to 86 s, in which a tone that is back is not seen."""
    seen = []
    cap = thd_tab.ThdWorker._probe

    def probe(self, dev, *a, **k):
        try:
            return cap(self, dev, *a, **k)
        finally:
            seen.append(dev.n / dev.fs)
    monkeypatch.setattr(thd_tab.ThdWorker, "_probe", probe)
    d, _ = _external(monkeypatch, [(1000, 1.0), (0.3, 1.0), (1000, 1.0)], hum=0.0)
    assert "is the source on?" in d[1]["note"] and _read(d[2])[0] == pytest.approx(1000, rel=1e-3)
    assert len(seen) >= 2 and max(seen[1:]) <= thd_tab.REPROBE_S * 1.01


def test_ds20_1_the_status_line_shows_the_note(monkeypatch):
    d, _ = _external(monkeypatch, [(1000, 1.0), MUTE], hum=0.0)
    tab = thd_tab.ThdTab()
    tab._on_result(d[0])
    assert "⚠" not in tab.status.text()
    tab._on_result(d[1])
    assert "⚠ no clear fundamental near 1 kHz" in tab.status.text()
    tab.deleteLater()


def test_ds20_1_the_generator_is_not_looked_for(monkeypatch):
    # guard: with the program's own generator nothing is searched, moved or noted
    monkeypatch.setattr(thd_tab.ThdWorker, "_follow", lambda *a: pytest.fail("looked for"))
    tab = thd_tab.ThdTab()
    tab.simulate.setChecked(True)
    tab.n_avg.setValue(1)
    c = tab._read_settings(True)
    c.simulate, c.continuous = True, False
    w = thd_tab.ThdWorker(c)
    got = []
    w.result.connect(got.append)
    w.run()
    assert len(got) == 1 and got[0]["note"] is None
    tab.deleteLater()


# --------------------------------------------------------------------------- #
# DS20-2, DS20-3
# --------------------------------------------------------------------------- #
DATE = "2026-12-24 10:00:00"


@pytest.mark.parametrize("dut", [[], [["# Device", "EL34 amp"]], [["# Notes", "new tubes"]],
                                 [["# Device", "EL34 amp"], ["# Notes", "new tubes"]]])
@pytest.mark.parametrize("title", ["# Hum and noise", "# IMD", "# THD vs power", "# XY transfer"])
def test_ds20_2_other_exports_are_refused_with_a_device_name(tmp_path, dut, title):
    p = tmp_path / "x.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(dut + [[title, DATE], ["freq_hz", "level_db"]]
                                 + [[f, -80 - f / 100] for f in range(50, 1000, 50)])
    with pytest.raises(ValueError, match="results, not a spectrum"):
        spectrum_csv.load(str(p))


def _spectrum(fs=97656.25, n=8192):
    df = fs / n
    f = np.arange(1, n // 2 + 1) * df
    y = -120 + np.random.default_rng(1).normal(0, 3, len(f))
    y[82:87] = [-60, -10, -3.0, -10, -60]
    return dict(f=f, dbv=y, f0=85 * df, v1_dbv=-3.0, fs=fs, n=n, df=df, enbw=2.6319056892,
                window="bh7", ch=0, simulate=False, stored=DATE, dut=[["# Device", "EL34"]])


@pytest.mark.parametrize("dut", [[], [["# Device", "EL34"]], [["# Device", "EL34"], ["# Notes", "x"]]])
def test_ds20_2_guard_its_own_reference_still_loads(tmp_path, dut):
    d = dict(_spectrum(), dut=dut)
    spectrum_csv.save(d, str(tmp_path / "r.csv"))
    g = spectrum_csv.load(str(tmp_path / "r.csv"))
    assert g["fs"] == d["fs"] and g["n"] == d["n"] and g["dut"] == dut
    assert g["f"] == pytest.approx(d["f"], rel=1e-8)


def test_ds20_2_a_foreign_spectrum_with_a_date_loads(tmp_path):
    """Another program's file with a "# Date" line below its own first line was refused as a
    result of this one."""
    p = tmp_path / "x.csv"
    p.write_text("# My analyzer\n# Date,2026-12-01 10:00:00\nfreq_hz,level_db\n"
                 + "".join(f"{f},{-80 - f / 100}\n" for f in range(50, 5000, 50)), encoding="utf-8")
    d = spectrum_csv.load(str(p))
    assert len(d["f"]) == 99 and d["f"][0] == 50


def test_ds20_3_a_reference_cut_to_a_few_rows_loads(tmp_path):
    """Its rows deleted by hand but for one in 150: the frequencies are still right."""
    d = _spectrum()
    p = str(tmp_path / "r.csv")
    spectrum_csv.save(d, p)
    rows = list(csv.reader(open(p, encoding="utf-8", newline="")))
    top = next(i for i, r in enumerate(rows) if r and r[0].lower().startswith("freq"))
    keep = rows[:top + 1] + rows[top + 1::150]
    with open(p, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(keep)
    g = spectrum_csv.load(p)
    assert g["f"] == pytest.approx(d["f"][::150], rel=1e-8)


def _by_a_spreadsheet(path, strict=False):
    """The file as a spreadsheet with a decimal comma opens and saves it: 'ddd.ddd' is a
    thousands separator (48828.125 → 48828125), other numbers with a point stay text."""
    rows = list(csv.reader(open(path, encoding="utf-8", newline="")))

    def cell(c):
        m = re.fullmatch(r"-?\d{1,3}\.\d{3}" if strict else r"-?\d+\.\d{3}", c)
        return c.replace(".", "") if m else c
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh, delimiter=";").writerows([[cell(c) for c in r] for r in rows])


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("fs", [97656.25, 48828.125, 390625.0, 6103.515625])
@pytest.mark.parametrize("n", [8192, 65536])
def test_ds20_3_changed_numbers_are_refused_or_right(tmp_path, fs, n, strict):
    """48828.125 in the table's top row became 48828125 and made the sample rate 1000x higher;
    the check of the frequencies then passed."""
    d = _spectrum(fs, n)
    p = str(tmp_path / "r.csv")
    spectrum_csv.save(d, p)
    _by_a_spreadsheet(p, strict)
    try:
        g = spectrum_csv.load(p)
    except ValueError as e:
        assert "another program has changed the numbers" in str(e)
        return
    assert g["fs"] == pytest.approx(fs) and g["f"].max() <= fs / 2 * 1.001
    assert g["f"] == pytest.approx(d["f"], rel=1e-6)


@pytest.mark.parametrize("name, value", [("Sample rate", "48.000"), ("Sample rate", "48,000"),
                                         ("Record length", "64,000"), ("Record length", "64.000")])
def test_ds20_3_guard_grouped_header_numbers_are_understood(tmp_path, name, value):
    d = _spectrum(48000.0, 64000)
    p = str(tmp_path / "r.csv")
    spectrum_csv.save(d, p)
    rows = list(csv.reader(open(p, encoding="utf-8", newline="")))
    for r in rows:
        if r and r[0] == name:
            r[1] = value
    with open(p, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh, delimiter=";").writerows(rows)
    g = spectrum_csv.load(p)
    assert g["fs"] == pytest.approx(48000) and g["n"] == 64000


# --------------------------------------------------------------------------- #
# SH20-1
# --------------------------------------------------------------------------- #
NAMES = ["bode.csv", "output 8 Ω.csv", "erősítő.csv", "усилитель.csv"]


def test_sh20_1_the_launchers_streams_take_any_letter(tmp_path):
    """As the launcher sets them when there is no console (pythonw). In a process of its own
    with the PC's code page."""
    src = open(os.path.join(ROOT, "HandyAudioAnalyzer.pyw"), encoding="utf-8").read()
    part = src[src.index("if sys.stdout is None"):src.index("sys.excepthook")]
    code = ("import os, sys\nout = sys.stdout\nsys.stdout = sys.stderr = None\n" + part
            + "print('Saved output 8 \\u03a9.csv \\ud800'); print('\\u0443', file=sys.stderr)\n"
            "out.write('fine')\n")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
    r = subprocess.run([sys.executable, "-X", "utf8=0", "-c", code], capture_output=True,
                       text=True, env=env, timeout=60)
    assert r.stdout == "fine", r.stderr


@pytest.mark.parametrize("name", NAMES)
def test_sh20_1_saving_prints_nothing(tmp_path, monkeypatch, name):
    # a console or a redirected output of the PC's code page cannot show every letter
    class Strict:
        def write(self, s):
            s.encode("ascii")

        def flush(self):
            pass
    monkeypatch.setattr(sys, "stdout", Strict())
    p = tmp_path / name
    bode_hs3.save_csv([dict(freq_hz=1000.0, gain_db=20.0, phase_deg=0.0)], str(p))
    assert p.read_text(encoding="utf-8").splitlines()[1].startswith("1000")


def test_sh20_1_a_scope_error_is_shown_before_the_trace():
    src = open(scope_tab.__file__, encoding="utf-8").read()
    assert src.index("self.failed.emit(driver_error(e)") < src.index("traceback.print_exc()")


# --------------------------------------------------------------------------- #
# SH20-2, SH20-5
# --------------------------------------------------------------------------- #
@pytest.fixture
def window(monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    import theme
    import tiepie_gui
    ini = lambda *a, **k: QSettings(str(tmp_path / "q.ini"), QSettings.IniFormat)  # noqa: E731
    monkeypatch.setattr(theme, "QSettings", ini)
    if hasattr(tiepie_gui, "QSettings"):
        monkeypatch.setattr(tiepie_gui, "QSettings", ini)

    def make():
        w = tiepie_gui.MainWindow()
        w._offer_save = lambda *a: True
        for t in w._measuring_tabs():
            if hasattr(t, "simulate"):
                t.simulate.setChecked(True)
        return w
    return make


@pytest.mark.parametrize("k, state", [(0.02, "done"), (0.7, "check")])
def test_sh20_2_a_crossover_kink_is_a_check(app, window, monkeypatch, k, state):
    import xy_tab
    base = [dict(p) for p in xy_tab.SimXY.XY]
    monkeypatch.setattr(xy_tab.SimXY, "XY", [dict(base[0], k=k), dict(base[1], k=0.02)])
    w = window()
    s = w.seq
    s.simulate.setChecked(True)
    s._ask_wiring = lambda *a: "continue"
    for st, cb in zip(sequence_tab.STEPS, s.steps):
        cb.setChecked(st[0] in ("gain", "xy"))
    s.start()
    t0 = time.time()
    while s.is_running() and time.time() - t0 < 60:
        app.processEvents()
        time.sleep(0.002)
    rec = {r["key"]: r for r in s._records}
    assert rec["xy"]["state"] == state and ("kink" in rec["xy"]["html"]) == (state == "check")
    assert ("see the summary" in rec["xy"]["status"]) == (state == "check")


def _pick(box, v):
    box.setCurrentIndex(min(range(box.count()), key=lambda i: abs((box.itemData(i) or 0) - v)))


def test_sh20_5_trigger_level_on_free_run_comes_back(window, tmp_path):
    w = window()
    o = w.scope
    p = str(tmp_path / "s.xml")
    _pick(o.ch_range[0], 8)
    o.trig_level.setValue(3)
    o.trig_source.setCurrentIndex(2)
    _pick(o.ch_range[0], 0.4)
    settings_store.save(w, p)
    w2 = window()
    assert settings_store.load(w2, p) == []
    assert w2.scope.trig_level.value() == o.trig_level.value() == 3
    # CH2's own range, then Free run
    o.trig_source.setCurrentIndex(1)
    _pick(o.ch_range[1], 20)
    o.trig_level.setValue(10)
    o.trig_source.setCurrentIndex(2)
    settings_store.save(w, p)
    w3 = window()
    assert settings_store.load(w3, p) == [] and w3.scope.trig_level.value() == 10
    # guard: with a trigger the level is limited to its channel's range
    o.trig_source.setCurrentIndex(0)
    assert o.trig_level.maximum() == 0.4 and abs(o.trig_level.value()) <= 0.4
