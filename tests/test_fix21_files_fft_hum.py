"""Twenty-first review: files read, the FFT tab with an external signal, B+ sag, hum, the tap
test and the colours (OD21-1, OD21-3 … OD21-6, DS21-1, DS21-4, HB21-1 … HB21-6, SH21-1 …
SH21-6).

OD21-1  thousands grouped the French or Swiss way are read, and rows left out are counted.
OD21-3  Bode references whose columns are separated by spaces.
OD21-4  an inverting amplifier reads about −180° at 1 kHz in every sweep.
OD21-5  a new Load on the Amplifier tab moves the 'On a speaker' curve.
OD21-6  '1,000' with '26.123': the frequencies, which rise, tell which mark is which.
DS21-1  a source that changes its frequency in the middle of an average is followed.
DS21-4  CH1 + CH2 without a hint: the tone is looked for at both.
HB21-1 / 2  B+ sag: a lead that comes and goes is no sag and no clipping.
HB21-3  hum 23 dB above the noise is found.
HB21-4 / 6  tap test: typing a name survives the next tap, and "<" in a name.
SH21-1 / 2  B+ sag: a Max. output power lowered on the way up or in clipping is kept.
SH21-4  grey text has enough contrast in both themes.
SH21-6  the command line does not offer 8 bit.

Simulated devices only, no HS3. "Guard" cases passed before the change too.
"""
import math
import os
import re
import sys
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtCore import Qt                                         # noqa: E402
from PySide6.QtTest import QTest                                      # noqa: E402
from PySide6.QtWidgets import QApplication, QLineEdit, QMessageBox    # noqa: E402

import bode_hs3                                                       # noqa: E402
import bode_refs                                                      # noqa: E402
import bplus                                                          # noqa: E402
import hum_analysis as ha                                             # noqa: E402
import impedance_tab                                                  # noqa: E402
import settings_store                                                 # noqa: E402
import tap_test                                                       # noqa: E402
import thd_tab                                                        # noqa: E402
from test_fix11_hum import _tap                                       # noqa: E402
from test_fix20_hum import _Amp                                       # noqa: E402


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
    monkeypatch.setattr(bplus, "SIM_TIME", 0.0)
    monkeypatch.setattr(bplus, "_wait", lambda *a, **k: None)
    return msgs


# --------------------------------------------------------------------------- #
# OD21-1, OD21-3, OD21-6
# --------------------------------------------------------------------------- #
def _file(tmp_path, text, enc="utf-8"):
    p = tmp_path / "f.txt"
    p.write_bytes(text.encode(enc))
    return str(p)


@pytest.mark.parametrize("mark, enc", [("\u202f", "utf-8"), ("\u202f", "utf-16"),
                                       ("\u00a0", "cp1252"), ("\u2019", "cp1252"),
                                       ("'", "utf-8"), ("?", "utf-8")])
def test_od21_1_thousands_of_other_countries(tmp_path, mark, enc):
    """Every row from 1000 Hz up was lost, without a message."""
    text = f"Freq;Gain;Phase\n100;-0,52;12,5\n900;0,1;1,2\n1{mark}000;0;0\n20{mark}000;-3,1;-45,2\n"
    pts = bode_refs.load_bode_csv(_file(tmp_path, text, enc))
    assert [p["freq_hz"] for p in pts] == [100, 900, 1000, 20000]
    assert [p["gain_db"] for p in pts] == [-0.52, 0.1, 0, -3.1] and pts.skipped == 0
    z, _ = impedance_tab.load_speaker(_file(tmp_path, text.replace("-", "").replace(
        ";0;0", ";6;0"), enc))
    assert [f for f, _ in z] == [100, 900, 1000, 20000]


def test_od21_1_rows_left_out_are_counted(tmp_path, monkeypatch, boxes):
    path = _file(tmp_path, "100;1,5;3\n1*000;2,5;4\n10*000;3,5;5\n200;2,0;3\n")
    pts = bode_refs.load_bode_csv(path)
    assert len(pts) == 2 and pts.skipped == 2 and "2 rows" in pts.note
    z, _ = impedance_tab.load_speaker(path)
    assert len(z) == 2 and z.skipped == 2
    tab = impedance_tab.ZoutTab()
    tab.set_speaker(z, "a.txt", True, path)
    assert "2 rows" in tab.status.text()


def test_od21_1_notes_are_left_alone():
    assert bode_refs.ungroup("# at 6'000 V\n6'000;1\n") == "# at 6'000 V\n6000;1\n"


@pytest.mark.parametrize("text", ["20 -0,52 12,5\n1000 12,95 -5,1\n20000 9,67 -65,69\n",
                                  "* Freq(Hz) SPL(dB) Phase(degrees)\n20 -0.52 12.5\n"
                                  "1000 12.95 -5.1\n20000 9.67 -65.69\n",
                                  "20\t-0,52\t12,5\n1000\t12,95\t-5,1\n20000\t9,67\t-65,69\n",
                                  "20, -0.52, 12.5\n1000, 12.95, -5.1\n20000, 9.67, -65.69\n"])
def test_od21_3_columns_separated_by_spaces(tmp_path, text):
    """'20 -0,52 12,5' was read as 20-0.52…; tabs and commas are the guard."""
    pts = bode_refs.load_bode_csv(_file(tmp_path, text))
    assert [(p["freq_hz"], p["gain_db"], p["phase_deg"]) for p in pts] == [
        (20, -0.52, 12.5), (1000, 12.95, -5.1), (20000, 9.67, -65.69)]


def test_od21_6_rising_frequencies_tell_the_marks(tmp_path):
    path = _file(tmp_path, "20\t25.114\n100\t26.012\n1,000\t26.123\n20,000\t24.871\n")
    assert [(p["freq_hz"], p["gain_db"]) for p in bode_refs.load_bode_csv(path)] == [
        (20, 25.114), (100, 26.012), (1000, 26.123), (20000, 24.871)]
    assert [f for f, _ in impedance_tab.load_speaker(path)[0]] == [20, 100, 1000, 20000]
    # guard: a decimal comma where the frequencies rise that way
    path = _file(tmp_path, "20,125\t-1,250\n100,250\t-2,500\n900,500\t-3,125\n")
    assert [p["freq_hz"] for p in bode_refs.load_bode_csv(path)] == [20.125, 100.25, 900.5]


# --------------------------------------------------------------------------- #
# OD21-4, OD21-5, SH21-6
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("at_ref", [-179.9, 179.9, -180.0, 180.0, 178.0])
def test_od21_4_an_inverting_amplifier_reads_one_way(tmp_path, at_ref):
    f = np.geomspace(20, 20e3, 31)
    ph = at_ref - 20 * np.log10(f / 1e3)
    out = bode_hs3.unwrap_deg((ph + 180) % 360 - 180, f)
    assert np.interp(1e3, f, out) == pytest.approx(-180, abs=2.1)
    # a reference saved by an earlier version stands on the sweep
    path = _file(tmp_path, "freq_hz,gain_db,phase_deg\n" + "".join(
        f"{a:.3f},0.5,{b:.3f}\n" for a, b in zip(f, ph)))
    pts = bode_refs.load_bode_csv(path)
    assert [p["phase_deg"] for p in pts] == pytest.approx(list(out), abs=0.01)


def test_od21_5_a_new_load_moves_the_speaker_curve():
    class Setup:
        load = 8.0

        def load_ohm(self):
            return self.load

        def __getattr__(self, name):
            return lambda *a: {"gen_limit_vpk": 12.0, "max_power_w": 15.0, "mains_hz": 50.0}.get(
                name, "")
    tab = impedance_tab.ZoutTab()
    tab.setup = Setup()
    tab.update_from_setup()
    tab.speaker.setCurrentIndex(1)
    tab.data[0] = [dict(freq=f, zout=complex(3, 0), clip=False, ch=0, run=1, H=1)
                   for f in (100.0, 1000.0, 5000.0)]
    tab._redraw()
    before = tab.scurves[0].getData()[1].copy()
    tab.setup.load = 4.0
    tab.update_from_setup()
    want = 20 * math.log10((4 / 7) / (8 / 11))
    assert before - tab.scurves[0].getData()[1] == pytest.approx([want] * 3, abs=1e-6)


def test_sh21_6_no_8_bit():
    with open(os.path.join(ROOT, "bode_hs3.py"), encoding="utf-8") as fh:
        assert re.search(r'"--resolution".*?choices=\[12, 14, 16\]', fh.read(), re.S)


# --------------------------------------------------------------------------- #
# DS21-1, DS21-4
# --------------------------------------------------------------------------- #
def _external(monkeypatch, signal, channels=(0,), n_avg=4, t_end=30.0, hint=None):
    """The worker on an external source: signal(channel, t). The last result."""
    class Source(thd_tab.SimBackend):
        def __init__(self, c):
            super().__init__(c)
            self.t0 = 0.0
            self.g = np.random.default_rng(4)

        def capture(self, should_stop=None):
            if should_stop and should_stop():
                raise InterruptedError
            t = self.t0 + np.arange(self.n) / self.fs
            self.t0 += self.n / self.fs + 0.03
            out = []
            for ch in self.chs:
                r = self.range[ch]
                q = 2 * r / 2 ** self.bits
                x = signal(ch, t) + self.g.normal(0, 3e-5, self.n)
                out.append(np.clip(np.round(x / q) * q, -r, r - q))
            if w.cfg.continuous and self.t0 > t_end:
                w.stop()
            return out
    monkeypatch.setattr(thd_tab, "SimBackend", Source)
    monkeypatch.setattr(thd_tab.time, "sleep", lambda s: None)
    w = thd_tab.ThdWorker(SimpleNamespace(
        source="ext", waveform="Sine", freq=None, amplitude=1.0, hint=hint,
        channels=list(channels), range=None, coupling_ac=False, n_harm=10, n_avg=n_avg,
        record_length=65536, window="bh7", bandwidth=None, f_low=20.0, auto_acq=True, bits=16,
        fs=None, simulate=True, sim_harm=[], sim_noise=0, sim_hum=0.0, mains=50.0,
        continuous=t_end > 5, open_timeout=1))
    res, fail = [], []
    w.result.connect(res.append)
    w.failed.connect(fail.append)
    w.run()
    assert res and not fail, fail
    return res[-1]


def _tone(f, t, a=1.0):
    return a * (np.sin(2 * np.pi * f * t) + 0.01 * np.sin(4 * np.pi * f * t))


@pytest.mark.parametrize("f1, f2", [(1000.0, 1250.0), (1000.0, 400.0), (2600.0, 1300.0)])
def test_ds21_1_a_change_within_an_average(monkeypatch, f1, f2):
    """The average with both tones in it became the 'before' spectrum: the new tone was taken
    for hum until Stop. A change at each of the four records of an average."""
    for k in range(4):
        ts = 6.0 + 0.7 * k
        d = _external(monkeypatch, lambda ch, t: np.where(t < ts, _tone(f1, t), _tone(f2, t)))
        assert d["chans"][0]["res"].f0 == pytest.approx(f2, rel=1e-3), k


@pytest.mark.parametrize("ch1", ["open", "hum"])
def test_ds21_4_a_tone_at_ch2_only(monkeypatch, ch1):
    def signal(ch, t):
        if ch == 1:
            return _tone(997.0, t)
        a = 0.02 if ch1 == "hum" else 0.0
        return a * np.sin(2 * np.pi * 50 * t) + a / 2 * np.sin(2 * np.pi * 100 * t)
    d = _external(monkeypatch, signal, channels=(0, 1), n_avg=2, t_end=3.0)
    r = d["chans"][1]["res"]
    assert r.f0 == pytest.approx(997.0, abs=0.5) and r.thd_pct == pytest.approx(1.0, abs=0.05)


def test_ds21_4_guard_hum_alone_is_still_measured(monkeypatch):
    d = _external(monkeypatch, lambda ch, t: _tone(50.0, t, 0.1), channels=(0, 1), n_avg=1,
                  t_end=3.0)
    assert d["chans"][0]["res"].f0 == pytest.approx(50.0, abs=0.2)


# --------------------------------------------------------------------------- #
# HB21-1, HB21-2, SH21-1, SH21-2
# --------------------------------------------------------------------------- #
def _sag(monkeypatch, hook=None, limit=None, **k):
    """A B+ sag run. hook(n, ch, x): changes record n of a channel; limit(w, n, dev): called
    after record n. (points, statuses, failures, device)."""
    n = [0]

    class Dev(_Amp):
        def capture(self, should_stop=None):
            out = super().capture(should_stop)
            n[0] += 1
            if hook:
                out = [hook(n[0], ch, x) for ch, x in enumerate(out)]
            if limit:
                limit(w, n[0], self)
            return out
    monkeypatch.setattr(bplus, "SimSag", Dev)
    c = dict(run=1, f=1000.0, steps=10, settle=0.5, load=8.0, max_power=5.0, max_thd=10.0,
             gen_limit=12.0, simulate=True, mains=50.0, open_timeout=1.0,
             m=dict(gain=12.0, top=math.sqrt(2 * 5.2 * 8), hum=0.002, notch=0.0, inside=0.3,
                    sag=0.05))
    m = k.pop("m", {})
    c.update(k)
    c["m"] = dict(c["m"], **m)
    w = bplus.SagWorker(SimpleNamespace(**c))
    pts, st, fail = [], [], []
    w.point.connect(pts.append)
    w.status.connect(st.append)
    w.failed.connect(fail.append)
    w.run()
    return pts, st, fail, w._dev


def _gap(x):
    x = x.copy()
    x[len(x) // 4:] = 0.0
    return x


@pytest.mark.parametrize("at", range(4, 16, 2))
def test_hb21_1_2_a_contact_break_is_read_again(monkeypatch, at):
    """CH1's lead off for 3/4 of one record: the gain read low, and the next drive gave up to
    16 times Max. output power."""
    pts, st, fail, dev = _sag(monkeypatch, lambda n, ch, x: _gap(x) if n == at and ch == 0 else x,
                              m=dict(top=40.0))
    assert not fail, fail
    assert dev.top <= 5.0 * 1.1 and st[-1].startswith("Done")
    _, steps = bplus.SagPage.split(pts)
    assert steps[-1]["p_w"] == pytest.approx(5.0, rel=0.05)


def test_hb21_1_2_a_lead_that_stays_loose_ends_the_run(monkeypatch):
    for ch0, words in ((0, "CH1's signal comes and goes"), (1, "B+ at CH2 comes and goes")):
        _, _, fail, dev = _sag(monkeypatch,
                               lambda n, ch, x: _gap(x) if n >= 9 and ch == ch0 else x)
        assert fail and words in fail[0]
        assert dev.top <= 5.0 * 1.1


def test_sh21_1_a_limit_lowered_on_the_way_up(monkeypatch):
    """15 → 0.5 W while 'setting the level…' for 1.5 W: the run went on to that and stayed."""
    for at in (11, 12, 14, 15):
        done = []

        def limit(w, n, dev):
            if n == at:
                w.set_limits(max_power=0.5)
                done.append(len(dev.powers))
        _, _, fail, dev = _sag(monkeypatch, limit=limit, max_power=15.0, steps=3,
                               m=dict(top=40.0))
        assert done and not fail, fail
        assert max(dev.powers[done[0]:]) <= 0.5 * 1.1, at


def test_sh21_2_a_limit_lowered_in_clipping(monkeypatch):
    """The gain of the clipping amplifier set the new drive too high."""
    done = []

    def limit(w, n, dev):
        clip = [p for p in dev.powers if p > 5.1]
        if not done and len(clip) == 2:             # (the climb, then the level itself)
            w.set_limits(max_power=2.5)
            done.append(len(dev.powers))
    _, _, fail, dev = _sag(monkeypatch, limit=limit, max_power=15.0, max_thd=60.0, steps=3)
    assert done and not fail, fail
    after = dev.powers[done[0]:]
    assert after and all(p <= 2.5 * 1.1 for p in after)


# --------------------------------------------------------------------------- #
# HB21-3 … HB21-6
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("scale, found", [(1.0, True), (2.0, True), (0.0, False)])
def test_hb21_3_hum_well_above_the_noise_is_found(scale, found):
    """15 / 25 / 6 µV at 50 / 100 / 150 Hz in 150 µV of noise: "no hum line found"."""
    fs, n = 195312.5, 131072
    g = np.random.default_rng(2)
    t = np.arange(n) / fs
    for _ in range(6):
        caps = [g.normal(0, 150e-6 / math.sqrt(20e3) * math.sqrt(fs / 2), n)
                + sum(math.sqrt(2) * v * scale * np.cos(2 * np.pi * k * 50.02 * t + k)
                      for k, v in ((1, 15e-6), (2, 25e-6), (3, 6e-6))) for _ in range(4)]
        assert bool(ha.analyze(caps, fs).mains_found) == found


def test_hb21_4_a_name_being_typed_survives_the_next_tap(app):
    page = tap_test.TapPage()
    page.show()
    page.add_tap(_tap(1, True))
    page.add_tap(_tap(2, True))
    it = page.table.item(0, page.NAME_COL)
    page.table.setCurrentItem(it)
    page.table.editItem(it)
    app.processEvents()
    ed = page.table.findChild(QLineEdit)
    ed.selectAll()
    QTest.keyClicks(ed, "V1")
    page.add_tap(_tap(3, True))
    app.processEvents()
    eds = [e for e in page.table.findChildren(QLineEdit) if e.isVisible()]
    assert [e.text() for e in eds] == ["V1"]
    QTest.keyClicks(eds[0], "2a")
    QTest.keyClick(eds[0], Qt.Key_Return)
    app.processEvents()
    assert page.taps[0]["name"] == "V12a" and page.table.rowCount() == 3
    page.hide()


def test_hb21_6_a_name_with_an_angle_bracket():
    html = tap_test.summary_html([_tap(1, False, "ring", name="V1 <6SN7> left")])
    assert "&lt;6SN7&gt;" in html and "<6SN7>" not in html


# --------------------------------------------------------------------------- #
# SH21-4
# --------------------------------------------------------------------------- #
def test_sh21_4_grey_text_can_be_read():
    """4.5:1 is the usual least contrast; 'gray' and #888 / #999 gave 2.6 … 3.8."""
    import theme

    def lum(c):
        v = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]

    def ratio(a, b):
        hi, lo = sorted((lum(a), lum(b)), reverse=True)
        return (hi + 0.05) / (lo + 0.05)
    grey = "#666666"
    assert ratio(grey, theme.LIGHT["panel"]) > 4.5
    assert ratio(theme.DARK_MAP[grey], theme.DARK["panel"]) > 4.5
    pale = re.compile(r"color:\s?(gray|#888|#999|#888888|#999999)\b[^;]*'")
    for name in os.listdir(ROOT):
        if name.endswith(".py"):
            with open(os.path.join(ROOT, name), encoding="utf-8") as fh:
                assert not pale.search(fh.read()), name


def test_sh21_4_the_sequence_log_has_no_fixed_grey():
    """The log is no QLabel, so the theme does not map its colours: #666666 on the dark log
    was 2.9:1."""
    with open(os.path.join(ROOT, "sequence_tab.py"), encoding="utf-8") as fh:
        text = fh.read()
    body = text[text.index("def _record("):text.index("def _write_report(")]
    assert "color:" not in re.sub(r"<style>.*?</style>", "", body, flags=re.S)
