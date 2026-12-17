"""Tenth review (2026-12), settings_store.py and dut_info.py:
SH10-1: a control character pasted into Device or Notes (Word's manual line break U+000B)
was written raw into the settings XML, which then could not be read back, so at the next
start every setting (generator limit, Max. output power) fell back to the defaults. Now
save replaces the characters XML does not allow with a space, and a file written before
that still opens (those characters read as a space);
SH10-4: a line break in Device or Notes split the quoted '# Notes' CSV row over two lines,
so the program's own stereo Bode CSV reloaded as a 'transfer' reference without CH2;
dut_rows now puts each on one line;
SH10-6: an editable combo box whose tab names its committed text in the "committedText"
property (the Amplifier tab's Load) saves that text, not a half-typed one.
Qt offscreen, simulated, settings and QSettings in a temporary folder; no HS3."""
import os
import re
import sys
import xml.etree.ElementTree as ET
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                     # noqa: E402
from PySide6.QtWidgets import (QApplication, QComboBox, QDoubleSpinBox,  # noqa: E402
                               QFormLayout, QLineEdit, QTabWidget, QVBoxLayout, QWidget)

import dut_info                                                   # noqa: E402
import settings_store                                             # noqa: E402

BAD_XML = "\x01\x08\x0b\x0c\x0e\x1f\ufffe\uffff"


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class FakeWindow(QWidget):
    """What settings_store.save/load need: an 'Amplifier' tab with a generator limit, a
    Max. output power, Device and Notes fields and an editable Load box."""

    def __init__(self):
        super().__init__()
        self.tabs = QTabWidget(self)
        QVBoxLayout(self).addWidget(self.tabs)
        tab = QWidget()
        form = QFormLayout(tab)
        tab.gen_limit = QDoubleSpinBox()
        tab.gen_limit.setRange(0.1, 12.0)
        tab.gen_limit.setValue(12.0)
        tab.max_power = QDoubleSpinBox()
        tab.max_power.setRange(0.1, 500.0)
        tab.max_power.setValue(15.0)
        tab.dut = QLineEdit()
        tab.notes = QLineEdit()
        tab.load = QComboBox()
        tab.load.setEditable(True)
        tab.load.addItems(["4", "8", "16"])
        tab.load.setCurrentText("8")
        for name in ("gen_limit", "max_power", "dut", "notes", "load"):
            form.addRow(name, getattr(tab, name))
        self.tab = tab
        self.tabs.addTab(tab, "Amplifier")
        self.resize(900, 600)


def _param(path, name):
    root = ET.parse(path).getroot()
    for p in root.iter("param"):
        if p.get("name") == name:
            return p.text
    raise KeyError(name)


# ----------------------------------------------------------------- SH10-1, save side
def test_control_character_in_device_saves_a_readable_file(app, tmp_path):
    w = FakeWindow()
    w.tab.gen_limit.setValue(1.0)
    w.tab.max_power.setValue(5.0)
    w.tab.dut.setText("EL84 PP\x0bserial 1234")           # Word's manual line break
    assert w.tab.dut.text() == "EL84 PP\x0bserial 1234"   # QLineEdit keeps it
    path = str(tmp_path / "s.xml")
    settings_store.save(w, path)
    raw = open(path, "rb").read()
    assert b"\x0b" not in raw
    ET.parse(path)                                         # well-formed
    w2 = FakeWindow()
    assert settings_store.load(w2, path) == []
    assert w2.tab.gen_limit.value() == pytest.approx(1.0)
    assert w2.tab.max_power.value() == pytest.approx(5.0)
    assert w2.tab.dut.text() == "EL84 PP serial 1234"


@pytest.mark.parametrize("ch", list(BAD_XML))
def test_every_xml_invalid_character_is_replaced_on_save(app, tmp_path, ch):
    w = FakeWindow()
    w.tab.notes.setText(f"a{ch}b")
    w.tab.gen_limit.setValue(2.0)
    path = str(tmp_path / "s.xml")
    settings_store.save(w, path)
    assert _param(path, "notes") == "a b"
    w2 = FakeWindow()
    settings_store.load(w2, path)
    assert w2.tab.gen_limit.value() == pytest.approx(2.0)
    assert w2.tab.notes.text() == "a b"


def test_lone_surrogate_is_replaced_on_save(app, tmp_path):
    # Qt can't hold a lone surrogate in a QLineEdit here; a value a sequence step set
    # temporarily goes through the same save path
    w = FakeWindow()
    w.seq = SimpleNamespace(temporary_values=lambda: {id(w.tab.notes): "a\ud800b"})
    w.tab.gen_limit.setValue(3.0)
    path = str(tmp_path / "s.xml")
    settings_store.save(w, path)
    assert _param(path, "notes") == "a b"
    w2 = FakeWindow()
    settings_store.load(w2, path)
    assert w2.tab.gen_limit.value() == pytest.approx(3.0)


def test_tab_and_line_feed_are_kept(app, tmp_path):
    w = FakeWindow()
    w.tab.dut.setText("a\tb")
    w.tab.notes.setText("c\nd")
    path = str(tmp_path / "s.xml")
    settings_store.save(w, path)
    w2 = FakeWindow()
    settings_store.load(w2, path)
    assert w2.tab.dut.text() == "a\tb"
    assert w2.tab.notes.text() == "c\nd"


# ----------------------------------------------------------------- SH10-1, load side
def _old_style_file(path, texts, gen_limit="1.0", max_power="5.0"):
    """A settings file as the code before SH10-1 wrote it: ElementTree with the text values
    as they are (raw control characters, a surrogate as a character reference)."""
    root = ET.Element("HandyAudioAnalyzer", version="0.1", saved="2026-12-01T10:00:00")
    ET.SubElement(root, "window", tab="Amplifier", width="900", height="600")
    el = ET.SubElement(root, "tab", name="Amplifier")
    for name, kind, text in (("gen_limit", "float", gen_limit),
                             ("max_power", "float", max_power),
                             *((n, "text", t) for n, t in texts.items())):
        p = ET.SubElement(el, "param", name=name, type=kind)
        p.text = text
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def test_old_file_with_control_characters_still_opens(app, tmp_path):
    path = str(tmp_path / "old.xml")
    _old_style_file(path, {"dut": "EL84 PP\x0bserial 1234", "notes": "x\x0cy\x01z"})
    with pytest.raises(ET.ParseError):
        ET.parse(path)                                     # what made it unreadable
    w = FakeWindow()
    assert settings_store.load(w, path) == []
    assert w.tab.gen_limit.value() == pytest.approx(1.0)   # the saved limits come back
    assert w.tab.max_power.value() == pytest.approx(5.0)
    assert w.tab.dut.text() == "EL84 PP serial 1234"
    assert w.tab.notes.text() == "x y z"


def test_old_file_with_surrogate_or_noncharacter_still_opens(app, tmp_path):
    path = str(tmp_path / "old.xml")
    _old_style_file(path, {"dut": "a\ud800b", "notes": "c\uffffd\ufffee"})
    raw = open(path, "rb").read()
    assert b"&#55296;" in raw                              # how ElementTree wrote it
    w = FakeWindow()
    assert settings_store.load(w, path) == []
    assert w.tab.gen_limit.value() == pytest.approx(1.0)
    assert w.tab.dut.text() == "a b"
    assert w.tab.notes.text() == "c d e"


def test_old_file_with_encoded_surrogate_bytes_opens(app, tmp_path):
    path = str(tmp_path / "old.xml")
    _old_style_file(path, {"dut": "aSURb"})
    raw = open(path, "rb").read().replace(b"SUR", b"\xed\xa0\x80")
    open(path, "wb").write(raw)
    w = FakeWindow()
    settings_store.load(w, path)
    assert w.tab.gen_limit.value() == pytest.approx(1.0)
    assert w.tab.dut.text() == "a b"


def test_valid_character_references_are_kept_when_repairing(app, tmp_path):
    path = str(tmp_path / "old.xml")
    _old_style_file(path, {"dut": "PLACE\x0b", "notes": "n"})
    raw = open(path, "rb").read().replace(b"PLACE", b"caf&#233; &#x41;&amp;#11;")
    open(path, "wb").write(raw)
    w = FakeWindow()
    settings_store.load(w, path)
    assert w.tab.dut.text() == "café A&#11; "
    assert w.tab.gen_limit.value() == pytest.approx(1.0)


def test_file_broken_otherwise_still_fails_with_its_own_error(app, tmp_path):
    path = str(tmp_path / "broken.xml")
    _old_style_file(path, {"dut": "a\x0bb"})
    raw = open(path, "rb").read()
    assert raw.index(b"\x0b") < len(raw) - 30
    open(path, "wb").write(raw[:-30])                      # cut off: not repairable
    with pytest.raises(ET.ParseError) as e:
        settings_store.load(FakeWindow(), path)
    assert "invalid token" in str(e.value)                  # the first error, as before
    path2 = str(tmp_path / "broken2.xml")
    open(path2, "wb").write(b"<?xml version='1.0'?>\n<HandyAudioAnalyzer><tab>")
    with pytest.raises(ET.ParseError):
        settings_store.load(FakeWindow(), path2)


# ----------------------------------------------------------------- SH10-1, real window
@pytest.fixture
def sandbox(app, tmp_path, monkeypatch):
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


def test_pasted_control_character_keeps_the_limits_at_the_next_start(app, sandbox, tmp_path):
    from PySide6.QtGui import QGuiApplication
    w = sandbox()
    w.amp.gen_limit.setValue(1.0)
    w.amp.max_power.setValue(5.0)
    QGuiApplication.clipboard().setText("EL84 PP\x0bserial 1234")
    w.amp.dut.setFocus()
    w.amp.dut.paste()
    path = str(tmp_path / "ctrl.xml")
    assert w._write(path)
    ET.parse(path)                                         # readable
    w2 = sandbox()                                         # the next start
    w2.restore_last_settings()
    assert "ctrl.xml" in w2.windowTitle()
    assert w2.amp.gen_limit.value() == pytest.approx(1.0)
    assert w2.amp.max_power.value() == pytest.approx(5.0)
    assert "\x0b" not in w2.amp.dut.text()
    assert re.sub(r"\s+", " ", w2.amp.dut.text()) == "EL84 PP serial 1234"


def test_old_file_with_control_character_restores_at_start(app, sandbox, tmp_path):
    w = sandbox()
    w.amp.gen_limit.setValue(1.0)
    w.amp.max_power.setValue(5.0)
    w.amp.dut.setText("EL84")
    path = str(tmp_path / "old.xml")
    assert w._write(path)
    # as the code before SH10-1 left it: a raw U+000B in the Device text
    raw = open(path, "rb").read().replace(b">EL84<", b">EL84 PP\x0bserial<")
    assert b"\x0b" in raw
    open(path, "wb").write(raw)
    w2 = sandbox()
    w2.restore_last_settings()
    assert "old.xml" in w2.windowTitle()
    assert w2.amp.gen_limit.value() == pytest.approx(1.0)
    assert w2.amp.max_power.value() == pytest.approx(5.0)
    assert w2.amp.dut.text() == "EL84 PP serial"


# ----------------------------------------------------------------- SH10-4
class Setup:
    def __init__(self, name, notes):
        self.n, self.no = name, notes

    def dut_name(self):
        return self.n.strip()

    def dut_notes(self):
        return self.no.strip()


@pytest.mark.parametrize("brk", ["\n", "\r\n", "\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e",
                                 "\x85", "\u2028", "\u2029", "\t", "\x00", "\x7f"])
def test_dut_rows_are_one_line(brk):
    rows = dut_info.dut_rows(Setup(f"EL84{brk}PP", f"new caps{brk}bias 32 mA, 450 V"))
    assert rows == [["# Device", "EL84 PP"], ["# Notes", "new caps bias 32 mA, 450 V"]]
    for _, text in rows:
        assert len(text.splitlines()) == 1


def test_dut_rows_plain_text_unchanged_and_empty_left_out():
    assert dut_info.dut_rows(Setup("EL84 PP – Ü", "bias 32 mA, 450 V; \"new\"")) == [
        ["# Device", "EL84 PP – Ü"], ["# Notes", "bias 32 mA, 450 V; \"new\""]]
    assert dut_info.dut_rows(Setup("\n", "\r\n")) == []
    assert dut_info.dut_rows(None) == []
    assert dut_info.dut_rows(object()) == []
    assert dut_info.clean_text(None) == ""
    assert dut_info.clean_text("a\r\n\r\nb") == "a b"


def _stereo_results():
    out = []
    for f, g, p, g2, p2 in ((100, -0.1, -2.0, -0.2, -3.0), (1000, -0.5, -9.0, -0.6, -10.0),
                            (10000, -1.5, -30.0, -1.7, -31.0)):
        out.append(dict(freq_hz=f, gain_db=g, phase_deg=p, vin_pk=1.0, vout_pk=10.0, fs=1e6,
                        range_ch1=2.0, range_ch2=2.0, captures=1, clip_ch1=False,
                        clip_ch2=False, gain2_db=g2, phase2_deg=p2, vout2_pk=9.0,
                        mode="stereo"))
    return out


@pytest.mark.parametrize("notes", ["new caps\nbias 32 mA, 450 V", "new caps\r\nbias",
                                   "freq 1\nx", "a\x0bb"])
def test_stereo_bode_csv_with_multiline_notes_reloads_stereo(tmp_path, notes):
    import bode_hs3
    import bode_refs
    path = str(tmp_path / "b.csv")
    bode_hs3.save_csv(_stereo_results(), path, dut_info.dut_rows(Setup("EL84\nPP", notes)))
    lines = open(path, encoding="utf-8", newline="").read().splitlines()
    assert lines[0].startswith("# Device,") and lines[1].startswith("# Notes,")
    assert lines[2].startswith("freq_hz")                  # the header is the third line
    pts = bode_refs.load_bode_csv(path)
    assert [q["freq_hz"] for q in pts] == [100, 1000, 10000]
    assert [q.get("gain2_db") for q in pts] == pytest.approx([-0.2, -0.6, -1.7])
    assert {q.get("mode") for q in pts} == {"stereo"}


# ----------------------------------------------------------------- SH10-6 (contract C1)
def test_half_typed_load_saves_the_committed_text(app, tmp_path):
    w = FakeWindow()
    w.tab.load.setProperty("committedText", "8")           # what amp_tab keeps in use
    w.tab.load.lineEdit().setText("16")                    # typed, not yet committed
    assert w.tab.load.currentText() == "16"
    path = str(tmp_path / "s.xml")
    settings_store.save(w, path)
    assert _param(path, "load") == "8"
    # the change check compares the same value, so the file and the snapshot agree
    assert settings_store.snapshot(w)["Amplifier"]["load"] == "8"
    # once committed, that is what is saved
    w.tab.load.setProperty("committedText", "16")
    settings_store.save(w, path)
    assert _param(path, "load") == "16"


def test_without_committed_text_the_shown_text_is_saved(app, tmp_path):
    w = FakeWindow()
    w.tab.load.lineEdit().setText("16")
    path = str(tmp_path / "s.xml")
    settings_store.save(w, path)
    assert _param(path, "load") == "16"                    # no property: as before
    w.tab.load.setProperty("committedText", 5)             # not a str: ignored
    settings_store.save(w, path)
    assert _param(path, "load") == "16"
    fixed = QComboBox()                                    # not editable: ignored
    fixed.addItems(["50 Hz", "60 Hz"])
    fixed.setProperty("committedText", "60 Hz")
    assert settings_store._get(fixed, "choice") == "50 Hz"


def test_loading_an_editable_combo_is_unchanged(app, tmp_path):
    w = FakeWindow()
    w.tab.load.setProperty("committedText", "8")
    seen = []
    w.tab.load.lineEdit().editingFinished.connect(lambda: seen.append(w.tab.load.currentText()))
    path = str(tmp_path / "s.xml")
    _old_style_file(path, {"load": "16"})
    assert settings_store.load(w, path) == []
    assert w.tab.load.currentText() == "16"
    assert seen == ["16"]                                  # the tab commits as after typing


def _type_into_load(app, w, text):
    """Type `text` into the Amplifier tab's Load box as a user does, without Enter."""
    from PySide6.QtTest import QTest
    le = w.amp.load.lineEdit()
    w.show()
    le.setFocus()
    app.processEvents()
    le.selectAll()
    QTest.keyClicks(le, text)
    app.processEvents()


def test_real_window_saves_committed_load_given_by_the_property(app, sandbox, tmp_path):
    """settings_store side of C1 in the real window, the property set as amp_tab does."""
    w = sandbox()
    amp = w.amp
    committed = amp._load_text
    amp.load.setProperty("committedText", committed)
    _type_into_load(app, w, "1")                           # starting '16', Enter not pressed
    assert amp.load.currentText() != committed             # the box shows the typed text
    assert amp._load_text == committed                     # the tab still uses this one
    path = str(tmp_path / "s.xml")
    assert w._write(path)                                  # what Ctrl+S does
    assert _param(path, "load") == committed
    assert not w.settings_changed()                        # snapshot and file agree


def test_amp_tab_half_typed_load_is_not_saved(app, sandbox, tmp_path):
    """The Amplifier tab side of contract C1 (amp_tab.py keeps committedText)."""
    w = sandbox()
    amp = w.amp
    if amp.load.property("committedText") is None:
        pytest.skip("amp_tab does not set committedText (contract C1, amp_tab side)")
    assert amp.load.property("committedText") == amp._load_text
    committed = amp._load_text
    _type_into_load(app, w, "1")                           # Enter not pressed
    assert amp._load_text == committed
    path = str(tmp_path / "s.xml")
    assert w._write(path)
    assert _param(path, "load") == committed
    amp.load.lineEdit().editingFinished.emit()             # Enter: now it is in use
    assert amp.load.property("committedText") == amp._load_text != committed
    assert w._write(path)
    assert _param(path, "load") == amp._load_text
