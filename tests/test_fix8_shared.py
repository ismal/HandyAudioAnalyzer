"""Eighth review, shared modules: thousands-grouped cells in decimal-comma Bode CSVs
(SH8-1), ambiguous "20,000" in frequency/time fields (SH8-2), one failing tab in
_apply_setup (SH8-3), the F12 tooltip (SH8-4)."""
import os
import types

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


# ---------------------------------------------------------------- SH8-1 bode_refs
def test_sh8_1_dot_grouped_thousands_in_decimal_comma_csv(tmp_path):
    import bode_refs
    p = tmp_path / "eu.csv"
    p.write_text("Frequenz;Verstärkung;Phase\n100;-0,5;-2,1\n1.000;-0,52;-12,5\n"
                 "10.000;-1,2;-30\n20.000;-3,0;-45\n", encoding="utf-8")
    pts = bode_refs.load_bode_csv(str(p))
    assert [d["freq_hz"] for d in pts] == [100.0, 1000.0, 10000.0, 20000.0]
    assert [d["gain_db"] for d in pts] == [-0.5, -0.52, -1.2, -3.0]


def test_sh8_1_number_rules():
    from bode_refs import _number
    assert _number("1.000", True) == 1000.0
    assert _number("-1.234.567", True) == -1234567.0
    assert _number("1.000", False) == 1.0            # comma-separated file: '.' is the decimal
    assert _number("1.5", True) == 1.5               # not a 3-digit group: still a decimal
    assert _number("0,5", True) == 0.5
    assert _number("1.000,5", True) == 1000.5
    assert _number("1,000.5", False) == 1000.5


# ---------------------------------------------------------------- SH8-2 si_units
@pytest.mark.parametrize("text", ["20,000", "1,000 Hz", "1,000Hz", "20,000 Hz", "1,500k",
                                  "-1,000", "1,000,000"])
def test_sh8_2_grouped_comma_frequency_is_refused(text):
    from si_units import parse_freq
    with pytest.raises(ValueError, match="ambiguous"):
        parse_freq(text)


def test_sh8_2_message_suggests_unambiguous_forms():
    from si_units import parse_freq, parse_time
    with pytest.raises(ValueError) as e:
        parse_freq("20,000")
    assert "20000" in str(e.value) and "20k" in str(e.value)
    with pytest.raises(ValueError) as e:
        parse_freq("1,500k")
    assert "1500k" in str(e.value) and "1.5k" in str(e.value)
    with pytest.raises(ValueError, match="ambiguous"):
        parse_time("1,000 ms")


@pytest.mark.parametrize("text,hz", [("1,5k", 1500.0), ("2,25 kHz", 2250.0), ("1,5", 1.5),
                                     ("12,34", 12.34), ("0,500", 0.5), ("1000", 1000.0),
                                     ("20k", 20000.0), ("1,0000", 1.0)])
def test_sh8_2_decimal_comma_still_accepted(text, hz):
    from si_units import parse_freq
    assert parse_freq(text) == pytest.approx(hz)


def test_sh8_2_time_decimal_comma_still_accepted():
    from si_units import parse_time
    assert parse_time("0,5 s") == pytest.approx(0.5)
    assert parse_time("0,500 s") == pytest.approx(0.5)
    assert parse_time("2,5 ms") == pytest.approx(2.5e-3)


# ---------------------------------------------------------------- SH8-3/4 main window
@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def win(app, tmp_path_factory):
    import settings_store
    import tiepie_gui
    from PySide6.QtCore import QSettings
    tmp = tmp_path_factory.mktemp("fix8shared")
    ini = str(tmp / "q.ini")
    mp = pytest.MonkeyPatch()
    mp.setattr(settings_store, "_documents", lambda: str(tmp))
    mp.setattr(tiepie_gui, "QSettings", lambda *a, **k: QSettings(ini, QSettings.IniFormat))
    w = tiepie_gui.MainWindow()
    yield w
    w.stop_all()
    mp.undo()


def test_sh8_3_one_failing_tab_does_not_stop_the_others(win, monkeypatch, capsys):
    called = []

    def boom():
        raise RuntimeError("hum update failed")
    monkeypatch.setattr(win.hum, "update_from_setup", boom)
    monkeypatch.setattr(win.bode, "_calibration_context_changed",
                        lambda: (_ for _ in ()).throw(RuntimeError("bode failed")))
    for name in ("power", "seq", "balance", "xy"):
        tab = getattr(win, name)
        monkeypatch.setattr(tab, "update_from_setup",
                            types.MethodType(lambda self, n=name: called.append(n), tab))
    win._apply_setup()                              # must not raise
    assert called == ["power", "xy", "balance", "seq"]
    assert "hum update failed" in capsys.readouterr().err


def test_sh8_4_f12_tooltip_does_not_promise_anywhere(win):
    tip = win.stop_all_btn.toolTip()
    assert "from anywhere" not in tip and "dialog" in tip
