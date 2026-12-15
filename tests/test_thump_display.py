"""Power-up thump (Sequence tab): a simulated thump is marked as such on the plot, in the log
and in the report, never goes into a real sequence's report, and the plot has a CH1 / CH2 key.
All in simulation; settings and reports go to a temporary folder."""
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def win(app, tmp_path_factory):
    import settings_store
    import tiepie_gui
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QMessageBox
    tmp = tmp_path_factory.mktemp("thump")
    mp = pytest.MonkeyPatch()
    mp.setattr(settings_store, "_documents", lambda: str(tmp))
    mp.setattr(tiepie_gui, "QSettings",
               lambda *a, **k: QSettings(str(tmp / "q.ini"), QSettings.IniFormat))
    for name in ("warning", "critical", "information"):
        mp.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Ok))
    mp.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    w = tiepie_gui.MainWindow()
    w._offer_save = lambda *a: True
    yield w
    w.stop_all()
    pump(app, 20, lambda: not w._busy())
    mp.undo()


def pump(app, seconds, until):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until():
            return True
        time.sleep(0.005)
    return False


@pytest.fixture(scope="module")
def thump(app, win):
    s = win.seq
    s.simulate.setChecked(True)
    statuses = []
    orig = s.status.setText
    s.status.setText = lambda t: (statuses.append(t), orig(t))[1]
    try:
        s.record_thump()
        assert pump(app, 30, lambda: not s.is_running() and s.thump is not None)
    finally:
        s.status.setText = orig
    return s, statuses


def test_simulated_thump_is_marked_on_screen(thump):
    s, statuses = thump
    assert s.thump["sim"] is True
    assert s.plot_caption.isVisible() or not s.isVisible()
    assert "SIMULATED" in s.plot_caption.text()
    assert "simulated" in s.log.toHtml()
    assert any("Simulating" in t for t in statuses)
    assert not any("switch the amplifier on now" in t for t in statuses)


def test_thump_plot_has_a_channel_key(thump):
    s, _ = thump
    legend = s.plot.getPlotItem().legend
    assert legend is not None
    assert [label.text for _, label in legend.items] == ["CH1", "CH2"]


def test_simulated_thump_stays_out_of_a_real_report(thump):
    s, _ = thump
    s._sim = False                          # a real sequence
    assert s._thump_for_report() is None
    s._sim = True                           # a simulated sequence
    assert s._thump_for_report() is s.thump
    assert "simulated" in s._thump_html()


def test_real_thump_is_not_marked(app, win):
    s = win.seq
    r = dict(s.thump)
    r["sim"] = False
    r["run"] = s._run
    s._on_thump(r)
    assert "SIMULATED" not in s.plot_caption.text()
    assert "simulated" not in s._thump_html()
    s._sim = False
    assert s._thump_for_report() is s.thump
    s._sim = True
    assert s._thump_for_report() is None
