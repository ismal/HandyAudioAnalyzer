"""Twelfth review, Oscilloscope: with the Oscilloscope as start-up tab and ×10 probes the
cursor readout gets the height its widest text needs from the first show, measured in its
own font (UI12-1). Simulation only; the HS3 is never opened, settings and QSettings live in a
temporary folder, no dialog is shown."""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                     # noqa: E402
from PySide6.QtCore import QSettings                              # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox           # noqa: E402

import settings_store                                             # noqa: E402
import tiepie_gui                                                 # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module", autouse=True)
def _redirect(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fix12shell")
    mp = pytest.MonkeyPatch()
    mp.setattr(settings_store, "_documents", lambda: str(tmp))
    mp.setattr(tiepie_gui, "QSettings",
               lambda *a, **k: QSettings(str(tmp / "q.ini"), QSettings.IniFormat))
    for name in ("warning", "critical", "information", "question"):
        mp.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Ok))
    yield tmp
    mp.undo()


def pump(app, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)


@pytest.mark.parametrize("k", [1.0, 10.0])
def test_ui12_1_readout_fits_when_the_scope_is_the_start_up_tab(app, k):
    """As main() does: build the window, set the probes, make the Oscilloscope current and
    show it with no event processed before. The readout was sized in the default font and cut
    off its last row with ×10 probes; now its form must be the one its own font needs."""
    w = tiepie_gui.MainWindow()
    w._offer_save = lambda *a: True
    t = w.scope
    t.simulate.setChecked(True)
    t.set_probe_factors((k, k))
    w.tabs.setCurrentWidget(t)
    t.ycur_btns[0].setChecked(True)
    w.resize(1520, 860)
    w.show()
    pump(app, 0.5)
    try:
        ci, probe = t.cursor_info, t._cursor_probe
        assert probe.font().family() == ci.font().family()
        start = t._cursor_form, t._cursor_hint
        rows = [t._cursor_row(s, t._cursor_form, h) for s, h in
                zip(t._widest_cursor_lines(k), t._cursor_hint + t._cursor_hint[1:])]
        ci.setText(t._cursor_table(rows))                  # the widest text, in the label itself
        assert ci.sizeHint().width() <= ci.width() and ci.sizeHint().height() <= ci.height()
        t._fit_cursor_form()                               # and nothing left to correct later
        assert (t._cursor_form, t._cursor_hint) == start
    finally:
        w.close()
        w.deleteLater()
        pump(app, 0.1)
