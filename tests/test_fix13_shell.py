"""Thirteenth review, Oscilloscope: the channel table takes the width of the probe factors in
use each time they change, and narrows back when they go down (XC13-2). Simulation only; the
HS3 is never opened, settings and QSettings live in a temporary folder, no dialog is shown."""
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
    tmp = tmp_path_factory.mktemp("fix13shell")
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


def test_xc13_2_channel_table_width_follows_the_probe_factor_both_ways(app):
    """Each change added 4 px and a smaller factor never gave the width back: ×1, ×10, ×100,
    ×1000, ×1, ×10, ×1 measured 530, 551, 572, 593, 597, 601, 605 px. Now each factor always
    gives the same width, and the cursor readout keeps its size."""
    w = tiepie_gui.MainWindow()
    w._offer_save = lambda *a: True
    t = w.scope
    t.simulate.setChecked(True)
    w.tabs.setCurrentWidget(t)
    w.resize(1520, 860)
    w.show()
    pump(app, 0.3)
    try:
        seen = {}
        for k in (1, 10, 100, 1000, 1, 10, 1, 10, 1):
            t.set_probe_factors((k, k))
            pump(app, 0.05)
            seen.setdefault(k, []).append(t.meas.width())
        for k, ws in seen.items():
            assert max(ws) == min(ws), (k, ws)
        assert seen[1][0] < seen[10][0] < seen[100][0] < seen[1000][0]
        ci0 = t.cursor_info.width()
        for _ in range(10):
            t.set_probe_factors((10, 10))
            t.set_probe_factors((1, 1))
        pump(app, 0.1)
        assert t.meas.width() == seen[1][0]
        assert t.cursor_info.width() == ci0
    finally:
        w.close()
        w.deleteLater()
        pump(app, 0.1)
