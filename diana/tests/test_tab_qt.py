"""Distortion tab, offscreen: theme of the noise markers (review C6), CSV export (C4),
reference-mode tile labels and the one-capture display (B14). Simulator only."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from diana import runner as R                        # noqa: E402
from diana.scope import FakeScope                    # noqa: E402


@pytest.fixture(scope="module")
def app():
    a = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield a


@pytest.fixture
def tab(app):
    import theme
    theme.install()
    from diana import distortion_tab as dt
    t = dt.DistortionTab()
    yield t
    theme.apply("light")
    t.timer.stop()
    t.deleteLater()


def _results(n, **kw):
    sc = FakeScope(seed=21, device=dict(G=2.0, hp_hz=20.0) if kw.get("reference") else None)
    sc.start = lambda: setattr(sc, "_t_ready", 0.0)       # no simulated capture time
    run = R.Runner(sc)
    run.begin(R.AnaSettings(K=7, N=4096, channel=1 if kw.get("reference") else 0, **kw))
    while run.acc.n < n:
        sc.start()
        run.process(sc.fetch())
    return run.results()


def test_c6_noise_markers_follow_theme(tab, app):
    import theme
    pen = lambda: tab.noise_marks.opts["pen"].color().name()     # noqa: E731
    assert pen() == "#d62728"
    theme.apply("dark")
    app.processEvents()
    assert pen() == theme.DARK_MAP["#d62728"], pen()
    theme.apply("light")
    app.processEvents()
    assert pen() == "#d62728"


def test_b14_tiles_single_capture_and_reference_labels(tab):
    tab._on_update(_results(1))
    tab._redraw()
    assert tab.tiles["thd"][0].text() == "unknown"
    assert tab.tiles["largest"][0].text() == "not tested"
    assert tab.tile_titles["thd"].text() == "THD"
    tab._on_update(_results(4, reference=True))
    tab._redraw()
    assert tab.tile_titles["thd"].text().startswith("Device THD")
    assert "total" in tab.tile_titles["thdn"].text() and "total" in tab.tile_titles["noise"].text()
    assert "gain measured" in tab.tiles["gain"][1].text()
    assert tab.tiles["thd"][0].text() not in ("unknown", "–")


def test_c4_export(tab, tmp_path, monkeypatch):
    from diana import distortion_tab as dt
    calls, warnings = [], []

    def dialog(parent, title, start, filt):
        calls.append(start)
        return os.path.join(str(tmp_path), "out", "d.csv"), filt
    monkeypatch.setattr(dt.QFileDialog, "getSaveFileName", staticmethod(dialog))
    monkeypatch.setattr(dt.QMessageBox, "warning",
                        staticmethod(lambda *a: warnings.append(a[1:]) or 0))
    monkeypatch.setattr(dt, "_default_folder", lambda: str(tmp_path / "Docs"))
    # nothing measured yet: no dialog, no crash, Save disabled
    tab.latest = None
    tab.export()
    assert not calls and not tab.save_btn.isEnabled()
    # measured: the dialog starts in the default folder (created), the file is written
    tab._on_update(_results(3))
    os.makedirs(tmp_path / "out")
    tab.export()
    assert calls[0] == os.path.join(str(tmp_path / "Docs"), "distortion.csv")
    assert os.path.isdir(tmp_path / "Docs") and os.path.isfile(tmp_path / "out" / "d.csv")
    # the next export starts where the last one went
    tab.export()
    assert os.path.dirname(calls[1]) == str(tmp_path / "out")

    # file open in Excel: a message, no exception
    def locked(r, path, comments=()):
        raise PermissionError(13, "Permission denied", path)
    monkeypatch.setattr(dt, "export_csv", locked)
    tab.export()
    assert warnings and "open in another program" in warnings[-1][1]
