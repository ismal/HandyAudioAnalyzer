"""Garbage collection only in the GUI thread: the app's pyqtgraph GarbageCollector, and the
shared test fixture (tests/conftest.py) that a worker thread no longer collects in."""
import gc
import os
import sys
import threading
import time
import weakref

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                        # noqa: E402
from PySide6.QtWidgets import QApplication                           # noqa: E402
from pyqtgraph.util.garbage_collector import GarbageCollector        # noqa: E402

import tiepie_gui                                                    # noqa: E402


class _Window:
    def add_start_tab_menu(self, *_):
        pass

    add_help_menu = restore_last_settings = show_start_tab = show = add_start_tab_menu

    def menuBar(self):
        return None

    def screen(self):                            # (fit_to_screen, review SH22-3)
        return QApplication.primaryScreen()

    def width(self):
        return 1400

    height = width

    def resize(self, w, h):
        pass


class _Themes:
    def __init__(self, app):
        pass

    def add_menu(self, bar):
        return None


def test_main_collects_on_a_gui_thread_timer(monkeypatch):
    """main() keeps a GarbageCollector on the app: automatic collection off, a running timer
    in the GUI thread (window, theme and settings are stand-ins; nothing is read or saved)."""
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(tiepie_gui, "QApplication", lambda argv: app)
    monkeypatch.setattr(tiepie_gui, "MainWindow", _Window)
    monkeypatch.setattr(tiepie_gui.theme, "ThemeManager", _Themes)
    monkeypatch.setattr(tiepie_gui, "qInstallMessageHandler", lambda h: None)
    monkeypatch.setattr(app, "exec", lambda: 0, raising=False)
    gc.enable()                                  # as at start-up (the fixture turned it off)
    try:
        with pytest.raises(SystemExit):
            tiepie_gui.main()
        c = app.gc_collector
        assert isinstance(c, GarbageCollector) and c.timer.isActive()
        assert not gc.isenabled()
    finally:
        if hasattr(app, "gc_collector"):
            app.gc_collector.timer.stop()
            del app.gc_collector


def test_collector_frees_cycles_in_the_gui_thread():
    app = QApplication.instance() or QApplication([])
    c = GarbageCollector(interval=0.05)

    class Node:
        pass

    refs = []
    for _ in range(5000):                        # cycles: only the collector frees them
        a, b = Node(), Node()
        a.b, b.a = b, a
        refs.append(weakref.ref(a))
    del a, b
    end = time.monotonic() + 3
    while time.monotonic() < end and any(r() is not None for r in refs):
        app.processEvents()
        time.sleep(0.01)
    c.timer.stop()
    assert all(r() is None for r in refs)


def test_fixture_keeps_collection_out_of_worker_threads():
    """During a test automatic collection is off: a worker thread that allocates many
    objects does not run the collector (it destroyed Qt widgets there and deadlocked)."""
    assert not gc.isenabled()
    before = gc.get_stats()[0]["collections"]

    def work():
        junk = [[i] for i in range(200000)]
        del junk

    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert gc.get_stats()[0]["collections"] == before
