"""Shared pytest set-up for all test files."""
import gc
import os
import sys

import pytest

# Qt's offscreen platform has no fonts of its own: without them every text is measured wrong and
# six layout tests failed (R23-17). Before any test file makes its QApplication
if sys.platform == "win32":
    os.environ.setdefault("QT_QPA_FONTDIR",
                          os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))


@pytest.fixture(autouse=True)
def _gc_in_main_thread():
    """The cyclic garbage collector only in the main thread. The windows and tabs of the tests
    (FakeWindow, HumTab, ...) are top-level widgets that only the collector frees, and it
    runs in whichever thread allocates: in a worker thread (RippleWorker) it destroyed an
    earlier test's pyqtgraph widgets outside the GUI thread, and that deadlocked against the
    main thread's painting (test_bp11_8_measured_nodes_keep_their_values hung in
    processEvents). The app does the same with pyqtgraph's GarbageCollector (tiepie_gui.main).
    One full collection after each test (the one before it would only repeat the previous
    test's)."""
    gc.disable()
    try:
        yield
    finally:
        gc.enable()
        gc.collect()
