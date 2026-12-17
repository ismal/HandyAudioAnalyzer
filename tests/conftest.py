"""Shared fixtures for all test files."""
import gc

import pytest


@pytest.fixture(autouse=True)
def _gc_in_main_thread():
    """The cyclic garbage collector only in the main thread. The windows and tabs of the tests
    are top-level widgets that only the collector frees, and it runs in whichever thread
    allocates: in a worker QThread it destroys Qt and pyqtgraph widgets outside the GUI thread,
    and that deadlocks against the main thread's painting
    (test_fix11_bplus.py::test_bp11_8_measured_nodes_keep_their_values hung in processEvents
    while a RippleWorker collected the earlier tests' windows)."""
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()
        gc.collect()
