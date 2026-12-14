"""Regression tests for the fifth-review Oscilloscope finding BOD5-2 (BOD5-1 is in
test_bode_cursors.py). Simulation only; the HS3 is never opened."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                     # noqa: E402
from PySide6.QtWidgets import QApplication                        # noqa: E402

import scope_tab                                                   # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class _FakeScopeWorker:
    def __init__(self):
        self.settings = []

    def isRunning(self):
        return True

    def update_settings(self, s):
        self.settings.append(s)


def _running_tab(amp):
    tab = scope_tab.ScopeTab()
    tab.gen_amp.setValue(amp)
    tab.gen_btn.blockSignals(True)
    tab.gen_btn.setChecked(True)
    tab.gen_btn.blockSignals(False)
    tab._last_settings = tab.settings()
    fake = _FakeScopeWorker()
    tab.worker = fake
    return tab, fake


def test_lowered_limit_reaches_the_running_generator(app):
    """BOD5-2: the slider was clamped with its signals blocked, so the generator kept the old
    amplitude (4 V shown as 0.5 V)."""
    tab, fake = _running_tab(4.0)
    tab.set_gen_amp_limit(0.5)
    assert tab.gen_amp.value() == pytest.approx(0.5)
    assert fake.settings, "the lowered amplitude never reached the worker"
    assert fake.settings[-1].gen_amp == pytest.approx(0.5)
    assert fake.settings[-1].gen_on is True
    tab.close()


def test_lowered_limit_reaches_it_with_another_field_invalid(app):
    """A field that does not parse (Time span) must not keep the old, higher amplitude."""
    tab, fake = _running_tab(4.0)
    tab.span.setCurrentText("abc")
    tab.set_gen_amp_limit(0.5)
    assert fake.settings and fake.settings[-1].gen_amp == pytest.approx(0.5)
    assert tab.span.currentText() == "abc"
    tab.close()


def test_raised_limit_or_amplitude_within_it_sends_nothing(app):
    tab, fake = _running_tab(0.4)
    tab.set_gen_amp_limit(0.5)            # 0.4 V is within the new limit: unchanged
    tab.set_gen_amp_limit(12.0)
    assert fake.settings == []
    assert tab.gen_amp.value() == pytest.approx(0.4)
    tab.close()
