"""The harmless 'precise timer' warning is dropped; other Qt messages still print."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtCore import QMessageLogContext, QtMsgType            # noqa: E402

import tiepie_gui                                                    # noqa: E402

TIMER = ("QEventDispatcherWin32Private::registerTimer: Failed to create a precise timer "
         "with interval 20 ms, downgrading to a coarse one...")


def test_precise_timer_warning_dropped(capsys):
    tiepie_gui._qt_messages(QtMsgType.QtWarningMsg, QMessageLogContext(), TIMER)
    assert capsys.readouterr().err == ""


def test_other_messages_still_printed(capsys):
    tiepie_gui._qt_messages(QtMsgType.QtWarningMsg, QMessageLogContext(), "something else")
    tiepie_gui._qt_messages(QtMsgType.QtCriticalMsg, QMessageLogContext(), TIMER)
    err = capsys.readouterr().err
    assert "something else" in err and "precise timer" in err   # only the warning is quiet
