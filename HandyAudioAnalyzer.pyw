"""Start the analyzer without a console window (double-click, or pythonw).

pythonw has no console: an error at start-up would vanish without a trace. This launcher
writes every uncaught error to HandyAudioAnalyzer.log in the settings folder
(Documents\\HandyAudioAnalyzer) and shows it in a message box."""

import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _log_path():
    try:
        import settings_store
        folder = settings_store.default_folder()
    except Exception:
        folder = os.path.expanduser("~")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, "HandyAudioAnalyzer.log")


def _report(exc_type, exc, tb):
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    path = "(no log: the log folder could not be created)"
    try:
        path = _log_path()
        with open(path, "a", encoding="utf-8") as fh:
            import datetime
            fh.write(f"\n===== {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n{text}")
    except Exception:
        pass
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox
        if QApplication.instance() is None:
            QApplication([])
        QMessageBox.critical(None, "HandyAudioAnalyzer: error",
                             f"{exc_type.__name__}: {exc}\n\nDetails are in {path}")
    except Exception:
        pass


# pythonw: print() would fail, and with the PC's code page also for 'output 8 Ω.csv' (SH20-1)
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8", errors="backslashreplace")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8", errors="backslashreplace")
sys.excepthook = _report

try:
    import tiepie_gui
    tiepie_gui.main()
except SystemExit:
    raise
except BaseException:
    _report(*sys.exc_info())
    sys.exit(1)
