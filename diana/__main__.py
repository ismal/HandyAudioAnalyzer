"""python -m diana : the distortion analyzer tab alone in a window (for testing)."""
import sys

import pyqtgraph as pg
from PySide6.QtWidgets import QApplication, QMainWindow

from .distortion_tab import DistortionTab


def main():
    pg.setConfigOptions(antialias=True, background="w", foreground="k")
    app = QApplication(sys.argv)
    win = QMainWindow()
    win.setWindowTitle("HS3 Distortion Analyzer")
    tab = DistortionTab()
    win.setCentralWidget(tab)
    win.resize(1300, 760)
    win.closeEvent = lambda e: (tab.shutdown(), e.accept())
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
