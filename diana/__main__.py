"""python -m diana : the distortion analyzer tab alone in a window (for testing)."""
import sys

import pyqtgraph as pg
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox

from .distortion_tab import DistortionTab
from .scope import GENERATOR_STUCK, generator_stuck


class Window(QMainWindow):
    """Closes only once the measurement has ended."""

    def __init__(self, tab):
        super().__init__()
        self.setWindowTitle("HS3 Distortion Analyzer")
        self.tab = tab
        self.setCentralWidget(tab)

    def closeEvent(self, e):
        if self.tab.shutdown():
            if generator_stuck():               # said before the window goes (review R24-10)
                QMessageBox.warning(self, "Close " + self.windowTitle(), GENERATOR_STUCK)
            e.accept()
        else:
            self.tab.status.setText("The measurement has not stopped yet: close the window "
                                    "again in a moment")
            e.ignore()


def main():
    pg.setConfigOptions(antialias=True, background="w", foreground="k")
    app = QApplication(sys.argv)
    win = Window(DistortionTab())
    win.resize(1300, 760)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
