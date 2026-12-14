"""Per-channel reference slot (colour, show/hide, Store, Clear), shared by the
Oscilloscope and THD tabs."""

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QCheckBox, QColorDialog, QFrame, QHBoxLayout, QPushButton

REF_COLORS = ("#9467bd", "#ff7f0e")       # default reference colours per channel


class ChannelRefSlot(QFrame):
    """One stored reference for one channel: colour swatch, show box, Store, Clear.
    data: any dict with a 'name' (the tab decides what it holds and how to draw it)."""

    def __init__(self, ch, on_store, on_change, color=None, what="measurement", label=None,
                 tip=None):
        super().__init__()
        self.ch = ch
        self.label = label or f"Ref CH{ch + 1}"      # e.g. "Ref 1" for a whole result
        self.data = None
        self.color = color or REF_COLORS[ch]
        self._on_store, self._on_change = on_store, on_change
        self.setFrameShape(QFrame.StyledPanel)
        self.swatch = QPushButton()
        self.swatch.setFixedSize(22, 22)
        self.swatch.setToolTip("Change colour")
        self.swatch.clicked.connect(self.pick_color)
        self.show_box = QCheckBox()
        self.show_box.setChecked(True)
        self.show_box.toggled.connect(lambda _: self._on_change())
        self.store_btn = QPushButton("Store")
        self.store_btn.setToolTip(tip or f"Keep the current CH{ch + 1} {what} as its reference")
        self.store_btn.clicked.connect(lambda: self._on_store(self.ch))
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self.clear)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 3, 6, 3)
        lay.addWidget(self.swatch)
        lay.addWidget(self.show_box, 1)
        lay.addWidget(self.store_btn)
        lay.addWidget(self.clear_btn)
        self._refresh()

    def set_data(self, data):
        self.data = data
        self.show_box.setChecked(True)
        self._refresh()
        self._on_change()

    def clear(self):
        self.data = None
        self._refresh()
        self._on_change()

    def pick_color(self):
        c = QColorDialog.getColor(QColor(self.color), self, f"{self.label} colour")
        if c.isValid():
            self.color = c.name()
            self._refresh()
            self._on_change()

    def visible(self):
        return self.data is not None and self.show_box.isChecked()

    def _refresh(self):
        self.swatch.setStyleSheet(f"QPushButton {{ background: {self.color}; "
                                  "border: 1px solid #888888; border-radius: 3px; }")
        name = self.data["name"] if self.data else "(empty)"
        self.show_box.setText(f"{self.label} · {name}" if self.data else f"{self.label} {name}")
        self.show_box.setEnabled(self.data is not None)
        self.clear_btn.setEnabled(self.data is not None)
