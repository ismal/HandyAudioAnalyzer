"""Screenshots for the amplifier testing guide, made in Simulate mode only (the HS3 is never
opened). Dark theme, 1400 x 860, Segoe UI 9, like docs/screenshots.

usage (from the project folder):
    set QT_QPA_PLATFORM=offscreen
    python docs/guide/make_screenshots.py
Writes docs/guide/*.png.
"""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJ)
os.chdir(PROJ)

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QMessageBox

# nothing may block: every message box answers at once
for name in ("critical", "warning", "information"):
    setattr(QMessageBox, name, staticmethod(lambda *a, n=name: print(f"[{n}]", a[1:3]) or 0))
QMessageBox.question = staticmethod(lambda *a: QMessageBox.Yes)
QMessageBox.exec = lambda self: QMessageBox.Ok

import pyqtgraph as pg
import theme
import tiepie_gui as g
import diana.distortion_tab as dt

# Distortion tab: a simulated "amplifier" (gain 10, H2 −74 dB, H3 −80 dB) between CH1 and CH2
_Worker = dt.DianaWorker
dt.DianaWorker = lambda s, sim: _Worker(s, sim, sim_device=dict(
    G=10.0, lag_deg=-3.0, sign=1, harm={2: (-74.0, 0.6), 3: (-80.0, 1.9)}))

app = QApplication([])
app.setFont(QFont("Segoe UI", 9))
pg.setConfigOptions(antialias=True)
theme.apply("dark")
w = g.MainWindow()
mgr = theme.ThemeManager.__new__(theme.ThemeManager)
theme.QObject.__init__(mgr)
mgr.choice, mgr.app, mgr.settings = "dark", app, None
mgr.set_choice = lambda k: None
mgr.add_menu(w.menuBar())
w.add_help_menu()
w._offer_save = lambda action: True
w.resize(1400, 860)
w.show()


def pump(cond, t):
    t0 = time.monotonic()
    while not cond() and time.monotonic() - t0 < t:
        app.processEvents()
        time.sleep(0.01)


def shot(name):
    pump(lambda: False, 0.4)
    w.grab().save(os.path.join(HERE, name))
    print("saved", name)


# ---- Hum & noise: instrument floor, then Continuous with 1 average (live bars) ----
h = w.hum
w.tabs.setCurrentWidget(h)
h.simulate.setChecked(True)
h.measure_floor()
pump(lambda: not h.is_running(), 60)
h.n_avg.setValue(1)
h.resolution.setCurrentIndex(0)
h.start(True)
n0 = {"n": 0}
h.worker.result.connect(lambda *_: n0.__setitem__("n", n0["n"] + 1))
pump(lambda: n0["n"] >= 3, 60)
shot("hum_live.png")
h.stop()
pump(lambda: not h.is_running(), 20)

# ---- Bode: stereo mode, 10 Hz - 100 kHz (two simulated amplifier channels) ----
b = w.bode
w.tabs.setCurrentWidget(b)
b.simulate.setChecked(True)
b.mode.setCurrentIndex(1)               # Stereo: CH1 and CH2 vs generator
b.fstart.setText("10")
b.fstop.setText("100k")
b.points.setValue(9)
b.resolution.setCurrentText("14")
b.start_sweep()
pump(lambda: b.worker is not None and not b.worker.isRunning(), 180)
shot("bode_stereo.png")
b.view.setCurrentIndex(2)               # Difference CH1 − CH2
shot("bode_balance.png")
b.view.setCurrentIndex(0)

# ---- FFT: 997 Hz, both channels, a simulated push-pull amp (H3 > H2) ----
f = w.thd
w.tabs.setCurrentWidget(f)
f.simulate.setChecked(True)
f.source.setCurrentIndex(0)
f.freq.setText("997")
f.amplitude.setValue(0.4)
f.channel.setCurrentIndex(2)            # CH1 + CH2
f.bandwidth.setText("20k")
f.sim_harm.setText("0.05, 0.25, 0, 0.04")
f.sim_noise.setValue(80)
f.n_avg.setValue(4)
f.start(False)
pump(lambda: not f.is_running(), 60)
shot("fft_997.png")

# ---- Distortion: reference mode, simulated device ----
d = w.dist
w.tabs.setCurrentWidget(d)
d.simulate.setChecked(True)
d.amp.setValue(0.2)
d.channel.setCurrentIndex(1)            # CH2 = amplifier output
d.reference.setChecked(True)            # CH1 = amplifier input
d.captures.setValue(64)
d.start()
pump(lambda: not d.is_running(), 120)
shot("distortion_reference.png")

# ---- Oscilloscope: 1 kHz square wave (simulated RC low-pass on CH2) ----
sc = w.scope
w.tabs.setCurrentWidget(sc)
sc.simulate.setChecked(True)
sc.span.setCurrentText("2 ms")
sc.gen_wave.setCurrentText("Square")
sc.gen_freq.setText("1k")
sc.gen_amp.setValue(0.5)
sc.ch_range[0].setCurrentIndex(sc.ch_range[0].findData(0.8))
sc.ch_range[1].setCurrentIndex(sc.ch_range[1].findData(0.8))
sc.gen_btn.setChecked(True)             # generator on -> scope runs
pump(lambda: False, 3.0)
shot("scope_square.png")
sc.stop_acquisition(wait=True)

w.close()
