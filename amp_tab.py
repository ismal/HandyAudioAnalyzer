"""
Amplifier tab: the amplifier under test, set once for all tabs, and a gain test.

Setup (read by the other tabs through the getters below):
  load resistance, rated power, mains frequency, generator amplitude limit, power and
  THD limits, generator ramp-down time.
Gain test (stereo wiring: generator to both amplifier inputs, outputs on their loads to
CH1/CH2): gain and polarity of each channel at a small level, then at 1 W; from that the
input needed for 1 W and (extrapolated) for the rated power, and the channel balance.
"""

import math
import re
import threading
from types import SimpleNamespace

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

import bode_hs3
import hs3_common
import levels
from hs3_common import Aborted, driver_error, wait
from si_units import fmt_freq, parse_freq
import theme

OWNER = "Gain test"
GEN_MAX_VPK = 12.0                 # the HS3 generator's own maximum
SAFE_FIRST_RMS = 0.010              # gain test: the first level rises from here (review SEQ4-6)
CH_COLORS = ("#1f77b4", "#d62728")
REPORT_FONT_SCALE = 1.35          # result table and notes: larger than the setup controls
F_MIN, F_MAX = 10.0, 100e3         # gain test frequency range
RES16_F_MAX = 5e3                  # 16 bit up to here, 14 bit above (review AMP-1)
# gain test, 1 W stage (review AMP8-1/-3): the point is accepted within TARGET_TOL of the
# target (or from (1 - LIMIT_TOL) to (1 + TARGET_TOL) of it when _measure lowered it for
# the power limit, AMP9-2); at most MAX_RELEVELS corrections, each raising the drive by at
# most RAISE_MAX; a gain more than COMPRESS_DROP below the small-signal gain, or the power
# rising less than linearly with the drive over a step of more than K_MIN_STEP (ln of the
# drive ratio, AMP9-3), means the output compresses or clips. The first attempt at the
# target is predicted to give at most LIMIT_AIM × Max. output power (AMP9-5).
TARGET_TOL = 0.02
LIMIT_TOL = 0.03
MAX_RELEVELS = 3
RAISE_MAX = 1.25
COMPRESS_DROP = 0.10
K_MIN_STEP = 0.1
LIMIT_AIM = 0.95
INVALID_RETRIES = 3                # invalid (NaN) captures in a row before stopping (AMP8-2)
# below this gain at the small level no amplifier answers (off, standby, volume at zero, a
# lead off): the same threshold as power_tab.MIN_GAIN (review AMP9-1)
MIN_GAIN = 0.1


def gain_resolution(freq):
    """Resolution of the gain test at `freq`, the same in Simulate and on the HS3
    (review AMP-1). At 16 bit the HS3 samples at only 195.3 kSa/s: 97.7 kHz is Nyquist
    (the gain read 0.67 dB low there), and a trigger jitter of up to one sample (360·f/fs
    degrees) shrinks the averaged phasor: 0.14 dB at 20 kHz, 0.9 dB at 50 kHz. Above 5 kHz
    the test runs at 14 bit (3.125 MSa/s, under 12° and 0.02 dB at 100 kHz)."""
    return 16 if freq <= RES16_F_MAX else 14


def fmt_v(v):
    if v >= 0.9995:
        return f"{v:.3g} V"
    if v >= 0.9995e-3:
        return f"{v * 1e3:.3g} mV"
    return f"{v * 1e6:.3g} µV"


def fmt_w(p):
    if p >= 0.9995:
        return f"{p:.3g} W"
    if p >= 0.9995e-3:
        return f"{p * 1e3:.3g} mW"
    return f"{p * 1e6:.3g} µW"


def polarity(phase_deg):
    return "in phase" if abs((phase_deg + 180) % 360 - 180) < 90 else "inverted"


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #

def parse_load(text):
    """Load resistance in Ω from '4', '4.5', '4,5', '4 Ω', '4 ohm(s)', '4R', '4R7'; None when
    it is not a positive number."""
    t = text.strip().lower().replace(",", ".").replace("Ω", "").replace("ω", "")
    t = re.sub(r"\s*ohms?$", "", t).strip()
    m = re.fullmatch(r"(\d+)r(\d*)", t)                # 4R, 4R7 (resistor notation)
    if m:
        t = m.group(1) + ("." + m.group(2) if m.group(2) else "")
    try:
        r = float(t)
    except ValueError:
        return None
    return r if 0 < r < 1e6 else None

class GainWorker(QThread):
    step = Signal(object)          # dict: one measured level
    status = Signal(str)
    failed = Signal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._stop = False
        self._lock = threading.Lock()
        self._limits = None               # pending (gen_limit V pk, max_power W)
        self._applied_pk = 0.0            # generator amplitude set right now, V pk
        self._gain = None                 # largest gain measured at the last level
        self._clamps = 0                  # times a lowered limit cut the amplitude
        self._lowered_for_limit = False   # the last _measure lowered the drive for power

    def stop(self):
        self._stop = True

    def set_limits(self, gen_limit=None, max_power=None):
        """Limits changed on the Amplifier tab while the test runs (review LIM6-6).
        Thread-safe: the worker adopts them before its next amplitude or stop check and
        lowers the generator at once if it is driving above them."""
        with self._lock:
            pg, pp = self._limits if self._limits is not None else (None, None)
            self._limits = (gen_limit if gen_limit is not None else pg,
                            max_power if max_power is not None else pp)

    def _adopt(self):
        """Copy pending limits set by set_limits() into cfg (worker thread)."""
        with self._lock:
            lim, self._limits = self._limits, None
        if lim is None:
            return
        gen_limit, max_power = lim
        if gen_limit is not None:
            self.cfg.gen_limit = float(gen_limit)
        if max_power is not None:
            self.cfg.max_power = float(max_power)

    def _clamp(self, dev, gain=None):
        """Adopt changed limits; lower the generator at once when its amplitude is above
        the generator limit, or (from `gain`, the last or freshly measured gain) drives
        more than the max. output power. Returns True when the amplitude was lowered."""
        self._adopt()
        c = self.cfg
        pk = self._applied_pk
        if pk <= 0:
            return False
        new_pk = min(pk, c.gen_limit)
        g = self._gain if gain is None else gain
        if g is not None and math.isfinite(g) and g > 0:
            vmax = math.sqrt(max(c.max_power, 0.0) * c.load) / g
            new_pk = min(new_pk, vmax * math.sqrt(2))
        if not math.isfinite(new_pk):                     # never set_amplitude(nan) (AMP8-2)
            return False
        if new_pk < pk * (1 - 1e-9):
            dev.set_amplitude(new_pk)
            self._applied_pk = new_pk
            self._clamps += 1
            return True
        return False

    def _stop_now(self, dev):
        """should_stop for the device and wait(): Stop, and adopt lowered limits at once."""
        self._clamp(dev)
        return self._stop

    def _measure(self, dev, f_act, vin, rng, label):
        """Measure one point at `vin` rms. If a limit lowered while the point was measured
        changed the drive, or the measured output is above the power limit (the gain can
        be higher at a lower level than at the previous one, review AMP7-3), lower the
        generator and measure again at the level now applied. The next drive comes from
        the measured power and its trend with the drive, so a gain that rises steeply as
        the drive falls converges (review AMP7-3 follow-up); if the point cannot be
        brought within the limit it is not returned as valid (None, with the limit
        message). -> (res or None, vin used)."""
        c = self.cfg
        res, vin_used = None, vin
        hist = []                                         # (pk, power) measured here
        invalid = 0
        self._lowered_for_limit = False
        for _ in range(10):
            n0 = self._clamps
            pk = vin * math.sqrt(2)
            r = bode_hs3.measure_point(dev, f_act, self._args(vin), rng)
            res = self._result(r, vin, label)
            vin_used = vin
            # a stereo trigger failure (or a dead input) gives a NaN gain, and every
            # power check below is False for NaN: the level was raised unchecked and
            # set_amplitude(nan) called for ever. Such a capture is invalid: retry it at
            # the same drive a few times, then stop (review AMP8-2).
            bad = [i for i in range(2)
                   if not (math.isfinite(res["gain"][i]) and math.isfinite(res["power"][i]))]
            if bad or r.get("trigger_failed") or r.get("dead_ch1"):
                invalid += 1
                if invalid >= INVALID_RETRIES:
                    chs = " and ".join(f"CH{i + 1}" for i in (bad or [0]))
                    self.status.emit(f"Stopped: no valid capture at {fmt_v(vin)} rms input "
                                     f"(no signal / trigger failed on {chs}).")
                    return None, vin_used
                self._clamp(dev)                          # limits only, last valid gain
                vin = self._applied_pk / math.sqrt(2)
                continue
            g = max(res["gain"])
            self._gain = g
            p = max(res["power"])
            hist.append((pk, p))
            changed = self._clamp(dev, g)                 # adopts changed limits
            lim = max(c.max_power, 0.0)
            if p > lim * (1 + 1e-6):
                if not (math.isfinite(g) and g > 0) or lim <= 0:
                    break                                 # no safe lower drive exists
                new_pk = min(self._power_pk(hist, lim * 0.98),
                             self._applied_pk, c.gen_limit)
                if not math.isfinite(new_pk) or new_pk >= pk * (1 - 1e-9):
                    break                                 # lowering cannot help
                dev.set_amplitude(new_pk)
                self._applied_pk = new_pk
                self._clamps += 1
                self._lowered_for_limit = True
                vin = new_pk / math.sqrt(2)
                continue
            if changed or self._clamps != n0:
                vin = self._applied_pk / math.sqrt(2)
                continue
            return res, vin_used
        if res is not None and not all(math.isfinite(x) for x in res["power"] + res["gain"]):
            self.status.emit(f"Stopped: no valid capture at {fmt_v(vin_used)} rms input "
                             "(no signal / trigger failed).")             # AMP8-2
            return None, vin_used
        # bounded: never hand back a point above the power limit as a valid result
        if res is not None and max(res["power"]) > self.cfg.max_power * (1 + 1e-6):
            self.status.emit(f"Stopped: output {fmt_w(max(res['power']))} is above the "
                             f"limit of {fmt_w(max(self.cfg.max_power, 0.0))}.")
            return None, vin_used
        return res, vin_used

    @staticmethod
    def _power_pk(hist, target):
        """Drive (V pk) predicted to give `target` W at the last measured point, from the
        fresh gain and the slope of power against drive over the last two measurements.
        The drive is lowered by at most a factor 16 per step (review AMP7-3 follow-up)."""
        pk, p = hist[-1]
        new_pk = pk * math.sqrt(target / p)               # constant gain
        if len(hist) >= 2:
            pk0, p0 = hist[-2]
            if pk0 > 0 and p0 > 0 and abs(math.log(pk / pk0)) > 1e-6:
                k = math.log(p / p0) / math.log(pk / pk0)
                if k > 0.05:
                    new_pk = min(new_pk, pk * (target / p) ** (1.0 / k))
        return max(new_pk, pk / 16.0)

    def run(self):
        c = self.cfg
        dev = None
        try:
            self.status.emit("Opening instrument…")
            # the same resolution (and so sample rate) in both, or Simulate hid the
            # errors of the HS3 path (review AMP-1)
            if c.simulate:
                dev = bode_hs3.Simulated(fc=40e3, noise=0.3e-3, gain=c.sim_gain,
                                         resolution=c.resolution)
            else:
                dev = bode_hs3.HS3(c.resolution)
            stop = lambda: self._stop_now(dev)          # noqa: E731
            dev.should_stop = stop
            dev.set_generator_trigger(True)
            rng = [dev.set_range(0, 8), dev.set_range(1, 8)]

            # 1. small level: rise from 10 mV in steps of at most x4, with the power limit
            # checked before every increase. A large "First level" (up to 5 V rms) is then
            # never applied unchecked: 5 V rms x20 gave 578 W into 8 Ω (review SEQ4-6).
            # Limits lowered in the meantime are adopted before each step (review LIM6-6).
            self._adopt()
            target_vin = c.level_rms
            vin = min(target_vin, SAFE_FIRST_RMS, c.gen_limit / math.sqrt(2))
            requested_pk = vin * math.sqrt(2)
            if self._stop:
                # Stop pressed while the instrument was opening: never start the
                # generator (review AMP9-6, as FFT8-3)
                raise Aborted
            c.f_act = dev.start_generator(c.freq, requested_pk)
            self._applied_pk = requested_pk
            self.status.emit(f"Measuring at {fmt_v(vin)} rms input…")
            wait(0.3 if not c.simulate else 0.05, stop)
            self._clamp(dev)
            vin = self._applied_pk / math.sqrt(2)
            res, vin = self._measure(dev, c.f_act, vin, rng, "small signal")
            if res is None:
                return
            self._gain = max(res["gain"])
            while True:
                self._adopt()
                if self._too_much(res):
                    if max(res["power"]) <= c.max_power * 1.05:
                        self.step.emit(res)
                    return
                # lead off, volume at zero, standby: a noise gain of ~0.02 put the 1 W
                # stage at "needs 200 V pk" (a mere 'check'), and the sequence then ran
                # Bode at the generator limit. Stop before any raise, with the words the
                # sequence halts on (review AMP9-1, as power_tab.check_probe_gain)
                g = max(res["gain"])
                if not g >= MIN_GAIN:
                    self.step.emit(res)
                    self.status.emit(
                        f"Hardly any signal at the output (gain {g:.3g} at {fmt_v(vin)} rms "
                        "input): is the amplifier on (not on standby), warmed up, with the "
                        "volume up? Check the wiring.")
                    return
                if vin >= target_vin:
                    break
                nxt = min(target_vin, vin * 4)
                cap = c.gen_limit / math.sqrt(2)
                if nxt > cap:
                    nxt = cap
                if nxt <= vin * (1 + 1e-9):
                    self.step.emit(res)
                    self.status.emit(
                        f"Stopped: generator limit of {c.gen_limit:g} V pk reached at "
                        f"{fmt_v(vin)} rms input (First level {fmt_v(target_vin)} not "
                        "reached).")
                    return
                p_pred = (max(res["gain"]) * nxt) ** 2 / c.load
                if not math.isfinite(p_pred):             # never raise blind (AMP8-2)
                    self.status.emit("Stopped: no valid gain to predict the next level "
                                     "(no signal / trigger failed).")
                    return
                # _clamp cuts at exactly c.max_power: a level predicted above it was
                # raised, clamped, re-measured below the target and asked for again for
                # ever (review AMP7-1). Same limit here as in _clamp.
                if p_pred > c.max_power * (1 + 1e-9):
                    self.step.emit(res)
                    self.status.emit(
                        f"Stopped: output {fmt_w(p_pred)} at {fmt_v(nxt)} rms input would be "
                        f"above the limit of {fmt_w(c.max_power)}.")
                    return
                requested_pk = nxt * math.sqrt(2)
                vin = nxt
                dev.set_amplitude(requested_pk)
                self._applied_pk = requested_pk
                self.status.emit(f"Measuring at {fmt_v(vin)} rms input…")
                wait(0.3 if not c.simulate else 0.05, stop)
                self._clamp(dev)
                vin = self._applied_pk / math.sqrt(2)
                res, vin = self._measure(dev, c.f_act, vin, rng, "small signal")
                if res is None:
                    return
                self._gain = max(res["gain"])
            self.step.emit(res)
            # 2. at 1 W (the louder channel), if the limits allow it. Limits lowered in
            # the meantime are adopted before every step (review LIM6-6); a change of
            # Max. output power retargets the 1 W (or limit) point and the point measured
            # at the current target is emitted (review AMP7-2).
            if c.at_1w:
                g = max(res["gain"])
                if not (math.isfinite(g) and g > 0):
                    raise RuntimeError("No output signal: check the wiring.")
                self._adopt()
                target = min(1.0, c.max_power)
                vin1 = math.sqrt(target * c.load) / g
                if not math.isfinite(vin1) or vin1 * math.sqrt(2) > c.gen_limit:
                    self.status.emit(f"Not measured at {fmt_w(target)}: needs "
                                     f"{fmt_v(vin1 * math.sqrt(2))} pk from the generator, "
                                     f"above the limit of {c.gen_limit:g} V pk.")
                    return
                # raise the level in two steps (quarter, then target), so a channel that
                # behaves differently is caught before the full level. The target point
                # is accepted within TARGET_TOL (or LIMIT_TOL below the target when
                # _measure lowered it for the power limit, review AMP8-3); otherwise at
                # most MAX_RELEVELS corrections, each raise capped at RAISE_MAX, and a
                # compressing or clipping output stops the stage: recomputing the drive
                # from each fresh, falling gain drove a clipping amplifier up to the
                # generator limit, 1,170 measurements (review AMP8-1).
                g_small = g
                stage = 0                  # 0: quarter level next, 1: target level
                tried = False              # a point was measured for the target
                relevels = 0
                prev = None                # (vin, power) of the point before res
                lowered = False            # res was lowered by _measure for the limit
                while True:
                    self._adopt()
                    if self._too_much(res):
                        return
                    g = max(res["gain"])
                    p = max(res["power"])
                    if not (math.isfinite(g) and g > 0 and math.isfinite(p)):
                        raise RuntimeError("No output signal: check the wiring.")
                    target = min(1.0, c.max_power)
                    lim = max(c.max_power, 0.0)
                    if target <= 0:
                        return
                    k = None                        # local power-vs-drive exponent
                    dlog = 0.0                      # |ln| of the drive ratio behind k
                    if prev and prev[0] > 0 and prev[1] > 0:
                        dlog = abs(math.log(vin / prev[0]))
                        if dlog > 0.01:
                            k = math.log(p / prev[1]) / math.log(vin / prev[0])
                    # over a step of a few % the exponent is mostly gain noise: ±1 %
                    # jitter read as k < 1 stopped a linear amplifier with "compresses/
                    # clips" in ~20 % of runs (review AMP9-3)
                    k_wide = k is not None and dlog > K_MIN_STEP
                    # a point _measure lowered for the power limit is the target point
                    # when the gain rises with level (k > 2): driving to the target again
                    # only overshoots and is lowered again, for ever (AMP8-3). Not above
                    # the target's tolerance: with Max. 1.3 W a point lowered to 1.27 W
                    # was labelled "1 W" (review AMP9-2); it is re-levelled instead
                    rising = k is None or k > 2.04 or relevels > 0
                    if p <= lim * (1 + 1e-6) and (
                            (not lowered and abs(p / target - 1) <= TARGET_TOL)
                            or (lowered and rising
                                and target * (1 - LIMIT_TOL) <= p
                                <= target * (1 + TARGET_TOL))):
                        # at the (current) target: keep it as the target point, also when
                        # Max. output power changed meanwhile (AMP7-2)
                        self.step.emit(dict(res, label=fmt_w(target)))
                        break
                    vin1 = math.sqrt(target * c.load) / g
                    cap = c.gen_limit / math.sqrt(2)
                    if not math.isfinite(vin1):
                        raise RuntimeError("No output signal: check the wiring.")
                    if not tried:
                        if vin1 > cap:
                            self.status.emit(f"Not measured at {fmt_w(target)}: needs "
                                             f"{fmt_v(vin1 * math.sqrt(2))} pk from the "
                                             f"generator, above the limit of "
                                             f"{c.gen_limit:g} V pk.")
                            return
                        if stage == 0:
                            v = vin1 / 4
                            if v <= vin * (1 + 1e-9):   # already above the quarter level
                                stage = 1
                                continue
                        else:
                            # the first attempt at the target is not capped like a
                            # re-level: a gain still rising overshot Max. output power
                            # 1.3-1.4x (up to 2x) for one capture when the target is at
                            # or near it (Max. <= 1 W, review AMP9-5). Predict the power
                            # from the trend since the small-signal point (never below
                            # constant gain) and aim at most LIMIT_AIM x Max.; the
                            # re-levels then close in on the target from below
                            kp = min(k, 4.0) if (k_wide and k > 2.0) else 2.0
                            v = min(vin1, vin * (LIMIT_AIM * lim / p) ** (1.0 / kp))
                    else:
                        if p < target * (1 - TARGET_TOL) and (
                                g < g_small * (1 - COMPRESS_DROP)
                                or (k_wide and vin > prev[0] and k < 1.0)):
                            self.step.emit(dict(res, label=fmt_w(p)))
                            self.status.emit(f"Output compresses/clips at {fmt_w(p)}: no "
                                             f"{fmt_w(target)} point (gain "
                                             f"{20 * math.log10(g / g_small):+.1f} dB from "
                                             "small signal).")
                            return
                        if relevels >= MAX_RELEVELS:
                            self.step.emit(dict(res, label=fmt_w(p)))
                            self.status.emit(f"Not measured at {fmt_w(target)}: not "
                                             f"reached after {MAX_RELEVELS} corrections "
                                             f"(last point {fmt_w(p)}).")
                            return
                        relevels += 1
                        kk = k if (k is not None and 1.0 <= k <= 4.0) else 2.0
                        v = vin * (target / p) ** (1.0 / kk)
                        v = max(min(v, vin * RAISE_MAX), vin / 16.0)
                        if not math.isfinite(v):
                            raise RuntimeError("No output signal: check the wiring.")
                        if v > cap:
                            v = cap
                            if v <= vin * (1 + 1e-9):
                                self.step.emit(dict(res, label=fmt_w(p)))
                                self.status.emit(f"Not measured at {fmt_w(target)}: "
                                                 f"generator limit of {c.gen_limit:g} V pk "
                                                 f"reached at {fmt_w(p)}.")
                                return
                    requested_pk = v * math.sqrt(2)
                    dev.set_amplitude(requested_pk)
                    self._applied_pk = requested_pk
                    self.status.emit(f"Measuring at {fmt_v(v)} rms input…")
                    wait(0.3 if not c.simulate else 0.05, stop)
                    self._clamp(dev)
                    v = self._applied_pk / math.sqrt(2)
                    prev = (vin, p)
                    res, vin = self._measure(dev, c.f_act, v, rng,
                                             "¼ level" if stage == 0 else fmt_w(target))
                    if res is None:
                        return
                    lowered = self._lowered_for_limit
                    self._gain = max(res["gain"])
                    if stage == 0:
                        stage = 1
                    else:
                        tried = True
            self._adopt()
            if self._too_much(res):
                return
            self.status.emit("Done")
        except Aborted:
            self.status.emit("Stopped")
        except Exception as e:
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                dev.close()

    def _args(self, vin_rms):
        return SimpleNamespace(mode="stereo", amplitude=vin_rms * math.sqrt(2),
                               mains=self.cfg.mains, record_length=10000, periods=20)

    def _result(self, r, vin, label):
        c = self.cfg
        gains = [10 ** (r["gain_db"] / 20), 10 ** (r["gain2_db"] / 20)]
        phases = [r["phase_deg"], r["phase2_deg"]]
        vout = [g * vin for g in gains]
        return dict(label=label, vin=vin, gain=gains, gain_db=[r["gain_db"], r["gain2_db"]],
                    phase=phases, vout=vout, power=[v * v / c.load for v in vout],
                    clip=[r["clip_ch1"], r["clip_ch2"]], freq=r["freq_hz"], load=c.load)

    def _too_much(self, res):
        self._adopt()
        c = self.cfg
        if max(res["power"]) > c.max_power * 1.05:
            self.status.emit(f"Stopped: output {fmt_w(max(res['power']))} is above the "
                             f"limit of {fmt_w(c.max_power)}.")
            return True
        if any(res["clip"]):
            self.status.emit("Stopped: an input clipped (output above ±80 V?).")
            return True
        return False


# --------------------------------------------------------------------------- #
# Tab
# --------------------------------------------------------------------------- #
class AmpTab(QWidget):
    """Amplifier setup shared by all tabs, and the gain test."""
    changed = Signal()

    def __init__(self, busy=None):
        super().__init__()
        self.busy = busy
        self.worker = None
        self._old_worker = None           # the previous run's worker (review AMP9-7)
        self._holding = False
        self.results = []

        # ---- amplifier ----
        self.load = QComboBox()
        self.load.setEditable(True)
        self.load.addItems(["4", "8", "16"])
        self.load.setCurrentText("8")
        self._load_text = "8"             # the Load text in use (review FFT9-1)
        self._load_typing = False         # Load text typed, not yet confirmed
        self.load.setToolTip("Load resistor on each output (Ω): the speaker impedance the\n"
                             "output transformer tap is meant for. Never run a tube amplifier\n"
                             "without a load.")
        self.rated = QDoubleSpinBox()
        self.rated.setRange(0.1, 2000)
        self.rated.setDecimals(1)
        self.rated.setValue(10.0)
        self.rated.setSuffix(" W")
        self.rated.setToolTip("Rated output power per channel.")
        self.mains = QComboBox()
        self.mains.addItems(["50 Hz", "60 Hz"])
        self.mains.setToolTip("Mains frequency: hum lines, hum rejection in the Bode sweep,\n"
                              "and the test-tone tip of the FFT tab use it.")
        amp_form = QFormLayout()
        amp_form.addRow("Load", self.load)
        amp_form.addRow("Rated power", self.rated)
        amp_form.addRow("Mains", self.mains)
        amp_box = QGroupBox("Amplifier")
        amp_box.setLayout(amp_form)

        # ---- probes and units ----
        self.probe = []
        for ch in (1, 2):
            k = QDoubleSpinBox()
            k.setRange(0.01, 1000)
            k.setDecimals(3)
            k.setValue(1.0)
            k.setPrefix("× ")
            k.setToolTip(
                f"Probe or divider on CH{ch}: 10 for a 10:1 probe or a 10:1 resistive divider\n"
                "(enter its measured ratio, e.g. 10.04). Every tab's readings, ranges and\n"
                "trigger levels are then in volts at the probe tip. 1 = straight cable.\n"
                "Bias & balance has its own probe setting. Simulations ignore it.")
            self.probe.append(k)
        self.level_unit = QComboBox()
        self.level_unit.addItems(levels.UNITS)
        self.level_unit.setToolTip(
            "How output-level fields (Output power, Test power, …) show their value: power into\n"
            "the load, or the voltage across it. Any field takes any unit typed with it\n"
            "(“2 W”, “4 V”, “12 dBu”); results stay in W.")
        pu_form = QFormLayout()
        pu_form.addRow("CH1 probe / divider", self.probe[0])
        pu_form.addRow("CH2 probe / divider", self.probe[1])
        pu_form.addRow("Show levels as", self.level_unit)
        pu_box = QGroupBox("Probes and units")
        pu_box.setLayout(pu_form)

        # ---- limits ----
        self.gen_limit = QDoubleSpinBox()
        self.gen_limit.setRange(0.01, GEN_MAX_VPK)
        self.gen_limit.setDecimals(2)
        self.gen_limit.setValue(GEN_MAX_VPK)
        self.gen_limit.setSuffix(" V pk")
        self.gen_limit.setToolTip(
            "Largest generator amplitude any tab may set. The generator can give ±12 V,\n"
            "while a power amplifier reaches full power with 0.5 … 2 V rms: set this a little\n"
            "above the input needed for the rated power (see the gain test).")
        self.max_power = QDoubleSpinBox()
        self.max_power.setRange(0.01, 5000)
        self.max_power.setDecimals(2)
        self.max_power.setValue(15.0)
        self.max_power.setSuffix(" W")
        self.max_power.setToolTip("The gain test stops above this output power per channel;\n"
                                  "the FFT and Distortion tabs warn above it.")
        self.max_thd = QDoubleSpinBox()
        self.max_thd.setRange(0.01, 100)
        self.max_thd.setDecimals(2)
        self.max_thd.setValue(10.0)
        self.max_thd.setSuffix(" %")
        self.max_thd.setToolTip("Level sweeps (THD vs power) stop when THD exceeds this;\n"
                                "the FFT tab warns above it.")
        self.ramp = QDoubleSpinBox()
        self.ramp.setRange(0.0, 3.0)
        self.ramp.setDecimals(2)
        self.ramp.setSingleStep(0.1)
        self.ramp.setValue(0.3)
        self.ramp.setSuffix(" s")
        self.ramp.setToolTip("When the generator is switched off (Stop, end of a measurement,\n"
                             "closing), its amplitude is first lowered to 1 % over this time,\n"
                             "so the sine stops without a click. 0 = off at once.\n"
                             "Note: the output relay of the HS3 still makes a short step of up\n"
                             "to 1.6 V when the output is switched off; turn the volume down\n"
                             "first if that matters.")
        lim_form = QFormLayout()
        lim_form.addRow("Generator limit", self.gen_limit)
        lim_form.addRow("Max. output power", self.max_power)
        lim_form.addRow("Max. THD", self.max_thd)
        lim_form.addRow("Generator ramp-down", self.ramp)
        lim_box = QGroupBox("Limits and safety")
        lim_box.setLayout(lim_form)

        self.summary = QLabel()
        self.summary.setWordWrap(True)

        # ---- gain test ----
        self.freq = QLineEdit("1k")
        self.freq.setToolTip("Test frequency (Hz). 1 kHz is the usual reference.")
        self.level = QDoubleSpinBox()
        self.level.setRange(0.001, 5.0)
        self.level.setDecimals(3)
        self.level.setValue(0.010)
        self.level.setSuffix(" V rms")
        self.level.setToolTip("Generator level for the first, small-signal step. 10 mV is safe\n"
                              "for any power amplifier (×100 gives 1 V = 0.125 W into 8 Ω).\n"
                              "A higher level is reached in steps of at most ×4, with the\n"
                              "output power checked before every rise.")
        self.at_1w = QCheckBox("Then measure at 1 W")
        self.at_1w.setChecked(True)
        self.at_1w.setToolTip("Raise the level (in two steps) until the louder channel gives\n"
                              "1 W into the load, and measure again: tube amplifiers often have\n"
                              "less gain at higher level. Skipped if the power or generator limit\n"
                              "does not allow it.")
        self.simulate = QCheckBox("Simulate (no hardware)")
        self.measure_btn = QPushButton("Measure gain")
        theme.set_role(self.measure_btn, "start")
        self.stop_btn = QPushButton("Stop")
        theme.set_role(self.stop_btn, "stop")
        self.stop_btn.setEnabled(False)
        self.measure_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        g_form = QFormLayout()
        g_form.addRow("Frequency", self.freq)
        g_form.addRow("First level", self.level)
        g_form.addRow(self.at_1w)
        g_form.addRow(self.simulate)
        btns = QHBoxLayout()
        btns.addWidget(self.measure_btn)
        btns.addWidget(self.stop_btn)
        g_form.addRow(btns)
        g_box = QGroupBox("Gain test")
        g_box.setLayout(g_form)

        wiring = QLabel(
            "<b>Wiring for the gain test</b>"
            "<pre style='font-family: Consolas, monospace;'>"
            " AWG out ──┬──► left input      left output  (on its load) ──► CH1\n"
            "           └──► right input     right output (on its load) ──► CH2</pre>"
            "Volume control fully up (or at the position you want to measure).")
        wiring.setTextFormat(Qt.RichText)
        wiring.setWordWrap(True)

        self.status = QLabel("Ready")
        self.status.setWordWrap(True)

        # ---- device under test: in every CSV export and the test report ----
        self.dut = QLineEdit()
        self.dut.setPlaceholderText("e.g. EL84 push-pull, serial 1234")
        self.dut.setToolTip("Name of the amplifier being tested. Written at the top of every\n"
                            "CSV export and in the test report.")
        self.notes = QLineEdit()
        self.notes.setPlaceholderText("e.g. new filter caps, bias 32 mA")
        self.notes.setToolTip("Notes on this test (what was changed, conditions). Written at the\n"
                              "top of every CSV export and in the test report.")
        dut_form = QFormLayout()
        dut_form.addRow("Device", self.dut)
        dut_form.addRow("Notes", self.notes)
        self.dut.textChanged.connect(lambda *_: self.changed.emit())
        dut_box = QGroupBox("Device under test")
        dut_box.setLayout(dut_form)

        left = QVBoxLayout()
        for w in (dut_box, amp_box, pu_box, lim_box, self.summary, g_box):
            left.addWidget(w)
        left.addWidget(self.status)
        left.addStretch()
        inner = QWidget()
        inner.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(320)

        # ---- results ----
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["", "CH1", "CH2"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        # the results and the notes under them are what is read off: larger than the rest
        big = QFont(self.table.font())
        big.setPointSizeF(big.pointSizeF() * REPORT_FONT_SCALE)
        for w in (self.table, self.note):
            w.setFont(big)
        # the header: under the theme's application style sheet it neither inherits the
        # table's font nor keeps one set on it, so its size comes from a style sheet
        self.table.setStyleSheet(f"QHeaderView {{ font-size: {big.pointSizeF():.2f}pt; }}")
        right = QVBoxLayout()
        right.addWidget(wiring)
        right.addWidget(self.table, 1)
        right.addWidget(self.note)
        layout = QHBoxLayout(self)
        layout.addWidget(scroll)
        layout.addLayout(right, 1)

        # the limits reach every tab (and running measurements) as they change: typing "20"
        # over 15 W sent 2 W, which clamped other tabs' values for good and ended running
        # ramps. A typed number takes effect on Enter or leaving the field; the arrows and
        # setValue() still act at once (review FFT9-1, as AMP8-5)
        for w in (self.gen_limit, self.max_power, self.max_thd):
            w.setKeyboardTracking(False)
        for w in (self.rated, self.gen_limit, self.max_power, self.max_thd, self.ramp, *self.probe):
            w.valueChanged.connect(self._changed)
        self.level_unit.currentIndexChanged.connect(self._changed)
        # Load likewise: typed text (and the completer's inline completion of it, "1" ->
        # "16") on Enter, leaving the field or a choice from the list; a value set from code
        # (setCurrentText, settings load) at once (review FFT9-1)
        le = self.load.lineEdit()
        le.textEdited.connect(self._load_edited)
        le.editingFinished.connect(self._load_commit)
        self.load.activated.connect(self._load_commit)
        self.load.currentTextChanged.connect(self._load_text_changed)
        self.mains.currentIndexChanged.connect(self._changed)
        self._changed()

    # ------------------------------------------------------------------ setup getters
    def load_ohm(self):
        # the confirmed text, not a half-typed one (review FFT9-1)
        r = parse_load(self._load_text)
        return r if r is not None else 8.0

    def _load_edited(self, *_):
        """The user typed in the Load box (textEdited comes before currentTextChanged)."""
        self._load_typing = True

    def _load_text_changed(self, *_):
        if not self._load_typing:          # set from code: apply at once
            self._load_commit()

    def _load_commit(self, *_):
        """Load confirmed (Enter, focus out, chosen from the list) or set from code."""
        self._load_typing = False
        if self.load.currentText() != self._load_text:
            self._load_text = self.load.currentText()
            self._changed()

    def rated_w(self):
        return self.rated.value()

    def mains_hz(self):
        return 50.0 if self.mains.currentIndex() == 0 else 60.0

    def gen_limit_vpk(self):
        return self.gen_limit.value()

    def max_power_w(self):
        return self.max_power.value()

    def max_thd_pct(self):
        return self.max_thd.value()

    def dut_name(self):
        return self.dut.text().strip()

    def dut_notes(self):
        return self.notes.text().strip()

    def power(self, vrms):
        """Power of `vrms` into the load."""
        return vrms * vrms / self.load_ohm()

    def power_text(self, vrms):
        return f"{fmt_w(self.power(vrms))} into {self.load_ohm():g} Ω"

    def probe_factors(self):
        return tuple(k.value() for k in self.probe)

    def _changed(self, *_):
        hs3_common.RAMP_SECONDS = self.ramp.value()
        hs3_common.set_probe_factors(*self.probe_factors())
        levels.configure(self.load_ohm(), self.level_unit.currentText())
        w = self.worker
        if w is not None and hasattr(w, "set_limits"):
            # a limit lowered during the gain test reaches the running worker at once
            # (review LIM6-6): the fields stay editable for a runaway test
            w.set_limits(self.gen_limit_vpk(), self.max_power_w())
        r = self.load_ohm()
        v1, vr = math.sqrt(r), math.sqrt(self.rated_w() * r)
        bad = parse_load(self._load_text) is None
        top = 80 * min(self.probe_factors())            # largest range, V at the tip
        self.load.setStyleSheet("QComboBox { color: #d62728; }" if bad else "")
        self.summary.setText(
            (f"⚠ Load “{self._load_text}” is not a resistance: 8 Ω is used. "
             if bad else "") +
            f"Into {r:g} Ω: 1 W = {v1:.3g} V rms ({v1 * math.sqrt(2):.3g} V pk); "
            f"rated {self.rated_w():g} W = {vr:.3g} V rms ({vr * math.sqrt(2):.3g} V pk). "
            + (f"The HS3's ±{top:g} V range covers it." if vr * math.sqrt(2) * 1.15 <= top else
               f"⚠ More than the HS3's ±{top:g} V range: use a resistive divider (probe "
               "factor above) for full power.")
            + ("" if self.probe_factors() == (1.0, 1.0) else
               f" Probes: CH1 × {self.probe[0].value():g}, CH2 × {self.probe[1].value():g}."))
        self.changed.emit()

    # ------------------------------------------------------------------ gain test
    def is_running(self):
        return self.worker is not None and self.worker.isRunning()

    def start(self):
        if self.is_running():
            return
        try:
            freq = parse_freq(self.freq.text())
            if not F_MIN <= freq <= F_MAX:
                raise ValueError("Frequency: 10 Hz … 100 kHz.")
            # at least 20 samples per period at this resolution, never near Nyquist
            # (review AMP-1)
            res = gain_resolution(freq)
            if freq > hs3_common.HS3_FS_MAX[res] / 20:
                raise ValueError(f"Frequency: at most {fmt_freq(hs3_common.HS3_FS_MAX[res] / 20)} "
                                 f"at {res} bit.")
        except ValueError as e:
            QMessageBox.warning(self, "Invalid settings", str(e))
            return
        level_pk = self.level.value() * math.sqrt(2)
        if level_pk > self.gen_limit_vpk():
            QMessageBox.warning(self, "Invalid settings",
                                f"First level {level_pk:.3g} V pk is above the generator "
                                f"limit ({self.gen_limit_vpk():g} V pk).")
            return
        cfg = SimpleNamespace(freq=freq, level_rms=self.level.value(), at_1w=self.at_1w.isChecked(),
                              load=self.load_ohm(), max_power=self.max_power_w(),
                              gen_limit=self.gen_limit_vpk(), mains=self.mains_hz(),
                              simulate=self.simulate.isChecked(), sim_gain=20.0, f_act=freq,
                              resolution=res)
        # a previous run whose `finished` is still queued (dropped as stale, below): its
        # worker is done, so its hold on the HS3 ends here (review AMP9-7)
        self._release()
        if not cfg.simulate and self.busy is not None:
            if not self.busy.try_acquire(OWNER):
                msg = f"The HS3 is in use by the {self.busy.owner}. Stop it there first."
                self.status.setText(msg)
                QMessageBox.warning(self, "Instrument busy", msg)
                return
            self._holding = True
        self.results = []
        self.table.setRowCount(0)
        self.note.setText("")
        # keep the previous worker alive: its signals still queued then carry it as sender()
        # and are dropped (review AMP9-7, as BOD8-3)
        self._old_worker = self.worker
        self.worker = GainWorker(cfg)
        self.worker.step.connect(self._on_step)
        self.worker.status.connect(self._on_status)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        self._set_running(True)
        self.worker.start()

    def stop(self):
        if self.is_running():
            self.worker.stop()
            self.status.setText("Stopping…")

    request_stop = stop

    def shutdown(self):
        if self.is_running():
            self.worker.stop()
            if not self.worker.wait(10000):
                return
        self._release()

    def _release(self):
        if self._holding and self.busy is not None:
            self.busy.release(OWNER)
        self._holding = False

    def _set_running(self, running):
        self.measure_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        for w in (self.freq, self.level, self.at_1w, self.simulate, self.load, self.mains):
            w.setEnabled(not running)

    def _stale_sender(self):
        """A signal from a worker that is no longer self.worker: the previous run's
        `finished`, still queued when Start made a new worker, released the new run's HS3
        guard and enabled its controls (review AMP9-7, the BOD8-3 pattern). A direct call
        (no sender) counts."""
        w = self.sender()
        return w is not None and w is not self.worker

    def _on_status(self, text):
        if not self._stale_sender():
            self.status.setText(text)

    def _on_failed(self, msg):
        if self._stale_sender():
            return
        self.status.setText(f"Error: {msg}")
        QMessageBox.critical(self, "Gain test failed", msg)

    def _on_finished(self):
        if self._stale_sender():
            return
        self._release()
        self._set_running(False)
        if self.status.text() == "Stopping…":
            self.status.setText("Stopped")

    def _on_step(self, res):
        if self._stale_sender():
            return
        self.results.append(res)
        self._fill_table()

    def _fill_table(self):
        rows = []
        load = self.results[0]["load"]
        for res in self.results:
            rows.append((f"Input ({res['label']})", [fmt_v(res["vin"]) + " rms"] * 2))
            rows.append(("  Output", [f"{fmt_v(v)} rms = {fmt_w(p)}" + (" ⚠ clipped" if c else "")
                                      for v, p, c in zip(res["vout"], res["power"], res["clip"])]))
            rows.append(("  Gain", [f"{gd:.2f} dB (×{g:.3g})"
                                    for gd, g in zip(res["gain_db"], res["gain"])]))
            rows.append(("  Phase / polarity", [f"{ph:+.1f}° · {polarity(ph)}"
                                                for ph in res["phase"]]))
        last = self.results[-1]
        rows.append(("Channel balance (CH2 − CH1)",
                     [f"{last['gain_db'][1] - last['gain_db'][0]:+.2f} dB", ""]))
        rated = self.rated_w()
        for p, extra in ((1.0, ""), (rated, " (extrapolated)" if rated > 1 else "")):
            vin = [math.sqrt(p * load) / g if g > 0 else float("nan") for g in last["gain"]]
            rows.append((f"Input for {p:g} W{extra}", [f"{fmt_v(v)} rms ({fmt_v(v * math.sqrt(2))} pk)"
                                                     for v in vin]))
        if len(self.results) > 1:
            d = [b - a for a, b in zip(self.results[0]["gain_db"], last["gain_db"])]
            rows.append(("Gain change small → 1 W", [f"{x:+.2f} dB" for x in d]))
        self.table.setRowCount(len(rows))
        for i, (name, vals) in enumerate(rows):
            it = QTableWidgetItem(name)
            if not name.startswith("  "):
                f = QFont(self.table.font())    # the table's larger size, bold
                f.setBold(True)
                it.setFont(f)
            self.table.setItem(i, 0, it)
            for j, v in enumerate(vals):
                cell = QTableWidgetItem(v)
                cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if "inverted" in v or "⚠" in v:
                    cell.setForeground(QColor("#d62728"))
                self.table.setItem(i, j + 1, cell)
        self.table.resizeRowsToContents()       # rows fit the larger font
        pol = [polarity(p) for p in last["phase"]]
        notes = [f"At {fmt_freq(last['freq'])} into {load:g} Ω. Gain is the output over the "
                 "generator's set level (±0.1 dB); phase is against the generator."]
        if pol[0] != pol[1]:
            notes.append("⚠ The channels have opposite polarity: check the output transformer "
                         "or speaker wiring of one channel.")
        elif pol[0] == "inverted":
            notes.append("Both channels invert (normal for some designs; the speaker wiring "
                         "can compensate).")
        if abs(last["gain_db"][1] - last["gain_db"][0]) > 1.0:
            notes.append("⚠ The channels differ by more than 1 dB: check the tubes, the "
                         "feedback network and the volume/balance control.")
        # a non-finite (failed-capture) gain must not crash the table (review AMP8-2)
        need = max((math.sqrt(rated * load) / g for g in last["gain"]
                    if math.isfinite(g) and g > 0), default=float("nan")) * math.sqrt(2)
        if not math.isfinite(need):
            notes.append("⚠ No valid gain at the last level: no signal or the trigger "
                         "failed.")
        elif need > self.gen_limit_vpk():
            notes.append(f"The rated power needs {need:.3g} V pk from the generator: above the "
                         f"generator limit ({self.gen_limit_vpk():g} V pk).")
        else:
            notes.append(f"Tip: a generator limit of about {need * 1.2:.2g} V pk allows up to the "
                         "rated power with a little margin.")
        self.note.setText("\n".join(notes))
