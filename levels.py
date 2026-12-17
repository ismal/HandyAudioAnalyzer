"""
Output levels (F0): a power into the load, shown and typed as W, V rms, dBV or dBu.

PowerSpin is a QDoubleSpinBox whose value() stays the power in W (so every tab, the
settings files and the sequence keep working in W); only its text changes. Any field takes
any unit typed with it ("4 V", "12 dBu", "500 mW"); a bare number is in the unit shown. The
load and the unit shown come from the Amplifier tab (configure()).
"""

import math
import re
import weakref

import shiboken6
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import QDoubleSpinBox

UNITS = ("W", "V rms", "dBV", "dBu")
DBU_REF = math.sqrt(0.6)              # 0 dBu = 0.7746 V rms (1 mW into 600 Ω)

_state = {"load": 8.0, "unit": "W"}
_boxes = weakref.WeakSet()

_NUM = r"[-+−]?\d+(?:[.,]\d*)?(?:[eE][-+−]?\d+)?|[-+−]?[.,]\d+(?:[eE][-+−]?\d+)?"
_RE = re.compile(rf"^\s*({_NUM})\s*([a-zA-Zµμ]*(?:\s*rms)?)\s*$", re.IGNORECASE)
# a number still being typed: a lone sign / separator, a decimal mantissa, or a trailing
# "e"/"E" and exponent sign ("4.5e", "4,5e-"), which validate() accepts while typing
_HALF_RE = re.compile(r"[-+−]?(?:[.,]?|(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][-+−]?)?)")
_SUFFIX = {"w": ("W", 1.0), "mw": ("W", 1e-3), "kw": ("W", 1e3),
           "v": ("V", 1.0), "vrms": ("V", 1.0), "mv": ("V", 1e-3), "mvrms": ("V", 1e-3),
           "dbv": ("dBV", 1.0), "dbu": ("dBu", 1.0)}


def vrms_of(p, load):
    return math.sqrt(max(p, 0.0) * load)


def power_of(vrms, load):
    return vrms * vrms / load


def to_unit(p, unit, load):
    """Power p (W) as a number in `unit`."""
    if unit == "W":
        return p
    v = vrms_of(p, load)
    if unit == "V rms":
        return v
    ref = 1.0 if unit == "dBV" else DBU_REF
    return 20 * math.log10(v / ref) if v > 0 else -math.inf


def from_unit(x, unit, load):
    """A number in `unit` as a power (W)."""
    if unit == "W":
        return x
    if unit == "V rms":
        return power_of(x, load)
    ref = 1.0 if unit == "dBV" else DBU_REF
    try:
        v = ref * 10 ** (x / 20)
    except OverflowError:                    # e.g. 7000 dBV: far above any power
        return math.inf
    return power_of(v, load)


def format_level(p, unit, load):
    if unit == "W":
        return f"{p:.4g} W"
    x = to_unit(p, unit, load)
    if unit == "V rms":
        return f"{x:.4g} V"
    return "–∞ " + unit if not math.isfinite(x) else f"{x:+.2f} {unit}"


def parse_level(text, unit, load):
    """Text as typed -> W. Raises ValueError for anything else."""
    m = _RE.match(text.replace(" ", " "))
    if not m:
        raise ValueError(f"“{text}” is not a level")
    x = float(m.group(1).replace("−", "-").replace(",", "."))
    suf = re.sub(r"\s+", "", m.group(2)).lower().replace("μ", "µ")
    if suf and suf not in _SUFFIX:
        raise ValueError(f"unknown unit “{m.group(2)}”")
    kind, scale = _SUFFIX[suf] if suf else ({"V rms": "V"}.get(unit, unit), 1.0)
    if kind == "V" and x < 0:
        raise ValueError(f"“{text}”: a voltage can't be negative")     # -6 V is not 4.5 W
    if not suf:
        return from_unit(x, unit, load)
    x *= scale
    if kind == "W":
        return x
    if kind == "V":
        return power_of(x, load)
    return from_unit(x, kind, load)          # dBV / dBu


def _partial_unit(text):
    """True for a number followed by the start of a known unit ("12 d", "4 Vr"), which may
    still become valid; a complete number with an unknown unit ("4 A") may not."""
    m = re.match(rf"^\s*({_NUM})\s*([a-zA-Zµμ ]*)$", text)
    if not m:
        return False
    suffix = re.sub(r"\s+", "", m.group(2)).lower().replace("μ", "µ")
    if not suffix:
        return True                              # the number itself is still being typed
    names = list(_SUFFIX) + ["rms"]
    return any(n.startswith(suffix) and len(n) > len(suffix) for n in names)


def configure(load=None, unit=None):
    """Amplifier tab: load (Ω) and the unit levels are shown in; refreshes every field."""
    if load is not None and load > 0:
        _state["load"] = float(load)
    if unit in UNITS:
        _state["unit"] = unit
    for b in list(_boxes):
        if shiboken6.isValid(b):
            b.refresh()
        else:                      # its widget is gone (a closed window), the wrapper not yet
            _boxes.discard(b)


def unit():
    return _state["unit"]


def load():
    return _state["load"]


class PowerSpin(QDoubleSpinBox):
    """A power (W) field shown in the Amplifier tab's unit. setDecimals / setSuffix are
    ignored (the text carries its own unit and precision)."""

    HINT = "Type W, V (rms), dBV or dBu, e.g. 2 W, 4 V, 12 dBu; Amplifier tab sets the unit shown."

    def __init__(self, parent=None):
        super().__init__(parent)
        super().setDecimals(6)
        self.setKeyboardTracking(False)
        _boxes.add(self)

    def setDecimals(self, _n):
        pass

    def setSuffix(self, _s):
        pass

    def setToolTip(self, text):
        super().setToolTip(f"{text}\n{self.HINT}" if text else self.HINT)

    def textFromValue(self, v):
        return format_level(v, _state["unit"], _state["load"])

    def valueFromText(self, text):
        # the shown (rounded) text of the value is that value: re-reading "+9.03 dBV" after a
        # unit change or a focus pass must not move 1 W to 0.9998 W
        if text.strip() == self.textFromValue(self.value()):
            return self.value()
        try:
            p = parse_level(text, _state["unit"], _state["load"])
        except (ValueError, OverflowError):
            return self.value()
        return p if math.isfinite(p) else self.value()

    def validate(self, text, pos):
        t = text.strip()
        try:
            p = parse_level(t, _state["unit"], _state["load"])
        except (ValueError, OverflowError):
            # only half-typed input may still become valid: a sign, a trailing "." / "e" /
            # exponent sign, or a unit being typed ("12 d", "4 Vr"); a complete number
            # ("5", "-6") parses above and is taken in the unit shown
            half = not t or _HALF_RE.fullmatch(t) is not None or _partial_unit(t)
            return (QValidator.Intermediate if half else QValidator.Invalid), text, pos
        lo, hi = self.minimum(), self.maximum()
        # the field shows values rounded to its display precision (.4g for W / V rms,
        # 0.01 dB for dBV / dBu), so a typed endpoint can parse slightly past the bound:
        # accept the shown endpoint text itself and a small relative tolerance around the
        # bounds (half a display step), while clearly out-of-range values stay Intermediate
        if t in (self.textFromValue(lo), self.textFromValue(hi)):
            ok = True
        else:
            tol = 1e-3
            ok = (math.isfinite(p)
                  and lo - abs(lo) * tol <= p <= hi + abs(hi) * tol)
        return (QValidator.Acceptable if ok else QValidator.Intermediate), text, pos

    def fixup(self, text):
        return self.textFromValue(self.value())

    def stepBy(self, steps):
        """W and V: 1/10 of the value's decade per step (1 -> 1.1, 0.05 -> 0.051), so one
        wheel notch never jumps 0.01 W to 1.01 W (the old fixed 1 W step); dB: 0.5 dB."""
        u, r = _state["unit"], _state["load"]
        x = to_unit(self.value(), u, r)
        if u in ("dBV", "dBu"):
            x = (x if math.isfinite(x) else -60.0) + 0.5 * steps
        else:
            x = max(x, 1e-6)
            step = 10 ** math.floor(math.log10(x) + 1e-9) / 10
            x = max(x + step * steps, 0.0)
        self.setValue(from_unit(x, u, r))
        self.selectAll()

    def refresh(self):
        le = self.lineEdit()
        if le is not None and not self.hasFocus():
            le.setText(self.textFromValue(self.value()))
        self.updateGeometry()


__all__ = ["UNITS", "PowerSpin", "configure", "format_level", "parse_level", "to_unit",
           "from_unit", "unit", "load"]
