"""Small helpers for reading and writing frequencies, times and sample rates
with SI prefixes. Shared by the Bode and oscilloscope tabs."""

import math
import re

_SI = {"": 1, "k": 1e3, "K": 1e3, "m": 1e-3, "M": 1e6, "meg": 1e6}


# "20,000" / "1,000 Hz": a comma followed by groups of exactly three digits reads as a
# thousands separator to many people, but as a decimal comma here (-> 20 / 1). Refused
# rather than guessed (review SH8-2). A leading 0 ("0,500 s") can't be grouping.
_GROUPED = re.compile(r"\s*[-+]?[1-9]\d{0,2}(?:,\d{3})+(?![\d.,])")


def _decimal(text, k_hint=False):
    """A decimal comma is accepted as in the level fields and the CSV files ("1,5k").
    `k_hint`: also suggest the 'k' form when refusing (frequencies without a prefix)."""
    m = _GROUPED.match(text)
    if m:
        num = m.group(0).strip()
        whole = num.replace(",", "")
        rest = text[m.end():]
        sep = " " if rest[:1].isspace() else ""
        rest = sep + rest.strip()
        if k_hint and not re.match(r"\s*(meg|[kKmM])", rest):
            hint = f"{whole}{rest} or {float(whole) / 1e3:g}k"          # "20000 or 20k"
        else:                       # both readings: "1500k or 1.5k", "1000 ms or 1 ms"
            hint = f"{whole}{rest} or {float(num.replace(',', '.')):g}{rest}"
        raise ValueError(f"\u201c{text.strip()}\u201d is ambiguous: write {hint}.")
    return text.replace(",", ".")


def parse_freq(text):
    """'10', '1k', '1.5 kHz', '1,5k', '2M', '2e6', '250 Hz' -> float Hz."""
    m = re.fullmatch(r"\s*([0-9.]+(?:[eE][-+]?\d+)?)\s*(meg|[kKmM]?)\s*(?:[hH][zZ])?\s*",
                     _decimal(text, k_hint=True))
    if not m:
        raise ValueError(f"Can't read frequency '{text}'. Use e.g. 10, 1k, 2.5M or 1e6.")
    v = float(m.group(1)) * _SI[m.group(2)]
    if not math.isfinite(v):                     # e.g. 1e999 -> not a frequency
        raise ValueError(f"Can't read frequency '{text}': not a finite number.")
    return v


def fmt_freq(f):
    for div, unit in ((1e6, "MHz"), (1e3, "kHz")):
        if f >= div * 0.999999:
            return f"{f / div:.4g} {unit}"
    return f"{f:.4g} Hz"


_T_PREFIX = {"": 1, "m": 1e-3, "u": 1e-6, "µ": 1e-6, "μ": 1e-6, "n": 1e-9}


def parse_time(text):
    """'1m', '200u', '10 ms', '2.5 µs', '0,5 s', '1e-3', '0.5 s' -> float seconds.
    A bare number is seconds."""
    m = re.fullmatch(r"\s*([0-9.]+(?:[eE][-+]?\d+)?)\s*([muµμn]?)\s*(?:s|sec)?\s*",
                     _decimal(text))
    if not m:
        raise ValueError(f"Can't read time '{text}'. Use e.g. 1m, 200u, 10 ms or 0.5 s.")
    v = float(m.group(1)) * _T_PREFIX[m.group(2)]
    if not math.isfinite(v):                     # e.g. 1e999 -> not a time
        raise ValueError(f"Can't read time '{text}': not a finite number.")
    return v


def fmt_time(t):
    for div, unit in ((1, "s"), (1e-3, "ms"), (1e-6, "µs")):
        if abs(t) >= div * 0.999999:
            return f"{t / div:.4g} {unit}"
    return f"{t / 1e-9:.4g} ns"


def fmt_rate(fs):
    for div, unit in ((1e6, "MSa/s"), (1e3, "kSa/s")):
        if fs >= div * 0.999999:
            return f"{fs / div:.4g} {unit}"
    return f"{fs:.4g} Sa/s"
