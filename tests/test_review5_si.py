"""Fifth review (2026-12), finding SI5-1: parse_freq/parse_time rejected a decimal comma
("1,5k") while the level fields, the CSV readers and the spin boxes accept one."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                     # noqa: E402

from si_units import parse_freq, parse_time                       # noqa: E402


@pytest.mark.parametrize("text, hz", [
    ("1,5k", 1500.0), ("1,5 kHz", 1500.0), ("2,5M", 2.5e6), ("0,25 meg", 250e3),
    ("1,5e3", 1500.0), ("1,0", 1.0), ("10", 10.0), ("1.5k", 1500.0), ("250 Hz", 250.0),
    ("2e6", 2e6),
])
def test_parse_freq_decimal_comma(text, hz):
    assert parse_freq(text) == pytest.approx(hz)


@pytest.mark.parametrize("text, s", [
    ("1,5", 1.5), ("0,5 s", 0.5), ("1,5m", 1.5e-3), ("2,5 ms", 2.5e-3), ("10,5 us", 1.05e-5),
    ("1m", 1e-3), ("200u", 200e-6), ("2.5 µs", 2.5e-6), ("1e-3", 1e-3),
])
def test_parse_time_decimal_comma(text, s):
    assert parse_time(text) == pytest.approx(s)


@pytest.mark.parametrize("text", ["", "abc", "1,5,5k", "1.5.5", "k", "1k Hz Hz"])
def test_still_rejected(text):
    with pytest.raises(ValueError):
        parse_freq(text)
    with pytest.raises(ValueError):
        parse_time(text)
