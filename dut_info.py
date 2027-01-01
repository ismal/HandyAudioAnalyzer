"""The device under test (Amplifier tab) as comment rows for the top of every CSV export."""

import re
from contextlib import contextmanager

# line breaks (also the ones str.splitlines() knows: VT, FF, FS/GS/RS, NEL, U+2028/U+2029),
# other control characters and lone surrogates: a pasted multi-line Device or Notes text
# would split the quoted '# Notes' row over several lines, so a CSV reader that drops
# comment lines one by one takes its second line for the header (review SH10-4)
_BREAKS = re.compile("[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]+")


def clean_text(text):
    """`text` on one line: line breaks and control characters become a space."""
    return _BREAKS.sub(" ", text or "").strip()


_named = None                # naming(): the rows to use whatever the Amplifier tab says now


@contextmanager
def naming(rows):
    """dut_rows() gives `rows` inside: a test sequence's files keep the device it was started
    for (R23-11)."""
    global _named
    old, _named = _named, rows
    try:
        yield
    finally:
        _named = old


def dut_rows(setup, simulated=False):
    """['# Device', name] and ['# Notes', notes] from the Amplifier tab, when filled in,
    each on one line (clean_text). `setup` is the Amplifier tab (or None). `simulated`: the
    result comes from Simulate (or a text: which part of it); the file says so, as no one can
    tell from the figures a month later (review DS25-4)."""
    if _named is not None:                  # a test sequence: its rows say it already
        return [list(r) for r in _named]
    rows = [["# Simulated", simulated if isinstance(simulated, str) else "yes"]] \
        if simulated else []
    if setup is None or not hasattr(setup, "dut_name"):
        return rows
    return info_rows(setup.dut_name(), setup.dut_notes()) + rows


def sim_of(flags):
    """For dut_rows from {part of the result: whether simulated}: True, False, or which."""
    on = [name for name, s in flags.items() if s]
    return len(on) == len(flags) > 0 or ", ".join(on)


def info_rows(name, notes):
    rows = []
    name, notes = clean_text(name), clean_text(notes)
    if name:
        rows.append(["# Device", name])
    if notes:
        rows.append(["# Notes", notes])
    return rows
