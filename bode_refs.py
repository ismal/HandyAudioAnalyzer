"""
Reference traces for the Bode tab: 4 slots that each hold a stored gain/phase
curve, drawn dashed in their own colour on the gain and phase plots.

Per slot: colour swatch (click to change), show/hide checkbox, Store (copy the
current measurement), and a menu with Load CSV…, Export CSV… and Clear.
"""

import csv
import io
import math
import os
import re
import time

import pyqtgraph as pg
from PySide6.QtCore import Qt

import theme
from ref_slot import ElidedCheckBox, compact
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import (
    QColorDialog, QFileDialog, QFrame, QHBoxLayout, QMenu,
    QMessageBox, QPushButton, QToolButton, QWidget,
)

DEFAULT_COLORS = ["#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]   # green, orange, purple, brown
N_SLOTS = 4

# column names accepted when loading a CSV (first match wins, case-insensitive)
_FREQ_COLS = ("freq_hz", "frequency_hz", "frequency", "freq", "f")
_GAIN_COLS = ("gain_db", "gain", "magnitude_db", "mag_db", "magnitude", "mag", "db")
_PHASE_COLS = ("phase_deg", "phase", "phase_degrees", "deg", "ph")
# a second level or frequency, also 'Vrms', 'mVpp', or a channel's name alone (review OD27-3)
_NO_PHASE = re.compile(r"db|hz|(?<![a-z])[mµu]?v(?:rms|pp|pk|p|eff|ss)?(?![a-z])"
                       r"|^\s*(?:left|right|links|rechts|ch\s?\d)\s*$")
_IS_PHASE = re.compile(r"(?<![^\W\d_])ph(?![^\W\d_])|phas|fas|f[áa]z|deg|°")
# LTspice's own export of a level and a phase: '(-2.9e+01dB,8.8e+01°)' (review OD26-6)
_LTSPICE = re.compile(r"\(\s*([-+.\de]+)\s*dB\s*,\s*([-+.\de]+)\s*°\s*\)", re.I)
_LT_STEP = re.compile(r"^\s*Step Information:", re.I | re.M)     # … one per run of a .step
LOG_MAX = 9.5                       # a column of log10(Hz) has no value above this
# this program's flags of a point that is not valid (review R26-06)
_FLAG_COLS = ("clip_ch1", "clip_ch2", "dead_ch1", "trigger_failed")
# a unit, not a figure with one: '0 dB at 1 kHz' in a title made 20 Hz 20 kHz (review OD24-1)
_HZ = re.compile(r"(?<![a-z\d])(?<!\d[ \u00a0])([kmg]?)hz(?![a-z])")


def freq_unit(name, default=1.0):
    """What to multiply a column's frequencies with, from the unit in its name: 'f (kHz)',
    'freq_mhz'. MHz is megahertz however it is written (review R26-07). `default`: when the
    name has no unit."""
    m = _HZ.search(name.lower())
    return {"k": 1e3, "m": 1e6, "g": 1e9}.get(m.group(1), 1.0) if m else default


# what tells the second column of a header from a note: '# Frequency axis in kHz' names none
_SECOND = re.compile(r"db|spl|gain|mag|ampl|level|pegel|phas|fas[ei]?\b|deg|°|ohm|Ω|ω|imp|\bz\b")
# 'Frequency range (kHz): 0.02 - 20': a figure behind the unit
_UNIT_OF_FIGURE = re.compile(r"hz\s*[\])]?\s*[:=]?\s*[-+]?\d")
# a note on the unit alone: 'Frequency in kHz', 'f / kHz'
_UNIT_ALONE = re.compile(r"(?:f|fr[eéq]\w*)?\s*(?:in\b|[/\[(])?\s*[kmg]?hz\s*[\])]?")
_MARKS = "*#;!'\"/ \t"           # what starts a comment or a header line in other programs


def lines_unit(lines):
    """The frequency unit named above data columns that are not told apart by their names (a
    speaker file, a '#' header, another language), from the last line that is a header or a row
    of units; 1 (Hz) without one. lines: those above the data. The line directly above it
    counts in any words (review OD25-2), others and comments only when they name a second
    column, and never a unit that belongs to figures (OD25-3)."""
    last = next((i for i in reversed(range(len(lines))) if lines[i].strip()), -1)
    for i in reversed(range(len(lines))):
        s = lines[i].strip().lower()
        text = s.lstrip(_MARKS)
        unit = freq_unit(text, None)
        if unit is None or _UNIT_OF_FIGURE.search(text):
            continue
        if _SECOND.search(text) or _UNIT_ALONE.fullmatch(text) or i == last and s[:1] not in ("#", "*", "!", "/"):
            return unit
    return 1.0


_FREQ_OTHER = ("fréq", "frec", "frek", "częst", "czest", "taajuus")
# words of a title, not of a column: 'Left channel gain', 'Gain vs frequency' (review OD25-1)
_TITLE_WORDS = {"vs", "vs.", "versus", "and", "over", "of", "at", "with", "for", "from", "the",
                "response", "plot", "test", "result", "results", "measurement", "measured",
                "channel", "left", "right", "curve", "sweep", "data", "amplifier", "amp"}


def _split_names(line):
    """The column names of a line whose columns are separated by spaces, a unit joined to the
    name before it: 'Frequency (Hz) Gain / dB Phase in deg' gives three (review OD25-9)."""
    s = line.strip().lstrip(_MARKS)
    s = re.sub(r"\s+(log\w*\s*\([^()]*\))", r"_\1", s, flags=re.I)
    s = re.sub(r"\s+([\[(][^\])]*[\])])", lambda m: m.group(1).replace(" ", ""), s)
    s = re.sub(r"\s*/\s*(?=\S)", "/", s)
    s = re.sub(r"\s+(?:in|en|i)\s+(?=[kmg]?hz\b|db\w*\b|deg|rad|°|ohm|Ω)", "/", s, flags=re.I)
    return s.split()


def _spaced_header(lines, n_cols):
    """The column names above space-separated data: of the last line that has n_cols of them,
    a frequency and a gain or phase among them, and no word of a title; None without one."""
    for ln in reversed(lines):
        row = _split_names(ln)
        low = [w.lower() for w in row]
        if len(row) != n_cols or _TITLE_WORDS.intersection(low):
            continue
        if (any(_named(w, _FREQ_COLS + _FREQ_OTHER) for w in low)
                and any(_named(w, _GAIN_COLS + _PHASE_COLS) for w in low)):
            return row
        if freq_unit(ln, None) is not None:
            return None                 # names in another language: the usual order
    return None


def _named(h, names):
    """Whether the column name h (lower case) begins with one of names ('f' and 'ph' as a word
    only: 'förstärkning', 'fáze' are none; review OD26-1)."""
    return any(re.match(n + r"(?![^\W\d_])", h) if n in ("f", "ph") else h.startswith(n)
               for n in names)


def _first_data(lines, delim):
    """Index of the first line that starts with two numbers, or the number of lines: not a
    title that starts with a figure, '8 ohm woofer, 15 inch' (review OD25-5)."""
    for i, ln in enumerate(lines):
        cells = ln.lstrip("* \t").split(None if delim == " " else delim)
        cells = [c.strip(' \t"') for c in cells]
        if len(cells) > 1 and all(_looks_numeric(c) for c in cells[:2]):
            return i
    return len(lines)


def point_invalid(p, second=False):
    """Whether a Bode point's trace (second: CH2 of a stereo measurement) is not valid, as on
    the Bode tab: an input clipped, CH1 had no signal or the trigger failed. A transfer point
    depends on both inputs."""
    if p.get("trigger_failed") or p.get("dead_ch1") and not second:
        return True
    if p.get("gain2_db") is not None or p.get("mode") == "stereo":
        return bool(p.get("clip_ch2" if second else "clip_ch1"))
    return not second and bool(p.get("clip_ch1") or p.get("clip_ch2"))


def valid_points(points):
    """The points with NaN for the values of a trace that is not valid: a hole, as a point
    without signal leaves, and not a value of the curve (review R26-06)."""
    out = []
    for p in points:
        bad = [k for second, keys in ((False, ("gain_db", "phase_deg")),
                                      (True, ("gain2_db", "phase2_deg")))
               if point_invalid(p, second) for k in keys if p.get(k) is not None]
        out.append({**p, **dict.fromkeys(bad, math.nan)} if bad else p)
    return out


# '.' between groups of three digits, the first digit 1-9 as in si_units._GROUPED: '1.000',
# '20.000', '-1.234.567' (never '0.125' or '-0.512')
_DOT_GROUPED = re.compile(r"[-+]?[1-9]\d{0,2}(?:\.\d{3})+")
# the same with ',' (an English spreadsheet's '#,##0'): '1,000', '20,000' (never '0,125')
_COMMA_GROUPED = re.compile(r"[-+]?[1-9]\d{0,2}(?:,\d{3})+")
_NUMERIC = re.compile(r"[-+]?(?=[\d.,]*\d)[\d.,]+(?:[eE][-+]?\d+)?")


# what groups thousands besides '.' and ',': an apostrophe (Swiss), a no-break or narrow space
# (French); '?' where a program wrote such a space to an ANSI file (review OD21-1)
_GROUP_SIGN = re.compile("(?<=\\d)['\u2019?](?=\\d{3}(?!\\d))")
_GROUP_SPACE = re.compile("(?<=\\d)[\u00a0\u202f\u2009](?=\\d{3}(?!\\d))")


class Points(list):
    """The rows read from a file; `skipped`: how many data rows could not be read."""
    skipped = 0

    @property
    def note(self):
        if not self.skipped:
            return ""
        return ("1 row of the file could not be read as numbers and is missing"
                if self.skipped == 1 else f"{self.skipped} rows of the file could not be read "
                "as numbers and are missing")


def _clean(s):
    """A cell without the spaces that group digits or follow a sign. A space elsewhere stays:
    '20 -0,5' is no number (review OD21-3)."""
    s = re.sub("[\u00a0\u202f\u2009]", " ", s.strip().replace("\u2212", "-"))
    return re.sub(r"(?<=\d) (?=\d{3}(?!\d))|(?<=[-+]) +", "", s)


def ungroup(text):
    """text without the signs that group thousands ("15'886.6", '15\u202f886,6'), one rule for
    every file read (review OD21-1). Spaces only where something else separates the
    columns: a loader would cut the number there. Not in '#' lines (notes)."""
    out = []
    for ln in text.splitlines(keepends=True):
        if not ln.lstrip().startswith("#"):
            ln = _GROUP_SIGN.sub("", ln)
            if re.search('[;\t "]', ln.strip()) or "." in ln and "," in ln:
                ln = _GROUP_SPACE.sub("", ln)
        out.append(ln)
    return "".join(out)


def _looks_numeric(s):
    """A cell shaped like a number (before deciding how to read it)."""
    return bool(_NUMERIC.fullmatch(_clean(s)))


def _decimal_marks(cells):
    """(comma, point) for a file's number cells: some cell has a comma between digits
    ('-0,5', '1.000,5', '1,000'); some has a shape only a decimal point gives ('-0.512',
    '20.5', '1000.000', '1,000.5', '2.5e3'). A cell with several dots that are not
    thousands groups is a date or a version number ('16.12.2026', '2.1.3'), not a number:
    it tells nothing (review SH10-3)."""
    comma = point = False
    for c in cells:
        s = _clean(c)
        if not _NUMERIC.fullmatch(s):
            continue                              # a header or text cell
        if "," in s and "." in s:
            if s.rfind(".") > s.rfind(","):
                point = True                      # '1,000.5'
            else:
                comma = True                      # '1.000,5'
        elif "." in s:
            if not _DOT_GROUPED.fullmatch(s) and s.count(".") == 1:
                point = True                      # '-0.512', '20.5', '1000.000'
        elif re.search(r"\d,\d", s):
            comma = True
    return comma, point


def uses_decimal_comma(cells):
    """True when a file's number cells really use decimal commas: some cell has a comma
    between digits ('-0,5', '1.000,5') and none has a shape only a decimal point gives
    ('-0.512', '20.5', '1000.000', '1,000.5', '2.5e3'). Decided per file: only then is
    '1.000' thousands-grouped. A tab or ';' Bode file or a .zma written with '%.3f'
    ('20.000  45.125') was read 1000x too large (review SH9-1). Pass the cells of the data
    rows only: a 'Datum;16.12.2026' or 'Version;2.1' row vetoed it (review SH10-3)."""
    comma, point = _decimal_marks(cells)
    return comma and not point


def number_format(cells, comma_decimal, value_cells=None, freqs=()):
    """(dot_groups, comma_groups, value_comma_groups) for _number, decided per file from the
    cells of the columns it reads in its data rows (`comma_decimal`: a ';', tab or space
    separated file; `value_cells`: the cells of the value columns among them, default all).
    dot_groups: '1.000' / '20.000' are 1000 / 20000, in a file that really uses decimal
    commas (uses_decimal_comma; review SH8-1, SH9-1).
    comma_groups (the frequency column): '1,000' / '20,000' (English '#,##0') are 1000 /
    20000 \u2014 in a ';' / tab / space file that writes decimal points ('-0.50'), where a
    lone comma was read as the decimal mark (1 / 20 Hz), and in a comma-separated file (the
    cell quoted, "1,000"), whose rows were skipped. Never when another cell has a comma only
    a decimal comma gives ('-0,5', '0,125', '1.000,5') (review SH10-2).
    value_comma_groups (gain, phase, |Z|): as comma_groups, but only when the value cells
    themselves write decimal points: a comma-separated file with quoted decimal-comma cells
    that all have the grouped shape ("-1,250", "-12,500") read -1250 dB, and so did a ';'
    file whose frequencies alone have a point ('20.5;-1,250;-12,500') (review SH10-2
    verification).
    freqs: the frequency cells in file order. Where every cell has the grouped shape
    ('1,000' with '26.123') the marks tell nothing: frequencies that only rise when read as
    grouped decide (review OD21-6), or that only fall where they are in no order otherwise.
    Where they are in the same order both ways (1,000 to 50,000 Hz alone), values of thousands
    are the wrong way (review OD22-5)."""
    cells = list(cells)
    comma, point = _decimal_marks(cells)
    values = [_clean(c) for c in (value_cells or ())]
    if comma_decimal and not point:
        def order(dots, commas):
            """2: the frequencies only rise, 1: they only fall, 0: neither"""
            try:
                f = [_number(c, True, dots, commas) for c in freqs]
            except ValueError:
                return 0
            pairs = list(zip(f, f[1:]))
            return 0 if not pairs else (2 if all(b >= a for a, b in pairs) else
                                        int(all(b <= a for a, b in pairs)))

        def thousands(dots):
            v = sorted(abs(_number(c, True, dots, False)) for c in values if _looks_numeric(c))
            return len(v) > 0 and v[len(v) // 2] >= 1000
        plain = [c for c in cells if not _COMMA_GROUPED.fullmatch(_clean(c))]
        if not _decimal_marks(plain)[0]:
            now, grouped = order(comma, False), order(not comma, comma)
            if comma and (grouped > now or grouped and thousands(True) and not thousands(False)):
                return False, True, any("." in v for v in values)
            if not comma and grouped > now and not any("." in v for v in values):
                return True, False, False
    decimal_comma = _decimal_marks(c for c in cells if not _COMMA_GROUPED.fullmatch(_clean(c)))[0]
    comma_groups = not decimal_comma and (point or not comma_decimal)
    value_point = point if value_cells is None else _decimal_marks(value_cells)[1]
    return comma_decimal and comma and not point, comma_groups, comma_groups and value_point


def _number(s, comma_decimal, dot_groups=None, comma_groups=False):
    """A number as written in a CSV cell. With `comma_decimal` (a ';' or tab separated file)
    a lone comma is the decimal mark; when a cell has both '.' and ',' the later one is the
    decimal mark and the other a thousands separator ('1.000,5' and '1,000.5').
    `dot_groups`: '1.000' / '20.000' are thousands-grouped (1000 / 20000), not 1 / 20 \u2014 only
    in a file that really uses decimal commas (uses_decimal_comma; review SH8-1, SH9-1).
    None: as `comma_decimal` (a cell known to come from a decimal-comma file).
    `comma_groups`: '1,000' / '20,000' are thousands-grouped, in a file that writes decimal
    points (number_format; review SH10-2)."""
    s = _clean(s)
    if dot_groups is None:
        dot_groups = comma_decimal
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s and comma_groups and _COMMA_GROUPED.fullmatch(s):
        s = s.replace(",", "")                   # '1,000' in a dot-decimal file (SH10-2)
    elif "," in s and comma_decimal:
        s = s.replace(",", ".")
    elif dot_groups and _DOT_GROUPED.fullmatch(s):
        # decimal-comma file: '1.000' / '20.000' are thousands-grouped, not 1 / 20 (review SH8-1)
        s = s.replace(".", "")
    v = float(s)
    if not math.isfinite(v):                     # no nan/inf gain or phase points
        raise ValueError(s)
    return v


def _delimiter(lines):
    """';' or tab when most lines, or most data lines (a short file under a long header:
    review OD22-4), have one; ' ' (any white space) when most data lines split
    there into numbers (.txt and .frd of REW, ARTA …: '20 -0,5 -3,2' was read as 20-0.5 …;
    review OD21-3); else ','. (csv.Sniffer takes '10;-0,5;-2,1' for a comma-separated file.)"""
    rows = [ln for ln in lines if re.match(r"\s*[-+]?[.,]?\d", ln)]
    for d in (";", "\t"):
        if any(part and sum(d in ln for ln in part) >= 0.8 * len(part)
               for part in (lines, rows)):
            return d
    data = [ln.split() for ln in rows]
    spaced = [c for c in data if len(c) > 1 and all(_looks_numeric(x) and x[-1] != ","
                                                    for x in c[:3])]
    if data and len(spaced) >= 0.8 * len(data):
        return " "
    return ","


def read_text(path):
    """The text of a file of another program: UTF-16 (a spreadsheet's 'Unicode text'), UTF-8,
    or else 'ANSI' (cp1252: an umlaut or a degree sign in a name; review OD20-2); without
    the signs that group thousands (ungroup)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return ungroup(raw.decode("utf-16", errors="replace"))
    try:
        return ungroup(raw.decode("utf-8-sig"))
    except UnicodeDecodeError:
        return ungroup(raw.decode("cp1252", errors="replace"))


def _ltspice(text):
    """An LTspice export with its '(… dB, … °)' cells made two columns each, the names above
    them as well: with two traces in the file the phase came from the second one (OD27-1)."""
    if not _LTSPICE.search(text):
        return text
    if len(_LT_STEP.findall(text)) > 1:
        raise ValueError("This LTspice file holds several runs (.step), one after the other. "
                         "Export one run: take the .step out, or select one step in the plot.")
    lines = re.split(r"\r\n|\r|\n", text)
    first = next(i for i, ln in enumerate(lines) if _LTSPICE.search(ln))
    cells = lines[first].split("\t")
    for i in reversed(range(first)):
        names = lines[i].split("\t")
        if len(names) == len(cells) > 1:
            lines[i] = "\t".join(f"{n} dB\t{n} deg" if _LTSPICE.search(c) else n
                                 for n, c in zip(names, cells))
            break
    return _LTSPICE.sub(r"\1\t\2", "\n".join(lines))


def load_bode_csv(path):
    """Read a Bode CSV. Uses named columns (freq/gain/phase) when present, otherwise the
    first numeric columns. Lines starting with '#' are comments (this program writes the
    device name and notes there). Accepts ',', ';', tab or space separators and a decimal
    comma (European spreadsheets: '1,5;-3,2'). A file with only frequency and gain gives a
    gain curve without phase. Returns a list (Points) of dicts (phase_deg None when there is
    none); the phase nearest 1 kHz lies in (-270\u00b0, 90\u00b0], as in a sweep."""
    text = _ltspice(read_text(path))
    # physical lines split at CR / LF only (str.splitlines also splits at VT, FF, ...)
    lines = [ln for ln in re.split(r"\r\n|\r|\n", text) if ln.strip() and
             not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError("File is empty.")
    delim = _delimiter(lines[:50])
    # comment rows are dropped per CSV row, not per line: a '# Notes' cell with a line break
    # is quoted over two lines, and its second line was taken for the header, so the
    # program's own stereo CSV lost its CH2 columns and mode (review SH10-4). The per-line
    # reading as before is the fallback, kept when it finds more points (a '#' line with
    # an unclosed quote would otherwise swallow the rows after it).
    found, error = [], None
    if delim == " ":
        every = [ln for ln in re.split(r"\r\n|\r|\n", text) if ln.strip()]
        first = _first_data(every, delim)
        rows = [ln.lstrip("* \t").split() for ln in every[first:]
                if not ln.lstrip().startswith("#")]
        head = _spaced_header(every[:first], len(rows[0]))
        return _bode_points(([head] if head else []) + rows, delim, lines_unit(every[:first]))
    above = re.split(r"\r\n|\r|\n", text)
    above = above[:_first_data(above, delim)]
    unit = lines_unit([ln for ln in above if ln.lstrip().startswith("#")])
    for source in (io.StringIO(text, newline=""), lines):
        try:
            found.append(_bode_points(_csv_rows(source, delim), delim, unit))
        except (ValueError, csv.Error) as e:
            error = error or e
    if not found:
        raise error if isinstance(error, ValueError) else ValueError(str(error))
    return max(found, key=len)                  # the first on a tie


def _csv_rows(source, delim):
    """CSV rows of `source` (a file or a list of lines) without '#' comment rows, empty
    rows and trailing empty cells."""
    rows = []
    for r in csv.reader(source, delimiter=delim):
        if r and r[0].lstrip().startswith("#"):
            continue                              # a comment row (one or more lines)
        while r and not r[-1].strip():            # a trailing separator
            r = r[:-1]
        if r:
            rows.append(r)
    return rows


def _names_both(row):
    """Whether a row of texts names a frequency and a gain column."""
    row = [c.strip().lower() for c in row]
    return all(any(c.startswith(n) for c in row for n in names)
               for names in (_FREQ_COLS[:-1] + ("f ", "f("), _GAIN_COLS)) \
        or "f" in row and any(c.startswith(n) for c in row for n in _GAIN_COLS)


def _header_at(rows, is_num):
    """Index of the row of column names above the data, or None: the last one that names both
    a frequency and a gain, else the last with a name for every column, else the first row (a
    title was taken for the names: review OD24-2)."""
    data = next((i for i, r in enumerate(rows)
                 if sum(bool(c.strip()) and is_num(c) for c in r) >= 2 and is_num(r[0])), None)
    if data is None:
        return None if all(is_num(c) for c in rows[0]) else 0
    text = rows[:data]
    for ok in (_names_both, lambda r: len(r) >= max(2, len(rows[data]))):
        hit = [i for i, r in enumerate(text) if ok(r)]
        if hit:
            return hit[-1]
    return 0 if text else None


def _bode_points(rows, delim, unit=1.0):
    """The points of load_bode_csv from the CSV rows of a file. unit: what the frequencies are
    multiplied with when no column name says it."""
    if not rows:
        raise ValueError("File is empty.")
    comma_decimal = delim != ","
    dot_groups = comma_groups = False             # decided below, from the data rows

    def num(s):
        return _number(s, comma_decimal, dot_groups, comma_groups)

    def is_num(s):
        try:
            _number(s, comma_decimal, False, True)   # parses as a number in some reading
            return True
        except ValueError:
            return False

    at = _header_at(rows, is_num)
    header = None if at is None else [c.strip().lower() for c in rows[at]]
    data = rows if at is None else rows[at + 1:]
    n_cols = max(len(r) for r in data) if data else 0

    def pick(names, fallback):
        if header:
            for n in names:
                if n in header:
                    return header.index(n)
            for i, h in enumerate(header):           # e.g. "Frequency (Hz)"
                if _named(h, names):
                    return i
            return None
        return fallback if fallback < n_cols else None

    def label(i):
        """The name of column i and the unit in the row below it."""
        name = header[i] if i < len(header) else ""
        unit_ = data[0][i].strip().lower() if data and i < len(data[0]) else ""
        return name + ("" if is_num(unit_) else " " + unit_)

    def no_phase(i):
        """Whether the name or unit of column i says that it holds no phase (OD26-6)."""
        return bool(_NO_PHASE.search(label(i))) and not is_phase(i)

    def is_phase(i):
        return bool(_IS_PHASE.search(label(i))) and not re.search("db|hz", label(i))

    fi, gi, pi = pick(_FREQ_COLS + _FREQ_OTHER, 0), pick(_GAIN_COLS, 1), pick(_PHASE_COLS, 2)
    if header and pi is None:
        # the phase and the level by their words first: 'Frekvens;Fas;Nivå dB' gave the phase as
        # the gain (reviews OD26-1, OD27-4)
        pi = next((i for i in range(n_cols) if i not in (fi, gi) and is_phase(i)), None)
    if header and gi is None:
        gi = next((i for i in range(n_cols) if i not in (fi, pi) and "db" in label(i)), None)
    if header and (fi is None or gi is None):
        # unknown names (e.g. "Frequenz;Verstärkung"): keep every recognised column and
        # fill only the missing ones from the lowest unused columns, so
        # "Frequency;Phase;Verstärkung" keeps Phase in the phase column (SH7-4)
        used = {i for i in (fi, gi, pi) if i is not None}
        free = [i for i in range(n_cols) if i not in used]
        missing = [name for name, idx in (("f", fi), ("g", gi), ("p", pi)) if idx is None]
        filled = {}
        for name in missing:
            if name == "p":
                free = [i for i in free if not no_phase(i)]
            filled[name] = free.pop(0) if free else None
        fi = fi if fi is not None else filled["f"]
        gi = gi if gi is not None else filled["g"]
        pi = pi if pi is not None else filled["p"]
    if fi is None or gi is None:
        raise ValueError("No frequency and gain columns found.")
    log_f = False
    if header and fi < len(header) and re.search(r"(?<![a-z])log", header[fi]):
        # 'Frequency Log(Hz)': the logarithm, unless another column has the frequency itself
        # (review OD25-8)
        plain = [i for i, h in enumerate(header)
                 if _named(h, _FREQ_COLS) and not re.search(r"(?<![a-z])log", h)]
        fi, log_f = (plain[0], False) if plain else (fi, True)
    if header and fi < len(header):
        below = data[0][fi] if data and len(data[0]) > fi else ""    # a row of units
        unit = freq_unit(header[fi], freq_unit(below, unit))
    # this program's own files keep a point without a valid gain as an empty cell: a hole,
    # which the margins of the Feedback loop tab need to know of (review FL24-6)
    own = bool(header) and header[fi] == "freq_hz" and header[gi] in ("gain_db", "t_db")
    flags = [(k, header.index(k)) for k in _FLAG_COLS if k in header] if header else []
    # a stereo measurement of this program also has CH2 columns and a mode column
    g2 = header.index("gain2_db") if header and "gain2_db" in header else None
    p2 = header.index("phase2_deg") if header and "phase2_deg" in header else None
    mi = header.index("mode") if header and "mode" in header else None
    # how the numbers are written, decided per file from its data rows (frequency and gain
    # cells shaped like numbers): '1.000' is 1000 only in a file that really uses decimal
    # commas (a tab or ';' file written with '%.3f', '20.000\t-0.512', is dot-decimal; SH9-1)
    # and a 'Datum;16.12.2026' or 'Version;2.1' row no longer vetoes that (SH10-3); '1,000'
    # is 1000 in a file that writes decimal points (SH10-2). Only the columns read count: a
    # time column '15.30' turned the grouping on for the gains '-1,250', and so did a point in
    # the frequency column ('20.5;-1,250'): the gains decide it alone (SH10-2 verification)
    cols = [i for i in (fi, gi, pi, g2, p2) if i is not None]
    rows_read = [r for r in data if len(r) > max(fi, gi) and _looks_numeric(r[fi])
                 and _looks_numeric(r[gi])]
    dot_groups, comma_groups, value_groups = number_format(
        [r[i] for r in rows_read for i in cols if i < len(r)], comma_decimal,
        [r[i] for r in rows_read for i in cols if i != fi and i < len(r)],
        [r[fi] for r in rows_read])
    # 'Frequency (log) (Hz)' above plain Hz: a logarithmic sweep or axis (review OD26-2)
    log_f = log_f and all(num(r[fi]) <= LOG_MAX for r in rows_read)

    def val(s):                                   # gain / phase: '1,000' grouped only in
        return _number(s, comma_decimal, dot_groups, value_groups)   # a dot-decimal file
    out = Points()
    for r in data:
        try:
            hole = own and (len(r) <= gi or not r[gi].strip())
            f = num(r[fi])
            d = {"freq_hz": (10 ** f if log_f else f) * unit, "gain_db": math.nan if hole else val(r[gi]),
                 "phase_deg": math.nan if hole else None}
            if pi is not None:
                try:
                    d["phase_deg"] = val(r[pi])
                except (ValueError, IndexError):
                    pass
            if mi is not None:
                try:
                    mode = r[mi].strip().lower()
                except IndexError:
                    mode = ""
                if mode in ("stereo", "transfer"):     # ignore other tools' mode labels
                    d["mode"] = mode
            if g2 is not None and p2 is not None:
                try:                              # a bad CH2 cell keeps the CH1 point
                    d["gain2_db"] = val(r[g2])
                except (ValueError, IndexError):
                    pass
                try:
                    d["phase2_deg"] = val(r[p2])
                except (ValueError, IndexError):
                    pass
            for k, i in flags:
                if i < len(r) and r[i].strip().lower() in ("true", "yes", "1"):
                    d[k] = True
            if d["freq_hz"] > 0:
                out.append(d)
        except (ValueError, IndexError, OverflowError):
            # skip malformed lines; one that starts with a figure was a data row (OD21-1)
            if len(r) > max(fi, gi) and re.match(r"\s*[-+]?[.,]?\d", r[fi]) and r[gi].strip():
                out.skipped += 1
            continue
    if not any(_finite(d["gain_db"]) or _finite(d.get("gain2_db")) for d in out):
        raise ValueError("No numeric frequency / gain rows found.")
    out.sort(key=lambda d: d["freq_hz"])
    # a file of an earlier version, or of another program, may have an inverting amplifier at
    # +180\u00b0 where a sweep reads -180\u00b0 (review OD21-4)
    for key in ("phase_deg", "phase2_deg"):
        every = [d for d in out if _finite(d.get(key))]
        # a clipped point is not drawn: it must not turn the others (review R27-09)
        pts = [d for d in every if not point_invalid(d, key == "phase2_deg")] or every
        if pts:
            ph = [d[key] for d in pts]
            if max(ph) - min(ph) <= 361.0:
                # wrapped to ±180° (or 0 … 360°), as other programs export it: with the jumps
                # taken out, as a sweep has them (review OD22-3)
                turn = 0.0
                for d, a, b in zip(pts, ph, ph[1:] + ph[-1:]):
                    d[key] = a + turn
                    turn -= 360.0 * round((b - a) / 360.0)
            ref = min(pts, key=lambda d: abs(math.log10(d["freq_hz"] / 1e3)))[key]
            turns = math.ceil((ref - 90.0) / 360.0)
            for d in pts if turns else ():
                d[key] -= 360.0 * turns
            near, use = pts[0][key], set(map(id, pts))
            for d in every:
                if id(d) not in use:
                    d[key] += 360.0 * round((near - d[key]) / 360.0)
                near = d[key]
    return out


def _finite(v):
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def save_bode_csv(points, path):
    """A reference's points as CSV. The points of a dead CH1 or a failed trigger (a gap in the
    curve) have empty cells for what is not finite, not "nan" (review BOD9-5), so that the
    gap is there after loading too (review FL24-6)."""
    rows = [{k: ("" if isinstance(v, float) and not math.isfinite(v) else v)
             for k, v in p.items()} for p in points if _finite(p.get("freq_hz"))]
    keys = []
    for p in rows or points:
        keys += [k for k in p if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


class RefSlot(QFrame):
    def __init__(self, index, gain_plot, phase_plot, get_current, parent=None):
        super().__init__(parent)
        self.index = index
        self.get_current = get_current
        self.points = []
        self.name = f"Ref {index + 1}"
        self.color = QColor(DEFAULT_COLORS[index])
        self.suppressed = False                 # hidden while the plot shows another view
        self.mode = None                        # 'transfer' / 'stereo': as measured
        self.view_mode = None                   # the mode the plots show now (BOD4-5)

        # gain_plot / phase_plot: a plot, or (plot, view box of the right axis). The second
        # holds the CH2 trace of a stereo measurement (gain2_db / phase2_deg), dotted.
        self.curves = []                        # (curve, key, dotted)
        for targets, keys in ((gain_plot, ("gain_db", "gain2_db")),
                              (phase_plot, ("phase_deg", "phase2_deg"))):
            targets = targets if isinstance(targets, (list, tuple)) else [targets]
            for k, plot in enumerate(targets):
                curve = pg.PlotDataItem()
                curve.setZValue(-10 + index)    # behind the live measurement
                if isinstance(plot, pg.ViewBox):
                    curve.setLogMode(True, False)   # not log-scaled by a PlotItem
                plot.addItem(curve)
                self.curves.append((curve, keys[k], k > 0))

        self.setFrameShape(QFrame.StyledPanel)
        self.swatch = QPushButton()
        self.swatch.setFixedSize(22, 22)
        self.swatch.setToolTip("Change colour")
        self.swatch.clicked.connect(self.pick_color)

        self.show_box = ElidedCheckBox(self.name, min_text=f"Ref {self.index + 1}…")
        self.show_box.setChecked(True)
        self.show_box.toggled.connect(self._apply_visibility)

        self.store_btn = QPushButton("Store")
        self.store_btn.setToolTip("Copy the current measurement into this slot")
        self.store_btn.clicked.connect(self.store_current)

        self.menu_btn = QToolButton()
        self.menu_btn.setText("⋯")
        self.menu_btn.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(self)
        self.act_load = QAction("Load CSV…", self, triggered=self.load_csv)
        self.act_export = QAction("Export CSV…", self, triggered=self.export_csv)
        self.act_clear = QAction("Clear", self, triggered=self.clear)
        for a in (self.act_load, self.act_export, self.act_clear):
            menu.addAction(a)
        self.menu_btn.setMenu(menu)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 3, 6, 3)
        lay.addWidget(self.swatch)
        compact(self.store_btn)
        lay.addWidget(self.show_box, 1)
        lay.addWidget(self.store_btn)
        lay.addWidget(self.menu_btn)
        self._refresh()

    # ---- data ----
    def set_points(self, points, name):
        self.points = [dict(p) for p in points]
        # the mode the reference was measured in: a mode column when present, otherwise
        # stereo as soon as any point has CH2 data (the first point may have blank CH2
        # cells while later points are measured - SH7-5)
        if self.points:
            modes = [str(p.get("mode")).strip().lower() for p in self.points if p.get("mode")
                     and str(p.get("mode")).strip().lower() in ("stereo", "transfer")]
            has_ch2 = any(p.get("gain2_db") is not None or p.get("phase2_deg") is not None
                          for p in self.points)
            if "stereo" in modes:
                self.mode = "stereo"
            elif modes:
                self.mode = modes[0]
            else:
                self.mode = "stereo" if has_ch2 else "transfer"
        else:
            self.mode = None
        self.name = name
        self.show_box.setChecked(True)
        self._refresh()

    def store_current(self):
        cur = self.get_current()
        if not cur:
            QMessageBox.information(self, "Nothing to store",
                                    "Run a sweep first, then store it as a reference.")
            return
        if self.points and QMessageBox.question(
                self, "Overwrite reference?",
                f"Slot {self.index + 1} already holds '{self.name}'. Replace it?") \
                != QMessageBox.Yes:
            return
        self.set_points(cur, f"Ref {self.index + 1} · {time.strftime('%H:%M:%S')}")

    def load_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, f"Load reference {self.index + 1}",
                                              "", "CSV (*.csv *.txt);;All files (*)")
        if not path:
            return
        try:
            pts = load_bode_csv(path)
        except Exception as e:
            QMessageBox.warning(self, "Can't load file", f"{os.path.basename(path)}:\n{e}")
            return
        self.set_points(pts, f"Ref {self.index + 1} · {os.path.splitext(os.path.basename(path))[0]}")
        if pts.note:
            QMessageBox.warning(self, "Reference loaded in part",
                                f"{os.path.basename(path)}:\n{pts.note}.")
        for curve, _, _ in self.curves:
            if curve.getViewBox() is not None:
                curve.getViewBox().enableAutoRange()

    def export_csv(self):
        if not self.points:
            return
        import settings_store
        path, _ = QFileDialog.getSaveFileName(
            self, f"Export reference {self.index + 1}",
            os.path.join(settings_store.default_folder(), f"reference_{self.index + 1}.csv"),
            "CSV (*.csv)")
        if path:
            try:
                save_bode_csv(self.points, path)
            except OSError as e:
                QMessageBox.warning(self, "Save failed", f"Could not write {path}:\n{e}\n\n"
                                    "Is the file open in another program?")

    def clear(self):
        self.points = []
        self.mode = None
        self.name = f"Ref {self.index + 1}"
        self._refresh()

    def pick_color(self):
        c = QColorDialog.getColor(self.color, self, f"Colour for reference {self.index + 1}")
        if c.isValid():
            self.color = c
            self._refresh()

    # ---- display ----
    def _count(self):
        n = sum(point_invalid(p) or p.get("gain2_db") is not None and point_invalid(p, True)
                for p in self.points)
        return f"{len(self.points)} points" + (f" ({n} not valid, e.g. clipped: left out)"
                                               if n else "")

    def _refresh(self):
        has = bool(self.points)
        points = valid_points(self.points)
        for curve, key, dotted in self.curves:
            pts = [p for p in points if p.get(key) is not None]
            pen = pg.mkPen(self.color, width=2, style=Qt.DotLine if dotted else Qt.DashLine)
            curve.setData([p["freq_hz"] for p in pts], [p[key] for p in pts], pen=pen)
        self.swatch.setStyleSheet(
            f"background-color: {theme.css_literal_color(self.color)}; "
            "border: 1px solid #555; border-radius: 3px;")
        self.show_box.setText(self.name if has else f"Ref {self.index + 1} (empty)")
        self.show_box.setEnabled(has)
        self.show_box.setToolTip(self._count() if has else "Empty slot")
        self.act_export.setEnabled(has)
        self.act_clear.setEnabled(has)
        self._apply_visibility()

    def _apply_visibility(self):
        other = bool(self.points) and self.mode is not None and self.view_mode is not None \
            and self.mode != self.view_mode
        vis = bool(self.points) and self.show_box.isChecked() and not self.suppressed \
            and not other
        for curve, _, _ in self.curves:
            curve.setVisible(vis)
        if other:
            self.show_box.setToolTip(
                f"{self._count()}, measured in {self.mode} mode; hidden while "
                f"{self.view_mode} results are shown")
        elif self.points:
            self.show_box.setToolTip(self._count())


class RefPanel(QWidget):
    """Row of N_SLOTS reference slots, meant to sit above the Bode plots."""

    def __init__(self, gain_plot, phase_plot, get_current, parent=None):
        super().__init__(parent)
        self.slots = [RefSlot(i, gain_plot, phase_plot, get_current) for i in range(N_SLOTS)]
        self.mode = None
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)           # the row sets the window's smallest width: 1366 (SH22-3)
        for s in self.slots:
            lay.addWidget(s, 1)

    def set_mode(self, mode):
        """The measurement mode the plots show: a reference from the other mode is hidden
        (and its tooltip says why), rather than drawn under the wrong labels."""
        self.mode = mode
        for s in self.slots:
            s.view_mode = mode
            s._apply_visibility()

    def set_suppressed(self, flag):
        """Hide all reference curves (e.g. in a normalised or difference view, where
        absolute reference traces would not line up); the slots keep their state."""
        for s in self.slots:
            s.suppressed = bool(flag)
            s._apply_visibility()
