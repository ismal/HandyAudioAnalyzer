"""CSV files of the FFT tab's reference spectra: save one with what it was measured with (its
fundamental for the dBc scale, bin width and window for the noise floor), and read it back.
Files of other programs with a frequency and a level (dB) column are read as well."""

import csv
import io
import math
import re
from itertools import zip_longest

import numpy as np

import thd_analysis as ta
from bode_refs import (_COMMA_GROUPED, _decimal_marks, _delimiter, _looks_numeric, _number,
                       number_format, read_text)

TITLE = "# FFT reference spectrum"
# (name in the file, key in the slot's data) of the numbers
_ACQ = (("Sample rate", "fs", "Sa/s"), ("Record length", "n", "samples"),
        ("Bin width", "df", "Hz"), ("Noise bandwidth of the window", "enbw", "bins"))
IN_VOLTS = "The levels in this file are in volts; a reference needs them in dB."
NOT_DB = "The levels in this file are in '{}'; a reference needs them in dB."
MAX_DB = 1000                       # no level is further from 0 dB (an empty bin: -300 dBV)
# column names of other programs, in lower case
_FREQ = re.compile(r"freq|fréq|^f\b|^[km]?hz\b")
_VOLTS = (r"(?<![a-z0-9])[nuµμmk]?v[ _]?(rms|pk|peak|pp|p-p|p|ss|s-s|eff|0-?p)?(\^2|²)?(?![a-z0-9])"
          r"|volt|spannung|spanning")
_DB = r"(?<!fee)db"
# other units a level can be in (review DS23-5)
_LINEAR = re.compile(r"%|percent|prozent|(?<![a-z0-9])([mk]?w(atts?)?|pa|linear|lin)(?![a-z0-9])")
# dB re another voltage: dBV = the value + this (0.7746 V, 1 mV, 1 µV; review R24-14)
_TO_DBV = {"u": 20 * math.log10(math.sqrt(0.6)), "mv": -60.0, "uv": -120.0}
_DB_VOLTAGE = re.compile(r"(?<!fee)db[ _]?(u|[muµμ]v)[ _]?(?:rms)?(?![a-z0-9])")
_LEVEL = re.compile(r"level|pegel|niveau|ampl|magn|\bmag|db|spl|gain")


def save(data, path):
    """Write a reference slot's data (thd_tab._store_ref, or load())."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([TITLE, data.get("stored", "")])
        w.writerows(data.get("dut", []))
        w.writerow(["parameter", "value", "unit"])
        if data.get("ch") is not None:
            w.writerow(["Channel", f"CH{data['ch'] + 1}", ""])
        if data.get("simulate") is not None:
            w.writerow(["Simulated", "yes" if data["simulate"] else "no", ""])
        w.writerow(["Fundamental frequency", repr(float(data["f0"])), "Hz"])
        w.writerow(["Fundamental", repr(float(data["v1_dbv"])), "dBV"])
        if "df" in data:
            for name, key, unit in _ACQ:
                w.writerow([name, repr(float(data[key])) if key != "n" else data[key], unit])
            w.writerow(["Window", ta.WINDOW_NAMES.get(data["window"], data["window"]), ""])
        w.writerow(["frequency_hz", "level_dbv"])
        w.writerows((f"{f:.10g}", f"{v:.4f}") for f, v in zip(data["f"], data["dbv"]))


def load(path):
    """A slot's data (without 'name') from a file. The keys df, enbw, fs, n and window are
    left out when the file does not tell them. ValueError: no spectrum in it, or one that
    cannot be read for certain."""
    rows, delim = _rows(read_text(path))
    if not rows:
        raise ValueError("The file is empty.")
    _refuse_other_exports(rows)
    names, start, own = _table(rows)
    n = max(map(len, rows[start:start + 50]), default=0)
    joined = delim is None and len(names) != n
    if joined:                                         # a unit in brackets after each name
        text = " ".join(names)                         # tells the columns apart (R24-14)
        cols = re.findall(r"[^()\[\]]*[(\[][^()\[\]]*[)\]]", text)
        if len(cols) == n and "".join(cols) == text:
            names, joined = [c.strip() for c in cols], False
    if joined:
        names = [text]                                 # spaces in the names: only the unit
        # … and the first unit is the level column's (R23-10): one in brackets before a name
        # such as 'Voltage' or 'V out', and dB anywhere when there is no other column (DS23-4)
        unit = re.search(rf"[(\[]\s*({_VOLTS}|{_DB})[^)\]]*[)\]]", names[0])
        other = re.search(rf"[(\[]\s*({_LINEAR.pattern})\s*[)\]]", names[0])
        re_v = _level_unit(names[0], unit, n)
        if unit and other and other.start() < unit.start():
            raise ValueError(NOT_DB.format(other[1]))
        unit = unit[0] if unit else (re.search(_DB, names[0]) if n <= 2 else None) and "db"
        unit = unit or (re.search(f"{_VOLTS}|{_DB}", names[0]) or [""])[0]
        if unit and "db" not in unit:
            raise ValueError(IN_VOLTS)
        if other and not unit or other and n > 2:      # 'Level (W) Level dB'
            raise ValueError(NOT_DB.format(other[1]))
    fi, li = _columns(names, n)
    if joined:                                         # and no column's place (review DS22-4)
        fi, li = 0, 1
    body = [r for r in rows[start:] if len(r) > max(fi, li)]
    f, dbv = _numbers([r[fi] for r in body], [r[li] for r in body], delim)
    if fi < len(names):
        f *= 1e3 if "khz" in names[fi] else 1e6 if "mhz" in names[fi] else 1.0
    if not joined:
        re_v = _DB_VOLTAGE.search(names[li] if li < len(names) else "")
    if re_v and not own:
        dbv = dbv + _TO_DBV[re.sub("[µμ]", "u", re_v[1])]
    ok = np.isfinite(f) & np.isfinite(dbv) & (f > 0)
    d = _own_header(rows[:start - 1], delim, f[ok], dbv[ok]) if own else {}
    if own and (np.sum(~ok) > 0.01 * len(f) or f[ok].max(initial=0) > 0.501 * d.get("fs", np.inf)
                or _other_bins(f[ok], d.get("df"))):
        raise ValueError("Its frequencies or levels cannot be read for certain: another program "
                         "has changed the numbers. Export the reference again, or load the "
                         "original file.")
    f, dbv = f[ok], dbv[ok]
    if len(f) < 2:
        raise ValueError("No spectrum in this file: fewer than two frequency / level rows.")
    i = np.argsort(f, kind="stable")
    d["f"], d["dbv"] = f[i], dbv[i]
    if not own:                                        # the highest line, for dBc
        k = int(np.argmax(d["dbv"]))
        d["f0"], d["v1_dbv"] = float(d["f"][k]), float(d["dbv"][k])
    return d


def _level_unit(text, unit, n):
    """The dB unit re another voltage of the level column (the first after the frequency), from
    names whose places are not known: a later column's 'dBmV' was applied to the dBV of this
    one (review R27-06). unit: the match of the level's unit in brackets, or None. ValueError
    when a phase column stands before the level."""
    if n <= 2:
        return _DB_VOLTAGE.search(text)
    at = unit or re.search(_DB, text)
    if at is None:
        return None
    if "phase" in text[:at.start()]:
        raise ValueError("The names of the columns do not tell which one holds the level: save "
                         "the file with commas or semicolons between the columns.")
    return _DB_VOLTAGE.search(unit[0]) if unit else _DB_VOLTAGE.match(text, at.start())


def _rows(text):
    """The rows with anything in them, and their separator (None: spaces)."""
    lines = [ln for ln in re.split(r"\r\n|\r|\n", text) if ln.strip()]
    tail = lines[-50:]                                 # the table, not the lines above it
    delim = _delimiter(tail)
    spaced = [ln.split() for ln in tail]
    spaced = [r for r in spaced if len(r) > 1 and all(_is_number(c) and c[-1] != "," for c in r)]
    if delim == " " or delim == "," and len(spaced) > 0.5 * len(tail):
        return [ln.split() for ln in lines], None
    rows = list(csv.reader(io.StringIO("\n".join(lines), newline=""), delimiter=delim))
    if sum(len(r) == 1 and "," in r[0] for r in rows[-50:]) > 0.5 * len(tail):
        rows = list(csv.reader([r[0] for r in rows if r]))      # each line quoted as one cell
    return [r for r in rows if any(c.strip() for c in r)], delim


def _clean(s):
    """A cell without signs that only group digits: 1'000, 1 000 with a narrow space."""
    return re.sub("(?<=\\d)['\u2019\u202f\u2009](?=\\d)", "", s).strip()


def _is_number(s):
    return _looks_numeric(_clean(s))


def _other_bins(f, df):
    """The table's lines are not one bin width apart, by far (review DS20-3)."""
    if df is None or len(f) < 3:
        return False
    step = float(np.median(np.diff(np.sort(f))))
    return not 0.01 < step / df


def _refuse_other_exports(rows):
    """This program's other CSV files: a '# title' and a date in the first row, or after the
    amplifier's name and notes (dut_info.dut_rows; review DS20-2) and a test sequence's
    "# Simulated" (review R27-07)."""
    r = next((r for r in rows if r[0].strip() not in ("# Device", "# Notes", "# Simulated")),
             [""])
    title = r[0].strip()
    if title.startswith("#") and not title.startswith(TITLE) and any(
            re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", c.strip()) for c in r):
        raise ValueError(f"This file holds '{title.lstrip('# ')}' results, not a spectrum.\n"
                         "To save a spectrum, store it as a reference on the FFT tab and "
                         "export that (⋯ menu).")


def _table(rows):
    """(column names in lower case, index of the first row of numbers, this program's own)."""
    low = [[c.strip().lower() for c in r] for r in rows]
    own = next((i for i, r in enumerate(low) if "frequency_hz" in r and "level_dbv" in r), None)
    if own is not None:                 # another program may name its columns so too: this
        # one always writes the fundamental above them (R23-15)
        ours = any(r[0].startswith(("fundamental", TITLE.lower())) for r in low[:own])
        return low[own], own + 1, ours
    starts = [i for i, r in enumerate(rows) if sum(map(_is_number, r)) > 1]
    if not starts:
        raise ValueError("No spectrum in this file: no rows with a frequency and a level.")
    for i in starts:                    # names with "frequency" just above, or units between
        for k in (i - 1, i - 2):
            if k >= 0 and not any(map(_is_number, rows[k])) and any(map(_FREQ.search, low[k])):
                names = [" ".join(c) for c in zip_longest(*low[k:i], fillvalue="")]
                return names[1:] if names[0].strip() in ("*", "#") else names, i, False
    i = starts[0]
    return low[i - 1] if i and not any(map(_is_number, rows[i - 1])) else [], i, False


def _columns(names, n):
    """(frequency column, level column) from the column names, or else the first two."""
    if any(c in ("gain_db", "t_db") or c.startswith("phase_deg") for c in names):
        raise ValueError("This is a frequency response, not a spectrum: load it on the Bode or "
                         "the Feedback loop tab.")
    fi = next((i for i, c in enumerate(names) if _FREQ.search(c)), None)
    if fi is None and any(re.match(r"time|zeit|tijd|temps|t\b", c) for c in names):
        raise ValueError("This file has a time column and no frequency: it is not a spectrum.")
    li = next((i for i, c in enumerate(names) if i != fi and "phase" not in c
               and _LEVEL.search(c)), None)
    free = [i for i in range(max(n, 2)) if i not in (fi, li)
            and not (i < len(names) and "phase" in names[i])] + [0, 1]
    if fi is None:
        fi = free.pop(0)
    if li is None:
        li = free[0]
    name = names[li] if li < len(names) else ""
    other = None if re.search(_DB, name) else _LINEAR.search(name)
    if other or not re.search(_DB, name) and re.search(_VOLTS, name):
        # 'Amplitude (V), Level (dBV)': the column in dB (review DS23-5)
        li = next((i for i, c in enumerate(names) if i != fi and "phase" not in c
                   and re.search(_DB, c)), None)
        if li is None:
            raise ValueError(IN_VOLTS if re.search(_VOLTS, name) else
                             NOT_DB.format(other[0]))
    return fi, li


def _numbers(freqs, levels, delim):
    """The two columns as arrays, nan where a cell is no number. How the numbers are written
    is decided from the cells (bode_refs.number_format), and from the frequencies: those of a
    spectrum go up, so '500', '1.000', '1.500' are 500, 1000 and 1500 Hz."""
    freqs, levels = [_clean(c) for c in freqs], [_clean(c) for c in levels]
    cells = freqs + levels
    dec, dots, commas, values = False, False, False, False
    if any("," in c for c in cells):
        comma, point = _decimal_marks(c for c in cells if not _COMMA_GROUPED.fullmatch(c))
        dec = delim != "," or (comma and not point)
        dots, commas, values = number_format(cells, dec, levels)

    def read(col, dots, commas):
        out = np.full(len(col), np.nan)
        for i, c in enumerate(col):
            try:
                out[i] = float(c) if not dots else _number(c, dec, dots, commas)
            except ValueError:
                try:
                    out[i] = _number(c, dec, dots, commas)
                except ValueError:
                    pass
        return out

    def rising(f):
        f = f[np.isfinite(f)]
        return len(f) > 1 and bool(np.all(np.diff(f) >= 0))
    y = read(levels, dots, values)
    if dots and np.abs(y[np.isfinite(y)]).max(initial=0) > MAX_DB:
        dots, commas = False, True              # '-124.784' is no -124784 dB: a decimal point
        y = read(levels, False, False)
    f = read(freqs, dots, commas)
    if not rising(f):
        f = next((g for g in (read(freqs, True, commas), read(freqs, dots, True)) if rising(g)), f)
    return f, y


def _own_header(rows, delim, f, dbv):
    """The lines save() writes above the table (f, dbv)."""
    par = {r[0].strip(): r[1].strip() for r in rows if len(r) > 1}

    def num(name):
        s = _clean(par.get(name, ""))
        try:
            return _number(s, not ("." in s or delim == "," and s.count(",") > 1), False)
        except ValueError:
            return math.nan
    d = dict(stored=par.get(TITLE, ""),
             dut=[[k, par[k]] for k in ("# Device", "# Notes") if par.get(k)],
             ch={"CH1": 0, "CH2": 1}.get(par.get("Channel")),
             simulate={"yes": True, "no": False}.get(par.get("Simulated", "").lower()),
             f0=num("Fundamental frequency"), v1_dbv=num("Fundamental"))
    if not (math.isfinite(d["f0"]) and d["f0"] > 0 and math.isfinite(d["v1_dbv"])):
        raise ValueError("The fundamental's frequency and level above the table cannot be read.")
    acq = {key: num(name) for name, key, _ in _ACQ}
    if len(f):              # '48,000' and '1.500' alone may be 48000 and 1500: the table tells
        # (only these: a 20 Hz tone below a stronger 20 kHz one is 20 Hz; external review,
        # point 14). The line at the fundamental has about its level
        if re.fullmatch(r"\d{1,3}[.,]\d{3}", _clean(par["Fundamental frequency"])):
            near = [(dbv[np.argmin(np.abs(f - v))], v) for v in (d["f0"], 1e3 * d["f0"])]
            if abs(d["v1_dbv"]) > MAX_DB:                       # '-3.250' read as -3250
                d["f0"] = max(near, key=lambda q: q[0])[1]
            else:
                d["f0"] = min(near, key=lambda q: abs(q[0] - d["v1_dbv"]))[1]
        # … the sample rate against record length × bin width, since the table's top row can
        # be changed as well: '48828.125' saved as 48828125 made the rate fit it, and the
        # check of the frequencies against the rate passed (review DS20-3)
        rate = acq["df"] * acq["n"] * (1e3 if acq["n"] < 1000 else 1)     # '65,536', '64,000'
        k = next((k for k in (1, 1e3, 1e-3) if abs(k * acq["fs"] - rate) < 0.01 * rate), None)
        if k is None:
            k = 1e3 if abs(f.max() - 500 * acq["fs"]) < 5 * acq["fs"] else 1
        acq["fs"] *= k
    if par.get("Window") and all(math.isfinite(v) and v > 0 for v in acq.values()):
        keys = {v: k for k, v in ta.WINDOW_NAMES.items()}
        n = acq["fs"] / acq["df"]                      # '65,536' may read as 65.536
        n = round(next((v for v in (acq["n"], 1e3 * acq["n"]) if abs(v / n - 1) < 0.01), n))
        d.update(acq, n=n, df=acq["fs"] / n, window=keys.get(par["Window"], par["Window"]))
    return d
