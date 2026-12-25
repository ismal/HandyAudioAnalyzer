"""Save and restore all user settings of the main window as XML.

Every input widget a tab keeps as an attribute (combo boxes, text fields, spin boxes,
check boxes, the offset slider) is stored under the tab's title and the attribute name:

    <HandyAudioAnalyzer version="0.1" saved="2026-12-13T15:30:00">
      <window tab="Bode plot" width="1250" height="800"/>
      <tab name="Bode plot">
        <param name="fstart" type="text">10</param>
        <param name="points" type="int">9</param>
        ...
      </tab>
    </HandyAudioAnalyzer>

Unknown or missing entries are ignored when loading, so files stay usable when the
program gains or loses settings.
"""

import datetime
import errno
import math
import os
import re
import xml.etree.ElementTree as ET

from PySide6.QtWidgets import (QAbstractSpinBox, QCheckBox, QComboBox, QDoubleSpinBox,
                               QLineEdit, QSpinBox, QWidget)

import app_info

try:
    from scope_tab import ValueSlider as OffsetSlider
except ImportError:                                  # pragma: no cover
    OffsetSlider = ()


# never saved or restored: a run that starts simulated would give results that look real
NOT_SAVED = {"simulate"}

# characters XML 1.0 does not allow: C0 controls other than tab, LF and CR (Word's manual
# line break U+000B pasted into Device or Notes), lone surrogates, U+FFFE/U+FFFF.
# ElementTree writes them as they are and then can't read the file back, so every
# setting, the generator limit included, fell back to the defaults (review SH10-1)
_XML_BAD = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
# the same in the bytes of a UTF-8 file written before: raw C0 bytes, U+FFFE/U+FFFF and
# encoded surrogates, and character references to any of them (a surrogate was written
# as '&#55296;')
_XML_BAD_BYTES = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f]|\xef\xbf[\xbe\xbf]"
                            rb"|\xed[\xa0-\xbf][\x80-\xbf]|&#(x[0-9a-fA-F]+|[0-9]+);")


def _xml_safe(text):
    """`text` with the characters XML can't hold replaced by a space (review SH10-1)."""
    return _XML_BAD.sub(" ", text)


def _xml_char_ok(cp):
    return (cp in (0x9, 0xA, 0xD) or 0x20 <= cp <= 0xD7FF or 0xE000 <= cp <= 0xFFFD
            or 0x10000 <= cp <= 0x10FFFF)


def _repair_bytes(data):
    """The bytes of a settings file with the characters XML can't hold replaced by a space;
    valid character references are kept."""
    def repl(m):
        ref = m.group(1)
        if ref is None:
            return b" "
        try:
            cp = int(ref[1:], 16) if ref[:1] == b"x" else int(ref)
        except ValueError:                    # thousands of digits
            return b" "
        return m.group(0) if _xml_char_ok(cp) else b" "
    return _XML_BAD_BYTES.sub(repl, data)


def _parse(path):
    """The root element of a settings file. A file written before SH10-1 with a control
    character in a text field is read with those characters replaced by a space, so the
    limits saved in it come back instead of the defaults."""
    try:
        return ET.parse(path).getroot()
    except ET.ParseError as e:
        with open(path, "rb") as fh:
            data = fh.read()
        fixed = _repair_bytes(data)
        if fixed == data:
            raise
        try:
            return ET.fromstring(fixed)
        except ET.ParseError:
            raise e from None                 # broken in some other way: the first error


def _kind(w):
    if isinstance(w, OffsetSlider) if OffsetSlider else False:
        return "float"
    if isinstance(w, QCheckBox):
        return "bool"
    if isinstance(w, QComboBox):
        return "choice"
    if isinstance(w, QDoubleSpinBox):
        return "float"
    if isinstance(w, QSpinBox):
        return "int"
    if isinstance(w, QLineEdit):
        return None if w.isReadOnly() else "text"
    return None


def _widgets(tab):
    """(name, widget, kind) for the tab's input widgets, in a stable order."""
    out = []

    def add(name, w):
        if not isinstance(w, QWidget):
            return
        if isinstance(w, QAbstractSpinBox) and w.isReadOnly():
            return
        k = _kind(w)
        if k:
            out.append((name, w, k))

    for name, w in vars(tab).items():
        if name.startswith("_") or name in NOT_SAVED:
            continue
        if isinstance(w, (list, tuple)):              # e.g. per-channel widgets: ch_range[0]
            for i, item in enumerate(w):
                add(f"{name}[{i}]", item)
        elif isinstance(w, dict):                     # e.g. the Show boxes: show_q[thd]
            for key, item in w.items():
                add(f"{name}[{key}]", item)
        else:
            add(name, w)
    return out


def _get(w, kind):
    if kind == "bool":
        return w.isChecked()
    if kind == "choice":
        # an editable box whose tab uses typed text only once it is committed (Enter or
        # leaving the field: the Amplifier tab's Load) names that text in "committedText":
        # Ctrl+S during typing stores the value in use, not the half-typed one (SH10-6)
        if w.isEditable():
            committed = w.property("committedText")
            if isinstance(committed, str):
                return committed
        return w.currentText()
    if kind in ("int", "float"):
        return w.value()
    return w.text()


def _truth(text):
    return text.strip().lower() in ("1", "true", "yes")


def _set(w, kind, text):
    """Apply one value. Returns None, or a note when the value could not be applied as it
    is (not in the list, or outside the allowed range and so limited)."""
    if kind == "bool":
        w.setChecked(_truth(text))
    elif kind == "choice":
        i = w.findText(text)
        if i < 0:
            i = w.findText("±" + text)           # older files: ranges written without ±
        if i >= 0:
            w.setCurrentIndex(i)
        elif w.isEditable():                     # a value typed by hand (time span, load)
            w.setCurrentText(text)
        else:
            return f"“{text}” is not one of the choices; kept “{w.currentText()}”"
        if w.isEditable():                       # let the tab react as after typing
            le = w.lineEdit()
            if le is not None:
                le.editingFinished.emit()
    elif kind in ("int", "float"):
        f = float(text)
        if not math.isfinite(f):                 # "inf", "nan", 1e999, a 5000-digit number
            raise ValueError(text)
        wanted = int(f) if kind == "int" else f
        lo, hi = getattr(w, "minimum", None), getattr(w, "maximum", None)
        if callable(lo) and callable(hi):
            lo_v, hi_v = lo(), hi()
        else:
            # ValueSlider (kind float) has no minimum()/maximum(): its QSlider counts steps
            slider, step = getattr(w, "slider", None), getattr(w, "STEP", None)
            lo_v, hi_v = ((slider.minimum() * step, slider.maximum() * step)
                          if slider is not None and step else (None, None))
        want = wanted
        clamped = False
        if lo_v is not None:
            # inside the widget's own range: a huge integer would otherwise raise
            # OverflowError in setValue instead of being limited with a note (SH5-1)
            want = min(max(want, lo_v), hi_v)
            clamped = want != wanted
        w.setValue(want)
        # a value inside the range that the widget quantises to its step (ValueSlider
        # 0.01 V, a spin box's decimals) is applied as the nearest step, not out of range
        if clamped and abs(w.value() - wanted) > 1e-9 * max(1.0, abs(wanted)):
            rng = (f" outside {lo_v:g} … {hi_v:g};" if lo_v is not None
                   else " out of range;")
            return f"{wanted:g} is{rng} set to {w.value():g}"
    else:
        w.setText(text)
        try:
            w.editingFinished.emit()             # let the tab react as after typing
        except Exception:
            pass


def _tabs(window):
    t = window.tabs
    return [(t.tabText(i), t.widget(i)) for i in range(t.count())]


def _user_values(window):
    """Values a running test sequence has set only for its step: {id(widget): user's value}."""
    fn = getattr(getattr(window, "seq", None), "temporary_values", None)
    try:
        return fn() if fn is not None else {}
    except Exception:
        return {}


def snapshot(window):
    """All settings as {tab title: {name: value}} plus window state, for comparing."""
    tmp = _user_values(window)
    snap = {title: {n: tmp.get(id(w), _get(w, k)) for n, w, k in _widgets(tab)}
            for title, tab in _tabs(window)}
    snap["_window"] = {"tab": window.tabs.tabText(window.tabs.currentIndex())}
    return snap


# a file beside the old one is not allowed (rights), or its longer name is not
_NO_NEW_FILE = (errno.EACCES, errno.EPERM, errno.EROFS, errno.ENOENT, errno.ENAMETOOLONG,
                errno.EINVAL)


def write_whole(path, write):
    """Write a file with write(file name) so that a write that fails half way (full disk,
    power loss) leaves the old file as it was, with the limits in it (review SH19-3): into a
    new file beside it, which then takes its place. Also for the Bode calibration and the
    Distortion tab's CSV. When the old file can only be written over and that fails half way,
    the new one stays beside it and the message names it (external review, point 15)."""
    # a link stays a link: its target is the file replaced
    dest = os.path.realpath(path) if os.path.islink(path) else path
    # a name of its own for every save: one kept after a failed save is the only complete copy
    # (R23-14)
    for k in range(1000):
        tmp = f"{dest}.{os.getpid()}{f'-{k}' if k else ''}.tmp"
        try:
            open(tmp, "xb").close()
            break
        except FileExistsError:
            continue
        except OSError as e:
            if e.errno not in _NO_NEW_FILE:
                e.filename = path       # the user's file, not the one beside it
                raise
            write(path)                 # no new file allowed here: only the old way is left
            return
    else:
        raise OSError(errno.EEXIST, "Too many .tmp files beside it: delete them", path)
    keep = False
    try:
        write(tmp)
        try:
            with open(tmp, "r+b") as fh:
                os.fsync(fh.fileno())   # on the disk before the old file goes
        except OSError:                 # some network drives cannot do this
            pass
        try:
            os.replace(tmp, dest)
        except OSError:
            # refused, e.g. a sync program holds the old file open: written over it, now
            # that the new content is known to be complete
            with open(tmp, "rb") as fh:
                data = fh.read()
            with open(dest, "r+b" if os.path.exists(dest) else "wb") as fh:
                try:                    # opened: from here on the old content goes
                    fh.write(data)
                    fh.truncate()
                    fh.flush()
                except OSError as e:
                    keep = True
                    raise OSError(e.errno, f"{e.strerror or e}. The file may be incomplete now; "
                                  f"the new version is complete in {tmp}", path) from e
    except OSError as e:
        if e.filename is not None:
            e.filename = path           # the user's file, as above
        raise
    finally:
        if not keep:
            try:
                os.remove(tmp)
            except OSError:             # it has taken the old file's place
                pass


def save(window, path):
    root = ET.Element(app_info.NAME, version=app_info.VERSION,
                      saved=datetime.datetime.now().isoformat(timespec="seconds"))
    ET.SubElement(root, "window",
                  tab=_xml_safe(window.tabs.tabText(window.tabs.currentIndex())),
                  width=str(window.width()), height=str(window.height()))
    tmp = _user_values(window)
    for title, tab in _tabs(window):
        el = ET.SubElement(root, "tab", name=_xml_safe(title))
        for name, w, kind in _widgets(tab):
            p = ET.SubElement(el, "param", name=name, type=kind)
            v = tmp.get(id(w), _get(w, kind))
            # a control character pasted into a text field must not make the file
            # unreadable (review SH10-1)
            p.text = _xml_safe(("true" if v else "false") if kind == "bool" else
                               repr(v) if kind == "float" else str(v))
    ET.indent(root)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    write_whole(path, lambda file: ET.ElementTree(root).write(file, encoding="utf-8",
                                                              xml_declaration=True))


OLD_TAB_NAMES = {"THD": "FFT"}       # tabs renamed since: files saved before still load


def load(window, path):
    """Apply a settings file. Returns a list of entries that could not be applied."""
    root = _parse(path)                       # also a file with control characters (SH10-1)
    if root.tag != app_info.NAME:
        raise ValueError(f"Not a {app_info.NAME} settings file.")
    tabs = dict(_tabs(window))
    problems = []
    for el in root.findall("tab"):
        tab = tabs.get(OLD_TAB_NAMES.get(el.get("name"), el.get("name")))
        if tab is None:
            continue
        widgets = {n: (w, k) for n, w, k in _widgets(tab)}
        boxes = {}
        for p in el.findall("param"):
            name = p.get("name")
            if name not in widgets:
                continue
            w, kind = widgets[name]
            if kind == "bool":
                boxes[name] = (w, p.text or "")
            try:
                note = _set(w, kind, p.text or "")
            except (ValueError, TypeError, OverflowError):
                # one bad value must not abort the rest of the load (review SH5-1)
                problems.append(f"{el.get('name')} / {name}: “{p.text}” is not a valid value")
                continue
            if note:
                problems.append(f"{el.get('name')} / {name}: {note}")
        # a box that another one held back takes its value now that the other has its own:
        # the Oscilloscope keeps one channel on, so CH1 stayed on until CH2 was (SH19-5)
        for w, text in boxes.values():
            if w.isChecked() != _truth(text):
                _set(w, "bool", text)
    win = root.find("window")
    if win is not None:
        titles = [t for t, _ in _tabs(window)]
        shown = OLD_TAB_NAMES.get(win.get("tab"), win.get("tab"))
        if shown in titles:
            window.tabs.setCurrentIndex(titles.index(shown))
        try:
            w, h = int(win.get("width")), int(win.get("height"))
        except (TypeError, ValueError):
            w = h = 0
        # a corrupted size (huge, negative) is ignored instead of overflowing Qt (SH5-1)
        if 0 < w <= 65535 and 0 < h <= 65535:
            window.resize(w, h)
    return problems


def apply_snapshot(window, snap):
    """Restore a snapshot() (used for Reset to defaults)."""
    tabs = dict(_tabs(window))
    for title, values in snap.items():
        tab = tabs.get(title)
        if tab is None:
            continue
        widgets = {n: (w, k) for n, w, k in _widgets(tab)}
        for name, v in values.items():
            if name in widgets:
                w, kind = widgets[name]
                _set(w, kind, ("true" if v else "false") if kind == "bool" else str(v))


def _documents():
    """The user's Documents folder, also when Windows has moved it (to OneDrive, or another
    drive): Qt asks Windows for the known folder. Falls back to ~/Documents, then ~."""
    try:
        from PySide6.QtCore import QStandardPaths
        docs = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
        if docs and os.path.isdir(docs):
            docs = os.path.normpath(docs)
            return docs
    except Exception:
        pass
    docs = os.path.join(os.path.expanduser("~"), "Documents")
    return docs if os.path.isdir(docs) else os.path.expanduser("~")


def default_folder():
    return os.path.join(_documents(), app_info.NAME)


def suggested_name():
    return os.path.join(default_folder(),
                        f"settings_{datetime.datetime.now():%Y-%m-%d_%H%M}.xml")
