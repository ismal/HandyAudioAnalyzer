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
import os
import xml.etree.ElementTree as ET

from PySide6.QtWidgets import (QAbstractSpinBox, QCheckBox, QComboBox, QDoubleSpinBox,
                               QLineEdit, QSpinBox, QWidget)

import app_info

try:
    from scope_tab import ValueSlider as OffsetSlider
except ImportError:                                  # pragma: no cover
    OffsetSlider = ()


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
        if name.startswith("_"):
            continue
        if isinstance(w, (list, tuple)):              # e.g. per-channel widgets: ch_range[0]
            for i, item in enumerate(w):
                add(f"{name}[{i}]", item)
        else:
            add(name, w)
    return out


def _get(w, kind):
    if kind == "bool":
        return w.isChecked()
    if kind == "choice":
        return w.currentText()
    if kind in ("int", "float"):
        return w.value()
    return w.text()


def _set(w, kind, text):
    if kind == "bool":
        w.setChecked(text.strip().lower() in ("1", "true", "yes"))
    elif kind == "choice":
        i = w.findText(text)
        if i < 0:
            i = w.findText("±" + text)           # older files: ranges written without ±
        if i >= 0:
            w.setCurrentIndex(i)
    elif kind == "int":
        w.setValue(int(float(text)))
    elif kind == "float":
        w.setValue(float(text))
    else:
        w.setText(text)
        try:
            w.editingFinished.emit()             # let the tab react as after typing
        except Exception:
            pass


def _tabs(window):
    t = window.tabs
    return [(t.tabText(i), t.widget(i)) for i in range(t.count())]


def snapshot(window):
    """All settings as {tab title: {name: value}} plus window state, for comparing."""
    snap = {title: {n: _get(w, k) for n, w, k in _widgets(tab)} for title, tab in _tabs(window)}
    snap["_window"] = {"tab": window.tabs.tabText(window.tabs.currentIndex())}
    return snap


def save(window, path):
    root = ET.Element(app_info.NAME, version=app_info.VERSION,
                      saved=datetime.datetime.now().isoformat(timespec="seconds"))
    ET.SubElement(root, "window", tab=window.tabs.tabText(window.tabs.currentIndex()),
                  width=str(window.width()), height=str(window.height()))
    for title, tab in _tabs(window):
        el = ET.SubElement(root, "tab", name=title)
        for name, w, kind in _widgets(tab):
            p = ET.SubElement(el, "param", name=name, type=kind)
            v = _get(w, kind)
            p.text = ("true" if v else "false") if kind == "bool" else \
                     repr(v) if kind == "float" else str(v)
    ET.indent(root)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


OLD_TAB_NAMES = {"THD": "FFT"}       # tabs renamed since: files saved before still load


def load(window, path):
    """Apply a settings file. Returns a list of entries that could not be applied."""
    root = ET.parse(path).getroot()
    if root.tag != app_info.NAME:
        raise ValueError(f"Not a {app_info.NAME} settings file.")
    tabs = dict(_tabs(window))
    problems = []
    for el in root.findall("tab"):
        tab = tabs.get(OLD_TAB_NAMES.get(el.get("name"), el.get("name")))
        if tab is None:
            continue
        widgets = {n: (w, k) for n, w, k in _widgets(tab)}
        for p in el.findall("param"):
            name = p.get("name")
            if name not in widgets:
                continue
            w, kind = widgets[name]
            try:
                _set(w, kind, p.text or "")
            except (ValueError, TypeError):
                problems.append(f"{el.get('name')} / {name}")
    win = root.find("window")
    if win is not None:
        titles = [t for t, _ in _tabs(window)]
        shown = OLD_TAB_NAMES.get(win.get("tab"), win.get("tab"))
        if shown in titles:
            window.tabs.setCurrentIndex(titles.index(shown))
        try:
            window.resize(int(win.get("width")), int(win.get("height")))
        except (TypeError, ValueError):
            pass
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


def default_folder():
    docs = os.path.join(os.path.expanduser("~"), "Documents")
    return os.path.join(docs if os.path.isdir(docs) else os.path.expanduser("~"), app_info.NAME)


def suggested_name():
    return os.path.join(default_folder(),
                        f"settings_{datetime.datetime.now():%Y-%m-%d_%H%M}.xml")
