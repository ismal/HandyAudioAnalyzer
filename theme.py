"""
Light / dark themes for the HS3 analyzer.

Tabs are written with light-theme colours (white plots, #1f77b4 CH1, #d62728 CH2 …).
Instead of every tab knowing about themes, this module translates colours centrally:

* it hooks the few pyqtgraph calls that set colours (PlotDataItem.setData / setPen /
  setSymbolPen / setSymbolBrush / setFillBrush, InfiniteLine.setPen, TextItem.setColor,
  BarGraphItem.setOpts) and QWidget.setStyleSheet;
* each hooked call remembers the colour the tab asked for and applies its counterpart in
  the active theme (DARK_MAP), so items created or recoloured later follow the theme too;
* switching theme re-applies every remembered colour, so going back to light restores
  the original colours exactly.

Call `install()` once before any tab is created, then `ThemeManager(app)` and
`manager.add_menu(menubar)`.

Dark theme = variant C "lab instrument": blue-grey, darker plot area, yellow CH1 /
gain, cyan CH2 / phase, as on most bench oscilloscopes.
"""

import re

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QPointF, QRect, QSettings, Qt, Signal
from PySide6.QtGui import QActionGroup, QBrush, QColor, QPainter, QPalette, QPen
from PySide6.QtWidgets import QApplication, QLabel, QProgressBar, QWidget

LIGHT = dict(
    name="light",
    window="#F3F4F6", panel="#FFFFFF", base="#FFFFFF", plot="#FFFFFF",
    border="#D0D7DE", text="#1F2328", muted="#57606A", accent="#2F81F7",
    axis="#000000", highlight_text="#FFFFFF",
)
DARK = dict(
    name="dark",
    window="#232830", panel="#2A3039", base="#171B21", plot="#12161B",
    border="#38404B", text="#D8DEE6", muted="#8C96A3", accent="#3FB6C9",
    axis="#AEB7C2", highlight_text="#0E1116", tab_selected="#F5A623",
)
THEMES = {"light": LIGHT, "dark": DARK}

# light-theme colour used in the tabs -> dark-theme counterpart
DARK_MAP = {
    "#1f77b4": "#f2c94c",   # CH1 / gain / spectrum: yellow
    "#d62728": "#56ccf2",   # CH2 / phase / harmonics: cyan
    "#2ca02c": "#6fcf97",   # green (ref 1, fundamental marker, generator ON, triggered)
    "#1e7a1e": "#2f9e5a",   # generator ON border
    "#ff7f0e": "#f2994a",   # ref 2
    "#9467bd": "#c792ea",   # ref 3
    "#8c564b": "#e0a47a",   # ref 4
    "#b8860b": "#ff9f43",   # trigger level / waiting state
    "#cc0000": "#ff6b6b",   # error text
    "#333333": "#d8dee6",   # dark text -> light text
    "#444444": "#b5bfcc",
    "#555555": "#8c96a3",   # secondary text
    "#888888": "#6b7684",
    "#aaaaaa": "#4f5966",
    "#bbbbbb": "#4a5462",   # near-noise bars
    "#d9d9d9": "#3a4350",   # generator OFF button
    "#d0d7de": "#38404b",   # tile border
    "#f6f8fa": "#2a3039",   # tile background
    "#b35900": "#ff9f43",   # warnings / hints (Distortion tab)
    "#666666": "#9aa4b1",
    "#999999": "#6b7684",
    "#aab4c0": "#4f5966",   # pale "not found" bars
    "#d5dde6": "#2f3743",
    "#000000": "#d8dee6",   # black -> text
    "#202020": "#ffffff",   # oscilloscope X-cursor: dark grey -> white
}
# CSS only: white in a background declaration is the light plot and becomes the dark plot
# background. Foregrounds (map_qcolor / map_pen, colour/background: white) are not mapped:
# a colour the user picked as white (a reference's swatch and curve) must stay white in
# the dark theme too.
CSS_MAP = {**DARK_MAP, "#ffffff": DARK["plot"]}
_NAMED = {"w": "#ffffff", "white": "#ffffff", "k": "#000000", "black": "#000000"}
_BG_PROPS = {"background", "background-color", "selection-background-color",
             "alternate-background-color"}

_active = LIGHT


def current():
    return _active


# --------------------------------------------------------------------------- #
# colour translation
# --------------------------------------------------------------------------- #
def _norm(hexstr):
    h = hexstr.lower()
    if len(h) == 4:                                    # #abc -> #aabbcc
        h = "#" + "".join(ch * 2 for ch in h[1:])
    return h


def breakable(path):
    """A file path a word-wrapped label can break: a zero-width space after each folder
    separator (Qt only breaks lines at spaces and the like, so a long path ran off the
    side of the status line)."""
    return str(path).replace("\\", "\\\u200b").replace("/", "/\u200b")


def saved_status(label, path, what="Saved"):
    """'Saved <path>' in a status label, wrapping at the folders; the full path as tooltip."""
    label.setText(f"{what} {breakable(path)}")
    label.setToolTip(str(path))


def map_color(hexstr):
    """'#rrggbb' as the active theme shows it."""
    if _active is LIGHT:
        return hexstr
    return DARK_MAP.get(_norm(hexstr), hexstr)


def css_literal_color(color):
    """A user-chosen colour for a style sheet: mapped with the theme as usual, but white
    is written as rgb(...) so map_css cannot mistake it for a light-theme plot background
    (a white reference swatch stays white in the dark theme)."""
    c = QColor(color)
    if c.isValid() and c.name().lower() == "#ffffff":
        return f"rgb({c.red()}, {c.green()}, {c.blue()})"
    return color if isinstance(color, str) else c.name()


def map_qcolor(c):
    if _active is LIGHT or c is None:
        return c
    new = DARK_MAP.get(c.name().lower())
    if new is None:
        return c
    out = QColor(new)
    out.setAlpha(c.alpha())
    return out


def map_pen(v):
    if v is None:
        return None
    p = QPen(pg.mkPen(v))
    p.setColor(map_qcolor(p.color()))
    return p


def map_brush(v):
    if v is None:
        return None
    b = QBrush(pg.mkBrush(v))
    b.setColor(map_qcolor(b.color()))
    return b


# dark-theme colour -> the light-theme colour it was made from (the first, where two map to
# the same); white is left out: a white foreground colour is user-chosen and stays white
_LIGHT_OF = {}
for _light, _dark in DARK_MAP.items():
    _LIGHT_OF.setdefault(_dark.lower(), _light)
_LIGHT_OF.pop("#ffffff", None)
_HEX_STR_RE = re.compile(r"#[0-9a-fA-F]{6}|#[0-9a-fA-F]{3}")


def _light_original(value):
    """A colour given to a hooked setter, normalised to its light-theme original when the
    dark theme is active: tabs that call map_color() before passing a colour (e.g.
    StepTab._draw_refs) handed over the already-dark colour, which was remembered as the
    original and so stayed dark after switching back to light (SH7-3). Only applied while
    dark, so a colour chosen in the light theme is never remapped; white is kept as is."""
    if _active is LIGHT or value is None:
        return value
    if isinstance(value, list):
        return [_light_original(v) for v in value]
    if isinstance(value, tuple) and len(value) in (3, 4) and \
            all(isinstance(v, int) for v in value):
        c = QColor(*value)
        light = _LIGHT_OF.get(c.name().lower())
        if light is None:
            return value
        lc = QColor(light)
        lc.setAlpha(c.alpha())
        return ((lc.red(), lc.green(), lc.blue(), lc.alpha()) if len(value) == 4
                else (lc.red(), lc.green(), lc.blue()))
    if isinstance(value, QPen):
        c = value.color()
        light = _LIGHT_OF.get(c.name().lower())
        if light is None:
            return value
        p = QPen(value)
        col = QColor(light)
        col.setAlpha(c.alpha())
        p.setColor(col)
        return p
    if isinstance(value, QBrush):
        c = value.color()
        light = _LIGHT_OF.get(c.name().lower())
        if light is None:
            return value
        b = QBrush(value)
        col = QColor(light)
        col.setAlpha(c.alpha())
        b.setColor(col)
        return b
    if isinstance(value, QColor):
        light = _LIGHT_OF.get(value.name().lower())
        if light is None:
            return value
        out = QColor(light)
        out.setAlpha(value.alpha())
        return out
    if isinstance(value, str):
        s = value.strip()
        if _HEX_STR_RE.fullmatch(s):
            light = _LIGHT_OF.get(_norm(s))
            if light is not None:
                return light
    return value


_HEX_RE = re.compile(r"#[0-9a-fA-F]{6}(?![0-9a-fA-F])|#[0-9a-fA-F]{3}(?![0-9a-fA-F])")
_NAME_RE = re.compile(r"(?P<colon>:)\s*(?P<name>white|black)\b", re.I)


def _css_property(css, pos):
    """The property name of the declaration whose value contains `pos` (None if outside
    one)."""
    i = pos
    while i > 0:
        ch = css[i - 1]
        if ch in ";{}":
            return None
        if ch == ":":
            j = i - 1
            while j > 0 and (css[j - 1].isalnum() or css[j - 1] in "-_"):
                j -= 1
            return css[j:i - 1].strip().lower() or None
        i -= 1
    return None


def map_css(css):
    if _active is LIGHT or not css:
        return css

    def hex_sub(m):
        token = m.group(0)
        key = _norm(token)
        if key == "#ffffff":
            if _css_property(css, m.start()) in _BG_PROPS:
                return _active["plot"]
            return token
        return DARK_MAP.get(key, token)

    def name_sub(m):
        name = m.group("name").lower()
        if name == "black":
            return m.group("colon") + " " + DARK_MAP["#000000"]
        if _css_property(css, m.start("name")) in _BG_PROPS:
            return m.group("colon") + " " + _active["plot"]
        return m.group(0)

    css = _HEX_RE.sub(hex_sub, css)
    return _NAME_RE.sub(name_sub, css)


# --------------------------------------------------------------------------- #
# hooks
# --------------------------------------------------------------------------- #
_PEN_KEYS = ("pen", "shadowPen", "symbolPen")
_BRUSH_KEYS = ("symbolBrush", "fillBrush", "brush")
_orig = {}
_installed = False


def _remember(item, key, value):
    if not hasattr(item, "_theme_orig"):
        item._theme_orig = {}
    item._theme_orig[key] = value


def _mapped(key, value):
    # None means "no pen / brush" (e.g. a hidden line): keep it None
    if value is None:
        return None
    # one pen / brush per point (e.g. hollow symbols for upper limits): map each. A tuple
    # stays one colour, (r, g, b)
    if isinstance(value, list) and key in _PEN_KEYS + _BRUSH_KEYS:
        return [_mapped(key, v) for v in value]
    if key in _PEN_KEYS or key == "pens":
        return [map_pen(v) for v in value] if key == "pens" else map_pen(value)
    if key == "brushes":
        return [map_brush(v) for v in value]
    return map_brush(value)


PLOT_TOP_MARGIN = 18         # pixels above every plot's axes
PLOT_LEFT_MARGIN = 10        # pixels left of every plot's axis title
Y_LABEL_GAP = 6              # pixels between a vertical axis title and its tick labels


def _place_y_label(ax):
    """Put a left / right axis title just outside its widest tick label. pyqtgraph puts it at
    the outer edge of the axis, and most plots fix that width (55-70 px, so stacked plots line
    up): with short tick labels the title then sat far from the numbers it names."""
    lab = getattr(ax, "label", None)
    if lab is None or ax.orientation not in ("left", "right") or not lab.isVisible():
        return
    st = ax.style
    reach = max(0, st["tickLength"]) + st["tickTextOffset"][0] + \
        (ax.textWidth if st["showValues"] else 0) + Y_LABEL_GAP
    w, h = ax.size().width(), lab.boundingRect().height()
    x = max(0.0, w - reach - h) if ax.orientation == "left" else min(w - h, reach)
    lab.setPos(QPointF(x, lab.pos().y()))


def install():
    """Patch the colour-setting calls. Call once, before tabs are built."""
    global _installed
    if _installed:
        return
    _installed = True
    PDI, IL, TI, BGI = pg.PlotDataItem, pg.InfiniteLine, pg.TextItem, pg.BarGraphItem
    SC = pg.ScatterPlotItem
    _orig.update(setData=PDI.setData, setPen=PDI.setPen, setSymbolPen=PDI.setSymbolPen,
                 setSymbolBrush=PDI.setSymbolBrush, setFillBrush=PDI.setFillBrush,
                 il_setPen=IL.setPen, il_setHoverPen=IL.setHoverPen,
                 ti_setColor=TI.setColor, bgi_setOpts=BGI.setOpts,
                 sc_setData=SC.setData, sc_setPen=SC.setPen, sc_setBrush=SC.setBrush,
                 setStyleSheet=QWidget.setStyleSheet)

    def setData(self, *args, **kw):
        for k in _PEN_KEYS + _BRUSH_KEYS:
            if k in kw:
                # None is a removal too (a hidden line or cleared brush): remember it so
                # a theme switch does not bring the old pen back (SH7-7)
                v = _light_original(kw[k])
                # PlotDataItem.setData treats 'brush' as an alias of 'fillBrush'
                _remember(self, "fillBrush" if k == "brush" else k, v)
                kw[k] = _mapped(k, v)
        return _orig["setData"](self, *args, **kw)

    def single(name, key):
        def f(self, *args, **kw):
            v = args[0] if len(args) == 1 and not kw else (pg.mkPen(*args, **kw) if key in _PEN_KEYS
                                                           else pg.mkBrush(*args, **kw))
            v = _light_original(v)
            _remember(self, key, v)
            return _orig[name](self, None if v is None else _mapped(key, v))
        return f

    def il_setPen(self, *args, **kw):
        v = _light_original(pg.mkPen(*args, **kw))
        _remember(self, "il_pen", v)
        return _orig["il_setPen"](self, map_pen(v))

    def il_setHoverPen(self, *args, **kw):
        # the pen while the mouse is on the line or drags it: without this, a line set up
        # in light-theme colours turned dark while it was dragged in the dark theme
        v = _light_original(pg.mkPen(*args, **kw))
        _remember(self, "il_hover", v)
        return _orig["il_setHoverPen"](self, map_pen(v))

    def ti_setColor(self, color):
        color = _light_original(color)
        _remember(self, "color", color)
        return _orig["ti_setColor"](self, map_qcolor(pg.mkColor(color)))

    def bgi_setOpts(self, **opts):
        for k in ("pen", "pens", "brush", "brushes"):
            if k in opts:
                v = _light_original(opts[k])
                _remember(self, k, v)
                opts[k] = _mapped(k, v)
        return _orig["bgi_setOpts"](self, **opts)

    def _sc_is_list(v):
        # like pyqtgraph's own setPen/setBrush: only a list/array is per-point; a tuple
        # like (200, 200, 200) is one RGB colour
        return isinstance(v, (list, np.ndarray))

    def _sc_map_spots(spots):
        orig = []
        mapped = []
        for sp in spots:
            os_ = dict(sp)
            if os_.get("pen") is not None:
                os_["pen"] = _light_original(os_["pen"])
            if os_.get("brush") is not None:
                os_["brush"] = _light_original(os_["brush"])
            orig.append(os_)
            ms = dict(os_)
            if ms.get("pen") is not None:
                ms["pen"] = map_pen(pg.mkPen(ms["pen"]))
            if ms.get("brush") is not None:
                ms["brush"] = map_brush(pg.mkBrush(ms["brush"]))
            mapped.append(ms)
        return orig, mapped

    def sc_setData(self, *args, **kw):
        o = getattr(self, "_theme_orig", None)
        if o:
            for k in ("sc_pens", "sc_brushes", "sc_spots"):
                o.pop(k, None)
        if len(args) == 1 and isinstance(args[0], (list, tuple)) and \
                args[0] and isinstance(args[0][0], dict):
            orig, mapped = _sc_map_spots(args[0])
            _remember(self, "sc_spots", orig)
            args = (mapped,) + args[1:]
        elif kw.get("spots"):
            orig, mapped = _sc_map_spots(kw["spots"])
            _remember(self, "sc_spots", orig)
            kw["spots"] = mapped
        for k, mapper, key in (("hoverPen", map_pen, "sc_hoverPen"),
                               ("hoverBrush", map_brush, "sc_hoverBrush")):
            if k in kw:
                v = _light_original(kw[k])
                _remember(self, key, v)
                kw[k] = mapper(v)
        return _orig["sc_setData"](self, *args, **kw)

    def sc_setPen(self, *args, **kw):
        ctrl = {k: kw.pop(k) for k in ("update", "dataSet", "mask") if k in kw}
        if len(args) == 1 and _sc_is_list(args[0]):
            orig = [_light_original(v) for v in args[0]]
            _remember(self, "sc_pens", orig)
            return _orig["sc_setPen"](self, [map_pen(v) for v in orig], **kw, **ctrl)
        if len(args) == 1 and args[0] is None and not kw:
            _remember(self, "sc_pen", None)
            return _orig["sc_setPen"](self, None, **ctrl)
        v = _light_original(pg.mkPen(*args, **kw))
        _remember(self, "sc_pen", v)
        return _orig["sc_setPen"](self, map_pen(v), **ctrl)

    def sc_setBrush(self, *args, **kw):
        ctrl = {k: kw.pop(k) for k in ("update", "dataSet", "mask") if k in kw}
        if len(args) == 1 and _sc_is_list(args[0]):
            orig = [_light_original(v) for v in args[0]]
            _remember(self, "sc_brushes", orig)
            return _orig["sc_setBrush"](self, [map_brush(v) for v in orig], **kw, **ctrl)
        if len(args) == 1 and args[0] is None and not kw:
            _remember(self, "sc_brush", None)
            return _orig["sc_setBrush"](self, None, **ctrl)
        v = _light_original(pg.mkBrush(*args, **kw))
        _remember(self, "sc_brush", v)
        return _orig["sc_setBrush"](self, map_brush(v), **ctrl)

    def setStyleSheet(self, css):
        self.setProperty("_themeCss", css)
        return _orig["setStyleSheet"](self, map_css(css))

    def label_setText(self, text):
        # rich text with inline colours, e.g. "<td style='color:#1f77b4'>CH1</td>"
        if "<" in text and "#" in text:
            self.setProperty("_themeText", text)
            text = map_css(text)
        elif self.property("_themeText") is not None:
            self.setProperty("_themeText", None)
        return _orig["label_setText"](self, text)

    # room above every plot, so the top tick label and markers are not on the edge
    _orig["pi_init"] = pg.PlotItem.__init__

    def pi_init(self, *args, **kw):
        _orig["pi_init"](self, *args, **kw)
        l, t, r, b = self.layout.getContentsMargins()
        self.layout.setContentsMargins(max(l, PLOT_LEFT_MARGIN), max(t, PLOT_TOP_MARGIN), r, b)

    pg.PlotItem.__init__ = pi_init

    # vertical axis titles next to their tick labels; they follow the tick labels' width
    AX = pg.AxisItem
    _orig.update(ax_resize=AX.resizeEvent, ax_maxtext=AX._updateMaxTextSize)

    def ax_resize(self, ev=None):
        _orig["ax_resize"](self, ev)
        _place_y_label(self)

    def ax_maxtext(self, x):
        before = self.textWidth
        _orig["ax_maxtext"](self, x)
        if self.textWidth != before:
            _place_y_label(self)

    AX.resizeEvent = ax_resize
    AX._updateMaxTextSize = ax_maxtext

    _orig["pb_paint"] = QProgressBar.paintEvent
    QProgressBar.paintEvent = _pb_paint
    PDI.setData = setData
    PDI.setPen = single("setPen", "pen")
    PDI.setSymbolPen = single("setSymbolPen", "symbolPen")
    PDI.setSymbolBrush = single("setSymbolBrush", "symbolBrush")
    PDI.setFillBrush = single("setFillBrush", "fillBrush")
    SC.setData = sc_setData
    SC.setPen = sc_setPen
    SC.setBrush = sc_setBrush
    IL.setPen = il_setPen
    IL.setHoverPen = il_setHoverPen
    TI.setColor = ti_setColor
    BGI.setOpts = bgi_setOpts
    QWidget.setStyleSheet = setStyleSheet
    _orig["label_setText"] = QLabel.setText
    QLabel.setText = label_setText


def _restyle_item(item):
    o = getattr(item, "_theme_orig", None)
    if not o:
        return
    if isinstance(item, pg.PlotDataItem):
        for k, v in o.items():
            if k in item.opts:
                item.opts[k] = _mapped(k, v)
        item.updateItems(styleUpdate=True)
    elif isinstance(item, pg.InfiniteLine):
        if "il_pen" in o:
            _orig["il_setPen"](item, map_pen(o["il_pen"]))
        if "il_hover" in o:
            _orig["il_setHoverPen"](item, map_pen(o["il_hover"]))
    elif isinstance(item, pg.TextItem) and "color" in o:
        _orig["ti_setColor"](item, map_qcolor(pg.mkColor(o["color"])))
    elif isinstance(item, pg.BarGraphItem):
        _orig["bgi_setOpts"](item, **{k: _mapped(k, v) for k, v in o.items()})
    elif isinstance(item, pg.ScatterPlotItem):
        if "sc_pen" in o:
            op = o["sc_pen"]
            _orig["sc_setPen"](item, None if op is None else map_pen(op))
        if "sc_brush" in o:
            ob = o["sc_brush"]
            _orig["sc_setBrush"](item, None if ob is None else map_brush(ob))
        if "sc_pens" in o and len(o["sc_pens"]) == len(item.data):
            _orig["sc_setPen"](item, [map_pen(v) for v in o["sc_pens"]])
        if "sc_brushes" in o and len(o["sc_brushes"]) == len(item.data):
            _orig["sc_setBrush"](item, [map_brush(v) for v in o["sc_brushes"]])
        if "sc_spots" in o and len(o["sc_spots"]) == len(item.data):
            for i, sp in enumerate(o["sc_spots"]):
                if sp.get("pen") is not None:
                    item.data["pen"][i] = map_pen(pg.mkPen(sp["pen"]))
                if sp.get("brush") is not None:
                    item.data["brush"][i] = map_brush(pg.mkBrush(sp["brush"]))
            # the rendered spot pixmaps are cached in the atlas: without clearing
            # sourceRect (and the non-pxMode picture) the old colours keep drawing (SH7-2)
            item.data["sourceRect"] = 0
            item.updateSpots()
            item.invalidate()
        if "sc_hoverPen" in o:
            op = o["sc_hoverPen"]
            item.opts["hoverPen"] = None if op is None else map_pen(pg.mkPen(op))
        if "sc_hoverBrush" in o:
            ob = o["sc_hoverBrush"]
            item.opts["hoverBrush"] = None if ob is None else map_brush(pg.mkBrush(ob))


# --------------------------------------------------------------------------- #
# application-level styling
# --------------------------------------------------------------------------- #
def _app_css(t):
    return f"""
    QGroupBox {{ background:{t['panel']}; border:1px solid {t['border']}; border-radius:8px;
                 margin-top:14px; padding-top:6px; }}
    QGroupBox::title {{ subcontrol-origin:margin; left:10px; padding:0 4px; color:{t['muted']}; }}
    QTabWidget::pane {{ border:1px solid {t['border']}; border-radius:6px; top:-1px; }}
    QTabBar::tab {{ background:{t['window']}; color:{t['muted']}; padding:7px 9px;
                    border:1px solid transparent; border-top-left-radius:6px;
                    border-top-right-radius:6px; }}
    QTabBar::tab:selected {{ background:{t['panel']}; color:{t.get('tab_selected', t['text'])};
                             border-color:{t['border']}; border-bottom-color:{t['panel']};
                             {'font-weight:bold;' if 'tab_selected' in t else ''} }}
    QProgressBar {{ background:{t['base']}; border:1px solid {t['border']}; border-radius:5px;
                    text-align:center; color:transparent; }}  /* text: _pb_paint, two colours */
    QProgressBar::chunk {{ background:{t['accent']}; border-radius:4px; }}
    QPushButton[role="start"], QPushButton[role="stop"], QPushButton[role="alt"] {{
        border-radius:4px; padding:4px 10px; font-weight:bold; }}
    QPushButton[role="start"] {{ background:#5cbf6e; color:#06240f; border:1px solid #3a8f4b; }}
    QPushButton[role="start"]:hover {{ background:#70cc81; }}
    QPushButton[role="start"]:pressed {{ background:#46a658; }}
    QPushButton[role="stop"] {{ background:#c62f22; color:white; border:1px solid #8f1d14; }}
    QPushButton[role="stop"]:hover {{ background:#d8473a; }}
    QPushButton[role="stop"]:pressed {{ background:#8f1d14; }}
    QPushButton[role="start"]:disabled {{ background:rgba(92,191,110,0.35);
        color:rgba(6,36,15,0.55); border:1px solid rgba(58,143,75,0.45); }}
    QPushButton[role="stop"]:disabled {{ background:rgba(198,47,34,0.40);
        color:rgba(255,255,255,0.60); border:1px solid rgba(143,29,20,0.50); }}
    QPushButton[role="alt"] {{ background:#3d7fd9; color:white; border:1px solid #2a5fa8; }}
    QPushButton[role="alt"]:hover {{ background:#5592e2; }}
    QPushButton[role="alt"]:pressed {{ background:#2a64b4; }}
    QPushButton[role="toggle"]:checked {{ background:{t['accent']}; color:{t['highlight_text']};
        border:1px solid {t['accent']}; font-weight:bold; }}
    QPushButton[role="alt"]:disabled {{ background:rgba(61,127,217,0.40);
        color:rgba(255,255,255,0.60); border:1px solid rgba(42,95,168,0.50); }}
    """


def _pb_paint(bar, ev):
    """QProgressBar.paintEvent: groove and chunk by the style (its text is transparent in the
    style sheet), then the text in two colours - the theme's highlight text where the chunk is
    behind it, its normal text over the empty groove. One colour was unreadable somewhere:
    light text on the dark theme's light-blue chunk (100 %), dark text on the empty groove."""
    _orig["pb_paint"](bar, ev)
    if not bar.isTextVisible() or bar.orientation() != Qt.Horizontal:
        return
    span = bar.maximum() - bar.minimum()
    if span <= 0:
        return                                  # busy indicator: no text
    t = _active or LIGHT
    frac = min(1.0, max(0.0, (bar.value() - bar.minimum()) / span))
    r = bar.rect()
    split = int(round(r.left() + 1 + (r.width() - 2) * frac))
    if bar.invertedAppearance():
        split = r.right() + 1 - (split - r.left())
    p = QPainter(bar)
    p.setFont(bar.font())
    on = QColor(t["highlight_text"])           # muted grey is unreadable on the chunk
    off = QColor(t["text"] if bar.isEnabled() else t["muted"])
    left, right = (on, off) if not bar.invertedAppearance() else (off, on)
    for col, clip in ((left, QRect(r.left(), r.top(), split - r.left(), r.height())),
                      (right, QRect(split, r.top(), r.right() + 1 - split, r.height()))):
        if clip.width() > 0:
            p.setClipRect(clip)
            p.setPen(col)
            p.drawText(r, Qt.AlignCenter, bar.text())
    p.end()


def set_role(button, role):
    """Colour a push button by what it does: 'start' (green: starts a measurement, a
    sweep, the generator), 'stop' (red), 'alt' (blue: another way to start, e.g. Single,
    Continuous, a calibration), 'toggle' (a checkable button: the accent colour while
    it is on, e.g. the oscilloscope's Y-cursors) or None (the theme's normal button).
    Faded, in the same colour, while it cannot be clicked."""
    if button.property("role") == role:
        return
    button.setProperty("role", role)
    button.style().unpolish(button)
    button.style().polish(button)
    button.update()


def _palette(t):
    p = QPalette()
    c = QColor
    for role, col in [(QPalette.Window, t["window"]), (QPalette.WindowText, t["text"]),
                      (QPalette.Base, t["base"]), (QPalette.AlternateBase, t["panel"]),
                      (QPalette.Text, t["text"]), (QPalette.Button, t["panel"]),
                      (QPalette.ButtonText, t["text"]), (QPalette.Highlight, t["accent"]),
                      (QPalette.HighlightedText, t["highlight_text"]),
                      (QPalette.ToolTipBase, t["panel"]), (QPalette.ToolTipText, t["text"]),
                      (QPalette.PlaceholderText, t["muted"]), (QPalette.Link, t["accent"]),
                      (QPalette.Light, t["panel"]), (QPalette.Midlight, t["border"]),
                      (QPalette.Mid, t["border"]), (QPalette.Dark, t["border"]),
                      (QPalette.Shadow, "#000000")]:
        p.setColor(role, c(col))
    for role in (QPalette.Text, QPalette.ButtonText, QPalette.WindowText):
        p.setColor(QPalette.Disabled, role, c(t["muted"]))
    return p


def apply(name):
    """Switch the whole application to theme `name` ('light' or 'dark')."""
    global _active
    install()
    t = THEMES[name]
    _active = t
    app = QApplication.instance()
    app.setStyle("Fusion")
    app.setPalette(_palette(t))
    _orig["app_css"] = _app_css(t)
    app.setStyleSheet(_orig["app_css"])
    pg.setConfigOptions(background=t["plot"], foreground=t["axis"])

    for w in app.allWidgets():
        css = w.property("_themeCss")
        if css is not None:
            _orig["setStyleSheet"](w, map_css(css))
        txt = w.property("_themeText") if isinstance(w, QLabel) else None
        if txt is not None:
            _orig["label_setText"](w, map_css(txt))
        if isinstance(w, pg.GraphicsView):
            w.setBackground(t["plot"])
            for item in w.scene().items():
                if isinstance(item, pg.AxisItem):
                    item.setPen(t["axis"])
                    own = getattr(item, "_theme_text_color", None)   # e.g. a channel's axis
                    item.setTextPen(map_color(own) if own else t["axis"])
                elif isinstance(item, pg.LegendItem):
                    item.setLabelTextColor(t["text"])
                    item.setBrush(pg.mkBrush(QColor(t["panel"]).darker(105 if name == "dark" else 100)))
                    item.setPen(pg.mkPen(t["border"]))
                else:
                    _restyle_item(item)


# --------------------------------------------------------------------------- #
# settings + menu
# --------------------------------------------------------------------------- #
class ThemeManager(QObject):
    changed = Signal(str)            # 'light' or 'dark'
    CHOICES = (("Light", "light"), ("Dark", "dark"), ("Follow Windows", "system"))

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.settings = QSettings("HandyAudioAnalyzer", "HS3Analyzer")
        self.choice = self.settings.value("theme", "system")
        if self.choice not in ("light", "dark", "system"):
            self.choice = "system"
        app.styleHints().colorSchemeChanged.connect(lambda *_: self._apply())
        self._apply()

    def effective(self):
        if self.choice != "system":
            return self.choice
        return "dark" if self.app.styleHints().colorScheme() == Qt.ColorScheme.Dark else "light"

    def set_choice(self, choice):
        self.choice = choice
        self.settings.setValue("theme", choice)
        self._apply()

    def _apply(self):
        name = self.effective()
        apply(name)
        self.changed.emit(name)

    def add_menu(self, menubar):
        view = menubar.addMenu("&View")
        sub = view.addMenu("&Theme")
        group = QActionGroup(sub)
        for label, key in self.CHOICES:
            a = sub.addAction(label)
            a.setCheckable(True)
            a.setChecked(key == self.choice)
            a.triggered.connect(lambda _=False, k=key: self.set_choice(k))
            group.addAction(a)
        return view
