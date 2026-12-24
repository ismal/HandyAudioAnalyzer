"""Render docs/AMPLIFIER_TESTING_GUIDE.md to docs/AMPLIFIER_TESTING_GUIDE.pdf (A4).

Uses only PySide6 (QTextDocument + QPdfWriter): a small Markdown converter for the subset the
guide uses (headings, paragraphs, lists, tables, code blocks, block quotes, images, bold,
italic, inline code, links), then a paginated print with a footer.

usage (from the project folder):
    set QT_QPA_PLATFORM=offscreen
    python docs/guide/make_pdf.py [--png OUTDIR]     # --png also renders every page to PNG
"""
import html
import os
import re
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

from PySide6.QtCore import QMarginsF, QPointF, QRectF, QSizeF, Qt
from PySide6.QtGui import (QColor, QFont, QGuiApplication, QPageLayout, QPageSize, QPainter,
                           QPdfWriter, QTextDocument)

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.dirname(HERE)
SRC = os.path.join(DOCS, "AMPLIFIER_TESTING_GUIDE.md")
OUT = os.path.join(DOCS, "AMPLIFIER_TESTING_GUIDE.pdf")
FOOTER = "HandyAudioAnalyzer — Amplifier Testing Guide"

BODY_FONT, BODY_PT = "Segoe UI", 9.5
MONO_FONT, MONO_PT = "Consolas", 8.5
ACCENT = "#1f4e79"
MARGINS_MM = (17, 15, 17, 17)          # left, top, right, bottom
DPI = 300
# sections (by number) that start on a new page; the others follow on
NEW_PAGE = {"1", "4", "11"}
# headings that must start on a new page because they would otherwise be orphaned
NEW_PAGE_EXTRA = {"7", "10.2", "10.3", "12"}

CSS = f"""
body {{ font-family: '{BODY_FONT}'; font-size: {BODY_PT}pt; color: #1a1a1a; }}
h1 {{ font-size: 20pt; color: {ACCENT}; margin-top: 0px; margin-bottom: 6px; }}
h2 {{ font-size: 14.5pt; color: {ACCENT}; margin-top: 4px; margin-bottom: 6px; }}
h3 {{ font-size: 11.5pt; color: {ACCENT}; margin-top: 12px; margin-bottom: 4px; }}
h4 {{ font-size: 10pt; margin-top: 8px; margin-bottom: 2px; }}
p  {{ margin-top: 3px; margin-bottom: 5px; }}
li {{ margin-top: 1px; margin-bottom: 2px; }}
code {{ font-family: '{MONO_FONT}'; font-size: {MONO_PT}pt; color: #6a1b4d; }}
pre {{ font-family: '{MONO_FONT}'; font-size: {MONO_PT}pt; }}
a {{ color: {ACCENT}; text-decoration: none; }}
th {{ background-color: #dfe7f0; font-weight: bold; text-align: left; }}
"""


# --------------------------------------------------------------------------- #
# Markdown subset -> HTML
# --------------------------------------------------------------------------- #
def inline(text):
    t = html.escape(text, quote=False)
    t = re.sub(r"&lt;(/?)(sub|sup|br)&gt;", r"<\1\2>", t)
    codes = []

    def keep_code(m):
        codes.append(m.group(1))
        return f"\x00{len(codes) - 1}\x00"
    t = re.sub(r"`([^`]+)`", keep_code, t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", t)
    t = re.sub(r"\x00(\d+)\x00", lambda m: f"<code>{codes[int(m.group(1))]}</code>", t)
    return t


def table_html(rows):
    head, body = rows[0], rows[2:]
    out = ['<table border="1" cellspacing="0" cellpadding="3" width="100%" '
           'style="border-collapse: collapse; border-color: #9aa7b4; margin-top: 4px; '
           'margin-bottom: 8px;">']
    out.append("<thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead>")
    for i, r in enumerate(body):
        bg = ' bgcolor="#f5f7fa"' if i % 2 else ""
        out.append(f"<tr{bg}>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def md_to_html(md, img_width_px, img_dir):
    lines = md.splitlines()
    out, i, n = [], 0, len(lines)
    after_image = False
    while i < n:
        line = lines[i]
        s = line.strip()
        if not s:
            i += 1
            continue
        if s.startswith("```"):                         # code block
            i += 1
            code = []
            while i < n and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            body = html.escape("\n".join(code), quote=False)
            out.append('<table width="100%" cellspacing="0" cellpadding="6" '
                       'style="border-collapse: collapse; margin-top: 4px; margin-bottom: 8px;">'
                       f'<tr><td bgcolor="#f1f4f7"><pre style="margin: 0px;">{body}</pre></td></tr></table>')
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:                                           # heading
            lvl, text = len(m.group(1)), m.group(2)
            style = ""
            num = text.split(".")[0] if lvl == 2 else text.split(" ")[0]
            if (lvl == 2 and num in NEW_PAGE) or (lvl in (2, 3) and num in NEW_PAGE_EXTRA):
                style = ' style="page-break-before: always;"'
            out.append(f"<h{lvl}{style}>{inline(text)}</h{lvl}>")
            if lvl <= 2:
                out.append('<hr style="color: #9aa7b4;"/>')
            i += 1
            continue
        if s == "---":                                  # rules: headings already have one
            i += 1
            continue
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m:                                           # image
            src = os.path.normpath(os.path.join(img_dir, m.group(2)))
            out.append(f'<p align="center" style="margin-top: 6px; margin-bottom: 2px;">'
                       f'<img src="{src}" width="{img_width_px}"/></p>')
            after_image = True
            i += 1
            continue
        if s.startswith("|"):                           # table
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            out.append(table_html(rows))
            continue
        if s.startswith(">"):                           # block quote -> shaded box
            q = []
            while i < n and lines[i].strip().startswith(">"):
                q.append(lines[i].strip()[1:].strip())
                i += 1
            out.append('<table width="100%" cellspacing="0" cellpadding="7" '
                       'style="border-collapse: collapse; border-color: #e0b341; '
                       'margin-top: 4px; margin-bottom: 8px;" border="1">'
                       f'<tr><td bgcolor="#fff4d6">{inline(" ".join(q))}</td></tr></table>')
            continue
        if re.match(r"^(\s*)([-*]|\d+\.)\s+", line):    # list (two levels)
            out.append(list_html(lines, i))
            i = list_end(lines, i)
            continue
        para = [s]                                      # paragraph
        i += 1
        while i < n and lines[i].strip() and not re.match(
                r"^\s*(```|#{1,4}\s|\||>|!\[|[-*]\s|\d+\.\s)", lines[i]):
            para.append(lines[i].strip())
            i += 1
        text = " ".join(para)
        if after_image and text.startswith("*") and text.endswith("*"):
            out.append(f'<p align="center" style="font-size: {BODY_PT - 1}pt; color: #555; '
                       f'margin-bottom: 10px;">{inline(text)}</p>')
        else:
            out.append(f"<p>{inline(text)}</p>")
        after_image = False
    return "<html><body>" + "\n".join(out) + "</body></html>"


ITEM = re.compile(r"^(\s*)([-*]|\d+\.)\s+(.*)$")


def list_end(lines, i):
    n = len(lines)
    while i < n:
        s = lines[i]
        if not s.strip():
            # a blank line ends the list unless the next line is an indented item
            if i + 1 < n and re.match(r"^\s+([-*]|\d+\.)\s+", lines[i + 1]):
                i += 1
                continue
            return i
        if ITEM.match(s) or s.startswith(" "):
            i += 1
            continue
        return i
    return i


def list_html(lines, i):
    """Parse a list starting at line i into nested items, return HTML."""
    end = list_end(lines, i)
    items = []                      # (indent, ordered, text)
    for s in lines[i:end]:
        if not s.strip():
            continue
        m = ITEM.match(s)
        if m:
            items.append([len(m.group(1)), m.group(2)[0].isdigit(), m.group(3).strip()])
        elif items:
            items[-1][2] += " " + s.strip()
    base = items[0][0]
    out, stack = [], []

    def open_list(ordered, level):
        tag = "ol" if ordered else "ul"
        style = ("disc" if level == 0 else "circle") if not ordered else "decimal"
        out.append(f'<{tag} style="list-style-type: {style}; margin-top: 2px; '
                   f'margin-bottom: 6px;">')
        stack.append(tag)

    for ind, ordered, text in items:
        level = 0 if ind <= base else 1
        while len(stack) > level + 1:
            out.append(f"</li></{stack.pop()}>")
        if len(stack) == level:
            open_list(ordered, level)
        else:
            out.append("</li>")
        out.append(f"<li>{inline(text)}")
    while stack:
        out.append(f"</li></{stack.pop()}>")
    return "".join(out)


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #
def render(png_dir=None):
    app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])
    with open(SRC, encoding="utf-8") as f:
        md = f.read()

    writer = QPdfWriter(OUT)
    writer.setResolution(DPI)
    writer.setTitle("HandyAudioAnalyzer — Amplifier Testing Guide")
    writer.setCreator("HandyAudioAnalyzer docs/guide/make_pdf.py")
    l, t, r, b = MARGINS_MM
    writer.setPageLayout(QPageLayout(QPageSize(QPageSize.A4), QPageLayout.Portrait,
                                     QMarginsF(l, t, r, b), QPageLayout.Millimeter))
    painter = QPainter(writer)
    w_px = writer.width()
    h_px = writer.height()
    footer_h = int(DPI * 0.30)                       # space reserved for the footer
    page_h = h_px - footer_h

    doc = QTextDocument()
    doc.documentLayout().setPaintDevice(writer)
    font = QFont(BODY_FONT)
    font.setPointSizeF(BODY_PT)
    doc.setDefaultFont(font)
    doc.setDefaultStyleSheet(CSS)
    doc.setDocumentMargin(0)
    doc.setPageSize(QSizeF(w_px, page_h))
    # image widths are in 96-dpi pixels, whatever the device resolution
    doc.setHtml(md_to_html(md, int(w_px * 96 / DPI * 0.97), DOCS))
    pages = doc.pageCount()

    foot_font = QFont(BODY_FONT)
    foot_font.setPointSizeF(7.5)
    for p in range(pages):
        if p:
            writer.newPage()
        painter.save()
        painter.translate(0, -p * page_h)
        # clip a few device pixels short: an image that starts exactly at the next page
        # boundary must not leave a one-pixel sliver at the bottom of this one
        doc.drawContents(painter, QRectF(0, p * page_h, w_px, page_h - 4))
        painter.restore()
        painter.setPen(QColor("#9aa7b4"))
        y = h_px - footer_h * 0.55
        painter.drawLine(QPointF(0, y), QPointF(w_px, y))
        painter.setPen(QColor("#666"))
        painter.setFont(foot_font)
        rect = QRectF(0, y + footer_h * 0.08, w_px, footer_h * 0.5)
        painter.drawText(rect, Qt.AlignLeft | Qt.AlignVCenter, FOOTER)
        painter.drawText(rect, Qt.AlignRight | Qt.AlignVCenter, f"{p + 1} / {pages}")
    painter.end()
    print(f"wrote {OUT}: {pages} pages")

    if png_dir:
        from PySide6.QtPdf import QPdfDocument
        os.makedirs(png_dir, exist_ok=True)
        pdf = QPdfDocument()
        pdf.load(OUT)
        for p in range(pdf.pageCount()):
            size = pdf.pagePointSize(p)
            img = pdf.render(p, QSizeF(size.width() * 1.6, size.height() * 1.6).toSize())
            img.save(os.path.join(png_dir, f"page_{p + 1:02d}.png"))
        print(f"rendered {pdf.pageCount()} pages to {png_dir}")
    return pages


if __name__ == "__main__":
    png = None
    if "--png" in sys.argv:
        png = sys.argv[sys.argv.index("--png") + 1]
    render(png)
