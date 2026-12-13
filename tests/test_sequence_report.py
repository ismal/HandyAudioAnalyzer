"""Tests for the test sequence's report helpers (sequence_tab.py) and the device rows in
the CSV exports (dut_info.py)."""

import csv
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QTableWidget, QTableWidgetItem  # noqa: E402

import sequence_tab as st  # noqa: E402
from dut_info import dut_rows  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_slug():
    assert st.slug("EL84 push-pull / no. 2") == "EL84_push_pull_no_2"
    assert st.slug("   ") == "amplifier"
    assert len(st.slug("x" * 100)) == 40


def test_step_ok():
    assert st.step_ok("Done: 4 averages")
    for bad in ("Stopped", "Error: no HS3", "Measurement failed", "Instrument busy"):
        assert not st.step_ok(bad)


def test_label_html_escapes_plain_text(app):
    lbl = QLabel("gain < 3 dB & more\nnext line")
    lbl.setTextFormat(Qt.PlainText)
    assert st.label_html(lbl) == "gain &lt; 3 dB &amp; more<br>next line"
    rich = QLabel("<b>CH1</b> ok")
    assert st.label_html(rich) == "<b>CH1</b> ok"
    assert st.label_html(QLabel("  ")) == ""


def table(rows, cols=2):
    tw = QTableWidget(rows, cols)
    tw.setHorizontalHeaderLabels([f"c{i}" for i in range(cols)])
    for r in range(rows):
        for c in range(cols):
            tw.setItem(r, c, QTableWidgetItem(f"{r},{c}<"))
    return tw


def test_table_html_limits_rows(app):
    h = st.table_html(table(st.MAX_TABLE_ROWS + 5))
    assert h.count("<tr>") == st.MAX_TABLE_ROWS + 2          # header + rows + "more" line
    assert "5 more rows" in h and "&lt;" in h
    assert st.table_html(table(0)) == ""


def test_table_csv_with_device_rows(app, tmp_path):
    p = tmp_path / "t.csv"
    st.table_csv(table(3), p, [["# Device", "EL84"]])
    rows = list(csv.reader(open(p, encoding="utf-8")))
    assert rows[0] == ["# Device", "EL84"] and rows[1] == ["c0", "c1"] and len(rows) == 5


def test_dut_rows():
    setup = SimpleNamespace(dut_name=lambda: "PP amp", dut_notes=lambda: "")
    assert dut_rows(setup) == [["# Device", "PP amp"]]
    setup.dut_notes = lambda: "after recap"
    assert dut_rows(setup)[1] == ["# Notes", "after recap"]
    assert dut_rows(None) == [] and dut_rows(object()) == []


def test_thump_metrics():
    fs, load = 1000.0, 8.0
    t = np.arange(5000) / fs
    x0 = 0.01 * np.sin(2 * np.pi * 50 * t)
    x1 = x0 + np.where(t >= 2, 3.0 * np.exp(-(t - 2) / 0.3), 0.0)      # 3 V jump at 2 s
    m = st.thump_metrics([x1, x0], fs, load, [8.0, 8.0])
    assert m[0]["peak"] == pytest.approx(3.0, abs=0.02)
    assert m[0]["t"] == pytest.approx(2.0, abs=0.002)
    assert m[0]["p_peak"] == pytest.approx(9.0 / 8.0, rel=0.02)
    assert abs(m[0]["dc_end"]) < 0.01 and not m[0]["clip"]
    assert abs(m[1]["peak"]) < 0.02
    assert st.thump_metrics([x1], fs, load, [2.0])[0]["clip"]


def test_steps_and_wiring_consistent():
    keys = [s[0] for s in st.STEPS]
    assert len(keys) == len(set(keys))
    for s in st.STEPS:
        assert s[2] in st.WIRING


# ---------------------------------------------------------------- report panel
def test_report_panel_goes_back(app, tmp_path, monkeypatch):
    """Report link → report in the panel → its CSV → Back → Back to log, log intact."""
    from PySide6.QtCore import QUrl
    opened = []
    monkeypatch.setattr(st.QDesktopServices, "openUrl", staticmethod(opened.append))
    (tmp_path / "01_gain.csv").write_text("# Gain,x\nfreq_hz,gain_db\n1000,26.1\n",
                                          encoding="utf-8")
    (tmp_path / "report.html").write_text(
        "<h1>Report</h1><a href='01_gain.csv'>01_gain.csv</a> <a href='report.pdf'>pdf</a>",
        encoding="utf-8")
    tab = st.SequenceTab(SimpleNamespace(statusBar=lambda: None))
    tab._log("step one done")
    rep = QUrl.fromLocalFile(str(tmp_path / "report.html"))
    tab._log(f"Report: <a href='{rep.toString()}'>report</a>")
    tab._open_link(rep)
    assert tab._view == rep and not tab.nav.isHidden()
    assert "Report" in tab.log.toPlainText()
    tab._open_link(QUrl("01_gain.csv"))                  # relative, as in the report
    assert tab._view.toLocalFile().endswith("01_gain.csv")
    assert "26.1" in tab.log.toPlainText() and tab.back_btn.isEnabled()
    tab._open_link(QUrl("report.pdf"))                   # not shown in the panel
    assert opened and opened[0].toLocalFile().endswith("report.pdf")
    tab._back()
    assert tab._view == rep and "Report" in tab.log.toPlainText()
    tab._show_log()
    assert tab._view is None and tab.nav.isHidden()
    assert "step one done" in tab.log.toPlainText()
    tab._open_link(rep)
    tab._log("next sequence")                            # new log text returns to the log
    assert tab._view is None and "next sequence" in tab.log.toPlainText()


def test_csv_html_tables_and_comments(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("# Device,amp <1>\n\nf,v\n1e3,-0.5\nx,y\n", encoding="utf-8")
    h = st.csv_html(str(p))
    assert "amp &lt;1&gt;" in h and "<table" in h and "align='right'>1e3" in h
    assert "align='right'>x" not in h
