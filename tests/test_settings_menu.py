"""Settings menu (was View): Theme and the remembered start-up tab; the Amplifier tab's
larger result font."""
import os
import types

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def env(app, tmp_path_factory):
    """Main window with QSettings in a temporary ini file (never the registry) and the
    Settings menu built as main() builds it."""
    import settings_store
    import theme
    import tiepie_gui
    from PySide6.QtCore import QSettings
    tmp = tmp_path_factory.mktemp("menu")
    ini = str(tmp / "q.ini")
    mp = pytest.MonkeyPatch()
    mp.setattr(settings_store, "_documents", lambda: str(tmp))
    mp.setattr(tiepie_gui, "QSettings", lambda *a, **k: QSettings(ini, QSettings.IniFormat))
    w = tiepie_gui.MainWindow()
    # the theme part without ThemeManager (which would read/write the real settings)
    stub = types.SimpleNamespace(choice="system", CHOICES=theme.ThemeManager.CHOICES,
                                 set_choice=lambda k: None)
    menu = theme.ThemeManager.add_menu(stub, w.menuBar())
    w.add_start_tab_menu(menu)
    yield types.SimpleNamespace(w=w, menu=menu, ini=ini)
    w.stop_all()
    mp.undo()


def _titles(menu):
    return [a.text() for a in menu.actions()]


def test_menu_is_called_settings_and_holds_theme_and_start_tab(env):
    bar = [a.text() for a in env.w.menuBar().actions()]
    assert "&Settings" in bar and "&View" not in bar
    assert _titles(env.menu) == ["&Theme", "Start-up &tab"]


def test_start_tab_defaults_to_bode_and_lists_every_tab(env):
    w = env.w
    w.qsettings.remove("start_tab")
    assert w.start_tab() == "Bode plot"
    sub = env.menu.actions()[1].menu()
    assert [a.data() for a in sub.actions()] == w._tab_titles()
    w.show_start_tab()
    assert w.tabs.tabText(w.tabs.currentIndex()) == "Bode plot"


def test_start_tab_choice_is_saved_and_used(env):
    from PySide6.QtCore import QSettings
    w = env.w
    sub = env.menu.actions()[1].menu()
    fft = next(a for a in sub.actions() if a.data() == "FFT")
    fft.trigger()
    assert QSettings(env.ini, QSettings.IniFormat).value("start_tab") == "FFT"
    assert [a.data() for a in sub.actions() if a.isChecked()] == ["FFT"]
    # a settings file reopened at start-up switched to another tab: the start-up tab wins
    w.tabs.setCurrentWidget(w.amp)
    w.show_start_tab()
    assert w.tabs.currentWidget() is w.thd
    w.set_start_tab("Square && stability")
    w.show_start_tab()
    assert w.tabs.currentWidget() is w.step


def test_unknown_saved_start_tab_falls_back_to_bode(env):
    w = env.w
    w.qsettings.setValue("start_tab", "No such tab")
    assert w.start_tab() == "Bode plot"
    w.show_start_tab()
    assert w.tabs.currentWidget() is w.bode


def test_amplifier_results_use_a_larger_font(env, app):
    import amp_tab
    amp = env.w.amp
    base = app.font().pointSizeF()
    assert amp.table.font().pointSizeF() == pytest.approx(base * amp_tab.REPORT_FONT_SCALE)
    assert amp.note.font().pointSizeF() == pytest.approx(base * amp_tab.REPORT_FONT_SCALE)
    assert amp.table.horizontalHeader().font().pointSizeF() == pytest.approx(
        base * amp_tab.REPORT_FONT_SCALE)
    amp.results = [{"label": "10 mV", "load": 8.0, "freq": 1000.0, "vin": 0.01,
                    "vout": [0.2, 0.2], "power": [0.005, 0.005], "clip": [False, False],
                    "gain_db": [26.0, 26.0], "gain": [20.0, 20.0], "phase": [0.0, 0.0]}]
    amp._fill_table()
    head = amp.table.item(0, 0)                 # bold row label keeps the larger size
    assert head.font().bold()
    assert head.font().pointSizeF() == pytest.approx(base * amp_tab.REPORT_FONT_SCALE)
