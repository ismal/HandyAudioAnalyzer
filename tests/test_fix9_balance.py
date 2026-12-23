"""Ninth review findings for the Bias & balance tab (BIC9-1, BIC9-2, BIC9-6).

Simulation only: nothing here opens the HS3.
"""
import os
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import balance_tab as bt  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    import settings_store
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))


def _cfg(**kw):
    d = dict(run=1, mode=3, freqs=list(np.geomspace(20, 200e3, 25)), amplitude=0.5,
             rs=1e5, c_in=1e-10, open_cal=None, open_cal_probe=1, calibrating=False,
             probe1=1, probe2=10, averages=1, resolution=12, mains=50.0, simulate=True,
             record_length=10000, periods=20)
    d.update(kw)
    return SimpleNamespace(**d)


def _run(cfg):
    w = bt.SweepWorker(cfg)
    out = dict(status=[], failed=[], points=[], w=w)
    w.status.connect(out["status"].append)
    w.failed.connect(out["failed"].append)
    w.point.connect(out["points"].append)
    w.run()
    return out


def _raw_sim(monkeypatch, ratio, ch1_share=1.0):
    """CH1 reads ch1_share × the generator (1 = an unloaded generator through a 1× tee;
    0.14 = the secondary loading it); CH2 / CH1 at the HS3 inputs = ratio(sim). Logs the
    true voltage at the HS3 CH2 input of every capture."""
    log = []

    class Sim(bt.SimBalance):
        def transfer_h(self, f):
            return ratio(self, f)

        def acquire(self, fs, n):
            a = self.amp
            log.append(a * ch1_share * abs(self.transfer_h(self.f)))
            self.amp = a * ch1_share
            try:
                return super().acquire(fs, n)
            finally:
                self.amp = a

    monkeypatch.setattr(bt, "SimBalance", Sim)
    return log


def _resonant(n, q):
    def ratio(sim, f):
        u = f / 45e3
        return n / (1 - u * u + 1j * u / q)
    return ratio


# --------------------------------------------------------------------------- BIC9-1
def test_bic9_1_ch1_probe_setting_kept_at_x10_is_refused(monkeypatch):
    """The reviewer's case: CH1 set ×10 (kept from Push-pull balance) but a 1× tee on the
    generator. Before: n and the ceiling 10 × too lax, 206 V pk at the HS3 CH2 input."""
    # CH2 through a real ×10 probe: raw CH2 / CH1 = n / 10
    log = _raw_sim(monkeypatch, lambda s, f: _resonant(25.0, 8.0)(s, f) / 10)
    out = _run(_cfg(amplitude=12.0, probe1=10, probe2=10))
    assert out["failed"], out["status"]
    msg = out["failed"][0]
    assert "CH1 probe setting does not match" in msg and "1×" in msg
    assert "Nothing was driven at the full level" in msg
    assert not out["points"]
    assert max(log) < 1.0                      # only the 0.05 V pk scan ran


def test_bic9_1_ch1_with_a_real_x10_probe_still_runs(monkeypatch):
    """A ×10 probe really on CH1 (it reads a tenth of the generator) is accepted."""
    _raw_sim(monkeypatch, lambda s, f: 25.0, ch1_share=0.1)   # CH2 ×10, CH1 ×10: 25 raw
    out = _run(_cfg(amplitude=2.0, probe1=10, probe2=10, freqs=[100.0, 1e3]))
    assert not out["failed"], out["failed"]
    assert out["status"][-1] == "Done"
    assert len(out["points"]) == 2
    assert abs(out["points"][-1]["H"]) == pytest.approx(25.0, rel=0.01)


def test_bic9_1_hs3_ceiling_from_raw_ch2_per_generator_volt(monkeypatch):
    """CH1 mis-set ×10 while the secondary loads the generator (CH1 at 0.14 × the level,
    so CH1 × 10 passes as 1.4 ×). The ratio says 6:1 where the HS3 input really sees
    8.4 V per generator volt. Before: 10 V pk allowed (ceiling 72 / 6 = 12 V pk), 84 V
    at the HS3 CH2 input."""
    log = _raw_sim(monkeypatch, lambda s, f: 60.0, ch1_share=0.14)
    out = _run(_cfg(amplitude=10.0, probe1=10, probe2=1, freqs=[100.0, 1e3]))
    assert out["failed"] and not out["points"]
    assert "safe ceiling" in out["failed"][0]
    assert max(log) <= bt.TRANSFORMER_CEILING_VPK
    # at the level the message names, the sweep runs and stays under the ceiling
    log.clear()
    out = _run(_cfg(amplitude=8.5, probe1=10, probe2=1, freqs=[100.0, 1e3]))
    assert not out["failed"], out["failed"]
    assert max(log) <= bt.TRANSFORMER_CEILING_VPK
    assert out["w"]._mode3_ceiling == pytest.approx(72.0 / 8.4, rel=0.01)


def test_bic9_1_per_capture_check_uses_raw_ch2(monkeypatch):
    """The per-point check used |H| × amplitude / probe2, 10 × low with the CH1 setting
    wrong: a primary that rises at the full level (75.6 V at the HS3 input, under the
    80 V clip) passed as 54 V and the sweep ended 'Done'."""
    log = _raw_sim(monkeypatch, lambda s, f: 36.0 if s.amp < 1.0 else 54.0,
                   ch1_share=0.14)
    out = _run(_cfg(amplitude=10.0, probe1=10, probe2=1, freqs=[1e3, 2e3]))
    assert out["failed"], out["status"]
    msg = out["failed"][0]
    assert "safe ceiling" in msg and "At 1000 Hz" in msg
    assert not out["points"]
    assert "Done" not in out["status"]
    assert max(log) == pytest.approx(75.6, rel=0.01)   # one capture, then stopped


# --------------------------------------------------------------------------- BIC9-2
@pytest.mark.parametrize("amplitude, probe2", [(11.0, 10), (12.0, 100)])
def test_bic9_2_primary_limit_in_the_scan_ceiling(monkeypatch, amplitude, probe2):
    """Before: 11 V pk with ×10 put 702 V pk on the primary ('Done'), ×100 7.2 kV."""
    log = _raw_sim(monkeypatch, lambda s, f: _resonant(25.0, 2.5)(s, f) / s.cfg.probe2)
    out = _run(_cfg(amplitude=amplitude, probe2=probe2))
    assert out["failed"] and not out["points"]
    msg = out["failed"][0]
    assert f"{bt.PRIMARY_MAX_VPK:g} V pk limit on the primary" in msg
    assert "probe on CH2" not in msg              # a bigger probe does not help
    assert max(log) * probe2 < bt.PRIMARY_MAX_VPK  # only the low-level scan ran
    # the advised level is accepted, and keeps the primary under the limit
    adv = float(re.search(r"amplitude to ([0-9.]+) V pk or less", msg).group(1))
    log.clear()
    out = _run(_cfg(amplitude=adv, probe2=probe2))
    assert not out["failed"], out["failed"]
    assert out["status"][-1] == "Done"
    assert max(log) * probe2 <= bt.PRIMARY_MAX_VPK


def test_bic9_2_primary_limit_per_capture(monkeypatch):
    """25:1 at the low level, 32:1 at the full level: 112 V pk on the primary (11.2 V at
    the HS3 input, far under its ceiling). Before: 'Done'."""
    _raw_sim(monkeypatch, lambda s, f: (25.0 if s.amp < 1.0 else 32.0) / 10)
    out = _run(_cfg(amplitude=3.5, freqs=[1e3, 2e3]))
    assert out["failed"], out["status"]
    msg = out["failed"][0]
    assert "100 V pk limit on the primary" in msg and "At 1000 Hz" in msg
    assert "112 V pk" in msg
    assert not out["points"]
    assert "Done" not in out["status"]


def test_bic9_2_default_transformer_sweep_still_runs():
    out = _run(_cfg())
    assert not out["failed"], out["failed"]
    assert out["status"][-1] == "Done"
    assert len(out["points"]) == 25


def test_bic9_2_wiring_names_the_limit(app):
    tab = bt.BalanceTab()
    tab.mode.setCurrentIndex(3)
    assert f"{bt.PRIMARY_MAX_VPK:g} V pk" in tab.wiring.text()
    tab.close()


# --------------------------------------------------------------------------- BIC9-6
def _reading(dc, rng, *, zero=False, simulate=False, probes=(1, 1)):
    return dict(run=1, t=0.0, zero=zero, simulate=simulate, probes=list(probes),
                chans={0: dict(dc=dc, i=dc / 10.0, ripple1=0.0, ripple2=0.0, ripple=0.0,
                               clip=False, range=rng)})


def _bias_tab(simulate, probes=(1, 1)):
    tab = bt.BalanceTab()
    tab.cfg = SimpleNamespace(mode=0, r_ohm=[10.0, 10.0], simulate=simulate,
                              probes=list(probes))
    tab._run = 1
    tab.smooth.setValue(1)
    return tab


def _zero(tab, dc, rng, **kw):
    tab._zero_next = True
    tab._on_reading(_reading(dc, rng, zero=True, **kw))


def test_bic9_6_simulated_zero_is_not_taken_off_hs3_readings(app):
    tab = _bias_tab(True)
    _zero(tab, 0.35, 0.8, simulate=True)          # a simulated "zero" across the resistor
    tab._on_reading(_reading(0.355, 0.8, simulate=False))
    assert tab.last[0]["dc"] == pytest.approx(0.355)          # before: 0.005
    assert "zero not applied: it was taken in Simulate" in tab.key.text()
    # still applied to Simulate readings
    tab._on_reading(_reading(0.355, 0.8, simulate=True))
    assert tab.last[0]["dc"] == pytest.approx(0.005)
    assert "not applied" not in tab.key.text()
    tab.close()


def test_bic9_6_hs3_zero_is_not_taken_off_simulated_readings(app):
    tab = _bias_tab(False)
    _zero(tab, 0.003, 0.8, simulate=False)
    tab._on_reading(_reading(0.355, 0.8, simulate=True))
    assert tab.last[0]["dc"] == pytest.approx(0.355)
    assert "taken on the HS3, not in Simulate" in tab.key.text()
    tab.close()


def test_bic9_6_zero_with_another_probe_factor_is_not_applied(app):
    """A 1× zero on the ±2 V range must not be taken off a 10× reading on ±0.2 V (the
    same 2 V at the tip)."""
    tab = _bias_tab(False)
    _zero(tab, 0.003, 2.0, probes=(1, 1))
    tab._on_reading(_reading(0.355, 2.0, probes=(10, 1)))
    assert tab.last[0]["dc"] == pytest.approx(0.355)          # before: 0.352
    assert "taken with the 1× probe setting (now 10×)" in tab.key.text()
    tab._on_reading(_reading(0.355, 2.0, probes=(1, 1)))
    assert tab.last[0]["dc"] == pytest.approx(0.352)
    tab.close()


def test_bic9_6_new_zero_replaces_one_taken_otherwise(app):
    tab = _bias_tab(True)
    _zero(tab, 0.35, 0.8, simulate=True)
    _zero(tab, 0.004, 2.0, simulate=False)
    assert tab.zero[0] == {2.0: pytest.approx(0.004)}        # not merged with the sim one
    assert tab.zero_tag[0] == (False, 1.0)
    tab._on_reading(_reading(0.355, 2.0, simulate=False))
    assert tab.last[0]["dc"] == pytest.approx(0.351)
    tab.close()


def test_bic9_6_bias_readings_carry_simulate_and_probes():
    cfg = SimpleNamespace(run=1, mode=0, channels=[0, 1], probes=[1, 10],
                          r_ohm=[10.0, 10.0], mains=50.0, simulate=True)
    w = bt.BiasWorker(cfg)
    out = []

    def on(r):
        out.append(r)
        w.stop()

    w.reading.connect(on)
    w.run()
    assert out
    assert out[0]["simulate"] is True and out[0]["probes"] == [1, 10]


def test_bias_readout_sits_at_the_top_and_the_trend_gets_the_rest(app):
    """The big currents are at the top at a fixed height (room for the dissipation and
    'input clipped' lines), so the trend plot below takes the rest and does not jump."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLabel
    tab = bt.BalanceTab()
    try:
        tab.resize(1500, 800)
        tab.show()
        app.processEvents()
        big = tab.big
        assert big.minimumHeight() == big.maximumHeight()
        assert big.alignment() & Qt.AlignTop
        assert tab.trend.height() > 3 * big.height()
        # the fullest reading fits: voltage, dissipation, clipped and mismatched (UI18-5)
        tab.ua.setValue(455.5)
        tab.cfg = SimpleNamespace(mode=0, r_ohm=[10.0, 10.0], simulate=True, probes=[1, 1])
        tab._run = 1
        d = dict(ripple1=0.0, ripple2=0.0, ripple=0.0, clip=True, range=0.8)
        tab._on_reading(dict(run=1, t=0.0, zero=False, simulate=True, probes=[1, 1],
                             chans={0: dict(d, dc=-1.234, i=-0.1234),
                                    1: dict(d, dc=-1.567, i=-0.1567)}))
        text = big.text()
        assert text.count("input clipped") == 2 and "W = " in text and "mismatched" in text
        free = QLabel()                             # the same text at its own height
        free.setTextFormat(big.textFormat())
        free.setFont(big.font())
        free.setWordWrap(big.wordWrap())
        free.setText(text)
        assert free.sizeHint().height() <= big.height()
        assert free.sizeHint().width() <= big.width()
    finally:
        tab.close()
