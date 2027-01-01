"""Tenth review findings for the Bias & balance tab (BIC10-1, BIC10-5, BIC10-6, BIC10-8).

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


def _sim(monkeypatch, ratio):
    """CH2 / CH1 at the HS3 inputs = ratio(sim, f); CH1 = the generator. Logs the
    generator level of every capture."""
    log = []

    class Sim(bt.SimBalance):
        def transfer_h(self, f):
            return ratio(self, f)

        def acquire(self, fs, n):
            log.append(self.amp)
            return super().acquire(fs, n)

    monkeypatch.setattr(bt, "SimBalance", Sim)
    return log


def _resonant(n, q=2.5):
    def h(f):
        u = f / 45e3
        return n / (1 - u * u + 1j * u / q)
    return h


def _plain(s):
    return re.sub("<[^>]+>", "", s)


# --------------------------------------------------------------------------- BIC10-1
@pytest.mark.parametrize("amplitude, probe2", [(8.0, 10), (6.0, 10), (6.0, 100)])
def test_bic10_1_dead_ch2_is_refused_before_full_drive(monkeypatch, amplitude, probe2):
    """CH2 off the primary of a 25:1 transformer: before, n_max was noise (~1e-5), the
    ceiling 10³–10⁵ V pk, and the full level put 200 V pk (383 V pk at the Q 2.5 resonance)
    on the plate leads, 'Done', turns ratio 8.5e-6 : 1."""
    true = _resonant(25.0)
    log = _sim(monkeypatch, lambda s, f: 0j)            # nothing at CH2

    out = _run(_cfg(amplitude=amplitude, probe2=probe2))
    primary = [a * abs(true(45e3)) for a in log]       # at the resonance
    assert out["failed"], out["status"]
    msg = out["failed"][0]
    assert "No signal on CH2 (the primary)" in msg
    assert "Nothing was driven at the full level" in msg
    assert not out["points"]
    assert "Done" not in out["status"]
    assert max(log) <= bt.TRANSFORMER_PROBE_VPK + 1e-9     # only the low-level scan ran
    assert max(primary) < bt.PRIMARY_MAX_VPK
    assert out["w"]._mode3_ceiling is None


@pytest.mark.parametrize("probe2", [10, 100])
def test_bic10_1_pickup_on_an_open_ch2_is_no_signal(monkeypatch, probe2):
    """A dangling probe picks up ~100 µV at the HS3 (the verifier's estimate of a real
    dead CH2 after the sine fit): still no signal, refused."""
    log = _sim(monkeypatch, lambda s, f: 1e-4 / s.amp)  # 100 µV pk at CH2, whatever the level
    out = _run(_cfg(amplitude=8.0, probe2=probe2, freqs=list(np.geomspace(20, 200e3, 9))))
    assert out["failed"] and "No signal on CH2 (the primary)" in out["failed"][0]
    assert max(log) <= bt.TRANSFORMER_PROBE_VPK + 1e-9


@pytest.mark.parametrize("n", [2.0, 25.0, 100.0])
@pytest.mark.parametrize("probe2", [1, 10, 100])
def test_bic10_1_valid_transformers_still_run(monkeypatch, n, probe2):
    """Control: turns ratios 2 … 100 through 1× / ×10 / ×100 probes, including frequencies
    far above the resonance where a 2:1 primary reads 0.1 × the generator."""
    h = _resonant(n)
    _sim(monkeypatch, lambda s, f: h(f) / s.cfg.probe2)
    amplitude = min(0.5, 25.0 / n)          # under the primary limit and the HS3 ceiling
    out = _run(_cfg(amplitude=amplitude, probe2=probe2,
                    freqs=list(np.geomspace(20, 200e3, 13))))
    assert not out["failed"], out["failed"]
    assert out["status"][-1] == "Done"
    assert len(out["points"]) == 13
    p1k = min(out["points"], key=lambda p: abs(p["freq"] - 1e3))
    assert abs(p1k["H"]) == pytest.approx(abs(h(p1k["freq"])), rel=0.02)


def test_bic10_1_default_simulated_transformer_runs():
    """Control: the tab's own simulator (25:1, Q 2.5 at 45 kHz)."""
    out = _run(_cfg())
    assert not out["failed"], out["failed"]
    assert out["status"][-1] == "Done"


def test_bic10_1_ch2_lost_at_the_full_level_stops(monkeypatch):
    """CH2 slips off the primary after the first frequency of the full-level sweep: the
    per-capture checks read its noise from then on. Before: 'Done' with a turns ratio of
    ~0 at the later points."""
    h = _resonant(25.0)

    def ratio(s, f):
        if s.amp > 0.1 and f > 30.0:                   # full level, after the first point
            return 0j
        return h(f) / s.cfg.probe2

    _sim(monkeypatch, ratio)
    out = _run(_cfg(amplitude=2.0, freqs=[20.0, 100.0, 1e3]))
    assert out["failed"], out["status"]
    msg = out["failed"][0]
    assert "No signal on CH2 (the primary) at 100 Hz" in msg
    assert "generator switched off" in msg
    assert len(out["points"]) == 1
    assert "Done" not in out["status"]


def test_bic10_1_weak_point_above_resonance_is_not_taken_as_lost(monkeypatch):
    """Control: a 2:1 transformer reads ~0.1 × the generator at 200 kHz (below CH2_MIN_N in
    the scan too): no 'lost' stop there."""
    h = _resonant(2.0)
    _sim(monkeypatch, lambda s, f: h(f) / s.cfg.probe2)
    # 3 kHz, not 1 kHz: 1 kHz is the 20th mains harmonic, where a reading does not vouch
    # for CH2 (fix-verify of BIC10-1)
    out = _run(_cfg(amplitude=5.0, freqs=[3e3, 150e3, 200e3]))
    assert not out["failed"], out["failed"]
    assert out["status"][-1] == "Done"
    assert abs(out["points"][-1]["H"]) < 0.5          # below CH2_MIN_N


def _hum_sim(monkeypatch, ratio, hum_vpk, hum_hz):
    """As _sim, plus mains pickup of hum_vpk at the HS3's CH2 input at hum_hz, at a random
    phase per capture (a floating probe tip)."""
    log = []

    class Sim(bt.SimBalance):
        def transfer_h(self, f):
            return ratio(self, f)

        def acquire(self, fs, n):
            log.append((self.f, self.amp))
            fs, x1, x2 = super().acquire(fs, n)
            t = np.arange(n) / fs
            return fs, x1, x2 + hum_vpk * np.cos(2 * np.pi * hum_hz * t
                                                 + self.rng.uniform(0, 2 * np.pi))

    monkeypatch.setattr(bt, "SimBalance", Sim)
    return log


@pytest.mark.parametrize("hum_vpk, hum_hz, mains, freqs", [
    (5e-3, 50.0, 50.0, list(np.geomspace(20, 20e3, 31))),     # grid point 50.24 Hz
    (20e-3, 50.0, 50.0, list(np.geomspace(20, 20e3, 31))),
    (5e-3, 300.0, 50.0, list(np.geomspace(20, 100e3, 23))),   # 6th harmonic, 300.6 Hz
    (20e-3, 300.0, 50.0, list(np.geomspace(20, 100e3, 23))),
    (10e-3, 60.0, 60.0, list(np.geomspace(24, 24e3, 31))),    # 60 Hz mains, 60.29 Hz
])
def test_bic10_1_hum_on_a_dead_ch2_does_not_vouch(monkeypatch, hum_vpk, hum_hz, mains,
                                                  freqs):
    """Fix-verify of BIC10-1: CH2 off the primary of a 25:1 transformer but picking up hum.
    One sweep point next to the hum read n ≈ 1 … 5 and the largest reading vouched for CH2:
    the full 8 V pk ran at 20 … 40 Hz (200 V pk on the unmeasured primary) until the 'lost'
    check fired at 50.24 Hz. Now refused in the low-level scan."""
    log = _hum_sim(monkeypatch, lambda s, f: 0j, hum_vpk, hum_hz)
    out = _run(_cfg(amplitude=8.0, probe2=10, mains=mains, freqs=freqs))
    assert out["failed"], out["status"]
    msg = out["failed"][0]
    assert "No signal on CH2 (the primary)" in msg
    assert "Nothing was driven at the full level" in msg
    assert "mains hum" in msg
    assert max(a for _, a in log) <= bt.TRANSFORMER_PROBE_VPK + 1e-9
    assert out["w"]._mode3_ceiling is None
    assert not out["points"]
    assert max(out["w"]._n_low) >= bt.CH2_MIN_N        # the hum did read as a signal


def test_bic10_1_dead_ch2_with_hum_inside_the_hum_zone_is_refused(monkeypatch):
    """Every frequency close to a mains harmonic (150 Hz … 1.5 kHz): the median decides,
    and one hum point does not vouch."""
    freqs = list(np.geomspace(150, 1500, 8))
    assert all(bt.near_mains(f, 20 / f, 50.0) for f in freqs)
    log = _hum_sim(monkeypatch, lambda s, f: 0j, 20e-3, 150.0)
    out = _run(_cfg(amplitude=8.0, freqs=freqs))
    assert out["failed"] and "No signal on CH2 (the primary)" in out["failed"][0]
    assert "close to mains hum" in out["failed"][0]
    assert max(a for _, a in log) <= bt.TRANSFORMER_PROBE_VPK + 1e-9


@pytest.mark.parametrize("n, probe2", [(2.0, 100), (25.0, 10)])
def test_bic10_1_valid_transformer_inside_the_hum_zone_runs(monkeypatch, n, probe2):
    """Control: a live transformer swept only where every point is close to hum."""
    h = _resonant(n)
    _hum_sim(monkeypatch, lambda s, f: h(f) / s.cfg.probe2, 2e-3, 150.0)
    out = _run(_cfg(amplitude=0.5, probe2=probe2, freqs=list(np.geomspace(150, 1500, 8))))
    assert not out["failed"], out["failed"]
    assert out["status"][-1] == "Done"


@pytest.mark.parametrize("n", [2.0, 25.0])
def test_bic10_1_live_ch2_with_hum_still_runs(monkeypatch, n):
    """Control: a connected primary with 5 mV of 50 Hz hum at the HS3 on a grid with
    50.24 Hz, through ×10 and ×100 probes."""
    h = _resonant(n)
    for probe2 in (10, 100):
        _hum_sim(monkeypatch, lambda s, f: h(f) / s.cfg.probe2, 5e-3, 50.0)
        out = _run(_cfg(amplitude=0.5, probe2=probe2,
                        freqs=list(np.geomspace(20, 20e3, 31))))
        assert not out["failed"], (probe2, out["failed"])
        assert out["status"][-1] == "Done"


def test_bic10_1_near_mains_and_live_reading():
    assert bt.near_mains(50.24, 20 / 50.24, 50.0)
    assert bt.near_mains(300.6, 20 / 300.6, 50.0)
    assert bt.near_mains(1e3, 20 / 1e3, 50.0)            # the 20th harmonic
    assert not bt.near_mains(39.9, 20 / 39.9, 50.0)
    assert not bt.near_mains(3e3, 20 / 3e3, 50.0)        # above the 40th harmonic
    assert not bt.near_mains(50.0, 0.4, 0)               # no mains set
    # one hum reading among noise does not vouch; a clean one does
    assert bt.ch2_live_n([0.01, 5.0, 0.02], [False, True, False]) == 0.02
    assert bt.ch2_live_n([0.01, 5.0, 0.6], [False, True, False]) == 0.6
    assert bt.ch2_live_n([0.01, 5.0, 0.02], [True, True, True]) == 0.02   # median
    assert bt.ch2_live_n([], []) == 0.0


def _tone_sim(monkeypatch, ratio, tones):
    """As _sim, plus narrowband pickup at CH2's HS3 input: tones = [(V pk, Hz)], each at a
    random phase per capture (a floating tip near an SMPS / LED driver). Logs (f, level)."""
    log = []

    class Sim(bt.SimBalance):
        def transfer_h(self, f):
            return ratio(self, f)

        def acquire(self, fs, n):
            log.append((self.f, self.amp))
            fs, x1, x2 = super().acquire(fs, n)
            t = np.arange(n) / fs
            for v, fi in tones:
                x2 = x2 + v * np.cos(2 * np.pi * fi * t + self.rng.uniform(0, 2 * np.pi))
            return fs, x1, x2

    monkeypatch.setattr(bt, "SimBalance", Sim)
    return log


_GRID = list(np.geomspace(20, 200e3, 25))


@pytest.mark.parametrize("v_hs3, i, offset", [
    (5e-3, 17, 1.01),       # the verifier's case: 50 mV at the tip, 1 % above 13.6 kHz
    (20e-3, 22, 0.999),     # 200 mV, 0.1 % below 92.8 kHz
    (50e-3, 14, 1.0),       # 500 mV exactly at 2.94 kHz, above the hum zone
])
def test_bic10_1_pickup_that_does_not_follow_the_generator_is_refused(monkeypatch, v_hs3, i,
                                                                      offset):
    """Fix-verify of BIC10-1: CH2 off the primary of a 25:1 transformer (×10, 4 V pk) but
    picking up a tone next to a sweep point above the hum zone. One clean reading of n ≈ 1
    vouched for CH2, and the full level ran at 18 frequencies with the true primary up to
    ~110 V pk before the 'lost' check fired. Now the reading is re-read at half the scan
    level: pickup does not halve, and the sweep is refused before full drive."""
    log = _tone_sim(monkeypatch, lambda s, f: 0j, [(v_hs3, _GRID[i] * offset)])
    out = _run(_cfg(amplitude=4.0, probe2=10, freqs=_GRID))
    assert out["failed"], out["status"]
    msg = out["failed"][0]
    assert "No signal on CH2 (the primary)" in msg
    assert "does not follow the generator" in msg
    assert "Nothing was driven at the full level" in msg
    assert max(a for _, a in log) <= bt.TRANSFORMER_PROBE_VPK + 1e-9
    assert out["w"]._mode3_ceiling is None
    assert not out["points"]
    assert max(out["w"]._n_low) >= bt.CH2_MIN_N        # the pickup did read as a signal
    # the re-read is at half the scan level, never above it
    assert any(abs(a - bt.TRANSFORMER_PROBE_VPK / 2) < 1e-12 for _, a in log)


@pytest.mark.parametrize("n, probe2", [(2.0, 100), (25.0, 10), (100.0, 10)])
def test_bic10_1_live_ch2_follows_the_generator(monkeypatch, n, probe2):
    """Control: a connected primary halves with the generator, at every turns ratio and
    probe, and the sweep runs."""
    h = _resonant(n)
    log = _tone_sim(monkeypatch, lambda s, f: h(f) / s.cfg.probe2, [])
    out = _run(_cfg(amplitude=min(0.5, 25.0 / n), probe2=probe2,
                    freqs=list(np.geomspace(20, 200e3, 13))))
    assert not out["failed"], out["failed"]
    assert out["status"][-1] == "Done"
    assert len(out["points"]) == 13
    full = [i for i, (_, a) in enumerate(log) if a > bt.TRANSFORMER_PROBE_VPK + 1e-9]
    # the scan, then the re-read at half and the scan level, before any full-level capture
    assert all(a <= bt.TRANSFORMER_PROBE_VPK + 1e-9 for _, a in log[:full[0]])
    assert any(abs(a - bt.TRANSFORMER_PROBE_VPK / 2) < 1e-12 for _, a in log[:full[0]])


def test_bic10_1_live_ch2_with_pickup_on_its_largest_reading_runs(monkeypatch):
    """Control: pickup on the live primary's largest reading (the resonance point) makes
    that one fail the re-read; the next largest reading vouches and the sweep runs."""
    h = _resonant(25.0)
    grid = list(np.geomspace(20, 200e3, 13))
    f_res = min(grid, key=lambda f: abs(f - 45e3))
    _tone_sim(monkeypatch, lambda s, f: h(f) / s.cfg.probe2, [(0.5, f_res)])
    out = _run(_cfg(amplitude=0.5, probe2=10, freqs=grid))
    assert not out["failed"], out["failed"]
    assert out["status"][-1] == "Done"


def test_bic10_1_level_change_during_the_re_read_stays_low(monkeypatch):
    """Control: the Amplifier tab lowers the level while the re-read runs: it is read again
    at the new level, nothing above the scan level, and the sweep runs at the new level."""
    h = _resonant(25.0)
    log = _tone_sim(monkeypatch, lambda s, f: h(f) / s.cfg.probe2, [])
    holder = {}
    Sim = bt.SimBalance

    class Sim2(Sim):
        def acquire(self, fs, n):
            w = holder.get("w")
            if (w is not None and not holder.get("done")
                    and abs(self.amp - bt.TRANSFORMER_PROBE_VPK / 2) < 1e-12):
                holder["done"] = True
                w.set_amplitude(0.02)
            return super().acquire(fs, n)

    monkeypatch.setattr(bt, "SimBalance", Sim2)
    cfg = _cfg(amplitude=0.5, freqs=list(np.geomspace(20, 200e3, 9)))
    w = bt.SweepWorker(cfg)
    holder["w"] = w
    failed, status = [], []
    w.failed.connect(failed.append)
    w.status.connect(status.append)
    w.run()
    assert holder.get("done")
    assert not failed, failed
    assert status[-1] == "Done"
    assert max(a for _, a in log) <= bt.TRANSFORMER_PROBE_VPK + 1e-9
    assert any(abs(a - 0.01) < 1e-12 for _, a in log)        # re-read at half of 0.02


def _pickup_sim(monkeypatch, ratio, tones, seed, fluct=0.0, scaled=False):
    """As _tone_sim, with the pickup's own random source (seed): each capture adds every
    tone at a random phase and a random fraction (1 − fluct … 1) of its amplitude (a
    burst-mode SMPS, a dimmer). scaled: the amplitude is per generator volt, i.e. the
    pickup's size follows the level by chance at every capture. Logs (f, level)."""
    log = []
    rr = np.random.default_rng(seed)

    class Sim(bt.SimBalance):
        def transfer_h(self, f):
            return ratio(self, f)

        def acquire(self, fs, n):
            log.append((self.f, self.amp))
            fs, x1, x2 = super().acquire(fs, n)
            t = np.arange(n) / fs
            for v, fi in tones:
                g = rr.uniform(1.0 - fluct, 1.0) * (self.amp if scaled else 1.0)
                x2 = x2 + v * g * np.cos(2 * np.pi * fi * t + rr.uniform(0, 2 * np.pi))
            return fs, x1, x2

    monkeypatch.setattr(bt, "SimBalance", Sim)
    return log


def _refused_before_full_drive(out, log):
    assert out["failed"], out["status"]
    msg = out["failed"][0]
    assert "No signal on CH2 (the primary)" in msg
    assert "Nothing was driven at the full level" in msg
    assert max(a for _, a in log) <= bt.TRANSFORMER_PROBE_VPK + 1e-9
    assert out["w"]._mode3_ceiling is None
    assert not out["points"]
    return msg


# the seeds are pickups that the size-only test (re-read at half and at the scan level,
# within 30 %) let through to the full level
@pytest.mark.parametrize("v_hs3, f_tone, probe2, seed", [
    # the verifier's 19.2 mV at 9011 Hz: 24 full-level captures
    *[(0.02, 9011.0, 10, s) for s in (4, 6, 14, 34)],
    # 27.5 mV at 13.8 kHz: 37 full-level captures
    *[(0.0275, 13.8e3, 10, s) for s in (1, 2, 4, 12)],
    # with a 1× CH2 lead
    *[(0.02, 9011.0, 1, s) for s in (4, 6)],
])
def test_bic10_1_fluctuating_pickup_is_refused(monkeypatch, v_hs3, f_tone, probe2, seed):
    """Second fix-verify of BIC10-1: a dead CH2 picking up a tone whose amplitude varies
    30–100 % from capture to capture. The re-reads at the scan level and at half of it
    matched within 30 % by chance (6 of 60 sweeps), and the full level put ~100 V pk on
    the primary. Now the phase of CH2 / CH1 must hold as well, over a second re-read at
    the scan level: refused before full drive."""
    log = _pickup_sim(monkeypatch, lambda s, f: 0j, [(v_hs3, f_tone)], seed, fluct=0.7)
    out = _run(_cfg(amplitude=4.0, probe2=probe2, freqs=_GRID))
    _refused_before_full_drive(out, log)


@pytest.mark.parametrize("v_hs3, f_tone, seed", [
    # the verifier's case: its leakage vouched at 20 kHz
    *[(0.453, 9969.0, s) for s in (2, 8, 9, 17)],
    # 23 full-level captures up to 4.3 kHz
    *[(0.161, 4565.0, s) for s in (11, 13, 19, 22)],
])
def test_bic10_1_steady_off_grid_tone_is_refused(monkeypatch, v_hs3, f_tone, seed):
    """Second fix-verify of BIC10-1: a strong steady tone up to 8 % off a sweep point leaks
    into the neighbouring points, with a size that depends on its phase at the capture:
    three readings could match within 30 % and vouch for a dead CH2. Refused."""
    log = _pickup_sim(monkeypatch, lambda s, f: 0j, [(v_hs3, f_tone)], seed)
    out = _run(_cfg(amplitude=4.0, probe2=10, freqs=_GRID))
    _refused_before_full_drive(out, log)


@pytest.mark.parametrize("seed", range(3))
def test_bic10_1_pickup_whose_size_follows_the_level_is_refused_by_its_phase(monkeypatch,
                                                                             seed):
    """The worst case for the size test: pickup that scales with the generator level at
    every capture (n = 2 at every reading) but at a random phase. Only the phase test can
    refuse it, and it does; with the phase test switched off it would vouch."""
    tone = [(2.0 / 10, _GRID[17])]          # 2 × the generator at the tip, ×10 probe
    log = _pickup_sim(monkeypatch, lambda s, f: 0j, tone, seed, scaled=True)
    out = _run(_cfg(amplitude=4.0, probe2=10, freqs=_GRID))
    msg = _refused_before_full_drive(out, log)
    assert "phase" in msg and "does not follow the generator" in msg
    # control: the size alone agrees, so without the phase test the full level would run
    monkeypatch.undo()                      # the plain simulator again (not two pickups)
    monkeypatch.setattr(bt, "CH2_FOLLOW_DEG", 360.0)
    log2 = _pickup_sim(monkeypatch, lambda s, f: 0j, tone, seed, scaled=True)
    _run(_cfg(amplitude=4.0, probe2=10, freqs=_GRID))
    assert max(a for _, a in log2) > bt.TRANSFORMER_PROBE_VPK


@pytest.mark.parametrize("n, q, probe2", [(2.0, 8.0, 100), (25.0, 8.0, 10), (5.0, 0.7, 1)])
def test_bic10_1_resonant_transformer_with_hum_and_noise_keeps_its_phase(monkeypatch, n, q,
                                                                         probe2):
    """Control: a linear transformer has the same H at every level, also near its HF
    resonance where the phase turns fast with frequency, and with hum and noise at CH2:
    the phase test passes and the sweep runs."""
    rr = np.random.default_rng(1)

    def h(f):
        u, s = f / 30e3, 1j * f
        return n / (1 - u * u + 1j * u / q) * (s / 5.0) / (1 + s / 5.0)

    class Sim(bt.SimBalance):
        def transfer_h(self, f):
            return h(f) / self.cfg.probe2

        def acquire(self, fs, nn):
            fs, x1, x2 = super().acquire(fs, nn)
            t = np.arange(nn) / fs
            x2 = x2 + 0.03 * np.cos(2 * np.pi * 50.0 * t + rr.uniform(0, 2 * np.pi))
            return fs, x1, x2 + rr.normal(0, 2e-3, nn)

    monkeypatch.setattr(bt, "SimBalance", Sim)
    amplitude = min(4.0, 0.9 * min(bt.TRANSFORMER_CEILING_VPK * probe2, bt.PRIMARY_MAX_VPK)
                    / (n * max(1.0, q)))
    out = _run(_cfg(amplitude=amplitude, probe2=probe2, resolution=16, freqs=_GRID))
    assert not out["failed"], out["failed"]
    assert out["status"][-1] == "Done"


def test_bic10_1_follow_fault_reasons():
    """The refusal says which test failed, not always 'half the level' (verifier's note)."""
    ff = bt.SweepWorker._follow_fault
    assert ff([2.0, 2.1, 2.0], [0.1, 0.12, 0.09], 2.05, 0.11) is None
    assert "clipped" in ff([2.0, float("nan"), 2.0], [0.1, float("nan"), 0.1], 2.0, 0.1)
    assert "below 0.5" in ff([0.4, 0.4, 0.4], [0.1] * 3, 0.45, 0.1)
    assert "re-reads differ" in ff([2.0, 4.0, 2.0], [0.1] * 3, 2.0, 0.1)
    assert "differ from the scan" in ff([2.0, 2.0, 2.0], [0.1] * 3, 3.0, 0.1)
    why = ff([2.0, 2.0, 2.0], [0.1, 1.5, 0.1], 2.0, 0.1)
    assert "phase" in why and "80°" in why
    # the phase wraps: −179° and +179° are 2° apart
    assert ff([2.0] * 3, [np.pi - 0.02, -np.pi + 0.02, np.pi - 0.01], 2.0, np.pi) is None


# --------------------------------------------------------------------------- BIC10-5
def test_bic10_5_ch2_dead_criterion():
    assert bt.ch2_dead(0.1, 3.6e-6)            # the simulated dead CH2 (−89 dB)
    assert bt.ch2_dead(0.5, 0.2e-3)            # pickup / crosstalk at −68 dB
    assert not bt.ch2_dead(0.1, 1e-3)          # a weak but live half at −40 dB
    assert not bt.ch2_dead(0.01, 1e-4)         # … also at a small level
    assert not bt.ch2_dead(3.5, 2e-3)          # 2 mV at the HS3 is a signal (−65 dB)


def _bal_cfg(mode, **kw):
    d = dict(mode=mode, freqs=list(np.geomspace(20, 100e3, 6)),
             amplitude=0.1 if mode == 1 else 0.2, probe1=10 if mode == 1 else 1,
             probe2=10 if mode == 1 else 1, c_in=40e-12)
    d.update(kw)
    return _cfg(**d)


@pytest.mark.parametrize("mode, advice", [(1, "half of the phase splitter has no signal"),
                                          (2, "amplifier input is a short")])
def test_bic10_5_dead_ch2_is_not_done(monkeypatch, mode, advice):
    """Before: 'Done' with balance −88.9 dB / −100 % (mode 1), Zin ≈ 1–2 Ω (mode 2)."""
    _sim(monkeypatch, lambda s, f: 0j)
    out = _run(_bal_cfg(mode))
    assert out["failed"], out["status"]
    msg = out["failed"][0]
    assert "No signal on CH2 at any frequency" in msg and advice in msg
    assert not out["points"]
    assert "Done" not in out["status"]


@pytest.mark.parametrize("amplitude", [0.1, 0.01])
def test_bic10_5_weak_live_phase_splitter_half_is_measured(monkeypatch, amplitude):
    """Control: one half at −40 dB (a dead tube's leakage) is a measurement, not 'no
    signal'."""
    _sim(monkeypatch, lambda s, f: -0.01 + 0j)
    out = _run(_bal_cfg(1, amplitude=amplitude, resolution=16))
    assert not out["failed"], out["failed"]
    assert out["status"][-1] == "Done"
    assert len(out["points"]) == 6
    db = bt.balance(out["points"][2]["H"])[0]
    assert db == pytest.approx(-40.0, abs=0.5)


def test_bic10_5_partly_dead_ch2_is_left_out_and_said(monkeypatch):
    _sim(monkeypatch, lambda s, f: 0j if f > 5e3 else -1.0 + 0j)
    out = _run(_bal_cfg(1))
    assert not out["failed"], out["failed"]
    st = out["status"][-1]
    assert st.startswith("No signal at CH2 at 2 frequencies"), st
    assert "left out" in st and "Done" not in out["status"]
    assert len(out["points"]) == 4
    assert all(p["freq"] < 5e3 for p in out["points"])


def test_bic10_5_measure_open_with_partly_dead_ch2_is_refused(monkeypatch):
    class Sim(bt.SimBalance):
        def transfer_h(self, f):
            return 0j if f > 5e3 else super().transfer_h(f)

    monkeypatch.setattr(bt, "SimBalance", Sim)
    out = _run(_bal_cfg(2, calibrating=True))
    assert out["status"][-1].startswith("Calibration not stored: no signal at CH2"), \
        out["status"][-1]


def _wait(app, tab):
    tab.worker.wait(60000)
    for _ in range(5):
        app.processEvents()


def _zin_tab(app):
    tab = bt.BalanceTab()
    tab.mode.setCurrentIndex(2)
    tab.fstart.setText("20")
    tab.fstop.setText("20k")
    tab.ppd.setValue(2)
    return tab


def test_bic10_5_measure_open_with_dead_ch2_is_not_stored(app, monkeypatch):
    """Before: 'Open calibration stored', 'at 1 kHz open ∥ 41626468 pF', subtracted from
    every later sweep."""
    monkeypatch.setattr(bt, "wait", lambda s, stop=None: None)
    _sim(monkeypatch, lambda s, f: 0j)
    tab = _zin_tab(app)
    tab.simulate.setChecked(True)
    tab.start(calibrate=True)
    _wait(app, tab)
    assert tab.open_cal is None
    assert "No signal on CH2" in tab.status.text()
    assert tab.cal_label.text() == ""
    tab.close()


# --------------------------------------------------------------------------- BIC10-6
class _NoRun(bt.SweepWorker):
    """Captures the cfg; never opens anything."""
    cfgs = []

    def run(self):
        _NoRun.cfgs.append(self.cfg)


def test_bic10_6_simulated_open_cal_is_not_applied_to_hs3_sweeps(app, monkeypatch):
    monkeypatch.setattr(bt, "wait", lambda s, stop=None: None)
    tab = _zin_tab(app)
    tab.simulate.setChecked(True)
    tab.start(calibrate=True)
    _wait(app, tab)
    assert tab.status.text() == "Open calibration stored"
    assert tab.open_cal and tab.open_cal_simulate is True
    assert "Simulate" in tab.cal_label.text()
    assert "not applied" not in tab.cal_label.text()

    _NoRun.cfgs = []
    monkeypatch.setattr(bt, "SweepWorker", _NoRun)
    tab.simulate.setChecked(False)                 # the real measurement
    assert "not applied to HS3 sweeps" in tab.cal_label.text()
    tab.start()
    _wait(app, tab)
    cfg = _NoRun.cfgs[-1]
    assert cfg.simulate is False
    assert cfg.open_cal is None                    # before: the simulated 1 MΩ ∥ 103 pF
    assert "measured in Simulate" in cfg.open_cal_note
    # the Result box says the model was used, and why
    tab.points[2] = [dict(run=tab._run, mode=2, freq=f, H=0.5 + 0j, clip=False, v1=0.2,
                          v2=0.1, calibrating=False, z=1e5 + 0j, outside_cal=False)
                     for f in (20.0, 1e3, 20e3)]
    tab._redraw()
    s = _plain(tab.summary.text())
    assert "the open calibration was measured in Simulate: not applied to HS3 sweeps" in s
    assert "1 MΩ ∥ 100 pF" in s
    assert "1 MΩ × 1 ∥ CH2 capacitance" in _plain(tab.key.text())

    # still applied in Simulate
    tab.simulate.setChecked(True)
    tab.start()
    _wait(app, tab)
    assert _NoRun.cfgs[-1].open_cal is tab.open_cal
    assert _NoRun.cfgs[-1].open_cal_note == ""
    tab.close()


def test_bic10_6_hs3_open_cal_is_not_applied_in_simulate(app, monkeypatch):
    _NoRun.cfgs = []
    monkeypatch.setattr(bt, "SweepWorker", _NoRun)
    tab = _zin_tab(app)
    tab.open_cal = [(20.0, 1e-6 + 1e-8j), (20e3, 1e-6 + 1e-5j)]
    tab.open_cal_simulate = False
    tab.simulate.setChecked(True)
    tab.start()
    _wait(app, tab)
    assert _NoRun.cfgs[-1].open_cal is None
    assert "measured on the HS3" in _NoRun.cfgs[-1].open_cal_note
    tab.simulate.setChecked(False)
    tab.start()
    _wait(app, tab)
    assert _NoRun.cfgs[-1].open_cal is tab.open_cal
    tab.close()


# --------------------------------------------------------------------------- BIC10-8
def test_bic10_8_key_and_summary_describe_the_shown_sweep(app, monkeypatch):
    """Before: after CH2 → ×10 and 500 pF (no new sweep) the key said '1 MΩ × 10' and the
    Result box '1 MΩ ∥ 500 pF, scaled by the ×10 CH2 probe'; a later Measure open flipped
    the key to 'open calibration' for a sweep computed without one."""
    monkeypatch.setattr(bt, "wait", lambda s, stop=None: None)
    tab = _zin_tab(app)
    tab.simulate.setChecked(True)
    tab.start()
    _wait(app, tab)
    assert tab.status.text() == "Done"
    z_before = [p["z"] for p in tab.points[2]]
    key0, sum0 = _plain(tab.key.text()), _plain(tab.summary.text())
    assert "1 MΩ × 1 ∥ CH2 capacitance" in key0
    assert "1 MΩ ∥ 100 pF, scaled by the ×1 CH2 probe" in sum0

    tab.probe2.setCurrentIndex(1)                   # ×10, no new sweep
    tab.c_in.setValue(500)
    tab._redraw()
    assert _plain(tab.key.text()) == key0
    assert "1 MΩ ∥ 100 pF, scaled by the ×1 CH2 probe" in _plain(tab.summary.text())

    tab.probe2.setCurrentIndex(0)
    tab.start(calibrate=True)                       # Measure open after the sweep
    _wait(app, tab)
    assert tab.open_cal
    assert [p["z"] for p in tab.points[2]] == z_before
    assert "open calibration" not in _plain(tab.key.text())
    assert "1 MΩ × 1 ∥ CH2 capacitance" in _plain(tab.key.text())
    assert "no open calibration" in _plain(tab.summary.text())

    tab.start()                                     # a new sweep uses the calibration
    _wait(app, tab)
    assert "the HS3's own input (open calibration) taken out" in _plain(tab.key.text())
    assert "no open calibration" not in _plain(tab.summary.text())
    tab.close()
