"""Sixth review, DSP findings DSP6-1 … DSP6-7 (synthetic data only, no instrument)."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hum_analysis as ha  # noqa: E402
import step_analysis as sa  # noqa: E402
import thd_analysis as ta  # noqa: E402
import xy_analysis as xa  # noqa: E402

FS, N = 10e6, 131072


# --------------------------------------------------------------------------- DSP6-1
def test_dsp6_1_fold_exact_bin_boundaries():
    """Exact fs/f and bin boundaries put every sample on an integer u·m; the old cast
    floored rounding-down values into the previous bin (linear 5 kHz transfer: dev_rms
    0.33 %, gain 0.969)."""
    # direct XY fold: a ramp whose samples should land exactly in their own bin
    fs, n, m = 3.125e6, 131072, 625
    x = (np.arange(n) % m).astype(float)
    assert np.max(np.abs(xa.fold(x, fs, 5000.0, m) - np.arange(m))) < 1e-9

    # the same construct in step_analysis.fold (EDGE_AT shifts the bin boundary by 0.1)
    per, ms = 1000.0, 1000
    xx = ((np.arange(20000) + 100) % ms).astype(float)
    assert np.max(np.abs(sa.fold(xx, 0.0, per, ms) - np.arange(ms))) < 1e-9

    # linear 5 kHz transfer with a phase shift, noiseless: no distortion floor
    t = 0.3 + np.arange(n) / fs
    u = 0.2 * np.sin(2 * np.pi * 5000.0 * t)
    y = 0.2 * np.sin(2 * np.pi * 5000.0 * (t - 20e-6))
    xm = xa.bins_for(3.125e6, 5000.0)
    r = xa.metrics(xa.transfer(xa.fold(u, 3.125e6, 5000.0, xm),
                              xa.fold(y, 3.125e6, 5000.0, xm)))
    assert r["dev_rms"] < 1e-6
    assert r["gain"] == pytest.approx(1.0, rel=1e-6)


# --------------------------------------------------------------------------- DSP6-2
@pytest.mark.parametrize("kw", [dict(bandwidth=1.0),
                                dict(bandwidth=50e3, f_low=60e3)])
def test_dsp6_2_empty_thdn_band_refused(kw):
    """An empty band returned THD+N 0 %, SNR inf, noise 0 V and f_low > f_high."""
    fs, n = 500e3, 65536
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * 1000.0 * t)
    with pytest.raises(ValueError, match="band is empty"):
        ta.analyze(x, fs, f0_hint=1000.0, **kw)


# --------------------------------------------------------------------------- DSP6-3
def test_dsp6_3_gated_burst_sidebands_and_continuous_line():
    """10 % duty burst: ±3 spacings (and no main-lobe margin) read 8.2 mV instead of
    11.1 mV, verdict note; the sideband window now follows the burst spread."""
    rng = np.random.default_rng(2)
    t = np.arange(N) / FS + 0.37
    ph = (t * 1000.0) % 1.0
    gate = (np.abs(ph - 0.5) < 0.05).astype(float)
    osc = 0.05 * gate * np.sin(2 * np.pi * 1.234e6 * t)
    x = 2 * np.sin(2 * np.pi * 1000.0 * t) + osc + rng.normal(0, 0.3e-3, N)
    true_rms = math.sqrt(float(np.mean(osc ** 2)))
    assert true_rms > sa.OSC_WARN
    r = sa.oscillation(x, FS, 1000)
    assert r["level"] == pytest.approx(true_rms, rel=0.05)
    assert r["verdict"] == "oscillation"
    assert r["line_f"] == pytest.approx(1.234e6, abs=3e3)

    # a continuous line between the tone's harmonics keeps its level (no sideband blow-up)
    rng = np.random.default_rng(1)
    t = np.arange(N) / FS + 0.3
    line = 0.035 * math.sqrt(2) * np.sin(2 * np.pi * 337.05e3 * t)
    x = 2 * np.sin(2 * np.pi * 1000.0 * t) + line + rng.normal(0, 0.3e-3, N)
    r = sa.oscillation(x, FS, 1000)
    assert r["level"] == pytest.approx(0.035, rel=0.03)
    assert r["verdict"] == "oscillation"


# --------------------------------------------------------------------------- DSP6-4
def test_dsp6_4_clipped_driven_capture_has_clipped_verdict():
    """A clipped low-frequency tone's harmonics were reported as oscillation (500 Hz
    clipped: 0.197 V at 20.45 kHz; 1 kHz clipped: 62 mV at 101 kHz). The clipped flag
    suppresses the verdict; the result keys are unchanged."""
    t = np.arange(N) / FS
    sq500 = sum((4 / np.pi) * 5 * np.sin(2 * np.pi * 500.0 * k * t) / k
                for k in range(1, 40, 2))
    r0 = sa.oscillation(sq500, FS, 500)
    r1 = sa.oscillation(sq500, FS, 500, clipped=True)
    assert set(r1) == set(r0)
    assert r1["verdict"] == "clipped"
    assert r0["verdict"] != "clipped"       # the raw harmonics really were flagged

    sq1k = sum((4 / np.pi) * 5 * np.sin(2 * np.pi * 1000.0 * k * t) / k
               for k in range(1, 202, 2))
    assert sa.oscillation(sq1k, FS, 1000)["line_f"] > 100e3
    r = sa.oscillation(sq1k, FS, 1000, clipped=True)
    assert r["verdict"] == "clipped"
    assert r["masked"] > 0                  # harmonics above 100 kHz are masked too

    # idle captures are not given the driven "clipped" verdict; a driven clean one is
    clean = 2 * np.sin(2 * np.pi * 1000.0 * t)
    assert sa.oscillation(clean, FS, None, clipped=True)["verdict"] == "ok"
    assert sa.oscillation(clean, FS, 1000, clipped=True)["verdict"] == "clipped"


# --------------------------------------------------------------------------- DSP6-5
def test_dsp6_5_hum_median_correction_is_exact():
    """Wilson–Hilferty was 0.39 % low at 2 averages; thd_analysis.gamma_median is exact."""
    for k in (1, 2, 3, 4, 10):
        assert ha._median_correction(k) == pytest.approx(1.0 / ta.gamma_median(k),
                                                         rel=1e-12)
    assert ha._median_correction(2) != pytest.approx(1 / (1 - 1 / 18) ** 3, rel=1e-4)


# --------------------------------------------------------------------------- DSP6-6
def test_dsp6_6_nyquist_spectrum_vrms():
    """The displayed spectrum_vrms at Nyquist was sqrt(2) too high (unit tone: 1.414)."""
    n = 1024
    x = (-1.0) ** np.arange(n)          # unit Nyquist tone, A = 1
    pbin, tone, nn, _, _, _ = ta.power_spectrum(x)
    assert nn == n and n % 2 == 0
    assert tone[-1] == pytest.approx(1.0, rel=1e-9)
    assert pbin[-1] > 0


# --------------------------------------------------------------------------- DSP6-7
def test_dsp6_7_burst_buffer_ends_at_zero_crossing_without_step():
    """5 kHz 50 ms burst at quiet_rel 0.05 switched the amplitude at a sample 0.021 rad
    off the zero crossing: a step of 40 % of the quiet-tone amplitude at the measured
    edge. The end sample is now the sample nearest a zero crossing and the last cycle
    tapers smoothly to the quiet level."""
    fa, n_buf = 50e6 / 96, 262144
    f, burst_s, q = 5000.0, 0.05, 0.05
    buf, f_act, nb = sa.burst_buffer(n_buf, fa, f, burst_s, q)
    tone = np.sin(2 * np.pi * (f_act / fa) * np.arange(n_buf))
    # whole cycles in the buffer: seamless loop
    assert f_act * n_buf / fa == pytest.approx(round(f_act * n_buf / fa))
    # the requested duration is kept within half a period
    period = n_buf / round(f_act * n_buf / fa)
    assert abs(nb - burst_s * fa) <= period
    # at the edge sample the phase is at a zero crossing (within half the sample step)
    assert abs(tone[nb]) <= math.sin(math.pi * round(f_act * n_buf / fa) / n_buf) * 1.01
    # no amplitude step at the edge: the last samples follow the quiet tone, and the
    # boundary jump is no larger than the quiet waveform's own slope
    assert abs(buf[nb - 1] - q * tone[nb - 1]) < 0.01 * q
    assert abs(buf[nb] - q * tone[nb]) < 1e-12
    assert abs(buf[nb] - buf[nb - 1]) < 0.15 * q
    # the burst still plays at full amplitude and quiet at q
    assert np.max(np.abs(buf[:nb])) == pytest.approx(1.0, abs=1e-6)
    assert np.max(np.abs(buf[nb:])) == pytest.approx(q, abs=1e-6)
