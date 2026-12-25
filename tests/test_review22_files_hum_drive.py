"""Twenty-second review: hum & noise, B+, Bias & balance and the files (HB22, OD22, DS22-4).

HB22-1  rectifier pulses are named although weak hum reads the mains frequency 1 Hz off.
HB22-2  B+ ripple map: microvolts that may come through the ground condemn no capacitor.
HB22-3  B+ sag: the first look at 1 mV is not refused for a buzz beside the tone.
OD22-1  a second resonance higher than Lp with C gives no wrong peak and no shorted turn.
OD22-2  a Load changed during the drive test ends it, as in the other power runs.
OD22-3  a reference with its phase wrapped to ±180° is unwrapped as a sweep is.
OD22-4  a short file under a long header without separators still has its columns.
OD22-5  grouped frequencies: falling ones, and those that rise either way.
OD22-6  a speaker file: rows left out and a missing phase column are both said.
DS22-4  FFT reference: names of several words in a file separated by spaces.

"Guard" tests pass before the fixes as well. Simulated devices only, no HS3.
"""
import math

import numpy as np
import pytest

from test_fix21_files_fft_hum import _file, _sag, app, boxes            # noqa: F401
import bode_refs                                                        # noqa: E402
import bplus_analysis as ba                                             # noqa: E402
import crackle_analysis as ca                                           # noqa: E402
import opt_model as om                                                  # noqa: E402
import spectrum_csv                                                     # noqa: E402
import test_drive_mode as tdm                                           # noqa: E402
from impedance_tab import ZoutTab                                       # noqa: E402
from test_fix19_hum import _records, _train                             # noqa: E402


# --------------------------------------------------------------------------- #
# HB22
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("hz, off", [(100.02, 1.2), (100.02, -0.8), (119.96, 0.9), (60.02, 0.7)])
def test_hb22_1_weak_hum_reads_the_mains_wrong(hz, off):
    """5 µV of hum in 150 µV of noise: found in 2 of 22 records, 1 Hz off. All 1500 pulses of
    the rectifier were 'CH1 crackles on its own'."""
    mains = hz if hz < 70 else hz / 2
    ev, recs = _train(30.0, hz, 0.6, 1e-4), _records(30.0, None)
    for r in recs[1:3]:
        for st in r["ch"].values():
            st.update(mains=mains + off, mains_found=True, mains_sure=False)
    c = ca.summarize(recs, ev, [0, 1])["ch"][0]
    assert c["n_pulse"] == c["n"] == len(ev)
    assert {e["pulse"] for e in ev} == {round(hz)}


def _node(name, v, **k):
    return dict(name=name, dc=300.0, lines=[dict(k=2, v=v, present=True, upper=v)], **k)


@pytest.mark.parametrize("here, level", [(120e-6, "warn"), (300e-6, "warn"), (5e-3, "bad")])
def test_hb22_2_ripple_that_may_come_through_the_ground(monkeypatch, here, level):
    """12 µV after 22 mV: 'works as 1.92 µF of the 22 µF fitted … replace it'."""
    v = dict(prev=22e-3, m=here)
    monkeypatch.setattr(ba, "line", lambda q, k: (v[q], True, 0.0))
    r = dict(atten_db=None, lower=False, notes=[], missing="")
    # a stage of 100 Ω: the capacitor fitted would leave far less
    levels = ba._stage("prev", "m", dict(kind=ba.RC, value=100.0, c_uf=10000.0), 2, 100.0, r)
    text = " ".join(r["notes"])
    assert levels == [level], text
    assert ("probe's ground" in text) == (level == "warn")


@pytest.mark.parametrize("here, level", [(100e-6, "warn"), (5e-3, "bad")])
def test_hb22_2_more_ripple_than_before(monkeypatch, here, level):
    v = dict(prev=here / 2, m=here)
    monkeypatch.setattr(ba, "line", lambda q, k: (v[q], True, 0.0))
    r = dict(atten_db=None, lower=False, notes=[], missing="")
    assert ba._stage("prev", "m", dict(kind=ba.RC, value=100.0, c_uf=47.0), 2, 100.0,
                     r) == [level]


def _beat(n, ch, x):
    """Buzz beside the tone at CH1: at 1 mV drive as large as the tone, later nothing."""
    if ch:
        return x
    t = np.arange(len(x)) / 97656.25
    return x + 0.008 * np.sin(2 * np.pi * 1003.0 * t)


def test_hb22_3_a_buzz_at_the_first_look(monkeypatch):
    """'CH1's signal comes and goes: a loose lead' for a good amplifier."""
    _, st, fail, _ = _sag(monkeypatch, _beat, steps=3)
    assert not fail, fail
    assert st[-1].startswith("Done")


# --------------------------------------------------------------------------- #
# OD22-1, OD22-2
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", [2, 6, 40, 122, 140, 207])
def test_od22_1_a_second_resonance_higher_than_the_first(seed):
    """Rc read 0.16 … 0.4 of the true one: 'a shorted turn' for a healthy transformer."""
    g = np.random.default_rng(seed)
    f = np.geomspace(10, 200e3, 53)
    s = 2j * np.pi * f
    p = dict(rw=0.4, ll=10 ** g.uniform(-2.2, -1.3) / 625, lm=10 ** g.uniform(0.7, 2) / 625,
             c=10 ** g.uniform(-9.6, -8.8) * 625, rc=4e3 * 10 ** g.uniform(1.2, 2) / 625)
    f2, l2, q2 = g.uniform(20e3, 90e3), 10 ** g.uniform(-5, -4), g.uniform(5, 25)
    w2 = 2 * math.pi * f2
    z = om.z_secondary(f, p) + 1 / (1 / (s * l2) + s / (l2 * w2 ** 2) + 1 / (w2 * l2 * q2))
    r = om.fit(f, z)
    assert r["p"]["rc"] == pytest.approx(p["rc"], rel=0.1)
    assert om.rc_low(r["p"], 8.0) is None


def test_od22_1_a_low_rc_beside_a_poor_fit_is_no_proof():
    res = dict(p=dict(om.SIM, rc=20.0), rms_db=9.0, rms_deg=40.0, n_points=50)
    text = " ".join(om.model_warnings(res, 8.0))
    assert "shorted turn" in text and "no proof" in text
    res.update(rms_db=0.05, rms_deg=0.3)
    text = " ".join(om.model_warnings(res, 8.0))
    assert "shorted turn" in text and "no proof" not in text


@pytest.mark.parametrize("l0, l1", [(8.0, 4.0), (8.0, 16.0), (4.0, 8.0)])
def test_od22_2_a_changed_load_ends_the_drive_test(l0, l1):
    """The steps before it kept the power into the old load: a curve folded back, and one step
    at 56 W with Max. output power 30 W."""
    def on_point(w, p):
        if len(seen) == 6:
            w.set_setup(load=l1)
        seen.append(p["power"])
    seen = []
    out = tdm._run(tdm._cfg(load=l0), on_point)
    assert not out["failed"]
    assert out["status"][-1].startswith("Done — ⚠ load changed from")
    assert len(seen) == 7 and all(a < b for a, b in zip(seen, seen[1:]))


def test_od22_2_guard_the_same_load_pushed_again():
    out = tdm._run(tdm._cfg(), lambda w, p: w.set_setup(load=8.0))
    assert not out["failed"] and "load changed" not in out["status"][-1]


# --------------------------------------------------------------------------- #
# OD22-3 … OD22-6, DS22-4
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("low", [-180.0, 0.0])
def test_od22_3_wrapped_phase(tmp_path, low):
    """An inverting stage from -135° at 10 Hz to -248°: other programs write it within ±180°
    (or 0 … 360°), and half the curve lay 360° off."""
    f = np.geomspace(10, 100e3, 41)
    ph = -180.0 + np.degrees(np.arctan(10 / f)) - np.degrees(np.arctan(f / 40e3))
    rows = "".join(f"{a:.6g},20.0,{(b - low) % 360 + low:.3f}\n" for a, b in zip(f, ph))
    pts = bode_refs.load_bode_csv(_file(tmp_path, "freq_hz,gain_db,phase_deg\n" + rows))
    assert np.allclose([p["phase_deg"] for p in pts], ph, atol=0.01)


def test_od22_3_guard_an_unwrapped_phase_is_kept(tmp_path):
    f = np.geomspace(10, 1e6, 41)
    ph = -400.0 * (np.log10(f) - 1) / 5
    rows = "".join(f"{a:.6g},20.0,{b:.3f}\n" for a, b in zip(f, ph))
    pts = bode_refs.load_bode_csv(_file(tmp_path, "freq_hz,gain_db,phase_deg\n" + rows))
    assert np.allclose([p["phase_deg"] for p in pts], ph, atol=0.01)


@pytest.mark.parametrize("sep", [";", "\t"])
def test_od22_4_a_short_file_under_a_long_header(tmp_path, sep):
    head = "".join(f"* line {i} of a header, without columns\n" for i in range(6))
    rows = "".join(f"{f}{sep}{g}{sep}-10,5\n" for f, g in (("20", "0,25"), ("200", "1,25"),
                                                           ("2000", "2,25")))
    pts = bode_refs.load_bode_csv(_file(tmp_path, head + rows))
    assert [(p["freq_hz"], p["gain_db"]) for p in pts] == [(20, 0.25), (200, 1.25), (2000, 2.25)]


@pytest.mark.parametrize("freqs", [
    [20, 100, 1000, 5000, 20000], [20000, 5000, 1000, 100, 20], [1000, 2000, 10000, 50000],
    [50000, 10000, 2000, 1000]])
@pytest.mark.parametrize("sep", [";", "\t"])
def test_od22_5_grouped_frequencies(tmp_path, freqs, sep):
    """'10,000 <tab> 26.123' read as 10 Hz and 26123 dB where the frequencies fall, or all are
    above 1 kHz."""
    rows = "".join(f"{f:,}{sep}{26.123 - i:.3f}\n" for i, f in enumerate(freqs))
    pts = bode_refs.load_bode_csv(_file(tmp_path, f"freq{sep}gain\n" + rows))
    assert sorted(p["freq_hz"] for p in pts) == sorted(freqs)
    assert all(20 < p["gain_db"] < 27 for p in pts)


def test_od22_6_both_notes_on_a_speaker_file(tmp_path):
    import impedance_tab
    p = _file(tmp_path, "freq,ohm\n20,8.1\n100,x1y\n1000,6.5\n10000,9.2\n")
    curve, has_phase = impedance_tab.load_speaker(p)
    curve.skipped = 1
    t = ZoutTab()
    t.set_speaker(curve, "f.txt", has_phase=has_phase)
    text = t.status.text()
    assert "1 row of the file could not be read as numbers and is missing" in text
    assert "no phase column" in text


@pytest.mark.parametrize("head", ["Frecuencia (Hz) Nivel (dB)", "Taajuus (Hz) Taso (dB)",
                                  "Frequency (Hz) Level (dB)"])
@pytest.mark.parametrize("off", [-100.0, 60.0])
def test_ds22_4_names_of_several_words(tmp_path, head, off):
    f = np.arange(1, 200) * 10.0
    y = off + np.where(f == 1000, 40, 0) + np.sin(f)
    d = spectrum_csv.load(_file(tmp_path, head + "\n" + "\n".join(
        f"{a:.1f} {b:.2f}" for a, b in zip(f, y))))
    d = d[0] if isinstance(d, tuple) else d
    assert np.allclose(d["f"], f) and np.allclose(d["dbv"], y, atol=0.01)
