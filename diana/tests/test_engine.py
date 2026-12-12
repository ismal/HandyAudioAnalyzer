"""Engine tests, brief section 8. Run:  python -m pytest diana/tests -q -s"""
import cmath
import math

import numpy as np
import pytest

from diana import engine as E
from synth import AMP, F0, FS, LSB, N, db, synth, synth_pair, thd_true

HARM = {2: (-60.0, 0.3), 3: (-70.0, -1.0), 5: (-80.0, 2.0)}       # H4 absent


# 1 ------------------------------------------------------------------------- #
def test_1_dft_and_goertzel_equal_direct_sum():
    rng = np.random.default_rng(1)
    x = rng.normal(size=1000)
    for w in (0.1234567, 1.0, 2.9):
        direct = sum(v * cmath.exp(-1j * w * i) for i, v in enumerate(x))
        assert abs(E.dft_at(x, w) - direct) / abs(direct) < 1e-9
        assert abs(E.goertzel(x, w) - direct) / abs(direct) < 1e-9
    X = np.fft.fft(x)
    assert abs(E.dft_at(x, 2 * math.pi * 17 / 1000) - X[17]) / abs(X[17]) < 1e-9


# 2 ------------------------------------------------------------------------- #
def test_2_single_noise_free_capture():
    rng = np.random.default_rng(2)
    x, _, f = synth(rng, harm=HARM)
    cap = E.analyse(x, K=10, fs=FS)
    f_meas = cap.w * FS / (2 * math.pi)
    assert abs(f_meas - f) / f < 1e-6
    for k, (ldb, psi) in HARM.items():
        a = cap.a[k - 1] / cap.a[0]
        assert abs(db(abs(a)) - ldb) < 0.05, k
        assert abs(cmath.phase(a * cmath.exp(-1j * psi))) < 0.02, k
    thd = math.sqrt(sum(abs(cap.a[k - 1] / cap.a[0]) ** 2 for k in range(2, cap.K + 1)))
    assert abs(db(thd) - db(thd_true(HARM))) < 0.01
    assert abs(db(cap.thdn) - db(thd_true(HARM))) < 0.01            # THD+N = THD
    assert db(cap.noise) < -110, db(cap.noise)                       # residual after all


# 3 ------------------------------------------------------------------------- #
def _run(n, seed=3, noise=LSB, harm=HARM, K=10, drift=1e-4, f=F0, **kw):
    rng = np.random.default_rng(seed)
    acc = E.Accumulator()
    for _ in range(n):
        x, _, _ = synth(rng, harm=harm, noise=noise, lsb=LSB, drift=drift, f=f, **kw)
        acc.add(E.analyse(x, K=K, fs=FS, lsb=LSB), FS)
    return acc.results()


def test_3_averaging_200_noisy_rounded_captures():
    r50, r = _run(50), _run(200)
    h = {x["k"]: x for x in r["harmonics"]}
    for k, (ldb, _) in HARM.items():
        tol = 0.3 if ldb > -75 else 1.0
        assert abs(h[k]["level_db"] - ldb) < tol, (k, h[k]["level_db"])
        assert h[k]["found"], k
    assert not h[4]["found"]                                    # absent harmonic
    # noise of the mean per harmonic vs prediction (sqrt N law)
    g, S, S2 = E.bh4(N)
    sigma2 = LSB ** 2 + LSB ** 2 / 12
    for rr, n in ((r50, 50), (r, 200)):
        pred = db(math.sqrt(4 * sigma2 * S2 / S ** 2 / n) / AMP)
        for x in rr["harmonics"][1:]:
            assert abs(x["noise_db"] - pred) < 3.0, (n, x["k"], x["noise_db"], pred)
    thd_t = thd_true(HARM)
    assert abs(r["thd_db"] - db(thd_t)) < 0.1, (r["thd_db"], db(thd_t))
    thdn_t = math.sqrt(thd_t ** 2 + sigma2 / (AMP ** 2 / 2))
    assert abs(r["thdn_db"] - db(thdn_t)) < 0.3, (r["thdn_db"], db(thdn_t))
    assert abs(r["freq"] - F0) < 0.05, r["freq"]
    print(f"\n[3] 200 captures: THD {r['thd_db']:.2f} dB (true {db(thd_t):.2f}), "
          f"THD+N {r['thdn_db']:.2f} (true {db(thdn_t):.2f}), f {r['freq']:.4f} Hz, "
          f"noise/harmonic {r['harmonics'][1]['noise_db']:.1f} dB (n=200) vs "
          f"{r50['harmonics'][1]['noise_db']:.1f} dB (n=50)")


# 4 ------------------------------------------------------------------------- #
def test_4_residual_period_has_harmonic_shape():
    harm = {2: (-40.0, 0.5), 3: (-45.0, -2.0)}
    r = _run(200, seed=4, harm=harm, K=5)
    res = r["residual"]
    FB = len(res)
    th = (np.arange(FB) + 0.5) * 2 * math.pi / FB
    shape = sum(AMP * 10 ** (d / 20) * np.cos(k * th + p) for k, (d, p) in harm.items())
    err = np.sqrt(np.mean((res - shape) ** 2)) / np.sqrt(np.mean(shape ** 2))
    print(f"\n[4] residual vs harmonic shape: rms difference {100 * err:.2f} %")
    assert err < 0.03


# 5 ------------------------------------------------------------------------- #
def _pure_sine_false_found(seed):
    r = _run(16, seed=seed, harm={}, K=50, f=400.0, drift=0.0)
    return r, sum(1 for x in r["harmonics"][1:] if x["found"])


def test_5_pure_sine_no_noise_only_harmonic_counted():
    r, nf = _pure_sine_false_found(5)
    assert r["K"] == 50
    assert nf == 0 and r["thd_is_limit"], nf
    ok = sum(1 for s in range(20) if _pure_sine_false_found(100 + s)[1] == 0)
    print(f"\n[5] pure sine, H2-H50, 16 captures: THD {E.fmt_db(r['thd_db'], True)}; "
          f"runs with no false harmonic: {ok}/20")
    assert ok >= 18


# 6 ------------------------------------------------------------------------- #
def test_6_thdn_band():
    rng = np.random.default_rng(6)
    # aliased non-harmonic image at 23.1 kHz, -50 dB: removed by a 20 kHz band
    x, _, _ = synth(rng, extra=[(23100.0, AMP * 10 ** (-50 / 20))], noise=1e-7)
    cap = E.analyse(x, K=10, fs=FS, band=20000)
    assert abs(db(cap.thdn) - (-50)) < 0.5
    assert db(cap.thdn_band) < -80, db(cap.thdn_band)
    # hum at 1.5 bins still counts with a band
    fh = 1.5 * FS / N
    x, _, _ = synth(rng, extra=[(fh, AMP * 10 ** (-50 / 20))], noise=1e-7)
    cap = E.analyse(x, K=10, fs=FS, band=20000)
    assert abs(db(cap.thdn_band) - db(cap.thdn)) < 2.0, (db(cap.thdn_band), db(cap.thdn))
    assert db(cap.thdn_band) > -58
    # band below H2 is ignored
    cap = E.analyse(x, K=10, fs=FS, band=1.5 * F0)
    assert cap.band_ignored and cap.thdn_band is None


# 7 ------------------------------------------------------------------------- #
def test_7_clip_periods_small_signal_nyquist():
    rng = np.random.default_rng(7)
    x, raw, _ = synth(rng, amp=1.2, lsb=LSB)              # beyond +-1 V -> clipped codes
    assert E.is_clipped(raw, -1024, 1023)
    x, raw, _ = synth(rng, amp=0.8, lsb=LSB)
    assert not E.is_clipped(raw, -1024, 1023)
    for periods, ok in ((2.0, False), (3.2, False), (4.5, True)):
        x, _, _ = synth(rng, f=periods * FS / N)
        if ok:
            cap = E.analyse(x, fs=FS)
            assert abs(cap.periods - 4.5) < 1e-3
        else:
            with pytest.raises(E.MeasureError):
                E.analyse(x, fs=FS)
    # small noisy signal: amplitude 8 LSB, noise 1.5 LSB -> right frequency every capture
    bad = 0
    for _ in range(50):
        x, _, f = synth(rng, amp=8 * LSB, noise=1.5 * LSB, lsb=LSB)
        cap = E.analyse(x, fs=FS, lsb=LSB)
        bad += abs(cap.w * FS / (2 * math.pi) - f) / f > 0.005
    assert bad == 0, bad
    with pytest.raises(E.MeasureError):                   # < 4 LSB refused
        E.analyse(synth(rng, amp=3 * LSB, lsb=LSB)[0], fs=FS, lsb=LSB)
    # harmonic within 2 bins of Nyquist left out
    f5 = (N / 2 - 1.5) / 5 * FS / N                       # H5 1.5 bins below Nyquist
    cap = E.analyse(synth(rng, f=f5)[0], K=10, fs=FS)
    assert cap.K == 4
    f5 = (N / 2 - 2.5) / 5 * FS / N                       # 2.5 bins below: kept
    cap = E.analyse(synth(rng, f=f5)[0], K=10, fs=FS)
    assert cap.K == 5


# 8 ------------------------------------------------------------------------- #
SRC = {2: (-60.0, 0.4), 3: (-65.0, 1.1), 5: (-70.0, -0.7)}
DEV = {2: (-80.0, 1.0), 3: (-75.0, -0.3)}


def _pair_run(n, seed, polarity="auto", **kw):
    rng = np.random.default_rng(seed)
    acc = E.PairAccumulator()
    for _ in range(n):
        A, B = synth_pair(rng, **kw)
        acc.add(E.analyse_pair(A, B, K=8, fs=FS), FS)
    return acc.results(polarity)


@pytest.mark.parametrize("sign,G,tau,pol", [(+1, 2.0, 37e-6, "normal"),
                                            (-1, 0.5, 12e-6, "inverting")])
def test_8_two_channel_fixed_polarity(sign, G, tau, pol):
    r = _pair_run(50, 8, pol, src=SRC, dev=DEV, G=G, sign=sign, tau=tau, noise=1e-5 * AMP)
    h = {x["k"]: x for x in r["harmonics"]}
    for k, (ldb, _) in DEV.items():
        assert abs(h[k]["level_db"] - ldb) < 0.5, (k, h[k]["level_db"])
    lvl5 = h[5]["level_db"]
    assert lvl5 < -95 or lvl5 < h[5]["noise_db"] + 6, (lvl5, h[5]["noise_db"])
    src = {x["k"]: x for x in r["source"]["harmonics"]}
    assert abs(src[5]["level_db"] - (-70)) < 0.5
    assert abs(r["gain"] - G) / G < 1e-3
    print(f"\n[8] {pol}: device H2 {h[2]['level_db']:.2f} (-80), H3 {h[3]['level_db']:.2f} (-75),"
          f" source H5 cancelled to {lvl5:.1f} dB (noise {h[5]['noise_db']:.1f}),"
          f" gain {r['gain']:.4f} phase {r['phase_deg']:.2f} deg")


# 9 ------------------------------------------------------------------------- #
def _lag(deg):
    return math.radians(deg) / (2 * math.pi * F0)


NOISE = 1e-5 * AMP


def test_9a_phase_decides_0_and_180():
    for sign, p in ((+1, +1), (-1, -1)):
        r = _pair_run(20, 90, src=SRC, dev=DEV, G=1.0, sign=sign, tau=0.0, noise=NOISE)
        assert r["polarity"] == p and r["basis"] == "phase", (r["polarity"], r["basis"])


def _count(n_runs, check, **kw):
    return sum(1 for s in range(n_runs) if check(_pair_run(30, 1000 + s, **kw)))


def test_9b_60deg_lag_no_input_even():
    src = {3: (-65.0, 1.1)}
    ok = _count(20, lambda r: r["polarity"] == +1, src=src, dev={2: (-60.0, 0.2)},
                G=1.0, tau=_lag(60), noise=NOISE)
    print(f"\n[9b] 60 deg lag, no input even harmonics: not inverting in {ok}/20")
    assert ok == 20


def test_9c_90_to_135_lag_with_input_h2():
    res = []
    for lag in (95, 110, 130):
        def check(r):
            h2 = r["harmonics"][1]
            return r["polarity"] == +1 and (h2["level_db"] < -95 or not h2["found"])
        ok = _count(20, check, src={2: (-80.0, 0.7), 3: (-70.0, 0.1)}, G=1.0,
                    tau=_lag(lag), noise=NOISE)
        res.append((lag, ok))
    print(f"\n[9c] input H2 -80 dBc, lag (deg, right of 20): {res}")
    assert all(ok >= 19 for _, ok in res)


def test_9d_no_input_even_unclear_h2_right():
    def check(r):
        return r["basis"] == "unclear" and abs(r["harmonics"][1]["level_db"] - (-70)) < 0.5
    ok = _count(20, check, src={3: (-65.0, 1.1)}, dev={2: (-70.0, 0.2)}, G=1.0,
                tau=_lag(100), noise=NOISE)
    print(f"\n[9d] no input even harmonics, 100 deg: unclear with H2 right in {ok}/20")
    assert ok == 20


def test_9e_gain2_circuit_h2_against_input_conflict():
    psi = 0.6
    r = _pair_run(30, 95, src={2: (-60.0, psi)}, dev={2: (-55.0, psi + math.pi)},
                  G=2.0, tau=0.0, noise=NOISE)
    print(f"\n[9e] gain 2, circuit H2 vs input H2: polarity {r['polarity']}, basis {r['basis']},"
          f" H2 {r['harmonics'][1]['level_db']:.2f} dB")
    assert r["polarity"] == +1 and r["basis"] == "conflict" and not r["decided"]
    assert abs(r["harmonics"][1]["level_db"] - (-55)) < 0.5


def test_9f_circuit_h2_no_input_h2_phase_no_conflict():
    r = _pair_run(30, 96, src={3: (-65.0, 1.1)}, dev={2: (-50.0, 0.2)}, G=1.0, tau=0.0,
                  noise=NOISE)
    assert r["polarity"] == +1 and r["basis"] == "phase"
    assert abs(r["harmonics"][1]["level_db"] - (-50)) < 0.5


# extra: signal-change detection and never -inf ------------------------------ #
def test_restart_reason_and_floor():
    rng = np.random.default_rng(11)
    acc = E.Accumulator()
    for _ in range(5):
        acc.add(E.analyse(synth(rng, noise=LSB)[0], fs=FS), FS)
    assert acc.change_reason(E.analyse(synth(rng, f=F0 * 1.02, noise=LSB)[0], fs=FS))
    assert acc.change_reason(E.analyse(synth(rng, amp=AMP * 1.2, noise=LSB)[0], fs=FS))
    assert acc.change_reason(E.analyse(synth(rng, noise=LSB)[0], fs=FS)) is None
    assert E.limit_db(0.0) == -200.0 and E.fmt_db(E.limit_db(0.0)) == "< -200 dB"


# path A (coherent, shared clock) ------------------------------------------ #
def test_path_a_coherent_matches_path_b():
    rng = np.random.default_rng(12)
    M, NN = 167, 16384
    fs = 97656.25
    x, _, _ = synth(rng, f=M * fs / NN, fs=fs, N=NN, harm=HARM)
    A = E.analyse_coherent(x, M, K=10, fs=fs)
    B = E.analyse(x, K=10, fs=fs)
    assert abs(E.coherence_error_bins(x, M)) < 1e-6
    for k, (ldb, psi) in HARM.items():
        la = db(abs(A.a[k - 1] / A.a[0]))
        assert abs(la - ldb) < 1e-6 and abs(la - db(abs(B.a[k - 1] / B.a[0]))) < 0.01
        assert abs(cmath.phase(A.a[k - 1] * cmath.exp(-1j * psi))) < 1e-6
    assert abs(db(A.thdn) - db(thd_true(HARM))) < 1e-6
    assert db(A.noise) < -200 + 1 or db(A.noise) < -150
    # a non-coherent record is detected
    x2, _, _ = synth(rng, f=(M + 0.3) * fs / NN, fs=fs, N=NN)
    assert abs(E.coherence_error_bins(x2, M)) > 0.2
