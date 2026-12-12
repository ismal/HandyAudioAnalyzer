"""Synthetic captures for the engine tests (brief section 8)."""
import math

import numpy as np

FS = 52054.0
N = 1024
F0 = 901.3                       # deliberately not coherent
LSB = 2.0 / 2048                 # 11-bit-like converter on +-1 V
AMP = 0.8


def tone_sum(t, w_t, theta1, amp, harm):
    """amp * [cos(w t + th) + sum 10^(db/20) cos(k (w t + th) + psi)]"""
    ph = w_t * t + theta1
    x = np.cos(ph)
    for k, (db, psi) in harm.items():
        x = x + 10 ** (db / 20) * np.cos(k * ph + psi)
    return amp * x


def synth(rng, f=F0, fs=FS, N=N, amp=AMP, harm=None, noise=0.0, lsb=None,
          theta1=None, drift=0.0, extra=None, bits=11):
    """One capture. Returns (volts, raw codes or None, true frequency)."""
    harm = harm or {}
    t = np.arange(N) / fs
    f_act = f * (1 + drift * rng.standard_normal()) if drift else f
    th = rng.uniform(0, 2 * math.pi) if theta1 is None else theta1
    x = tone_sum(t, 2 * math.pi * f_act, th, amp, harm)
    for (fx, ax) in (extra or []):
        x = x + ax * np.cos(2 * math.pi * fx * t + rng.uniform(0, 2 * math.pi))
    if noise:
        x = x + rng.normal(0.0, noise, N)
    raw = None
    if lsb:
        lim = 2 ** (bits - 1)
        raw = np.clip(np.round(x / lsb), -lim, lim - 1).astype(np.int64)
        x = raw * lsb
    return x, raw, f_act


def synth_pair(rng, f=F0, fs=FS, N=N, amp=AMP, src=None, G=1.0, sign=+1, tau=0.0,
               dev=None, noise=0.0):
    """A = source (input), B = sign*G*A(t - tau) + device harmonics (levels re B's fundamental)."""
    src = src or {}
    dev = dev or {}
    t = np.arange(N) / fs
    w = 2 * math.pi * f
    th = rng.uniform(0, 2 * math.pi)
    A = tone_sum(t, w, th, amp, src)
    B = sign * G * tone_sum(t - tau, w, th, amp, src)
    ph = w * (t - tau) + th
    for k, (db, psi) in dev.items():
        B = B + G * amp * 10 ** (db / 20) * np.cos(k * ph + psi)
    if noise:
        A = A + rng.normal(0, noise, N)
        B = B + rng.normal(0, noise, N)
    return A, B


def thd_true(harm, ks=None):
    return math.sqrt(sum(10 ** (db / 10) for k, (db, _) in harm.items()
                         if ks is None or k in ks))


def db(x):
    return 20 * math.log10(x)
