"""
Grid blocking seen at the output-tube grid (Overload recovery, "CH1 at the grid"). Pure numpy,
no instrument code.

During clipping the grid of an output tube is driven positive, grid current charges the
coupling capacitor, and after the burst the grid sits further negative than its bias until
the capacitor has discharged through the grid leak: the output tube is biased towards cut-off
(blocking distortion, the gain dip the Overload-recovery mode measures at the output). With CH1
on the grid (a 1:10 probe, DC coupled) these functions give:

  quiet_grid()     the grid's DC (bias) and tone amplitude from a capture with the quiet tone
  peak_envelope()  the grid's positive and negative peaks over one tone period, in steps
  grid_curve()     the grid's DC and peaks around one burst end, on the recovery() time grid
  fit_recovery()   DC(t) = B + A·exp(−t/τ) after the burst: the shift A, the level B it returns
                   to (the bias in this record and range) and the time constant τ (≈ C·Rg)
  grid_metrics()   the numbers for the Result box and the CSV: bias, whether grid current
                   flowed (the grid's DC pushed negative during the burst), the voltage the
                   positive peaks clamp at, the shift after the burst, τ, the time back within
                   10 %, and where grid current starts (generator level and output power,
                   extrapolated from the grid's swing at the quiet tone)
  sim_grid()       a coupling capacitor, grid leak and grid conduction, for the simulated
                   amplifier and the tests
"""

import math

import numpy as np

STEP_S = 5e-4             # time grid of the curves (as step_analysis.recovery)
MIN_SHIFT = 0.2           # V: a DC shift of the grid smaller than this is not blocking
REL_SHIFT = 0.03          # … nor one below this fraction of the grid's swing in the burst
NOISE_K = 4.0             # … nor one below this many rms residuals of the recovery fit
MIN_WITHIN = 0.33         # the shift is largest within this part of the record after the burst
BACK_FRAC = 0.1           # "back": the shift stays within this fraction of its largest value
TAU_MIN = 2e-3            # s: shortest and longest recovery time constant fitted
TAU_MAX = 3.0
MAX_BIAS_V = 150.0        # |DC| above this at "the grid" is a plate, B+ or a wrong node
MAX_POS_BIAS_V = 20.0     # an output-tube grid does not sit this far positive
MIN_SWING_V = 0.05        # V pk: the quiet tone must be visible at the grid


def quiet_grid(t, amp, dc):
    """(bias V, tone amplitude V pk) from envelope() of a capture with the quiet tone."""
    return float(np.median(dc)), float(np.median(amp))


def peak_envelope(x, fs, f, step_s=STEP_S):
    """(t, positive peak, negative peak): the extremes of x over one tone period, in windows
    every step_s (the window centre is t)."""
    x = np.asarray(x, float)
    n_p = max(2, int(round(fs / f)))
    step = max(1, int(round(step_s * fs)))
    if len(x) < n_p + 1:
        return np.array([]), np.array([]), np.array([])
    w = np.lib.stride_tricks.sliding_window_view(x, n_p)[::step]
    s = np.arange(len(w)) * step
    return (s + n_p / 2) / fs, w.max(axis=1), w.min(axis=1)


def grid_curve(t, dc, t_pk, pos, neg, t_end, burst_s, span_s):
    """The grid's DC and its positive / negative peaks (absolute volts) around one burst end
    t_end, on the grid t_end + (−burst_s − 0.02 … span_s) of step_analysis.recovery().
    None if the record does not hold all of it."""
    grid = np.arange(-burst_s - 0.02, span_s, STEP_S)
    tt = t_end + grid
    if len(t) == 0 or len(t_pk) == 0 or tt[0] < max(t[0], t_pk[0]) \
            or tt[-1] > min(t[-1], t_pk[-1]):
        return None
    return (grid, np.interp(tt, t, dc), np.interp(tt, t_pk, pos), np.interp(tt, t_pk, neg))


def _ls(e, y):
    """Least squares y ≈ A·e + B: (A, B, sum of squared residuals)."""
    m = np.column_stack([e, np.ones_like(e)])
    coef, *_ = np.linalg.lstsq(m, y, rcond=None)
    r = y - m @ coef
    return float(coef[0]), float(coef[1]), float(r @ r)


def fit_recovery(grid, dc, t0, tau_min=TAU_MIN, tau_max=TAU_MAX):
    """Fit dc(t) = B + A·exp(−(t − t0)/τ) for t ≥ t0. Returns (A, B, τ, rms residual), or None
    with fewer than 8 points. τ is searched on a log grid and refined by golden section; a τ at
    tau_max means "at least that long" (the record ends long before)."""
    sel = grid >= t0
    t, y = grid[sel] - t0, dc[sel]
    if len(t) < 8:
        return None
    taus = np.geomspace(tau_min, tau_max, 60)
    sse = [_ls(np.exp(-t / tau), y)[2] for tau in taus]
    i = int(np.argmin(sse))
    lo, hi = math.log(taus[max(i - 1, 0)]), math.log(taus[min(i + 1, len(taus) - 1)])
    g = (math.sqrt(5) - 1) / 2

    def cost(lt):
        return _ls(np.exp(-t / math.exp(lt)), y)[2]

    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = cost(a), cost(b)
    for _ in range(40):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = cost(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = cost(b)
    tau = math.exp(0.5 * (lo + hi))
    A, B, s = _ls(np.exp(-t / tau), y)
    return A, B, tau, math.sqrt(s / len(t))


def grid_metrics(grid, dc, pos, neg, burst_s, guard_s, bias, quiet_amp, quiet_gen,
                 gain=None, load=None):
    """Numbers from an (averaged) grid curve. bias, quiet_amp: quiet_grid() of the quiet
    capture, quiet_gen: the generator amplitude of that capture (V pk), gain: the amplifier's
    output per generator volt, load (Ω): for the output power where grid current starts.

    The DC after the burst is fitted as B + A·exp(−t/τ) from the most negative point on; B is
    the level it returns to in this record (it carries this record's range offset, which a
    separate capture's bias would not). Shifts are relative to B. Grid current flowed when the
    grid's DC during the burst, or right after it, lies more than MIN_SHIFT (and REL_SHIFT of
    the burst swing) below B: the coupling capacitor was charged. The positive peaks during
    the burst are then where the grid conducts (the clamp, about the cathode voltage), and
    the generator level at which the quiet tone's grid swing, scaled up, reaches that clamp is
    where grid current starts (the driver is taken as linear up to there)."""
    during = (grid > -burst_s + max(0.01, guard_s)) & (grid < -max(0.005, guard_s))
    after = grid >= guard_s
    out = dict(bias=bias, quiet_swing=quiet_amp, blocked=False, burst_shift=None,
               clamp=None, pos_pk=None, neg_pk=None, burst_swing=None, shift=0.0,
               shift_t=None, tau=None, tau_at_max=False, t_back=None, settle=None,
               onset_gen=None, onset_w=None, span=float(grid[-1]))
    if not np.any(after):
        return out
    ga, da = grid[after], dc[after]
    # where grid current flowed, the DC is lowest soon after the burst; a minimum in the last
    # part is hum or noise, and an exponential fitted to its few points there ran up to
    # hundreds of volts (review SQ21-6)
    i_min = int(np.argmin(da[ga <= ga[0] + MIN_WITHIN * (ga[-1] - ga[0])]))
    fit = fit_recovery(grid, dc, float(ga[i_min]))
    level = fit[1] if fit is not None else float(np.median(da[ga > ga[-1] - 0.05]))
    out["settle"] = level
    if np.any(during):
        pos_d, neg_d = float(np.median(pos[during])), float(np.median(neg[during]))
        out.update(pos_pk=pos_d, neg_pk=neg_d, burst_swing=0.5 * (pos_d - neg_d),
                   burst_shift=float(np.median(dc[during])) - level)
    shift = float(da[i_min]) - level
    out.update(shift=shift, shift_t=float(ga[i_min]))
    # hum and noise on the grid's DC (what the exponential does not explain) must not read
    # as a shift: 0.5 V of 50 Hz hum gives a "shift" of −0.66 V without any grid current
    resid = fit[3] if fit is not None else 0.0
    thr = max(MIN_SHIFT, REL_SHIFT * (out["burst_swing"] or 0.0), NOISE_K * resid)
    blocked = shift < -thr or (out["burst_shift"] is not None and out["burst_shift"] < -thr)
    out["blocked"] = bool(blocked)
    if not blocked:
        return out
    out["clamp"] = out["pos_pk"]
    if fit is not None and fit[0] < 0:
        out["tau"] = fit[2]
        out["tau_at_max"] = fit[2] >= 0.99 * TAU_MAX
    rel = da - level
    lim = max(BACK_FRAC * abs(shift), 0.5 * MIN_SHIFT)
    if out["tau"] is not None and 2 * resid > lim:
        # hum on the grid larger than that band never comes "back" within it: 0.4 s or "more
        # than" for 35 ms (review SQ23-5). From the fitted recovery then
        lim = max(BACK_FRAC * abs(fit[0]), 0.5 * MIN_SHIFT)
        t = out["shift_t"] + fit[2] * math.log(max(abs(fit[0]) / lim, 1.0))
        out["t_back"] = t if t <= out["span"] else None
        bad = np.arange(len(ga))
    else:
        bad = None
    if bad is None:
        bad = np.where((np.abs(rel) > lim) & (ga >= ga[i_min]))[0]
    if len(bad) and bad[-1] < len(ga) - 1:
        out["t_back"] = float(ga[bad[-1] + 1])
    elif not len(bad):
        out["t_back"] = float(ga[i_min])
    k = quiet_amp / quiet_gen if quiet_gen > 0 else 0.0
    if out["clamp"] is not None and k > 0:
        v_on = (out["clamp"] - level) / k
        if v_on > 0:
            out["onset_gen"] = v_on
            if gain and load:
                out["onset_w"] = (v_on * gain) ** 2 / (2 * load)
    return out


def grid_problem(bias, quiet_amp):
    """Why CH1 is not on an output-tube grid, or None (from quiet_grid())."""
    if not math.isfinite(bias) or abs(bias) > MAX_BIAS_V:
        return (f"CH1 reads {bias:+.0f} V DC: that is not a grid (a plate, B+ or a "
                "wrong node?). Put CH1 on the output tube's grid pin, with a 1:10 probe.")
    if bias > MAX_POS_BIAS_V:
        return (f"CH1 reads {bias:+.1f} V DC: an output-tube grid sits at or below 0 V "
                "(a cathode or screen?). Put CH1 on the grid pin.")
    if quiet_amp < MIN_SWING_V:
        return (f"Hardly any tone at CH1 ({quiet_amp * 1e3:.1f} mV pk): is it on the grid of "
                "the output tube of the channel CH2 measures, and is that channel driven?")
    return None


def sim_grid(u, fs, k=60.0, bias=-40.0, clamp=0.0, tau=0.05, charge=0.05, series=0.02):
    """Grid voltage of an output tube driven through a coupling capacitor: the driver's
    signal k·u on the fixed bias, and above `clamp` the grid conducts (only `series` of the
    overshoot gets through the driver's source resistance) and the conduction current charges
    the capacitor (time constant charge·tau) that the grid leak discharges (tau = C·Rg)."""
    e0 = bias + k * np.asarray(u, float)
    dt = 1.0 / fs
    a_dis = dt / tau
    a_chg = dt / (charge * tau)
    vc = 0.0
    out = np.empty_like(e0)
    for i, e in enumerate(e0.tolist()):
        v = e - vc
        if v > clamp:
            over = v - clamp
            vc += a_chg * over * (1 - series)
            v = clamp + series * over
        vc -= a_dis * vc
        out[i] = v
    return out
