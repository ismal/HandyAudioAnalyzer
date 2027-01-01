"""
Measurement loop logic, free of Qt so it can be tested headless with FakeScope.

Runner turns analyzer settings into scope settings (auto sample rate / resolution,
coherent generator frequency, auto range), and processes frames: settings-tag check,
drop-after-change, clip check on A/D codes, analysis (path A or B), signal-change
restart, accumulation. export_csv() writes the brief's CSV layout.

Reference mode measures the device's gain at the harmonic frequencies first (generator
stepped to f, 2f ... Kf; measure_gains), so a device whose response is not flat there
(coupling high-pass, output transformer, HF roll-off) is not credited with the source's
harmonics as its own distortion (review B10).
"""

import math
import sys
import time
from dataclasses import dataclass, replace

import numpy as np

try:
    from . import config, engine as E
    from .scope import HwSettings, choose_rate
except ImportError:
    import config  # type: ignore
    import engine as E  # type: ignore
    from scope import HwSettings, choose_rate  # type: ignore

AUTO_RANGE_FILL = 0.6        # aim for a peak at most 60 % of full scale (see HARDWARE.md)
SOURCE_OFF = 0.1             # external source this far from the Frequency box: said in the hints
NO_CAPTURE = "no usable capture yet"     # Runner.waiting_text() starts with it
MAX_SETUP_RESTARTS = 8       # bound on restarts when settings keep changing during begin()


@dataclass
class AnaSettings:
    channel: int = 0             # measured channel (device output B in reference mode)
    reference: bool = False      # two-channel mode: the other channel is the device input A
    polarity: str = "auto"       # auto | normal | inverting (used without measured gains)
    measure_gains: bool = True   # reference mode: measure the device gain at the harmonics
    K: int = config.DEFAULT_HARMONICS
    captures: int = 0            # 0 = until Stop
    band: float = None           # THD+N band in Hz, None = none
    auto_range: bool = True
    range_v: float = 2.0         # fixed range: the HS3 range (V at its input); each channel
                                 # gets the matching range in V at its tip (× probe factor)
    auto_rate: bool = True
    res_choice: int = 0          # with auto_rate: 0 = automatic, or force 12 / 14 / 16 bit
    resolution: int = 16
    fs: float = 97656.25
    N: int = config.DEFAULT_RECORD_LENGTH
    gen_on: bool = True
    gen_freq: float = 1000.0
    gen_amp: float = 1.0
    coherent: bool = True

    def hw_part(self):
        return (self.auto_range, self.range_v, self.auto_rate, self.res_choice,
                self.resolution, self.fs,
                self.N, self.gen_on, self.gen_freq, self.gen_amp, self.coherent,
                self.K if self.auto_rate else None)

    def ana_part(self):
        return (self.channel, self.reference, self.K, self.band, self.measure_gains)

    def wants_gains(self):
        return self.reference and self.measure_gains and self.gen_on


class Aborted(Exception):
    """Stop was pressed while the runner was waiting for a capture."""


class _Restart(Exception):
    """Settings changed while the runner was setting up or capturing (review AMP7-4):
    begin() starts again with the new settings at once."""

    def __init__(self, settings):
        super().__init__("settings changed")
        self.settings = settings


class Runner:
    def __init__(self, scope):
        self.scope = scope
        self.stop_flag = lambda: False          # set by the worker: True = abort
        # set by the worker: returns settings changed by the GUI (and clears them), or
        # None; polled before every configure and capture so a lowered generator limit
        # reaches the instrument during auto range / the gain steps too (review AMP7-4)
        self.get_pending = None
        # set by the worker: the poll scope.fetch() calls while a capture is in flight (True
        # = abort); it also lowers the generator at once for a lowered limit (AMP10-5).
        # None: stop_flag
        self.fetch_flag = None
        # set by the worker: the settings still pending, without taking them, or None.
        # Once begin() no longer polls, a lower pending level caps the setup's configures
        # even when it came in while the generator played below it (gain steps; AMP10-5)
        self.peek_pending = None
        self.s = None
        self.hw = None
        self.cur = None
        self.acc = None
        self.progress = lambda text: None       # set by the worker: shows the gain steps
        self.gains = None                       # measured G(kf) / G(f), k = 1..K (nan: unknown)
        self.gain_info = None
        self.need_gains = False                 # re-measure at the next safe point
        # set by the worker: a capture is in flight while process() runs, so a range raise
        # waits for pending_setup() (review DPF-7). False: process() applies it at once
        self.overlap = False
        self.pending_range = None               # (channel, range) for pending_setup()
        self._poll_enabled = True               # False after MAX_SETUP_RESTARTS in begin()
        # generator level (0.0: off) lowered during a capture while begin() no longer polls:
        # its further configures stay at or below it (review AMP10-5). None: no cap
        self._drive_cap = None
        self.reset_counters()

    # ---- setup ------------------------------------------------------------ #
    def reset_counters(self):
        self.dropped = self.skipped = self.clipped = self.restarts = 0
        self.last_hint = ""
        self.restart_reason = ""
        self.clip_msg = ""
        self.drop = 0
        self._clip_run = [0, 0]
        self.rejected_run = 0                   # captures left out since the last one used

    def range_list(self, ch):
        """Ranges of channel ch in V at the probe tip (the driver's list: the HS3's ranges ×
        the probe factor; FakeScope: the HS3's own). Review DPF-1."""
        f = getattr(self.scope, "range_list", None)
        return list(f(ch)) if f is not None else list(config.RANGES_V)

    def _tip_range(self, ch, hw_v):
        """The range of channel ch, in V at the tip, that uses the HS3 range hw_v."""
        hw = config.RANGES_V
        i = next((i for i, r in enumerate(hw) if r >= hw_v * 0.999), len(hw) - 1)
        return self.range_list(ch)[i]

    def _hw_index(self, ch, tip_v):
        """Position of the tip range tip_v in the HS3 range list (nearest)."""
        rs = self.range_list(ch)
        return min(range(len(rs)), key=lambda i: abs(math.log(rs[i] / tip_v)))

    def channels(self):
        if self.s.reference:
            return [1 - self.s.channel, self.s.channel]      # [A, B]
        return [self.s.channel]

    def hw_settings(self, s, ranges=None):
        f = s.gen_freq
        if s.auto_rate:
            res, fs = choose_rate(f, s.K, s.N, {r: self.scope.fs_max(r) for r in (12, 14, 16)},
                                  res=s.res_choice or None)
        else:
            res, fs = s.resolution, s.fs
        if ranges is None:
            ranges = (self._tip_range(0, s.range_v), self._tip_range(1, s.range_v))
        return HwSettings(resolution=res, fs=fs, N=s.N, ranges=tuple(ranges), gen_on=s.gen_on,
                          gen_freq=f, gen_amp=s.gen_amp, coherent=s.coherent and s.gen_on)

    def _take_pending(self, current=None):
        """Settings changed by the GUI while setting up (review AMP7-4). Returns the new
        settings when they differ from `current`, else None."""
        cb = self.get_pending
        if cb is None:
            return None
        new = cb()
        if new is None:
            return None
        old = self.s if current is None else current
        if old is not None and new == old:
            return None
        self.s = new
        return new

    def _poll(self):
        """Adopt pending settings; when they changed, restart the setup (review AMP7-4)."""
        if not self._poll_enabled:
            return
        new = self._take_pending(self.s)
        if new is not None:
            raise _Restart(new)

    def begin(self, s: AnaSettings):
        """Configure the scope (incl. auto range), measure the device gain at the harmonics
        in reference mode, and start a fresh average. Settings changed by the GUI during
        the setup (or Stop) are adopted at once; the setup starts again with them.
        Pending settings are also polled after the last configure, so a change that
        arrives during it restarts the setup before the capture loop fetches a record."""
        restarts = 0
        try:
            while True:
                if self.stop_flag():
                    raise Aborted
                if self._poll_enabled:
                    new = self._take_pending(s)
                    if new is not None:
                        restarts += 1
                        s = new
                        if restarts >= MAX_SETUP_RESTARTS:
                            self._poll_enabled = False
                        continue
                self.s = s
                self.hw = self.hw_settings(s)
                try:
                    if self._poll_enabled:
                        new = self._take_pending(s)
                        if new is not None:
                            restarts += 1
                            s = new
                            if restarts >= MAX_SETUP_RESTARTS:
                                self._poll_enabled = False
                            continue
                    self.cur = self._cfg(self.hw)
                    if s.auto_range:
                        self.autorange()
                    self.gains = self.gain_info = None
                    self.need_gains = False
                    self.pending_range = None
                    if s.wants_gains():
                        self.measure_gains()
                    # a change arriving during the last configure (e.g. auto range off
                    # and no gain steps) must be applied before the first capture (AMP7-4)
                    self._poll()
                except _Restart as r:
                    restarts += 1
                    s = r.settings
                    if restarts >= MAX_SETUP_RESTARTS:
                        # a GUI that keeps changing settings cannot hold begin() forever:
                        # finish with these settings; later changes are taken by the
                        # capture loop (which still calls begin() on update_settings)
                        self._poll_enabled = False
                    continue
                self.new_average()
                self.drop = config.DROP_AFTER_CHANGE
                self.reset_counters()
                self.drop = config.DROP_AFTER_CHANGE
                return self.cur
        finally:
            self._poll_enabled = True
            self._drive_cap = None

    def _cfg(self, hw):
        """scope.configure(hw), capped to a generator level lowered during a capture once
        begin() stopped polling (review AMP10-5): the change that lowered it stays pending
        until the capture loop takes it, and the setup's configures must not raise the
        generator above it meanwhile. A capped configure leaves drive_lowered set: the
        generator is below what self.s says, so the run sets up again before it measures."""
        peek = self.peek_pending
        if not self._poll_enabled and peek is not None and self.s is not None and self.s.gen_on:
            # a lower level still pending caps too, also one that came in while the gain
            # steps played at a quarter of it, which lower_drive() had no reason to lower
            p = peek()
            if p is not None:
                lvl = p.gen_amp if p.gen_on else 0.0
                if lvl < self.s.gen_amp:
                    self._drive_cap = (lvl if self._drive_cap is None
                                       else min(self._drive_cap, lvl))
        cap = self._drive_cap
        if cap is None or not hw.gen_on or hw.gen_amp <= cap:
            return self.scope.configure(hw)
        cur = self.scope.configure(replace(hw, gen_amp=cap) if cap > 0
                                   else replace(hw, gen_on=False))
        self.scope.drive_lowered = True
        return cur

    def _grab(self):
        self._poll()
        self.scope.start()
        fr = self.scope.fetch(self.fetch_flag or self.stop_flag)
        if fr is None:
            raise Aborted
        self._poll()
        if self._poll_enabled and getattr(self.scope, "drive_lowered", False):
            # the generator was lowered during this capture for a change taken back
            # before it was in: the capture is not at the set level, set up again (AMP10-5)
            raise _Restart(self.s)
        lvl = getattr(self.scope, "drive_level", None)
        if not self._poll_enabled and lvl is not None:
            # begin() no longer polls: the lowering's change waits for the capture loop,
            # so keep the rest of this setup at or below the lowered level (AMP10-5)
            self._drive_cap = lvl if self._drive_cap is None else min(self._drive_cap, lvl)
        return fr

    def _aborting(self):
        """True when Stop was pressed or an exception is propagating through a finally
        block: the generator must not be raised again on the way out (review XS6-1)."""
        return sys.exc_info()[0] is not None or bool(self.stop_flag())

    def _autorange_N(self):
        """Record length for auto ranging: the main one, or, when a main record lasts more
        than AUTORANGE_SHORT_S (low frequencies: 10.7 s at 1 Hz), the shortest power of two
        holding AUTORANGE_PERIODS periods (at least 1024): the peak needs no more, and the
        2–4 captures of auto ranging took 20–40 s at 1 Hz."""
        c, N = self.cur, self.hw.N
        f = c.get("gf") or (self.hw.gen_freq if self.hw.gen_on else None)
        if not f or N / c["fs"] <= config.AUTORANGE_SHORT_S:
            return N
        n = 1024
        while n < config.AUTORANGE_PERIODS * c["fs"] / f and n < N:
            n *= 2
        return min(n, N)

    def autorange(self):
        """Smallest range per channel with the peak below AUTO_RANGE_FILL of full scale.
        Ranges in V at the tip, from the driver's list (× probe factor, review DPF-1)."""
        rs = [self.range_list(ch) for ch in (0, 1)]
        ranges = [self._tip_range(ch, config.AUTORANGE_START_V) for ch in (0, 1)]
        main_hw = self.hw
        # the short record holds only a few periods, where a coherent M would be 20-25 %
        # off f: keep the generator at the main measurement's frequency (review DPF-6)
        gf = self.cur.get("gf") or main_hw.gen_freq
        self.hw = replace(main_hw, ranges=tuple(ranges), N=self._autorange_N(), gen_freq=gf,
                          coherent=False)
        self._poll()
        self.cur = self._cfg(self.hw)
        try:
            return self._autorange_loop(rs, ranges)
        finally:                        # back to the main record (also on Stop)
            restart = sys.exc_info()[0] is _Restart and not self.stop_flag()
            if restart:
                pass                    # begin() configures the new settings at once
            else:
                self.hw = replace(main_hw, ranges=self.hw.ranges)
                if self._aborting():
                    # Stop / error: turn the generator off (ramp down) instead of
                    # restarting it at the measurement level on the way out (review XS6-1)
                    try:
                        self.cur = self.scope.configure(replace(self.hw, gen_on=False))
                    except Exception:
                        pass
                else:
                    self._poll()
                    self.cur = self._cfg(self.hw)

    def _autorange_loop(self, rs, ranges):
        for _ in range(4):
            fr = self._grab()
            new = list(ranges)
            for ch in (0, 1):
                peak = float(np.max(np.abs(fr.volts[ch])))
                if fr.clipped(ch):
                    bigger = [r for r in rs[ch] if r > ranges[ch] * 1.0001]
                    new[ch] = bigger[0] if bigger else ranges[ch]
                else:
                    fit = [r for r in rs[ch] if peak <= AUTO_RANGE_FILL * r]
                    new[ch] = fit[0] if fit else rs[ch][-1]
            if new == ranges:
                break
            ranges = new
            self.hw = replace(self.hw, ranges=tuple(ranges))
            self._poll()
            self.cur = self._cfg(self.hw)
        return ranges

    # ---- device gain at the harmonics (reference mode, review B10) --------------- #
    def gain_K(self):
        """Harmonics the main capture can analyse (k = 1..K)."""
        c = self.cur
        f0 = c.get("gf")
        if not f0:
            return 0
        return int(min(self.s.K, E.kmax(E.TWO_PI * f0 / c["fs"], c["N"])))

    def measure_gains(self):
        """Step the generator to k f0 (k = 1..K, f0 = the test frequency actually set, so the
        harmonics' exact frequencies), keep sample rate, resolution and ranges, and measure
        G(k f0) = output / input with the known frequency. Stored relative to G(f0):
        H_k = G(k f0) / G(f0); the analysis uses each capture's own G1 times H_k.
        A step whose input tone is too small, or which still clips at a quarter of the step
        level, is left nan (flat-gain model for that harmonic); if that happens at H1 the rest
        is not measured. Leaves the scope on the main settings."""
        s, main_hw, main = self.s, self.hw, self.cur
        K = self.gain_K()
        if K < 2:
            self.gains = None
            return None
        a, b = self.channels()
        fs, f0 = main["fs"], main["gf"]
        H = np.full(K, np.nan, complex)
        t0 = time.time()
        level_cut = clipped_steps = 0
        f_err = 0.0
        fail1 = None
        completed = gen_off = False
        steps = [(k, k * f0, self._step_N(k * f0, fs, main["N"])) for k in range(1, K + 1)
                 if k * f0 <= config.GEN_FREQ_MAX]
        # least record time still to come (long records: one capture each, else two)
        secs = [N / fs * (1 if N / fs > config.GAIN_STEP_LONG_S else config.GAIN_STEP_CAPTURES)
                for _, _, N in steps]
        try:
            for i, (k, fk, N) in enumerate(steps):
                self._poll()
                left = sum(secs[i:])
                self.progress(f"measuring the device gain at the harmonics: H{k} "
                              f"({fk:.6g} Hz), {k}/{K}"
                              + (f", about {left:.0f} s left…" if left >= 5 else "…"))
                amp = s.gen_amp * config.GAIN_STEP_LEVEL
                for _try in range(3):
                    hw = replace(main_hw, N=N, gen_freq=fk, gen_amp=amp, coherent=False)
                    self._poll()
                    cur = self._cfg(hw)
                    if not cur.get("gf"):
                        break       # the generator was switched off (capped to off, AMP10-5)
                    N2 = self._step_N(cur["gf"], fs, main["N"])
                    if N2 > N:          # the generator's grid put the tone nearer Nyquist
                        N = N2
                        self._poll()
                        cur = self._cfg(replace(hw, N=N))
                        if not cur.get("gf"):
                            break
                    G, ok = self._gain_step(cur, a, b)
                    if ok != "clipped":
                        break
                    amp /= 2
                else:
                    clipped_steps += 1
                if not cur.get("gf"):
                    # Once begin() stopped polling, switching the generator off caps _cfg()
                    # to off (review AMP10-5): no tone to step any more. Stop the steps; the
                    # capped configure left drive_lowered set, so the run sets up again with
                    # the generator off before it uses a capture
                    gen_off = True
                    break
                if ok == "ok":
                    H[k - 1] = G
                    f_err = max(f_err, abs(cur["gf"] - fk) / fk)
                    level_cut += _try > 0          # measured, but at a lower level
                elif k == 1:
                    # every H_k is relative to G(f0): without it the other steps are wasted
                    fail1 = {"clipped": "the output clipped even at a quarter of the step level",
                             "small": "the input tone was too small"}.get(ok)
                    break
            completed = True
        finally:
            self.hw = main_hw
            self.drop = config.DROP_AFTER_CHANGE
            restart = sys.exc_info()[0] is _Restart and not self.stop_flag()
            aborted = self._aborting()
            try:
                if restart:
                    pass                # begin() reconfigures for the new settings at once
                elif aborted:
                    # Stop / error: do not raise the generator from the step level (¼)
                    # back to full amplitude on the way out; turning it off ramps down
                    # what is playing, and scope.close() then has nothing to ramp up
                    # (review XS6-1)
                    self.cur = self.scope.configure(replace(main_hw, gen_on=False))
                else:
                    self._poll()
                    self.cur = self._cfg(main_hw)
            except _Restart:
                raise
            except Exception:
                if completed and not aborted:
                    raise
                # Stop pressed (Aborted) or a driver error: report that one, not this
        if gen_off or self._drive_cap == 0.0:
            # the steps measured so far are left out: the generator is off now (also when
            # it went off during H1's capture, which then read 'small')
            self.gains = None
            self.gain_info = dict(ok=False, K=K, secs=time.time() - t0,
                                  msg="the generator was switched off during the gain steps: "
                                      "flat-gain model used at all harmonics")
            return None
        if not np.isfinite(H[0]) or H[0] == 0:
            self.gains = None
            why = f" ({fail1})" if fail1 else ""
            self.gain_info = dict(ok=False, K=K, secs=time.time() - t0,
                                  msg=f"device gain at the fundamental could not be measured"
                                      f"{why}: flat-gain model used at all harmonics")
            return None
        # deviation from the flat-gain model (gain, polarity and a pure delay from G(f0))
        flat, _ = E.model_gains(complex(H[0]), K)
        ok = np.isfinite(H)
        dev = np.full(K, np.nan, complex)
        dev[ok] = H[ok] / flat[ok]
        H = H / H[0]
        self.gains = H
        self.gain_info = dict(ok=True, K=K, n_measured=int(ok.sum()), secs=time.time() - t0,
                              level_cut=level_cut, clipped=clipped_steps, f_err=f_err,
                              dev_db=float(np.nanmax(np.abs(20 * np.log10(np.abs(dev[ok])))))
                              if ok.any() else 0.0,
                              dev_deg=float(np.nanmax(np.abs(np.degrees(np.angle(dev[ok])))))
                              if ok.any() else 0.0)
        return H

    @staticmethod
    def _step_N(fk, fs, N_main):
        """Record length of the gain step at fk: GAIN_STEP_PERIODS periods or more (a power
        of 2, at least GAIN_STEP_MIN_N, at most the main record)."""
        n_rec = config.GAIN_STEP_PERIODS * fs / fk
        N = max(config.GAIN_STEP_MIN_N, 2 ** int(math.ceil(math.log2(max(n_rec, 2)))))
        # the tone's mirror image at fs - fk leaks into the windowed estimate unless it lies
        # outside the window's main lobe: fk at least 2 bins below Nyquist, as kmax() keeps
        # it for the main record (so the main length always does). H24 of 1016 Hz at
        # 48.8 kSa/s lies 24 Hz below Nyquist, half a bin at N 1024: its gain read 20-75 % off.
        while N < N_main and E.kmax(E.TWO_PI * fk / fs, N) < 1:
            N *= 2
        return min(N, N_main)

    def _gain_step(self, cur, a, b):
        """Captures at one stepped tone: at least GAIN_STEP_CAPTURES, more (up to
        GAIN_STEP_MAX_CAPTURES) while the last two still disagree by more than GAIN_STEP_TOL
        (the device is still settling after the frequency step); the last ones are averaged.
        A record longer than GAIN_STEP_LONG_S (only at a few Hz, where a step otherwise takes
        tens of seconds) counts on its own when its two halves already agree.
        -> (G, 'ok' | 'clipped' | 'small' | 'nyquist')"""
        w = E.TWO_PI * cur["gf"] / cur["fs"]
        N = cur["N"]
        if E.kmax(w, N) < 1:
            return None, "nyquist"      # even the main length can't separate it from its image
        # halves of >= 4 periods each keep the window's leakage from DC and the image small
        halves = (N / cur["fs"] > config.GAIN_STEP_LONG_S
                  and cur["gf"] * N / cur["fs"] >= config.GAIN_STEP_PERIODS)
        gs = []
        for i in range(config.GAIN_STEP_MAX_CAPTURES):
            fr = self._grab()
            if fr.clipped(a) or fr.clipped(b):
                return None, "clipped"
            cA, cB = E.tone_pair(fr.volts[a], fr.volts[b], w)
            if abs(cA) < config.MIN_FUND_LSB * fr.lsb[a]:
                return None, "small"
            gs.append(cB / cA)
            if halves and i == 0:
                h = N // 2
                g12 = [cb / ca for ca, cb in (E.tone_pair(fr.volts[a][j:j + h],
                                                          fr.volts[b][j:j + h], w)
                                              for j in (0, h))]
                if abs(g12[0] - g12[1]) <= config.GAIN_STEP_TOL * max(abs(gs[0]), 1e-12):
                    return complex(gs[0]), "ok"
            if len(gs) >= config.GAIN_STEP_CAPTURES and \
                    abs(gs[-1] - gs[-2]) <= config.GAIN_STEP_TOL * max(abs(gs[-1]), 1e-12):
                break
        n_use = min(len(gs), config.GAIN_STEP_CAPTURES)
        return complex(np.mean(gs[-n_use:])), "ok"

    def new_average(self):
        self.acc = E.PairAccumulator() if self.s.reference else E.Accumulator()

    def update_settings(self, s: AnaSettings):
        """Apply new analyzer settings between captures (nothing in flight).
        Hardware change -> reconfigure, restart average, drop the next captures.
        Analysis-only change -> restart average, keep the drop counter (but re-measure the
        device gain when reference mode now needs it for more harmonics than measured)."""
        old = self.s
        self.s = s
        # also when the generator was lowered during the last capture for a change that
        # was taken back before it was in: it must play what s says again (AMP10-5)
        if s.hw_part() != old.hw_part() or getattr(self.scope, "drive_lowered", False):
            self.begin(s)
            return "settings changed: average restarted"
        if s.ana_part() != old.ana_part():
            if s.wants_gains() and (self.gains is None or s.channel != old.channel
                                    or len(self.gains) < self.gain_K()):
                self.begin(s)
                return "settings changed: device gain measured again, average restarted"
            self.new_average()
            return "analysis settings changed: average restarted"
        return ""        # e.g. polarity / capture count: no restart needed

    def reset(self):
        self.new_average()
        self.reset_counters()

    # ---- per frame ---------------------------------------------------------- #
    def process(self, fr):
        """Returns True when a capture was added to the average."""
        s = self.s
        if fr.key != self.cur["key"]:
            self.dropped += 1
            return False
        if self.drop > 0:
            self.drop -= 1
            self.dropped += 1
            return False
        chans = self.channels()
        for ch in chans:
            if fr.clipped(ch):
                self.clipped += 1
                self.rejected_run += 1
                self._clip_run[ch] += 1
                self.clip_msg = f"CH{ch + 1} clipped: capture left out"
                if s.auto_range and self._clip_run[ch] >= 2:
                    bigger = [r for r in self.range_list(ch) if r > fr.ranges[ch] * 1.0001]
                    if bigger:
                        self._clip_run[ch] = 0
                        if self.overlap:
                            # a capture is in flight: reconfigure when it is in (the
                            # worker calls pending_setup), not under it (review DPF-7)
                            self.pending_range = (ch, bigger[0])
                        else:
                            self._raise_range(ch, bigger[0])
                return False
            self._clip_run[ch] = 0
        M = fr.M if (s.coherent and fr.M) else None
        try:
            if s.reference:
                a, b = chans
                cap = E.analyse_pair(fr.volts[a], fr.volts[b], K=s.K, fs=fr.fs, band=s.band,
                                     lsbA=fr.lsb[a], lsbB=fr.lsb[b], M=M,
                                     rel_gains=self.gains if s.wants_gains() else None)
            elif M:
                ch = chans[0]
                cap = E.analyse_coherent(fr.volts[ch], M, K=s.K, fs=fr.fs, band=s.band,
                                         lsb=fr.lsb[ch])
            else:
                ch = chans[0]
                cap = E.analyse(fr.volts[ch], K=s.K, fs=fr.fs, band=s.band, lsb=fr.lsb[ch])
        except E.MeasureError as e:
            self.skipped += 1
            self.rejected_run += 1
            self.last_hint = str(e)
            if not s.gen_on and "sample rate" in self.last_hint:
                self.last_hint += (" (type the source's frequency in the Frequency box: the "
                                   "sample rate follows it)")
            return False
        reason = self.acc.change_reason(cap)
        if reason:
            self.new_average()
            self.restarts += 1
            self.restart_reason = f"signal changed ({reason}): average restarted"
        self.acc.add(cap, fr.fs)
        self.rejected_run = 0
        self.last_cap = cap
        self.last_frame = fr
        return True

    def waiting_text(self, after=3):
        """Why nothing is shown yet: with every capture left out (clipping on a fixed range,
        no signal) results() stays None, and the clip / skip hint never reached the GUI,
        which said 'measuring' forever (review DPF3-4). '' while captures are being used."""
        if self.acc.n or self.rejected_run < after:
            return ""
        why = self.clip_msg if self.clip_msg and self.clipped else self.last_hint
        return (f"{NO_CAPTURE} ({self.rejected_run} left out: {self.clipped} clipped, "
                f"{self.skipped} skipped)" + (f" — {why}" if why else ""))

    def _raise_range(self, ch, r):
        """Auto range after clipping: channel ch to range r (V at the tip). Needs the scope
        idle."""
        rg = list(self.hw.ranges)
        rg[ch] = r
        self.hw = replace(self.hw, ranges=tuple(rg))
        self.cur = self.scope.configure(self.hw)
        self.new_average()
        self.drop = config.DROP_AFTER_CHANGE
        self.restart_reason = f"CH{ch + 1} clipped: range raised to {r:g} V"
        # the gain at the harmonics includes the input ranges: measure again when nothing
        # is in flight (the worker calls pending_setup)
        self.need_gains = self.s.wants_gains()
        if not self.need_gains:
            self.gains = None             # measured at the old ranges: not reusable

    def setup_pending(self):
        """True when pending_setup() has work that needs the scope idle."""
        return self.need_gains or self.pending_range is not None

    def pending_setup(self):
        """Work that needs the scope idle (called by the worker with nothing in flight).
        Returns a status message or ''."""
        msg = ""
        try:
            self._poll()
            if self.pending_range is not None:
                ch, r = self.pending_range
                self.pending_range = None
                self._raise_range(ch, r)
                msg = self.restart_reason + ", average restarted"
            if self.need_gains:
                self.need_gains = False
                self.measure_gains()
                self.new_average()
                return "device gain measured again (range changed), average restarted"
        except _Restart as r:
            self.begin(r.settings)
            return "settings changed: average restarted"
        return msg

    def done(self):
        return bool(self.s.captures) and self.acc.n >= self.s.captures

    # ---- results ------------------------------------------------------------ #
    def results(self):
        s = self.s
        use_gains = s.reference and s.wants_gains() and self.gains is not None
        r = self.acc.results("measured" if use_gains else s.polarity) if s.reference \
            else self.acc.results()
        if r is None:
            return None
        cur = self.cur
        hints = []
        single = r["source"] if s.reference else r
        if single.get("K", s.K) < s.K:
            hints.append(f"only H2-H{single['K']} lie below half the sample rate: a faster "
                         "sample rate measures more of them")
        hints += single.get("hints", [])
        if not s.gen_on and s.gen_freq and abs(single["freq"] / s.gen_freq - 1) > SOURCE_OFF:
            # the rate was chosen for the typed frequency: a source far above it read a THD 15
            # times too low, the harmonics beyond half the rate (review DS24-2)
            hints.append(f"the source is at {single['freq']:.5g} Hz, the Frequency box says "
                         f"{s.gen_freq:.5g} Hz: type the source's frequency there, the sample "
                         "rate follows it")
        i08 = config.RANGES_V.index(0.8)
        for ch in self.channels():
            # the HS3's attenuated path starts at its own 2 V range, i.e. 2 V × the probe
            # factor at the tip (review DPF-1)
            if self._hw_index(ch, cur["ranges"][ch]) > i08:
                rs = self.range_list(ch)
                v = getattr(self, "last_frame", None)
                peak = float(np.max(np.abs(v.volts[ch]))) if v else 0.0
                if peak and peak <= AUTO_RANGE_FILL * rs[i08]:
                    hints.append(f"CH{ch + 1}: the signal fits the {rs[i08]:g} V range; ranges "
                                 f"of {rs[i08 + 1]:g} V and up use the attenuated input (about "
                                 "12 dB more noise)")
        if s.gen_on and s.coherent and not cur.get("M"):
            hints.append("no coherent generator frequency found: using path B (windowed)")
        if s.reference:
            hints += self._gain_hints(use_gains)
        if self.last_hint:
            hints.append(self.last_hint)
        if self.clip_msg and self.clipped:
            hints.append(self.clip_msg)
        if self.restart_reason:
            hints.append(self.restart_reason)
        r = dict(r)
        if s.reference:
            r["device_gains"] = self._device_gains(r, use_gains)
            r["gains_measured"] = use_gains
            r["gain_info"] = dict(self.gain_info) if self.gain_info else None
        r.update(hints=hints, dropped=self.dropped, skipped_n=self.skipped,
                 clipped_n=self.clipped, restarts=self.restarts,
                 path="A (coherent)" if (s.coherent and cur.get("M")) else "B (windowed)",
                 hw=dict(cur), settings=s)
        return r


    def _gain_hints(self, use_gains):
        s, gi = self.s, self.gain_info
        if not s.measure_gains:
            return ["device gain at the harmonics not measured (option off): the flat-gain "
                    "model can show false harmonics if the device's response is not flat there"]
        if not s.gen_on:
            return ["device gain at the harmonics needs the HS3 generator: flat-gain model used"]
        if gi is None:
            return []
        if not gi["ok"]:
            return [gi["msg"]]
        out = [f"device gain measured at H1-H{gi['K']} in {gi['secs']:.1f} s: up to "
               f"{gi['dev_db']:.2f} dB / {gi['dev_deg']:.1f}° from flat"]
        if gi["n_measured"] < gi["K"]:
            out.append(f"device gain known at {gi['n_measured']} of {gi['K']} harmonics "
                       "(tone too small, clipped, above 2 MHz or too near Nyquist): flat-gain "
                       "model for the rest")
        if gi["level_cut"]:
            out.append("the device clipped at some harmonic frequencies: their gain was "
                       "measured at a lower level")
        if gi["clipped"]:
            n = gi["clipped"]
            out.append(f"the device clipped at {n} harmonic frequenc{'y' if n == 1 else 'ies'} "
                       "even at a quarter of the step level: flat-gain model there")
        return out

    def _device_gains(self, r, use_gains):
        """Per harmonic: the gain used to predict the output from the input (dB, degrees)."""
        K = r["K"]
        G1 = r["gain"] * np.exp(1j * math.radians(r["phase_deg"]))
        gk, meas = E.model_gains(G1, K, self.gains[:K] if use_gains else None)
        return [{"k": k + 1, "gain_db": E.limit_db(abs(gk[k])),
                 "phase_deg": math.degrees(np.angle(gk[k])), "measured": bool(meas[k])}
                for k in range(K)]


# --------------------------------------------------------------------------- #
def _f(v, fmt="{:.6g}"):
    if v is None:
        return ""
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return ""
    return fmt.format(v)


def export_csv(r, path, comments=()):
    """Header block, one row per harmonic, then the residual per phase bin.
    Decimal points; written beside the file, whose place it then takes (no half-written file
    on error, and an old one stays as it was).
    found: 1 / 0, or ? when not tested (one capture). Reference mode adds the gain used per
    harmonic (measured or flat model). `comments`: extra rows (lists of strings) written right
    after the first line, e.g. ['# Device', name]."""
    if not r or not r.get("n"):
        raise ValueError("nothing measured yet")
    s = r["settings"]
    hw = r["hw"]
    ref = s.reference
    single = r["output"] if ref else r
    freq = r["freq"]
    import csv as _csv
    import io as _io
    buf = _io.StringIO()
    _csv.writer(buf, lineterminator="\n").writerows(comments)
    lines = ["# DiAna-style distortion analysis, TiePie HS3", *buf.getvalue().splitlines(),
             f"date,{time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"channel,CH{s.channel + 1}",
             f"reference_channel,{'CH%d' % (2 - s.channel) if ref else 'none'}",
             f"captures,{r['n']}",
             f"sample_rate_Hz,{_f(hw['fs'])}",
             f"record_length,{hw['N']}",
             f"resolution_bit,{hw['res']}",
             f"path,{r['path']}",
             f"frequency_Hz,{_f(freq, '{:.9g}')}",
             f"frequency_std_Hz,{_f(r['freq_std'])}",
             f"fundamental_Vrms,{_f(single['fund_vrms'])}",
             f"THD_dB,{'<' if r['thd_is_limit'] else ''}{_f(r['thd_db'], '{:.2f}')}",
             f"THD_basis,{'device only (output - gain x input)' if ref else 'channel'}"
             f"{'' if r['n'] >= 2 else '; 1 capture: harmonics not tested, value includes noise'}",
             f"significance,p={config.FOUND_P:g} for any false harmonic among H2-H{r['K']}",
             f"THD+N_dB{'_output_total' if ref else ''},{_f(single['thdn_db'], '{:.2f}')}",
             f"noise_dB{'_output_total' if ref else ''},{_f(single['noise_db'], '{:.2f}')}"]
    if single.get("thdn_band") is not None:
        lines.append(f"THD+N_band_dB,{_f(E.limit_db(single['thdn_band']), '{:.2f}')}")
        lines.append(f"band_Hz,{_f(s.band)}")
    if ref:
        lines += [f"gain,{_f(r['gain'])}", f"gain_dB,{_f(r['gain_db'], '{:.4f}')}",
                  f"phase_deg,{_f(r['phase_deg'], '{:.4f}')}",
                  f"polarity,{'inverting' if r['polarity'] == -1 else 'normal'}",
                  f"polarity_basis,{r['basis']}",
                  f"gain_at_harmonics,{'measured' if r.get('gains_measured') else 'flat model'}"]
    lines.append("")
    if ref:
        lines.append("harmonic,frequency_Hz,device_dB,noise_dB,output_dB,input_dB,phase_deg,found,"
                     "gain_used_dB,gain_used_phase_deg,gain_source")
        out = r["output"]["harmonics"]
        src = r["source"]["harmonics"]
        dg = r.get("device_gains") or []
    else:
        lines.append("harmonic,frequency_Hz,level_dB,noise_dB,power_avg_dB,phase_deg,found")
    for i, h in enumerate(r["harmonics"]):
        k = h["k"]
        # reference mode: D_1 is zero by definition, so it has no noise level
        row = [str(k), _f(k * freq, "{:.6f}"), _f(h["level_db"], "{:.2f}"),
               "" if ref and k == 1 else _f(h["noise_db"], "{:.2f}")]
        if ref:
            row += [_f(out[i]["level_db"], "{:.2f}"), _f(src[i]["level_db"], "{:.2f}")]
        else:
            row += [_f(h["power_avg_db"], "{:.2f}")]
        row += [_f(h["phase_deg"], "{:.2f}"),
                "1" if h["found"] else ("0" if h.get("tested", True) else "?")]
        if ref:
            g = dg[i] if i < len(dg) else None
            row += ([_f(g["gain_db"], "{:.4f}"), _f(g["phase_deg"], "{:.3f}"),
                     "measured" if g["measured"] else "flat"] if g else ["", "", ""])
        lines.append(",".join(row))
    lines.append("")
    lines.append("phase_bin,phase_deg,residual_V")
    res = single["residual"]
    FB = len(res)
    for b in range(FB):
        lines.append(f"{b},{(b + 0.5) * 360 / FB:.4f},{_f(float(res[b]), '{:.6e}')}")
    text = "\n".join(lines) + "\n"

    def write(file):
        with open(file, "w", newline="", encoding="utf-8") as fh:
            fh.write(text)
    try:                                        # here: it brings in Qt
        from settings_store import write_whole
    except ImportError:                         # diana used on its own
        write(path)
    else:
        write_whole(str(path), write)
    return len(lines)
