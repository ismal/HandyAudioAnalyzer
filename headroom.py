"""
THD vs power, "Dynamic headroom (IHF tone burst)": the worker, the simulated amplifier with a
sagging supply, and the page of plots. The analysis is in headroom_analysis.py.

Wiring as the THD vs power sweep: the generator to both amplifier inputs, each output on its
load to CH1 / CH2, both channels driven at once (they share the supply, as with music).

The run measures the gain with a small tone, then steps a continuous sine up until THD
reaches the chosen threshold (or Max. output power), then the IHF burst (20 ms of the tone,
480 ms at -20 dB) and optionally 50, 100 and 200 ms bursts (10 % duty), each stepped up from
the continuous clipping level until the last cycles of the burst reach the threshold (or
twice Max. output power). Each crossing is refined by bisection and the power at the
threshold interpolated.
"""

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

import headroom_analysis as ha
import step_analysis as sa
from hs3_common import Aborted, driver_error
from power_tab import LogAxis, fmt_w
from si_units import fmt_freq
from step_tab import POWER_MARGIN, SimStep, StepHS3, StepWorker
from thd_tab import CH_COLORS

N_BUF = 262144             # generator buffer: one period of the burst pattern
N_REC = 131072             # scope record (16 bit): 1.34 s at 97.7 kSa/s, 2.68 s at 48.8 kSa/s
FS_GAIN = 97656.25
N_GAIN = 32768
BURST_CAP = 2.0            # bursts may reach twice Max. output power (+3 dB) …
LIMIT_AIM = 0.97           # … the ramp aims this far below a cap
CONT_START = 1 / 20        # continuous: start at a twentieth of Max. output power (−13 dB)
CONT_STEP_DB = 2.0
CONT_REFINE = 3            # bisections of the crossing: 0.25 dB
BURST_START_DB = -1.0      # bursts start 1 dB below the continuous crossing
BURST_STEP_DB = 1.0
BURST_REFINE = 2
DOWN_TRIES = 3             # the first point already above the threshold: step down
SETTLE_CONT_S = 2.0        # a continuous level: the supply sags in about a second
SETTLE_PERIODS = 3         # bursts: settle 3 periods (at least 1.5 s)
MAX_POINTS = 30            # per stage
NEAR_THR = 1.5             # a least THD this near the threshold is looked for between the levels
STEEP = 1.05               # an output that rises faster than this x the drive's dB
FIND_TRIES = 3             # captures to find a complete burst
THRESHOLDS = (1.0, 3.0, 10.0)
F_RANGE = (500.0, 5000.0)  # at least 10 cycles in 20 ms; H4 fits at 48.8 kSa/s

# the simulated amplifier: soft-hard clipping at a voltage that sags with the supply. The
# two channels share it: the sag follows their combined demand with time constant tau.
SIM = [dict(gain=20.0, v0=13.5), dict(gain=18.5, v0=12.5)]
SAG = dict(sigma=0.5, tau=0.08)


class SimHeadroom(SimStep):
    """Push-pull amplifier on a supply with a reservoir: the clip voltage falls by up to
    sigma·(demand) with time constant tau (a valve rectifier, a modest reservoir)."""

    PRE_S = 1.0                # history simulated before the record (12 τ)

    def _sag(self, u, fs):
        blk = max(1, int(round(fs * 1e-3)))
        m = len(u) // blk
        d = np.zeros(m)
        for q in SIM:
            x = q["gain"] * u[:m * blk].reshape(m, blk) / q["v0"]
            d += np.minimum(x ** 2, 1.0).mean(axis=1)
        d /= len(SIM)
        a = math.exp(-blk / fs / SAG["tau"])
        s = np.empty(m)
        acc = 0.0
        for i, v in enumerate((SAG["sigma"] * d).tolist()):
            acc = acc * a + (1 - a) * v
            s[i] = acc
        full = np.repeat(s, blk)
        return np.concatenate([full, np.full(len(u) - len(full), s[-1] if m else 0.0)])

    def _channel(self, ch, fs, n, t0):
        if self.kind != "arb":
            return super()._channel(ch, fs, n, t0)
        n_pre = int(self.PRE_S * fs)
        tt = t0 - n_pre / fs + np.arange(n + n_pre) / fs
        u = self.amp * self.buf[(tt * self.fa).astype(np.int64) % len(self.buf)]
        s = self._sag(u, fs)
        p = SIM[ch]
        vc = p["v0"] * (1 - s)
        x = p["gain"] * u
        y = x / (1 + np.abs(x / vc) ** 6) ** (1 / 6) + 1e-3 * x ** 2 / p["v0"]
        return y[n_pre:]


class LoadChanged(Aborted):
    """Load changed on the Amplifier tab during the run."""


class HeadroomWorker(StepWorker):
    """cfg: run, f, channels, thr (%), lengths (all burst lengths or only the IHF one),
    load, max_power, gen_limit, simulate, probes."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self._cap_factor = None          # the power cap of the stage running (1 or 2)
        self._gains = {}
        self._top_gains, self._gain_max_p = {}, 0.0
        self._stages = []
        self._live = []
        self._f = cfg.f
        self._load_error = ""
        # the tone may move a little, clear of the generator's images; THD on the same
        # harmonics in every stage
        stages = [(ms / 1000, ha.scope_rate(ms / 1000, N_REC), ha.awg_rate(ms / 1000, N_BUF))
                  for ms in self._lengths()]
        self._tone = ha.clear_tone(cfg.f, stages)
        self._n_harm = ha.common_harmonics(self._tone, [FS_GAIN] + [s[1] for s in stages])

    def _lengths(self):
        return ha.BURSTS_MS if self.cfg.lengths else (ha.IHF_MS,)

    # ---- limits pushed by the tab
    def set_limits(self, gen_limit=None, max_power=None, max_thd=None, load=None):
        self._push(gen_limit=gen_limit, max_power=max_power, load=load)

    def _check_pending(self, pending):
        """As StepWorker, but a changed Load is refused and ends the run, as in the THD vs
        power sweep: the continuous power into the old load compared with bursts into the new
        one gave 4.1 dB of headroom for 1.1 dB (external review, point 5)."""
        load = pending.pop("load", None)
        old = self.cfg.load
        if load is not None and not self._load_error \
                and abs(load - old) > 1e-9 * max(1.0, abs(old), abs(load)):
            self._load_error = (f"load changed from {old:g} Ω to {load:g} Ω "
                                "(Amplifier tab): measurement stopped, start again")
        if self._load_error:
            raise LoadChanged

    def _vin_cap(self, factor=None):
        """The highest generator level now: the generator limit, and the level that gives
        factor × Max. output power on the channel with the highest gain."""
        c = self.cfg
        cap = c.gen_limit
        factor = self._cap_factor if factor is None else factor
        if factor is not None and self._gains:
            # below a Max. output power that has just been lowered the amplifier does not
            # compress any more: the largest gain read then, not the last (as SH21-2)
            gains = self._top_gains if c.max_power < self._gain_max_p else self._gains
            g = max(gains[ch] for ch in self._live) if self._live else None
            if g:
                cap = min(cap, math.sqrt(2 * c.load * factor * c.max_power) / g)
        return cap

    def _drive_cap(self):
        return self._vin_cap()

    # ---- run
    def run(self):
        c = self.cfg
        dev = None
        try:
            self.status.emit("Opening instrument…")
            dev = SimHeadroom(c) if c.simulate else StepHS3(probes=getattr(c, "probes", None))
            dev.should_stop, dev.amp_cap = self._stopping, self._cap_now
            if self._stop:
                raise Aborted
            self._measure(dev)
            notes = []
            if self._dead:
                notes.append("Hardly any signal at "
                             + ", ".join(f"CH{ch + 1}" for ch in self._dead)
                             + " (check the wiring)")
            self.status.emit("Done" + (" · ⚠ " + "; ".join(notes) if notes else ""))
        except LoadChanged:
            self.status.emit("Done — ⚠ " + self._load_error)
        except Aborted:
            self.status.emit("Stopped")
        except Exception as e:
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                try:
                    if self._driven:
                        self._tone_off(dev)
                except Exception:
                    pass
                dev.close()

    def _snapshot(self):
        c = self.cfg
        return dict(run=c.run, f=self._f, load=c.load, thr=c.thr, max_power=c.max_power,
                    channels=list(self._live), dead=list(self._dead),
                    gains=dict(self._gains), n_harm=self._n_harm,
                    stages=[dict(s, points=list(s["points"]), p_thr=dict(s["p_thr"]),
                                 capped=dict(s["capped"])) for s in self._stages])

    def _emit(self):
        self.result.emit(self._snapshot())

    def _measure(self, dev):
        c = self.cfg
        dev.set_resolution(16)
        rng = [dev.set_range(ch, 8) for ch in (0, 1)]
        self.status.emit("Measuring the gain…")
        fa_nom = ha.awg_rate(0.0, N_BUF)
        buf, f_nom = sa.flat_buffer(N_BUF, fa_nom, self._tone, 1.0)
        self._adopt_limit()
        probe = self._probe()
        fa = dev.arbitrary(buf, fa_nom, probe) or fa_nom
        self._driven = probe
        f_t = f_nom * fa / fa_nom
        self._f = f_t
        self._settle(1.0, dev)
        (fs, xs, _), amps, probe = self._probe_capture(
            dev, 0.7, lambda: self._capture(dev, FS_GAIN, N_GAIN, rng),
            lambda out: [ha.steady_point(x, out[0], f_t, 3)["v1"] for x in out[1]])
        self._check_gain(amps, probe)
        self._dead = self._no_signal(amps, probe)
        self._live = [ch for ch in c.channels if ch not in self._dead]
        self._gains = {ch: amps[ch] / probe for ch in self._live}
        self._top_gains, self._gain_max_p = dict(self._gains), c.max_power

        # up to the first level in small steps, the gain read at each: output tubes almost cut
        # off at idle amplify the small tone far less than a large one, and with its gain the
        # first level gave up to 7 x Max. output power (review DS26-1, as SQ21-1)
        def read():
            (fs, x, clip), a = self._gain_capture(
                dev, 1.0, lambda: self._capture(dev, FS_GAIN, N_GAIN, rng))
            v = {ch: ha.steady_point(x[ch], fs, f_t, 3)["v1"] for ch in self._live}
            self._gains = {ch: v[ch] / a for ch in self._live}
            for ch, g in self._gains.items():
                self._top_gains[ch] = max(self._top_gains[ch], g)
            self._gain_max_p = c.max_power
            return max(v.values()), a

        self._climb(dev, max(self._gains.values()), probe, 1.0,
                    lambda: math.sqrt(2 * c.load * CONT_START * c.max_power), read)
        probe = self._driven

        # ---- continuous
        st = self._new_stage("cont", None)
        self._load(dev, st, fa_nom, probe)
        self._cap_factor = 1.0
        p0 = CONT_START * c.max_power
        vin0 = min(math.sqrt(2 * c.load * p0) / max(self._gains.values()), self._vin_cap())
        self._ramp(dev, st, rng, vin0, CONT_STEP_DB, CONT_REFINE)
        # ---- bursts, from the continuous crossing
        start = [ha.bracket(st["points"], ch, c.thr) for ch in self._live]
        lows = [b[0] for b in start if b is not None]
        # the bursts go at least as far as the continuous sine had to: a hump of THD that its
        # larger steps missed gave a headroom of -2.5 dB (review DS26-5)
        reach = max([b[1] for b in start if b is not None], default=0.0)
        vin_b = (min(lows) if lows else max(p["vin"] for p in st["points"])) \
            * 10 ** (BURST_START_DB / 20)
        for ms in self._lengths():
            if self._stop:
                raise Aborted
            st = self._new_stage(ms, ms / 1000)
            self._cap_factor = BURST_CAP
            self._load(dev, st, ha.awg_rate(ms / 1000, N_BUF), min(vin_b, self._vin_cap()))
            self._ramp(dev, st, rng, vin_b, BURST_STEP_DB, BURST_REFINE, reach)

    def _new_stage(self, key, burst_s):
        st = dict(key=key, burst_s=burst_s, burst_ms=None if burst_s is None else key,
                  points=[], p_thr={}, capped={}, done=False)
        self._stages.append(st)
        return st

    def _load(self, dev, st, fa_nom, vin):
        """Load the stage's buffer (a continuous tone, or the burst pattern) at vin."""
        if st["burst_s"] is None:
            buf, f_nom = sa.flat_buffer(N_BUF, fa_nom, self._tone, 1.0)
            nb = None
        else:
            buf, f_nom, nb = sa.burst_buffer(N_BUF, fa_nom, self._tone, st["burst_s"],
                                             ha.QUIET_REL)
        if self._stop:
            raise Aborted
        fa = dev.arbitrary(buf, fa_nom, vin) or fa_nom
        self._driven = vin
        st["f"] = f_nom * fa / fa_nom
        st["fa"] = fa
        if nb is not None:
            st["burst_act"] = nb / fa            # the burst actually played
        st["fs"] = (FS_GAIN if st["burst_s"] is None
                    else ha.scope_rate(st["burst_s"], N_REC))
        self._f = st["f"]

    def _point(self, dev, st, rng, vin):
        """Drive vin, settle, capture, analyse: one point of the stage."""
        c = self.cfg
        burst = st["burst_s"] is not None
        self._adopt_limit()
        vin = min(vin, self._vin_cap())
        self._set_amp(dev, vin)
        settle = (max(1.5, SETTLE_PERIODS * ha.period_s(st["burst_s"])) if burst
                  else SETTLE_CONT_S)
        label = "continuous sine" if not burst else f"{st['key']} ms bursts"
        for attempt in range(FIND_TRIES):
            self.status.emit(f"{label}: {vin * 1e3:.0f} mV pk from the generator…")
            self._settle(settle, dev)
            # a limit lowered while the record is taken belongs to the next one: the record
            # keeps its own drive and the power limit it was driven under (reviews OD21-2,
            # DS21-2, DS21-3)
            max_p = c.max_power
            fs, xs, clip = self._capture(dev, st["fs"], N_REC, rng)
            self._sync_after_capture(dev, vin)
            if self._captured is not None:
                vin = self._captured
            res, missing = {}, []
            for ch in self._live:
                if burst:
                    d = ha.burst_point(xs[ch], fs, st["f"], st.get("burst_act", st["burst_s"]),
                                       self._n_harm, st["fa"])
                else:
                    d = ha.steady_point(xs[ch], fs, st["f"], self._n_harm)
                if d is None:
                    missing.append(ch)
                    continue
                d["p"] = ha.power_w(d["v1"], c.load)
                d["clip"] = bool(clip[ch])
                res[ch] = d
            if not missing:
                break
        else:
            raise RuntimeError(
                "No complete burst found in the record of "
                + ", ".join(f"CH{ch + 1}" for ch in missing)
                + ". Is the amplifier's output following the generator (volume, standby)?")
        self._adopt_limit()
        cap_p = (BURST_CAP if burst else 1.0) * max_p
        for ch, d in res.items():
            if d["v1"] > 0 and not d["clip"]:        # clipped: it reads low
                self._gains[ch] = d["v1"] / vin
                self._top_gains[ch] = max(self._top_gains.get(ch, 0.0), self._gains[ch])
            if d["p"] > POWER_MARGIN * cap_p:
                raise RuntimeError(
                    f"CH{ch + 1} reached {fmt_w(d['p'])} into {c.load:g} Ω, above "
                    + ("twice " if burst else "")
                    + f"the power limit of the Amplifier tab ({fmt_w(max_p)}). "
                    "Check the gain, or raise Max. output power.")
        self._gain_max_p = max_p
        p = dict(vin=vin, ch=res)
        st["points"].append(p)
        st["p_thr"] = {ch: ha.power_at(st["points"], ch, c.thr) for ch in self._live}
        self._emit()
        return p

    def _above(self, st, ch):
        """Every level measured so far is above the threshold at channel ch."""
        pts = ha.valid(st["points"], ch)
        return bool(pts) and all(p["ch"][ch]["thd"] >= self.cfg.thr for p in pts)

    def _next_cap(self, st):
        """_vin_cap for the step after the last point. Output tubes almost cut off at idle give
        more than the drive's rise (4 dB for 2 dB): with the gain of the last level the next one
        gave twice Max. output power (review DS26-1)."""
        cap, c = self._vin_cap(), self.cfg
        last = st["points"][-1]
        top = math.sqrt(2 * c.load * self._cap_factor * c.max_power)
        for ch in self._live:
            d = last["ch"].get(ch)
            if d and d["v1"] > 0 and not d["clip"]:
                s = ha.steepness(st["points"], ch)
                if s > STEEP:
                    cap = min(cap, last["vin"] * (top / d["v1"]) ** (1 / s))
        return cap

    def _ramp(self, dev, st, rng, vin0, step_db, n_refine, reach=0.0):
        """Up from vin0 until every channel clips (at least to the drive reach), down when the
        first level is above the threshold already, then the crossings bisected."""
        c = self.cfg
        vin = min(vin0, self._vin_cap())
        while True:
            if self._stop:
                raise Aborted
            self._point(dev, st, rng, vin)
            # a channel already above the threshold: on upwards as long as its THD falls
            # (crossover distortion at low power), the clipping comes higher up (DS25-3); so
            # does one where it has risen through it without clipping (DS26-4)
            if vin >= reach * 0.999 and not any(ha.higher(st["points"], ch, c.thr)
                                                for ch in self._live):
                break
            if any(d["clip"] for d in st["points"][-1]["ch"].values()):
                # on the HS3's largest range: a higher level cannot be read either (R23-06)
                for ch in self._live:
                    if not ha.crossed(st["points"], ch, c.thr):
                        st["capped"][ch] = "input"
                break
            cap = self._next_cap(st)
            if vin >= cap * 0.999 or len(st["points"]) >= MAX_POINTS:
                why = ("generator" if cap >= c.gen_limit * 0.999 else "power")
                for ch in self._live:
                    if not ha.crossed(st["points"], ch, c.thr):
                        st["capped"][ch] = why
                break
            vin = min(vin * 10 ** (step_db / 20), cap * LIMIT_AIM
                      if vin < cap * LIMIT_AIM * 0.999 else cap)
        # the first point already above the threshold: step down for a point below it; not
        # where THD was still falling at the top, as it is small again below the crossover
        # notch as well (review DS26-4)
        rest = [ch for ch in self._live if not ha.higher(st["points"], ch, c.thr)]
        for _ in range(DOWN_TRIES):
            if not any(self._above(st, ch) for ch in rest):
                break
            if self._stop:
                raise Aborted
            self._point(dev, st, rng, min(p["vin"] for p in st["points"])
                        * 10 ** (-2 * step_db / 20))
        # above the threshold at the crossover hump and when clipping, and less between them: the
        # steps may have missed where it is below (review DS26-4)
        for ch in self._live:
            for side in (1, -1):
                pts = ha.valid(st["points"], ch)
                i = min(range(len(pts)), key=lambda k: pts[k]["ch"][ch]["thd"]
                        if pts[k]["ch"][ch]["thd"] >= c.thr else math.inf, default=0)
                if ha.crossed(st["points"], ch, c.thr) or not 0 < i < len(pts) - 1 \
                        or pts[i]["ch"][ch]["thd"] > NEAR_THR * c.thr \
                        or len(st["points"]) >= MAX_POINTS:
                    break
                if self._stop:
                    raise Aborted
                self._point(dev, st, rng, math.sqrt(pts[i]["vin"] * pts[i + side]["vin"]))
        for ch in self._live:
            pts = ha.valid(st["points"], ch)
            if self._above(st, ch):
                st["capped"][ch] = "above"
            elif pts and pts[-1]["ch"][ch]["thd"] >= c.thr \
                    and not ha.crossed(st["points"], ch, c.thr):
                st["capped"][ch] = "top" if ha.higher(st["points"], ch, c.thr) else "hump"
            elif ha.crossed(st["points"], ch, c.thr):
                st["capped"].pop(ch, None)
        for _ in range(n_refine):
            for ch in self._live:
                br = ha.bracket(st["points"], ch, c.thr)
                if br is None:
                    continue
                mid = math.sqrt(br[0] * br[1])
                if any(abs(p["vin"] / mid - 1) < 1e-3 for p in st["points"]):
                    continue
                if self._stop:
                    raise Aborted
                self._point(dev, st, rng, mid)
        st["done"] = True
        self._emit()


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
def summarize(snap):
    """Per channel: p_cont, p_burst {ms: W}, headroom_db (IHF), tau_s, droop (env_point of
    the IHF burst), capped notes {stage key: why} and top {stage key: highest power measured}."""
    out = {}
    stages = snap["stages"]
    for ch in snap["channels"]:
        r = dict(p_cont=None, p_burst={}, headroom_db=None, tau_s=None, droop=None,
                 droop_pos=None, droop_neg=None, capped={}, top={})
        for st in stages:
            p = st["p_thr"].get(ch)
            if st["capped"].get(ch):
                r["capped"][st["key"]] = st["capped"][ch]
            r["top"][st["key"]] = max((p["ch"][ch]["p"] for p in ha.valid(st["points"], ch)),
                                      default=None)
            if st["key"] == "cont":
                r["p_cont"] = p
            else:
                r["p_burst"][st["key"]] = p
                if st["key"] == ha.IHF_MS:
                    # the droop is that of a burst that clips (review DS25-3)
                    pt = env_point(st, ch, snap["thr"])
                    if pt is not None and ha.crossed(st["points"], ch, snap["thr"]):
                        d = pt["ch"][ch]
                        r["droop"], r["droop_pos"], r["droop_neg"] = (
                            d["droop"], d["droop_pos"], d["droop_neg"])
        r["headroom_db"] = ha.headroom_db(r["p_burst"].get(ha.IHF_MS), r["p_cont"])
        ms = sorted(r["p_burst"])
        r["tau_s"], r["dp"] = ha.supply_tau([m / 1000 for m in ms],
                                            [r["p_burst"][m] for m in ms], r["p_cont"])
        out[ch] = r
    return out


def env_point(st, ch, thr):
    """The point of a stage shown in the envelope plot and giving the droop: the lowest drive
    that reaches the threshold by clipping (the burst just clipping, where the supply's sag
    shows in the output), else the highest drive."""
    pair = ha.crossing(st["points"], ch, thr)
    if pair is not None:
        return pair[1]
    pts = ha.valid(st["points"], ch)
    return pts[-1] if pts else None


CAP_REACHED = 0.9           # of the cap: a channel that got less far did not reach it


def _capped_text(why, cont, snap, top=None):
    """Why a stage gave no power; top: the highest power measured on that channel in it."""
    lim = snap["max_power"] * (1 if cont else BURST_CAP)
    if why == "above":
        more = [t for t in THRESHOLDS if t > snap["thr"]]
        return (f"THD is above {snap['thr']:g} % at every level measured"
                + (f": choose {more[0]:g} %" if more else ""))
    if why == "top":
        return (f"THD is still above {snap['thr']:g} % at the highest level, from crossover "
                "distortion, not from clipping")
    if why == "hump":
        more = [t for t in THRESHOLDS if t > snap["thr"]]
        return (f"THD is above {snap['thr']:g} % from the crossover distortion at low power up "
                "to the clipping" + (f": choose {more[0]:g} %" if more else ""))
    if why == "generator":
        return "not reached: the generator limit came first"
    if why == "input":
        return ("not reached: an HS3 input clipped first (use a 1:10 probe, factor 10 on the "
                "Amplifier tab)")
    if top is not None and top < CAP_REACHED * lim:
        # the same drive for both: the louder one reached the cap, this one may clip just
        # above what it was driven to (review DS27-2)
        return (f"not reached up to {fmt_w(top)}, the highest measured here"
                + (": the other channel came to the limit first" if len(snap["channels"]) > 1
                   else ""))
    return f"not reached up to {fmt_w(lim)}" + ("" if cont else " (2 × Max. output power)")


def ref_settings(snap, ref):
    """(the reference's threshold, load and tone; whether the shown run has others): 10 % THD
    against 1 % read as a loss of power after a rectifier swap (review DS23-2)."""
    other = any(not math.isclose(snap[k], ref[k], rel_tol=0.02) for k in ("thr", "load", "f"))
    return f"{ref['thr']:g} % THD, {ref['load']:g} Ω, {fmt_freq(ref['f'])}", other


def summary_html(snap, ref=None):
    thr = snap["thr"]
    res = summarize(snap)
    rres = summarize(ref) if ref else {}
    lines = []
    for ch in snap["channels"]:
        r = res[ch]
        col = CH_COLORS[ch]
        lines.append(f"<b style='color:{col}'>CH{ch + 1}</b>")
        cont = (fmt_w(r["p_cont"]) if r["p_cont"] else
                _capped_text(r["capped"].get("cont"), True, snap, r["top"].get("cont"))
                if "cont" in r["capped"]
                else "–")
        lines.append(f"&nbsp;&nbsp;continuous at {thr:g} % THD: <b>{cont}</b>")
        if ha.IHF_MS in r["p_burst"] or ha.IHF_MS in r["capped"]:
            pb = r["p_burst"].get(ha.IHF_MS)
            txt = (fmt_w(pb) if pb else _capped_text(r["capped"].get(ha.IHF_MS), False, snap,
                                                      r["top"].get(ha.IHF_MS))
                   if ha.IHF_MS in r["capped"] else "–")
            lines.append(f"&nbsp;&nbsp;{ha.IHF_MS} ms burst (IHF): <b>{txt}</b>")
            if r["headroom_db"] is not None:
                lines.append(f"&nbsp;&nbsp;dynamic headroom: <b>{ha.fmt_db(r['headroom_db'])}"
                             "</b>")
        if r["droop"] is not None and r["droop"] == r["droop"]:
            lines.append(f"&nbsp;&nbsp;droop in the clipping burst: {100 * r['droop']:.1f} % "
                         f"(+ peaks {100 * r['droop_pos']:.1f} %, − peaks "
                         f"{100 * r['droop_neg']:.1f} %)")
        longer = [m for m in sorted(r["p_burst"]) if m != ha.IHF_MS]
        if longer:
            parts = [f"{m} ms {fmt_w(r['p_burst'][m]) if r['p_burst'][m] else '–'}"
                     + ("" if r["p_burst"][m] or not r["capped"].get(m) else " (not reached)")
                     for m in longer]
            tau = (f" → supply τ ≈ {r['tau_s'] * 1e3:.0f} ms" if r["tau_s"] is not None
                   else "")
            lines.append("&nbsp;&nbsp;" + " · ".join(parts) + tau)
        rr = rres.get(ch)
        if rr is not None:
            at, other = ref_settings(snap, ref)
            if other:
                at = f"<b style='color:#b35900'>⚠ other settings: {at}</b>"
            lines.append(f"&nbsp;&nbsp;<span style='color:#666666'>reference ({at}): continuous "
                         f"{fmt_w(rr['p_cont']) if rr['p_cont'] else '–'}, IHF "
                         f"{fmt_w(rr['p_burst'].get(ha.IHF_MS)) if rr['p_burst'].get(ha.IHF_MS) else '–'}"
                         f", headroom {ha.fmt_db(rr['headroom_db'])}</span>")
        if any(d["clip"] for st in snap["stages"] for p in st["points"]
               for c2, d in p["ch"].items() if c2 == ch):
            lines.append("&nbsp;&nbsp;<b style='color:#cc0000'>⚠ the scope's range clipped "
                         "on some captures</b> (left out of the result)")
    for ch in snap.get("dead", []):
        lines.append(f"<b style='color:#cc0000'>CH{ch + 1}: no signal</b> (check the wiring)")
    lines.append("<span style='color:#666666'>Burst: 20 ms of the tone, 480 ms at −20 dB "
                 "(IHF); longer bursts at 10 % duty. Clipping: THD of the last cycles of the "
                 "burst. A stiff supply (solid-state rectifier, large reservoir) gives little "
                 "headroom and a high continuous power; a soft one (valve rectifier) more "
                 "headroom.</span>")
    return "<br>".join(lines)


CSV_SUMMARY = (["channel", "p_continuous_w"] + [f"p_burst_{m}ms_w" for m in ha.BURSTS_MS]
               + ["dynamic_headroom_db", "supply_tau_s", "droop", "droop_pos", "droop_neg",
                  "no_power_because"])
CSV_POINTS = ["stage", "burst_ms", "gen_vpk", "channel", "out_vpk", "power_w", "thd_pct",
              "h2_pct", "h3_pct", "droop", "droop_pos", "droop_neg", "range_clipped"]


def _v(x):
    return "" if x is None or (isinstance(x, float) and x != x) else x


def csv_rows(snap):
    """(summary rows, point rows) for the CSV."""
    res = summarize(snap)
    summ = []
    for ch in snap["channels"]:
        r = res[ch]
        summ.append([f"CH{ch + 1}", _v(r["p_cont"])]
                    + [_v(r["p_burst"].get(m)) for m in ha.BURSTS_MS]
                    + [_v(r["headroom_db"]), _v(r["tau_s"]), _v(r["droop"]),
                       _v(r["droop_pos"]), _v(r["droop_neg"]),
                       # the reason the screen gives for an empty power (review DS25-3)
                       "; ".join(("continuous: " if k == "cont" else f"{k} ms: ")
                                 + _capped_text(why, k == "cont", snap, r["top"].get(k))
                                 for k, why in r["capped"].items())])
    pts = []
    for st in snap["stages"]:
        for p in sorted(st["points"], key=lambda q: q["vin"]):
            for ch, d in sorted(p["ch"].items()):
                pts.append(["continuous" if st["key"] == "cont" else "burst",
                            _v(st["burst_ms"]), p["vin"], f"CH{ch + 1}", d["v1"], d["p"],
                            d["thd"], _v(d["h2"]), _v(d["h3"]), _v(d["droop"]),
                            _v(d["droop_pos"]), _v(d["droop_neg"]),
                            "yes" if d["clip"] else "no"])
    return summ, pts


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
class HeadroomPage(QWidget):
    """Top: the output's peaks per cycle through one burst period, at the first level that
    reaches the threshold. Bottom: power at the threshold against burst length, the continuous power
    as a dashed line. Right: the result."""

    def __init__(self):
        super().__init__()
        self.snap = None
        self.ref = None
        self.env_sel = QComboBox()
        self.env_sel.setToolTip("The burst length whose envelope is shown.")
        self.env_sel.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.env_sel.setMinimumContentsLength(12)
        self.env_sel.currentIndexChanged.connect(lambda *_: self.redraw())
        self.env_plot = pg.PlotWidget()
        self.env_plot.showGrid(x=True, y=True, alpha=0.3)
        self.env_plot.setLabel("bottom", "Time from the burst's start", units="s")
        self.env_plot.setLabel("left", "Output peaks per cycle", units="V")
        self.len_plot = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom",
                                                                   lambda v: f"{v:g} ms")})
        self.len_plot.setLogMode(x=True, y=False)
        self.len_plot.showGrid(x=True, y=True, alpha=0.3)
        self.len_plot.setLabel("bottom", "Burst length")
        self.len_plot.setLabel("left", "Power at the THD threshold", units="W")
        self.key = QLabel()
        self.key.setWordWrap(True)
        self.result = QLabel("Start the measurement: the result appears here.")
        self.result.setWordWrap(True)
        self.result.setTextFormat(Qt.RichText)
        self.result.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        f = self.result.font()
        f.setPointSizeF(f.pointSizeF() * 1.15)
        self.result.setFont(f)
        self.result.setMinimumWidth(260)
        top = QHBoxLayout()
        top.addWidget(QLabel("Envelope of"))
        top.addWidget(self.env_sel)
        top.addStretch()
        plots = QVBoxLayout()
        plots.addLayout(top)
        plots.addWidget(self.env_plot, 1)
        plots.addWidget(self.len_plot, 1)
        plots.addWidget(self.key)
        lay = QHBoxLayout(self)
        lay.addLayout(plots, 3)
        lay.addWidget(self.result, 1)

    def clear(self):
        self.snap = None
        self.env_plot.clear()
        self.len_plot.clear()
        self.env_sel.blockSignals(True)
        self.env_sel.clear()
        self.env_sel.blockSignals(False)
        self.key.setText("")
        self.result.setText("Start the measurement: the result appears here.")

    def set_ref(self, ref):
        self.ref = ref
        self.redraw()

    def show_result(self, snap):
        self.snap = snap
        keys = [st["key"] for st in snap["stages"] if st["key"] != "cont"]
        have = [self.env_sel.itemData(i) for i in range(self.env_sel.count())]
        if keys != have:
            cur = self.env_sel.currentData()
            self.env_sel.blockSignals(True)
            self.env_sel.clear()
            for k in keys:
                self.env_sel.addItem(f"{k} ms" + (" (IHF)" if k == ha.IHF_MS else ""), k)
            i = keys.index(cur) if cur in keys else 0
            self.env_sel.setCurrentIndex(i)
            self.env_sel.blockSignals(False)
        self.redraw()

    def redraw(self):
        self.env_plot.clear()
        self.len_plot.clear()
        snap = self.snap
        if snap is None:
            return
        key = self.env_sel.currentData()
        for s, style, width in ((self.ref, Qt.DashLine, 1.0), (snap, Qt.SolidLine, 1.5)):
            if s is None:
                continue
            res = summarize(s)
            for ch in s["channels"]:
                col = CH_COLORS[ch] if s is snap else "#999"
                pen = pg.mkPen(col, width=width, style=style)
                st = next((x for x in s["stages"] if x["key"] == key), None)
                if st is not None:
                    pt = env_point(st, ch, s["thr"])
                    if pt is not None and pt["ch"][ch]["env"] is not None:
                        t, pos, neg = pt["ch"][ch]["env"]
                        per = ha.period_s(st["burst_s"])
                        sel = (t >= -0.1 * per) & (t <= 0.9 * per)
                        self.env_plot.plot(t[sel], pos[sel], pen=pen)
                        self.env_plot.plot(t[sel], neg[sel], pen=pen)
                r = res[ch]
                ms = sorted(m for m, p in r["p_burst"].items() if p)
                if ms:
                    self.len_plot.plot([float(m) for m in ms],
                                       [r["p_burst"][m] for m in ms], pen=pen, symbol="o",
                                       symbolBrush=col, symbolPen=col, symbolSize=7)
                if r["p_cont"]:
                    line = pg.InfiniteLine(pos=r["p_cont"], angle=0,
                                           pen=pg.mkPen(col, style=Qt.DotLine))
                    self.len_plot.addItem(line)
                if s is snap and r["tau_s"] is not None:
                    tt = np.linspace(15, 250, 60)
                    self.len_plot.plot(tt,
                                       r["p_cont"] + r["dp"] * np.exp(-tt / 1000 / r["tau_s"]),
                                       pen=pg.mkPen(col, width=1, style=Qt.DashDotLine))
        self.len_plot.setXRange(math.log10(15), math.log10(250), padding=0.02)
        key_txt = [f"<span style='color:{CH_COLORS[ch]}'>■ CH{ch + 1}</span>"
                   for ch in snap["channels"]]
        key_txt.append("top: + and − peak of each cycle at the first level that reaches "
                       "the threshold; bottom: ● burst, ····· continuous, −·− fitted supply "
                       "time constant")
        if self.ref is not None:
            at, other = ref_settings(snap, self.ref)
            key_txt.append(f"<span style='color:#666666'>- - reference ({at})"
                           + (", <b>from other settings</b>" if other else "") + "</span>")
        self.key.setText(" &nbsp; ".join(key_txt))
        self.result.setText(summary_html(snap, self.ref))
