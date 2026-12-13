"""
Measurement loop logic, free of Qt so it can be tested headless with FakeScope.

Runner turns analyzer settings into scope settings (auto sample rate / resolution,
coherent generator frequency, auto range), and processes frames: settings-tag check,
drop-after-change, clip check on A/D codes, analysis (path A or B), signal-change
restart, accumulation. export_csv() writes the brief's CSV layout.
"""

import math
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


@dataclass
class AnaSettings:
    channel: int = 0             # measured channel (device output B in reference mode)
    reference: bool = False      # two-channel mode: the other channel is the device input A
    polarity: str = "auto"       # auto | normal | inverting
    K: int = config.DEFAULT_HARMONICS
    captures: int = 0            # 0 = until Stop
    band: float = None           # THD+N band in Hz, None = none
    auto_range: bool = True
    range_v: float = 2.0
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
        return (self.channel, self.reference, self.K, self.band)


class Aborted(Exception):
    """Stop was pressed while the runner was waiting for a capture."""


class Runner:
    def __init__(self, scope):
        self.scope = scope
        self.stop_flag = lambda: False          # set by the worker: True = abort
        self.s = None
        self.hw = None
        self.cur = None
        self.acc = None
        self.reset_counters()

    # ---- setup ------------------------------------------------------------ #
    def reset_counters(self):
        self.dropped = self.skipped = self.clipped = self.restarts = 0
        self.last_hint = ""
        self.restart_reason = ""
        self.clip_msg = ""
        self.drop = 0
        self._clip_run = [0, 0]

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
            ranges = (s.range_v, s.range_v)
        return HwSettings(resolution=res, fs=fs, N=s.N, ranges=tuple(ranges), gen_on=s.gen_on,
                          gen_freq=f, gen_amp=s.gen_amp, coherent=s.coherent and s.gen_on)

    def begin(self, s: AnaSettings):
        """Configure the scope (incl. auto range) and start a fresh average."""
        self.s = s
        self.hw = self.hw_settings(s)
        self.cur = self.scope.configure(self.hw)
        if s.auto_range:
            self.autorange()
        self.new_average()
        self.drop = config.DROP_AFTER_CHANGE
        self.reset_counters()
        self.drop = config.DROP_AFTER_CHANGE
        return self.cur

    def _grab(self):
        self.scope.start()
        fr = self.scope.fetch(self.stop_flag)
        if fr is None:
            raise Aborted
        return fr

    def autorange(self):
        """Smallest range per channel with the peak below AUTO_RANGE_FILL of full scale."""
        rs = config.RANGES_V
        ranges = [8.0, 8.0]
        self.hw = replace(self.hw, ranges=tuple(ranges))
        self.cur = self.scope.configure(self.hw)
        for _ in range(4):
            fr = self._grab()
            new = list(ranges)
            for ch in (0, 1):
                peak = float(np.max(np.abs(fr.volts[ch])))
                if fr.clipped(ch):
                    bigger = [r for r in rs if r > ranges[ch]]
                    new[ch] = bigger[0] if bigger else ranges[ch]
                else:
                    fit = [r for r in rs if peak <= AUTO_RANGE_FILL * r]
                    new[ch] = fit[0] if fit else rs[-1]
            if new == ranges:
                break
            ranges = new
            self.hw = replace(self.hw, ranges=tuple(ranges))
            self.cur = self.scope.configure(self.hw)
        return ranges

    def new_average(self):
        self.acc = E.PairAccumulator() if self.s.reference else E.Accumulator()

    def update_settings(self, s: AnaSettings):
        """Apply new analyzer settings between captures (nothing in flight).
        Hardware change -> reconfigure, restart average, drop the next captures.
        Analysis-only change -> restart average, keep the drop counter."""
        old = self.s
        self.s = s
        if s.hw_part() != old.hw_part():
            self.begin(s)
            return "settings changed: average restarted"
        if s.ana_part() != old.ana_part():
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
                self._clip_run[ch] += 1
                self.clip_msg = f"CH{ch + 1} clipped: capture left out"
                if s.auto_range and self._clip_run[ch] >= 2:
                    bigger = [r for r in config.RANGES_V if r > fr.ranges[ch]]
                    if bigger:
                        rg = list(self.hw.ranges)
                        rg[ch] = bigger[0]
                        self.hw = replace(self.hw, ranges=tuple(rg))
                        self.cur = self.scope.configure(self.hw)
                        self.new_average()
                        self.drop = config.DROP_AFTER_CHANGE
                        self.restart_reason = f"CH{ch + 1} clipped: range raised to {bigger[0]:g} V"
                        self._clip_run[ch] = 0
                return False
            self._clip_run[ch] = 0
        M = fr.M if (s.coherent and fr.M) else None
        try:
            if s.reference:
                a, b = chans
                cap = E.analyse_pair(fr.volts[a], fr.volts[b], K=s.K, fs=fr.fs, band=s.band,
                                     lsbA=fr.lsb[a], lsbB=fr.lsb[b], M=M)
            elif M:
                ch = chans[0]
                cap = E.analyse_coherent(fr.volts[ch], M, K=s.K, fs=fr.fs, band=s.band,
                                         lsb=fr.lsb[ch])
            else:
                ch = chans[0]
                cap = E.analyse(fr.volts[ch], K=s.K, fs=fr.fs, band=s.band, lsb=fr.lsb[ch])
        except E.MeasureError as e:
            self.skipped += 1
            self.last_hint = str(e)
            return False
        reason = self.acc.change_reason(cap)
        if reason:
            self.new_average()
            self.restarts += 1
            self.restart_reason = f"signal changed ({reason}): average restarted"
        self.acc.add(cap, fr.fs)
        self.last_cap = cap
        self.last_frame = fr
        return True

    def done(self):
        return bool(self.s.captures) and self.acc.n >= self.s.captures

    # ---- results ------------------------------------------------------------ #
    def results(self):
        s = self.s
        r = self.acc.results(s.polarity) if s.reference else self.acc.results()
        if r is None:
            return None
        cur = self.cur
        hints = []
        single = r["source"] if s.reference else r
        if single.get("K", s.K) < s.K:
            hints.append(f"only H2-H{single['K']} lie below half the sample rate: a faster "
                         "sample rate measures more of them")
        hints += single.get("hints", [])
        for ch in self.channels():
            rng = cur["ranges"][ch]
            if rng >= 2.0:
                v = getattr(self, "last_frame", None)
                peak = float(np.max(np.abs(v.volts[ch]))) if v else 0.0
                if peak and peak <= AUTO_RANGE_FILL * 0.8:
                    hints.append(f"CH{ch + 1}: the signal fits the 0.8 V range; ranges of 2 V "
                                 "and up use the attenuated input (about 12 dB more noise)")
        if s.gen_on and s.coherent and not cur.get("M"):
            hints.append("no coherent generator frequency found: using path B (windowed)")
        if self.last_hint:
            hints.append(self.last_hint)
        if self.clip_msg and self.clipped:
            hints.append(self.clip_msg)
        if self.restart_reason:
            hints.append(self.restart_reason)
        r = dict(r)
        r.update(hints=hints, dropped=self.dropped, skipped_n=self.skipped,
                 clipped_n=self.clipped, restarts=self.restarts,
                 path="A (coherent)" if (s.coherent and cur.get("M")) else "B (windowed)",
                 hw=dict(cur), settings=s)
        return r


# --------------------------------------------------------------------------- #
def _f(v, fmt="{:.6g}"):
    if v is None:
        return ""
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return ""
    return fmt.format(v)


def export_csv(r, path):
    """Header block, one row per harmonic, then the residual per phase bin.
    Decimal points; the file is written in one go (no half-written file on error)."""
    s = r["settings"]
    hw = r["hw"]
    ref = s.reference
    single = r["output"] if ref else r
    freq = r["freq"]
    lines = ["# DiAna-style distortion analysis, TiePie HS3",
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
             f"THD+N_dB,{_f(single['thdn_db'], '{:.2f}')}",
             f"noise_dB,{_f(single['noise_db'], '{:.2f}')}"]
    if single.get("thdn_band") is not None:
        lines.append(f"THD+N_band_dB,{_f(E.limit_db(single['thdn_band']), '{:.2f}')}")
        lines.append(f"band_Hz,{_f(s.band)}")
    if ref:
        lines += [f"gain,{_f(r['gain'])}", f"gain_dB,{_f(r['gain_db'], '{:.4f}')}",
                  f"phase_deg,{_f(r['phase_deg'], '{:.4f}')}",
                  f"polarity,{'inverting' if r['polarity'] == -1 else 'normal'}",
                  f"polarity_basis,{r['basis']}"]
    lines.append("")
    if ref:
        lines.append("harmonic,frequency_Hz,device_dB,noise_dB,output_dB,input_dB,phase_deg,found")
        out = r["output"]["harmonics"]
        src = r["source"]["harmonics"]
    else:
        lines.append("harmonic,frequency_Hz,level_dB,noise_dB,power_avg_dB,phase_deg,found")
    for i, h in enumerate(r["harmonics"]):
        k = h["k"]
        row = [str(k), _f(k * freq, "{:.6f}"), _f(h["level_db"], "{:.2f}"),
               _f(h["noise_db"], "{:.2f}")]
        if ref:
            row += [_f(out[i]["level_db"], "{:.2f}"), _f(src[i]["level_db"], "{:.2f}")]
        else:
            row += [_f(h["power_avg_db"], "{:.2f}")]
        row += [_f(h["phase_deg"], "{:.2f}"), "1" if h["found"] else "0"]
        lines.append(",".join(row))
    lines.append("")
    lines.append("phase_bin,phase_deg,residual_V")
    res = single["residual"]
    FB = len(res)
    for b in range(FB):
        lines.append(f"{b},{(b + 0.5) * 360 / FB:.4f},{_f(float(res[b]), '{:.6e}')}")
    text = "\n".join(lines) + "\n"
    with open(path, "w", newline="") as fh:
        fh.write(text)
    return len(lines)
