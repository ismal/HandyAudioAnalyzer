"""
Scope drivers for the distortion analyzer: the real HS3 (libtiepie) and a FakeScope.

Both yield Frame objects: volts and A/D codes per channel plus a snapshot of the
settings the capture was taken with (sample rate, ranges, volts-per-code, key).

A/D codes: the libtiepie raw-data attributes read 0 on the HS3 through the Python
bindings, but get_data() returns volts that are exact multiples of range / 2^(bits-1)
(verified at 12, 14, 16 bit), so codes = round(volts / lsb) is exact. Clip limits
seen on the device: -2^(bits-1) .. 2047 * 2^(bits-12)  (16 bit: -32768 .. 32752).
"""

import math
import time
from dataclasses import dataclass, field

import numpy as np

try:
    from hs3_common import (GENERATOR_STUCK, generator_off, generator_stuck, hw_range,
                            note_serial, probe_factors, ramp_down)
except ImportError:                     # diana used on its own
    GENERATOR_STUCK = "The generator could not be switched off."
    _stuck = False

    def generator_stuck():
        return _stuck

    def note_serial(gen, serial):
        pass

    def probe_factors():
        return (1.0, 1.0)

    def ramp_down(gen):                 # no ramp here: straight to the lowest amplitude
        try:
            gen.amplitude = gen.amplitude_min
        except Exception:
            pass

    def generator_off(gen):             # read back, as hs3_common's (review R24-10)
        global _stuck
        ramp_down(gen)
        for step in (lambda: gen.stop(), lambda: setattr(gen, "output_enable", False)):
            try:
                step()
            except Exception:
                pass
        try:
            _stuck = bool(gen.is_running) and bool(gen.output_enable)
        except AttributeError:
            _stuck = False
        except Exception:
            _stuck = True
        return not _stuck

    def hw_range(ranges, r, k):         # as hs3_common.hw_range (k is 1 here)
        x = r / k * (1 - 1e-9)
        return next((h for h in sorted(ranges) if h >= x), max(ranges))

try:
    from . import config
except ImportError:
    import config  # type: ignore


@dataclass
class HwSettings:
    resolution: int = 16
    fs: float = 97656.25
    N: int = config.DEFAULT_RECORD_LENGTH
    ranges: tuple = (2.0, 2.0)
    gen_on: bool = True
    gen_freq: float = 1000.0
    gen_amp: float = 1.0
    coherent: bool = True          # pick a generator frequency of exactly M periods

    def key(self):
        return (self.resolution, self.fs, self.N, tuple(self.ranges),
                self.gen_on, self.gen_freq, self.gen_amp, self.coherent)


@dataclass
class Frame:
    volts: list                    # [ch1, ch2] float arrays
    codes: list                    # [ch1, ch2] int arrays
    fs: float
    N: int
    lsb: tuple                     # volts per code per channel
    clip_lo: int
    clip_hi: int
    clip_margin: int
    ranges: tuple
    resolution: int
    gen_freq: float                # actual generator frequency (None if off)
    M: int = None                  # coherent periods in the record, or None
    key: tuple = ()
    t: float = field(default_factory=time.time)

    def clipped(self, ch):
        c = self.codes[ch]
        return bool(np.any(c <= self.clip_lo + self.clip_margin) or
                    np.any(c >= self.clip_hi - self.clip_margin))


def clip_limits(bits):
    return -(2 ** (bits - 1)), 2047 * 2 ** (bits - 12), 2 ** (bits - 12)


def grid_rate(fs_max, need):
    """Slowest fs_max / 2^k that is still >= need (fs_max itself if none is)."""
    fs = fs_max
    while fs / 2 >= need:
        fs /= 2
    return fs


def min_rate(f, N):
    """Lower limit of the auto rate (review B12): a record of N samples lasts at most
    RECORD_MAX_S, or, below about 5 Hz, AUTO_MIN_PERIODS ... 2 x AUTO_MIN_PERIODS periods
    (the slowest 2^k rate above this limit lasts between half and all of it)."""
    t_max = max(config.RECORD_MAX_S, 2.0 * config.AUTO_MIN_PERIODS / max(f, 1e-6))
    return N / t_max


def choose_rate(f, K, N, fs_max=None, res=None):
    """Slowest (resolution, fs) whose band (Nyquist minus 2 bins) covers K harmonics of f,
    but not slower than min_rate(f, N): at low frequencies a record lasts 1-2 s instead of
    up to minutes (20 Hz, K = 5: 43 s before; review B12). Returns (resolution, fs_request).
    Auto: 16 bit if its maximum rate covers the harmonics, else 14 bit, else 12 bit.
    res: force this resolution (12/14/16); the rate is then the slowest one at that
    resolution that covers the harmonics, or its maximum if none does (the analysis then
    reports the harmonics above Nyquist as unavailable).
    The rate is always max rate / 2^k, at every resolution: that keeps it on the clock's
    binary grid, so a coherent generator frequency (path A) can be found; other dividers
    rarely allow one (review B11)."""
    fs_max = fs_max or config.SAMPLE_RATE_MAX
    need = max(2.0 * K * f / (1 - 4.0 / N) * 1.02, min_rate(f, N))
    if res not in (12, 14, 16):
        res = 16 if need <= fs_max[16] else 14 if need <= fs_max[14] else 12
    return res, grid_rate(fs_max[res], need)


def coherent_candidates(f, fs, N, n_try=60, rel_tol=config.COHERENT_MAX_REL):
    """Odd M near f*N/fs, nearest first, at most n_try of them. Only M whose frequency
    M*fs/N lies within one bin or rel_tol of f (whichever is wider): the nearest odd M is
    always within one bin, and a candidate further off would silently test another frequency
    (1 Hz asked at 48.8 kSa/s / 16 384 gave 14.9 Hz); with none left the caller falls back
    to the requested frequency (path B)."""
    x = f * N / fs
    tol = max(1.0, rel_tol * x)                     # in bins
    lo = max(5, math.ceil(x - tol))
    hi = min(math.floor(x + tol), (N - 1) // 2)
    out = sorted((M for M in range(lo, hi + 1) if M % 2 == 1), key=lambda M: abs(M - x))
    return out[:n_try]


class _Base:
    # True after lower_drive() changed the generator, until the next configure(): the run
    # must configure again before it uses a capture (review AMP10-5)
    drive_lowered = False
    # the level lower_drive() set (0.0: off), None after configure(): Runner caps its
    # setup configures to it once begin() stopped polling (review AMP10-5)
    drive_level = None

    def configure(self, s: HwSettings):
        raise NotImplementedError


# --------------------------------------------------------------------------- #
class HS3Scope(_Base):
    def __init__(self):
        import libtiepie as lt
        self.lt = lt
        self.scp = self.gen = None

    def open(self):
        lt = self.lt
        lt.device_list.update()
        for item in lt.device_list:
            if item.can_open(lt.DEVICETYPE_OSCILLOSCOPE) and item.can_open(lt.DEVICETYPE_GENERATOR):
                self.serial = item.serial_number
                self.name = f"{item.name} (serial {item.serial_number})"
                try:
                    self.scp = item.open_oscilloscope()
                    self.gen = item.open_generator()
                    note_serial(self.gen, self.serial)
                except Exception:
                    self.close()
                    raise
                break
        if self.scp is None:
            raise RuntimeError("No HS3 found (unplugged, driver missing, or in use by another program).")
        try:
            self._setup()
        except Exception:
            self.close()                        # don't leave the HS3 claimed
            raise
        return self.name

    def _setup(self):
        lt = self.lt
        scp = self.scp
        scp.measure_mode = lt.MM_BLOCK
        scp.pre_sample_ratio = 0
        for ch in scp.channels:
            ch.enabled = True
            ch.coupling = lt.CK_DCV
            ch.trigger.enabled = False
        scp.trigger.timeout = 0                 # no trigger: capture starts at once
        if not generator_off(self.gen):         # before anything is written (review R25-08)
            raise RuntimeError(GENERATOR_STUCK)
        self.gen.signal_type = lt.ST_SINE
        self.gen.offset = 0

    def fs_max(self, res):
        """Highest rate the HS3 really sets at `res` bits. scp.sample_rate_max reports
        twice that at 14 and 16 bit (6.25 M / 390.6 k instead of 3.125 M / 195.3 k, also
        with one channel), so set it and read back."""
        cache = self.__dict__.setdefault("_fs_max", {})
        if res not in cache:
            scp = self.scp
            scp.resolution = res
            scp.sample_rate = scp.sample_rate_max
            cache[res] = float(scp.sample_rate)
        return cache[res]

    def range_list(self, ch):
        """Ranges of channel ch in V at the probe tip: the HS3's ranges × its probe factor
        (Amplifier tab), as configure() reads the factors (review DPF-1)."""
        k = probe_factors()[ch]
        return [r * k for r in config.RANGES_V]

    def configure(self, s: HwSettings):
        scp, gen = self.scp, self.gen
        fmax = self.fs_max(s.resolution)
        scp.resolution = s.resolution
        # the HS3 rounds a requested rate down to its grid: step up until it covers s.fs
        req = min(s.fs, fmax)
        scp.sample_rate = req
        for _ in range(40):
            if scp.sample_rate >= min(s.fs, fmax) * 0.999 or req >= fmax:
                break
            req = min(req * 1.05, fmax)
            scp.sample_rate = req
        scp.record_length = s.N
        # probe / divider factors (Amplifier tab): ranges and data in volts at the tip
        self.k = k = probe_factors()
        for ch, r, ki in zip(scp.channels, s.ranges, k):
            ch.range = hw_range(ch.ranges, r, ki)
        fs, N = scp.sample_rate, scp.record_length
        ranges = tuple(ch.range * ki for ch, ki in zip(scp.channels, k))
        M = None
        gf = None
        if s.gen_on:
            # a lower amplitude goes in first, a higher one after the frequency: never a
            # moment of full amplitude at the old (e.g. a high gain-step) frequency
            amp_now = getattr(self, "_amp_on", None)   # amplitude playing now, None if off
            raise_amp = amp_now is not None and s.gen_amp > amp_now
            if not raise_amp:
                gen.amplitude = s.gen_amp
            gf = self._set_freq(s.gen_freq)
            if s.coherent:
                M, gf, fs = self._coherent(s.gen_freq, N, fmax)
            if raise_amp:
                gen.amplitude = s.gen_amp
            gen.output_enable = True
            self._amp_on = s.gen_amp
            if not gen.is_running:
                gen.start()
        else:
            # ramp down first, as close() does: unticking the generator during a run must
            # not stop a full-power sine abruptly (click into the speaker, review DPF-8)
            if not generator_off(gen):          # never measured as 'off' (R23-04)
                raise RuntimeError(GENERATOR_STUCK)
            self._amp_on = None
        self.cur = dict(fs=fs, N=N, ranges=ranges, res=s.resolution, gf=gf, M=M, key=s.key())
        self.drive_lowered = False                  # the generator plays what s says
        self.drive_level = None
        return self.cur

    def lower_drive(self, amp, on=True):
        """Called while a capture is in flight (review AMP10-5): a lower generator
        amplitude, or the generator switched off (on=False), reaches the generator at once
        instead of after the record (2.7 s at 5 Hz). Off is ramped down here; the stop and
        output off follow in configure() once the capture is in. Never raises the drive.
        Returns True when it lowered the generator."""
        now = getattr(self, "_amp_on", None)        # amplitude playing now, None if off
        target = amp if on else 0.0
        if now is None or self.gen is None or not target < now:
            return False
        if on:
            self.gen.amplitude = amp
        else:
            ramp_down(self.gen)
        self._amp_on = target
        self.drive_lowered = True                   # until the next configure()
        self.drive_level = target
        return True

    def _set_freq(self, f):
        self.gen.frequency = f
        return self.gen.frequency

    def _coherent(self, f, N, fmax):
        """(M, generator frequency, sample rate) for f: an odd M near f whose M·fs/N the
        generator sets exactly. When none fits at this rate, try 2 and 4 × the rate (the
        generator's grid near 1 kHz is 0.596 Hz: with 1.49 Hz bins only even M hit it,
        with 2.98 Hz all do), within the resolution's maximum. None: path B at the rate
        asked for, generator at f."""
        scp = self.scp
        fs0 = fs = scp.sample_rate
        for _ in range(config.COHERENT_RATE_STEPS + 1):
            for Mc in coherent_candidates(f, fs, N):
                want = Mc * fs / N
                got = self._set_freq(want)
                if abs(got - want) <= 1e-9 * want:
                    return Mc, got, fs
            if fs * 2 > fmax * 1.0001:
                break
            scp.sample_rate = fs * 2
            if scp.sample_rate <= fs * 1.0001:
                break
            fs = scp.sample_rate
        if fs != fs0:
            scp.sample_rate = fs0
        return None, self._set_freq(f), fs0

    def start(self):
        self.scp.start()
        c = getattr(self, "cur", None) or {}
        rec = c["N"] / c["fs"] if c.get("fs") else 0.0
        self._deadline = time.monotonic() + rec + config.FETCH_TIMEOUT_S

    def fetch(self, stop_flag=lambda: False):
        scp = self.scp
        deadline = getattr(self, "_deadline", None)
        while not scp.is_data_ready:
            if stop_flag():
                return None
            # the HS3 may abort a running block (e.g. on a settings change): don't wait
            # forever with "measuring" on screen (review DPF-7)
            if deadline is not None and time.monotonic() > deadline:
                raise RuntimeError(
                    f"The HS3 delivered no data {config.FETCH_TIMEOUT_S:g} s after the end of "
                    "the record (measurement aborted, or the instrument stopped responding). "
                    "Start again; if it persists, unplug and reconnect the HS3.")
            time.sleep(0.001)
        d = scp.get_data()
        k = getattr(self, "k", (1.0, 1.0))
        return self._frame([np.asarray(d[0], float) * k[0], np.asarray(d[1], float) * k[1]])

    def _frame(self, volts):
        c = self.cur
        bits = c["res"]
        lsb = tuple(r / 2 ** (bits - 1) for r in c["ranges"])
        codes = [np.round(v / l).astype(np.int64) for v, l in zip(volts, lsb)]
        lo, hi, m = clip_limits(bits)
        return Frame(volts=volts, codes=codes, fs=c["fs"], N=c["N"], lsb=lsb, clip_lo=lo,
                     clip_hi=hi, clip_margin=m, ranges=c["ranges"], resolution=bits,
                     gen_freq=c["gf"], M=c["M"], key=c["key"])

    def close(self):
        """Returns False when the generator could not be switched off (review R24-10)."""
        off = True
        if self.gen is not None:
            off = generator_off(self.gen)   # ramp down, stop, output off (each on its own)
            self._amp_on = None
        # a capture is usually still in flight: halt it before letting go (stop() right
        # after start() can fail on the HS3 while the measurement keeps running: retry)
        for _ in range(100):
            try:
                if self.scp is None or not self.scp.is_running:
                    break
                self.scp.stop()
            except Exception:
                pass
            time.sleep(0.005)
        self.scp = None
        self.gen = None
        # release the HS3 to other programs (otherwise this process keeps it claimed)
        try:
            if getattr(self, "serial", None) is not None:
                import libtiepie
                libtiepie.device_list.remove_device(self.serial)
                self.serial = None
        except Exception:
            pass
        return off


# --------------------------------------------------------------------------- #
class FakeScope(_Base):
    """Synthesises HS3-like captures: generator distortion, separate front-end noise
    per range path, quantisation to codes, CH2 = CH1 through a slightly different
    input (loop-back) or through a simulated device."""

    GEN_STEP_REL = 1 / 1678          # generator frequency grid (~0.6 Hz at 1 kHz)
    SRC_HARM = {2: (-72.0, 0.4), 3: (-82.0, 1.3), 5: (-95.0, -0.6)}

    def __init__(self, device=None, seed=None):
        self.rng = np.random.default_rng(seed)
        # None (loop-back) or dict(G=, lag_deg=, lag_ref_hz=, sign=, harm={k: (db, psi)},
        # hp_hz=, lp_hz=): lag_deg = phase lag of a pure delay at lag_ref_hz (default 1 kHz);
        # hp_hz / lp_hz add a first-order high-pass / low-pass (coupling capacitor, output
        # transformer, HF roll-off), so the gain is not flat at the harmonics (review B10)
        self.device = device
        self.name = "FakeScope (simulated HS3)"
        self.cur = None
        self._t0 = 0.0
        self._pending = False

    def open(self):
        return self.name

    def fs_max(self, res):
        return config.SAMPLE_RATE_MAX[res]

    def range_list(self, ch):
        return list(config.RANGES_V)        # simulators ignore the probe factors

    def _grid(self, f):
        # mimic the HS3: frequencies are multiples of 10 MHz / 2^24 near 1 kHz, finer below
        # (the HS3: 0.0298 Hz near 100 Hz), coarser above
        step = 10e6 / 2 ** 24 * 2.0 ** round(math.log2(max(f, 1e-3) / 1000))
        return round(f / step) * step

    def configure(self, s: HwSettings):
        # like the HS3: rates are the maximum / 2^k (rounded up to the next one)
        fmax = config.SAMPLE_RATE_MAX[s.resolution]
        fs = fmax / 2 ** max(0, math.ceil(math.log2(fmax / min(s.fs, fmax)) - 1e-9))
        ranges = tuple(min(r for r in config.RANGES_V if r >= x * 0.999) for x in s.ranges)
        M, gf = None, None
        if s.gen_on:
            gf = self._grid(s.gen_freq)
            if s.coherent:                   # as HS3Scope._coherent: up to 4 × the rate
                f_try = fs
                for _ in range(config.COHERENT_RATE_STEPS + 1):
                    for Mc in coherent_candidates(s.gen_freq, f_try, s.N):
                        want = Mc * f_try / s.N
                        if abs(self._grid(want) - want) <= 1e-9 * want:
                            M, gf, fs = Mc, want, f_try
                            break
                    if M is not None or f_try * 2 > fmax * 1.0001:
                        break
                    f_try *= 2
        self.cur = dict(fs=fs, N=s.N, ranges=ranges, res=s.resolution, gf=gf, M=M,
                        key=s.key(), amp=s.gen_amp, on=s.gen_on)
        self.drive_lowered = False
        self.drive_level = None
        return self.cur

    def start(self):
        self._pending = True
        self._t_ready = time.time() + self.cur["N"] / self.cur["fs"] * 0.25 + 0.01

    def lower_drive(self, amp, on=True):
        """As HS3Scope.lower_drive: the simulated generator follows a lower amplitude (or
        off) during the capture in flight (review AMP10-5)."""
        c = self.cur
        target = amp if on else 0.0
        if c is None or not c["on"] or not target < c["amp"]:
            return False
        c["amp"] = target
        self.drive_lowered = True
        self.drive_level = target
        return True

    def fetch(self, stop_flag=lambda: False):
        while time.time() < self._t_ready:
            if stop_flag():
                return None
            time.sleep(0.002)
        c = self.cur
        N, fs = c["N"], c["fs"]
        t = np.arange(N) / fs
        th = self.rng.uniform(0, 2 * math.pi)
        f = c["gf"] or 1000.0
        amp = c["amp"] if c["on"] else 0.0
        w = 2 * math.pi * f

        comps = [(1, 1.0, 0.0)] + [(k, 10 ** (d / 20), p) for k, (d, p) in self.SRC_HARM.items()]

        def src(tt, resp=lambda fk: 1.0):
            ph = w * tt + th
            x = np.zeros(len(tt))
            for k, r, p in comps:
                h = resp(k * f)
                x = x + r * abs(h) * np.cos(k * ph + p + np.angle(h))
            return amp * x
        a = src(t)
        if self.device:
            dv = self.device
            # a pure delay: lag_deg is the phase lag at lag_ref_hz (default 1 kHz)
            tau = math.radians(dv.get("lag_deg", 0.0)) / (2 * math.pi * dv.get("lag_ref_hz", 1000.0))
            b = dv.get("sign", 1) * dv.get("G", 1.0) * src(t - tau, self.response)
            for k, (d, p) in dv.get("harm", {}).items():
                b = b + dv.get("G", 1.0) * amp * 10 ** (d / 20) * np.cos(k * (w * (t - tau) + th) + p)
        else:
            b = 0.9995 * a + amp * 10 ** (-88 / 20) * np.cos(2 * (w * t + th) + 2.0)
        bits = c["res"]
        volts, codes = [], []
        for x, r in zip((a, b), c["ranges"]):
            # input front end: 2nd-order term grows with level/range; attenuated path noisier
            u = x / r
            x = x + r * 3e-4 * u * u
            sig_n = (0.33e-3 if r >= 2.0 else 0.08e-3) * (r / 2.0 if r >= 2.0 else 1.0)
            x = x + self.rng.normal(0, sig_n, N)
            lsb = r / 2 ** (bits - 1)
            lo, hi, _ = clip_limits(bits)
            cd = np.clip(np.round(x / lsb), lo, hi).astype(np.int64)
            codes.append(cd)
            volts.append(cd * lsb)
        lo, hi, m = clip_limits(bits)
        self._pending = False
        return Frame(volts=volts, codes=codes, fs=fs, N=N,
                     lsb=tuple(r / 2 ** (bits - 1) for r in c["ranges"]), clip_lo=lo, clip_hi=hi,
                     clip_margin=m, ranges=c["ranges"], resolution=bits, gen_freq=c["gf"],
                     M=c["M"], key=c["key"])

    def response(self, f):
        """Simulated device's frequency response besides G, delay and sign (1 if flat)."""
        dv = self.device or {}
        h = 1.0 + 0j
        if dv.get("hp_hz"):
            u = 1j * f / dv["hp_hz"]
            h *= u / (1 + u)
        if dv.get("lp_hz"):
            h /= 1 + 1j * f / dv["lp_hz"]
        return h

    def close(self):
        pass
