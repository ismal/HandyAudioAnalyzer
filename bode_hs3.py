"""
Stepped-sine Bode plot analyzer for a TiePie Handyscope HS3 (with built-in AWG).

Wiring
------
    HS3 AWG out ──┬──────────────► DUT input
                  │                  │
                  └──► CH1 (ref)     DUT output ──► CH2 (response)

CH1 measures the signal actually arriving at the DUT, so the AWG's 50 Ω output
impedance and cable effects cancel out: H(f) = CH2 / CH1.

Method
------
For every frequency the generator plays a sine, we wait for the DUT to settle,
capture both channels simultaneously in block mode, and fit
    x(t) = a*cos(2*pi*f*t) + b*sin(2*pi*f*t) + c
to each channel by least squares (a digital lock-in). The complex ratio of the
two fits gives gain and phase. Harmonics and noise are largely rejected.

Install
-------
    pip install python-libtiepie numpy matplotlib
plus the TiePie WinUSB driver (v10+) for the HS3.

Usage
-----
    python bode_hs3.py --fstart 10 --fstop 1e6 --points 60 --amplitude 1
    python bode_hs3.py --simulate            # no hardware: simulated RC low-pass
"""

import argparse
import csv
import math
import sys
import time

import numpy as np


# --------------------------------------------------------------------------- #
# Signal analysis
# --------------------------------------------------------------------------- #
def sine_fit(x, fs, f):
    """Least-squares fit of a sine at known frequency f. Returns complex phasor
    (amplitude * exp(j*phase)), using the cosine as 0° reference."""
    n = len(x)
    t = np.arange(n) / fs
    w = 2 * np.pi * f * t
    A = np.column_stack((np.cos(w), np.sin(w), np.ones(n)))
    (a, b, _c), *_ = np.linalg.lstsq(A, x, rcond=None)
    # a*cos + b*sin = R*cos(w - phi)  ->  phasor = R*exp(-j*phi) = a - j*b
    return complex(a, -b)


# --------------------------------------------------------------------------- #
# Hardware backend
# --------------------------------------------------------------------------- #
class HS3:
    def __init__(self, resolution=12):
        import libtiepie
        self.lt = libtiepie

        libtiepie.device_list.update()
        self.scp = self.gen = None
        self.serial = None
        busy = []
        for item in libtiepie.device_list:
            if item.can_open(libtiepie.DEVICETYPE_OSCILLOSCOPE) and \
               item.can_open(libtiepie.DEVICETYPE_GENERATOR):
                self.scp = item.open_oscilloscope()
                self.gen = item.open_generator()
                self.serial = item.serial_number
                print(f"Opened {item.name}  (serial {item.serial_number})")
                break
            busy.append(f"{item.name} (serial {item.serial_number})")
        if self.scp is None:
            if busy:
                raise RuntimeError(
                    f"{', '.join(busy)} is connected but in use by another program "
                    "(another analyzer window or a test script). Close it and try again.")
            raise RuntimeError(
                "No TiePie instrument found.\n"
                "• Another program (a second analyzer window or a test script) may be "
                "using the HS3: while it does, the HS3 is invisible to everyone else. "
                "Close it, or wait a moment, and try again.\n"
                "• Otherwise check that the HS3 is plugged in and the TiePie WinUSB "
                "driver is installed.")

        scp = self.scp
        scp.measure_mode = libtiepie.MM_BLOCK
        scp.resolution = resolution
        scp.pre_sample_ratio = 0
        for ch in scp.channels:
            ch.enabled = True
            ch.coupling = libtiepie.CK_DCV
            ch.range = 8
            ch.trigger.enabled = False
        # No trigger source enabled + timeout 0 -> capture starts immediately.
        # Both channels are sampled simultaneously, so the CH2/CH1 phase is
        # valid without any trigger.
        scp.trigger.timeout = 0

        self.gen.signal_type = libtiepie.ST_SINE
        self.gen.offset = 0

    @property
    def sample_rate_max(self):
        return self.scp.sample_rate_max

    def ranges(self, ch):
        return sorted(self.scp.channels[ch].ranges)

    def set_range(self, ch, r):
        self.scp.channels[ch].range = r
        return self.scp.channels[ch].range

    def start_generator(self, f, amplitude):
        self.gen.frequency = f
        self.gen.amplitude = amplitude
        self.gen.output_enable = True
        self.gen.start()
        return self.gen.frequency          # actual (rounded) frequency

    def set_frequency(self, f):
        self.gen.frequency = f
        return self.gen.frequency

    def set_generator_trigger(self, on):
        """Stereo mode: start every capture at the start of a generator period, so the
        phase of each channel is measured against the generator's own sine."""
        for t in self.scp.trigger_inputs:
            t.enabled = bool(on) and "new period" in t.name.lower()
        if on and not any(t.enabled for t in self.scp.trigger_inputs):
            raise RuntimeError("This instrument has no 'Generator new period' trigger, "
                               "needed for stereo mode.")
        self.scp.trigger.timeout = 0 if not on else 1.0

    def set_trigger_timeout(self, seconds):
        self.scp.trigger.timeout = seconds

    def acquire(self, fs, n):
        scp = self.scp
        scp.sample_rate = fs
        scp.record_length = n
        fs = scp.sample_rate               # read back actual values
        scp.start()
        while not scp.is_data_ready:
            time.sleep(0.005)
        data = scp.get_data()
        return fs, np.asarray(data[0]), np.asarray(data[1])

    def close(self):
        try:
            self.gen.stop()
            self.gen.output_enable = False
        except Exception:
            pass
        del self.scp
        del self.gen
        # Without this the process keeps the HS3 claimed and other programs can't open it.
        try:
            if self.serial is not None:
                self.lt.device_list.remove_device(self.serial)
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Simulated backend (RC low-pass, fc = 10 kHz) for testing without hardware
# --------------------------------------------------------------------------- #
class Simulated:
    sample_rate_max = 50e6

    def __init__(self, fc=10e3, noise=2e-3):
        self.fc, self.noise = fc, noise
        self.rng = np.random.default_rng(0)
        self.f = 1e3
        self.amp = 1.0
        self.rng_v = [8.0, 8.0]
        self.stereo = False

    def set_generator_trigger(self, on):
        self.stereo = bool(on)

    def set_trigger_timeout(self, seconds):
        pass

    def ranges(self, ch):
        return [0.2, 0.4, 0.8, 2, 4, 8, 20, 40, 80]

    def set_range(self, ch, r):
        self.rng_v[ch] = min(x for x in self.ranges(ch) if x >= r)
        return self.rng_v[ch]

    def start_generator(self, f, amplitude):
        self.f, self.amp = f, amplitude
        return f

    def set_frequency(self, f):
        self.f = f
        return f

    def acquire(self, fs, n):
        fs = min(fs, self.sample_rate_max)
        H = 1 / (1 + 1j * self.f / self.fc)
        if self.stereo:                       # CH1, CH2 = two amplifier outputs,
            t = np.arange(n) / fs             # capture starts at a generator period
            w = 2 * np.pi * self.f * t
            H2 = 0.9 / (1 + 1j * self.f / (0.6 * self.fc))
            x1 = self.amp * abs(H) * np.sin(w + np.angle(H))
            x2 = self.amp * abs(H2) * np.sin(w + np.angle(H2))
        else:
            t = np.arange(n) / fs + self.rng.uniform(0, 1)   # random start phase
            w = 2 * np.pi * self.f * t
            x1 = self.amp * np.cos(w)
            x2 = self.amp * abs(H) * np.cos(w + np.angle(H))
        out = []
        for ch, x in enumerate((x1, x2)):
            r = self.rng_v[ch]
            x = x + self.rng.normal(0, self.noise, n)
            q = r / 2048                                     # 12-bit quantisation
            out.append(np.clip(np.round(x / q) * q, -r, r))
        return fs, out[0], out[1]

    def close(self):
        pass


# --------------------------------------------------------------------------- #
# Sweep
# --------------------------------------------------------------------------- #
def autorange(dev, ch, peak, current):
    """Return a better range for a measured peak, or None if current is fine."""
    rs = dev.ranges(ch)
    if peak >= 0.95 * current:                       # clipping -> go up
        bigger = [r for r in rs if r > current]
        return bigger[0] if bigger else None
    fitting = [r for r in rs if r >= peak * 1.25]   # ~20 % headroom
    best = fitting[0] if fitting else rs[-1]
    return best if best < current else None


def measure_point(dev, f, args, rng_state):
    """Transfer mode: H = CH2 / CH1. Stereo mode (args.mode == 'stereo'): CH1 and CH2
    each against an ideal sine of the set amplitude, starting at the generator period."""
    stereo = getattr(args, "mode", "transfer") == "stereo"
    # Sample rate: aim for `periods` periods in `record_length` samples,
    # but never more than the instrument can do.
    fs = min(f * args.record_length / args.periods, dev.sample_rate_max)
    if stereo:
        dev.set_trigger_timeout(max(0.2, 3.0 / f))     # wait at most ~3 periods

    for _ in range(6):                               # autorange iterations
        fs_act, x1, x2 = dev.acquire(fs, args.record_length)
        changed = False
        for ch, x in enumerate((x1, x2)):
            new = autorange(dev, ch, np.max(np.abs(x)), rng_state[ch])
            if new is not None:
                rng_state[ch] = dev.set_range(ch, new)
                changed = True
        if not changed:
            break

    p1 = sine_fit(x1, fs_act, f)
    p2 = sine_fit(x2, fs_act, f)
    if stereo:
        # the generator-period trigger jitters by a fraction of a sample: average more
        # captures at high frequencies, where that is a larger part of a period
        n_avg = (1 if f < 20e3 else 4 if f < 100e3 else 16 if f < 500e3
                 else 32 if f < 1.5e6 else 64)
        for _ in range(n_avg - 1):
            fs_act, x1, x2 = dev.acquire(fs, args.record_length)
            p1 += sine_fit(x1, fs_act, f)
            p2 += sine_fit(x2, fs_act, f)
        p1, p2 = p1 / n_avg, p2 / n_avg
        g = args.amplitude * np.exp(-0.5j * np.pi)      # ideal sine (cosine = 0° reference)
        H1, H2 = p1 / g, p2 / g
        return {
            "freq_hz": f,
            "gain_db": 20 * math.log10(abs(H1)),
            "phase_deg": math.degrees(np.angle(H1)),
            "gain2_db": 20 * math.log10(abs(H2)),
            "phase2_deg": math.degrees(np.angle(H2)),
            "vin_pk": args.amplitude,
            "vout_pk": abs(p1),
            "vout2_pk": abs(p2),
            "fs": fs_act,
            "range_ch1": rng_state[0],
            "range_ch2": rng_state[1],
            "captures": n_avg,
        }
    H = p2 / p1
    return {
        "freq_hz": f,
        "gain_db": 20 * math.log10(abs(H)),
        "phase_deg": math.degrees(np.angle(H)),
        "vin_pk": abs(p1),
        "vout_pk": abs(p2),
        "fs": fs_act,
        "range_ch1": rng_state[0],
        "range_ch2": rng_state[1],
    }


def sweep(dev, args):
    freqs = np.geomspace(args.fstart, args.fstop, args.points)
    rng_state = [dev.set_range(0, 8), dev.set_range(1, 8)]
    f_act = dev.start_generator(freqs[0], args.amplitude)
    results = []
    try:
        for i, f in enumerate(freqs):
            f_act = dev.set_frequency(f)
            # settle: fixed delay plus a few periods (matters at low f)
            time.sleep(args.settle + args.settle_periods / f_act)
            r = measure_point(dev, f_act, args, rng_state)
            results.append(r)
            print(f"[{i + 1:3d}/{len(freqs)}] {f_act:12.2f} Hz  "
                  f"{r['gain_db']:8.2f} dB  {r['phase_deg']:8.2f} deg  "
                  f"(Vin {r['vin_pk']:.3f} Vpk, ranges {r['range_ch1']}/{r['range_ch2']} V)")
    finally:
        dev.close()

    # unwrap phase across the sweep so it doesn't jump at +-180°
    ph = np.degrees(np.unwrap(np.radians([r["phase_deg"] for r in results])))
    for r, p in zip(results, ph):
        r["phase_deg"] = float(p)
    return results


def save_csv(results, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print(f"Saved {path}")


def plot(results, path, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = [r["freq_hz"] for r in results]
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    a1.semilogx(f, [r["gain_db"] for r in results], "o-", ms=3)
    a1.set_ylabel("Gain (dB)")
    a1.grid(True, which="both", alpha=0.3)
    a2.semilogx(f, [r["phase_deg"] for r in results], "o-", ms=3, color="C1")
    a2.set_ylabel("Phase (°)")
    a2.set_xlabel("Frequency (Hz)")
    a2.grid(True, which="both", alpha=0.3)
    fig.suptitle("Bode plot – TiePie Handyscope HS3")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")
    if show:
        plt.show()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fstart", type=float, default=10)
    p.add_argument("--fstop", type=float, default=1e6,
                   help="HS3 AWG goes up to 2 MHz")
    p.add_argument("--points", type=int, default=50)
    p.add_argument("--amplitude", type=float, default=1.0, help="AWG amplitude, V peak")
    p.add_argument("--record-length", type=int, default=10000)
    p.add_argument("--periods", type=float, default=20,
                   help="target number of periods per capture")
    p.add_argument("--settle", type=float, default=0.02, help="fixed settle time, s")
    p.add_argument("--settle-periods", type=float, default=5)
    p.add_argument("--resolution", type=int, default=12, choices=[8, 12, 14, 16])
    p.add_argument("--out", default="bode")
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--simulate", action="store_true",
                   help="use a simulated 10 kHz RC low-pass instead of the HS3")
    args = p.parse_args()

    if args.fstop > 2e6 and not args.simulate:
        sys.exit("The HS3 generator only goes up to 2 MHz.")

    dev = Simulated() if args.simulate else HS3(args.resolution)
    if args.simulate:
        args.settle = args.settle_periods = 0
    results = sweep(dev, args)
    save_csv(results, args.out + ".csv")
    plot(results, args.out + ".png", show=not args.no_show)


if __name__ == "__main__":
    main()
