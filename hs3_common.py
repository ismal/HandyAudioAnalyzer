"""
Shared helpers for the HS3 drivers of all tabs: stopping a measurement on request and
releasing the instrument safely (generator off, scope halted, device given back).
"""

import math
import time
import weakref
from types import SimpleNamespace

# Generator ramp-down time when switching off (s); set from the Amplifier tab. A sine
# that stops abruptly gives a click, which a high-gain amplifier and speaker don't like.
RAMP_SECONDS = 0.3
RAMP_STEPS = 15
# A DC offset (Oscilloscope tab) is ramped too, in steps of at most OFFSET_STEP volts but
# never more than RAMP_STEPS_MAX writes, so a ramp of 12 V stays a slope, not a thump, and
# its time stays bounded (review BOD10-2). Below OFFSET_MIN there is no offset to ramp.
OFFSET_STEP = 0.2
RAMP_STEPS_MAX = 60
OFFSET_MIN = 1e-3
RAMP_POLL = 0.02             # an offset ramp-up asks should_stop at least this often (s)

# Probe / attenuator factor per channel (CH1, CH2); set from the Amplifier tab. A 10:1
# probe or divider gives 10: the instrument sees a tenth of the voltage at the tip.
# python-libtiepie has no probe gain, so each hardware driver scales by hand: the range
# list and set_range in volts at the tip, the data × factor. A driver reads the factors
# when it opens, so a change applies from the next measurement on. Simulators ignore them.
PROBE = [1.0, 1.0]


def set_probe_factors(k1, k2):
    PROBE[:] = [float(k1) if k1 > 0 else 1.0, float(k2) if k2 > 0 else 1.0]


def probe_factors():
    return tuple(PROBE)


def hw_range(ranges, r, k):
    """The HS3 range to set for a range r in volts at the tip with probe factor k: the
    smallest hardware range >= r / k. Not r / k itself: for r = hw · k, (hw · k) / k can come
    out 1 ulp above hw (k = 10.01: 0.2 → 0.20000000000000004), and the HS3 would then take
    the next range up (review PROBE-1). Above the largest range: the largest."""
    x = r / k * (1 - 1e-9)
    hw = sorted(ranges)
    return next((h for h in hw if h >= x), hw[-1])


# Real limits of the HS3-10, set and read back on the instrument (libtiepie 1.5.7.3). The
# driver's sample_rate_max and record_length_max report twice these (390.6 kSa/s, 6.25 MSa/s,
# 262 144 samples), also with only one channel enabled, but the HS3 never sets more. These
# match the datasheet. Simulators use them; real drivers read back with real_limits().
HS3_FS_MAX = {12: 10e6, 14: 3.125e6, 16: 195312.5}
HS3_RECORD_MAX = 131072


def real_limits(scp):
    """(max sample rate, max record length) the scope really sets at its current resolution:
    sets the reported maxima and reads back what the instrument accepted. Leaves the scope
    at those values, so set the rate and record length you want afterwards."""
    scp.sample_rate = scp.sample_rate_max
    fs = float(scp.sample_rate)
    scp.record_length = scp.record_length_max
    return fs, int(scp.record_length)


class Aborted(Exception):
    """The user stopped the measurement (or the window is closing)."""


def wait(seconds, should_stop=None):
    """Sleep for `seconds`, but raise Aborted as soon as should_stop() is true."""
    end = time.monotonic() + seconds
    while True:
        if should_stop is not None and should_stop():
            raise Aborted
        rem = end - time.monotonic()
        if rem <= 0:
            return
        time.sleep(min(rem, 0.02))


def halt(scp):
    """Stop a running measurement. stop() right after start() can fail on the HS3
    (UnsuccessfulError) while the measurement keeps running, so retry."""
    for _ in range(100):
        try:
            if not scp.is_running:
                return
            scp.stop()
        except Exception:
            pass
        time.sleep(0.005)


def _offset(gen):
    """The generator's DC offset if it has one worth ramping (|offset| >= OFFSET_MIN),
    else None; never raises (a generator without an offset, or a mock without one)."""
    try:
        if not gen.has_offset:
            return None
        off = float(gen.offset)
        return off if math.isfinite(off) and abs(off) >= OFFSET_MIN else None
    except Exception:
        return None


def _ramp(gen, seconds, amp=None, offset=None, should_stop=None):
    """Step a running generator in `seconds`: amp=(a0, a_min) lowers the amplitude from
    a0 to 1 % logarithmically, offset=(o0, o1) moves the offset linearly from o0 to
    exactly o1. RAMP_STEPS steps, more for a large offset (at most OFFSET_STEP each, up to
    RAMP_STEPS_MAX). Each step waits for its own moment from the start, and a slow write
    skips steps rather than stretching the ramp, so it takes about `seconds` whatever the
    USB does. should_stop() true: return at once, leaving the values where they are.
    Returns False when it ended before its last step, else True."""
    n = RAMP_STEPS
    if offset is not None:
        n = max(n, min(RAMP_STEPS_MAX, math.ceil(abs(offset[1] - offset[0]) / OFFSET_STEP)))
    t0 = time.monotonic()
    k = 0
    while k < n:
        if should_stop is not None and should_stop():
            return False
        k = min(n, max(k + 1, int((time.monotonic() - t0) / seconds * n)))
        x = k / n
        if offset is not None:
            o0, o1 = offset
            gen.offset = o1 if k == n else o0 + (o1 - o0) * x
        if amp is not None:
            a0, a_min = amp
            gen.amplitude = max(a0 * 0.01 ** x, a_min)
        rem = t0 + seconds * x - time.monotonic()
        # a step of a 3 s ramp lasts up to 0.2 s: asked in between too (review SH19-2)
        while should_stop is not None and k < n and rem > RAMP_POLL:
            time.sleep(RAMP_POLL)
            if should_stop():
                return False
            rem = t0 + seconds * x - time.monotonic()
        if rem > 0:
            time.sleep(rem)
    return True


def ramp_down(gen, seconds=None):
    """Lower the amplitude of a running generator to 1 % in `seconds` (default
    RAMP_SECONDS), logarithmically, so a following stop makes no audible click. A DC
    offset is brought to 0 V in the same time (a DC signal: the offset alone), so the stop
    is no DC step into the amplifier either (review BOD10-2). Does nothing for a stopped
    generator; never raises."""
    seconds = RAMP_SECONDS if seconds is None else seconds
    if seconds <= 0:
        return
    try:
        if not (gen.is_running and gen.output_enable):
            return
        amp = None
        if gen.has_amplitude:
            import libtiepie
            if gen.signal_type != libtiepie.ST_DC:
                a0, a_min = gen.amplitude, gen.amplitude_min
                if a0 > max(a_min, 0.01):
                    amp = (a0, a_min)
        off = _offset(gen)
        if amp is None and off is None:
            return
        _ramp(gen, seconds, amp=amp, offset=None if off is None else (off, 0.0))
    except Exception:
        pass


def ramp_offset(gen, target, seconds=None, should_stop=None):
    """Move the DC offset of a running generator linearly from its present value to
    `target` in `seconds` (default RAMP_SECONDS), so switching an offset on is no step
    into the amplifier (review BOD10-2). should_stop() true: stop where it is (a switch-off,
    or the next ramp, goes on from there) and return False; otherwise True. Without a ramp
    time the offset is set at once; never raises."""
    seconds = RAMP_SECONDS if seconds is None else seconds
    try:
        o0 = float(gen.offset)
        if seconds <= 0 or not math.isfinite(o0) or abs(target - o0) < OFFSET_MIN:
            gen.offset = target
            return True
        return _ramp(gen, seconds, offset=(o0, target), should_stop=should_stop)
    except Exception:
        return True                       # a failed write is not tried again


OFF_TRIES = 3
GENERATOR_STUCK = ("The generator could not be switched off: it may still drive the amplifier. "
                   "Turn the amplifier's volume down or switch it off, then unplug the HS3's USB "
                   "cable.")


STUCK_AFTER = ("Once the HS3 is plugged in again, the next measurement or test sequence on it "
               "clears this warning. Another HS3 does not: if this one stays unplugged, restart "
               "the program.")

CAPTURE_GRACE_S = 5.0      # a capture later than this after its record's end has failed

_stuck = set()             # serial numbers of the instruments whose last switch-off failed
_serials = weakref.WeakKeyDictionary()      # generator -> serial number of its instrument


def note_serial(gen, serial):
    """Every driver calls this once its generator is open: a switch-off that fails is kept for
    this instrument, and another one switched off does not clear it (review R24-09)."""
    try:
        _serials[gen] = serial
    except TypeError:                       # a mock that takes no weak reference
        pass


def _serial_of(gen):
    try:
        return _serials.get(gen)
    except TypeError:
        return None


def generator_stuck():
    """Whether the generator could not be switched off the last time it was tried. Every
    driver's close() goes through generator_off, whose result most of them drop: the main
    window reads it here and says so on every tab, whatever the tab itself says (reviews
    SQ22-3, SH22-2)."""
    return bool(_stuck)


def _generator_on(gen):
    """Whether the generator still puts out a signal, read back from the instrument: running
    with its output enabled. An error while reading counts as on; a generator without these
    properties (a mock) as off."""
    try:
        return bool(gen.is_running) and bool(gen.output_enable)
    except AttributeError:
        return False
    except Exception:
        return True


def generator_off(gen, ramp=True):
    """Stop the generator and switch its output off, after a short amplitude ramp and an
    offset ramp to 0 V (see ramp_down); each step on its own, so a failing stop() can't
    leave the output enabled. The state is read back and the steps tried again. Returns True,
    or False when the generator still runs: the caller must not say it is off (external
    review, point 2), which generator_stuck() tells from then on. Never raises."""
    serial = _serial_of(gen)
    if ramp:
        ramp_down(gen)
    for k in range(OFF_TRIES):
        if k:
            time.sleep(0.02)
        try:
            gen.stop()
        except Exception:
            pass
        try:
            gen.output_enable = False
        except Exception:
            pass
        if not _generator_on(gen):
            _stuck.discard(serial)
            return True
    _stuck.add(serial)
    return False


class _StuckGenerators:
    """The generators of the instruments that did not switch off, and nothing else of them."""

    def __init__(self, devs):
        self.devs = devs

    def close(self):
        return all([close_instrument(d) for d in self.devs])


def open_stuck():
    """The driver for try_off: opens only the instruments whose generator is still on, and
    writes nothing to them before the switch-off. A measurement's own driver sets up the first
    HS3 in the list, which may be another one (review R24-09)."""
    import libtiepie as lt
    lt.device_list.update()
    devs = []
    for item in lt.device_list:
        try:                            # one in use or gone must not keep the next one on, nor
            serial = item.serial_number     # one opened before it (reviews R25-09, R27-11)
            if serial not in _stuck:
                continue
            if not item.can_open(lt.DEVICETYPE_GENERATOR):
                continue
            gen = item.open_generator()
        except Exception:
            continue
        note_serial(gen, serial)
        devs.append(SimpleNamespace(gen=gen, scp=None, serial=serial))
    return _StuckGenerators(devs)


def try_off(open_dev):
    """After a switch-off that failed: open the instrument (open_dev() gives a driver with a
    close()) and switch the generator off now. An HS3 that was unplugged has its generator off,
    but only a switch-off read back clears generator_stuck(), and a test sequence refused to
    start until a measurement was made by hand (review SH23-1). Returns whether it is off."""
    try:
        open_dev().close()
    except Exception:
        pass                                    # not found or in use: still not known
    return not generator_stuck()


def no_test_signal(obj):
    """For a driver object that measures without a test signal (hum, taps, B+, an external
    source, idle readings): generator off, or the instrument is released and a RuntimeError
    says why. A simulator has no generator."""
    gen = getattr(obj, "gen", None)
    if gen is not None and not generator_off(gen):
        close_instrument(obj)
        raise RuntimeError(GENERATOR_STUCK)


# the tooltip of every Coupling box (reviews SH25-1, SH26-1)
COUPLING_TIP = ("Coupling. ⚠ Never AC on a point above 200 V DC (B+, plates), not even\n"
                "through a 1:10 probe: behind the coupling capacitor the probe may not\n"
                "divide the DC, and the full voltage can reach the HS3.")


def dc_coupling(scp):
    """Leave every input DC coupled. A 1:10 probe divides the DC only then: behind a coupling
    capacitor the input would charge to the full voltage of the next point probed, B+ included
    (review SH25-1)."""
    import sys
    lt = sys.modules.get("libtiepie")
    for ch in getattr(scp, "channels", None) or ():
        try:
            ch.coupling = lt.CK_DCV
        except Exception:
            pass


def close_instrument(obj):
    """Release the instrument held by a driver object with attributes `scp`, `gen`
    and `serial`: generator off, scope halted, handles dropped, and the device removed
    from libtiepie's list (otherwise this process keeps the HS3 claimed and other
    programs can't see it). Safe to call more than once, and after a failed open. Returns
    False when the generator could not be switched off, else True."""
    gen, scp = getattr(obj, "gen", None), getattr(obj, "scp", None)
    off = gen is None or generator_off(gen)
    if scp is not None:
        try:
            halt(scp)
        except Exception:
            pass
        dc_coupling(scp)
    obj.scp = obj.gen = None
    del gen, scp                       # last references: closes the device handles
    serial = getattr(obj, "serial", None)
    if serial is not None:
        try:
            import libtiepie
            libtiepie.device_list.remove_device(serial)
        except Exception:
            pass
        obj.serial = None
    return off


def driver_error(e):
    """A friendly message for a missing python-libtiepie or TiePie driver, else None."""
    if isinstance(e, ImportError):
        return ("python-libtiepie is not installed (pip install python-libtiepie), "
                "so the HS3 can't be used. Tick Simulate to try the program without it.")
    if isinstance(e, OSError) and "libtiepie" in str(e).lower():
        return ("The TiePie library (libtiepie) could not be loaded. Install the TiePie "
                f"driver / LibTiePie SDK and try again. ({e})")
    return None
