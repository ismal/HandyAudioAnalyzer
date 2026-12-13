"""
Shared helpers for the HS3 drivers of all tabs: stopping a measurement on request and
releasing the instrument safely (generator off, scope halted, device given back).
"""

import time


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


def generator_off(gen):
    """Stop the generator and switch its output off; each step on its own, so a
    failing stop() can't leave the output enabled."""
    try:
        gen.stop()
    except Exception:
        pass
    try:
        gen.output_enable = False
    except Exception:
        pass


def close_instrument(obj):
    """Release the instrument held by a driver object with attributes `scp`, `gen`
    and `serial`: generator off, scope halted, handles dropped, and the device removed
    from libtiepie's list (otherwise this process keeps the HS3 claimed and other
    programs can't see it). Safe to call more than once, and after a failed open."""
    gen, scp = getattr(obj, "gen", None), getattr(obj, "scp", None)
    if gen is not None:
        generator_off(gen)
    if scp is not None:
        try:
            halt(scp)
        except Exception:
            pass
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


def driver_error(e):
    """A friendly message for a missing python-libtiepie or TiePie driver, else None."""
    if isinstance(e, ImportError):
        return ("python-libtiepie is not installed (pip install python-libtiepie), "
                "so the HS3 can't be used. Tick Simulate to try the program without it.")
    if isinstance(e, OSError) and "libtiepie" in str(e).lower():
        return ("The TiePie library (libtiepie) could not be loaded. Install the TiePie "
                f"driver / LibTiePie SDK and try again. ({e})")
    return None
