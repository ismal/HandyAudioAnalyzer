"""
Loop-back calibration for the Bode tab.

A calibration is a sweep with the generator connected straight to CH1 and CH2 (no device).
It records everything between the generator and the readings that is not the device: in
stereo mode the generator's own roll-off and the small delay between the generator and the
trigger, in transfer mode the small CH1/CH2 front-end mismatch. Later sweeps in the same mode
are corrected by subtracting it (gain in dB and phase in degrees), interpolated on a log
frequency axis. The phase's straight-line part in f (a delay: −360·f·τ) is taken out before
interpolating and added back exactly, since a delay is linear in f, not in log f. Points
outside the calibrated range are left as measured; points measured on other input ranges than
the calibration are flagged ('cal_range_differs').
"""

import csv
import datetime
import math
import os

import numpy as np

from si_units import fmt_freq

# (gain key, phase key) per channel; CH2 keys exist only in stereo results
CHANNEL_KEYS = (("gain_db", "phase_deg"), ("gain2_db", "phase2_deg"))
_HEADER = "# HandyAudioAnalyzer Bode loop-back calibration"


def result_mode(r):
    """'stereo' for a stereo result (has CH2 values), else 'transfer'."""
    return "stereo" if "gain2_db" in r else "transfer"


class Calibration:
    def __init__(self, mode, points, amplitude, resolution, created=None, simulated=False,
                 probes=None):
        self.mode = mode
        self.points = sorted((dict(p) for p in points), key=lambda p: p["freq_hz"])
        if len(self.points) < 2:
            raise ValueError("A calibration needs at least two frequencies.")
        self.amplitude = float(amplitude)
        self.resolution = int(resolution)
        self.created = created or datetime.datetime.now()
        self.simulated = simulated
        # probe / divider factors (CH1, CH2) the calibration was measured with; None in
        # files of older versions, which did not record them (review DSP4-8)
        self.probes = None if probes is None else (float(probes[0]), float(probes[1]))
        f = np.array([p["freq_hz"] for p in self.points], float)
        self._lf = np.log10(f)
        self._curves = {}
        self._line = {}
        for g, ph in CHANNEL_KEYS:
            if all(g in p and ph in p for p in self.points):
                phase = np.degrees(np.unwrap(np.radians([p[ph] for p in self.points])))
                (a, b), *_ = np.linalg.lstsq(np.column_stack([np.ones_like(f), f]), phase,
                                             rcond=None)
                self._curves[g] = np.array([p[g] for p in self.points])
                self._curves[ph] = phase - (a + b * f)       # what is left after the delay
                self._line[ph] = (float(a), float(b))

    @property
    def fmin(self):
        return self.points[0]["freq_hz"]

    @property
    def fmax(self):
        return self.points[-1]["freq_hz"]

    def covers(self, f):
        return self.fmin * (1 - 1e-6) <= f <= self.fmax * (1 + 1e-6)

    def probes_differ(self, probes):
        """Whether `probes` (CH1, CH2) differ from those the calibration was made with.
        An older file without recorded probes never differs: it is used as before."""
        if self.probes is None or probes is None:
            return False
        return any(abs(float(a) - float(b)) > 1e-9
                   for a, b in zip(self.probes, probes))

    def correct(self, r, probes=None):
        """Corrected copy of one result; 'calibrated' says whether it was corrected.

        With `probes`, a result measured with other probe factors than the calibration is
        not corrected (its gain includes the factor ratio) and carries
        'cal_probe_differs' (review DSP4-8). A calibration without curves for a channel
        present in the result does not claim to have corrected it; the result carries
        'cal_incomplete' instead (DSP7-8)."""
        out = dict(r)
        if (result_mode(r) != self.mode or not self.covers(r["freq_hz"])
                or r.get("dead_ch1") or r.get("trigger_failed")):
            out["calibrated"] = False
            return out
        if self.probes_differ(probes):
            out["calibrated"] = False
            out["cal_probe_differs"] = True
            return out
        f = r["freq_hz"]
        lf = math.log10(f)
        corrected, missing = [], []
        for g, ph in CHANNEL_KEYS:
            if g not in r:
                continue
            if g in self._curves and ph in r:
                a, b = self._line[ph]
                out[g] = r[g] - float(np.interp(lf, self._lf, self._curves[g]))
                out[ph] = r[ph] - (float(np.interp(lf, self._lf, self._curves[ph])) + a + b * f)
                corrected.append(g)
            else:
                missing.append(g)
        near = self.points[int(np.argmin(np.abs(self._lf - lf)))]
        out["cal_range_differs"] = any(
            k in r and k in near and abs(float(r[k]) - float(near[k])) > 1e-9
            for k in ("range_ch1", "range_ch2"))
        out["calibrated"] = bool(corrected) and not missing
        if missing:
            out["cal_incomplete"] = True
        return out

    def describe(self):
        probes = ""
        if self.probes is not None and self.probes != (1.0, 1.0):
            probes = f", probes ×{self.probes[0]:g} / ×{self.probes[1]:g}"
        return (f"{len(self.points)} points, {fmt_freq(self.fmin)} – {fmt_freq(self.fmax)}, "
                f"{self.amplitude:g} V pk, {self.resolution} bit{probes}"
                + (", simulated" if self.simulated else "")
                + f"\n{self.created:%d %b %Y %H:%M}")

    # ---- file ----
    def save(self, path):
        keys = list(self.points[0])
        probes = ("" if self.probes is None else
                  f"; probe1={self.probes[0]:g}; probe2={self.probes[1]:g}")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            fh.write(f"{_HEADER}; mode={self.mode}; amplitude={self.amplitude:g}; "
                     f"resolution={self.resolution}; "
                     f"created={self.created.isoformat(timespec='seconds')}{probes}\n")
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(self.points)

    @classmethod
    def load(cls, path):
        with open(path, newline="", encoding="utf-8") as fh:
            first = fh.readline()
            if not first.startswith(_HEADER):
                raise ValueError("Not a Bode calibration file.")
            meta = dict(part.strip().split("=", 1) for part in first.split(";")[1:]
                        if "=" in part)
            rows = list(csv.DictReader(fh))
        points = []
        for row in rows:
            p = {}
            for k, v in row.items():
                try:
                    p[k] = float(v)
                except (TypeError, ValueError):
                    p[k] = v
            points.append(p)
        probes = ((float(meta["probe1"]), float(meta["probe2"]))
                  if "probe1" in meta and "probe2" in meta else None)
        return cls(meta["mode"], points, float(meta["amplitude"]), int(meta["resolution"]),
                   datetime.datetime.fromisoformat(meta["created"]), probes=probes)


def file_name(mode):
    return f"bode_calibration_{mode}.csv"
