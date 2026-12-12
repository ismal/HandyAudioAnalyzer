# HandyAudioAnalyzer

Python audio/analog measurement suite for the **TiePie Handyscope HS3** (with built-in AWG), using
TiePie's `libtiepie-hw` SDK (`python-libtiepie`).

| Tab | File(s) | Status |
|---|---|---|
| Oscilloscope (with generator control) | `scope_tab.py` | working |
| Bode plot (stepped sine, 4 reference slots) | `tiepie_gui.py`, `bode_hs3.py`, `bode_refs.py` | working |
| THD / THD+N / SINAD | `thd_tab.py`, `thd_analysis.py` | working |
| Distortion analyzer (DiAna-style averaging, two-channel reference mode) | `diana/` (see `diana/README.md`, `diana/HARDWARE.md`) | working |
| Light / dark theme (View → Theme) | `theme.py` | working |

Only one tab (or program) can use the HS3 at a time; the tabs share a lock and release
the device when they stop.

## Setup (Windows)

1. Install the TiePie WinUSB driver (v10 or newer) for the HS3.
2. `pip install -r requirements.txt`
3. `python tiepie_gui.py`

`python bode_hs3.py --help` runs a Bode sweep from the command line
(`--simulate` works without hardware).

## Bode measurement wiring

```
AWG out ──┬──────────► DUT in
          └─► CH1      DUT out ─► CH2
```

CH1 measures the signal actually at the DUT input, so H(f) = CH2 / CH1. Each point is a
steady-state sine; gain and phase come from a least-squares sine fit at the known frequency.

Measured floor of an HS3-10 with both channels on the generator (10 Hz – 2 MHz, 2 V range):
within 0.12 dB / 0.4°, caused mainly by a small CH1/CH2 front-end mismatch
(`hs3_through_2MHz*.csv`).
