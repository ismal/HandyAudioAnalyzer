# HandyAudioAnalyzer

Python audio/analog measurement suite for the **TiePie Handyscope HS3** (with built-in AWG), using
TiePie's `libtiepie-hw` SDK (`python-libtiepie`).

| Tab | File(s) | Status |
|---|---|---|
| Oscilloscope (with generator control) | `scope_tab.py` | in progress |
| Bode plot (stepped sine) | `tiepie_gui.py`, `bode_hs3.py` | working |
| Bode reference traces (4 slots) | `bode_refs.py` | built, not yet wired into the tab |
| THD | `thd_tab.py`, `thd_analysis.py` | in progress |
| Distortion analyzer (DiAna-style averaging) | `diana/` | in progress |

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
