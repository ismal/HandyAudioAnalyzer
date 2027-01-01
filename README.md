# HandyAudioAnalyzer (H2A)

A Python measurement suite that turns a **[TiePie Handyscope HS3](https://www.tiepie.com/en/usb-oscilloscope/handyscope-hs3)** USB oscilloscope with its
built-in generator into an audio and analog test lab: oscilloscope, Bode plotter (network
analyzer), THD meter, a high-resolution averaging distortion analyzer and a hum & noise meter
for (tube) amplifiers — in one window, with
light and dark themes.

<p>
  <img src="docs/screenshots/hs3.jpg" alt="TiePie Handyscope HS3: CH1, CH2 and the generator output (OUT)" width="43%">
  <img src="docs/screenshots/thd.png" alt="FFT tab, dark theme" width="55%">
</p>

*The Handyscope HS3 (CH1, CH2 and the generator output) and the FFT tab.*

## Features

- **Amplifier setup** — the amplifier under test set once for all tabs: load, rated power,
  mains frequency, a generator amplitude limit, power and THD limits, generator ramp-down,
  probe / divider factors per channel (every tab reads volts at the tip), output levels shown
  and typed as W, V rms, dBV or dBu; a
  **gain test** (gain, polarity, channel balance, input for 1 W and rated power); the device
  name and notes, written into every export; and a red **Stop all** button (F12) that stops
  every measurement at once and switches the generator off.
- **Test sequence** — gain → frequency response → THD vs frequency → THD vs power → IMD →
  square wave → XY → hum & noise → crosstalk both ways → output impedance of both channels, one
  after another with a prompt at every change of wiring, into **one report** (HTML and PDF with
  a picture of every result, a CSV per step and a summary CSV); and a **power-up thump**
  recorder.
- **Oscilloscope** — 2 channels, ±0.2 … ±80 V, AC/DC, 12/14/16 bit, each on its own voltage
  axis, with a reference waveform per channel; edge trigger (auto/normal) with draggable level;
  run/single; Vpp, Vrms, mean and frequency per channel; full control of
  the built-in generator (sine, square, triangle, DC, noise; up to 2 MHz, ±12 V) with live
  changes.
- **Bode plot** — stepped-sine gain/phase from 1 Hz to 2 MHz with automatic ranging, points
  per decade (round 1-2-3…9 × 10ⁿ or log-even), CH2/CH1 measurement that cancels generator and
  cable effects, or a stereo mode that measures both channels of a stereo device at once
  (each on its own axis) with a stored loop-back calibration; −1 / −3 dB points, peaking,
  polarity and the **CH1 − CH2 balance** (normalised and difference views, ±0.5 dB band); and
  **4 reference traces** (store, show/hide, recolour, CSV import/export).
- **Feedback loop** — the loop gain of the global feedback loop, measured with the loop opened
  at the Rfb end, or with the loop closed (series injection through a transformer, or at the
  foot of the cathode resistor without one): phase and gain margin at high and low frequencies, the amount and polarity of
  the feedback, Nyquist and Nichols plots, a live trim mode for adjusting the lead capacitor, and
  a what-if that predicts a new Cfb, Rfb, step network or load (capacitive loads, speakers) before
  soldering, with a suggested Cfb.
- **FFT** (THD analysis) — one or both channels (two independent level axes, a reference spectrum per
  channel); THD, THD+N, SINAD, SNR and ENOB with a 7-term Blackman-Harris window, power-spectrum
  averaging, automatic resolution/sample-rate choice, spectrum, harmonics table and bar chart;
  hum lines (k × mains) and supply sidebands (f0 ± k × mains) marked and measured; an H2 tile
  with min-hold for trimming a push-pull amplifier's balance.
- **Distortion analyzer** — the DiAna method: harmonics averaged as complex numbers over many
  captures, so noise falls by √N while distortion stays; coherent sampling (the HS3's generator
  and sampling share one clock); a statistical test so noise is never reported as distortion;
  residual waveform; **two-channel reference mode** that cancels the generator's own distortion.
- **THD vs power** — THD, THD+N, H2 and H3 of both channels against their output power, stepped
  logarithmically and re-levelled per step (tube amplifiers compress) up to the THD or power
  limit; power at 1 / 3 / 5 / 10 % THD; **gain compression** with the power at −0.5 and −1 dB
  (P1dB); several test frequencies to show output-transformer saturation. A second mode measures the **dynamic headroom** with the IHF tone burst: the
  power at clipping in a 20 ms burst against a continuous sine, and with longer bursts the
  supply's time constant (for rectifier and supply changes). A third mode reads the **B+ sag**:
  B+ (through a 1:10 probe) and its ripple against the output power, with a verdict on how
  stiff the supply is.
- **THD vs frequency** — THD, THD+N, H2 and H3 of both channels from 20 Hz to 20 kHz at one
  output power, re-levelled per frequency; or the **power bandwidth**: the power at a THD level
  per frequency, with its half-power points.
- **Square & stability** — square-wave response at 40 Hz … 10 kHz (rise time, overshoot, ringing
  and its damping as the least-damped closed-loop pole, LF tilt; resistive vs capacitive load); a
  10 MSa/s check for ultrasonic and parasitic oscillation, idle and driven, with an optional
  motorboating check (0.2–20 Hz, hum pumping); and tone-burst overload recovery (grid blocking, optionally seen at the output-tube grid).
- **XY transfer** — the transfer curve (output against input) with the straight line taken out:
  crossover kinks (bias too cold), soft and hard clipping, asymmetric clipping; incremental gain
  at the peaks and near zero; repeat mode for adjusting the bias.
- **Bias & balance** — live cathode currents of two output tubes (match, ripple, dissipation);
  push-pull balance of the phase splitter through B+-rated probes (imbalance and phase error
  from 180°); input impedance through a series resistor; the output transformer unpowered
  (turns ratio, reflected impedance, primary resonance, the balance of its halves) and its
  **model** (primary and leakage inductance, winding capacitance, core loss and winding
  resistance fitted to the secondary's impedance, with the stage's predicted bandwidth for a
  given plate resistance); and the output stage under drive (each tube's current against power: bias shift, AC balance, H2 of the
  difference current, conduction angle and the class-A limit, with a live trim for the AC
  balance).
- **Output impedance** — Zout and damping factor of each channel from 20 Hz to 100 kHz by current
  injection (a series resistor into the output, no load switching) or with two loads (R1, then
  R2 when asked), magnitude and phase, Left vs Right; the predicted response on a real speaker
  (an impedance file from REW, ARTA, LIMP … or a typical two-way model).
- **Crosstalk** — leakage of one channel into the other against frequency at one output power
  (re-levelled per frequency), both directions, by
  synchronous detection to about −100 dB, with the HS3's own floor; noise-limited points shown
  as upper limits.
- **IMD** — two-tone intermodulation: SMPTE, DIN and CCIF / DFD, both channels, per order and
  total, from one arbitrary-waveform buffer locked to the scope's clock; captures lined up on the
  tones and averaged as complex numbers; a reference mode cancels the generator's own IMD.
  Multitone (27 tones, 20 Hz – 20 kHz: total distortion split into even and odd order) and
  IMD against output power.
- **Hum & noise** — the residual hum and noise of an amplifier at rest, both channels: hum lines
  at 50/100/150 Hz … (mains frequency measured) with their likely causes, noise without the
  hum lines, A-weighted (IEC 61672) and unweighted, S/N re a power into the load, live hum bars
  for adjusting a hum-balance pot, and a stored instrument floor. A second mode is a
  **microphonics tap test**: armed on a level trigger, it records every tap on a tube (100 ms
  before the trigger, 1.3 s in all) and shows its waveform and spectrogram, peak, ring
  frequency and decay time, with a verdict (*quiet*, *rings at 2.3 kHz for 180 ms*,
  *crackle*), the worst tap marked, renamable taps and a reference to compare after a tube swap.
  A third mode is the **B+ ripple map**: DC and ripple node by node along the B+ chain (1:10
  probe), each filter stage's attenuation against its RC or LC values, the capacitance that
  actually works there (a dried-out capacitor stands out), and the rectifier's balance.
  A fourth is the **crackle hunter / warm-up log**: the outputs recorded for minutes or hours,
  every click and crackle with its time and waveform, marked when it reaches both channels at
  once (mains or supply) or one only (a part in that channel), and hum, noise and DC against
  time from switch-on.
- **Light / dark theme** (Settings → Theme, follows Windows by default) and a chosen
  **start-up tab** (Settings → Start-up tab).
- **Settings files** (File menu): every parameter saved as XML; the last settings are restored
  at start, and the program offers to save changes on close.
- Every tab has a **Simulate** mode, so the program runs without hardware.

## Screenshots

| **Oscilloscope** | **Bode plot** |
|:---|:---|
| ![Oscilloscope](docs/screenshots/oscilloscope.png) | ![Bode](docs/screenshots/bode.png) |
| **FFT** | **Distortion** |
| ![THD](docs/screenshots/thd.png) | ![Distortion](docs/screenshots/distortion.png) |
| **Hum & noise** (simulated amplifier) | **Amplifier** (gain test, simulated) |
| ![Hum & noise](docs/screenshots/hum.png) | ![Amplifier](docs/screenshots/amplifier.png) |
| **THD vs power** (simulated tube amplifier, 1 kHz and 30 Hz) | **Output impedance** (simulated, Left and Right, on a speaker) |
| ![THD vs power](docs/screenshots/thd_vs_power.png) | ![Output impedance](docs/screenshots/output_impedance.png) |
| **Crosstalk** (simulated, both directions and the HS3 floor) | **IMD** (SMPTE, simulated tube amplifier) |
| ![Crosstalk](docs/screenshots/crosstalk.png) | ![IMD](docs/screenshots/imd.png) |
| **THD vs frequency** (simulated tube amplifier, 1 W) | **Square & stability** (1 kHz square, simulated) |
| ![THD vs frequency](docs/screenshots/thd_vs_frequency.png) | ![Square & stability](docs/screenshots/square_stability.png) |
| **XY transfer** (simulated push-pull amplifier, 6 W) | **Bias & balance** (cathode currents, simulated) |
| ![XY transfer](docs/screenshots/xy_transfer.png) | ![Bias & balance](docs/screenshots/bias_balance.png) |
| **Test sequence** (simulated; THD vs power stopped at its 10 % THD limit) | **Feedback loop** (loop gain, simulated, what-if Cfb 100 pF) |
| ![Test sequence](docs/screenshots/sequence.png) | ![Feedback loop](docs/screenshots/feedback_loop.png) |

Oscilloscope, FFT and Distortion: real HS3-10 measurements (generator connected straight to the
inputs). FFT shows both channels on their own level axes, with a reference spectrum per channel
from an earlier 1 V measurement. Bode: stereo mode in Simulate (two simulated amplifier
channels; CH1 on the left axes, CH2 on the right) with the −3 dB points, CH2's peak and the
response summary.

## Quick start (Windows)

1. Install the TiePie **WinUSB driver** (v10 or newer) for the HS3 from
   [TiePie's download page](https://www.tiepie.com/en/download).
2. ```powershell
   pip install -r requirements.txt
   python tiepie_gui.py
   ```
   or double-click `HandyAudioAnalyzer.pyw` (no console window; start-up errors are shown and
   logged). For the tests: `pip install -r requirements-dev.txt`.

Full instructions, wiring, every control and troubleshooting: **[User manual](docs/MANUAL.md)**.
Step-by-step procedures for testing and debugging (tube) amplifiers — safety, hum balancing,
noise, frequency response, THD, channel balance, oscillation: **[Amplifier testing guide](docs/AMPLIFIER_TESTING_GUIDE.md)**
([PDF](docs/AMPLIFIER_TESTING_GUIDE.pdf)).

## What the HS3 achieves with this software

Measured on an HS3-10:

| | |
|---|---|
| Bode loop-back flatness, 10 Hz – 2 MHz | ±0.12 dB, ±0.4° |
| THD, generator → input, 1 kHz, 1 V | −70 dB (mostly the generator's H2) |
| Two-channel reference floor | −80 dB THD |
| Noise of averaged harmonics, 64 captures | −119 dB |
| Square / triangle THD (H2–H10) | 42.80 % / 12.04 % (theory 42.88 % / 12.05 %) |

Instrument details measured along the way (real sample-rate limits, attenuator switch-over,
shared clock, etc.) are in [diana/HARDWARE.md](diana/HARDWARE.md).

## Project layout

| Path | Contents |
|---|---|
| `tiepie_gui.py` | Main window and Bode tab |
| `loop_tab.py`, `loop_gain.py` | Feedback loop tab and its analysis |
| `amp_tab.py` | Amplifier tab: shared setup, limits, gain test |
| `wiring_sketch.py` | Drawn wiring sketches (Amplifier, Output impedance) |
| `sequence_tab.py` | Test sequence tab: the other tabs' measurements in turn, with one report |
| `bode_hs3.py` | Bode measurement core and command-line sweep tool |
| `bode_balance.py` | Bode response summary and channel balance |
| `bode_refs.py` | Bode reference traces |
| `bode_cal.py` | Bode loop-back calibration |
| `scope_tab.py` | Oscilloscope tab, shared instrument lock |
| `hs3_common.py` | Shared HS3 helpers (stop on request, safe release, probe factors) |
| `levels.py` | Output-level fields in W, V rms, dBV or dBu |
| `thd_tab.py`, `thd_analysis.py` | FFT tab and analysis |
| `spectrum_csv.py` | CSV files of the FFT tab's reference spectra |
| `power_tab.py` | THD vs power tab |
| `gain_compression.py` | Gain compression of a THD vs power sweep |
| `headroom.py`, `headroom_analysis.py` | Dynamic headroom (THD vs power) and its analysis |
| `freq_tab.py` | THD vs frequency tab |
| `step_tab.py`, `step_analysis.py` | Square & stability tab and analysis |
| `grid_block.py` | Grid blocking at the output-tube grid (Overload recovery) |
| `xy_tab.py`, `xy_analysis.py` | XY transfer tab and analysis |
| `balance_tab.py` | Bias & balance tab |
| `drive_mode.py`, `drive_analysis.py` | Output stage under drive (Bias & balance) and its analysis |
| `opt_model.py` | Output transformer model (Bias & balance): the equivalent circuit and its fit |
| `impedance_tab.py` | Output impedance tab |
| `crosstalk_tab.py` | Crosstalk tab |
| `imd_tab.py`, `imd_analysis.py` | IMD tab and analysis |
| `hum_tab.py`, `hum_analysis.py` | Hum & noise tab and analysis |
| `tap_test.py`, `tap_analysis.py` | Microphonics tap test (Hum & noise) and its analysis |
| `bplus.py`, `bplus_analysis.py` | B+ ripple map (Hum & noise) and B+ sag (THD vs power) and their analysis |
| `crackle.py`, `crackle_analysis.py` | Crackle hunter / warm-up log (Hum & noise) and its analysis |
| `diana/` | Distortion analyzer (engine, HS3 driver + simulator, UI, 65 tests) |
| `tests/` | Tests of the hum & noise analysis, the THD-vs-power and THD-vs-frequency helpers, the Bode summary, the output impedance, the crosstalk, the IMD, the square-wave / stability analysis, the XY transfer and the bias / balance maths |
| `theme.py` | Light/dark themes |
| `docs/` | User manual, amplifier testing guide (Markdown + PDF; `docs/guide/` has its images and the scripts that rebuild them), screenshots |

The small shared modules (settings files, plot cursors, reference slots, units) are in the full
list: section 26 of the [user manual](docs/MANUAL.md#26-project-structure).

Tests: `python -m pytest tests diana/tests -q`.

## Credits

- Distortion method after **DiAna**, a software distortion analyzer presented on the
  diyAudio forum ("[DiAna, a software distortion analyzer](https://www.diyaudio.com/community/threads/diana-a-software-distortion-analyzer.315785/)").
- Uses [TiePie engineering](https://www.tiepie.com/en)'s **[libtiepie-hw SDK](https://www.tiepie.com/en/libtiepie-hw-sdk)** via `python-libtiepie`.
  Instrument: [Handyscope HS3](https://www.tiepie.com/en/usb-oscilloscope/handyscope-hs3) (product page with datasheet and manual).
  TiePie and Handyscope are trademarks of TiePie engineering; this project is not affiliated
  with them.

## License

[MIT](LICENSE). The TiePie libtiepie-hw library that `python-libtiepie` installs is TiePie
engineering's software under its own terms.
