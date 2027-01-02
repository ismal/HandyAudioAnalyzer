# HandyAudioAnalyzer (H2A) — User Manual

HandyAudioAnalyzer turns a **[TiePie Handyscope HS3](https://www.tiepie.com/en/usb-oscilloscope/handyscope-hs3)** USB oscilloscope with its built-in
arbitrary waveform generator (AWG) into a small audio and analog measurement lab:

| Tab | What it does |
|---|---|
| **Amplifier** | The amplifier under test, set once for all tabs (load, rated power, mains, limits), and a gain test: gain, polarity, channel balance, input needed for 1 W and rated power |
| **Oscilloscope** | Live two-channel scope with trigger, measurements and generator control |
| **Bode plot** | Gain and phase of a circuit versus frequency (stepped-sine network analyzer), with 4 reference traces |
| **Feedback loop** | Loop gain of the global feedback loop, opened at the Rfb end: phase and gain margin at high and low frequencies, amount and polarity of the feedback, live trim, and what a new Cfb, Rfb, step network or load would do (with a suggested Cfb) |
| **Output impedance** | Output impedance and damping factor of each channel against frequency (20 Hz – 100 kHz by default), by current injection (no load switching) or with two loads |
| **Crosstalk** | How much of one channel leaks into the other against frequency, both directions, down to about −100 dB, with the HS3's own floor for comparison |
| **FFT** | Single-shot / continuous harmonic distortion: THD, THD+N, SINAD, SNR, spectrum, harmonics table |
| **THD vs power** | THD, THD+N, H2 and H3 of both channels against output power, stepped up to the THD or power limit; power at 1 / 3 / 5 / 10 % THD; **gain compression** (power where the gain has fallen by 0.5 and 1 dB); several test frequencies (output-transformer saturation). Other modes: **dynamic headroom** with the IHF tone burst (burst power against continuous power, supply time constant) and **B+ sag** (the supply voltage against output power) |
| **IMD** | Two-tone intermodulation distortion: SMPTE (60 Hz + 7 kHz), DIN (250 Hz + 8 kHz) and CCIF / DFD (19 + 20 kHz), both channels, per order and total; reference mode cancels the generator's own IMD |
| **Distortion** | DiAna-style averaging distortion analyzer: measures far below one capture's noise floor, cancels the generator's own distortion in two-channel mode |
| **Hum & noise** | Residual hum and noise of an amplifier at rest: hum lines at 50/100/150 Hz … with likely causes, noise unweighted and A-weighted, S/N re a power into the load, live hum bars. Other modes: **microphonics tap test** (a triggered record of every tap on a tube: waveform, spectrogram, ring frequency and decay time, crackle, a reference to compare), **B+ ripple map** (ripple at each supply node, stage by stage, with the filter's attenuation) and **crackle hunter / warm-up log** (every click and pop over minutes or hours, per channel, with the noise and hum as the amplifier warms up) |

All numbers quoted in this manual were measured on an HS3-10 (10 MSa/s model) unless stated
otherwise. For step-by-step procedures (safety, hum balancing, noise, frequency response, THD,
channel balance, oscillation) see the **[Amplifier testing guide](AMPLIFIER_TESTING_GUIDE.md)**.

> [!CAUTION]
> # ⚠️ DANGER: HIGH VOLTAGE ⚠️
> ## Never use AC coupling on a point above 200 V DC, not even through a 1:10 probe
> **Read [High voltage and AC coupling](#high-voltage-and-ac-coupling) before you measure on B+,
> plates or the phase splitter.** With AC coupling the probe may not divide the DC: the full
> 250–450 V can then reach the HS3 input, which takes 200 V at most.

---

## Contents

1. [Requirements and installation](#1-requirements-and-installation)
2. [Starting the program](#2-starting-the-program)
3. [Wiring](#3-wiring)
4. [General behaviour](#4-general-behaviour)
5. [Amplifier tab](#5-amplifier-tab)
6. [Test sequence tab](#6-test-sequence-tab)
7. [Oscilloscope tab](#7-oscilloscope-tab)
8. [Bode plot tab](#8-bode-plot-tab)
9. [Feedback loop tab](#9-feedback-loop-tab)
10. [Square & stability tab](#10-square--stability-tab)
11. [XY transfer tab](#11-xy-transfer-tab)
12. [Bias & balance tab](#12-bias--balance-tab)
13. [Output impedance tab](#13-output-impedance-tab)
14. [Crosstalk tab](#14-crosstalk-tab)
15. [FFT tab](#15-fft-tab)
16. [THD vs power tab](#16-thd-vs-power-tab)
17. [THD vs frequency tab](#17-thd-vs-frequency-tab)
18. [IMD tab](#18-imd-tab)
19. [Distortion tab](#19-distortion-tab)
20. [Hum & noise tab](#20-hum--noise-tab)
21. [Settings files (File menu)](#21-settings-files-file-menu)
22. [Light and dark theme](#22-light-and-dark-theme)
23. [Command-line Bode sweep](#23-command-line-bode-sweep)
24. [Measured performance of the HS3](#24-measured-performance-of-the-hs3)
25. [Troubleshooting](#25-troubleshooting)
26. [Project structure](#26-project-structure)
27. [Running the tests](#27-running-the-tests)

---

## 1. Requirements and installation

**Hardware**
- [TiePie Handyscope HS3](https://www.tiepie.com/en/usb-oscilloscope/handyscope-hs3) (any speed variant: HS3-10/25/50/100) with the built-in
  AWG. Its product page has the datasheet and the instrument manual.
- Windows 10/11, 64 bit (Linux should work with libtiepie-hw for Linux, but was not tested).

**Software**
1. Install the TiePie **WinUSB driver** (version 10 or newer) from
   [TiePie's download page](https://www.tiepie.com/en/download).
2. Install Python 3.12 to 3.15 (tested with 3.14).
3. In the project folder:

   ```powershell
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

   This installs the tested versions of `python-libtiepie` (TiePie's official bindings for the
   [libtiepie-hw SDK](https://www.tiepie.com/en/libtiepie-hw-sdk), which bring the DLLs with
   them), `numpy`, `PySide6` and `pyqtgraph`. For the tests and the command-line plots also
   `pip install -r requirements-dev.txt` (`pytest`, `matplotlib`). The versions are pinned
   because the program adjusts some pyqtgraph internals for the dark theme.

## 2. Starting the program

```powershell
python tiepie_gui.py
```

or double-click **`HandyAudioAnalyzer.pyw`** (no console window). Errors at start-up are then
shown in a message box and written to `Documents\HandyAudioAnalyzer\HandyAudioAnalyzer.log`.
The window opens no larger than the screen has room for. On a small screen the settings on the
left scroll.

The window opens on the **Bode plot** tab; choose another under **Settings → Start-up tab**
(see [Light and dark theme](#22-light-and-dark-theme)). Every tab has a **Simulate** checkbox, so the whole
program can be explored without an instrument connected. Simulate is never saved: the program
always starts measuring for real.

`Documents` is the folder Windows calls Documents, also when it has moved to OneDrive or another
drive. Settings files, calibrations, exports and reports go to `Documents\HandyAudioAnalyzer`.

## 3. Wiring

The HS3 has one generator output (BNC, 50 Ω) and two inputs (CH1, CH2; 1 MΩ ∥ 40 pF, plus
about 100 pF per metre of cable). Use a BNC T-piece to split the generator output.

> **Maximum input voltage: 200 V** (DC + AC peak, below 10 kHz) on every range; 600 V only
> with a 1:10 probe **and DC coupling** ([see below](#high-voltage-and-ac-coupling)). The largest *measuring* range is ±80 V. In a tube amplifier the B+, plate
> and screen voltages and anything before a coupling capacitor are far above that: never connect
> an input there directly. Amplifier outputs (on their load) are fine: ±80 V is about 400 W
> into 8 Ω.

### High voltage and AC coupling

> [!CAUTION]
> # ⚠️ STOP: read this before measuring on B+ ⚠️
> ## No AC coupling above 200 V DC, with any probe
>
> **Why**: a 1:10 probe divides DC only while a current flows through its 9 MΩ and the input's
> 1 MΩ. In most oscilloscopes AC coupling puts a capacitor in front of that 1 MΩ. No DC flows
> then, and the input charges to the **full voltage at the probe tip**: with 432 V on the tip it
> would pass 200 V after about half a second. This can destroy the HS3 and put a dangerous
> voltage on it. A 1:100 probe does not help.
>
> **Not yet checked on the HS3**: its datasheet does not show the input circuit. Treat it as
> dangerous until the check below says otherwise.
>
> **This concerns**, at any point above 200 V DC:
> - **AC coupling chosen on the Oscilloscope tab**
> - every mode that measures AC coupled: Hum & noise (its default), the microphonics tap test, THD vs
>   power and THD vs frequency, and the FFT tab when AC is chosen there. They are made for an
>   amplifier's output, so never move a probe to B+ or a plate while one of them runs
>
> **Safe**: **DC coupling** through a 1:10 probe rated for the voltage. The three modes made for
> such points, **B+ ripple map**, **B+ sag** and **Push-pull balance**, always use it. A
> multimeter is safe too, and so are amplifier outputs on their load with either coupling.

**How to check your HS3**, without any high voltage:

1. Disconnect the amplifier, the probes and the generator lead from the HS3.
2. Start the Oscilloscope tab with CH1 on **DC** coupling and put an ohmmeter across CH1's BNC
   (centre to shell). It should read about 1 MΩ.
3. Switch CH1 to **AC** coupling, with the tab still running, and read again:
   - **about 1 MΩ**: the resistor comes first, the probe divides the DC, and AC coupling through
     a 1:10 probe is safe up to the probe's rating;
   - **open, or climbing without end**: the capacitor comes first. The danger is real: keep to
     the rule above.

The input capacitance matters only on high-impedance nodes: a 100 kΩ source with 40 pF plus a
metre of cable rolls off by 3 dB near 11 kHz. Measure such points through a 1:10 probe. With
*AC* coupling the inputs have a high-pass at about 1.5 Hz (−0.02 dB and +4° at 20 Hz). The THD vs
power sweep, THD vs frequency and the tap test always use AC; Hum & noise does by default; on the
Oscilloscope and FFT tabs you choose; every other mode, B+ sag and dynamic headroom included,
always uses DC.

**Bode plot and Distortion reference mode** — measure the device under test (DUT):

```
 AWG out ──┬──────────────► DUT input
           │                   │
           └──► CH1            DUT output ──► CH2
```

CH1 measures the signal that actually arrives at the DUT, so the generator's 50 Ω output
impedance and cable effects cancel out of the result.

**Bode plot, stereo mode** — a stereo (two-channel) device, both channels at once:

```
 AWG out ──┬──► DUT left input      DUT left output  ──► CH1
           └──► DUT right input     DUT right output ──► CH2
```

No channel measures the input here: the program assumes the generator delivers an ideal sine
of the set amplitude (accurate to about 0.4 %, ±0.035 dB). The set amplitude is the voltage
without load: the generator's 50 Ω output and the amplifier's input form a divider. Two 100 kΩ
inputs on a T-piece lose 0.01 dB, which does not matter; a 600 Ω input would lose 0.7 dB, so
measure such inputs in *Transfer* mode, with CH1 on the input. A *loop-back calibration* (Bode section) removes the generator's own
response: for it, connect the generator straight to CH1 and CH2 (as in the self-test below).

**Self-test / loop-back** — both inputs directly on the generator (no DUT). A Bode sweep should
then read about 0 dB / 0°, and the distortion tabs measure the HS3's own floor.

**FFT tab and single-channel Distortion** — the generator (or an external source) through the
DUT into the selected input channel.

**Hum & noise tab** — the amplifier at rest:

```
 amplifier inputs shorted (or terminated with the source resistance, e.g. 1 kΩ)
 AWG out: not connected
 amplifier left output  (on its load resistor) ──► CH1
 amplifier right output (on its load resistor) ──► CH2
```

Connect CH1/CH2 ground to the amplifier's output ground. One ground connection only, through
the HS3's USB cable to the PC, can itself make a ground loop: if hum changes when the laptop
charger is unplugged, that is the measurement, not the amplifier.

> The generator can output up to ±12 V. Check that the amplitude is safe for your circuit
> before starting a measurement.

## 4. General behaviour

- **One user of the HS3 at a time.** The tabs share the instrument through a lock. If you start
  a measurement while another tab is using the HS3, you get an *Instrument busy* message.
- **Button colours**: buttons that start something (a measurement, a sweep, the sequence, the
  generator) are green, buttons that stop it are red; the second way to start a tab's
  measurement is blue (*Single* on the Oscilloscope, *Continuous* on FFT and Hum & noise,
  *Measure calibration…* on Bode, *Record power-up thump…* on Sequence). All are faded in the
  same colour while they cannot be clicked (a Stop button while nothing runs).
- **Stop all** (red button at the top right, or **F12** from every tab; not while a dialog box is open — close it first) stops every running
  measurement on every tab and the test sequence: each ramps the generator down, switches it
  off and releases the HS3.
- **Status bar** (bottom of the window): on the right **● Ready**, or **● Measuring:** and the
  tabs whose measurement runs; on the left messages such as Stop all's. When the generator
  could not be switched off at the end of a measurement (a USB error), a red *⚠ The generator
  may still be on* stands there on every tab until a later switch-off succeeds, whatever the
  tab itself says: turn the amplifier down or off, then unplug the HS3. Stop all says so too, a
  sequence starts no further step, and closing the program shows the warning first. When the
  HS3 was unplugged and plugged in again its generator is off: the next measurement or test
  sequence on it finds that out and clears the warning. A measurement on another HS3 does not
  clear it; if this one stays unplugged, restart the program. Measurements that use no test
  signal (hum, taps, B+, bias, an external source) do not start while the generator cannot be
  switched off.
- **Leaving a tab stops it.** Switching away from the Oscilloscope tab, the Distortion tab, a
  *continuous* FFT or Hum & noise measurement (a single one, however many averages, finishes),
  a gain test, the THD vs power tab (a sweep, dynamic headroom or B+ sag), a THD vs frequency
  sweep, an IMD measurement, the Square & stability tab, the XY transfer tab, the bias readout,
  Bias & balance's Output stage under drive, the Feedback loop's live trim or an armed
  microphonics tap test stops the measurement and frees the instrument. (Bode, Output
  impedance, Crosstalk, the Bias & balance tab's sweeps, a Feedback loop sweep, the B+ ripple
  map and a crackle / warm-up log run on.)
- **The HS3 is released after each measurement**, so other programs (including TiePie's own
  software or a second copy of this program) can use it when this one is idle. While a program
  *is* using the HS3, it is invisible to all others — see [Troubleshooting](#25-troubleshooting).
- **Frequency fields** accept engineering notation: `10`, `1k`, `2.5M`, `1e6`, `250 Hz`,
  `1.5 kHz`, also with a decimal comma (`1,5k`, `0,5 s`). A comma followed by exactly three
  digits, such as `20,000` or `1,000 Hz`, is refused as ambiguous: write `20000` or `20k` (or
  `1.5k` for one and a half kHz).
- **Stop** takes effect at once, also in the middle of a long capture (a Bode point at 1 Hz,
  auto ranging in the Distortion tab).
- **Closing the window** stops every running measurement, waits ("stopping measurements…",
  normally a fraction of a second) until each one has switched the generator output off and
  released the HS3, and then closes. If you changed any setting, the program first offers to
  save the settings (see [Settings files](#21-settings-files-file-menu)). If a measurement still
  has not stopped after about half a minute (a hung driver call), the program asks whether to
  quit anyway; the default, No, keeps it open. Quitting then may leave the generator output on:
  switch the amplifier off or unplug the HS3.
- **Help → About** shows the program name and version (currently 0.1).

## 5. Amplifier tab

![Amplifier tab](screenshots/amplifier.png)

Describes the amplifier under test once, for all tabs, and measures its gain.

### Device under test
**Device** (e.g. "Mullard 5-10, serial 123") and **Notes** (e.g. "after recapping, new
EL84s") head every CSV export of every tab (as `# Device` and `# Notes` lines) and the test
sequence's report. A file of a result from Simulate also has a `# Simulated` line (with which
part of it, if only a part is). Each is kept on one line: a line break or other control character, typed or
pasted (for example a manual line break pasted from Word), becomes a space. Leave them empty to
leave them out.

### Amplifier and limits
| Setting | Meaning | Used by |
|---|---|---|
| Load | Load resistor on each output (4 / 8 / 16 Ω, or type a value: `4.7`, `4,7`, `4 Ω`, `4 ohm`, `4R7`). Something else turns red and 8 Ω is used, with a warning in the summary. Never run a tube amplifier without a load | Output power in the FFT and Distortion tiles, S/N in Hum & noise, gain test |
| Rated power | Rated output power per channel | Gain test (input needed for rated power) |
| Mains | 50 or 60 Hz | Hum lines (Hum & noise), hum rejection (Bode), test-tone tip (FFT) |
| Generator limit | Largest generator amplitude (V peak) any tab may set. Default 12 V = no limit | Amplitude fields of Oscilloscope, Bode, FFT, Distortion, Bias & balance (the Output transformer model's re-reads included); gain test |
| Max. output power | Output power per channel that should not be exceeded | Gain test stops above it and re-clamps at once if it is lowered while the test runs; THD vs power and THD vs frequency stop, clamp and retarget a running sweep; FFT and Distortion warn above it; IMD compares every capture's output peak (the tones together, as the power of a sine with that peak) with it: where that peak would pass it by more than 20 % (more gain at the low tone than at f2, or compression near clipping), the generator is held where the peak reaches it (⚠ power limit; a power sweep ends there), and the run stops if a capture is still more than 20 % above it after three re-levels; Crosstalk measures a point (or its 1 kHz gain) again at a lower generator level when a capture reads more than 5 % above it, and stops if the output stays above it; XY (judged on the output's fundamental, so a parasitic oscillation riding on the peaks does not stop it; a raw peak above twice the power still does) and Square & stability (square wave and oscillation check) stop when a captured output is above it (10 % allowed for the gain measurement); all follow it when it changes while they run |
| Max. THD | THD that should not be exceeded | FFT and Distortion warn above it (and later THD-vs-power and THD-vs-frequency sweeps stop there, also when it is lowered while they run) |
| Generator ramp-down | When the generator is switched off (Stop, end of a measurement, Stop all, closing, a waveform change on the Oscilloscope tab), its amplitude is first lowered to 1 % over this time (default 0.3 s), so the sine stops without a click. An Oscilloscope offset (or the DC waveform's level) is brought to 0 V over the same time, and starting the generator with an offset ramps the offset up from 0 V over this time. With 0 s both happen at once | All tabs |

A number typed into Generator limit, Max. output power, Max. THD or a CH1/CH2 probe factor, and a
value typed into Load, takes effect when you press Enter or leave the field (or choose a Load
from the list); the arrow keys act at once. Typing 20 over 15 W therefore never sends 2 W to the
other tabs or to a running measurement, and retyping 10 (or 10.04) over a ×10 probe never sends
×1 to the Oscilloscope.

Below the settings the tab shows the voltages that belong to 1 W and to the rated power into
the load, and whether the HS3's ±80 V range (× the probe factor) covers them.

### Probes and units
| Setting | Meaning |
|---|---|
| CH1 / CH2 probe / divider | The attenuation in front of each input: 10 for a 10:1 probe or a 10:1 resistive divider (enter its measured ratio, e.g. 10.04), 1 for a straight cable. Every tab then reads, ranges and triggers in **volts at the probe tip**: the range lists become the HS3's ranges × the factor (with 10: ±2 V … ±800 V), and powers, gains and levels follow. A change applies from the next measurement (the Oscilloscope at once). *Bias & balance* has its own probe setting and ignores these; simulations ignore them too |
| Show levels as | How output-level fields (*Output power* of THD vs frequency, Crosstalk, IMD, XY; *Test power* of the sequence; the start power of THD vs power; the reference power of Hum & noise) show their value: **W** into the load, **V rms** across it, **dBV** (re 1 V) or **dBu** (re 0.775 V). Any of these fields takes any unit typed with it — `2 W`, `500 mW`, `4 V`, `12 dBu` — and a bare number (`5`, `-6`) is in the unit shown; a negative voltage is refused. The rms part may be typed in any case (`4 V RMS`); a complete value with an unknown unit (`4 A`) is refused instead of silently reverting. The arrow keys and the mouse wheel step 1/10 of the value's decade (1 → 1.1 W, 0.05 → 0.051 W) or 0.5 dB. Results stay in W |

A divider for more than ±80 V: e.g. 9 kΩ + 1 kΩ (factor 10, 10 kΩ load on the amplifier; use
resistors rated for the voltage and power), or a 10:1 scope probe. The HS3's input impedance
(1 MΩ) is in parallel with the lower resistor: measure the ratio with the HS3 connected, or
use a low-value divider where 1 MΩ does not matter.

> **Set the generator limit** once you know the amplifier's sensitivity: a power amplifier
> reaches full power with 0.5 … 2 V rms at its input, while the generator can give ±12 V. The
> gain test suggests a value. A lowered limit also lowers amplitudes that are already set,
> and every tab lowers the drive of a measurement that is already running: the generator
> amplitude comes down at once, and a sweep that cannot go on ends with a generator-limit
> warning.

The ramp-down removes the click of a sine that stops mid-wave, and on the Oscilloscope tab the DC
step of an offset when the generator starts or stops. The HS3's output relay still
makes a short step (measured up to 1.6 V pk-pk with only the HS3 inputs on the generator) when
the output is switched off; turn the volume down first where that matters.

### Gain test
Wiring: generator to both amplifier inputs (T-piece), each output on its load resistor to CH1
and CH2 — the same as the Bode stereo mode (see [Wiring](#3-wiring)). Set the volume control
fully up, or where you want to measure.

| Setting | Meaning |
|---|---|
| Frequency | Test frequency, 1 kHz by default |
| First level | Generator level for the first, small-signal step: 10 mV rms by default, safe for any power amplifier (less when Max. output power is below 0.13 W into 8 Ω, so that a gain of up to 100 cannot pass it). A larger value is applied in steps of at most 4×, each checked against the power limit before it is applied (predicted from the trend of the points measured so far, so a gain that rises with level is allowed for). If the output goes above the max. output power before the First level is reached, the test stops with *Stopped: the output went above the limit of X below the First level* |
| Then measure at 1 W | Raise the level (via ¼ of it) until the louder channel gives 1 W into the load (or the max. output power, if lower; within 2 %, or from 3 % below to 2 % above it when the power limit cut the level) and measure again. The first step to that level is aimed at no more than 95 % of the max. output power, also for a gain that rises with level. At most three corrections, each raising the level by at most 1.25×. Before a raise relies on it, a gain reading more than 10 % below the point before is measured once more at the same drive, so a single low reading cannot drive the amplifier far above 1 W; two low readings in a row can still overshoot, and the status names it. A drop that is still there is judged against small signal measured again at its own, lower drive. If the output compresses or clips first (gain more than 10 % below small signal, or the power no longer following a level raised by more than 10 %), the test stops with *Output compresses/clips at X W: no 1 W point* and keeps that last point under its real power. Skipped when the generator limit does not allow it |

**Measure gain** gives, per channel and per level: output voltage and power, gain (dB and
factor), phase against the generator and the **polarity** (in phase / inverted). Below that:
the **channel balance** (CH2 − CH1), the **input needed for 1 W** and **for the rated power**
(extrapolated from the 1 W gain: a tube amplifier usually compresses a little towards full
power), and the gain change between the two levels. The inputs for 1 W and for the rated power,
and the generator-limit tip, come from the gain at the last level; if that gain is more than
10 % below the largest measured on the channel (a stop on a gain drop, a compressing output),
they come from the largest gain instead, which gives the lower, safe input. Notes warn about opposite polarity of the
channels (a reversed output transformer or speaker connection), a balance worse than 1 dB, and
a rated power that needs more than the generator limit. A channel with hardly anything but noise
(less than 3 % of the other one) shows “–” and is named with its level (*CH2 is 34 dB below CH1:
is that channel dead (tubes, fuse, volume or balance control), or its lead off?*), and then no
polarity or balance is judged. When neither output gives a signal, only that is said (*Hardly any
signal at either output*), without figures. A capture without a valid signal (no
signal, or the trigger failed on a channel) is repeated up to three times; then the test stops
with *no valid capture* and never raises the level. The results and the notes are shown
in a larger font than the rest of the tab, to be read from a distance at the bench.

When a capture reads above the max. output power (a gain that rises with level, or a low
reading just before), the generator is lowered at once and the point measured again; the test
stops if the output cannot be brought below the limit, or when an input clipped. If such a
capture was more than 5 % above the limit, the final status names it, however the run ends:
*… · ⚠ a capture reached X W, above the limit of Y W …* (for example *Done · ⚠ …* or
*Not measured at 1 W: … · ⚠ …*), and the test sequence marks the step at least *check*.
If the first, small level gives a gain below 0.1 (amplifier off or on standby, volume at zero, a
lead off), the test stops there with *Hardly any signal at the output* and never raises the
level; it does the same when the gain falls below 0.1 at the ¼ level or on the way to 1 W (a
fuse, the protection, a lead). The gain read before that stays in the table, and the note says
that there was an output. The test sequence stops on it.
A generator limit or max. output power lowered while the test runs is adopted at once: the
generator amplitude is clamped at once and the step-up stops.
Accuracy: the gain is the output over the generator's *set* level; in loop-back (generator
straight to CH1/CH2) it reads −0.10 dB at 100 mV and −0.03 dB at 2.8 V, i.e. ±0.1 dB. It
measures at 16 bit up to 5 kHz and at 14 bit above (16 bit's 195 kSa/s is too slow for 10–100
kHz: the sample timing alone would cost up to −3 dB at 90 kHz); Simulate uses the same.

## 6. Test sequence tab

![Test sequence tab](screenshots/sequence.png)

*Screenshot: Simulate, the twelve steps run (THD vs power stopped at its 10 % THD limit, and XY
transfer found a crossover kink, so both are marked to check) and a power-up thump recorded (the
plot).*

Runs the measurements of the other tabs one after another and writes **one report** of the
amplifier: an HTML page and a PDF with every step's result and a picture of its tab, plus a CSV
per step and a summary CSV. Fill in the **Device** and **Notes** fields on the Amplifier tab
first: they head the report and every CSV.

| Step | Tab | Wiring |
|---|---|---|
| 1 Gain, balance and polarity | Amplifier (gain test, then 1 W) | **A** |
| 2 Frequency response | Bode plot, stereo mode, the generator set for the test power from the gain of step 1 (when step 1 ran in this sequence and gave a gain, also if it was marked check for a harmless warning; otherwise the Bode tab's own amplitude, and the report says so). If the Bode amplitude box cannot set the level the test power needs (minimum 0.01 V pk, three decimals), the step is marked ⚠ check and the note gives the level and power it really ran at. Where even 0.01 V pk gives more than Max. output power (a gain of ×100 with a maximum below about 60 mW), the step is refused, or the sweep ends when the maximum is lowered that far while it runs, and the sequence stops. A gain below 0.1 (the gain test saw hardly any output: amplifier off or on standby, volume at zero, a lead off) is refused: the step fails and the sequence stops instead of sweeping at the generator limit | **A** |
| 3 THD vs frequency at the test power | THD vs frequency | **A** |
| 4 THD vs power | THD vs power | **A** |
| 5 IMD (SMPTE) at the test power | IMD | **A** |
| 6 Square wave 1 kHz | Square & stability | **A** |
| 7 XY transfer at the test power | XY transfer, both outputs | **A** |
| 8 Hum and noise | Hum & noise | **B** |
| 9, 10 Crosstalk left → right, right → left | Crosstalk | **C**, **D** |
| 11, 12 Output impedance, left and right | Output impedance | **E** (per channel) |

Wiring **A**: generator through a T-piece to both inputs, each output on its dummy load to CH1
(left) and CH2 (right), volume fully up — as for the gain test. **B**: both inputs shorted, the
generator disconnected. **C / D**: the generator to one input, the other input shorted.
**E**: the channel's input shorted, the generator through the series resistor to its output
(see [Output impedance tab](#13-output-impedance-tab)). Before every change of wiring the
sequence stops and shows what to connect: **Continue**, **Skip these steps** or **Stop
sequence**. A simulated sequence says that there is nothing to connect and shows the wiring for
information only.

| Setting | Meaning |
|---|---|
| Steps | Tick the steps to run (**All** / **None**). The order is fixed |
| Test power | Output power for the steps at a fixed level: frequency response, THD vs frequency, IMD, XY transfer and crosstalk. 1 W is the usual reference; at most the Amplifier tab's max. output power (lowering that during a sequence caps the test power for the remaining steps and the report; a running Bode step whose level came from the measured gain goes on at once at the lower generator level, never a higher one, and is marked check with a note giving the levels it ran at) |
| Simulate | Runs every step in its tab's Simulate mode (to try the sequence without an amplifier). `summary.csv` and the steps' CSV files then say `# Simulated, yes` |

Every step uses **the settings on its own tab** (frequency range, averages, limits): set them
there once. The sequence only sets what the step needs — the mode, the test power, the
direction or channel — and puts those back after the step. While a step runs its tab is shown,
so you can watch it; clicking other tabs to look around does not stop it. A measurement you
start yourself on another tab stops when you leave that tab, as always; one started on the
step's own tab before the step was recorded ends the sequence, and the step is marked *failed*
instead of taking over its result. The tab's own settings are then put back when that
measurement has ended, and a Bode sweep's level only goes down while it runs. **Stop** (or
**F12**) stops the running step and ends the sequence; the report then holds the steps done so
far. While the program asks whether to save changed settings because you are closing it, the
running step goes on but no further one starts; after *Cancel* the sequence continues. Saving
the settings during a sequence saves your own values, not the step's temporary ones. That
includes values a tab changes by itself (the Output impedance amplitude follows its method).

The sequence **stops by itself** after a step that ends on an error or a safety limit (no
signal, output above the power limit, an instrument error, a clipped input — also when only
some points of a Bode, crosstalk or output impedance sweep clipped, or a channel of the square
wave or XY transfer step — or a user Stop), so it never drives the amplifier on while the tab's
message is waiting for you. It also stops when a step fails to start (invalid settings, the
instrument busy, a configuration error) and restores its settings. When the generator could not
be switched off at the end of a step, that step is marked *failed* and no further one starts,
with or without a change of wiring. Started while the warning of an earlier measurement still
stands, a sequence first tries once more to switch the generator off, and stops only when that
fails too; a sequence in Simulate starts in any case. The message that asks for new wiring
waits until no other measurement runs (one you started by hand beside the sequence); the log
says so. A step that merely skips its 1 W sub-step because the generator limit does not allow
it is not such a stop. The crosstalk and output impedance steps clear their tab's earlier
sweeps first, so the report holds only the sequence's own; a step that gives no result has no
table, CSV or screenshot in the report (rather than the tab's previous one).

**The report** goes to `Documents\HandyAudioAnalyzer\reports\<date>_<time>_<device>\`:
`report.html`, `report.pdf`, `summary.csv` (step, result, status, time, file names, the test
power as the step started and at its end) and per step `NN_<step>.csv` and `NN_<step>.png`. If
a folder of that name is there already (a second program window started a sequence in the same
second), the new one ends in `_2`. **Open report** and **Open folder** open them. The link at
the end of the log shows the report in the log panel itself; its CSV links show each file as a
table there. **◀ Back** goes one page back, **Back to log** returns to the log and **Open in
another program** opens the page shown (the report in a web browser, a CSV in a spreadsheet).
Each step at a fixed level gives the test power it ran at; when a lowered Max. output power
brought it down, the first lines of the report give both values. For the frequency response it
is the power its generator level gives at the gain measured in the sequence, so less than the
test power where the generator limit cut that level; without a measured gain the step runs at
the level of the Bode tab and no power is given. A test power brought down stays down for the
rest of the sequence, also when the limit is raised again. The report names the device, load
and limits of the Amplifier tab as they were at the start, and its CSV files the same device;
what you change there meanwhile is listed under the step in which it changed. Notes typed
during the sequence are included, unless the device name was changed as well. A new sequence,
or new log text, brings the log back by itself. A step whose status reports a problem (stopped,
clipped, a ⚠ warning, not measured, limit reached early) is marked *check* in the summary, and
so is a gain, square-wave or XY transfer step whose summary carries a warning (ringing,
opposite polarity, a channel difference over 1 dB, a crossover kink); read its section. The ⚠
lines under a frequency response (a peak at the top, the channels more than ±0.5 dB apart) are
common on healthy tube amplifiers and leave the step *done*. Marked *check* are also a
frequency response or IMD step whose level the generator limit cut (its note gives the power
actually reached instead of the test power), and a frequency response step whose level fell
while it ran because the generator limit, Max. output power or the load was changed on the
Amplifier tab (its note gives each level with its cause, and the power when the gain was
measured in the sequence). The report uses the light theme's colours even when the program is
in the dark theme; the plot pictures in it are taken as shown on screen.

### Power-up thump
Records both outputs for 10.7 s while you switch the amplifier on: the turn-on thump that a
loudspeaker would get. Wiring: amplifier **off**, input shorted, dummy loads on both outputs to
CH1 / CH2. Click **Record power-up thump…** and confirm (while another measurement runs, or the
generator could not be switched off, a message says so instead); when the status line says
**switch the amplifier on now** (about a second later, once the HS3 is open), switch it on
within a second or two. Per channel: the largest swing from the starting level and when it
happened, the peak power into the load (named with it) and the DC left at the end. Choose the
**Range** large enough: a clipped record says "≥" before the swing ("≤" when it went down) and
before the peak power, since the real one was larger. The picture is added to the next report,
as long as the device name on the Amplifier tab is still that at the start of the recording and
the report is of the same kind (a simulated thump only in a simulated sequence's report, a real
one only in a real one). If the recording fails (an HS3 error), the status line says *Thump
recording failed* with the reason.

The plot shows both outputs (key: CH1 / CH2), DC-coupled, in volts at the probe tip over the
whole 10.7 s record. It draws the lowest and the highest sample of every short stretch, so a
click of a single sample is visible too. A normal thump is one short swing of a few hundred mV
to a volt or two that settles within a second; on the 10.7 s axis it is a narrow spike with the
rest of the trace near 0 V. With **Simulate** ticked there is no dialog and no HS3: a made-up
thump (a swing of about 1.8 V at about 2 s) appears at once, marked *SIMULATED* above the plot,
in the log and in the report.

## 7. Oscilloscope tab

![Oscilloscope](screenshots/oscilloscope.png)

**Channels** — CH1 and CH2 each have an enable box, an input range (±0.2 V … ±80 V) and
DC/AC coupling. At least one channel stays enabled. **⚠️ No AC coupling on a point above 200 V DC,
not even through a 1:10 probe**: see [High voltage and AC coupling](#high-voltage-and-ac-coupling).

**Timebase**
- **Time span**: the total time shown: 1-2-5 presets from 10 µs to 5 s, or type a value from 1 µs to 10 s (e.g. `200u`,
  `10 ms`).
- **Record length**: 1 k … 131 072 samples (the HS3's maximum).
- **Resolution**: 12, 14 or 16 bit. Higher resolution means less noise but a lower maximum
  sample rate.
- The panel shows the resulting sample rate (record length ÷ span, limited by the instrument).

**Trigger**
- **Source**: CH1, CH2 or *Free run*. **Edge**: rising or falling. **Level** in volts (also
  draggable as the dashed line in the plot), limited to ± the source channel's input range:
  changing the range or the source moves a level outside it to the edge.
- **Mode**: *Auto* shows a capture even without a trigger (after a short timeout);
  in this mode and in *Free run* the scope stops with *The HS3 delivered no data …* when a
  record does not come within 5 s of its end. *Normal* waits for a trigger: when none has come
  for half a second (for a long time span: about 1.5 times the time on screen), also after a
  setting has changed, the status line says *Waiting for trigger…*.
- The trigger point is in the middle of the screen (t = 0, dotted line). The indicator at the
  top right shows *Trig'd*, *Auto (no trigger)* or *Free run* for the record on screen and, in
  Normal mode while the scope runs and no trigger comes, *Waiting for trigger*. When the scope
  stops it shows the state of the last record of that run again (nothing if that run captured
  none).

**Run / Single / Stop** — continuous capture, one capture, or stop. Settings changed while
running apply to the next capture.

**Two voltage axes** — CH1 uses the **left** axis and CH2 the **right** axis, each with its
numbers in the channel's colour and each spanning its own input range. They are independent:
- **Scroll or drag on the left axis** to zoom or move CH1 only; on the **right axis** for CH2
  only (like the position and volts/div knobs of a bench scope).
- Inside the plot the mouse zooms and pans the **time** axis (both channels together). The
  zoom, also that of the voltage axes, stays when the trigger (also by dragging its line), the
  coupling or the record length changes, and across Run, Single and Stop; a changed range keeps
  that of the time; a new time span, or a resolution whose rate limit changes the time on
  screen, resets it.
- **Reset Y axes** (below the plot) sets both axes back to their input ranges; changing a
  channel's range does the same for that channel. A channel unticked on a stopped tab is only
  hidden: ticked again, its capture is back.
- The trigger-level line is drawn on the trigger source's axis.

**Reference waveforms** — above the plot, one slot per channel:

| Control | Function |
|---|---|
| Colour swatch | Click to choose the reference colour |
| Checkbox | Show / hide the reference (labelled with the time it was stored) |
| **Store** | Keep the channel's last captured waveform as its reference |
| **Clear** | Remove the reference |

References are drawn dashed on their channel's axis, behind the live traces, positioned
relative to the trigger point, so you can compare a new signal with an earlier one.

**Y-cursors** — the **CH1 Y-cursor** and **CH2 Y-cursor** buttons at the right of the
reference row (as on the Bode and FFT tabs) measure a level and a voltage difference on that channel's axis (each channel
has its own scale, so each has its own pair of lines):
1. Click the button (it turns the accent colour); the mouse pointer becomes a cross.
2. Click in the plot: a dotted horizontal line in the channel's colour marks that level, *Y1*.
3. Move the mouse up or down: a second line, *Y2*, follows it. An arrow joins the two lines
   (near the left edge for CH1, near the right one for CH2) with the difference
   **ΔV = Y2 − Y1** next to it.
4. Click again: both lines stay. Instead of click, move, click you can also press, drag and
   release.

The levels are written on the lines, ΔV beside the arrow, and all of them again to the right
of the channel table, each channel's pair on that channel's row (the X-cursor's on the table's
header row). In a narrow window that text leaves out "(click to fix)" and gets a little smaller,
so switching a cursor on, placing its lines and dragging them never moves the plot. Afterwards
drag either line to move it; a click elsewhere in the plot starts a new pair. With both buttons
on, both pairs stay visible and clicks place the pair of the button pressed last. Click the
button again to remove its lines. While a cursor is on, dragging in the plot draws cursors
instead of moving the time axis; dragging on an axis still moves that axis. The values are on
the channel's axis, so they include its probe factor (volts at the probe tip).

**X-cursor** — the **X-cursor** button does the same on the time axis: two white vertical
lines (dark grey in the light theme), *T1* and *T2*, with an arrow between them near the top
showing **Δt = T2 − T1** and **1/Δt**, the frequency of one period between the lines (put the
lines on two successive rising edges to read a frequency, or on the edges of a pulse to read
its width). It can be on together with the Y-cursors; clicks place the cursor whose button
was switched on last, and switching it off hands the clicks back to the one before.

**Generator**
- **Start Generator / Stop Generator** button (green while it starts the generator, red while it stops it). Starting the generator while the scope is
  stopped also starts the scope, so you see the signal at once. **Stop Generator switches the
  generator off even when another field (Time span, generator frequency) does not parse; that
  field's error stays visible and the generator still stops.**
- **Waveform**: Sine, Square, Triangle, DC, Noise. **Frequency** 1 Hz … 2 MHz; the generator
  gets the value with all the digits typed (`10001` becomes 10.001 kHz).
- **Amplitude**: a slider from 0 V up to the generator's maximum (12 V peak on the HS3), in
  10 mV steps, with the value shown next to it. Arrow keys move it by 10 mV, Page Up / Page
  Down by 1 V; double-click the value to return to 1 V.
- **Offset**: a slider in 10 mV steps, with the value shown next to it.
  Arrow keys move it by 10 mV, Page Up / Page Down by 1 V; double-click the value to return to
  0 V. The offset is limited by the generator limit on the Amplifier tab: for the DC waveform
  the offset is the output level and is capped at ±limit; with a waveform amplitude + offset
  stays within the limit. With a waveform the HS3 outputs at most ±11.5 V of offset (±12 V
  for DC), and the output cannot swing beyond ±12 V: the signal clips beyond that.
- Changes apply **live** while the generator runs. A change of waveform stops the generator for
  a moment; its amplitude is ramped down and its offset brought to 0 V first (*Generator
  ramp-down*), so the switch makes no click or DC step. Start Generator, and the restart after
  a waveform change, begin at 0 V offset and ramp the offset (and the DC level) up to its
  setting over the ramp-down time; Stop Generator, Stop, Stop all, a tab change and closing
  ramp it back to 0 V. A change of the offset while the generator runs is applied at once (Page
  Up / Page Down: 1 V steps; a double-click on the value: straight to 0 V), as is everything
  with a ramp-down time of 0 s and the cap when the Amplifier tab lowers the generator limit. A
  change while the offset is still ramping, up or down, ends that ramp: Stop Generator ramps
  down from the level reached, a new offset is ramped to from there, and a level above a
  lowered limit drops to the limit at once. The same holds for a change that comes while the
  program is still setting up the oscilloscope for a start: the generator starts with the
  newest values, and after a Stop not at all. Only the ramp to 0 V of Stop Generator or of a
  waveform change is not cut short by a lowered limit: it ends within the ramp-down time. After
  every switch-off the program reads back whether the generator is really off. If it is not, it
  tries again and a red ⚠ under the generator settings says that the generator may still drive
  the amplifier: turn the volume down or switch the amplifier off, then unplug the HS3's USB
  cable.

**Measurements** (below the plot, per enabled channel): Vpp, Vrms (AC), mean (DC) and
frequency, plus an *OVER RANGE* warning.
- **Vrms (AC)** and **mean (DC)** are taken over **whole periods** (from the first to the last
  rising crossing, or falling crossing), so they don't depend on where the trace starts. When
  the trace holds no whole period between two such crossings (less than about 1.5 periods on
  screen) they are over the whole trace, shown grey with "*", and the frequency column says
  "* too few periods": choose a longer time span. A flat (DC) or noise trace uses the whole
  trace.
- **Frequency** is a least-squares fit over all rising and falling crossings of the mean level
  (hysteresis 20 % of the peak, so noise and ripple don't add crossings). It needs at least two
  whole periods; "–" when there is no clean periodic signal.

**Simulate** feeds the generator signal to CH1 and the same signal through a simulated 10 kHz
RC low-pass to CH2.

> With the generator output switched **off**, an open, T-connected line reads about +1.6 V on
> both inputs. That is the floating line, not a fault.

## 8. Bode plot tab

![Bode plot](screenshots/bode.png)

*Screenshot: stereo mode in Simulate (two simulated amplifier channels; CH1 on the left axes,
CH2 on the right), with the −3 dB points (▽), CH2's peak (△) and the response summary.*

### Settings
| Setting | Meaning |
|---|---|
| Mode | **Transfer: CH2 / CH1** — generator to CH1 and the DUT input, DUT output to CH2 (one result). **Stereo: CH1 and CH2 vs generator** — generator to both inputs of a stereo DUT, its outputs to CH1 and CH2 (two results, see *Wiring*) |
| Start / Stop frequency | Sweep range, 1 Hz … 2 MHz |
| Points / decade | Number of frequencies per decade |
| Spacing | **Round**: 1, 2, 3 … 9 × 10ⁿ (with 9 points/decade: 10, 20 … 90, 100, 200 …). **Even on log axis**: 10^(k/N), equal gaps on the plot — better for narrow resonances |
| Total points | Resulting number of measurement points (start and stop are always included) |
| Amplitude | Generator amplitude in V peak; lowering the Amplifier tab's generator limit during a sweep lowers the drive at once and measures the current point again at the new amplitude |
| Resolution | 12 bit is needed above a few hundred kHz; 14/16 bit give less noise at low frequencies. Above half the sample rate (16 bit: 97.7 kHz, 14 bit: 1.56 MHz) a stereo sweep cannot measure the phase and is refused at Start; a transfer sweep measures there through aliasing and ends with a ⚠ to use 12 bit. A frequency exactly on a multiple of half the sample rate at the selected resolution (16 bit: 97.65625 kHz) is refused at Start, because the sine fit would be singular: use 12 bit. A stereo sweep is also refused a frequency up to about 60 Hz (16 bit) or 950 Hz (14 bit) below it |
| Simulate | No hardware needed. Transfer mode: a 10 kHz RC low-pass. Stereo mode: two amplifier channels, CH1 8 Hz – 10 kHz, CH2 0.9× the gain, 10 Hz – 6 kHz with a +1.25 dB peak near the top. A calibration sweep (Measure calibration…) simulates the loop-back instead |

### How it measures
A **stepped sine**: for each frequency the generator plays a continuous sine, the program waits
for the DUT to settle (20 ms + 5 periods), then records CH1 and CH2 simultaneously (about 20
periods, 10 000 samples, or more periods at high frequencies). Each channel's input range is
adjusted automatically when it clips or is too large; where several captures are averaged (near
a hum frequency, or in stereo mode), a later capture that clips moves that channel up a range
and the point is measured again. A least-squares sine fit at the known frequency gives the
amplitude and phase of each channel; **H(f) = CH2 / CH1**. Harmonics and noise are largely
rejected. The phase is unwrapped, so it does not jump at ±180°; it is placed so that the point
nearest 1 kHz lies between −270° and +90° (an inverting amplifier always reads about −180°
there, the same in every sweep and in a loaded reference).

**Mains hum** (important for tube amplifiers): the fit also includes the mains harmonics of the
mains frequency set on the [Amplifier tab](#5-amplifier-tab) (50, 100 … 250 Hz, or 60 …
300 Hz), so hum next to the measuring frequency no longer disturbs the result (e.g. 1 % hum at
45 Hz: error 0.008 → 0.0001 dB). A point too close to a hum frequency to separate it (within
about 7 %) is averaged over 8 captures instead. Beside the hum frequency that reduces the hum
error about 2.5×. Exactly on it (50, 100, 150 Hz …) it does not: the generator and the mains
both run on, so the hum keeps the same phase in every capture and stays in the reading in full.
Hum of 1 % of the output then shifts the gain by up to 0.09 dB and the phase by up to 0.6°. If
a step shows at such a point, compare it with the points beside it, or choose a start frequency
that keeps the points off 50 and 100 Hz. (Crosstalk and Output impedance move such points by
themselves.) Hum in the measurement usually comes from a ground loop: see *Wiring*.

**Clipping**: if a channel still clips on its largest range (±80 V), the point is marked
with an orange **×** in the plots and a warning; it is not valid. Lower the amplitude or use a
1:10 probe.

**Stereo mode** compares each channel with an *ideal* sine of the set amplitude instead:
gain = channel amplitude / set amplitude. For the phase, every capture starts at the start of
a generator period (the HS3's *Generator new period* trigger), so the phase is measured against
the generator itself. Several captures are averaged where the trigger's jitter of up to one
sample matters: 4 from 20 kHz and 16 from 100 kHz, and more wherever a sample is a larger part
of a period (the count grows with (f / sample rate)², up to 64). At 12 bit that is about 20 at
250 kHz, 50 at 400 kHz and 64 from about 450 kHz; at 14 bit about 9 at 50 kHz, 34 at 100 kHz
and 64 from about 140 kHz; at 16 bit already 4 at 2 kHz, 22 at 5 kHz and 64 from about 9 kHz.
Magnitudes and circular phases are averaged separately, so trigger jitter reduces
the scatter without attenuating the gain (a complex average would bias it by sinc(πf/fs),
about 2 dB at 80 kHz/16 bit with 64 averages). Averaging magnitudes keeps the noise's own
contribution, though: a point near the noise floor (deep in a stop band) reads slightly high (a
signal as large as the noise by about 2 dB, one 10 dB above it by about 0.2 dB), and more
captures do not lower that floor. A timed-out capture (generator off, amplitude
0, or no trigger) is skipped and retried (up to 4 extra attempts); if too few valid captures remain
the point is marked "⚠ trigger timed out" in the readout and the status line, its gain and
phase are left out (NaN, `trigger_failed` in the CSV) and it is excluded from the summary and
plots.

### Reading the plots
- Gain in dB (top) and phase in degrees (bottom) on a log frequency axis labelled in Hz /
  kHz / MHz; the two plots zoom and pan together in frequency.
- **Stereo mode**: CH1 on the **left** axes and CH2 on the **right** axes of both plots, each
  axis numbered in its channel's colour, so the two channels can be scaled independently.
- Scroll or drag on an axis to zoom or move that trace only; inside a plot the mouse zooms and
  pans the frequency. **Fit axes** (below the plots) fits all axes to the data.
- Hover over a plot to read the nearest point. The *Last point* row under the plots, below that
  line, shows the latest point, including the input/output voltages, the ranges used and
  whether the calibration was applied; a point without a valid value (no signal at CH1, trigger
  timed out) reads "not valid" there. Its warnings come right after the frequency; in a window
  too narrow for the row its last values are cut off, marked …, and the tooltip has the whole
  row. The row follows *Apply to the results* as the plots do.
- **Cursors** (buttons at the right of the reference slots), used as on the
  [Oscilloscope](#7-oscilloscope-tab): **CH1 Y-cursor** and **CH2 Y-cursor** place two
  horizontal lines in the plot you click, the gain plot (levels and difference in dB, e.g. to
  find where a response is 3 dB down) or the phase plot (in °), on that channel's axis; each
  plot keeps its own pair. CH2's pair is on CH2's right-hand axis in *Gain and phase*, on the
  main axes in *Normalised*; its button is off without a CH2 trace (transfer mode, difference
  view). Another view takes the pairs away, since the axes then show something else. The
  **X-cursor** draws two white vertical lines through both plots (they share the frequency
  axis): f1, f2 and the ratio f2/f1, also in octaves. The values are read below the plots.
- **Save CSV…** saves `freq_hz, gain_db, phase_deg, vin_pk, vout_pk, fs, range_ch1, range_ch2,
  captures, clip_ch1, clip_ch2` (in this order), then in stereo mode `gain2_db, phase2_deg,
  vout2_pk` for CH2, then `mode` (transfer or stereo), `calibrated` (whether a point was
  corrected by the loop-back calibration), the calibration flags `cal_range_differs` and
  `cal_probe_differs`, `aliased` (lay above half the sample rate), `trigger_timeouts`, and
  `noise_only_ch1`, `noise_only_ch2` (captures in which the channel had nothing but noise).
  Columns that no point needs are left out; `cal_incomplete` (a calibration without a curve
  for a channel) and stereo `trigger_failed` (too few valid captures) appear where they
  apply. In stereo mode `gain_db, phase_deg, vout_pk` are CH1 (and `vin_pk` is the set
  amplitude). A transfer-mode point whose CH1 had no signal (`dead_ch1`) has empty cells in
  the CSV and is left out of the summary and the plots.

### Response and balance
The box under the sweep buttons summarises the sweep and chooses what the plots show.

| Control | Function |
|---|---|
| View | **Gain and phase**: as measured. **Normalised to the reference**: each channel's gain set to 0 dB at the reference frequency and both channels on one axis, so their shapes can be compared directly. **Difference CH1 − CH2** (stereo): the gain difference in dB with a green ±0.5 dB band, and the phase difference in degrees. Reference traces show in the *Gain and phase* view only |
| Reference | Reference frequency (default 1 kHz) for the normalised gain, the −1 / −3 dB points, peaking and polarity. Outside the sweep the nearest end is used |

Summary, per channel (transfer mode: for CH2 / CH1):
- **gain at the reference** and **polarity**: *inverted* when the phase there is beyond ±90°;
- **−3 dB and −1 dB points** at both ends, interpolated between the sweep points (log f); "< 10 Hz"
  or "> 100 kHz" means the gain did not fall that far inside the sweep. The −3 dB points are
  marked ▽ on the gain plot;
- **LF / HF peak**: the gain rising 0.25 dB or more above the reference below or above it (a
  small stability margin in a feedback amplifier), marked △. The value is the highest sweep
  point, so a narrow peak needs more points per decade.

And for a stereo sweep, **CH1 − CH2**: the difference at the reference, the largest gain and
phase difference in 20 Hz – 20 kHz, and whether the channels stay within ±0.5 dB. When the
channels have opposite polarity this is said, and the 180° is left out of the phase difference.
Clipped points are left out of the summary, and the cursor line says *clipped: not valid* at
one. A **dead channel** or a lead that is off is named when the sweep ends (*only noise at CH2: a
dead channel, or its lead is off?*) and in the Result box, and so is a signal that *came and went*
at some points. A channel with three or more clear points (above −40 dB, away from the mains lines)
is not called dead, also when most of the sweep lies in the noise, as behind a steep low-pass. In
stereo mode such a channel keeps its figures, but when it stays 40 dB or more below the other one
everywhere the page asks whether it is dead, with only crosstalk from the other one. If Mode is changed after a sweep, the curves, axis
labels, summary and Difference view follow the mode the result was measured in, with a note
that Mode now differs. The polarity in stereo mode is measured against the
generator; the loop-back calibration removes the small trigger delay. At 12 bit it matters only
above ~100 kHz; at 14 and 16 bit the capture may start up to one sample after the generator
period starts (on average half a sample: about 0.16 µs at 14 bit, 2.56 µs at 16 bit, about 9°
at 10 kHz at 16 bit), so there an uncalibrated phase can be several degrees off within the audio
band. Calibrate at the resolution you measure with.

### Loop-back calibration
A calibration is a sweep with the generator connected **straight to CH1 and CH2** (a BNC
T-piece, no device). It records everything that is not the device, and later sweeps in the same
mode are corrected by it (gain in dB and phase subtracted, interpolated over frequency):
- **Stereo mode**: the generator's own roll-off and the small delay between the generator and
  the trigger — the main error of this mode.
- **Transfer mode**: the small CH1/CH2 front-end mismatch (see *Accuracy*).

| Control | Function |
|---|---|
| Text | The stored calibration of the current mode: points, frequency range, amplitude, resolution, date. ⚠ notes appear when the amplitude, resolution or probe factors now differ from the calibration's, when points of the last sweep lay outside the calibrated frequencies, and when points were measured on other input ranges than the calibration (tube-amplifier outputs on the 20–80 V ranges against a calibration on ±2 V: up to about ±0.1 dB) |
| **Measure calibration…** | Asks you to connect the loop-back, then sweeps with the current settings and stores the result, unless it does not read like a loop-back (see below). If the Amplifier tab's generator limit lowers the amplitude during the sweep, the calibration is not stored and the status asks to calibrate again at the new amplitude |
| **Clear** | Deletes the calibration of this mode, or a saved calibration file of this mode that was ignored at start |
| **Apply to the results** | Correct the results with it (on by default). Switching it re-draws the last sweep, so you can compare corrected and raw |

A loop-back reads close to 0 dB (see *Accuracy*), so a calibration sweep that does not is **not
stored**, and the previous calibration stays. It is refused when the gain is more than 3 dB
from 0 dB at any point (transfer mode: CH2 / CH1; stereo mode: each channel against the set
amplitude, with 6 dB allowed above 1 MHz and, at 14/16 bit, above a quarter of the sample
rate). In transfer mode it is also refused when the phase is more than 30° from 0° at any point
up to 100 kHz. The status line names the point furthest out and the likely cause: a device
still in the loop (one with gain, or an inverting stage), a lead not connected, or a probe
factor on the Amplifier tab that does not match the cables (×10 set for a direct cable, ×1 for
a 1:10 probe). A saved calibration file that fails the same test (made by an older version), or
cannot be read, or holds a value that is no number, is not loaded at start. The status line and
the calibration text name the file. A new calibration of that mode replaces it, and **Clear**
deletes it.

Calibrate with the same frequencies, amplitude, resolution and probe factors you measure with.
The probe factors are stored with the calibration; a calibration made with other probes is not
applied (a sweep already shown keeps its correction when the probe factors change afterwards;
the label then says the next sweep will not be corrected), and the label says how many points
stay uncorrected. Points outside the calibrated range stay uncorrected and are drawn
**hollow**. Between the calibration's frequencies the gain is interpolated on the log frequency
axis; the phase is split into a delay (a straight line in f, which is what a delay is) and a
remainder, so a coarse calibration still corrects the phase at the top of the range exactly.
Each mode has its own calibration. Real calibrations are saved in
`Documents\HandyAudioAnalyzer\bode_calibration_stereo.csv` (and `…_transfer.csv`) and loaded
again at the next start; calibrations made in Simulate mode are kept only until you close the
program. When the file can't be written (a full disk, for example), the status line says so and
the old file stays as it was. When a calibration is stored, its sweep is shown corrected by
itself, so it is flat at 0 dB / 0° by construction; unticking **Apply to the results** shows
the loop-back as measured. A refused calibration sweep is shown as measured (later it is
treated like any other sweep). So read the status line, which says whether it was stored,
rather than taking a flat plot as confirmation. In Simulate the calibration sweep simulates the
loop-back (the generator straight to CH1 and CH2), not the simulated device, so later simulated
sweeps still show the device's response.

### Reference traces
Four slots above the plots let you compare measurements:

| Control | Function |
|---|---|
| Colour swatch | Click to choose the trace colour |
| Checkbox | Show / hide the trace (labelled with its name) |
| **Store** | Copy the current sweep into the slot (asks before overwriting) |
| **⋯** menu | **Load CSV…**, **Export CSV…**, **Clear** |

Reference traces are drawn dashed in their slot colour behind the live measurement; a stereo
reference also has a dotted CH2 trace on the right axes. A reference measured in the other
Mode (transfer against stereo) is hidden rather than drawn under the wrong labels; its tooltip
says so. Points whose input clipped (`clip_ch1`, `clip_ch2` in this program's files) are not
valid and leave a gap in the drawn reference; the tooltip of the slot says how many. The
Feedback loop tab does not use them either. *Load CSV* accepts this program's files (also
stereo ones) and those of other tools (UTF-8, a spreadsheet's *Unicode text*, or the Windows
code page): comma, semicolon, tab or space separated, also with a decimal comma
(`1000;-0,52;12,5`) and thousands separators (`1.000,5`, `1,000.5`, or grouped with a space,
`'` or `’` as in France and Switzerland; in a file with decimal commas `1.000` or `20.000` is
read as 1000 or 20000; a file counts as one when its numbers have a comma between digits and
none is written with a plain decimal point such as `-0.512`, so a tab- or semicolon-separated
file written with points, `20.000<tab>-0.512`, reads 20 Hz. In a file written with decimal
points, `1,000` or `20,000` (an English spreadsheet's `#,##0` format) is read as 1000 or 20000,
and so is a quoted frequency `"1,000"` in a comma-separated file. A gain or phase such as
`-1,250` is read as a thousands-grouped number only when the gain and phase columns themselves
use decimal points, so `20.5;-1,250` is -1.25 dB. Where every number has three decimals
(`1,000` with `26.123`), the frequencies decide: they only rise, or only fall. Where they do so
both ways (`1,000` to `50,000` alone), a gain of thousands of dB is the wrong way. All this is
decided only from the data rows and the columns that are read, so a line such as
`Datum;16.12.2026` or `Version;2.1`, or an extra time column, does not change it), with headers
such as `Frequency (Hz);Gain (dB);Phase (deg)` or `Magnitude (dB)`, or no header at all.
Frequencies in kHz, MHz or GHz are converted when the header of their column says so
(`Frequency (kHz)`, `freq_khz`, also in French, Spanish and other languages), a row of units
below the header (`kHz;dB;deg`) or, when no column name tells the unit, a header line starting
with `#`; otherwise they are read as Hz. A unit behind a figure (*Gain at 1 kHz*) or in a comment
about a range (*Frequency range (kHz): 0.02 - 20*) is not the column's unit. A column of
logarithms (`Frequency Log(Hz)`, as FRA4PicoScope writes) is converted, when its values can be
logarithms: a *Log Frequency* column with 20, 1000, 20000 is plain Hz. LTspice's own export with
`(-2.9e+01dB,8.8e+01°)` in one cell is read too; with several traces in the file the first one
counts, and a file with several runs of a `.step` is refused: export one run. In a file separated by
spaces, title lines above the header are skipped. Without a header, or with
column names it doesn't know (another language), the first three columns are frequency, gain,
phase; with a partly recognised header (e.g. `Frequency;Phase;Verstärkung`) the recognised
columns keep their meaning and only the missing ones are filled from the remaining columns: first
the phase and the gain from a column whose name or unit says so (°, deg, dB), then in their order. A
column in dB or volt (V, mVrms, Vpp …), one named only *Left*, *Right* or *CH2*, or a second
frequency column, is never taken for the phase: a file with two
levels (`Left (dBV)`, `Right (dBV)`) gives the first one, without a phase. A
`mode` column (stereo/transfer) is read, and any point with CH2 data makes the reference
stereo. Lines starting with `#` are skipped, also a quoted `#` row that runs over several lines
(Notes with a line break in a file from an older version). A file with only frequency and gain
gives a gain trace without phase. A phase that another program keeps within ±180° (or 0–360°)
is unwrapped as a sweep's is. *Export CSV* writes points without a valid gain (no signal at
CH1, trigger failed) as rows with empty cells, as *Save CSV* does, so the gap in the trace is
there again after loading; without them the points on both sides were joined by a line.

### Accuracy
A loop-back sweep (both channels on the generator, 2 V range) reads flat within
**0.12 dB and 0.4° from 10 Hz to 2 MHz**. The remaining curve — a ~0.09 dB step with a 0.3°
phase bump around 12 kHz — is a small CH1/CH2 front-end mismatch; swapping the cables does not
change it, so it is the instrument, not the cables. If you need better than that, measure a
loop-back sweep and use it as a reference (or subtract it).

**Stereo mode** without calibration includes the generator's own response, because nothing
measures it. Loop-back on the HS3 (1 V): within 0.07 dB and 0.7° up to 10 kHz (with a +5°
outlier at 100 Hz), but up to −1.4 dB and −30° at 2 MHz, the same in both channels (generator
roll-off and a fixed delay of a few tens of ns between generator and trigger). These figures are
for 12 bit. At 14 and 16 bit the sample rate is lower (at most 3.125 MSa/s and 195 kSa/s), and
this delay, up to one sample and half a sample on average, grows with it: at 16 bit about 1° at
1 kHz, 9° at 10 kHz and 18° at 20 kHz without calibration. A loop-back calibration at the same
resolution removes the mean delay.

**With the loop-back calibration** a new loop-back sweep reads within **0.01 dB and 0.4° up to
100 kHz**, 0.03 dB / ±1–3° from 500 kHz to 1 MHz and −0.17 dB / −2.6° at 2 MHz. What remains
above 100 kHz is trigger jitter, which varies from sweep to sweep and cannot be calibrated away.

## 9. Feedback loop tab

![Feedback loop tab](screenshots/feedback_loop.png)

The **loop gain T(f)** of the amplifier's global feedback loop, measured directly, and its
**stability margins**: the phase margin (PM) and gain margin (GM) at high and at low
frequencies, the sensitivity peak Ms, the amount of feedback and its **polarity**. It is the one
direct stability measurement in H2A; a square wave or a closed-loop Bode plot only hint at it.
From the measured T the tab also **predicts** what a new lead capacitor Cfb, a new Rfb, a
changed plate step network or another load would do, before anything is soldered, and can
**suggest a value for Cfb**.

Closed loop = A / (1 + T). With negative feedback T is real and positive at mid-band; the loop
oscillates when T reaches −1 (|T| = 1 with a phase of ±180°).

### Wiring: the loop opened at the Rfb end

Only for amplifiers with an **output transformer** (the secondary sits at 0 V DC, so opening the
loop does not move the operating point). Do **not** use it on an OTL or any DC-coupled global
loop.

```
 V1 cathode ──┬──[Rfb || Cfb]──┬── X ◄── HS3 generator (offset 0 V)
              │                ├──────► CH1  Vx
             [Rk]        [R_keep 47 Ω]
              │                │
             gnd              gnd
 secondary tap (Rfb lifted) ──┬──────────► CH2  Vy
           [dummy load (|| C under test), or open]
 secondary common ────────────┴── gnd = HS3 ground
 amplifier input: shorted, or its normal source impedance
```

In words: with the amplifier **off** and the capacitors discharged, unsolder the end of the
feedback resistor Rfb (with Cfb, if fitted) that goes to the output transformer's secondary.
Call that free end **X**. Fit a 47 Ω resistor (**R_keep**) from X to ground: it holds X at
ground when the generator is off or unplugged, so the cathode sees the same DC and the same
load as with the loop closed. Connect the generator to X (its shell on the amplifier ground),
**CH1** to X and **CH2** to the secondary tap Rfb came from; both 1:1 and DC coupled. Keep the
dummy load on the secondary, and short the amplifier input. Then switch the amplifier on and let
it warm up.

T = −CH2/CH1 = −Vy/Vx: the generator drives the feedback network, the amplifier amplifies what
arrives at the cathode, and CH2 sees what would have been fed back. With the loop open a
reversed-polarity loop cannot oscillate, so this wiring is also the safe way to check the
polarity after an output transformer has been replaced.

**After the test** reconnect Rfb (swapped at the secondary, or at the transformer primary, if
the polarity was *positive*), and confirm with the Square wave and the Oscillation check
(Square & stability tab).

### Wirings that keep the loop closed

The **Wiring** selector above the sketch offers two more wirings. Both leave the loop closed, so
the amplifier works at its normal operating point, Rfb loads the secondary as in use (no
loading correction is needed) and the result is the true loop gain. Both need an amplifier
that is **stable with the loop closed**: an oscillating amplifier stops the run at the idle
check (measure it with the loop opened instead, which shows why). The sketch, the wiring text
and the *Wiring checked* list follow the choice; the run is levelled on the injected level,
so the output stays near the Vy target as before.

**Series injection (transformer)**, after Middlebrook:

```
 V1 cathode ──┬──[Rfb || Cfb]──┬── X ──────────────► CH1  Vx
             [Rk]              │
             gnd          )|(  transformer secondary (in series)
 HS3 generator ──► primary )|(
                           │
 secondary tap ────────────┴── Y ─────────────────► CH2  Vy
           [dummy load]
 secondary common ── gnd = HS3 ground
```

Lift Rfb's secondary end (with Cfb) as above, but instead of driving it put the **secondary of
a small 1:1 audio or line transformer** in series between it (X) and the secondary tap it came
from (Y); the generator drives the transformer's primary (the other primary end on ground).
CH1 on X, CH2 on Y. The injected voltage is Vx − Vy, and **T = −Vy/Vx**, as with the opened
loop. The transformer must be flat over the sweep (a line transformer covers about 20 Hz to
100 kHz; outside its range the signal falls and the points get noisier, T itself stays
right). Exact in Simulate to 0.05 dB and 0.5° wherever |T| is above −15 dB; further down,
towards the output transformer's resonance, the rising source impedance at the secondary
against Rfb's input shows (0.13 dB at −19 dB).

**Divider foot (no transformer)**:

```
 V1 cathode ──┬──[Rfb || Cfb]──┬── secondary tap ──► CH2  Vy
             [Rk]           [dummy load]
              │                │
              F (foot, lifted) gnd
              ├──◄── HS3 generator
              ├──────► CH1  Vf
          [R_keep 47 Ω]
             gnd
```

Lift the end of Rk away from V1's cathode (the **foot**, F) from ground and fit R_keep 47 Ω from
F to ground: it carries the cathode current (a 2 mA cathode moves by 0.1 V). The generator
drives F, CH1 measures it, CH2 the secondary tap; Rfb stays where it is. On a split cathode
resistor inject at the junction above the bypassed part. The cathode sums the foot through Zk
and the secondary through Zfb, whatever the valve does, so H = Vy/Vf = −(Zfb/Zk)·T/(1 + T)
exactly, and the tab computes **X = −H·Zk/Zfb, T = X/(1 − X)**. Rk (the resistance from the
cathode to F), Rfb and Cfb now must therefore be the **values fitted** (measure them): an error
e in Rk/Rfb moves T by about |1 + T|·e, 0.1 dB near the crossover for 1 %, where the margins are
read, but 0.9 dB at |T| = 20 dB, and where |T| is large a percent or two can turn the phase of T
at 1 kHz past ±90°. So the Result gives the feedback amount with its range for ±2 % in Rk/Rfb.
When ±2 % could turn the phase at 1 kHz past ±90°, or it already reads past it, the polarity is
*cannot be told reliably*. With the loop closed and the amplifier running stable, this points to
Rk, Rfb or Cfb not as entered, never to swapped leads: check the values, or measure with the
loop opened at the Rfb end. Each point keeps its H, so correcting Rk, Rfb or Cfb after the run
recomputes the sweep, also for Save CSV, Store and Zs from. The output is Zfb/Zk times the foot level (about 21 times in
Simulate), so the foot is driven at a few millivolts. Live trim is not offered with this wiring
(T could not follow a trimmer).

### Settings

| Setting | Meaning |
|---|---|
| Wiring | *Loop opened at the Rfb end* (above), *Series injection (transformer)* or *Divider foot (no transformer)* (both keep the loop closed) |
| Wiring checked | Tick after going through its list (tooltip, one per wiring). Needed for a run on the HS3, not in Simulate; not saved with the settings |
| Mode | *Full sweep*, or *Live trim* (see below) |
| Start / Stop frequency | Default 1 Hz – 2 MHz. The low-frequency crossover of a valve amplifier can lie near or below 1 Hz: start low |
| Points / decade | Default 12, log spaced; the crossings are refined afterwards |
| Vy target | Output level the injection is set for at every point, default 0.3 V rms (11 mW into 8 Ω): small signal |
| Vy max | The run stops when the output exceeds this, or Max. output power into the load (Amplifier tab), whichever is lower. Must be at least twice the target |
| Vx max (Injection max, Vf max) | Highest injected level, default 1 V pk (where \|T\| is small): at X, across the transformer's secondary, or at the foot. The generator stays within the Amplifier tab's generator limit |
| Load (run), C across load | The dummy load during the run (0 = open: Vy target at most 0.5 V rms) and a capacitor across it. Recorded with the sweep for the load what-if |
| Feedback network: Rk, Rfb, Cfb now | V1's unbypassed cathode resistor, the feedback resistor and the lead capacitor now fitted. Used by the what-if, the loading correction and Simulate |
| Correct for the opened loop, Zs | With Rfb lifted it no longer loads the secondary, so T reads high by 1 + Zs∥ZL / (Zfb + Zk) (well under 0.1 dB in most amplifiers). The correction needs Zs: from two runs or the output transformer model (What-if → Zs from), or typed |

### How it measures

1. **Idle check**, generator off: CH2 is searched for an oscillation (20 kHz – 5 MHz, as the
   Oscillation check). An amplifier that oscillates on its own with the loop open has an
   unstable local loop: the run stops and says so.
2. **1 kHz at 5 mV pk** at X. A sweep wholly below or above 1 kHz starts at its end nearest
   1 kHz, and with a low Vy target the first point aims at no more than half the target. No
   signal at CH1 (generator or CH1 not on X), almost none at CH2 (|T| below −26 dB at 1 kHz:
   CH2 on the wrong node, amplifier off, X not feeding the cathode), or a clipped or distorted
   output stop the run with the reason (not after the program itself raised the first point's
   level: then it is measured again lower, as the other points). Nothing vouches for the first
   reading, so it is checked before any level is set from it: measured again at half the level
   and once more at its own, it must follow, as an output does and hum on a loose CH2 lead does
   not (twice where noise or hum is over 10 % of it; the point is then measured once more at
   the Vy target, so that little of it stays in T(1 kHz), which the feedback amount is read
   from). A first point on a mains harmonic (50, 100 … 300 Hz) cannot be checked so; the first
   point off them is, at the first point's level. Hum or noise that keeps its volts at the
   lower level is not distortion and does not stop the run here either (see step 3). A first
   point within a factor of 10 of 1 kHz (100 Hz … 10 kHz, e.g. the top of a sweep that ends at
   500 Hz) is mid-band: it is checked as at 1 kHz. A sweep that starts farther away may start
   where |T| is already small, so there only a signal at CH2 is needed, and an output below the
   target is measured once more, higher, as at the other points. Above 10 kHz, with the loop
   opened, a first point with no signal at CH2 is first measured once more at the level that
   would give twice the target (twice 0.3 V rms with a lower target, never more than Vy max) if
   |T| were 40, the most an amplifier plausibly has there (the output is not watched: CH2's
   lead may be off). Series injection and the divider foot are never measured again blind, at
   any Vy target: their first point already shows a small |T|, and the closed loop may peak
   there far more (a C across the load, or almost no phase margin). Their first point is first
   looked at with 1/16 of its level, and its level is then set from the gain seen there (at
   CH2; with series injection and CH2 without a signal, or with less than CH1 allows, at CH1,
   which carries the output too), never higher than before. If CH2 still sees nothing, the run
   stops, saying that either CH2's lead is off or
   |T| may be too small there, and then to start the sweep nearer 1 kHz. Below 100 Hz no signal
   at CH2 is a lead off or the wiring: the run stops with the wiring checks only. An output
   only above twice the target is measured again lower, as at the other points.
3. **Up to the stop frequency, then down to the start frequency.** At each point the injected
   level is Vx = Vy target / |T| of the neighbouring point (2 mV … Vx max), so the output stays
   near the target where T is large and the signal stays well above the noise where it is
   small. Beside a narrow dip of |T| the level is set from |T| before the dip, as a resonance
   often follows it. An output more than twice the target, clipped, or with a sine-fit residual
   over 10 % is measured again at a lower level; three times at one point stop the run. A
   residual that falls with the level is distortion: the first clean reading is kept, below the
   target, and the status line (also of a live trim) counts such points (a lower Vy target
   avoids it). One that keeps its volts is not: noise is accepted and the point measured at its
   own level (from 10 mV rms and 10 % of the Vy target up the status line says how much), while
   an oscillation, hum from 10 % of the target up or noise as large as the target stops the run
   (see Limits). A slow wander of the output below 20 Hz (the mains voltage moves) mostly does
   not count as a residual (see Limits). An output above Vy max, with whatever else is on it
   but hum and a slow wander, stops the run at once. Resolution: 16 bit up to 60 kHz, 14 bit up
   to 1 MHz, 12 bit above; below 20 Hz the amplifier settles for 10 periods.
4. **Refinement**: three extra points in every interval that holds a crossover (|T| = 1) or a
   ±180° phase crossing, in two passes, so fc and f180 are found to a fraction of a percent.
   Where a lost point left a wide gap (5 points per decade or fewer), points are measured there
   as well. Points are added only where such a crossing was seen: a resonance narrower than the
   grid (a peak or dip between two points) can be missed, so use 24 points per decade when the
   plot shows a sharp corner or the transformer is known to ring. The levels of the added
   points follow the sweep's rules below: no higher than the valid points off the mains
   harmonics give, and halved for each point without CH2 just before.

The generator stays on between points and ramps down at the end, on Stop and on Stop all (F12).
A lowered generator limit or Max. output power on the Amplifier tab takes effect at once, also
mid-point. If Max. output power drops below twice the Vy target, the run stops and says so.
Points without a valid T (no signal at CH1 or CH2) are left out and counted in the status line.
A point without signal at CH2 is never measured again higher, because its output is not
watched. Three such points in a row stop the run, as three without CH1 do, where CH2 should
clearly have seen a signal (the output expected from the last valid T at least 10 times CH2's
floor): a CH2 lead that comes off mid-run stops it after three points at the level of the last
valid point. At a band end driven at Vx max, where |T| is so small that only an output near
CH2's floor is expected (an output transformer rolling off steeply towards 2 MHz; |T| is taken
to go on falling at the slope of the last two valid points, so a few points per decade are
enough), such points are left out and the run goes on. A point that averages several captures
(near a mains harmonic) is checked capture by capture. If its last capture has no signal at
CH2 it counts as a point without signal: a lead that comes off during it does not change the
generator level of the next points, which never moves more than a factor of 2 from one point to
the next. If an earlier capture has none, or the captures' CH2 amplitudes differ by more than
2:1 while the last one has a signal (a lead that came back during it), the point is measured
once more at the same level before it is used, and its largest capture counts for the Vy max
limit. On a mains harmonic itself (within half a bin, e.g. exactly 50 Hz or 100 Hz) the hum is
part of each capture's reading and makes the captures differ, so there only a capture without
signal counts as a lead coming and going. A floating lead picks up hum, which can read as a
signal, also beside a mains harmonic, as the mains is never exactly 50 or 60 Hz. So the first
reading off the mains harmonics, any reading below half of what the last valid T expects, and
one right after a point without CH2 are measured again at half the level and then once more at
the point's own level (raised at most 1.5 ×, or to where the last valid T expects the target).
All the readings must follow the level, as an output does and hum does not; otherwise the point
counts as no signal at CH2. On a mains harmonic an output about as large as the hum there
mostly passes; a smaller one may be left out. A point on a mains harmonic never raises another
point's level. After a point where CH2 should have seen a signal and did not, each such point
in a row halves the next point's level (in the refinement and a live trim too), as |T| may rise
towards a resonance while the output is not watched. Leaving the tab does not stop a full
sweep; it stops a live trim.

### Reading the results

- **Bode plot of T**: |T| in dB (with |S| = 1/|1+T| dotted) and ∠T, with ±180° lines. Circles
  mark the crossovers fc (|T| = 1), triangles the phase crossings f180, labelled with PM and
  GM, on both sides.
- **Second plot** (selector above it): *Nyquist*, compressed (radius log₂(1 + |T|), so the unit
  circle and −1 stay where they are and the large mid-band T fits on screen), with the −1 point,
  the circle of radius 1/Ms around it and |T| rings; *Nichols* (∠T against |T| dB) with the
  critical points and the closed-loop contours 0, +1, +3, +6 dB; *Closed-loop change* and
  *Square wave* for the what-if.
- **Result**: the verdict (good: PM ≥ 45° and GM ≥ 10 dB; marginal: PM 30–45° or GM 6–10 dB;
  poor otherwise) with its reasons in plain words; the feedback amount 20·log|1 + T(1 kHz)| and
  the polarity; fc, PM, f180, GM and Ms per side; Ms and Mt overall and whether the loop is
  stable by the Nyquist criterion. Warnings: a wide part of the sweep without valid points
  where |T| may pass 1 (that side then reads *unknown*, without a margin or Ms there, there is
  no overall Ms and Mt, *stable* reads *cannot be told* unless the points outside it show an
  unstable loop, and the curves are broken at it; a part where |T| is clearly above or below
  1 on both sides does not count), a margin that may lie outside the sweep (|T| still above
  −10 dB at a sweep end), conditional stability (a ±180° crossing while |T| > 1: a gain drop,
  in overload or warm-up, makes it oscillate), a phase step too large to unwrap.
- **Positive feedback** (the phase at 1 kHz beyond ±90°): the verdict is *poor* and the result
  says to swap the feedback leads; the margins after the swap are listed. The polarity needs a
  sweep that starts well below the HF crossover (10 kHz or lower); one that starts near it
  reads *unknown*. Not with the divider foot: there the polarity reads *cannot be told
  reliably* instead (see Divider foot).
- **Ref 1 / Ref 2**: *Store* keeps a sweep (with its load) dashed on all plots for comparison,
  e.g. before and after a change, or at 8 Ω and with a capacitor across the load. *⋯* exports
  it as CSV or loads one (also an LTspice loop gain exported as frequency, dB, degrees).
- **Save CSV…**: the sweep (f, |T| dB, ∠T, Vx, Vy, generator level, resolution, ranges, flags,
  the load); **Save results…**: the margins, verdict, reasons and warnings, the what-if and the
  Suggest Cfb table (with the divider foot also the feedback range). The header rows (load,
  wiring, *Simulated*) are those of the sweep shown. T from the Bode tab is marked with its
  source and has no load or wiring rows. A new sweep, or T from refs, clears the Suggest Cfb
  table, and a Predict that cannot be made removes the earlier prediction. Both are also
  cleared when what they were computed from changes: Rk, Rfb or Cfb entered anew (with the
  divider foot this recomputes T; also a Cfb turned during a Simulate live trim, when the trim
  ends), the loading correction switched on or off, or its Zs (Zs from, the typed Zs, a
  reference or the model used for it). A what-if without a load change takes no Zs, so with
  the correction off a change of Zs keeps it. The note says which of these changed. Click
  Predict or Suggest Cfb again.

### Live trim

After a full sweep, set Mode to *Live trim* and Start: 12 of the sweep's frequencies from
fc_HF/3 to 3·f180_HF, one of them just above f180, are measured again and again until Stop
(2–3 s per pass on the HS3). When f180 or fc moves, and where the sweep itself had lost points,
a few more are measured there (up to five, and two at each further place, at most two, where |T|
passes 1), so a pass can take a second or two longer. Their level comes
from the sweep's own points, so a resonance between the 12 points does not raise the output, also
after points were lost there. They
count for the stop after three points in a row without a signal at CH2: a lead that comes off near
f180 can end the trim. What the trimmer changed at those points is applied to the whole
sweep, so resonances between them keep their shape: with nothing changed the figures are those
of the sweep, also with *Correct for the opened loop* on. Give it two or three passes after each
change. Once f180 has moved by more than a little the line says *f180 has moved: finish with a
full sweep*: with a large Cfb and a sharp resonance the gain margin can still read a few dB too
high, and now and then a loop that would oscillate reads as stable. When the full sweep ended
below f180 the line says *the full sweep has no f180 to compare with*, and when it had lost points
of its own, that f180 is not compared. *The phase changes too much between two points where |T| is
near 1* means that PM is uncertain in this pass: wait for the next one, or finish with a full
sweep. *Save results…* writes
these remarks and the trim's f180 too. Start brings the Result page to the front. A gap in the sweep stays a
gap (margins “–”) until points in it are measured. Above the end of the full
sweep, where |T| is not known, the level stays that of its last point, and a new point there is
first measured at about a third of it. Large PM, GM and
*Ms (HF)* figures, with their change against the full sweep, follow a trimmer across Rfb or a
new Cfb; Ms is that of the high end alone, as only it is measured again. Points without a valid
T are named in orange (*points lost: no valid T a to b*) where two or more neighbours are lost; a
margin whose f180 or fc lies there, in this pass or in the full sweep, shows "–".
Only for parts at low voltage (Rfb and Cfb sit at the secondary's level); switch off before
soldering. Live trim needs a full sweep of the same kind (both in Simulate, or both on the
HS3). A pass without a single valid point (no signal at CH1 or CH2) stops it.

### What-if (computed only)

Enter the new values and click **Predict**; the predicted T′ is drawn dashed in every plot and
the What-if tab lists the margins before and after. Nothing is driven: verify by measurement
after soldering.

- **Rfb new, Cfb new**: T′ = T·β′/β with β = Zk/(Zk + Zfb). When Rk, Rfb or Cfb now was changed
  after the sweep (a Cfb soldered in since), T is first converted to the values entered now,
  and the note and the results file say so. Exact apart from the change of the forward gain,
  since Cfb also loads V1's cathode: usually a few tenths of a degree, up to a few degrees with
  a large Cfb, on the pessimistic side.
- **Step network** (the lag-lead Rs + Cs on V1's plate): Node R (≈ R_L ∥ r_p ∥ R_g; with a
  cathode resistor that is not bypassed, as where the feedback goes to it, r_p becomes r_p +
  (µ+1)·(Rk∥Rfb)) and Node C (the next stage's Miller capacitance), Rs/Cs now and new (Cs new 0
  removes it).
- **Load to**: a resistor, R ∥ C, C alone, open, R with a Zobel, the typical speaker model or a
  speaker impedance file (as the Output impedance tab reads). It needs **Zs**, the secondary's
  open-loop source impedance, from **two runs at different loads** (Zs from: this sweep and a
  stored reference, or the two references): for example a sweep at 8 Ω stored in Ref 1 and a
  sweep with the load open (small signal). Then T(ZL) = T_open·ZL/(ZL + Zs) for any load. Both
  runs must use the same tap and level, with the feedback taken from the loaded node, and the
  same Start and Stop. A run made with another Rk, Rfb or Cfb is converted to the values
  entered now, and the note says so. The loads must really differ: 8 Ω and 8 Ω ∥ 1 µF are the
  same load at low frequencies, so there Zs is not known either (one run open and one at 8 Ω
  gives it everywhere). They can also read the same in a narrow band, where the capacitor
  resonates with the leakage: a margin that may lie in such a gap is *unknown* as well, and so
  is the verdict; a gap where |T| is far from 1 changes nothing. Where one of the runs has no
  points, or lost several in a row, Zs is not known, and nothing is predicted there; a single
  lost point is drawn across. A gap in the sweep itself is judged in the same way, here, after
  a swap of the leads and in Suggest Cfb. The What-if tab then says from where to where it
  predicts, and no margin is given that may lie outside that range (*unknown* when |T| has not
  fallen to −10 dB where Zs ends). Both runs, and with Ref 1 + Ref 2 the sweep shown, must be
  of the same kind (all in Simulate or all on the HS3): a mix is refused, and the note says
  which was measured where. Or, with one run, **Zs from: Output transformer model**: Zs
  computed from the [transformer model](#output-transformer-model) of the Bias & balance tab
  and its Source (ra-a), the tubes' plate resistance: Zs = Rw + jωLl + (jωLm ∥ Rc ∥ 1/jωC ∥
  ra-a/n²). The model must be of the tap the feedback is taken from. It is as good as ra-a: the
  tubes' plate resistance changes with the operating point, and the model's Lp is at a low flux
  (it matters only at the low end), so two runs are the more exact way where the load can be
  changed. Above the top of the model's own sweep (200 kHz by default) Zs is an estimate, since
  a real transformer has more resonances there: the note says so when an HF margin lies there.
  The model's warnings (a poor fit, CH2 set above 1×) are repeated in the note. When the
  Feedback loop tab is shown again it uses the model as it is then. A model measured in
  Simulate is not used for a sweep on the HS3, nor the reverse.
- **Closed-loop change**: A′/A = (A′/A of the forward path)·(1 + T)/(1 + T′), and, when the Bode
  tab holds a sweep, that sweep and its prediction (normalised to 1 kHz).
- **Square wave**: the last square wave of the Square & stability tab with every harmonic
  multiplied by the closed-loop change; without one, the closed loop alone ("loop only",
  1 kHz). Overshoot and ringing before and after are listed. It is *not predicted* where T is
  not known over the band it needs: the sweep has to start at the square wave's frequency or
  below, and |T| has to fall to −10 dB at its top.
- A warning appears when a change lifts |T| at the transformer resonance and costs gain margin.
  With a speaker file, margins beyond the file's last frequency are marked as an estimate. A
  loop with the feedback leads the wrong way round is not predicted, and Suggest Cfb proposes
  nothing for it: swap the leads and sweep again. A new sweep or *T from refs* clears the old
  prediction.

### Suggest Cfb

Searches E12 values from none to 1 nF. With Zs (two runs or the transformer model) every value is checked at the nominal
load, the nominal load with 0.1, 0.22, 0.47, 1 and 2.2 µF across it, open, and 0.47 µF alone;
without Zs only at the measured load. The table lists the worst case per value (PM_HF, GM_HF,
the high-frequency Ms, stable at every load); the tooltip of a row has each load. The proposal is
the value with the lowest worst-case Ms that keeps PM_HF ≥ 45° at the nominal load, stable ones
first; *Use* puts it into the what-if. A value whose crossover may lie where Zs or T is not
known (two runs with another Start or Stop, a gap in the sweep) shows *not known* and is not
proposed. The same holds when |T| has not fallen to −10 dB at the sweep's top at every load:
what a large Cfb does above it is not seen, so sweep further up (2 MHz). *HF yes* means stable
at the high end, with the low end not known; when those that can be judged are all unstable at
some load, nothing is proposed, since a better one may be among the others. Larger values can
lift |T| at the transformer resonance: a row then warns that the gain margin drops.

### From the Bode tab

- **Margin bounds**: from the Bode tab's current closed-loop sweep (CH1 at V1's grid), the peak
  Mt over the 1 kHz value gives lower bounds PM ≥ 2·asin(1/(2Mt)) and GM ≥ 20·log(1 + 1/Mt).
  They hold only when the sweep shows the peaks: a warning says so when the response has not
  fallen by 6 dB at an end of the sweep (go to 200 kHz and more). Often far below the true
  margins; with a lead Cfb the response is first divided by 1/β(f) (enter Rk, Rfb, Cfb).
- **T from refs**: T = H_open/H_closed − 1 from an open-loop sweep (the Rfb end grounded, the
  amplitude lowered by the feedback factor) and a closed-loop sweep of the same path, shown as
  the sweep here. Good near the crossover, poor where |T| ≪ 1. Points without a value in either
  sweep stay gaps here.

### Limits

- Small signal and linear: valve gm and transformer inductance change with level; repeat at a
  second level (e.g. 3 V rms) for a fuller picture.
- HS3 transfer mode is flat within about 0.12 dB / 0.4° from 10 Hz to 2 MHz (section on
  Accuracy of the Bode tab): PM to about ±0.5°, GM to about ±0.15 dB, plus noise. Below 10 Hz
  the accuracy is not characterised, and below 1 Hz nothing is measured: a low-frequency
  crossover below 1 Hz shows as a coverage warning.
- With the loop open the output hum is 20–30 dB higher than usual; the hum terms of the fit
  handle it. For the distortion check (a sine-fit residual over 10 %) the fit takes every mains
  harmonic up to the 6th (300 Hz, or 360 Hz at 60 Hz), however far from or near to the measured
  frequency, so hum is not read as distortion. The exception is a mains harmonic from the 3rd
  up that falls on the measured frequency's 2nd or 3rd harmonic (at 100 Hz: 200 and 300 Hz, the
  rectifier ripple's own harmonics; at 50 Hz: 150 Hz): that is where clipping shows. When only
  those make the residual too large, the point is measured again at half the level: a
  distortion's harmonics fall with the level, hum does not. Hum is then fitted there as well
  and the point is measured again at its first level; a residual that fell is distortion (at
  the first point the run stops), unless it is a slow wander or sits at mains harmonics that
  are none of the measured frequency's. The mains fundamental and 2nd harmonic (50 and 100 Hz)
  are always taken as hum, so within about 0.5 % of 25 and 50 Hz an output clipped on one side
  only can read too little distortion. A residual that does not fall when the level is lowered
  three times (to an eighth) is reported as hum at CH2 (reduce it, or raise the Vy target) when
  it is made of mains harmonics (up to 3 kHz, at the mains frequency found in the capture
  itself, up to 0.5 % off nominal) and was no larger than the output.
- An oscillation that starts during a sweep or a live trim stops the run at any Vy target, with
  the question whether the amplifier clips or oscillates: a line of 5 mV rms at CH2's input
  that does not fall with the level, or 10 mV rms where it is less than 10 % of the output. A
  line that the idle check found with the generator off and let pass (RF pickup) counts only
  from 1.4 × that level up. At points below about 40 Hz, where a capture holds only a few mains
  periods, one steady tone that is clear of every mains harmonic is told from hum by its
  frequency. An oscillation within a few Hz of a mains harmonic, or below about 300 Hz, is
  still called hum there: if the amplifier hums little, run the Oscillation check (Square &
  stability tab). One below about 10 mV rms on a harmonic of the measured frequency is taken
  for distortion. Lines at the measured frequency ± the mains and ± twice the mains are supply
  ripple on the amplifier's gain and are not counted.
- Noise spread over the band moves T by up to about 0.1 dB when it is a third of the Vy target,
  and stops a run only when it is as large as the target. An oscillation whose frequency swings
  by tens of kHz can look like noise: from 10 mV rms and 10 % of the target up the status line
  then names the Oscillation check. Noise that falls off below the measured frequency can look
  like an oscillation at points above about 60 kHz.
- Buzz that falls exactly on the first point (1 kHz is the 20th harmonic of 50 Hz) and is more
  than about a quarter of its output can end the run with *does not follow the level* or *No
  signal of the generator found at CH2*, as hum on a loose CH2 lead does: check the lead, then
  reduce the buzz or raise the Vy target. That is most likely with little loop gain (|T| at
  1 kHz below about 9 dB), where the first output is only a few millivolts. Buzz of less than a
  tenth of that output is not noticed there and stays in T(1 kHz): with the divider foot, which
  enlarges errors where |T| is large, it can move the feedback amount by about 1 dB.
- A wander of the output below 20 Hz is named in the status line (mains voltage, or
  motorboating: see the Motorboating check, Square & stability tab) where it is more than 10 %
  of the output at a point and that point's record shows 10 mV rms of it; a live trim says so
  after each pass in which it is. Below about 1 Hz it can go unnamed. In a run with no point
  below about 160 Hz the records are too short to show it as such: the line then reads *… at
  CH2 besides the test signal, slower than these short records show*. That can also be an
  oscillation that looks slow there, so run the Oscillation check as well. A live trim wholly
  above 60 kHz does not see a slow wander at all. A wander of more than about a fifth of the Vy
  target can stop the run at points up to 10 Hz, where part of it falls on the measured
  frequency: reduce it, raise the target or start the sweep higher. From about 0.1-0.2 V rms at
  8-15 Hz it can also stop the run at its first point (1 kHz, where the output is small): the
  message then speaks of a small loop gain or of a residual, so run the Motorboating check.
- A CH2 lead that is off the secondary but lies along the wire of the generator or the output
  picks up their signal through a few tenths of a pF. This follows the generator as an output
  does, so the run may go on with a wrong T and an output above the target, also above Vy
  max. Keep the CH2 lead away from those wires and clip it on firmly.
- On a mains harmonic itself, hum about as large as the output puts T off by several dB, as it
  depends on their phase: a crossover right there can be wrong (raise the Vy target).
- With CH2's lead off in a closed loop with almost no phase margin, |T/(1 + T)| can rise more
  than tenfold from one point to the next; the output then goes above the target at the first
  point not watched (in Simulate up to 10 ×, rarely).
- With the divider foot and CH2's lead off, a first point placed at the peaking of a closed
  loop with almost no phase margin is driven before anything can see its output: in Simulate
  (30 dB of feedback, a sweep starting at 231 kHz, the default 0.3 V rms target) it reaches
  5.2 V pk, about twice the default Vy max, and the run then stops at that point. Start closed-loop
  sweeps at 1 kHz (the default), or use series injection, whose CH1 shows the output.
- A Zobel on the primary, or any change inside the forward path, must be measured, not
  predicted. A 16 Ω feedback tap with the load on the 8 Ω tap is a two-port: the load
  prediction does not hold.
- The relay step of the HS3 generator lands on R_keep; it has not been measured — use a dummy
  load, not a speaker.
- Simulate uses a model valve amplifier (loop_gain.LoopModel: about 20 dB of feedback, an OPT
  resonance near 600 kHz, three low-frequency poles) with the Rk, Rfb, Cfb, step network and
  load set on the tab; its numbers illustrate the method and predict no real amplifier.

## 10. Square & stability tab

![Square & stability tab](screenshots/square_stability.png)

*Screenshot: 1 kHz square wave in Simulate. CH2 is a simulated amplifier with a lightly damped
HF resonance, as with a capacitive load. Ref 1 (dashed) holds the same at half the level; the
CH2 Y-cursor measures the overshoot (+49.7 %) and the X-cursor one ringing period (1/Δt
44.1 kHz, as in the Result box).*

Three checks of how stable an amplifier is. Wiring as for the gain test: generator to both inputs
(T-piece), each output on its load to CH1 / CH2. The inputs are DC coupled: AC coupling (−3 dB at
1.5 Hz) would tilt a 40 Hz square wave by itself.

| Mode | What it does |
|---|---|
| **Square wave** | The generator's square wave (edges under 0.1 µs) at 40 Hz … 10 kHz. Rise and fall time, overshoot, ringing and its damping, and the tilt of the flat tops |
| **Oscillation check** | 10 MSa/s captures with the input idle (generator at 0 V) and with a sine at the output level: lines from 20 kHz to 5 MHz that are not harmonics of the tone |
| **Overload recovery** | A tone burst that drives the amplifier into clipping, then a quiet tone: how far the gain drops after the burst and how long it takes to come back (grid blocking); optionally with CH1 at an output-tube grid to see the blocking itself |

**Reference slots** — two slots above the plots, **Ref 1** and **Ref 2**, as on the
Oscilloscope tab (colour swatch, show box, **Store**, **Clear**). **Store** keeps the result
shown, both channels; it is drawn dashed in the slot's colour on the plots of the mode it was
measured in (a square-wave reference on the square-wave plots, an overload-recovery one on
those), with its mode, frequency, load note and time in the label and the key. So you can
compare up to three loads or settings at once: e.g. 8 Ω in Ref 1, 8 Ω ∥ 1 µF in Ref 2 and
8 Ω ∥ 2.2 µF live.

**Cursors** — **CH1 Y-cursor**, **CH2 Y-cursor** and **X-cursor** at the right of the slots,
used as on the [Oscilloscope](#7-oscilloscope-tab). A pair goes in the plot you click, upper or
lower, in that plot's units: V and % of the step (square wave), dBV and V (oscillation check),
dB and V (overload recovery). The X-cursor gives Δt and 1/Δt (e.g. one ringing period gives the
ringing frequency), on the oscillation spectrum two frequencies and their ratio. Another mode
takes the pairs away. The values are read below the plots, at the right of the colour key, so a
cursor never moves the plots. Where both do not fit on that line, the values get smaller and
then show the differences only (the positions stand at the lines), and the key leaves out its
explanations; its tooltip has the whole of it.

### Settings
| Setting | Meaning |
|---|---|
| Frequency | Square wave: 40 or 90 Hz for the tilt (output transformer, coupling capacitors; not 50, 60, 100 or 120 Hz, where averaging cannot remove the hum), 1 kHz for the edges, overshoot and ringing, 10 kHz for fast amplifiers (at 10 kHz a half period is only 50 µs: an amplifier that rings below about 20 kHz has not settled in it). Any value from 10 Hz to 20 kHz can be typed |
| Output level | Peak output voltage of the square wave or the sine (default 2 V pk). For the square wave this is the peak right after the edges, without overshoot or ringing (above 1 kHz, ringing that has not died away is taken out of it; where that is not possible the level is the waveform's peak, and the output is then lower than set, not higher. Ringing through the whole half period adds power of its own: at Max. output power the output is lowered until its rms value is within the limit, and the status line says so when that is more than 5 %). With LF tilt (an output transformer or coupling capacitors, at 40–100 Hz) the plateau is highest there and droops after it, so the level and the power check hold for the real peak. A square wave of V pk delivers V²/R, twice a sine's power: 2 V pk into 8 Ω is 0.5 W. The tab first measures the gain with 50 mV pk from the generator (less when Max. output power is below about 3 W into 8 Ω, so that a gain of up to 100 cannot pass it; when the output still does, the level goes down at once and the gain is read again. The other modes, XY transfer, dynamic headroom and IMD do the same), then raises the generator in steps and reads the gain again at each, since the gain of an output stage biased too cold is much lower at 50 mV than at the working level (at most the generator limit; the gain is computed from the amplitude actually driven during that capture). If the limit cuts the level, the final status says so: *Done · ⚠ generator limit: output X V pk instead of Y V pk*. The run stops if the measured output (square wave: its peak right after the edges, or its rms value where ringing makes that larger or the plateau has not settled) is more than 10 % above Max. output power (the margin covers the error of the gain measurement) |
| Test tone | Oscillation check: the sine for the driven capture (default 1 kHz) |
| Tone, Burst, Overdrive | Overload recovery: the tone (1 kHz), the burst length (20, 50 or 100 ms) and its level above the generator level that gives the **power limit** of the Amplifier tab (0, +6, +12, +20 dB). +12 and +20 dB start with a burst at +6 dB (then +12 dB) and go on only when the amplifier clips there |
| Channels | CH1 + CH2, CH1 or CH2 |
| Averages | Square wave: records averaged (every period of each record is averaged as well). Overload recovery: bursts averaged |
| CH1 at the output-tube grid | Overload recovery: CH1 on a 1:10 probe at the grid of one output tube (DC coupled), CH2 on that channel's output. Only CH2 is analysed. Needs CH1 probe / divider = 10 on the Amplifier tab |
| Load | Your note on the load, e.g. `8 Ω ∥ 1 µF`: in the CSV and the reference label |
| Motorboating check | Oscillation check: before it, 21.5 s at idle for slow motorboating (see below) |
| Repeat until Stop | Square wave and oscillation check: measure again and again, e.g. while adjusting a compensation capacitor. Leaving the tab stops it |

### Square wave
A record of 131 072 points holds at least 4 periods: 12 bit at 10 MSa/s from about 300 Hz, below
that 14 bit at a lower rate (1.31 MSa/s at 40 Hz). The mid-level crossings of the rising edges
give the period; every period is then folded onto one and averaged, which takes out noise and
gives sub-sample timing. Per channel:
- **Rise / fall time**, 10 to 90 % of the step, and its bandwidth equivalent 0.35 / t<sub>r</sub>
  (first order; with ringing the real −3 dB point is lower). With LF tilt, the 10 % and 90 %
  points are taken between the plateaus as they droop through the edge, so the rise time and its
  bandwidth equivalent do not depend on the tilt.
- **Overshoot** of the rising and the falling edge, in % of the step, measured against the
  plateau that follows (a tilted plateau does not count as overshoot). When the plateau moves
  to another level after the edge (a gain step at LF: a small or dried-out cathode bypass
  capacitor, a tone control, a bass boost), no overshoot, tilt or rise time is given; the level
  is then the real peak.
- **Ringing**: frequency and damping ratio ζ from the decay of the successive swings
  (logarithmic decrement), shown as the **least-damped closed-loop pole**: ζ, its Q = 1 / (2ζ)
  and the decay time constant τ = 1 / (ζ·ω<sub>n</sub>) (ω<sub>n</sub> = 2π × the ringing
  frequency / √(1 − ζ²)). It tells how close the amplifier is to oscillating; it is **not** the
  phase margin. A loop's ringing depends on more than the margin at one crossover (in the
  feedback model a phase margin of 68° rang with ζ 0.17), so no phase margin is derived from
  it; the [Feedback loop tab](#9-feedback-loop-tab) measures that. ζ below 0.2 is marked:
  little damping, close to oscillation. The CSV has `q=` and `decay_tau_s=` next to `zeta=`,
  `ring_left=` (the ringing left at the next edge, % of the step) and `input_clipped=`, which the
  overload recovery's and the XY transfer's CSV have too.
  Where the amplifier clips the ringing's peaks no damping can be told: the Result box says *⚠
  ringing at about X, clipped by the amplifier*, the overshoot, tilt and level are then
  approximate (usually within 3 %, now and then 3–5 %, the tilt up to 9 % off), and a lower
  level gives the true figures. Heavy ringing (overshoot up to about 90 %) is still measured
  correctly. Up to 1 kHz, when the ringing has not died away by the next edge, the Result box
  says *⚠ still ringing at the next edge (x % of the step)*: overshoot and ζ are then
  approximate; measure at a lower square-wave frequency. Above 1 kHz the half period often ends
  before the ringing does. The flat top is then fitted together with its ringing (a damped
  sine), and what is left of the edge before is taken out, so level, rise time, overshoot,
  ringing frequency and ζ are those of a single step; the Result box notes it in grey. Where
  the half period is too short even for that (ringing below about 2 to 3 times the square-wave
  frequency, or a slow amplifier whose edge takes more than about a third of the half period;
  at 20 kHz often even an amplifier of 30–50 kHz), the figures show as *–* with *⚠ not settled
  within the half period*, and the level is the waveform's peak: measure at 1 kHz.
- **Tilt** (40 Hz … 1 kHz only): the droop of the flat tops, in % of the step, and the corner
  frequency of a first-order high-pass that gives the same tilt, f<sub>L</sub> = 2 f · atanh(tilt) / π.
  It is measured from an exponential fitted to each plateau (a straight line when the plateau
  shows no significant curvature), started after the ringing has died away, so an LF roll-off
  does not show as overshoot and ringing does not show as tilt, mostly also when the amplifier
  clips the ringing's peaks: a tilt that the late part of the plateau does not have is not
  shown. Ringing with fewer than 8 samples per cycle (very low square-wave frequencies, where
  the record is slowed down) is not measured. The tilt is shown up to 99.9 %, and f<sub>L</sub>
  only below that (up to about 2.4× the square-wave frequency). When the plateau has decayed
  within about 5 % of the half period (f<sub>L</sub> above about 6× the square-wave frequency),
  its level at the edge cannot be extrapolated: the overshoot shows as *–* with a note and
  there is no rise time. Measure at a higher square-wave frequency. A slow edge (an amplifier
  bandwidth of only a few times the square-wave frequency, e.g. 8 to 12 kHz at 1 kHz) is
  measured as well: the plateau is fitted after the edge has settled, so tilt, overshoot and
  rise time are those of the amplifier. If the bandwidth is below about twice the square-wave
  frequency, the edge never settles within the half period. The tilt then reads negative, by up
  to tens of % (the plateau is still rising), and the Result box says *⚠ the edge has not
  settled within the half period*: use a lower square-wave frequency.

The Result box gives each channel's output peak right after the edges (V pk, without
overshoot). With LF tilt (measured up to 1 kHz) the midband amplitude follows in grey (*midband
X pk*): half the step between the plateaus, extrapolated to the edge. The CSV has both values
as peak to peak (`edge_pp`, `jump`) and `unsettled=True` where a square wave above 1 kHz has
not settled, and its header the gain and the peak gain (the output's peak at the edges over the
generator level, used to set the level). With a negative tilt behind a slow edge (the edge has
not settled), no midband value is given and the gain shown is the peak gain; behind a fast edge
a rising plateau is a real LF boost (a bass shelf) and the midband value is shown. The level
line says *Midband gain* only when a tilt was measured and the edge settled, otherwise *Gain*.
With a limit lowered, the level is aimed with the largest gain the run has read, as an amplifier
that compresses has more gain at the lower level. When the output at the same drive has changed by
more than 10 % since (the volume control was turned), that gain is forgotten and the level is
climbed to again. This holds for the XY transfer tab as well. With nothing else changed the drive
stays as it is, and the gain shown is that of the present round.
Hum as large as the square wave hides its edges: the period is then taken from the generator's
frequency with the hum taken out, or from the other channel. Only when no channel shows the square
wave does the run stop, with *No square wave found on CH1: hum or noise hides it*.
If the level changes during a run (a generator limit raised or lowered during a sequence step),
the input ranges are set again at the new level before the average is taken. With *Repeat until
Stop* they are also set again at every round that needs it, here and on the XY transfer tab:
ringing that grows while a compensation capacitor is tried does not clip the input. A record
that clips the HS3's input all the same is marked *input clipped*.

With CH1 + CH2, a channel with hardly any signal at the gain measurement (below 2 mV pk, a
gain below 0.05, or below 5 % of the other channel: a lead off, an open input) gets no figures:
the Result box and the CSV say *no signal* (its flat trace is still drawn), the level is set from
the other channel, and the run ends *Done · ⚠ Hardly any signal at CHn (check the wiring)*,
followed by the generator-limit note when that applies. In a sequence this stops the sequence at
the Square-wave step, as a dead channel in XY does.

The upper plot shows one averaged period, the lower one the rising edge in % of the step with the
0, 10, 90 and 100 % levels. Keep a result in a reference slot (see below) to compare, for
example, the resistive load with a capacitor across it.

On the HS3 in loop-back the edges measure 0.09–0.2 µs (one or two samples: the generator is
faster than the HS3 can resolve), with no overshoot or tilt. An amplifier's rise time of a few
µs is measured well at 1 kHz and 10 kHz; at 40 Hz (a sample every 0.76 µs) only roughly.

### Oscillation check
Both captures are 12 bit at 10 MSa/s (13 ms per record). The gain is measured first, from a sine
fit over at least 10 periods of the tone (at low tones on a slower capture), and the generator is
set from it; the input ranges and the power check are taken from that fit too, since at a low
tone (below about 76 Hz) one record holds less than a period. The measurement stops if the
expected output exceeds the power limit of the Amplifier tab, or the tone in a captured driven record (a sine fit at the test tone) exceeds it by more than 10 % (the margin for the gain measurement). It also stops if a record's raw peak, together with whatever oscillation rides on it, is above twice the power limit; that message also points at a strong oscillation on the peaks. An oscillation on the peaks within that margin is reported, not stopped; records taken while Max. output power or the load changed are taken again at the new level instead. The driven capture is several records covering 16 periods of the tone (at most 32 records,
so 8 periods at 20 Hz), their spectra averaged; the generator is ramped down to 0 V while they are analysed (the
Amplifier tab's ramp-down settings apply between rounds).
The spectrum from 20 kHz to 5 MHz is searched for the largest line that is not a harmonic of the
test tone. Only harmonics that clearly stand above the noise, and only up to 100 kHz, are left
out (at the generator's exact frequency), so a clean amplifier keeps the whole band; below about
760 Hz the harmonics are too close together to leave out at all. Above 100 kHz a line on a
harmonic of the tone counts: a burst that starts at the same point of every cycle has exactly
such lines. The verdict then adds "on harmonic N of the tone" (a burst locked to the cycle, or
hard clipping at the test level). Crossover distortion of a tone above 1 kHz gives such lines
too: the verdict then says to repeat at 1 kHz. An oscillation on part of the cycle (on the
peaks, or on one half where one output tube conducts) is amplitude-modulated by the tone, so
its power is spread into sidebands spaced by the tone; these are added up out to where they
fall into the noise (a burst on for a tenth of the cycle has sidebands well beyond ±3
spacings). A burst that starts at the same point of every cycle lies wholly on the tone's
harmonics, so below 100 kHz it is left out with them. When those harmonics do not fall off as
distortion does, the verdict adds *check: harmonics of the tone … are left out*: repeat with a
200 Hz tone, whose harmonics lie too close to be left out. The search ends at 4.9 MHz, and an
oscillation above 5 MHz shows folded back (at 10 MHz minus the frequency shown), or not at all
near multiples of 10 MHz: when a line is found above about 1 MHz, check it with a faster
oscilloscope. When a strong oscillation clips the HS3's input, the range goes up and the
captures of that round are taken again. A driven capture in which the output itself clipped has
no verdict: a clipped tone's harmonics cannot be told from an oscillation (*no verdict: the
output clipped*). For such a capture the harmonics of the tone are left out up to Nyquist
wherever they resolve; clipping of the amplifier's output is detected from the waveform itself
(flat-topped or square-like), not only from the scope's range. Lower the tone level to get a
verdict.

With both channels, a channel with hardly any signal at the gain measurement (below 2 mV pk, a
gain below 0.05, or below 5 % of the other channel: a lead off, an open input) has no verdict:
it reads *no signal* idle and driven (also in the CSV), the level is set from the other channel,
and the run ends *Done · ⚠ Hardly any signal at CHn (check the wiring)*.

| Level of the largest line (with sidebands) | Verdict |
|---|---|
| ≥ 10 mV rms | ⚠ oscillation |
| 2 … 10 mV rms | check: often RF pickup (a radio transmitter) or a fault on the way |
| < 2 mV rms | none |

At 20–50 Hz the level of a part-cycle oscillation still varies by about ±25 % between rounds.
Use 1:1 leads for this check: a ×10 probe multiplies the HS3's own lines and noise by 10 as
well (1.5 mV idle, 10 mV driven on the larger ranges), so a clean amplifier can read *check* or
*oscillation*. If only a ×10 probe will do, compare with the amplifier switched off.

**Motorboating check** (option). Motorboating is a slow oscillation, a "putt-putt" of a few Hz
through the supply, usually from dried-out decoupling capacitors. It lies far below the 20 kHz …
5 MHz band. With the option on, the check first records 21.5 s at idle (generator off), DC
coupled, 16 bit at 6.1 kSa/s (131 072 samples). A 1.3 s record sets the ranges first. Per
channel it reports:
- the largest line between 0.2 and 20 Hz, in V rms with its window lobe. The record's offset
  and linear drift are taken out first, so slow drift does not count;
- the **envelope pumping**: the level of what lies above 30 Hz (hum and noise), as rms over
  50 ms blocks, and its largest variation between 0.2 and 8 Hz, as a peak modulation in % of
  the mean. A supply that motorboats makes the hum pump in level. An envelope below 0.5 mV rms
  is too quiet to judge.

| Largest line 0.2–20 Hz, or envelope pumping | Verdict |
|---|---|
| ≥ 10 mV rms, or ≥ 20 % | ⚠ motorboating |
| 2 … 10 mV rms, or 5 … 20 % | check |
| below | none |

An idle output that exceeds the range is reported as motorboating. A channel with no signal at
the gain measurement (a lead off, a dead channel) has no motorboating verdict: its line reads *no
signal*, in the Result box and the CSV. The output transformer
passes little below a few Hz, so a slow swing at the output is smaller than at the plates. The
Result box has one *motorboating:* line per channel, and the CSV a table with the line, its
frequency, the pumping and its frequency. In Simulate, CH2 motorboats at 2.7 Hz (25 mV rms)
with its hum pumping 30 %.

The upper plot shows both spectra (dotted: idle, solid: driven) with the two levels; the lower plot
shows what is left above 20 kHz once the tone and its harmonics are removed, over up to 2.5
cycles of the tone from the middle of one 13 ms record (2.5 cycles from about 190 Hz; at 100 Hz
the whole record, 1.3 cycles): an oscillation shows as bursts at the point of the cycle where it happens. The HS3's
own largest lines are 0.15 mV (idle, 0.2 V range) and 1 mV at 4.6 MHz (driven, 8 V range).

### Overload recovery
The generator plays a 0.503 s buffer in arbitrary mode at 520.8 kSa/s: the burst, then the tone at
−20 dB re the power limit for the rest. The tab first measures the gain with a small tone, then
the output with the quiet tone alone (the reference), then captures 1.34 s records (16 bit,
97.7 kSa/s) that always hold one whole burst and its recovery. The tone's amplitude and mean are
followed in 4-cycle Hann windows every 0.5 ms. Near the burst edges a window still overlaps the
other side, so half a window plus 0.5 ms is left blank there (3.5 ms from about 1 kHz up,
20.5 ms at 100 Hz), and the burst must be at least twice that long (20 ms needs a tone of at
least 211 Hz; at 100 Hz the minimum is 41 ms): a shorter one is refused. The gain at 5 ms after
the burst (CSV) is empty where 5 ms falls inside the blank zone (below about 670 Hz).

- **Gain change** after the burst, against the reference; during the burst it shows how far the
  amplifier compresses (clips). The summary, key and CSV give the delivered burst overdrive and
  the quiet tone's level in dB relative to the current power limit (a raised load or lowered
  Max. output power mid-run rebuilds the burst and is reported as delivered; the same applies
  to a lowered generator limit, which keeps the quiet tail at the reference level).
- **Dip** (the lowest gain after the burst) and the time until the gain stays within **1 dB** and
  **0.2 dB**: grid blocking in a tube amplifier (the grid coupling capacitors charge through the
  grid current during clipping) typically shows as a dip of 1–6 dB recovering in tens to hundreds
  of ms.
- **LF shift**: the low-frequency jump of the output after the burst (a "thump"), against the
  level at the end of the record.

With CH1 + CH2, a channel with hardly any signal at the gain measurement (below 2 mV pk, a gain
below 0.05, or below 5 % of the other channel: a lead off, an open input) gets no figures and no
curve. The Result box and the CSV say *no signal*, and the run ends *Done · ⚠ Hardly any signal
at CHn (check the wiring)*. Its noise would otherwise read as severe grid blocking.

**CH1 at the output-tube grid.** Shows the grid blocking itself: CH1 on a 1:10 probe at the
control grid of one output tube (DC coupled), CH2 on that channel's output. The quiet reference
gives the grid's bias and swing; a node that is not a grid (above ±150 V, above +20 V, or
hardly any tone) is refused before the burst. The bottom plot shows the grid's DC and its
positive / negative peaks in volts, with the bias and the clamp dashed; the output's LF shift
moves to the Result box. The Result box gives the bias, whether grid current flowed and where
the peaks clamp (about the cathode voltage), the most negative shift after the burst and when,
τ (≈ C·Rg of the coupling capacitor and grid leak; *at least* at 3 s), the time back within
10 % (or *more than* the record; with hum larger than that on the grid it is taken from the
fitted decay), and from what output power (generator level) grid current starts, extrapolated
from the quiet swing. The CSV adds a `# CH1 grid` row and the grid's DC and peak columns. In
Simulate the grid sits at −40 V and blocks from +6 dB with τ = 50 ms.

**Drives the amplifier into clipping: a dummy load only.** Set the power limit on the Amplifier
tab to about the clipping power: if the amplifier does not clip there, the burst delivers the
limit times the overdrive (+6 dB: 4×). The measurement stops when a burst exceeds twice the limit (the limit the burst was planned for: if Max. output power or the load is lowered while a burst plays, the drive drops at once and the burst is rebuilt and captured again at the new level, after the same settling time). +12 and
+20 dB start with a burst at +6 dB, then +12 dB, and go on only when the amplifier clips there;
otherwise the run stops with the reason.
On the HS3 in loop-back nothing clips: no dip, LF shift 2–3 mV. A measurement takes about 15 s.

## 11. XY transfer tab

![XY transfer tab](screenshots/xy_transfer.png)

*Screenshot: Simulate, both outputs at 6 W into 8 Ω. CH1 (left) has a small crossover kink and
clips symmetrically; CH2 (right) flattens its positive peaks first.*

The amplifier's transfer curve: output against input, as an oscilloscope in XY mode shows it,
but with the linear part taken out. What is left is the curvature: a kink around zero is
crossover distortion (class AB bias too cold), bending at the ends is compression or clipping,
and a difference between the + and − ends is asymmetry, e.g. one side flattening early because
the driver runs into grid current.

| Wiring | What it compares |
|---|---|
| **Input (CH1) and output (CH2)** | Generator to the amplifier input **and** CH1 (T-piece); one channel's output on its load to CH2. The output against the input, lined up for the amplifier's phase shift and polarity |
| **Both outputs (CH1, CH2)** | As for the gain test: generator to both inputs, each output on its load to CH1 / CH2. Each output against its own fundamental (the generator's distortion, about 0.03 %, is far below what this view shows) |

### Settings
| Setting | Meaning |
|---|---|
| Frequency | 20 Hz … 5 kHz (default 1 kHz: clear of the output transformer's low end and the HF roll-off). Judge the crossover from about 200 Hz up: below it the transformer's phase shift moves and smears a kink, at 20–30 Hz it often hides it |
| Output power | Sine power of the louder output into the Amplifier tab's load. Low (0.1–1 W) to look at the crossover region, near the rated power for clipping. The tab measures the gain with 50 mV pk first, then sets the generator (at most the generator limit). If the limit cuts the level, the status, key and summary give the power actually reached; the run stops if a captured output's fundamental is more than 10 % above Max. output power (a parasitic oscillation riding on the peaks does not count; a raw peak above twice that power still stops it) |
| Averages | Records averaged |
| Deviation in % of the peak | The lower plot in % of the output peak, or in volts |
| Repeat until Stop | Measure again and again, e.g. while adjusting the bias. Leaving the tab stops it |

### How it measures
14 bit, up to 3.125 MSa/s, 131 072 points: at least 20 cycles per record. The generator and the
sampling share a clock, so every cycle of a record is folded onto one exactly and averaged, and
the records are averaged after lining up their phase. In *Input and output* mode the input is
shifted by the amplifier's phase at the test frequency (and inverted if the amplifier inverts),
so the curve closes into a line rather than an ellipse. A straight line is fitted over 20 … 60 %
of the peak, clear of the crossover region and of compression; the lower plot is the output minus
that line. The level is raised in steps from the 50 mV pk of the gain measurement, with the
gain read again at each, until the output itself reads the power asked for, also with a
crossover notch, where the gain keeps changing with the level; an amplifier that clips before
that is not driven on. The Result box gives the power measured at the output. The HS3 input ranges are set
automatically at the measuring level. If the level changes while the run continues (the
generator limit, Max. output power or Load changed on the Amplifier tab, e.g. during a sequence
step), the average starts again and the ranges are first set again at the new level, so a
raised level is not captured clipped on the old ranges. A raised limit is climbed to in steps
as well, and after a lowered one the gain is read again; the same holds for the Square &
stability tab. When the volume or the load changes while the run repeats, the gain and the power
shown are those of the present round, and a red line says that the output is no longer the
one the level was set for. The drive itself stays as it is until the power or a limit is changed.

### Results
Per channel: the output peaks (+ and −), in *Input and output* mode the gain, polarity and phase,
and three **incremental gains** relative to the fitted gain (100 % = linear):

| Where | Reading |
|---|---|
| **+ peak / − peak** (top 10 % of each end) | ≥ 90 % linear · 20–90 % compressing · < 20 % hard clipping. Different values at the two ends: asymmetric clipping |
| **Near zero** (the smallest gain over ±5 % of the peak, its centre up to 15 % of the peak from zero, on the rising and the falling half separately) | Below 95 % is marked **⚠ crossover kink**: the gain drops where one output tube hands over to the other. A gain that rises steadily from one peak to the other (the 2nd harmonic of a single-ended stage) is taken out and is no kink. Below 200 Hz the Result box adds that a crossover kink is uncertain, found or not: the output transformer's phase shift can hide one, and hum, noise or clipping can look like one. Check at 400 Hz or 1 kHz |

In *Both outputs* mode a channel with hardly any signal at the gain measurement (below 2 mV pk,
a gain below 0.05, or below 5 % of the other channel: a lead off, an open input picking up the
other output, a dead amplifier channel's crosstalk) is not measured: the summary and the CSV say
the channel has *hardly any signal* and is *not measured*, the level is set from the other
channel, and the run ends *Done · ⚠ Hardly any signal at CHn (check the wiring)*. In a sequence
this stops the sequence at the XY step.

Also the deviation at the two peaks and its rms over the cycle, in % of the peak. **Keep as
reference** keeps the result (grey, dashed) to compare, for example, before and after adjusting
the bias. Its wiring mode, frequency and power are shown in the key; a reference from the other
wiring mode is marked as not shown. On the HS3 in loop-back both modes read 100 % everywhere with a deviation of 0.02–0.06 %
(1 and 4 W into 8 Ω, generator 4 and 8 V pk).

## 12. Bias & balance tab

![Bias & balance tab](screenshots/bias_balance.png)

*Screenshot: Simulate, cathode currents of two output tubes on 10 Ω resistors with the plate
voltage entered: 35 and 38 mA, 8 % apart.*

Measurements inside a push-pull tube amplifier and of its input and output transformer.
**These work on a powered tube amplifier: read the safety chapter of the
[testing guide](AMPLIFIER_TESTING_GUIDE.md#1-safety-first) first.** The HS3's inputs take at most
200 V (DC plus AC peak); anything that can be higher needs a probe rated for it.

| Mode | What it does |
|---|---|
| **Bias (cathode currents)** | Live DC readout of CH1 and CH2 across the cathode (or sense) resistors of two output tubes: current, the difference between them, the ripple at the mains frequency and its double, and the plate dissipation |
| **Push-pull balance** | The two phase-splitter outputs (or output-tube grids) against frequency: amplitude imbalance and the phase error from 180°. Also the two halves of an output transformer primary |
| **Input impedance** | Input impedance against frequency through a series resistor |
| **Output transformer (unpowered)** | Turns ratio, reflected impedance and the primary's high-frequency resonance, driven from the secondary |
| **Output transformer model** | Primary and leakage inductance, winding capacitance, core loss and winding resistance, fitted to the secondary's impedance; the predicted bandwidth of the output stage |
| **Output stage under drive** | The two cathode currents while a sine drives the amplifier up in power: mean currents and their shift, the DC difference, AC balance, phase error, H2 of the difference current, conduction angle and the class-A limit, plus a Live trim for the AC-balance pot |

Probe factors (1×, 10×, 100×) per channel scale every reading.

### Bias (cathode currents)
Wiring: amplifier on and idle (input shorted, dummy loads connected). CH1 and CH2 across the
cathode resistors (typically 1–10 Ω sense resistors), the HS3 ground on the amplifier ground.
DC coupled, 16 bit at 97.7 kSa/s, one 0.67 s record about every 0.7 s.

| Setting | Meaning |
|---|---|
| CH1 / CH2 resistor | The resistor each channel measures: current = voltage ÷ R |
| Plate voltage | Plate-to-cathode voltage, to show the dissipation V × I (the screen current is counted too, so it reads a little high for pentodes and beam tetrodes). Off: no dissipation |
| Max. dissipation | The tube's rated plate dissipation: the dissipation is shown in % of it |
| Display average | Readings averaged for the display |
| Channels | CH1 + CH2, CH1 or CH2 |

The large figures show each current, its voltage and dissipation, and the difference CH2 − CH1:
within 2 % *well matched*, within 5 % *matched*, else *mismatched*. Below that, the ripple at the
mains frequency and twice it (fitted together, rms), and all AC. The plot is a trend of the
readings, to watch the bias settle while warming up or while adjusting it. With under 1 mA of
cathode current the tab says there is hardly any DC (a 0.1 Ω sense resistor at 35 mA gives only
3.5 mV, and still shows the match and the ripple).

**Zero (probe tips shorted)**: the HS3 reads a few mV at 0 V (+0.4 / −2.9 mV on the 2 V range in
loop-back), up to 1 % of a 350 mV reading. While reading, short each probe tip to its ground clip
and click. The next readings (about 2 s) are stored as the offsets on the range the last reading
across the resistor used and on the ranges either side of it (not the small range a shorted tip
drops to), and are taken off every later reading on those ranges until you zero again. A zero applies only to
readings taken with the same probe factor and Simulate setting: a zero taken in Simulate is not
taken off HS3 readings (or the other way round), nor a 1× zero off a 10× reading on the same tip
range. The key line then says so in bold (e.g. *CH1 zero not applied: it was taken in
Simulate*), and a new zero replaces the old one. Read
across the resistors at least once before zeroing; the key line says when a channel reads on a
range that was not zeroed. A pending
zero is dropped by Start or Stop, so it never becomes the next run's first reading. A zero
clicked before the first reading has set the range is taken after the first normal reading,
on that range. Leaving the tab stops the readout.

### Push-pull balance

> [!CAUTION]
> **⚠️ DANGER: plates and splitter outputs carry B+.** Clip the probes on with the amplifier off
> and the capacitors discharged, and use 1:10 probes rated for the voltage. This mode is DC
> coupled, so the probes divide the DC too; don't move them to another tab's AC coupled
> measurement ([High voltage and AC coupling](#high-voltage-and-ac-coupling)).

Wiring: generator to the amplifier input, dummy load connected; CH1 and CH2 on the two
phase-splitter outputs or the two output-tube grids, **through 1:10 probes rated for B+**
(a plate sits at 150–400 V DC). DC coupled: the range has to hold the DC and the signal, so
**choose 16 bit**. At 12 bit one step is then 20 mV or more at the input: with a splitter signal of
a few volts the difference can read several % wrong (30 % read as 19 %, 2 % as −6 %, in
simulation), without a warning, and a weak half may not
show at all (the message says so). The probe factors default to 1:10 on both channels
and Start refuses 1× probes; a probe value you choose is kept when you switch modes. The generator's default
0.1 V pk is for a sensitive amplifier: the splitter's signal is then a few volts.

Each point is the Bode transfer measurement H = CH2 / CH1 ([section 8](#8-bode-plot-tab)). The
upper plot shows the imbalance |CH2| / |CH1| − 1 in %, the lower one the phase error from 180°.
The Result box gives both at 20 Hz, 1 kHz and 20 kHz and the largest phase error. When the two
signals are in phase (one probe on the wrong point, or not a push-pull pair) it says so. Sweep
points that clipped are left out of the curves and the numbers. Lowering the Amplifier tab's
generator limit during a running sweep lowers the drive at once and re-measures the current
point at the new level. The Generator setting is limited to 0.5 V pk (a small-signal
measurement with the live amplifier driven at its input): Start refuses a higher level.
Untouched probe defaults follow each mode: 1× for Bias and Input impedance, 1:10 for
push-pull balance, 1× on CH1 and ×10 on CH2 for the transformer; your own probe choice is kept.
In every sweep mode a frequency at which CH1 shows no signal is left out, and the run ends with
*No signal at CH1 at N frequencies …, left out: check the generator → CH1 wiring* rather than
*Done*; Measure open is then not stored. If CH1 shows no signal at any frequency, the run fails.
In Push-pull balance and Input impedance the same holds for CH2: a frequency at which CH2 is
only at noise level (below 1/1000 of CH1, −60 dB, and below 1 mV at the HS3 input: probe or
ground clip off, a dead channel) is left out, and the run ends with *No signal at CH2 at N
frequencies …, left out* rather than *Done*. The message names what to check: in Push-pull
balance the CH2 probe and its ground clip, or that half of the phase splitter has no signal; in
Input impedance the CH2 probe and its ground, or the amplifier input is a short. Measure open
is then not stored, and with no signal on CH2 at any frequency the run fails. A weak but live
half (−40 dB) is measured as usual.

The same mode checks an **output transformer's primary halves**: amplifier off and unplugged, the
generator on the secondary, the centre tap of the primary to ground, CH1 and CH2 on the two plate
ends. Their imbalance and phase error show how well the two halves match.

### Input impedance
Wiring: generator to CH1 and to one end of a series resistor Rs; its other end to the amplifier
input and CH2. Amplifier on, dummy load connected, volume up (the volume pot is part of the input).

| Setting | Meaning |
|---|---|
| Series resistor | Rs, about the expected input impedance (100 kΩ for 47 k … 1 MΩ inputs). Measure it with a multimeter |
| CH2 capacitance | The HS3 input (40 pF) and its cable (about 100 pF per metre of coax). Not used once *Measure open* has run |
| Generator | 0.2 V pk by default, at most 0.5 V pk: this is a small-signal measurement with the amplifier on and driven at its input, so a higher level is refused at Start (and clamped in the sweep) |

With H = CH2 / CH1, the node at CH2 has Z = Rs·H / (1 − H). That is the amplifier input in
parallel with the HS3's own input, which is taken out: as 1 MΩ ∥ the CH2 capacitance, or, better,
from **Measure open**: the same sweep with the amplifier input unplugged (the resistor's far end
and CH2 connected to nothing else), which stores what the HS3 and the cable load the node with.
The 1 MΩ model is divided by the CH2 probe factor; an open calibration records the probe it was
measured with and is scaled to the probe in use. That is only approximate for the capacitance
(up to about 25 % off at the high end), since a 1:10 probe does not load the node with exactly
a tenth: the calibration line, the Result box and the CSV say so, and *Measure open* once more
with the probe in use is better. It also records whether it was measured in Simulate. A
simulated calibration is not applied to HS3 sweeps, nor an HS3 one in Simulate: the 1 MΩ ∥ CH2
capacitance model is used instead, and the calibration line and the Result box say so (*⚠ the
open calibration was measured in Simulate: not applied to HS3 sweeps*). The key and the Result
box describe how the HS3 input was taken out of the sweep shown (its CH2 probe, capacitance and
calibration), not settings changed since. Measure open with no signal on CH2 is not stored.
Outside the frequencies of that open sweep the HS3 is extended as the R ∥ C of its nearest end;
those points are marked (a ⚠ line in the Result box, `outside_open_cal` in the CSV): calibrate
over the whole sweep for the best figures. A calibration where CH2 reads the same as CH1 is
refused (no series resistor). |Zin| and its phase are plotted; the Result box gives |Z|, the
phase and the equivalent R ∥ C at 20 Hz, 1 kHz and 20 kHz. A node above 50 × Rs reads *open*.

### Output transformer (unpowered)
Wiring: amplifier **off and unplugged**. Generator to the secondary (the tap of the nominal load)
and CH1 (a direct connection: CH1 probe 1×); CH2 on the primary, plate to plate with one plate end to ground. The primary carries the
turns ratio times the generator voltage: 25 × 0.5 V = 12.5 V pk, more at the resonance. 12 bit by
default, 20 Hz … 200 kHz. CH2 defaults to a ×10 probe and Start requires at least ×10. The sweep
first scans every sweep frequency at a low level (0.05 V pk on the secondary) and takes the
largest primary voltage per generator volt over the whole range (including a resonance): the
larger of the turns ratio CH2 / CH1 and the CH2 reading per generator volt, so a wrong CH1 probe
setting cannot make it look smaller. A CH1 reading (through its probe setting) above 1.5 × the
generator level stops the scan: the CH1 probe setting does not match (e.g. ×10 kept from
Push-pull balance on a direct connection; set it to 1×). It then checks the full level against
two limits before driving it: a safe ceiling of 72 V at the HS3 input (the HS3's 80 V range,
200 V input rating, with 10 % headroom) and **100 V pk on the primary** itself, whatever the CH2
probe (a turns ratio and its resonance need only a few volts; without this limit a ×10 probe
allowed 720 V pk on the plate leads). A level that is too high refuses the full sweep; the
message gives the primary voltage, the voltage at the HS3 input and the largest generator
amplitude allowed. Every capture of the sweep is checked against both limits again (from the
raw CH2 reading as well as the ratio) and stops the sweep. A clipped capture in this
mode is fatal. No signal on CH1 (lead off, wrong wiring) stops the sweep with an error and
switches the generator off, in the low-level scan and in the sweep itself: without CH1 the
voltage on the primary cannot be checked. Both limits take the primary voltage from CH2, so no
signal on CH2 is fatal too. In the low-level scan, CH2 must read the primary at half the
generator voltage or more at some frequency that is not close to mains hum (an output
transformer's primary carries several times the secondary's voltage). Close to hum means
within 3 bins of the record of the 50/60 Hz mains or one of its harmonics up to the 40th (2 kHz
at 50 Hz, 2.4 kHz at 60 Hz). If every frequency of the sweep is close to hum, half or more of
them must read that much. Otherwise the sweep is refused with *No signal on CH2 (the primary) …
Nothing was driven at the full level*: the probe tip or ground clip is off the primary.
Readings close to hum do not count because a floating probe tip picks up mains hum, and one
sweep point next to 50 Hz could otherwise pass for a signal. Before the full level, up to four of the
largest readings are measured again at the scan level, at half of it and at the scan level once
more. Each must give the same primary per generator volt within 30 % and the same phase of CH2
against CH1 within 20°, also against the scan. Pickup does not halve with the level and its
phase wanders, so it is refused before the full level runs; the message lists the readings and
why they do not follow the generator. During the full-level sweep, a
capture that reads less than a quarter of the low-level scan's primary voltage at the same
frequency stops the sweep and switches the generator off, because CH2 came off. This check
applies only where the scan read at least half the generator voltage; close to hum, the
expected reading is at most the scan's typical reading away from hum. When the primary would be too high, the message
advises a ×10 probe on CH2 if CH2 has less and only the HS3 ceiling is exceeded, otherwise a
lower generator amplitude (a ×100 probe would not help: through ×10 the 100 V pk limit comes
first). CH2 must be across the **whole** primary, never half of it.

The upper plot is |CH2 / CH1|, the turns ratio, the lower one its phase. The Result box gives the
turns ratio at 1 kHz, the primary impedance it reflects (n² × the Amplifier tab's load), the
primary's resonance with its height above the 1 kHz ratio, and the ratio at 20 Hz relative to
1 kHz. A resonance below about 40–60 kHz, or a high one, limits the feedback a design can use.

On the HS3 in loop-back (generator to CH1 and CH2): balance 0.0–0.1 % with the in-phase warning,
turns ratio 1 : 1, flat; input impedance *open* and the calibration refused, as expected without
a series resistor.

### Output transformer model

![Output transformer model](screenshots/opt_model.png)

*Screenshot: Simulate, a 25 : 1 push-pull transformer on 8 Ω. Top: the secondary's impedance
with the primary open (dots) and the fitted model (line): the rise of the primary inductance,
its peak with the winding capacitance near 1 kHz, the leakage dip at 45 kHz. Bottom: the
predicted response for 4 kΩ plate to plate into 8 Ω (solid) and without the load (dashed).*

The transformer as an equivalent circuit, from one sweep at the secondary. With the primary
open the secondary's impedance is, referred to the secondary,

```
 secondary ── Rw ── Ll ──┬──────┬──────┬── (primary side)
                         Lm     Rc     C
 common ─────────────────┴──────┴──────┘
```

Rw the winding resistance (the secondary's, plus the primary's / n²), Ll the leakage
inductance, Lm the primary (magnetising) inductance, Rc the core loss, C the winding
capacitance. The five values are fitted to the measured impedance, magnitude and phase, and
referred to the primary with the turns ratio (L × n², C / n², R × n²).

**Wiring**: amplifier **off and unplugged**, the speaker or dummy load and any Zobel off the
secondary. Generator to CH1 and to a series resistor (default 100 Ω); its other end to the
secondary tap of the nominal load and CH2, both 1:1; the secondary's common to ground. The
primary stays open: the output tubes cold or out. The primary carries up to n × the generator
voltage (12.5 V pk at 25 : 1 and 0.5 V pk), from a source of about 100 kΩ.

The sweep checks the probe settings against this wiring: CH1 (through its probe setting) above
1.5 × the generator level, or CH2 above 1.5 × CH1 (a passive secondary reads less than the
generator), stops it with an error. Set both probes to 1× for direct leads: a ×10 kept from
*Output transformer (unpowered)* reads the secondary 10 × too high. That check sees a ×10
setting on a 1:1 lead only where the secondary reads above 15 % of CH1 (|Z| above 0.18 × the
series resistor). Through a series resistor above 1 kΩ, Start refuses CH2 above 1×; through
less, a model measured with CH2 above 1× carries a red warning in the Result box (and in the
Feedback loop's Zs note), because a secondary with a shorted turn reads that low and would give
a model 10 × off without its shorted-turn warning. CH2 must carry the generator's signal at
three frequencies at least: there it reads 1 % of CH1 or more through a series resistor up to
100 Ω; through more, the bar is a secondary of 1 Ω (0.1 % through 1 kΩ), but never below 0.1 %
of CH1 or 20 µV at the HS3 input (CH2's noise and crosstalk), and at the end of the sweep the
largest such readings are read again at half the level (at twice the level where CH2 would read
below 40 µV at half of it, but never above the Amplifier tab's generator limit: where twice
does not fit, at the largest level the limit allows if that is at least 1.5 × the level,
otherwise at half) and must give the same CH2 / CH1 within 30 % (about 17° in phase), with CH2
itself changing with the level within 30 %: mains hum on a floating probe tip does not follow
the generator. On a core whose permeability depends on the level, CH2 / CH1 falls with it, at
half the level by half at most (and rises the other way): that counts too, when one more
reading at the same level repeats it. Where fewer than three such readings agree, each that
agreed away from a mains harmonic is read once more and must agree again: hum agrees by chance
now and then. Readings away from mains are read again first; one whose second reading is still
too close to CH2's noise uses up none of the six tries (at most six such away from mains), so
the readings next to a mains harmonic, where hum shows, are read again as well. Otherwise the
sweep ends with *No signal on CH2* (probe tip or ground clip off the secondary). When the
readings pass the percentage but CH2 stays below 20 µV at the HS3 input, or the level of that
second reading gives it below 40 µV, the sweep ends with *Too little signal on CH2* instead (a
second reading that should read 40 µV or more but reads less does not follow the generator; the
message gives what it read and what the level gives): raise the generator level (the message
says when the generator limit holds it: raise the limit on the Amplifier tab; with the limit
lowered during the sweep, the CH2 readings it quotes are scaled to the level in force) or use a
smaller series resistor. Where too few readings reach the percentage, only a smaller series
resistor helps: a higher level leaves CH2 / CH1 as it is. Where that message says CH2 / CH1 is
the same from some frequency up, check the probe tip first: weak pickup (below) reads like
that. Where too few readings pass to vouch for CH2, they are read again all the same; those
that do not follow the generator are named in the message, with the advice to check the probe
tip first (mains hum on a tip off the secondary) where none of them followed it. Where one
reading follows the generator and others do not, CH2 is on something the generator drives: the
message names both, the ones that do not follow carrying hum or noise larger than the signal,
and the sweep ends with *Too little signal on CH2*, not *No signal on CH2*, however many
readings pass, also where fewer than three readings pass and none is too faint. More signal
helps against hum: raise the generator level or use a smaller series resistor (at the mode's
1 V pk limit only the resistor), and check the CH2 lead and its ground clip. Only if it is the
same at a higher level, sweep at a lower one: a core whose permeability depends on the level
more than the check allows follows there. How much a reading changed does not tell such a core
from hum. The *No signal on CH2* message gives the level each such reading was read again at
and, if the tip and its ground clip are on the secondary, the same advice: more signal first,
then a lower level. A probe tip off the secondary but next to the generator lead picks the
generator up through a picofarad or so: CH2 / CH1 then rises up to the HS3 input's own corner
(about 1–3 kHz) and stays flat and in phase above it, a shape no secondary has (its winding
capacitance pulls the impedance down above the peak, its leakage inductance up at the top).
When the readings follow that shape within 2 % and CH2's noise (judged by their median, as hum
on the tip spoils some of them), through at most 10 pF, with the corner inside 100 Hz … 20 kHz
and at most 500 pF at the tip, and show no winding (winding resistance, leakage inductance or
winding capacitance) beyond CH2's noise and the instrument's own error, the sweep ends with *No
signal on CH2 from the secondary*. All readings that CH2 reads at 60 µV or more count, also
those below the percentage, each weighted by how well it is read. A shorted turn, or a load of
a few ohms left on, has the same shape, but shows its winding (with a load, the dip that the
leakage inductance and the winding capacitance make across it), except at a low level, where it
drowns in CH2's noise, and now and then a low load on a small transformer through a ×10 probe.
The message then says what tells them apart, if the tip is on the secondary: disconnect any
load, then sweep with a 1:1 lead or at a higher level (through a probe above 1×), or through a
smaller series resistor (through more than 1 kΩ). Over fewer than about two decades a heavy
shorted turn (core loss of 12-30 Ω at the secondary) can read the same on any lead, also with
more points or a higher level, and the message says so: sweep 10 Hz-200 kHz. Compensate a ×10
probe first: 3 % too little, with CH2 reading 1 % low against CH1, can let pickup pass for a
secondary. At a low level pickup can still pass for a secondary, and a shorted turn for pickup:
sweep at the default 0.5 V pk or more. A tip lying next to the secondary's terminal picks up
the secondary as well and can pass for a connected one, so check the clip whenever Rc reads as
a shorted turn. Readings close to a mains harmonic count only where they fit the shape, so some
tens of mV of hum on the floating tip do not hide the pickup at the default settings. With
100 mV and more a sweep can still end in *Done*, nearly always with a red fit or without a
model: check the probe tip then. A connected secondary with a heavy shorted turn and several mV
of hum on CH2 can pass for pickup: check CH2's ground clip and sweep again as the message says.
If CH1 loses its signal or a channel clips while the readings are read again, the message says
that instead of blaming CH2. In all these cases no model is fitted, nor when the sweep does not
reach the end of these second readings (Stop, a USB error): the curve stays, the Result box
says why, and the Feedback loop tab gets no Zs from it.

| Setting | Meaning |
|---|---|
| Start / Stop frequency | Default 10 Hz … 200 kHz, 12 points per decade: the low end gives the primary inductance, the peak the capacitance, the dip above it the leakage |
| Generator | Default 0.5 V pk, at most 1 V pk |
| Series resistor | Between the generator and the secondary, 1 Ω … 100 kΩ, default 100 Ω (a 4–16 Ω secondary reads a few ohms at the low end and hundreds on its peak). Above 1 kΩ, CH2 must be set to 1×; below, CH2 above 1× gives a warning with the model |
| Turns ratio | Np : Ns, whole primary to the tap measured. *Output transformer* (the default) takes the 1 kHz value of the last *Output transformer (unpowered)* sweep, if it was measured with the same Simulate setting as the model's sweep (a simulated 25 : 1 is not used for a transformer on the HS3; the Result box says so). Without either, the values stay at the secondary |
| Source (ra-a) | The output tubes' plate resistance, plate to plate, for the predicted response (default 4 kΩ; *off* = no prediction). Push-pull triodes or triode-connected about 1.5–4 kΩ, ultralinear 5–15 kΩ, pentodes and beam tetrodes 30–100 kΩ. With feedback, n² × the output impedance from the Output impedance tab |

The model is fitted when the sweep is done. The **Result** box gives:

- at the primary: the **primary inductance** Lp, the **leakage inductance**, the **winding
  capacitance**, the core loss and the winding resistance, and Lp / leakage (2,000–20,000 is
  usual; higher is a wider bandwidth);
- the same values at the secondary;
- the two resonances: Lp with C (the impedance peak) and the leakage with C (the dip, the
  peak of the turns-ratio sweep); above the sweep the latter is marked *estimated*;
- the fit: the rms difference between model and measurement, of |Z| and of the phase. Above
  1.5 dB or 10° (red) the model does not describe the transformer (a load or Zobel left on, a
  second resonance, or a core whose permeability depends on the level: a sweep at a lower
  generator level, such as 0.1 V pk, then fits better); amber above half of either;
- a red warning when the core loss Rc at the secondary is below 10 × the Amplifier tab's load:
  a shorted turn, or a load left on the secondary. Both sit across the primary inductance,
  where Rc is, so they fit perfectly and show only as a low Rc (a healthy transformer reads
  well above 10 ×, typically 50–100 ×). Beside a red fit the warning adds that it is no proof;
- a red warning when the primary inductance is less than 25 × the leakage inductance: the
  secondary then reads hardly more than a resistance and the leakage, as with the **primary
  shorted**, a winding half shorted or a heavy shorted turn. The fit can be perfect and its values
  mean nothing (a healthy transformer: several hundred ×). The Zs note for the Feedback loop tab
  says it too;
- a red warning when the sweep ran with CH2 set above 1×: on a secondary that reads below
  15 % of CH1 (a shorted turn) the sweep cannot tell a real ×10 probe from a ×10 setting on a
  1:1 lead, and on a 1:1 lead every value is 10 × off;
- the **predicted** −3 dB points of the output stage without feedback: the tubes (ra-a) on the
  primary, the Amplifier tab's load on the secondary. The low one is set by Lp against ra-a ∥
    the reflected load, the high one by the leakage and the capacitance. Green: below 20 Hz and
  above 50 kHz; amber: up to 40 Hz and down to 25 kHz. A low point under 1 Hz reads *below
  1 Hz*. A leakage resonance below 40 kHz is flagged: the feedback loop must have little gain
  there. The loss at 1 kHz is the output against an ideal transformer's (the windings and the
  core; the −3 dB points are relative to 1 kHz and do not show it): green up to 1 dB, amber up
  to 2 dB.

**Lp is that at a low flux.** The HS3 puts a few volts on the primary, where the core's
permeability is at its initial value; at a working level Lp is usually 2–5 × higher (and falls
again close to saturation), so the predicted low end is pessimistic. On some cores the
permeability rises with the level already within this sweep: Lp then reads higher at a higher
generator level, and the fit is best at a low one. The leakage inductance and the capacitance
do not depend on the level.

*Export CSV…* writes the CH1 / CH2 probe settings of the sweep, the Result box's warnings (CH2
above 1×, a poor fit, a low Rc) or why there is no model, the sweep (H, the levels, the
impedance) and the model's values at the secondary and the primary.

**For the Feedback loop tab**: with the turns ratio and Source (ra-a) set, the model gives the
amplifier's open-loop source impedance at the secondary, Zs. On the Feedback loop tab, *What-if
→ Zs from → Output transformer model* uses it for the load what-if, Suggest Cfb's set of loads
and the opened-loop correction, from a single loop-gain run
([Feedback loop: what-if](#9-feedback-loop-tab)). A model measured in Simulate is not used for
a loop-gain sweep on the HS3, nor the other way round; a model that does not fit well is used
with *⚠ the model does not fit well* in the note.

### Output stage under drive

![Output stage under drive](screenshots/output_stage_drive.png)

*Screenshot: Simulate, two output tubes with nearly equal idle currents (35.2 and 36.0 mA) but
tube B 20 % lower in transconductance: under drive it gives 13 % less AC current, and the DC
difference grows. Class A up to about 3 W.*

Bias shows the tubes at idle; this mode shows what they do under drive. Equal idle currents do
not mean equal tubes: a tube with less transconductance carries less of the signal, which shows
only when the amplifier is driven.

Wiring: as Bias. CH1 and CH2 across an **unbypassed sense resistor (1–10 Ω)** in the cathode of
each output tube, so the mode needs **fixed bias**. DC coupled, 1× probes, the HS3 ground on the
amplifier ground. The generator drives the amplifier input, and the **dummy load** is on the
output. Tube A is the one on CH1, tube B the one on CH2.

| Setting | Meaning |
|---|---|
| CH1 / CH2 resistor | The sense resistor of each tube (measure it: its tolerance goes 1 : 1 into the balance figures) |
| Test frequency | 1 kHz normally. At 40 Hz the transformer's primary inductance makes the load reactive; 10 kHz shows the drive at high frequencies |
| Amplifier gain | V out / V in. *Amplifier tab* (0) uses the small-signal gain of the Amplifier tab's last gain test, the larger channel, if that test ran with the same Simulate setting as this run |
| Turns ratio | Np : Ns of the output transformer, the whole primary to the secondary tap in use. *Output transformer* (0) uses the 1 kHz turns ratio of the last Output transformer sweep in this tab, if it ran with the same Simulate setting as this run |
| Start power | The first power step |
| Steps / decade | Power steps per decade (4: 0.1, 0.18, 0.32, 0.56, 1 W …) |
| Live trim at | The power of the Live trim |

**Power.** The steps need the output power, but both channels are on the cathodes, so the
output is not measured. The mode estimates it in two ways:

- **From the turns ratio:** each half of the primary carries one tube's current, so the
  secondary carries (n/2) × the difference current i_d = i_A − i_B. That gives
  P = ((n/2)·I_d,rms)²·R_L with R_L the Amplifier tab's load. It follows compression and is the
  power shown when the turns ratio is known. It reads high by the screen current, which is part
  of the cathode current but not of the plate's: exact with triodes or triode-connected tubes,
  up to 10–20 % high with ultralinear and 30–50 % with pentodes and beam tetrodes. The class-A
  limit in watts is high by the same. The steps then end early, on the safe side; the gain
  gives a second figure below clipping.
- **From the gain:** P = (gain × generator)² / 2R_L. This is the linear prediction, so it reads
  too high once the stage compresses.

The steps stop on the larger of the two estimates, so Max. output power is never judged on the
lower one. With neither the gain nor the turns ratio, Start refuses. A gain or turns ratio
measured in Simulate is not used for a run on the HS3, nor the other way round: the power
would be off by the square of their ratio. The refusal, or the run's notes, say so. Without a
gain the first
step is 5 mV pk and the drive rises at most 4× a step until it nears the start power, then at
most 2× a step.

**Run.**
1. Start reads the idle currents with the generator off.
2. It refuses a channel above 2.5 V: that is a cathode-bias resistor (tens of volts) or the
   wrong node, not a 1–10 Ω sense resistor. It also refuses a channel with under 1 mA.
3. The sine starts at a low level and rises in log power steps from the start power to Max.
   output power (Amplifier tab). Each step settles for 1 s, then captures 65 536 samples at 16 bit
   (97.7 kSa/s, 195 kSa/s at 10 kHz). The test frequency is set to a whole, odd number of periods
   of the record.
4. The record is folded onto one period (360 bins) and turned so that tube A peaks near 90° and
   tube B near 270° at every step.

The steps end on:
- Max. output power;
- the generator limit;
- the output compressing below Max. output power (three steps aimed at it);
- the difference current no longer rising with the drive twice in a row (the amplifier clips),
  or no AC current at all from 50 mV pk drive on (bypassed cathode resistors: the AC goes through
  the capacitor).

Two currents in phase instead of in antiphase stop the run: one shared cathode resistor read
twice, or a probe on the wrong tube. A clipped input on its largest range stops it too. So does
a cathode current that is suddenly gone (below 1 mA in a channel that had more at idle): its
lead has come off, and without it the power worked out from the turns ratio would read much too
low. Limits lowered on the Amplifier tab reach the running steps and Live trim at once. The
drive is lowered within the settle in progress, or right after the record in progress (a record
is not cut short: up to 0.67 s), to the level for Max. output power from the gain or from the
last step's power. A stage that compresses can read up to about 10 % above the new limit once;
the next step corrects it. A Load changed on the Amplifier tab ends the run (*⚠ load changed
from 8 Ω to 4 Ω*), Live trim too: the steps before it were worked out for the old one. Leaving
the tab stops the run.

**Plots.**
- **One period** of both currents, for the last eight steps (the newest strongest), with the
  idle currents dashed.
- **Mean current** of each tube against power. Class AB draws more under drive; a mean that
  falls points to grid current charging the coupling capacitors, or a bias supply that moves.
- **Imbalance** against power, in %:
  - *AC balance* |I_B1| / |I_A1| − 1 (the fundamentals);
  - *DC difference* Ī_A − Ī_B, in % of the mean idle current. This is the DC flux offset in the
    output transformer.
- **Show** chooses the fourth plot:
  - *H2 / H3 of the difference current*;
  - *Conduction angle* of each tube, with the class-A limit marked;
  - *Phase error* 180° − |∠(I_B1 / I_A1)|, from the phase splitter and the coupling.

The conduction angle is 360° × the part of the period a tube carries more than 2 % of its idle
current (at least 0.5 mA). Both at 358° or more counts as class A; the class-A limit is
interpolated in log power between the last step in class A and the first below it.

**Result box.**
- The idle currents, and the values at the top step: mean currents, AC balance, phase error,
  H2 of i_d and the peak currents.
- The findings, for example *Tube B (CH2) gives 13 % less AC current at 26 W: a weak or mismatched
  tube*. The figure is how much less AC current the weaker tube gives than the stronger one, the
same whichever channel holds it. Within 5 % reads as a match, 5–10 % as fair, more as a warning.
- A phase error above 5° is flagged, and so is an H2 of the difference current above 2 % at
  the middle step.
- A DC difference above 10 % of the idle current, and a mean current that falls more than 15 %.
- A rise of the mean currents (normal for class AB), and the class-A limit.
- The last line says which power estimate was used.

**Live trim** drives the amplifier to the *Live trim at* power (at most Max. output power) and
repeats that step until Stop. It starts at the lower of the start power and the Live-trim power,
so a start power left high is never driven first. A reading more than 10 % above the Live-trim
power lowers the drive to it. Large figures show H2 of the difference current, with the lowest
reading of this trim, the DC imbalance and the AC balance. Turn the AC-balance pot for minimum
H2. The difference current is what the output transformer passes on, so its H2 is the mismatch
that reaches the load: trim for minimum H2 under drive, not for equal idle currents (Cocking).

**Accuracy.** 16 bit is ample. The CH1/CH2 front-end mismatch of the HS3 (about 0.09 dB and
0.3°) adds about 1 % and 0.3° to the balance. The sense-resistor tolerance goes 1 : 1 into it,
and the cathode current includes the screen current. **Export CSV** writes the idle currents,
the setup and one row per step (the Live-trim reading marked).

## 13. Output impedance tab

![Output impedance tab](screenshots/output_impedance.png)

*Screenshot: Simulate, Left by injection and Right with two loads (8 and 16 Ω), one after the
other (a simulated tube amplifier: 1 / 1.4 Ω mid-band, rising at both ends), and the predicted
response on the typical two-way speaker model.*

The output impedance Zout of one amplifier channel against frequency, and its **damping
factor** DF = nominal load ÷ |Zout|, by **injection** (recommended) or with **two loads**; and,
from it, the response the amplifier would have on a real **speaker**. Low Zout keeps the loudspeaker's response close to its
design; a tube amplifier has 0.5–3 Ω (DF 3–16) with feedback and several ohms without. Zout
rises where the feedback falls off: at low frequencies (coupling capacitors, transformer primary
inductance) and at high frequencies (leakage inductance).

### Wiring, injection (one channel at a time)
```
AWG ─┬────────────────► CH1          generator side
     └── Rs ──┬───────► CH2          amplifier output
              ├── amplifier output (+)
              └── dummy load ── ground (amplifier output −)
```
- The amplifier is **on**, with its **input shorted** (a shorting plug, or the volume at zero
  with the input terminated), and its **dummy load connected**.
- **Rs** is a 10–47 Ω resistor of 1 W or more; measure it with a multimeter and enter the value.
- Not for bridged (BTL) or floating outputs: the output's − terminal must be ground.

The generator pushes a small current through Rs into the output: 2 V pk through 22 Ω into an
8 Ω load is about 87 mA pk (some 80 mV at the output), harmless for the amplifier. Rs is at
least 10 Ω and the amplitude at most 0.1 A pk × Rs (e.g. 2.2 V pk with 22 Ω): Start refuses a
higher amplitude and the worker clamps to that limit.

### Wiring, two loads (one channel at a time)
```
AWG ─┬────────────────► CH1          amplifier input
     └──► amplifier input
amplifier output ──┬──► CH2
                   └── R1, later R2 ── ground
```
The amplifier is driven at its input (a small level: 0.1 V pk default, so the output stays far
below clipping on both loads) and its output measured on load **R1**. Then the generator is
switched off and a message asks you to change the load to **R2**; click OK and the same sweep
runs again. Use two loads a factor 2 apart (8 and 16 Ω, or 4 and 8 Ω): a tube amplifier must
not run open with signal. *R2* = *none (open)* is therefore accepted only at or below 0.25 V
pk; above it Start refuses the sweep, because the generator is restarted into the open output
for the second sweep. In this mode R1 must be at least 2 Ω; the amplitude is capped at the
smallest of 1.0 V pk and the level that keeps the output below Max. output power into the lower
of R1 and R2 (assuming a gain of ×20; sweep 2 drives R2 at the same amplitude), Start refuses a
higher level (it drives the amplifier input directly), and an R2 below a quarter of R1 is
refused as a near short. This is how many audio analyzers do it; it needs no series resistor,
but the amplifier's gain must not drift between the two sweeps, and it is less precise for a
very low Zout (the two outputs then differ little; the status line warns when they hardly
differ at all — load not changed?). During the sweep the measured output of every measurement
is checked against Max. output power (v2²/(2·R1) on R1 and, in sweep 1, the same output on R2),
so an amplifier with more gain than ×20 is overdriven for one measurement at most at that
frequency, whatever the Averages. One measurement is one capture with its range setting. This
check reads the output on CH2: in sweep 1, until CH2 has shown the output, a measurement
without a signal on CH2 stops the sweep at once (*No signal at CH2*). Above it the generator is
lowered to fit and the point is measured again; the status line says so and gives the Amplitude
to use. If even 0.01 V pk would be too much, or the output is still above it after three
lowerings, the sweep stops with a message.
### Settings
| Setting | Meaning |
|---|---|
| Method | *Injection (series resistor)* or *Two loads* |
| Channel | Left or Right: which stored curve this sweep replaces. Measure Left, rewire, measure Right: both stay on the plot (each may use its own method) |
| Series resistor Rs | Injection: the measured value of Rs, at least 10 Ω; the result scales with it |
| Dummy load | Injection: the measured load on the output during the measurement (0 = none). It is taken out of the result, so Zout is the amplifier alone |
| Load R1 / R2 | Two loads: the measured values of the two loads (R1 at least 2 Ω; R2 0 = none, open, only at ≤ 0.25 V pk; R2 at least a quarter of R1) |
| Start / Stop frequency | Default 20 Hz – 100 kHz (1 Hz – 2 MHz possible) |
| Points / decade | Default 6 |
| Amplitude | Generator level, default 2 V pk for injection, 0.1 V pk for two loads (each method keeps its own; limited on the Amplifier tab; injection at most 0.1 × Rs, two loads at most 1.0 V pk and sqrt(2·Max. output power·min(R1, R2))/20; lowered during the sweep if the measured output is above Max. output power) |
| Averages | Measurements averaged per frequency (complex). The amplifier's own noise is at the output too: average more if the curve is noisy (hum does not average out: see below) |
| Resolution | 14 bit (default) up to 3.125 MSa/s |

### How it measures
At each frequency the Bode transfer measurement ([section 8](#8-bode-plot-tab)) gives H = V2 /
V1 as a complex number, with the mains-hum terms fitted away. A point on a mains harmonic is
measured about 2 to 30 Hz beside it, as in the Crosstalk tab ([section 14](#14-crosstalk-tab)); the
Result box names it. The current into the output is (V1 − V2) / Rs, so the impedance at the
output node is Z = Rs·H / (1 − H): the amplifier's Zout in parallel with the load. Taking the
load out, Zout = 1 / (1/Z − 1/R<sub>load</sub>). Zout is complex: its phase is negative where
it behaves like a capacitance and positive where it rises with an inductance (leakage
inductance at high frequencies).

With two loads the outputs H1 (on R1) and H2 (on R2), both relative to the input on CH1, give
Zout = (H2 − H1) / (H1/R1 − H2/R2), complex as well: the amplifier is a source E behind Zout,
so H = E·R / (R + Zout) on each load.

Zout reads **open** (no point plotted) when it cannot be measured: Zout more than 20 × the load
(amplifier off or not connected), or hardly any current flowing (CH2 straight on the generator).
A CH2 signal below 2 × 10⁻⁵ of CH1 (dead channel, swapped or disconnected probe) is reported as
*no signal at CH2* instead of a near-zero Zout. A dead CH1 (probe off, generator not connected)
is reported as *no signal at CH1*: those points are left out of the plot and summary, the status
line counts them, and the CSV marks them "no CH1 signal". With two loads, where CH2 is the
amplifier output, the CH2 limit is 10⁻³ of CH1 in both sweeps. When CH2 has no signal at the
first measurement of sweep 1, the sweep stops at once, because Max. output power cannot be
checked without it. If CH1 is dead too at that measurement, CH2 is compared with the generator
level instead. If CH2 is lost later in the sweep, those points are marked *no signal at CH2*.
When no point of sweep 1 has a CH2 signal, the measurement stops before the load swap.
If every point reads open the status line says so.

### Results
- **Plot**: |Zout| (log) and its phase against frequency, Left and Right.
- **Result** box per channel: how it was measured, Zout and DF at 20 Hz, 1 kHz and 20 kHz, the
  range over 20 Hz – 20 kHz, and Right / Left at 1 kHz. DF uses the nominal load of the
  Amplifier tab.
- The cursor line under the plot reads both channels at the nearest point.
- **Save CSV…**: each channel's own settings (method, Rs and load, or R1 and R2), then per
  channel and frequency |Zout|, phase, DF, the node impedance, H (and H1 for two loads), the
  levels, and the speaker response when a speaker is chosen.

### On a speaker
A loudspeaker's impedance is far from the nominal 8 Ω: 30–50 Ω at the bass resonance, a few
ohms in between, rising at high frequencies. With the amplifier's Zout in series, the level on
the speaker follows that impedance. **On a speaker** gives the predicted response: the level on
the speaker relative to the level on the nominal resistive load (the load the Bode plot and the
other tabs measure on), 20·log|Zs/(Zs + Zout)| − 20·log|R/(R + Zout)|, as a third plot, its
range in the Result box and a column in the CSV.
- **Typical 2-way 8 Ω (model)**: 6 Ω voice coil, bass resonance at 45 Hz (≈ 45 Ω), a crossover
  bump near 2.5 kHz.
- **From file…**: a speaker impedance measurement — frequency (Hz, or kHz when the header
  or a header line above it says so, also in other languages), |Z| and phase per line (.zma,
  .txt or .csv as REW, ARTA, LIMP, DATS and others write them; spaces, tabs, commas or
  semicolons; decimal points or decimal commas, thousands grouped with a space, `'` or `’`
  (`20.000` is 20 unless the file's numbers use decimal commas; `1,000` is 1000 in a file
  written with decimal points; decided from the data lines only); header, date and comment
  lines are skipped, in UTF-8, UTF-16 or the Windows code page; quoted comma-separated rows
  such as `"1,000","6.1"` are read). Without a phase column the phase is taken as 0° and the
  status line says the prediction is only approximate. Rows that could not be read as numbers
  are counted in the status line. Both can stand there at once. A new *Load* on the Amplifier
  tab moves the *On a speaker* curve too.

The choice is saved with the settings (a file by its path): if the file has moved, loading the
settings says so and the prediction stays off.

With 1 Ω Zout and a typical speaker the response varies by about ±0.7 dB; with 3 Ω (a tube
amplifier with little feedback) several dB — audible as a bass and treble lift.

To check the set-up, measure a known resistor instead of the amplifier (for example 1 or 2.2 Ω,
*Dummy load* 0): the reading should match its value. A sweep of 23 points takes about 15 s.

## 14. Crosstalk tab

![Crosstalk tab](screenshots/crosstalk.png)

*Screenshot: Simulate, both directions and the HS3 floor (a simulated tube amplifier: shared
power supply at low frequencies, capacitive coupling rising at high frequencies).*

How much of the signal of one channel appears at the output of the other, against frequency.
Tube amplifiers typically reach −50…−70 dB at 1 kHz. Crosstalk rising towards low frequencies
comes through the shared power supply (B+ decoupling); rising 6 dB per octave towards high
frequencies it is capacitive (wiring, volume pot, shared ground).

### Wiring (one direction at a time)
- Generator to the input of the **driven** channel; the other input **shorted** (shorting plug).
- Dummy loads on **both** outputs.
- The driven output to **CH1**, the other output to **CH2**.
- For the **HS3 floor**: generator straight to CH1, CH2 shorted at its BNC (or on a dummy load
  with nothing driving it). This is the limit of the measurement: crosstalk inside the HS3 and
  its cables.

### Settings
| Setting | Meaning |
|---|---|
| Direction | Left → Right, Right → Left or HS3 floor: which stored curve this sweep replaces. All three stay on the plot |
| Output power | Power of the driven channel into its load (default 1 W). The tab first measures the gain at 1 kHz with 50 mV pk from the generator (less when Max. output power is below about 3 W into 8 Ω, so that a gain of up to 100 cannot pass it) and sets the generator from it; at each frequency the driven output is measured and the generator re-levelled when it is more than ±0.5 dB off (the gain falls at the band edges): at most 2× per step, up to the generator limit and never above the level that gives Max. output power at the gain just measured. Each new frequency starts at the level of the one before, but never above the level that gives Max. output power at the highest gain measured so far, so a level raised in a roll-off is not carried on to where the gain rises again. A capture whose driven output reads more than 5 % above Max. output power (the 50 mV gain probe included) is not used: the generator is lowered at once and the point, or the gain, measured again. If the output stays above it, the sweep stops with *… above the max. output power …* and the generator goes off. If CH1 reads nothing, or less than a tenth of the target level, the sweep stops with *No signal on CH1* and the generator goes off. Limited by *Max. output power* and the generator limit on the Amplifier tab; the status line warns when points stay more than 1 dB below the power and names what held them there: the generator limit when the generator was at it (*generator limit where the gain falls*: raise the generator limit or lower the power), Max. output power when the output was at it, otherwise the re-levelling itself. The re-levelling changes the level at most 2× per step and twice per point, so where the gain falls steeply (for example the first point of a sweep that starts deep in a low-frequency roll-off) it may not catch up although the generator is below its limit; the crosstalk there is then measured at a lower power, and raising the generator limit does not change it |
| Start / Stop frequency | Default 20 Hz – 20 kHz |
| Points / decade | Default 6 |
| Averages | Measurements averaged per frequency (complex), default 4. Noise falls with √averages |
| Resolution | 14 bit (default) up to 3.125 MSa/s |

### How it measures
At each frequency the Bode transfer measurement ([section 8](#8-bode-plot-tab)) gives V(CH2) /
V(CH1) as a complex number: a sine fit at the test frequency, with the mains-hum lines fitted
away. That is synchronous detection, so the noise of the undriven channel, which is far larger
than the crosstalk, averages out. Hum exactly at the test frequency does not: the generator and
the mains both run on, so it keeps the same phase in every capture and would read as crosstalk.
A point on or close to a harmonic of the mains (50 or 60 Hz, set on the Amplifier tab) is
therefore measured a little beside it, 1.4 lines of the record away, where the hum can be
fitted: 200 Hz becomes 193 Hz, 100 Hz 96.5 Hz (HS3 at 14 bit, 50 Hz mains; Simulate, with other
sample rates, 187 and 93 Hz; the last point of a sweep moves up instead). The plot, the cursor
and the CSV give the frequency really used, and the Result box lists the moved points (*Moved
off the mains hum: 200 → 193 Hz*). Above about 600 to 800 Hz, depending on the resolution
(500 Hz in Simulate), the harmonics are too close together for that and hum is small: points
there stay. The readings of a point are averaged as complex numbers and their scatter gives the
point's noise. A point not clearly above it is drawn as **▽**, an upper limit: the reading plus
k standard errors ("< −95 dB"). "Clearly" depends on the number of readings, because the
scatter is estimated from the same readings: 4.9 standard errors with 4, 3.3 with 8, about
2.6 with many, so that about 1 noise point in 740 reads as measured (with 2 readings it is
27 SE: use 4 or more). If the generator limit holds the level below the output power, the
status line ends with "⚠ generator limit: … instead of …" (in a sequence the step is marked
*check*). A lowered generator limit or Max. output power is adopted at once and a running sweep
re-measures the current point at the new level. A lowered Max. output power sets the generator
to the level that gives the new output at the gain measured at the current frequency (a gain
peak included). A level the generator limit already holds below that is kept. The generator is
never raised. Before the first capture at a frequency it uses the level for the new output at
the highest gain seen so far, if that is lower, and never above Max. output power at that gain.
A change of the Amplifier tab's Load while a sweep runs stops the sweep with a message ("load
changed from … to …"), so the measured load and the powers belong together (the CSV header
gives the load the sweep was measured at).

### Results
- **Plot**: crosstalk (dB) against frequency, Left → Right, Right → Left and the HS3 floor
  (dashed); ▽ = in the noise.
- **Result** box per direction: power and gain, crosstalk at 100 Hz, 1 kHz and 10 kHz, and the
  worst value in 20 Hz – 20 kHz. A warning when a direction is within 10 dB of the HS3 floor.
- **Save CSV…**: per direction and frequency the power and generator level used there,
  crosstalk, phase, measured or upper limit, the standard error and the driven level. The
  header gives the load the sweep was measured at.

The phase tells the path: near +90° capacitive coupling, near 0° or 180° a shared resistance
(ground or supply). A sweep of 19 points with 4 averages takes about half a minute.

## 15. FFT tab

![THD](screenshots/thd.png)

### Settings
- **Signal source**: *Internal generator* (waveform sine/square/triangle, frequency, amplitude)
  or *External signal* (generator off, checked at the start; fundamental found automatically,
  optional hint). Without a hint the search starts at the fastest rate and takes a peak only
  when it holds at least a quarter of the signal's AC power, so a low tone (30–90 Hz) hidden
  near DC at that rate is found at a lower rate instead of a noise peak far up; with no tone at
  all it stops with *Could not find a fundamental*. In *Continuous* a source whose frequency
  drifts is followed; when it goes to another frequency, the tone is looked for again, with the
  rate and the range for it (the status says *The source has another frequency*). When the
  source is off, the status says *⚠ no clear fundamental near …: is the source on? These
  readings are noise*, and the tone is found again when it comes back. A line that holds less
  than a quarter of the AC power, such as a small tone in hum at the hint you typed, is
  measured with *⚠ … is that the fundamental?*. A line that was already there beside the
  signal, such as hum, is not taken for the signal when that is switched off or turned down
  below it: the message then names the line (*… was there before (hum?)*). When the run starts
  on hum, or the only line left is a mains harmonic, look at its frequency (*⚠ … is a mains
  harmonic: is the source on, or is this hum?* where a signal was measured before). Other
  messages: *nothing near the hint … : measured at …*, and *the source's frequency keeps
  changing* for a sweep or a dial being turned (the readings are not of a steady tone). With
  *CH1 + CH2* the frequency comes from CH1, or from CH2 when only CH2 has a clear tone (*no
  clear fundamental at CH1: measured at the … of CH2*), also when CH1 has only hum.
- **Input**: channel — **CH1**, **CH2** or **CH1 + CH2** (both captured together and analysed
  separately) — range (*Auto* picks, per channel, the smallest range that does not clip, or a
  fixed value), coupling.
- **Analysis**: number of harmonics (default 10), averages (power spectra averaged, default 4),
  record length, window (Blackman-Harris 7-term by default; 4-term and Hann available),
  optional THD+N bandwidth (e.g. `20k`) and **THD+N low edge** (default 20 Hz). With 20 Hz,
  mains hum (50 / 100 Hz) counts in THD+N and SNR; set `400` to leave hum out (the classic
  400 Hz high-pass). The THD+N tile shows the band actually used; a short record can't reach a
  low edge of 20 Hz (then the tile says so). The bandwidth must lie above the fundamental and
  the low edge below it, otherwise you get a message.
- **Window**: only Blackman-Harris 7-term reaches the HS3's dynamic range. With 4-term
  (about −100 dB) or Hann (about −55 dB) the window's own leakage can dominate the noise: THD+N
  is then shown grey as "< x" and SINAD, ENOB and SNR as "> x" (limits), with a note in the
  status line. THD is not affected.
- The default test frequency is **997 Hz**, not 1 kHz: 1 kHz is a multiple of 50 Hz, so
  rectifier buzz (100, 200 … Hz) would land on the fundamental and harmonics.
- **Sampling**: *Automatic* chooses the highest resolution whose sample rate keeps the top
  harmonic below 80 % of Nyquist (16 bit for low frequencies, 14 or 12 bit higher up), and
  makes the record longer than set (up to 128 k points) until the bins are at most 2 Hz wide.
  The chosen resolution, rate, points and bin width are shown; you can override them. A sample
rate of 0 is refused (the preview says *Invalid sample rate*), and a fundamental hint of 0 is
treated as empty, and a hint above the fastest sample rate's Nyquist (5 MHz) is refused; in
manual sampling the preview's "harmonics below Nyquist" uses the resolution's maximum rate
(16 bit with 1 MHz typed: H2–H9, not H50). A ⚠
  appears when the part counted as each tone (about ±8 bins with Blackman-Harris 7) is wider
  than ±40 Hz: mains sidebands at ±50 / 100 Hz would then count as part of the fundamental or
  harmonic. Use a longer record or a lower rate.

### Buttons
**Measure** (one averaged measurement), **Continuous** (repeat until stopped), **Stop**,
**Export CSV…** (summary and harmonics table, with the settings the result was measured with
and which readings are limits; in `Documents\HandyAudioAnalyzer` the first time, then the last
folder used). A Start checks whether the HS3 is free and only then clears the previous result;
a run that fails, or a Stop before the first result, leaves the tiles, table and spectrum empty
and Export CSV disabled. A result that arrives after Stop does not replace "Stopped".

### Results
- Tiles: **THD** (% and dB, with the estimated noise floor), **THD+N** (with its bandwidth),
  **SINAD** (with ENOB), **SNR**, **fundamental** (frequency, V rms and the power into the
  load set on the [Amplifier tab](#5-amplifier-tab)). With two channels each
  tile shows one line per channel, in the channel's colour. A clipped channel shows **⚠** in
  the tiles ("CLIPPED: not valid") and a warning in the status line. The status line also
  warns when a channel's output power or THD is above the Amplifier tab's limits.
- **H2 (lowest held)** tile: the second harmonic in % (and dBc) with the **lowest** H2 of each
  channel since Start (min-hold), for trimming a push-pull amplifier's AC balance, or a DC
  balance pot, to minimum H2 in Continuous mode. **Reset H2 min** (next to *Mark mains
  lines*) holds again from the result shown, e.g. after changing the level. A clipped capture
  is not counted; an H2 below the noise is held as an upper limit (*lowest &lt; …*).
- **Hum & supply** tile: the hum lines found above the noise in total (V rms and dBc), the two
  strongest of them (dBV), and the strongest supply sideband pair (dBc). The tooltip lists every
  line and the mains frequency (see [Mains lines](#mains-lines-in-the-spectrum) below).
- Spectrum in dBV or dBc, linear or log frequency axis, harmonics marked and numbered; with
  **Mark mains lines** also the hum lines and supply sidebands.
- Harmonics bar chart (dBc; two channels side by side per order), table (channel, order,
  frequency, V rms, dBc, %; with two channels the rows alternate per order: CH1 fund., CH2
  fund., CH1 H2, CH2 H2, CH1 H3 …) and a time view of four periods. A harmonic that lies
  above the band or Nyquist shows "–" in its value columns; the reason ("above bandwidth",
  "above Nyquist") is in the tooltip.
- **Harmonics and THD are noise-corrected**: the noise expected within each harmonic's lobe
  (from the noise density next to it) is subtracted. A harmonic not clearly above the
  noise is shown grey as "< value", an upper limit; so is THD when the harmonics together are
  not clearly above their noise. "Clearly" is the 3 σ point (0.135 %) of the noise power summed
  over a lobe, which is skewed, not Gaussian, and includes the error of the noise estimate
  itself: in pure noise about 0.1 % of harmonics read "measured" (1.8 % with a Gaussian 3 σ).
  Spread and skew follow from the window: neighbouring bins of a windowed spectrum are
  correlated, which the test takes into account. The THD tile names the harmonics
  actually included, e.g. "H2–H4 of H10"; with no harmonic inside the band (a high fundamental,
  a low bandwidth) THD shows "–" and the CSV says so.
- A harmonic counts whole in THD and THD+N when its centre lies at or below the bandwidth's
  upper edge, and not at all when above it. A harmonic just below Nyquist counts with the part
  of its lobe below Nyquist (the part above folds back onto the same bins, so the sum is still
  the whole harmonic) down to 3 bins from Nyquist; closer it is "at Nyquist", above it "above
  Nyquist" — reported as unavailable, never aliased.

### Mains lines in the spectrum
Every measurement also looks for mains in the spectrum, with the mains frequency set on the
[Amplifier tab](#5-amplifier-tab):
- **Hum lines** at 1 … 10 × mains (50, 100, 150 … Hz), marked with an orange ▲ and labelled in
  Hz. As on the [Hum & noise tab](#20-hum--noise-tab): 50 Hz points to heaters, a ground loop
  or magnetic coupling, 100 Hz to rectifier ripple and B+ filtering, 150 / 250 Hz to a
  transformer's field. The mains frequency is measured from the strongest of the first three
  lines (the mains is not locked to the HS3's clock); without a line it stays nominal.
- **Supply sidebands** at f0 ± 1 … 3 × mains, marked with an orange ▼ and labelled −100 / +100
  (Hz from the fundamental). They come from ripple on the supply modulating the signal: a
  tired filter capacitor, a sagging B+ or a heater-to-cathode problem. They are given in dBc;
  sidebands at ±100 Hz with hum at 100 Hz point to B+ ripple.
- Each line is the power in its lobe less the noise expected there, estimated from the bins on
  either side of it (the HS3's own noise rises steeply below a few hundred Hz, so a wider
  estimate would call that rise hum). Only lines clearly above the noise are marked: with all
  16 lines tested together, noise alone shows a false line in about 1–4 % of the captures. The
  others are upper limits in the tooltip and the CSV. Under 50 µV of noise, a 100 Hz line is
  found down to about −110 dBV.
- **The HS3's own floor**: in loop-back (generator straight to the inputs, 997 Hz, 0.5 V pk) the
  HS3 shows no hum line but supply sidebands at f0 ± 100 Hz of about −93 dBc on both channels,
  from the instrument itself (generator or input, on USB power). An amplifier's sidebands near
  that level are not its own; the screenshot above shows them.
- A line on the fundamental or a harmonic (e.g. 100 Hz with a 100 Hz test tone) can't be told
  apart and is reported as such. With f0 close to a multiple of the mains (997 Hz is 3 Hz from
  20 × 50 Hz) each sideband lies within the lobe of a higher mains harmonic and may include it;
  the tooltip says so. For the hum lines alone, with no signal, use the Hum & noise tab.
- The CSV export has a *Mains* section per channel (frequency, V rms, dBV, dBc and whether it is
  measured or an upper limit). The simulator can add hum (**Simulation → Hum**): that level at
  2 × mains, 30 % at mains, 20 % at 3 × mains, and the same ripple modulating the signal.

### Two channels: two level axes
With **CH1 + CH2**, CH1 uses the **left** level axis and CH2 the **right** one, each in its
channel's colour (dark theme: CH1 yellow, CH2 cyan; light theme: blue and red). The two axes are
independent:
- **Scroll or drag on the left axis** to zoom or shift CH1 only; on the **right axis** for CH2
  only.
- Inside the plot the mouse zooms and pans the **frequency** axis (both channels together).
- **Fit Y** auto-scales both level axes again.
- The cursor read-out below the plot shows both channels' levels at the mouse position.

### Reference spectra
Above the spectrum there is one reference slot per channel:

| Control | Function |
|---|---|
| Colour swatch | Click to choose the reference colour |
| Checkbox | Show / hide the reference (labelled with the time it was stored) |
| **Store** | Keep the channel's current spectrum as its reference |
| **⋯** menu | **Load CSV…**, **Export CSV…**, **Clear** |

References are drawn dashed, behind the live spectrum, on their channel's axis. They follow the
dBV / dBc and log-axis settings (dBc is relative to the reference's own fundamental), so you
can compare a new measurement with an earlier one directly. A reference stored with another
bin width or window gets "⚠ floor ±x dB" in its label (details in the tooltip): its tones still
compare directly, its noise floor does not.

*Export CSV* saves the reference with everything needed to compare it later: the whole spectrum
in dBV, its fundamental, sample rate, record length, bin width and window, the channel, the
time it was stored, and the device and notes of the Amplifier tab at that time. *Load CSV*
reads it back into either slot, so the left channel's file can be laid over the right channel.
The slot then shows the file's name (after *(simulated)* if it was measured in Simulate), and
the tooltip says what it is. A file replaces what is in the slot without asking.

A file that a spreadsheet has saved again is still read, also with decimal commas or grouped
thousands. If its numbers can't be read for certain (a spreadsheet with a decimal comma turns
`48828.125` into 48828125), the program says so and the slot keeps what it had.

Files of other programs load too if they have a frequency (Hz, kHz or MHz) and a level column
in dB, separated by commas, semicolons, tabs or spaces, with or without column names (also
`frequency_hz` and `level_dbv`, as this program writes them, without its other lines). In a
file separated by spaces whose names have several words, a unit in brackets after every name
tells the columns apart; without those the first two columns are taken, with the first dB unit
in the names, and a file with a phase before the level is refused. Levels in dBu, dBmV and dBµV
are converted to dBV; every other dB unit (dB, dBFS, dBc …) is taken as dBV as it is, and the
highest line as the fundamental. Their bin width is not known, so there is no *⚠ floor*
warning; the tooltip says that the noise floor may not compare. With several level columns, one
in dB is taken before one in another unit. This program's other CSV files (also the one from
this tab's own *Export CSV…* button, which holds the harmonics) and levels in volts (also V
peak and Vss), watts, percent or pascal are refused with a message.

### Cursors
The buttons at the right of the reference slots work as on the
[Oscilloscope](#7-oscilloscope-tab): **CH1 Y-cursor** and **CH2 Y-cursor** place two horizontal
lines on that channel's level axis and show both levels and their difference in the units shown
(dBV or dBc), e.g. a harmonic against the fundamental, or the noise floor before and after a
change. With two channels CH2's pair is on the right-hand axis; a button is off while its
channel is not measured (before the first result it follows the Channel selection). Changing dBV / dBc or the channels takes the pairs away. The
**X-cursor** draws two white vertical lines and shows f1, f2, **Δf** (e.g. the spacing of the
mains sidebands around a tone) and f2/f1; the lines keep their frequencies when the log axis is
switched on or off. The values are read below the spectrum.

Definitions: THD = √(V₂² + … + V_N²) / V₁, with noise-corrected harmonics. THD+N includes everything except the fundamental and
DC within the analysis bandwidth. SNR excludes the harmonics.

### Typical results (generator → CH1 directly, 1 V peak, 4 averages)
| Signal | THD | THD+N |
|---|---|---|
| 1 kHz sine | 0.030 % (−70.4 dB) | 0.056 % |
| 10 kHz sine | 0.029 % (−70.8 dB) | 0.084 % |
| 100 kHz sine | 0.034 % (−69.4 dB) | 0.104 % |
| 1 kHz square | 42.80 % (theory 42.88 % for H2–H10) | |
| 1 kHz triangle | 12.04 % (theory 12.05 %) | |

(Measured before the noise correction; near the floor THD now reads slightly lower.)

THD+N rises with frequency mostly because the analysis bandwidth grows; set a fixed THD+N
bandwidth to compare like with like.

## 16. THD vs power tab

![THD vs power tab](screenshots/thd_vs_power.png)

Distortion of both channels against their output power: the curve that shows where a tube
amplifier starts to compress and clip, how its H2 and H3 grow, and its power at 1, 3, 5 and 10 %
THD. Wiring as for the gain test: generator to both inputs (T-piece), each output on its load
to CH1 / CH2. The load and the limits come from the [Amplifier tab](#5-amplifier-tab).

### Settings
| Setting | Meaning |
|---|---|
| Mode | **THD vs power sweep** (this section), **Dynamic headroom (IHF tone burst)** ([below](#dynamic-headroom-ihf-tone-burst)) or **B+ sag (supply under load)** ([below](#b-sag-supply-under-load)) |
| Frequencies | One or more test frequencies, comma separated: `997`, or `997, 43, 23` for output-transformer saturation at low frequency. 997 / 43 / 23 Hz rather than 1000 / 40 / 20 Hz: their harmonics miss the mains hum lines |
| Channels | CH1 + CH2, CH1 or CH2 |
| Start power | First output power (default 10 mW); the sweep levels the generator to it first (smaller generator steps on the way are not shown, unless the sweep ends on one) |
| Steps / decade | Power steps (6: 10, 15, 22, 32, 46, 68, 100 mW …) |
| Harmonics | Highest harmonic in THD (default H10) |
| Averages | Captures per point (power average) |
| THD+N band high | Upper band edge for THD and THD+N (default 20 kHz; the low edge is 20 Hz, or half the test frequency below 40 Hz). At least three times the highest test frequency: 10 kHz needs 30 kHz |
| Show | Curves of THD (thick), THD+N (dashed), H2 (dotted), H3 (dash-dot); **Gain compression** shows or hides the [lower plot](#gain-compression) |

### How it measures
For each frequency it first measures the gain at 10 mV (or at the generator limit, if that is
lower). With a very low Max. output power (below 0.13 W into 8 Ω) this first level is lower, so
that a gain of up to 100 cannot pass the limit with it. If it does give more than the limit, it
goes down at once and the gain is read again. From the second frequency on the gain already
known sets it. A gain below 0.1 there means no working amplifier (off, on standby, still
warming up, volume at zero): the sweep stops with *Hardly any signal* instead of driving the
generator to its limit. Then it steps the **output power**: the generator level for each step
is worked out from the gain at the previous one, so the steps stay even when the amplifier
compresses; it never rises more than 4× (12 dB) from one step to the next. After every level
change it waits 0.3 s plus 5 periods, ranges the inputs (taking one more capture at the final
range after auto-ranging) and analyses both channels (as in the [FFT tab](#15-fft-tab));
clipping is judged against the range each capture was taken at. The x axis is each channel's
own power, V<sub>rms</sub>² / R. Near the power limit, the next step is aimed at the limit
itself, using the gain just measured. A compressing amplifier can land short, so the step is
repeated until a point is within 5 % of the limit, at most three times. If it still falls
short, the ramp ends with *power limit: reached only X W*. If the gain has been rising with the
level, the step aims at 97 % of the limit instead, and near the limit the power rises at most
1.5× per step (after one step to about 65 % of the limit if the last point is lower). A point
then lands no more than 5 % above the limit unless the gain rises by more than about 12 % for
each doubling of the drive.

The sweep of a frequency ends at the first of:
- THD of a channel above **Max. THD** (Amplifier tab, default 10 %);
- output power at **Max. output power** (default 15 W; within 5 % of it, or *reached only X W*
  after three tries aimed at it). An output more than 5 % above it is no normal end: *⚠ output
  23 W above the max. output power*. The whole run ends there, without the other test
  frequencies, and so does a test sequence, also when the same point is above Max. THD or the
  other channel has no signal. The same goes for THD vs frequency;
- the **generator limit** (the next step would need more);
- an input clipping (output beyond ±80 V);
- **no THD** on any channel: no harmonic lies in the THD+N band, so the THD limit could not
  protect the amplifier (*no THD at …: ramp stopped*);
- **no signal** on a channel: its output is below 1 % of the other channel's, or of what the
  drive and the gain just measured imply (lead off, dead channel): *No signal on CH1 (check the
  wiring)*. That channel's point is left out, and from the 10 mV gain measurement on the
  generator is not turned up;
- the **output no longer follows the drive**: two steps in a row that asked for at least 1.2×
  the power raised it by less than a tenth of that in dB (an output stage or limiter at its end
  while THD is still under Max. THD): *output no longer follows the drive at X W*.

**Start** refuses a test frequency whose 3rd harmonic is above **THD+N band high** (e.g. 10 kHz
with the default 20 kHz band) and says what band to set: a push-pull amplifier clips mostly in
the 3rd harmonic, and without it Max. THD could not stop the sweep; a band narrower than the
lowest analysis bin (e.g. below about 48 Hz at 20 kHz) is refused too, since it would contain
no noise bins. At low frequencies the sample rate is raised to twice the band, with a longer
record, so THD+N covers the whole band; where even the longest record (131 072) does not allow
it (below about 20 Hz with a 20 kHz band) the acquisition line says *THD+N band only …*, and
the CSV's `thdn_band_hz` column gives the band used at every point.

Then it goes on with the next frequency (except after too high an output), starting again at
10 mV. **Stop** or **Stop all** (F12) ends it at once; the generator is ramped down. Leaving
the tab stops the sweep too: it drives the amplifier hard, so it never runs unattended.

### Results
- **Plot**: distortion (%) against output power, log–log, with dashed marks at 1, 3, 5 and 10 %.
  Colour = channel, symbol = frequency (● ■ ▼ …), line style = quantity; the key is under *Show*.
- **Power at 1 / 3 / 5 / 10 % THD** per frequency and channel, interpolated between the two
  points around the level ("> x" when not reached: x is the highest power at which THD was seen
  to be below the level; "clipped" when no such power is left because the points clipped the
  HS3's input, "< start" when THD is above the level at every point, "noise" when the noise hid
  the harmonics at every point that could tell). A point that clipped the HS3's input is left
  out here, and so is a THD that is only an upper limit above the level: the THD itself may lie
  below it. When the output falls as THD passes the level (an amplifier that blocks when
  overdriven), it is the power of the last point below the level.
- **Table** per point and channel: generator and output V rms, power, THD, THD+N, H2, H3, H2/H3
  in dB, and the input range (⚠ = clipped). '–' where there is no value (a harmonic under the
  noise, or none in the band), '<' before a THD that is only an upper limit (not above the
  noise).
- **Lower plot** and the columns **P −0.5 dB** and **P −1 dB**: see
  [Gain compression](#gain-compression).
- **Export CSV…**: all points (with the gain and its change in dB) and the table of powers at the
  THD levels and at 0.1, 0.5, 1 and 3 dB of compression, with the small-signal gain, and the
  generator level and THD at 1 dB.

On the HS3 in loop-back (generator straight to CH1 / CH2, 8 Ω set) the steps land within 2 % of
their target and THD reads 0.02–0.05 % from 10 mW to the generator's 12 V pk (≈ 9 W): the
generator's own H2, the floor of this measurement. A sweep at 997 Hz with 6 steps per decade
takes about half a minute.

### Gain compression

An amplifier loses gain as it runs out of swing. The lower plot shows how far the gain of each
channel has moved from its small-signal value, on the power axis of the distortion plot, with
marks at 0.1, 0.5, 1 and 3 dB below it. The table gives the output power at 0.5 and at 1 dB; the
latter is the usual *1 dB compression point* (P1dB). It needs no extra measurement.

- **Gain** is the output's fundamental divided by the **generator setting**. The input voltage is
  not measured: both inputs of the HS3 are on the outputs. A steady loading of the generator
  shifts the gain in dB (in the CSV) but cancels in the compression. A small error where the
  generator or an input changes its range does not cancel, so take the 0.1 dB mark (1 % in
  voltage) as a hint. A sweep in loop-back shows how flat the HS3 itself is.
- **Small-signal gain**: from the lowest points, at least three over at least 3 dB of drive,
  starting with the 10 mV measurement before the start power. A straight line of the gain against
  the power through them is followed back to no power, as the gain has already dropped a little
  at the start power (points within a factor of 4 in power: their median). If they differ by more
  than 0.15 dB there is nothing to compare with: the table says *not flat* and the curve is dashed.
  Lower the start power. If that does not help, look for hum at the test frequency or a bias that
  is too cold.
- The power at a mark is interpolated between the two points around it, where the gain first
  passes it. "> x" means not reached: the sweep stops at Max. THD or Max. output power and is not
  driven further for this. Plain clipping gives roughly 11 to 19 % THD at 3 dB, so the default
  limit of 10 % THD usually ends the sweep before it. "–" means too few points, "< start" that the
  gain is already that low at the first point. Nothing is interpolated across a point that
  clipped the HS3's input.
- A gain that rises before it falls (positive values) stays in the plot.

**Compression and THD together** hint at the cause. When the waveform is clipped evenly on both
sides, 0.5 dB of compression comes with about 2 % THD (soft) to 6 % (hard), and 1 dB with about 4
to 9 %. If the gain is 0.5 dB down while THD is still well below 2 %, the gain itself has dropped:
the supply sags or the bias shifts. [B+ sag](#b-sag-supply-under-load) shows the supply. A 1 dB
point at much lower power at 20 to 40 Hz than at 1 kHz points to the output transformer.

In simulation the 0.5 and 1 dB powers lie within 3 % of the simulated amplifier's own at 6 or more
steps per decade, and within 6 % at 2. Start at no more than a hundredth of the full power: a small
amplifier started at 1 W may have lost gain by then, and its 0.5 dB power can read up to 40 % off.

### Dynamic headroom (IHF tone burst)

![Dynamic headroom](screenshots/dynamic_headroom.png)

*Screenshot: Simulate. The simulated amplifier's supply sags with a time constant of 80 ms,
shared by both channels.*

A tube amplifier gives more power in a short burst than with a continuous sine: the
reservoir capacitors hold B+ up for a few tens of milliseconds before the rectifier and the
mains transformer let it sag. The ratio of the burst power to the continuous power, both at
the same clipping point, is the **dynamic headroom**:
10·log(P<sub>burst</sub> / P<sub>continuous</sub>) dB. A rectifier swap (a GZ34 for a 5U4,
or silicon diodes), other reservoir capacitors, or a weak mains transformer changes the two
powers and the gap between them. A stiff supply gives a high continuous power and little
headroom; a soft one gives more headroom and less continuous power.

Choose **Mode → Dynamic headroom (IHF tone burst)**. The wiring is that of the sweep:
generator to both inputs, each output on its load to CH1 / CH2. Both channels are driven at
once: they share the supply, as they do with music.

| Setting | Meaning |
|---|---|
| Channels | CH1 + CH2, CH1 or CH2 (both channels are driven in any case) |
| Frequency | The tone (default 1 kHz, as IHF; 500 Hz … 5 kHz, so a 20 ms burst holds at least 10 cycles) |
| Clipping at THD | 1 % (default), 3 % or 10 %: the THD at which the output counts as clipping |
| Also 50, 100, 200 ms bursts | Besides the IHF burst, longer ones for the supply's time constant (on by default) |
| Store as reference / Clear reference | Keep a result to compare, shown dashed and grey, with its powers, headroom and settings (THD threshold, load, tone) in the Result box (for example before a rectifier swap). *⚠ other settings* marks one whose settings differ from those of the result shown |

**The signal.** The IHF burst is 20 ms of the tone at the test level, then 480 ms of it at
−20 dB, repeated (the generator plays a 0.503 s buffer; the burst ends at a zero crossing, as
in the [Overload recovery](#overload-recovery)). The quiet part keeps the supply loaded the
way music does. The longer bursts run at 10 % duty: 50 ms every 0.5 s, 100 ms every 1 s,
200 ms every 2 s.

**How it measures.**
1. The gain, with a 50 mV pk tone (less with a Max. output power below 3 W into 8 Ω, see
   [Square & stability](#10-square--stability-tab)).
2. A **continuous sine**, stepped up in 2 dB steps from a twentieth of Max. output power until
   THD (H2 … H10, see below) reaches the threshold on every channel, with 2 s to settle at each
   level (the supply sags within about a second). The crossing is then narrowed by bisection to
   0.25 dB.
3. The **bursts**, each stepped up in 1 dB steps from 1 dB below the continuous crossing.
   Each level settles for three periods (at least 1.5 s), so the supply is in its rhythm of
   bursts, before a record of 1.34 s (2.68 s for the 200 ms burst) at 16 bit is taken. The
   record holds at least one whole burst wherever it starts. The burst is found from the
   peak-to-peak level of each cycle, and its THD and power are taken over its last 5 ms (at
   least 5 cycles, at most a third of the burst), ending 2 cycles before its end, where the
   supply has sagged most. The crossing is narrowed to 0.5 dB.

The power at the threshold is interpolated between the two levels around it, on log THD
against log power. THD comes from a least-squares fit of the tone and its harmonics over whole
cycles. All stages use the same harmonics, up to H10 as far as they lie below 22 kHz with the
longer bursts and 44 kHz without them (the 200 ms burst is recorded at half the sample rate):
H2 … H10 up to a tone of 2.1 kHz, H2 … H4 at 5 kHz. The CSV names them. The generator plays the
long bursts from few samples per second (131 kSa/s at 200 ms); the images of its steps are
fitted too and left out, and a tone that would have one right on a harmonic is moved by up to
3 % (never at the default 1 kHz).

**Limits.** The continuous sine is climbed to its first level, a twentieth of Max. output power,
with the gain read again at each step: an output stage biased too cold has far less gain at 50 mV
than at the working level. It goes up to Max. output power; the bursts up to **twice** it
(+3 dB): at 4–10 % duty their average power is small. A stage that reaches its cap, or the
generator limit, without clipping says so: *not reached up to 30 W (2 × Max. output power)*,
or *not reached: the generator limit came first*. Both channels get the same drive, so the louder
one reaches the cap first: for the other one the line gives the highest power it was measured at
(*not reached up to 4.7 W, the highest measured here: the other channel came to the limit first*).
It may clip just above that. Captures that clip the HS3's largest range
(over 80 V peak without a probe) are left out of the result, and the stage ends there: *not
reached: an HS3 input clipped first*. Use a 1:10 probe then. A capture more than 10 % above its
cap stops the run (a wrong gain). A lowered Max. output power or generator limit is followed at
once; the record being taken keeps the level it was driven with. A changed **Load** stops the
run (*load changed from 8 Ω to 4 Ω*), as in the sweep: powers into two loads give no headroom.
Start again. A channel with hardly any signal at the gain measurement is left out (*CH2: no
signal*). Where THD is above the threshold at low power already (crossover distortion) and falls
as the level rises, the run goes on upward to the level where the amplifier clips. The edge of the
crossover notch, a few milliwatts, is not taken for clipping. If THD is above
the threshold at every level measured, or from the crossover distortion up to the clipping, the
Result box says so: choose 3 %. Where THD wavers about the threshold without rising clearly above
it, the first crossing counts, for the continuous tone and the bursts alike. Leaving the tab stops
the run.

**Results.**
- **Result box**, per channel: the continuous power at the threshold, the 20 ms burst power,
  the **dynamic headroom** in dB, the **droop** in the clipping burst (how far the
  fundamental falls from the start of the burst to its last cycles, and the positive and
  negative peaks apart: a sag of one half points at that half's output tube or its supply),
  and with the longer bursts their powers and the **supply time constant** τ.
- **Top plot**: the positive and negative peak of every cycle through one period, at the first
  level that reaches the threshold; *Envelope of* picks the burst length. A sloping top
  through the burst is the supply sagging.
- **Bottom plot**: the power at the threshold against burst length (log axis), the
  continuous power dotted, and the fitted P(T) = P<sub>continuous</sub> + ΔP·e<sup>−T/τ</sup>
  dash-dotted. τ is given when at least three bursts lie 2 % or more above the continuous
  power.
- **Export CSV…**: a summary per channel (continuous and burst powers, headroom, τ, droops)
  and every point (stage, burst length, generator level, output, power, THD, H2, H3, droops,
  range clipped). A summary row without a power has the reason in `no_power_because`.

In Simulate the run takes about 10 s and reads about +0.8 dB of headroom and τ ≈ 70 ms (the
model's supply: 80 ms; the fit simplifies how the sag sets the clipping). With the HS3 it should
take about 2–3 minutes with all four burst lengths, most of it in the settling. The sequence always runs the sweep, not this
mode.

### B+ sag (supply under load)

![B+ sag](screenshots/bplus_sag.png)

*Screenshot: Simulate. The simulated amplifier's B+ falls from 432 V to 402 V (6.9 %) by
10.7 W, where its THD passes 10 %; the ripple at 100 Hz nearly doubles.*

In class AB the supply current rises with the output, and B+ falls by the drop across the
rectifier, the HT winding and the choke. This mode reads B+ against the output power of a
continuous sine: how stiff the supply is, and, with *Store as reference*, what a rectifier
swap or a new reservoir capacitor changed.

**Wiring**: amplifier off and the capacitors discharged, **B+ is lethal**. Generator to both
amplifier inputs (T-piece), both outputs on their loads (they share the supply), **CH1** on
one output, **CH2 through a 1:10 probe** on B+: the reservoir, or the node after the choke,
probe ground on the chassis. Set CH2's probe factor to 10 (Amplifier tab, [Probes and
units](#probes-and-units): *CH2 probe / divider*; the probe's measured ratio, e.g. 9.96, is
fine): a run on the HS3 is refused below 9.5, since the HS3's input takes ±200 V at most. Then
switch on and let the amplifier warm up. The Channels selector is not used (CH1 is the
output, CH2 B+).

| Setting | Meaning |
|---|---|
| Frequency | The tone, 400 Hz … 5 kHz (default 1 kHz): above the ripple lines that are read |
| Levels | Default 10, log spaced from a hundredth of Max. output power (Amplifier tab) up to it |
| Hold per level | Default 3 s: each level is held this long before B+ is read (the supply settles in about a second; longer with a large reservoir or a choke-input filter) |
| Rectifier | Full-wave: the ripple is read at 2 × mains; half-wave: at mains |

**How it measures**: B+ with no signal (CH2 DC coupled, first on its largest range, then on
the one that holds it); the gain, looked at with 1 mV and then read with 10 mV rms, as the
sweep of this tab (an amplifier so sensitive that 10 mV gives more than the first level goes on
from the 1 mV): below 0.1 (no signal at CH1: the lead not on the output, the amplifier off or
the volume down) the run stops there, and the drive is never raised further to look for a
signal; then the levels, each set from the gain of the step before and held, then read (the
drive goes up at most 3× between two readings of the gain, so one read too low, in the
crossover notch of output tubes almost cut off at idle, does not send the first level far above
the plan): the output power from a sine fit of CH1, its THD from the harmonics up to 20 kHz
(THD+N, from all that is left, also holds the hum and noise and is shown beside it), B+ as the
mean of CH2, its ripple lines (hum analysis, below the tone). A record in which the signal at
CH1 or B+ at CH2 comes and goes (a loose clip, also one that opens only for moments) is not
used: it is read again, and after three such readings the run stops and names the lead. It
stops when the THD exceeds Max. THD (Amplifier tab), at Max. output power, or at the generator
limit. A record that clips the HS3's largest range is not used either, also the one with no
signal: the run stops and asks for a 1:10 probe. When CH1 reads less than 1 % of what the drive
and the gain give (a lead come off), it stops with *No signal on CH1 (check the wiring)*; that
level is not stored, the ones before are kept. Likewise a B+ below 30 % of its value with no
signal (the CH2 probe come off, or a supply that collapsed under load) stops it with *No B+ at
CH2*. When both go at once (an HT fuse that blows or a rectifier that fails under load takes
the output with it), it stops with *No output and no B+*, naming the supply rather than the CH1
wiring. A generator limit or Max. output power lowered on the Amplifier tab during the run
lowers the drive at once, also during the hold; the level is then held and read again. A limit
lowered on the way up or near clipping is kept too. When B+ reads more than 3 % higher under
load than with no signal, which no supply does, there is *no verdict*: check the CH2 probe and
run again. A changed Load stops the run. B+ on CH2 is read to about 25 mV (16 bit on ±800 V
through the probe), enough for the sag and the reservoir's ripple; the ripple further down the
chain is the *B+ ripple map*'s job (Hum & noise tab).

**Reading the result**: the top plot shows B+ against the power (dotted: with no signal), the
bottom one the ripple; the table each level. **Sag** = (B+ idle − B+) / B+ idle at the last
level:

| Sag | Reading |
|---|---|
| under 5 % | A stiff supply: a solid-state rectifier, a large reservoir, a regulated supply, or a class-A amplifier whose current hardly changes |
| 5 … 15 % | Normal with a tube rectifier |
| 15 … 25 % | Soft: a tired rectifier tube, a high-resistance HT winding or choke, a small reservoir |
| over 25 % | Check the rectifier (emission, a diode), the HT winding and the reservoir capacitor |

With a **choke-input filter** look at where B+ falls: when most of the fall is at the first, small
levels, the idle current is below the critical current of the choke and B+ floats up without load.
That is a matter of the bleeder and the choke, not of the rectifier.

These readings are for full power: the verdict is given only when the run ends at 70 % of Max.
output power or more, or at the THD limit because the output clips (its gain has fallen by 5 %
or more) or from a quarter of Max. output power up. A run cut short (the generator limit, Stop,
no signal at CH1) shows the sag with *no verdict*, since the sag rises with the power. So does
one that ends with *THD over the limit at a small output that does not clip yet, or only just*:
that is distortion of a small signal, such as crossover distortion (see the [XY transfer
tab](#11-xy-transfer-tab)) or the 2nd harmonic of a single-ended stage. Raise Max. THD on the
Amplifier tab to go on to full power. It also comes when Max. output power is set far above
what the amplifier gives and Max. THD is low. A verdict from below a quarter of Max. output
power says at how many percent it was read: the gain of a class AB stage also falls beyond its
class A region, without clipping, and the sag of full power is larger then. A run in Simulate,
and a reference stored from one, are marked *(simulated)*.

Low mains makes all of it worse: note the mains voltage with the result. *Export CSV…* writes
each level (power, output, THD, THD+N, B+, sag, ripple lines) and the summary.

## 17. THD vs frequency tab

![THD vs frequency tab](screenshots/thd_vs_frequency.png)

*Screenshot: Simulate, THD, H2 and H3 of both channels at 1 W. The simulated output transformer
saturates below 60 Hz; at high frequencies THD rises as the feedback runs out.*

Distortion across the audio band at one output power, or the **power bandwidth**: per frequency
the largest power at a THD level. Wiring as for the gain test: generator to both inputs
(T-piece), each output on its load to CH1 / CH2. The measurement is that of the [THD vs power
tab](#16-thd-vs-power-tab).

### Settings
| Setting | Meaning |
|---|---|
| Mode | **THD at fixed power** or **Power bandwidth** |
| Start / Stop frequency, Frequencies / decade | The sweep (default 20 Hz … 20 kHz, 6 per decade). Points are nudged by up to 4 % so that as little mains hum as possible falls into their harmonics |
| Output power | THD at fixed power: the power of the louder channel at every frequency (default 1 W, at most the power limit) |
| THD level | Power bandwidth: the THD that defines the maximum power (1, 3, 5 or 10 %; not above Max. THD on the Amplifier tab) |
| Ramp start power, Ramp steps / decade | Power bandwidth: each frequency's power ramp (default 0.1 W, 8 steps per decade) |
| Channels, Harmonics, Averages | As on the THD vs power tab |
| THD+N band high | Upper band edge for THD and THD+N (default 80 kHz, so that at high test frequencies the harmonics above 20 kHz still count; the 3rd harmonic is in the band up to a third of it, about 26 kHz; between a third and half of it THD holds the 2nd harmonic only and is marked ▲, and above half of it no THD is shown) |
| Show | THD at fixed power: THD (thick), THD+N, H2, H3 |

### How it measures
**THD at fixed power**: at each new frequency the generator first goes down to half its level
and the gain is measured there (a resonance or a peak in the response can raise the gain), then
the level is set from that gain and re-levelled (at most 4× per step, near Max. output power at
most 1.5× in power, up to 12 steps) until the louder channel is within 3 % of the power (a
point still further off is flagged with ⚠ in the Result box and the status line, and
`off_target` in the CSV); THD, THD+N and the harmonics of both channels are then measured. The
sweep stops when an input clips, THD exceeds Max. THD (lower the power then; a levelling step
already above it ends the levelling there, so the amplifier is not driven further into
clipping), or the output is more than 5 % above **Max. output power** (Amplifier tab), or a
channel has no signal (*⚠ 1 kHz: No signal on CH1 (check the wiring)*; that frequency is not
plotted, and in the test sequence the step is marked check and the sequence stops there). When
the output no longer follows the drive, the levelling of that frequency ends there: two
levelling steps in a row asked for at least 1.2× the power but raised it by less than a tenth
of that in dB (an output stage or limiter at its end while THD is still under Max. THD). After
a step that gave less than half the rise it asked for, the next step asks for at most twice the
power, so a stuck output shows up at a small drive. The point is kept but flagged, also when
the last step hit the generator limit: the status line says *⚠ … output no longer followed the
drive at N of them*, and the Result box says *output no longer followed the drive at N
frequencies (…): the output is at its limit there, lower the power*. The next frequency starts
again from the last level that still raised the output, and after one such frequency a single
step like that is enough. The generator is no longer driven on towards its limit. Every next
frequency is first looked at with half the level of the one before. A steep gain peak can give
more than Max. output power even then: the level is lowered at once and the sweep goes on, but
the status line ends with *⚠ … 1.56 W for a moment at 2 kHz, where the gain is higher*. At more
than twice Max. output power the sweep ends there, and so does a test sequence.

**Progress.** A point is plotted only when its frequency is levelled, and at low frequencies
that takes a while: at 20 Hz one capture lasts 2 s, so a measurement (range captures plus the
averages) takes 10–20 s, and the first frequency needs the gain measurement and a few levelling
steps — a minute or more before the first point. The status line says what is going on at every
step (e.g. *20.62 Hz (1 of 19), levelling to 1 W, step 2: measuring…*, then the power and THD
of each channel), and the progress bar counts the finished frequencies. Before a sweep the plot
shows the start to stop frequencies.

**Power bandwidth**: for each frequency a power ramp as on the THD vs power tab, from the ramp
start power up until every channel has passed the THD level (or one is past Max. THD, or the
power or generator limit is reached). The power where THD crosses the level is interpolated
(log–log); when the output falls at that step, it is the power of the last point below the
level. When THD is above the level at every point of the ramp, the Result box says so ("above
1 % from the ramp start … < 76 mW: lower the ramp start power"), the cursor shows "< P" and the
CSV column `level_below_w` gives that power. A THD that is only an upper limit (noise hides the
harmonics) does not count as reaching the level: the ramp goes on, and when no point can tell,
the Result box says *not known*. Above Max. THD it still ends the ramp, *by an upper limit*. A
point that clipped the HS3's input gives no power at the level. A frequency stopped by the user
is not counted as "not reached". Where the level was not reached, "up to x" and the cursor's ">
x" give the highest power at which THD was seen to be below it (CSV column `level_above_w`);
`highest_power_w` is the highest power of the ramp, clipped or not. The −3 dB frequencies refer
to the power at 1 kHz, taken from the frequencies around it. When a frequency between those
two shows that this power is wrong (the level was passed well below it, or not yet reached well
above it), the Result box says that the power at 1 kHz is not known and gives no −3 dB
frequencies. Where other points only bound the power (the level not reached, or passed from the
start), the Result box gives what they do tell: *between 2 kHz and 4 kHz*, or *> 1 kHz (not
known further out)*. A ramp also stops when no channel has a THD (no harmonic in the band),
when a channel has no signal or the output no longer follows the drive (as on the THD vs power
tab; the Result box then says *no signal on CH1 at N frequencies … check the wiring* rather
than *not reached*), and **Start** refuses this mode when a frequency's 3rd harmonic lies above
THD+N band high (Stop frequency 40 kHz needs 120 kHz). When a channel does not reach the level,
the Result box gives the reason the ramp ended: *power limit*, *generator limit*, *an input
clipped*, *the output no longer followed the drive*, or *CH2 reached Max. THD first*. In the
last case the other channel passed Max. THD and ended the ramp for both. This happens mostly
when the THD level is close to or equal to Max. THD, or when one channel distorts much more
than the other; measure the cleaner channel alone then. A ramp ended by a clipped input also
puts ⚠ in the status line. An output transformer shows as the power falling away at low
frequencies, and the high-frequency end as slewing or feedback running out.

**THD+N band at low frequencies**: as on the THD vs power tab, the sample rate is raised so
that THD+N covers the band; with the default 80 kHz that is possible from about 98 Hz up. Below,
the Result box says *THD+N band below …* and the CSV column `thdn_band_hz` gives the band used.

### Results
- **Plot**: THD / THD+N / H2 / H3 (%) or the power at the THD level (W) against frequency,
  log–log. Moving the mouse over the plot reads out the nearest point. There, and in the status
  line during the run, '–' means there is no value and '<' marks a THD that is only an upper
  limit. A triangle (▲) and *(H2 only)* mark a THD that holds the 2nd harmonic only, because
  the 3rd lies above THD+N band high: it can read far too low. *(may include hum)* marks a
  point where a mains line lies too close to a harmonic to tell them apart: THD can read high
  there. The Result box lists both.
- **Result** box per channel: THD at 20 Hz, 1 kHz and 20 kHz, the highest THD and the power range
  reached; or the power at 1 kHz and the **−3 dB (half-power) frequencies** of the power
  bandwidth, with "&lt; / &gt;" when the power does not fall that far inside the sweep.
- **Keep as reference** keeps a sweep on the plot (grey, dashed), e.g. before changing tubes.
  Its power or THD level, harmonics, averages, THD+N band and load are stored and shown in the key. The power is the one the sweep actually ran at: lower than the set power if Max. output power was lowered before the first point, and a range such as 0.97–1 W if it was lowered by less than 5 % part-way. A larger cut stops the sweep, since the points already measured lie more than 5 % above it. The final status line and the CSV header give the same power;
  a reference from other settings is marked as such.
- **Export CSV…**: every point, or the power-bandwidth table. `thd_upper_limit` says *yes*
  where THD was not above the noise (an upper limit: plotted hollow, "<" in the Result box and
  cursor; THD is left out only when no harmonic lies in the band); harmonics below the noise
  are left empty (`nan`), here and on the THD vs power tab. `harmonics_in_thd` gives the
  harmonics inside the band (*H2*, *H2-H10*), and `may_include_hum` says *yes* where mains hum
  may be part of the THD.

On the HS3 in loop-back at 1 W the THD is 0.01–0.03 % (the generator) and the steps land within
1.5 % of the power; a 10-point sweep takes about 40 s. A power-bandwidth sweep in loop-back ends
at the generator limit (8.9 W into 8 Ω) everywhere, since THD never reaches 1 %; with 8 points
it takes under 2 minutes.

## 18. IMD tab

![IMD tab](screenshots/imd.png)

*Screenshot: SMPTE in Simulate, both channels of a simulated tube amplifier at 1 W (the right
channel has more 2nd-order distortion).*

Intermodulation distortion with two tones played together, or with 27 at once (multitone), at one
power or swept over a range of powers. A non-linear amplifier mixes them:
the products fall at sums and differences of the tones, many of them where no harmonic would be,
which is why IMD is often heard sooner than THD.

| Method | Tones | What it shows |
|---|---|---|
| **SMPTE** | 60 Hz + 7 kHz, 4 : 1 | The low tone modulates the high one: sidebands at 7 kHz ± n·60 Hz. Output-transformer non-linearity, power-supply sag, bias shifting with the bass |
| **DIN** | 250 Hz + 8 kHz, 4 : 1 | The same with a low tone less affected by the output transformer's low-frequency limit |
| **CCIF / DFD** | 19 + 20 kHz, 1 : 1 | High-frequency non-linearity: the difference tone at 1 kHz (2nd order) and 18 / 21 kHz (3rd), 17 / 22 kHz (5th): slew rate and feedback running out at high frequencies |
| **Multitone** | 27 tones, about 36 Hz – 17 kHz, equal level | Closest to music: every tone mixes with every other, so the products fill the whole band. The tones are chosen so that none sits on a difference product or a 3rd harmonic of the others. One figure for all of them (total distortion), split into even and odd order |

The HS3 plays the tones from one arbitrary buffer at 3.125 MSa/s whose length holds whole
cycles of both, so they come out close to the standards, and exactly on the scope's frequency
grid. The low tone and its multiples (and with CCIF the 1 kHz difference tone) are kept at least
4.5 Hz (6 bins) from every harmonic of the mains set on the Amplifier tab, so hum lines and the
supply's sidebands of the tones never fall on a product. The tones therefore depend on the
mains:

| Method | 50 Hz mains | 60 Hz mains |
|---|---|---|
| SMPTE | 59.6 + 6997.6 Hz | 71.5 + 6997.6 Hz |
| DIN | 214.6 + 7998.9 Hz | 250.3 + 7998.9 Hz |
| CCIF / DFD | 19 002 + 19 991 Hz | 19 002 + 20 003 Hz |

On 60 Hz mains SMPTE's 59.6 Hz lies only 0.4 Hz from the mains, and on 50 Hz mains DIN's
250.3 Hz lies 0.3 Hz from 5 × 50 Hz (its 2·f1 … 4·f1 within 1.4 Hz of 500 … 1000 Hz). The
supply's sidebands of f2 and the hum and ripple lines would then fall on the products f2 ± n·f1
and on 2·f1 and 3·f1, so f1 moves to the nearest frequency whose f1 … 4·f1 all lie at least
4.5 Hz from every mains harmonic: 71.5 Hz (11.5 Hz clear) and 214.6 Hz (6.3 Hz clear). With
CCIF on 50 Hz mains the 1001.4 Hz difference tone (d2) lay 1.4 Hz from 20 × 50 Hz, so f2 moves
to 19 991 Hz (d2 at 989.4 Hz, 10.6 Hz clear). The table and the CSV give the frequencies
actually used.

### Wiring
- **Stereo** (default): generator to both amplifier inputs (T-piece); left output on its load
  → CH1, right output → CH2. Both channels are measured at once.
- **Reference** (SMPTE and DIN): one channel; generator to the amplifier input **and** CH1, the
  output → CH2. The products already present in the generator's signal are taken out of the
  output (see below). Use it when the result is below about 0.3 %.

### Settings
| Setting | Meaning |
|---|---|
| Method | SMPTE, DIN, CCIF / DFD or Multitone |
| Mode | Stereo or Reference (SMPTE and DIN only: CCIF's generator floor is already 0.016 %, and multitone has no reference subtraction) |
| Sweep the power | Measure at a series of powers and plot the IMD against the power (see below) |
| Output power / Sweep from | Level as the power of a **sine with the same peak** (IEC): at 1 W into 8 Ω the tones together peak at 4 V. The tab first measures the gain at f2 (multitone: the tone nearest 1 kHz) with 50 mV pk, then sets the generator; limited on the Amplifier tab. With a sweep, the first power |
| Sweep to, Levels / decade | The last power of a sweep (limited on the Amplifier tab) and how many levels per decade (default 5: 1, 1.6, 2.5, 4, 6.3, 10 W) |
| Averages | Captures of 1.34 s each (default 4), averaged as complex numbers. With 1 there is no scatter to test against, so every product is shown as an upper limit, not as measured: use at least 2 to see which products are really there |
| Repeat until Stop | Measure again and again, to watch the IMD while adjusting bias or balance. When the generator limit held the level and is raised meanwhile, the level is climbed to again. Leaving the tab stops it |

Changing **Method** or **Mode** after a result clears the previous table and plots
(*Settings changed: measure again*), so nothing stays labelled with the wrong method.

### How it measures
Each capture is 131 072 points at 97.66 kSa/s, 16 bit. The components are read with a
Blackman-Harris window at exactly the known frequencies. A capture starts anywhere in the
generator buffer, but a time shift turns a component at a·f1 + b·f2 by a·Δφ1 + b·Δφ2, where Δφ1
and Δφ2 are the shifts of the tones themselves: undoing it lines the captures up, so they are
averaged as complex numbers. In stereo each channel is lined up on its own tones, so a dead or
noisy left channel cannot spoil the right one; only reference mode uses CH1's timing for both
(the input subtraction needs one time base). Noise and hum, not locked to the tones, average out; a product not
clearly above that noise is reported as an upper limit ("<"). "Clearly" depends on the number
of captures, as on the Crosstalk tab: 4.9 standard errors with 4, 3.3 with 8, so that about 1 noise
product in 740 reads as measured (3 SE let 1 in 60 through at 4 averages).

A single-level run that the generator limit held back ends with *⚠ generator limit: X W instead
of Y W*, so a test sequence marks the step "check".

An amplifier that compresses gives hardly more output for more drive. When the output rises by
less than about a third of what the drive does, the level is held there instead of being driven
up to the generator limit; the run ends with *⚠ the amplifier compresses: X W instead of Y W*, and
a power sweep ends at that level.

The level is set from the gain at f2, but every capture's peak (the tones together) is also
compared with **Max. output power**. Where that peak would go more than 20 % above it, the
generator is held where the peak reaches Max. output power, and the run ends with *⚠ power
limit: the tones together peak at the max. output power … held at X W instead of Y W (gain
higher at f1, or compression near clipping)*. While such a run measures, the status reads
*Power limit: the tones together peak at the max. output power, X W instead of Y W.
Measuring…*; *Generator limit: … Measuring…* appears only when the generator limit itself holds
the level. Two things cause this. Either the amplifier has more gain at f1 than at f2 (bass or
loudness control up, an early high-frequency roll-off), or it compresses near clipping, which
lowers f2 more than the peak. A power sweep ends there. A capture still more than 20 % above
Max. output power after three re-levels stops the run. A channel with hardly any signal (lead
off, dead channel: below 1 % of the other channel) reads *no signal* in the table and the CSV.
Its noise is not shown as IMD and does not end a power sweep, and the run ends with *⚠ Hardly
any signal at CHn (check the wiring)*. In Reference mode a CH1 that does not read the generator
stops the run (*Hardly any signal at CH1 … check the wiring*).

**Reference mode**: each product at the amplifier input (the generator's own) reaches the output
with the amplifier's gain; the sidebands lie within ±4·f1 of f2 (±240 Hz; ±286 Hz with SMPTE's 71.5 Hz f1 on 60 Hz mains; ±858 Hz with DIN's 214.6 Hz on 50 Hz mains, ±1001 Hz on 60 Hz mains), so the gain at f2 (output ÷
input, complex) stands for theirs. Output minus gain × input leaves the amplifier's own IMD. The generator's own 2·f1 and 3·f1 are
taken out only when the gain at f1 and f2 agrees within 2 % (then it is flat in between);
otherwise those rows read *2·f1 re f1 (incl. generator)* (in the CSV *2f1 (incl. generator)*),
since the gain there is not measured. With SMPTE this is the usual case for a transformer-coupled
amplifier: 2 % means about 1° of phase between f1 and f2, so the low-frequency corner would have
to lie below about 1 Hz and the high-frequency one above about 350 kHz.

### Results
**SMPTE / DIN**, relative to f2:
- **d2** (f2 ± f1, 2nd order), **d3** (f2 ± 2·f1), **d4**, **d5**: per order the two sidebands
  added, (V<sub>lower</sub> + V<sub>upper</sub>) ÷ V(f2).
- **Total (rms)** = √(d2² + d3² + d4² + d5²), the usual SMPTE figure; **Arithmetic sum** as well.
  An order in the noise enters at its upper limit, so then the total is an upper limit too
  ("<", △ on the IMD vs power plot, "upper limit" in the CSV); the same for the CCIF total.
- **2·f1 and 3·f1** relative to f1: harmonics of the low tone, rising first when the output
  transformer saturates.

**CCIF / DFD**: **d2** = V(f2 − f1), **d3** = V(2f1 − f2) + V(2f2 − f1), **d5** = V(3f1 − 2f2) +
V(3f2 − 2f1), relative to the sum of both tones (IEC 60268 DFD); **d2 CCIF** relative to one tone,
6 dB higher.

**Multitone**, relative to the total power of the tones:
- **TD total**: every product between the tones, the noise beside each taken out.
- **Even order** (2nd, 4th …) and **Odd order** (3rd, 5th …) apart. A single-ended amplifier is
  mostly even order, a push-pull one mostly odd.
- **Noise (band)**: the noise floor from 20 Hz to 20 kHz (hum lines are not counted: they are on
  the Hum & noise tab), and **TD + noise** together.
- The tone level and how many of the product bins stand clearly above the noise.

The plots show the spectrum around the products (top, ○ = measured product, △ = upper limit) and
the whole spectrum (bottom, with the products outside the top plot marked too: CCIF's d2 at
f2 − f1, SMPTE's 2·f1 and 3·f1), in dB relative to f2; the table gives every figure in % and dB and the
tone levels. **Save CSV…** writes every component and result, and whether the input clipped (in
Reference mode also when CH1 did); a power-sweep header names the last level instead of `nan`.

### The HS3's own floor (loop-back, 1 V pk)
| Method | Stereo | Reference |
|---|---|---|
| SMPTE / DIN total | 0.10 % (−60 dB), mostly d2: the generator | 0.017 % (−75 dB) |
| CCIF / DFD total | 0.016 % (−76 dB) | – |
| Multitone TD (1 W) | 0.025–0.030 % (−71 dB), mostly even order: the generator; noise 0.04 % | – |

A measurement takes about 11 s with 4 averages; a power sweep about 8 s per level.

In a power sweep the floor depends on how full the HS3's input range is: in loop-back,
SMPTE reads 0.15 % and multitone TD 0.05 % at 0.1–0.16 W (the signal near the top of the 2 V
range), and 0.08 % and 0.03 % from 0.25 W on (4 V range). A step in an amplifier's curve where
the range changes comes from the HS3.

### Multitone: how it works
The buffer holds 27 tones of equal level from about 36 Hz to 17 kHz, with phases chosen for a
low crest factor (9.7 dB, a sine has 3 dB). The buffer repeats every 83.9 ms, so everything the
amplifier makes of it, tones and products alike, lies on multiples of 11.92 Hz. The counts are
**odd** and form a 3-sum-free set (Bose–Chowla): no tone sits on a difference product
a + b − c or on a 3rd harmonic 3a of the others, so those odd-order products fall on empty
multiples between the tones and are measured. (Some positive-sum products such as 2a + b can
still land on a tone; they are part of the tone and cannot be separated.) The tab reads each multiple's power and subtracts the noise measured in the
bins between the multiples, right beside it. Multiples on a mains-hum line (up to 40 × mains,
the mains frequency from the Amplifier tab) are left out. Products are marked ○ only when they
stand clearly above the noise (all product bins tested together, about 1 % false marks).

The output power is still the equivalent sine of the same peak: with the higher crest factor
the tones then carry about 6.7 dB less power than that sine.

### IMD vs power

![IMD vs power, multitone](screenshots/imd_sweep.png)

*Screenshot: multitone swept from 0.1 to 15 W in Simulate (the simulated tube amplifier): total
distortion against power for both channels, the last level's spectrum above.*

With **Sweep the power** on, the tab measures at a series of powers from *Sweep from* to *Sweep
to* (log-spaced, *Levels / decade*) and plots the main figure (SMPTE / DIN total, DFD total or
multitone TD) of both channels against the power each channel actually delivered, measured from
its tone level (multitone: the tone nearest 1 kHz, which the level is set on, so the treble
roll-off of an output transformer does not count as missing power). Upper limits are △. The spectrum and the table show the last level. The sweep
ends at Max. output power, also when that was lowered during the sweep and raised again (the
status line then says to start again for the higher levels). It ends early when the IMD is above
10 % and rises (well past clipping; judged on the products as read, not on the upper limits shown
for products in the noise), at the generator limit, or when an HS3 input clips (in reference mode
CH1 as well, since it is subtracted from CH2). **Save CSV…** adds the whole sweep below the
last level's components.

Most amplifiers show IMD falling with power at first (noise and hum dominate the product
bins) and then rising steeply near clipping; a single-ended stage rises steadily from low
power, as its 2nd-order products grow with the level. Output tubes biased too cold can start above
10 % (crossover distortion), which falls as the power goes up: the sweep goes on then.

## 19. Distortion tab

![Distortion](screenshots/distortion.png)

The Distortion tab implements the method of **DiAna** (a sound-card distortion analyzer
discussed on diyAudio: [DiAna, a software distortion analyzer](https://www.diyaudio.com/community/threads/diana-a-software-distortion-analyzer.315785/)). Each capture's harmonics are measured as complex numbers relative to
the fundamental's phase and **averaged over many captures**: random noise falls by √N, while
distortion, which is locked to the fundamental, stays. 64 captures lower the noise per harmonic
by 18 dB.

### Settings
- **Signal source**: *Use the HS3 generator* with frequency and amplitude (unticking it during a
  run ramps the sine down, no click).
  **Lock to sample clock (coherent)** — keep this on: the HS3's generator and sampling share one
  clock, so the program picks the nearest frequency with a whole number of periods per record
  (1 kHz becomes 998.38 Hz) and analyses it exactly with a plain FFT. When no such frequency
  lies on the generator's grid at the chosen sample rate, the rate is doubled (at most twice)
  until one does. Off (or with an external signal), a windowed per-capture analysis is used
  instead. **With an external source, type its frequency into Frequency**: the automatic sample
  rate follows that box, and harmonics above half the rate are not measured. A source more than
  10 % away from it is named in the hints.
- **Input**: channel; **Reference mode** (see below) with **Measure device gain at the
  harmonics** (on by default); polarity (*auto*, *normal*, *inverting*; used only when the gain
  is not measured at the harmonics);
  range (*Auto* keeps the peak ≤ 60 % of full scale, because the converter distorts near full
  scale; or a fixed range). Ranges are in volts at the probe tip: the HS3's ±0.2 … ±80 V times
  the probe factor of the Amplifier tab (×10: up to ±800 V; "±a / b V" when CH1 and CH2
  differ; Simulate shows ×1). When a record lasts more than 1 s (below about 10 Hz), *Auto*
  finds the range on shorter records of a few periods, at the test frequency: 5 s at 1 Hz
  instead of 20–40 s. A range raised after clipping takes effect once the capture in flight is
  in ("CHn clipped: range raised to … V, average restarted"). If the HS3 delivers no data 5 s
  after the end of a record, the measurement stops with an error instead of waiting.
- **Analysis**: number of harmonics K (default 23), number of captures (0 = until Stop), record
  length, optional THD+N band.
- **Resolution**: *Auto* uses 16 bit when its sample rate (max 195.3 kSa/s) covers all K
  harmonics, otherwise 14 bit, then 12 bit. Or fix 16, 14 or 12 bit: the slowest rate of that
  resolution that covers the harmonics is used (harmonics above half its maximum rate are
  reported as unavailable). Rates are always the maximum ÷ 2ⁿ, so the generator can stay locked
  to the sample clock. A record lasts at most about 2 s (below 5 Hz: 10–20 periods), so low
  frequencies don't take minutes per capture. The line below shows the resolution and rate
  actually used.

**Start / Stop / Reset / Export CSV…** — settings changed while running restart the average.
A number typed into Amplitude, K or Captures takes effect when you press Enter or leave the
field (the arrow keys act at once), so typing 500 never ends a run at 5 captures. A lowered
generator limit, and the generator switch, reach the running measurement even while the
Frequency or THD+N band field holds invalid text. The generator switched off during the gain steps of
Reference mode skips the remaining steps, and the run goes on with the generator off, using the
flat-gain model.
*Export CSV…* starts in `Documents\HandyAudioAnalyzer` and then remembers the folder; a file
that is open in Excel gives a message instead of an error. Untested harmonics are marked "?".

### Results
- **Bar chart** of H2 … HK in dB relative to the fundamental. Solid bars are harmonics that are
  really there; a mark (red in the light theme, cyan in the dark one) shows the *noise of the
  average* for each harmonic. A harmonic only counts as **found** when it is significantly
  above that noise: at most 1 update in 1000 shows any false harmonic among H2 … HK. Otherwise
  it is drawn pale at its **upper limit**. If nothing is found, THD is shown as an upper limit,
  e.g. "< −95 dB" — never as a value made of noise. With a single capture there is nothing to
  test against: THD is "unknown" and the harmonics "not tested" until the second capture.
- **Residual**: the distortion waveform over one period of the fundamental (with the noise
  averaged away), with the fundamental's shape dashed behind it for orientation.
- **Result tiles** across the top (as on the FFT tab): **THD** (dB and %), **THD+N**,
  **Noise**, **Fundamental** (frequency ± its spread, V rms, power into the load) and the
  **Largest harmonics**; in
  reference mode also **Gain** (dB, factor, phase, polarity). In reference mode the tiles say
  what they show: **Device THD** (output − gain × input), **THD+N** and **Noise at the output**
  (total, including the source's), **Fundamental (output)** and **Device harmonics**. The line below the tiles gives
  the captures used / dropped / skipped / clipped, the analysis path, sample rate and
  resolution, record length and input ranges, and starts with the channel. Changing a setting
  that affects the result (Channel, Reference mode, frequency, amplitude, K, N, band,
  resolution, range, generator on, coherent averaging, device gain measurement, polarity)
  while stopped clears the display and marks it *previous run: CHx (settings changed)*; if a
  setting was changed while a run was going, the result it emits at Stop is marked the same
  way. Changing the Amplifier tab's load or limits updates the power readout and the limit
  warnings of the result shown in place. **Start** clears the previous run's tiles, bars
  and residual; when three captures in a row are left out (e.g. every one clipped on a fixed
  range, or no signal with the generator off) the status says *no usable capture yet* with the
  counts and the reason, until captures are used again. A result still shown from before the
  changed setting is then marked as the previous one and cannot be exported, also after Stop.
- Hints appear for a range that is too large, too few periods, harmonics above Nyquist, clipping
  and automatic restarts (e.g. when the signal frequency or level changes).

### Reference mode: cancel the generator's own distortion
Put the **other** channel on the DUT's **input** and the selected channel on its **output**
(see [Wiring](#3-wiring)). The program measures the gain and phase at the fundamental and
removes the part of the output's harmonics that the input's harmonics explain. What remains is
the DUT's own distortion.

**Device gain at the harmonics.** An amplifier's gain at 2f, 3f … is not the gain at f: coupling
capacitors, the output transformer and the HF roll-off change it, and a flat model then leaves
false harmonics (a 20 Hz high-pass gave a false H2 near −90 dB at 250 Hz). So before averaging,
the generator is stepped to f, 2f … Kf at a quarter of the amplitude and the device's gain and
phase are measured at each (the status line shows the progress and, when it takes longer, the
time left; about 1.5 s at 1 kHz with K = 23, 5 s at 20 Hz, about 40 s at 1 Hz: below ~16 Hz one
long capture per step is enough when its two halves agree). A harmonic within 2 bins of Nyquist
gets a longer step record; one that still cannot be told from its image is not measured
("too near Nyquist") and uses the flat model. If the gain at the fundamental itself cannot be
measured (it clipped even at a quarter of the step level), the other steps are skipped. The
input's harmonics are then removed with the real response. It is measured again when the range or the settings change; the hint line reads e.g.
"device gain measured at H1–H23: up to x dB / y° from flat". With the option off, a flat gain
with a pure delay is assumed and the polarity (inverting or not) is decided from the phase and,
when that is ambiguous, from the even harmonics; the basis of the decision is shown, and you
can set it by hand.

The floor of this mode is the mismatch between the two inputs: **about −80 dB THD** on the HS3
(loop-back, 64 captures), while the generator's own H2 at −70 dB is cancelled.

### Tips
- For small signals use the **0.4 V or 0.8 V range**: ranges of 2 V and above switch in an
  attenuator with about 12 dB more noise. The tab shows a hint when a smaller range would fit.
- Single-channel measurements include the generator's distortion (H2 ≈ −70 dBc at 1 V).
  Use reference mode, or a cleaner source, to see below that.
- The HS3 has no steep anti-alias filter at the slow 16-bit rates. Out-of-band content folding
  back raises THD+N, not THD. A 30–50 kHz RC low-pass on the generator output helps.

## 20. Hum & noise tab

![Hum & noise tab](screenshots/hum.png)

Measures what an amplifier puts out with no signal: the **hum lines** at multiples of the
mains frequency and the **noise** between them, per channel. Wire it as in
[Wiring](#3-wiring): inputs shorted, generator disconnected, outputs on their load resistors.
The generator is switched off at the start of each measurement.

### Settings
| Setting | Meaning |
|---|---|
| Mode | **Hum & noise** (this section), **Microphonics tap test** ([below](#microphonics-tap-test)), **B+ ripple map** ([below](#b-ripple-map)) or **Crackle hunter / warm-up log** ([below](#crackle-hunter--warm-up-log)) |
| Channels | CH1 + CH2 (both amplifier channels), CH1 or CH2 |
| Range | **Auto** picks the smallest range that does not clip. In **Continuous** a range raised by a clipping peak (a switch-on thump) comes back down one step after 3 results in a row that would fit the next lower range with twice the usual headroom. The ±0.2 … ±0.8 V ranges have the least noise: from ±2 V the attenuator adds about 12 dB, and a quiet amplifier can stay below the converter's steps (see Results). A fixed value is an HS3 hardware range: with ×10 probes ±80 V is the 80 V range, i.e. ±800 V at the tip |
| Coupling | AC (default) removes a DC offset at the output, so the small ranges can be used. **⚠️ Never AC on a point above 200 V DC, not even through a 1:10 probe**: see [High voltage and AC coupling](#high-voltage-and-ac-coupling). With DC coupling on such a point the hum is too small to read beside the DC; the page then says so and sends you to the amplifier's output, not to AC coupling. It also asks whether the probe factor on the Amplifier tab is right: with the factor left at 1, 400 V behind a 1:10 probe reads 40 V |
| Mains | Set on the [Amplifier tab](#5-amplifier-tab) (50 or 60 Hz). The actual mains frequency (e.g. 49.98 Hz) is measured from the hum itself. Hum at the other mains frequency than the one set is measured all the same, and an orange line asks to correct the setting. Mains up to 5 % off (a generating set) is found too |
| Band low / high | Band for the noise and hum totals: 20 Hz – 20 kHz (AES17) by default; 22 Hz – 22 kHz is also common |
| Hum lines | Number of mains harmonics shown (table and bars); the totals include all of them inside the band |
| Resolution | Bin width and capture time: 1.5 Hz (0.67 s), 0.75 Hz (1.3 s) or 0.37 Hz (2.7 s). Finer separates hum lines and their sidebands better and lowers the noise per bin. 0.37 Hz needs band high ≤ 22 kHz |
| Averages | Captures per result, power-averaged: steadier noise figures. 1 for the fastest live bars |
| Reference power | S/N is given relative to this power into the load set on the Amplifier tab (default 1 W into 8 Ω = 2.83 V) |

The tab always takes the full 16-bit record (128 k samples) and sets the resolution with the
sample rate: 195.3, 97.7 or 48.8 kSa/s. The HS3 has no steep anti-alias filter, so 1.5 Hz
(195 kSa/s) is the safest choice when the amplifier has ultrasonic noise: only noise above about
100 kHz can then fold back into the band. Hum lines can only be separated with at least 0.6 s of
signal, which is why there is no shorter, faster record.

### Buttons
- **Measure** — one result. **Continuous** — results until **Stop**: the hum bars and table
  become a live meter for adjusting a hum-balance pot, heater elevation or bias balance
  (1.5 Hz resolution, 1 average: about 1 update/s). Zooming the spectrum is kept while it runs.
- **Measure instrument floor…** — with the HS3 inputs shorted (BNC shorting caps or 50 Ω
  terminators): measures the HS3's own noise on the ranges ±0.2 … ±8 V with the current band
  and resolution. Kept until the program closes, and used only at the resolution, band, hardware
  range, probe factor and Simulate setting it was measured with (a floor measured in Simulate
  never applies to a real measurement, and the other way round): otherwise the noise tile and the status say
  *HS3 floor not applied*. On a range where the noise stays below one
  converter step the record is flat: the floor is stored as about 0 V (below 1 LSB).
- **Export CSV…** — whether the run was simulated, all figures (without any hum: a line that
  the mains frequency is assumed) and the hum-line table per channel, with the stored HS3 floor
  and the amplifier-only noise without hum (or why the floor was not applied). A channel below
  the converter's steps is marked *Not measured*, without those figures.

### Results
- **Tiles**, one line per channel (CH1 and CH2 in their colours):
  - **Hum (all lines)** — rms sum of all hum lines in the band, in V, dBV and dB re the
    reference power.
  - **Noise without hum** — everything in the band except the hum lines (the noise under the
    lines is filled in from their neighbourhood). With a stored instrument floor, the amplifier's
    own share is shown (floor subtracted in power), or a ⚠ when the result is within 3 dB of the
    floor and cannot be trusted.
  - **Hum + noise, A-weighted** (IEC 61672) and the A-weighted noise without the hum. A-weighting
    reduces 50 Hz by 30 dB and 100 Hz by 19 dB, roughly as the ear hears hum at low level.
  - **Hum + noise, unweighted** — the total in the band, as an AC voltmeter with a 20 Hz –
    20 kHz filter would show.
  - **S/N** — reference voltage √(P·R) over the A-weighted total; the unweighted S/N below it.
  - **–** instead of the figures: the channel *stays below the converter's steps* (nearly the
    whole record is 4 converter codes or fewer: noise under about half a step, 0.12 mV on ±8 V)
    or *is flat* (one code). Hum, noise and S/N would be those of the steps, not of the
    amplifier. Choose a smaller range or Auto; flat on the smallest range means that no signal
    arrives.
  - **Mains** — the measured mains frequency, or "no hum found".
- **Spectrum** — level in dBV per hum line (a pure tone reads its rms value), log frequency,
  mains harmonics as dashed lines with dots on the lines found, band edges dotted.
- **Hum bars** — per line and channel, in mV or dBV.
- **Table** — per line: frequency, level per channel, and its **likely cause**. A line that is
  not above the noise is shown as "< x µV" in grey: an upper limit that allows for the noise in
  its lobe (a line that large would have been found), also in the CSV's last column.

### What the hum lines tell you (tube amplifiers)
| Line | Typical cause | What to try |
|---|---|---|
| 50 Hz (60 Hz) | AC heaters, ground loop, magnetic pick-up by an input wire or the output transformer | Hum-balance pot or heater elevation (+20…+50 V); twist heater wires; star ground; check by unplugging the HS3's laptop charger |
| 100 Hz (120 Hz) | Rectifier ripple on B+ | Filter capacitors (age, value), choke, RC filter of the input stage |
| 150, 250 Hz … (odd) | Stray field of the power transformer, magnetising current | Transformer orientation (90° to the output transformer), distance, mu-metal |
| 200, 300 Hz … (even) | Ripple harmonics: rectifier buzz, ground return currents | Reservoir capacitor return to the rectifier's ground point; snubber on the rectifier |

Mains measured from the hum differs from the nominal 50 Hz by up to ±0.2 Hz; the lines follow
it. Hum counts as found when one of its first three lines stands about 16 dB above the floor of
the spectrum (*no hum line found* below that). When hum changes with the volume control, it
enters before the volume pot; when not, after it.

### Typical figures
On the HS3-10 with open inputs (range ±0.2 V, 20 Hz – 20 kHz, 4 averages): noise 54 µV
(−85 dBV), A-weighted 43 µV, no hum lines (all below 10 µV). That is the measurement limit:
an amplifier whose noise is close to it needs the instrument floor subtracted, or a low-noise
preamplifier in front of the HS3. A quiet tube power amplifier gives 0.1 … 1 mV hum + noise
at its output (≈ 90 … 70 dB S/N re 1 W into 8 Ω).

### Microphonics tap test

![Microphonics tap test](screenshots/microphonics_tap.png)

*Screenshot: Simulate, seven taps renamed after their tubes. V2a rings at 2.3 kHz for about
180 ms (★), V3 crackles; the others are short thumps.*

A microphonic tube turns vibration into signal: a loose grid or plate rings on at its
mechanical resonance (often 1 … 5 kHz) after a knock, and with a loud speaker nearby it can
howl. A cracked solder joint, a loose socket contact or a tube with a loose electrode
crackles instead. This mode finds the culprit: tap each tube in turn with a pencil (or a
wooden stick) and see which tap rings or crackles at the output.

Choose **Mode → Microphonics tap test**. The wiring is that of hum & noise: generator off
(it is switched off when arming), the amplifier's input shorted or terminated, the output on
its load → **CH1**; CH2 optionally on the other channel's output. Turn the volume up as in
use: the preamplifier tubes are the usual suspects.

| Setting | Meaning |
|---|---|
| Channels | **CH1** or **CH1 + CH2**. CH1 is the trigger: connect the channel whose tubes you tap. CH2 is recorded alongside |
| Range | **Auto** (default): the idle noise on ±0.8 V, then the smallest range with room for taps 40 × the trigger level (at least ±0.2 V); a tap that clips raises it for the next taps. Or a fixed range of the HS3, ±0.2 … ±8 V: with a ×10 probe ±8 V is ±80 V at the tip |
| Trigger | The trigger level as a multiple of the idle noise rms on CH1 (default **5 ×**), but at least 1.25 × the idle record's peak, so hum peaks and noise spikes do not trigger. Higher: only firm taps; lower: light taps too |
| Hold-off | Wait after each tap before re-arming (default 0.3 s), so a long ring does not trigger again |
| Frequency axis | Of the spectrogram: **Log** (20 Hz … 20 kHz by octaves) or **Linear** (spreads out the kHz range where tubes ring) |
| Clear taps | Empty the list (numbering starts again at 1) |
| Store as reference / Clear reference | Keep the taps to compare with, e.g. before swapping a tube (see *Results*) |

**How it measures.** **Arm** measures the idle noise (two records of 1.34 s; keep your hands
off the amplifier), sets the trigger level and then waits in a triggered capture on CH1: the
record holds **100 ms before the trigger** and 1.24 s after it (131 072 samples at
97.7 kSa/s, 16 bit). Each tap that leaves ±level fills one record, becomes a numbered event
in the table, and the capture re-arms after the hold-off, until **Stop**. Tap about every
two seconds. The HS3's own trigger does the waiting (a window trigger at ±level where the
driver offers one, else a rising edge at +level), so no tap falls into a gap between
records. A tap that arrives right after re-arming, before the 100 ms of pre-trigger are
filled, gives a record with a shorter pre-trigger part; its analysis is unaffected. The list
holds 50 taps. A fixed range on which the idle noise is only a few steps of the converter is
refused, since the trigger level would then be near 0 V: choose a smaller range or Auto.

Each tap is analysed in 20 Hz … 20 kHz (gentle filter slopes, so the filter adds no ringing
and the coupling capacitors' slow recovery after a thump is not counted):
- **Peak**: the highest level after the trigger, in V and in dB above the idle noise rms.
- **Decay (−20 dB)**: how long the envelope (rms over 10 ms, every 1 ms) stays within 20 dB of
  its maximum without a break (dips of up to 10 ms do not count). For a tap that rises at once
  and dies away, this is the time to fall by 20 dB. When the pencil bounces, the second thump
  does not lengthen it; for a crackle it is the time from the first burst to the last. A tap
  less than 26 dB above the noise is followed until it is within 6 dB of the noise. *> 1.24 s*:
  still ringing at the end of the record.
- **Ring freq**: the strongest line of the tail (from 10 ms after the rise until the decay),
  and the share of the tail's energy within ±6 % of it.
- **Verdict**: *rings at 2.3 kHz for 180 ms* (decays in 50 ms or more, with at least half its
  energy in that line and at least 8 periods of it: fewer is the thump of a pencil that bounced
  at once), *crackle (7 bursts in 220 ms)* (three or more separate broadband bursts, 1 ms
  blocks within 20 dB of the loudest, at least 5 ms apart with the level 6 dB lower in
  between), *decays slowly (no clear tone)* (50 ms or more, broadband: a loose part near the
  tube, a tube on the edge of microphony) or *quiet*. A tap that stays within 12 dB of the idle
  noise is quiet.

**Results.**
- **Top**: the selected tap's waveform (CH1 and CH2 in their colours), the trigger level
  dotted, the matching reference tap dashed and grey.
- **Middle**: its **spectrogram**, time against frequency, colour = level in dBV per 24 Hz bin
  (4096-point FFTs every 5 ms; a tone of 1 V rms reads 0 dBV), the top 70 dB in colour. A
  microphonic tube is a horizontal line at its ring frequency, fading out to the right;
  crackle is a row of vertical streaks; a plain thump a short smudge at low frequencies.
- **Table**: per tap its number, **name**, the channel judged (the worse of CH1 and CH2),
  peak, ring frequency, decay, verdict and the reference. The worst tap (a ringing one
  before a crackle before a slow one, then the longest) is marked **★** and bold, the
  loudest peak bold. A ⚠ at the peak: the range clipped (the peak is higher, the decay
  longer). **Double-click a name** to rename the tap after its tube (e.g. *V2a*); typing
  *Tap N* again makes it unnamed. Selecting a row shows that tap above; a new tap is shown
  as it comes.
- **Result box**: the idle noise, trigger level and ranges; the worst tap with its verdict
  and what to do about it; the other taps that are not quiet; the loudest one; and, with a
  reference, each tap against its reference tap.
- **Reference**: *Store as reference*, swap the suspect tube, *Clear taps*, arm and tap again.
  A named tap is compared with the reference tap of the same name, an unnamed one with the
  reference tap of the same number (tap in the same order). The *Reference* column and the
    Result box show the reference's verdict next to the new one. Simulated taps are never compared with a reference of real taps, nor real taps with a simulated
reference: the Result box says so (⚠); clear the reference and store a new one. A list that
holds simulated and real taps (armed in Simulate, then on the HS3 without *Clear taps*) marks
the simulated ones *(sim.)* in the table and the Result box, with a ⚠ count of them: they are
not measurements of the amplifier.
- **Export CSV…**: one row per tap and channel (peak, dB re the noise, ring frequency, tonal
  share, decay and whether it was still above the target at the record's end, bursts and
  their span, verdict, range clipped, the ★ and loudest marks, and the reference tap's name, verdict, ring frequency, decay and peak, and whether the tap was
simulated), after the trigger level and the idle noise. The file is tagged *simulated* (or
*partly simulated*) from how the taps were made, not from the last arming.

Tap once: when the waveform shows two thumps the pencil bounced, and three quick ones can read
as a crackle; tap again. Tap every tube the same way, not too hard, and the chassis between the
tubes for comparison: every tap gives some thump through the sockets and the wiring. A tube
that rings only when tapped hard, much like its neighbours, is usually fine; one that rings for
100 ms or more, or much longer than the same type in the other channel, is microphonic.
Swapping it with its partner in the other channel moves a microphonic tube's ring to that
channel. Leaving the tab or **Stop all** stops an armed test.

In Simulate a tap comes every 2 s of simulated time (the waits are shortened): six taps in
turn, most of them quiet thumps of 9 … 23 mV, one tube ringing at 2.3 kHz for about 180 ms
and one crackle, repeating; CH2 picks up a little of each thump. The sequence always runs
hum & noise, not this mode.

### B+ ripple map

![B+ ripple map](screenshots/bplus_ripple.png)

*Screenshot: Simulate, the four nodes of the simulated supply measured. The RC stage after the
choke has a 47 µF capacitor that works as 12 µF (dried out): 31 dB where 43 dB is expected.
The verdict is *check*, as less than 1 mV is left there. At the input stage the ripple is too
small to read.*

Hum at 100 Hz says the B+ filtering lets ripple through, but not where. This mode follows the
ripple along the B+ chain, node by node: the DC and the ripple at each node, each filter
stage's attenuation against what its components should give, the capacitance that actually
works there, and the rectifier's balance at the reservoir.

> [!CAUTION]
> **⚠️ DANGER: B+ is lethal, and too high for the HS3's inputs without a 1:10 probe.** This mode
> is DC coupled, so the probe divides the DC. Don't leave the probe on B+ when you go to an AC
> coupled tab: read [High voltage and AC coupling](#high-voltage-and-ac-coupling).

**Wiring**: amplifier off and the capacitors discharged, **B+ is lethal**. **CH1 through a 1:10
probe**, its ground on the chassis; CH1's probe factor 10 (Amplifier tab, [Probes and
units](#probes-and-units): *CH1 probe / divider*; the probe's measured ratio, e.g. 9.96, is
fine; a run on the HS3 is refused below 9.5). Switch on, no signal, the input shorted, warmed
up. Hold
or clip the probe on one node after the other, starting at the reservoir.

**The table of nodes**: four rows to start with (Reservoir, After the choke, Screens / driver,
Input stage); *Add node* and *Remove node* change them, and the names can be edited. For each
stage choose its **Filter**: *First node (reservoir)*, *RC* (enter the series resistor and the
node's capacitor as marked), *LC (choke)* (the choke and the capacitor), *Other* (no values:
only the attenuation is shown) or *Same node again (branch)* (see below). Resistors are read in Ω, chokes in H, capacitors in µF, with or
without the unit: 4700, 4.7k, 4k7 or 4.7 kΩ; 10 or 10 H; 47, 47 µF, 100n or 40 MFD. A value
that can't be read (*47/450*) turns red. Select a row and **Measure node** (about 12 s); the
next row is selected after it. Values entered or corrected later are taken at once.
Each row is compared with the row above it, so the table holds one chain. For a **second branch**
from the same node (left and right driver supply, or screens and input stage both after the choke),
add that node once more as *Same node again (branch)*, measure it again and put the branch below it;
straight below the first branch a good capacitor can read as a fault. That row gets no verdict of
its own: the limits for the rectifier halves hold at the reservoir only, as a choke lowers the
2 × mains ripple about four times more than what is left at the mains frequency. Keep *First node
(reservoir)* for the reservoir itself, and for that of a second supply (bias, a second rectifier).
*Rectifier*: full-wave (two anodes, two diodes on a centre tap, a bridge: the ripple is at 2 ×
mains) or half-wave (at mains).

**How it measures**: DC coupled throughout. First the DC on the largest range (±800 V through
the probe), then eight records of 1.34 s on the smallest range that holds the node's voltage,
analysed as on the Hum & noise page (mains measured, lines at 1 … 6 × mains). *Ripple total* is
the sum of those lines, without the noise. The range of the DC is far larger than the ripple, so
the smallest ripple that can be read is about 0.2–0.5 mV at the probe tip, estimated from the
converter's steps and not yet checked on the HS3. Ripple below that gets only the upper bound
(*< 12 mV*): *Ripple total* shows “–” and its cells in the CSV are empty. That is enough to judge the reservoir and the
first stages; of the last, quiet nodes you often get only *at least so many dB*.

**Reading the result** (table, plot and the text on the right):

- **Atten.**: the ripple at the node before over the ripple here, at the ripple frequency.
  **Expected**: what the stage gives with the values entered: RC |1 + jωRC|, LC |1 − ω²LC|,
  with the stage behind it counted as a load (a tube stage's load is small against the
  capacitor's reactance and is not). **C works as**: the capacitance that gives the measured
  attenuation. Behind a small series resistor the next capacitor filters this node too: a dead
  16 µF before 100 Ω and 100 µF would otherwise pass as good. The next capacitor counts with
  the value it works at where its own node was measured, else as marked. Where it filters the
  node over three times more than the node's own capacitor does, there is no verdict. There is
  none either while the next node is not measured, when its capacitor could be the open one: the
  text then asks to measure it next. Below 75 % of the marking is *check*,
  below 50 % a *fault*: a dried-out or open electrolytic. Where less than 1 mV of ripple is
  left it is *check* at most (between 50 and 75 % the text says *ageing*, as above 1 mV):
  5–500 µV can come through the ground, between the point the probe is grounded at and the
  capacitor's own minus lead. Move the probe's ground clip to that minus lead (amplifier off,
  capacitors discharged), measure again, and replace the capacitor only if the ripple stays. ≥
  marks a lower bound: the ripple here is too small to read (below about 0.2–0.5 mV), so the stage attenuates at least that much. A lower bound under 6 dB (with values
  entered: one that does not show the capacitor working as at least 75 % of its marking) leaves
  too little to judge: no verdict. An RC or LC stage without its R (or L) and C gets no OK
  either: the verdict says which value is *missing* or can't be read, as a good attenuation
  alone does not show a capacitor that has lost most of its capacity.
- **Reservoir**: with a full-wave rectifier the mains component should be small. Over 20 % of
  the 2 × mains ripple: the rectifier halves differ (a tiring tube section); over 50 %: one
  half is weak or open, or the HT winding halves differ. Ripple over 5 % of B+: a small or
  tired reservoir capacitor, or a heavy load.
- **More ripple than the node before**: the probe order is wrong, the node's capacitor is open,
  or ripple arrives through a ground return shared with the reservoir (*check* below 1 mV, as
  above).

The table of nodes (names, filters, R or L and C) is stored in the settings files and goes
back to the four default nodes with *Reset all settings to defaults*; the measured values are
not stored. A node measured in Simulate shows *(sim.)* after its DC and *(simulated)* in the
text; between a simulated node and one measured on the HS3 there is no attenuation. The CSV
is tagged *simulated* (or *partly simulated*) from how the nodes were measured, not from the
Simulate box at export, and each row has a *simulated* column.

*Clear values* forgets the measured values (the nodes and components stay); *Export CSV…*
writes every node.

### Crackle hunter / warm-up log

![Crackle hunter / warm-up log](screenshots/crackle_log.png)

*Screenshot: Simulate, ten minutes from power-on. CH1 crackles on its own (a plate resistor in
the simulated amplifier); the stars are pops in both channels at once. The hum rises as the
tubes warm up and settles after about 3½ minutes; the DC offset rises, then drifts down. A click
is selected: grey the output, yellow what the detector sees above 1 kHz.*

Some faults show only now and then: a crackle every few minutes, a pop when a thermostat
switches, a noise that comes once the amplifier is warm. This mode records the outputs back
to back for minutes or hours and keeps every event with its time and waveform, and the hum,
noise and DC of each record: the warm-up of an amplifier switched on after the log started.

**Wiring**: generator off, the amplifier input shorted (or its source connected), the outputs
on their loads → CH1 / CH2, 1:1, as for Hum & noise. For a **warm-up log**, start the log
with the amplifier switched off, then switch it on.

| Setting | Meaning |
|---|---|
| Channels | CH1 + CH2 (to tell one channel's crackle from what reaches both), CH1, or CH2 |
| Range | DC coupled, default ±0.8 V: the noise and most crackles fit; a switch-on thump may clip (its events are marked *clipped*) |
| Duration | 5 min … 8 h, or *Until Stop* (default 30 min) |
| Event at | Default 8 × the noise: an event is the output above 1 kHz exceeding this many times its noise. Lower (down to 6 ×) finds smaller clicks, and more false ones |

**How it measures**: records of 0.67 s (16 bit, 97.7 kSa/s), one after the other; each record
is analysed while the next one is recorded, so only the HS3's dead time between records is not
recorded (the summary gives the share recorded, about 97 %; less on a PC that needs more than
0.67 s to analyse a record). Per record and channel: the DC (the mean), hum and noise (as on
the Hum & noise page), and the events: the record high-passed at 1 kHz (above the hum and the
rectifier buzz), its noise measured robustly in blocks of 5 ms (median absolute deviation; a
block with a peak beyond 6 × its noise holds an event and does not count), and every stretch
beyond the threshold times the noise of the clean blocks within about 20 ms, joined when less
than 5 ms apart. So the threshold follows a real change of the noise at once (the amplifier
switched on, standby to operate, the volume turned up), while crackle does not raise its own
threshold. A noise-like or ringing burst (a frying resistor, a parasitic oscillation) peaks at
only a few times its own noise, so its blocks would look clean. A run of blocks whose noise is
more than 2.5 × the noise around it (within about 250 ms, or the noise of the last records if
that is lower) is therefore a *burst* when it comes back down: its blocks do not count, and
their threshold is the noise on either side of it. The noise of the last records is the median
of the last 30 or, after a lasting rise, the new noise level at once. Whether a rise at the end
of a record comes back down is seen at the start of the next one, so each record is analysed,
and shown, once the next one is in (the last one when the log ends). A rise that lasts more
than 0.5 s is a new noise level when it is steady: its level scatters from one 5 ms block to
another no more than that of steady noise can (12 %; more for noise in a narrower band, 16 %
with a phono stage's treble roll-off, about 35 % in a band of 1 kHz), or of an oscillation by
no more than 17 %, leaving out what repeats with the mains (a rectifier buzz) and a slow rise
or fall. Otherwise it is a long burst (frying, dense crackle, an unsteady oscillation). So hiss
or an oscillation that comes on and stays steady is no event: the noise plot shows it. Frying
whose level varies by less than about 20 % (30 % in hiss with little left above 1-2 kHz) can
pass as steady too, so look at the noise plot as well. Hiss in a band of less than about 700 Hz
(a sharp resonance), on the other hand, can be logged as long bursts for its first 10 s. Frying
that goes on for more than about 10 s (less near the start of a log) becomes the noise of the
last records itself, and then only its peaks are events. Loud blocks that alternate with quiet
ones (a rectifier buzz ringing after each charging pulse) are no burst; a burst on such a buzz
is still found by its own unbroken run of loud blocks. So a burst of a few ms up to 0.5 s is
found however loud, also on a rectifier buzz, at the moment the noise rises for good and after
it, and at the start or the end of a record. An event that goes on into the next record is one
event, with its own start, its highest peak and its whole duration, and is shown with the
record it ends in. Only what is loud from a record's first half ms goes on from the record
before, judged by that half ms's own level: a click or burst that starts after it (also after a
rectifier's ring that stays below the threshold), or a much louder one after the burst has
dipped for a ms, is an event of its own, and a burst that ended in the dead time before it is
still found. Only a burst still going on in the last 5 ms of the log is not counted: nothing
after it shows that it ends. A record with no clean block, or with many small pops, uses the
lower of its own noise and the noise of the last records, except where its noise has risen
(more than 1.25 × that in clean blocks without small pops, or a new noise level): a rectifier
buzz's ring can look like many small pops, and a rise of the noise on a buzzing amplifier (the
volume turned up) is still a level, not crackle. Nothing below three steps of the converter is
an event (73 µV at ±0.8 V). Under 2 ms is a *click*, longer a *burst*. An event is marked
**both** when one in the other channel starts within 3 ms of it, or when they overlap as one
disturbance does: each covers at least half of the other, and one of them at least 80 %. (One
that swells in, or comes in pieces, is seen later and for less long in the channel where it is
weaker.) Two channels that crackle on their own overlap like that by chance only rarely, 1 or 2
events in 100. Where the other channel's noise has just risen at the record's end, the event is
shown with the next record, which tells whether that rise is an event at all. Events that keep
their place in the mains cycle (within 0.6 ms, at the mains frequency measured from clear hum,
or without clear hum at one near 50 or 60 Hz that fits them) are **mains pulses**, one or two a
cycle: a rectifier's switching or a lamp dimmer, not crackle. It takes about a dozen within
10 s to tell; those shown before are renamed then. Pulses a few ms apart (a rectifier that
switches on and off in each half cycle, or a rectifier and a dimmer) are one event, on 60 Hz
mains even a whole record of them; it is a mains pulse when each of its parts keeps its place. A faint part
(less than 1.5 × the threshold) out of step counts as crackle too, unless three or more others
keep its place in the half cycle. Where the other channel shows mains pulses, a faint event at their
place is one too: a pulse that passes the threshold only now and then in the weaker channel. A record that began a few ms late (a busy
PC) is judged by its own pulses. One more than 3 × as high, or 2.5 ms longer, than the pulses
is still an event of its own. One that stands out less (at least 20 % higher or 0.5 ms longer,
more where the pulses differ much) is a pop in both channels when an event in the other channel
that is no pulse starts within 3 ms of it. Pulses in one channel still hide some of these:
about 3 in 10 are counted for each channel on its own, so remove the pulses first. The log's
first record has no earlier noise to compare with: a burst that fills more than about half of
it is taken for its noise. The first 400 events keep their waveform (10 ms before, 40 ms
after).

The log goes on when another tab is shown (the HS3 stays busy); Stop or Stop all (F12) ends
it, and it ends by itself at the chosen duration.

**Reading the result**:

- **Event timeline** (top): each event's peak against time, ● in one channel, ★ in both.
- **Hum and noise** (middle, — hum, - - noise) and **DC offset** (bottom) against time: the
  warm-up, a drift, a jump. The three plots share the time axis and show the whole log as it
  grows. Drag or zoom with the mouse to look closer; the **A** button in a plot's lower left
  corner shows the whole log again.
- **Summary** (right): the time logged and recorded, per channel the events (clicks, bursts,
  mains pulses, in this channel only), their rate, the biggest, hum and DC from start to end
  (with one channel logged nothing is said about *in this channel only*: whether the other had
  the same events is not known, so log CH1 + CH2 to tell a part in one channel from the mains
  or the supply), and the time after which the hum stayed within 1 dB of its final value.
- **Events table**: time, channel (or *both*), peak, duration, kind; click a row for its
  waveform: grey the output, in colour the part above 1 kHz that the detector sees. It lists
  the newest 2000 events; a selected event stays selected while new ones come in, until it
  leaves the list. A log keeps the first 20 000 events, and the first 2000 mains pulses, one by
  one; after that one every 10 s, and the others are only counted. The summary and the CSV say
  so, and their counts are of all events.

What it tells you:

| Seen | Likely cause |
|---|---|
| Events in **one channel only**, 1 per minute or more | A part in that channel: a carbon-composition plate resistor (the classic), a leaky coupling capacitor, a noisy tube, a cracked solder joint, a dirty switch or pot. Tap gently, warm one part with a hair dryer or cool it with freezer spray while the log runs, and see the rate change |
| *Faint clicks* in one channel, hardly any more than 1.5 × the *Event at* level (less than one such click a minute, and less than a fifth of all) | Crackle, or pulses of the rectifier or a dimmer that only just pass it: no verdict. Measure again with a lower *Event at*, which shows more of them and so whether they keep step with the mains. With *Event at* at its lowest (6 ×): switch dimmers off and log again while tapping the parts gently |
| Occasional single clicks in one channel | Watch: a rate that rises over hours or days points at a part going |
| **Seconds of frying or dense crackle** in one channel only (a burst longer than 0.5 s) | The same parts as above, or an oscillation that comes and goes. It is one event, however long, so the rate per minute stays low: the result names its length |
| Events in **both channels at once** | From what the channels share: the mains (a fridge, a heater thermostat or a light switch nearby), the power switch or fuse contacts, the rectifier, the B+ capacitors, the heater supply |
| **Pulses at 100 Hz** (120, 50 or 60 Hz), in step with the mains | The rectifier's switching (silicon diodes), or a lamp dimmer on the same mains: no crackle. Switch dimmers off; try a snubber across the rectifier or the HT winding |
| Hum settling late, or rising again after it settled | A heater–cathode problem in a tube (compare the channels, swap tubes), a hum source that heats up |
| DC offset that drifts or jumps | In an amplifier with an output transformer, the DC at the speaker should stay near 0: a jump means the secondary's return is broken. In an OTL or a solid-state amplifier, drift is the output stage's bias settling |

*Export CSV…* writes the summary, every record (time, DC, hum, noise per channel) and every
event kept one by one.

## 21. Settings files (File menu)

All parameters on all tabs (frequencies, amplitudes, ranges, channels, analysis options, the
device name and notes, the B+ ripple map's table of nodes…) plus the open tab and window size
can be stored in an **XML settings
file**. The **Simulate** boxes are not stored: a run that starts simulated would give results
that look real.

| File menu | Function |
|---|---|
| **Open settings…** (Ctrl+O) | Load a settings file. Entries that do not exist (e.g. from an older version) are ignored. Values that cannot be applied as saved — outside the allowed range (then set to the nearest limit) or no longer one of the choices — are listed afterwards (at start-up in the status bar) |
| **Save settings** (Ctrl+S) | Save to the current file (asks for a name the first time). A Load value that is typed but not yet confirmed (Enter, leaving the field, or a choice from the list) is not saved: the file holds the load in use. The old file is replaced only once the new one is written completely: when a save fails (a full disk, for example), a message says so and the old file stays as it was. If another program holds the old file so that it can only be written over, and that fails half way, the new version stays beside it and the message names it |
| **Save settings as…** (Ctrl+Shift+S) | Save under a new name; a dated name such as `settings_2026-12-13_1530.xml` is proposed. When the folder *Documents\HandyAudioAnalyzer* cannot be made, the file window opens all the same: choose another folder there |
| **Reset all settings to defaults** | Every parameter back to its starting value (asks first) |
| **Exit** | Close the program |

- The window title shows the current settings file.
- **On start** the program reopens the settings file used last, so it starts as you left it
  (when you saved). If that file cannot be read, or is no longer there (renamed, deleted, or
  Documents moved), the status bar says so (the file name and the reason or folder), and every setting is at its default, the generator limit and Max. output power
  included: check them before measuring. The message stays until you open or save a settings
  file, or another message replaces it.
- **On close**, and before opening another file, the program asks whether to save changed
  settings: *Save as new…* (proposes a new file name), *Save* (overwrites the current file),
  *Don't save*, or *Cancel*. Switching tabs alone does not count as a change.
- Files are kept in *Documents\HandyAudioAnalyzer* by default. They are plain XML and can be
  read or edited in any text editor.
- A control character that XML cannot store (for example Word's manual line break; Device and
  Notes already turn it into a space as it is typed or pasted) is saved as a space, so the file
  can always be read back. A settings
  file saved by an earlier version that holds such a character still opens; the character reads
  as a space.
- Not stored: measurement results (save those with *Export CSV…*), reference traces (the Bode,
  Feedback loop and FFT tabs export them from the slot's ⋯ menu), and the theme and the
  start-up tab, which the Settings menu remembers on its own. A settings file reopened at
  start-up does not change the start-up tab; opening one later shows its saved tab. The
  **Show** checkboxes of THD vs power (also *Gain compression*) and THD vs frequency (THD, THD+N,
  H2, H3) are stored; older files simply lack them.

## 22. Light and dark theme

**Settings → Start-up tab**: the tab the window opens on, *Bode plot* by default. The choice is
remembered (per Windows user, like the theme) and takes effect at the next start.

**Settings → Theme**: *Light*, *Dark* or *Follow Windows* (default). Switching is immediate and the
choice is remembered. In the dark theme CH1 / gain traces are yellow and CH2 / phase traces
cyan, as on most bench oscilloscopes; panels are blue-grey, plot areas a shade darker, and the
selected tab's name is orange and bold, the others are light grey. A progress bar's text is
dark over the filled part and light over the empty part in the dark theme, and the other way
round in the light theme, so it stays readable from 0 to 100 %. A reference colour chosen as
white stays white in the dark theme instead of becoming the plot background.

## 23. Command-line Bode sweep

```powershell
python bode_hs3.py --fstart 10 --fstop 1e6 --points 60 --amplitude 1
python bode_hs3.py --simulate            # without hardware
python bode_hs3.py --help
```

Writes `bode.csv` and `bode.png` (matplotlib). Points are spaced evenly on a log axis.
When the generator could not be switched off at the end, a warning says so and the exit code
is 1.

## 24. Measured performance of the HS3

Measured on an HS3-10 with python-libtiepie 1.5.7.

| Quantity | Value |
|---|---|
| Inputs | 2, ±0.2 … ±80 V, 1 MΩ ∥ 40 pF, DC/AC (AC: −3 dB at 1.5 Hz); 200 V absolute maximum |
| Resolution / max. sample rate (set and read back) | 12 bit 10 MSa/s · 14 bit 3.125 MSa/s · 16 bit 195.3 kSa/s. No 8-bit mode: the HS3-10's driver offers 12/14/16 bit only and refuses 8 |
| Max. record length | 131 072 samples per channel, at every resolution |
| Generator | sine/square/triangle/DC/noise, up to 2 MHz, ±12 V, 50 Ω; amplitude accuracy 0.4 %; noise 0.9 / 1.3 / 1.5 mV rms on its 0.12 / 1.2 / 12 V ranges (datasheet), which limits single-channel THD+N to about −53 dB at 1 V pk; reference mode cancels it. Maximum output current not specified: keep the Output impedance tab's amplitude modest (12 V pk through 50 + 22 Ω is about 0.17 A) |
| Generator, arbitrary mode | sample rate 50 MHz ÷ an integer; buffer up to 262 144 points, rounded up to a power of two and stretched to fit; the data is **scaled to peak 1** (a buffer at 0.25 plays at full amplitude, so levels are set with the amplitude) |
| Generator square wave | edges faster than 0.1 µs (one sample at 10 MSa/s); the inputs settle by 1–2 % in the first µs after a step |
| Wideband floor, 20 kHz – 5 MHz, 10 MSa/s | largest line 0.15 mV (idle, 0.2 V range), 1 mV at 4.6 MHz (1 kHz sine, 8 V range) |
| Generator and sampling clock | shared (measured frequency equals the setting to 2·10⁻⁹) |
| Bode loop-back flatness, 10 Hz – 2 MHz | ±0.12 dB, ±0.4° |
| Single-channel THD (generator + input), 1 kHz, 1 V | −70 dB (mostly the generator's H2) |
| Two-channel reference floor | −80 dB THD |
| Noise of the averaged harmonics, 64 captures | −119 dB |
| Attenuator switch-over | at the 2 V range (≈ 12 dB more noise from there up) |

These are the datasheet figures. The driver *reports* twice as much (`sample_rate_max`
6.25 MSa/s at 14 bit and 390.6 kSa/s at 16 bit, `record_length_max` 262 144), also with only one
channel enabled, but the HS3 never sets more than the values above, so the program reads back
what was really set instead of trusting the reported maxima. Using one channel instead of two
gives no higher rate or longer record. The datasheet's 256 k record at 8 bit does not apply
here, because this unit has no 8-bit mode. The instrument also rounds requested sample rates
*down*; the program compensates for that.

## 25. Troubleshooting

| Problem | Cause and remedy |
|---|---|
| *No TiePie instrument found* | Another program is using the HS3 — while it does, the HS3 is invisible to every other program. Close the other program (or stop its measurement) and try again. Otherwise check the USB cable and the WinUSB driver. |
| Hum & noise: hum changes when cables are moved or the laptop charger is unplugged | A ground loop through the measurement setup (HS3 → USB → PC → charger → mains earth). Run the laptop on battery, or use one ground point. |
| Gain test or Bode stereo gain slightly low with a low-impedance input | The generator's 50 Ω output loads down into the input (0.7 dB into 600 Ω). Use Bode *Transfer* mode with CH1 on the amplifier input. |
| Overload recovery stops: *the burst reached … more than twice the power limit* | The amplifier does not clip near the power limit of the Amplifier tab (with +12 or +20 dB the program finds this out with a +6 dB burst first). Set that limit to about the clipping power, or lower the overdrive. |
| Square & stability: *coarse: a sample every …* under the rise time | At 40–100 Hz the sample rate is lowered to fit 4 periods. Measure the edges at 1 kHz (10 kHz for a fast amplifier). |
| XY transfer: a crossover kink at 1 W that is gone at full power | Compression lowers the gain fitted over 20–60 % of the peak, so the region around zero reads steeper (above 100 %) and hides the kink. Judge the crossover at 0.1–1 W and at 200 Hz or above |
| Bias & balance: a current of a few mA with the amplifier off | The HS3's own offset (a few mV). Short the probe tips and click *Zero* |
| Bias & balance: *Calibration not stored* | CH2 reads the same as CH1: the series resistor is not between them |
| *Instrument busy* | Another tab in this window is using the HS3. Stop it there (switching away from the scope tab stops it automatically). |
| Bode gain not flat in loop-back | Up to ±0.12 dB / ±0.4° is the instrument's channel mismatch. More than that: check the cables and the T-piece. |
| Scope shows nothing in *Normal* trigger mode | The trigger level is outside the signal. Drag the trigger line into the signal or use *Auto*. |
| Distortion tab: high THD+N, normal THD | Aliased out-of-band content (generator images) or too large an input range; use a smaller range and/or an RC low-pass on the generator. |
| Distortion tab: "upper limit" instead of a value | The harmonics are below the noise of the average. Increase the number of captures. |

## 26. Project structure

| File | Contents |
|---|---|
| `tiepie_gui.py` | Main window (Stop all, tab management), Bode tab, frequency axis |
| `loop_tab.py`, `loop_gain.py` | Feedback loop tab (loop-gain sweep, live trim, what-if, Suggest Cfb) and its analysis (margins, Nyquist / Nichols, compensation and load what-if, model amplifier for Simulate) |
| `HandyAudioAnalyzer.pyw` | Start without a console window; start-up errors to a message box and a log file |
| `amp_tab.py` | Amplifier tab: setup shared by all tabs, limits, gain test |
| `wiring_sketch.py` | Drawn wiring sketches of the Amplifier (gain test) and Output impedance tabs |
| `sequence_tab.py` | Test sequence tab: runs the other tabs' measurements in turn, wiring prompts, HTML/PDF report, power-up thump recorder |
| `dut_info.py` | The device name and notes as `#` lines for every CSV export |
| `bode_hs3.py` | Bode measurement core (HS3 + simulated backend, sine fit) and command-line tool |
| `bode_balance.py` | Bode response summary: −1 / −3 dB points, peaking, polarity, CH1 − CH2 balance |
| `bode_refs.py` | Bode reference-trace slots and CSV import/export |
| `bode_cal.py` | Bode loop-back calibration (store, interpolate, apply, file) |
| `scope_tab.py` | Oscilloscope tab and the shared instrument lock (`DeviceGuard`) |
| `plot_cursors.py` | Measuring cursors of the plots (Oscilloscope, Bode, FFT, Square & stability): pairs of lines, placing and dragging, the readout |
| `ref_slot.py` | Reference slots per channel (Oscilloscope, FFT, Square & stability): colour, show / hide, Store, Clear; on the FFT tab a menu with Load and Export |
| `spectrum_csv.py` | CSV files of the FFT tab's reference spectra: save and load |
| `hs3_common.py` | Shared HS3 helpers: stop on request, generator ramp-down, probe factors, safe release (generator off, device freed) |
| `levels.py` | Output-level fields (power in W, shown and typed as W, V rms, dBV or dBu) |
| `thd_tab.py`, `thd_analysis.py` | FFT tab and its pure-numpy analysis |
| `power_tab.py` | THD vs power tab (level-stepping sweep, simulated tube amplifier) |
| `gain_compression.py` | Gain compression of a THD vs power sweep: small-signal gain, power at 0.1 / 0.5 / 1 / 3 dB |
| `headroom.py`, `headroom_analysis.py` | THD vs power, Dynamic headroom: the IHF burst worker, the simulated amplifier with a sagging supply, the page, and the analysis (burst finding, harmonic fit, droop, power at the threshold, supply time constant) |
| `freq_tab.py` | THD vs frequency tab (fixed power or power bandwidth, mains-avoiding frequency grid) |
| `grid_block.py` | Grid blocking at the output-tube grid (Overload recovery, CH1 at the grid): bias, peak envelopes, recovery fit (shift, τ), grid-current onset, node check, simulated grid |
| `step_tab.py`, `step_analysis.py` | Square & stability tab (square wave, oscillation check, overload recovery, simulated amplifier) and its analysis (period folding, rise time / overshoot / ringing / tilt, wideband lines, burst envelope) |
| `xy_tab.py`, `xy_analysis.py` | XY transfer tab (simulated push-pull amplifier) and its analysis (cycle folding, phase alignment, linear fit, incremental gains) |
| `balance_tab.py` | Bias & balance tab: cathode-current readout, push-pull balance, input impedance, output transformer, output transformer model (simulated backends) |
| `opt_model.py` | Output transformer model: the equivalent circuit fitted to the secondary's impedance sweep (winding resistance, leakage and magnetising inductance, winding capacitance, core loss), referred to the primary, the predicted response and source impedance |
| `drive_mode.py`, `drive_analysis.py` | Bias & balance, Output stage under drive: the power steps and Live trim, the plots, and the analysis of the two cathode currents (fold, AC balance, H2 of the difference current, conduction angle, class-A limit, verdict, two-tube model for Simulate) |
| `impedance_tab.py` | Output impedance tab (current injection, damping factor, simulated amplifier) |
| `crosstalk_tab.py` | Crosstalk tab (synchronous detection, noise-limit detection, simulated amplifier) |
| `imd_tab.py`, `imd_analysis.py` | IMD tab (arbitrary two-tone buffer, simulated amplifier) and its analysis (phase-aligned averaging, SMPTE / DIN / CCIF figures, reference subtraction) |
| `hum_tab.py`, `hum_analysis.py` | Hum & noise tab and its analysis (hum lines, noise without hum, A-weighting) |
| `bplus.py`, `bplus_analysis.py` | B+ ripple map (Hum & noise) and B+ sag (THD vs power): the workers, simulated supplies, pages and CSV, and the analysis (ripple per node, filter attenuation, sag against power, rectifier verdict) |
| `crackle.py`, `crackle_analysis.py` | Hum & noise, Crackle hunter / warm-up log: the long recording worker, the simulated warming amplifier, the page (event table, snippet, noise and hum trends, CSV), and the analysis (high-pass, robust noise level, events per channel, both-channel events, settling time, verdict) |
| `tap_test.py`, `tap_analysis.py` | Hum & noise, Microphonics tap test: the HS3 level trigger with pre-trigger, the worker (idle noise, re-arming after each tap), the simulated amplifier with taps, the page (waveform, spectrogram, table, reference, CSV), and the analysis of a tap (peak, decay, ring frequency, crackle bursts, verdict, spectrogram) |
| `diana/` | Distortion analyzer: `engine.py` (analysis), `scope.py` (HS3 driver + simulator), `runner.py` (measurement loop), `distortion_tab.py` (UI), `tests/`, `HARDWARE.md` (measured instrument facts) |
| `theme.py` | Light/dark themes and the Settings menu (Theme; `tiepie_gui.py` adds Start-up tab) |
| `settings_store.py` | Settings files (XML) for the File menu; the safe replacement of a file, also used for the Bode calibration |
| `app_info.py` | Program name and version |
| `si_units.py` | Frequency/time parsing and formatting |
| `hs3_*.csv/png` | Example loop-back measurements of an HS3-10 |
| `requirements.txt`, `requirements-dev.txt` | Tested package versions; tools for the tests and plots |

## 27. Running the tests

```powershell
python -m pytest tests diana/tests -q
```

The whole suite takes about 20 minutes. Earlier tests leave their windows open, so in one
process a later theme switch (`test_review8_theme.py`) can take minutes; run the files in a few
groups if that gets in the way.

4243 tests in `tests/` check the hum & noise analysis: hum lines and mains frequency (50 and 60 Hz),
noise without hum and A-weighted noise against theory, a stray tone at a mains multiple that
is not counted as hum, a record too short to separate the lines, and the band edges; and the
THD-vs-power helpers (power at a THD level, frequency list, gain compression); the
output-impedance maths
(round trip with and without a load, complex Zout, "open" detection); the crosstalk helpers
(complex averaging, upper limit in the noise, generator level); the IMD analysis (frequency
plan on the scope grid, products of a known non-linearity against theory, upper limits,
reference subtraction; the multitone plan, even and odd order against a direct calculation,
its noise figure, the sweep levels); the sequence report panel (Back, Back to log); the THD-vs-frequency helpers (frequency grid clear of the mains lines,
half-power edges of the power bandwidth); the square-wave and stability analysis (overshoot,
ringing frequency and ζ of a 2nd-order system, tilt and f<sub>L</sub> of a high-pass, an
oscillation on half the cycle found with its sidebands, the burst buffer, gain recovery with a
known time constant, and grid blocking at a simulated output-tube grid: bias, clamp, shift,
τ and the grid-current onset, with hum and with cathode bias); the loop-gain analysis (phase and gain
margins of loops with known margins, polarity, conditional stability, refinement of the
crossings, the compensation and load what-if against a model amplifier, Suggest Cfb, the
closed-loop wirings against the true T and the divider foot's sensitivity to Rk/Rfb) and the
Feedback loop tab in Simulate (all three wirings, the foot's T following a corrected Rk, the
wiring texts and sketches); the B+ supply (the RC and LC stage formulas and their inversion,
a dried-out capacitor found from synthetic ripple, the rectifier's balance, the sag levels,
the ripple map and the sag in Simulate, the 1:10 probe refusal); the crackle hunter (no false
events in quiet records, clicks and bursts with their times, events in both channels, the
running noise threshold, the settle time, every injected event of the simulated amplifier
found, a log in Simulate, CSV, Stop, a log that runs on when the tab is left); the output
transformer model (known transformers fitted back from noisy impedances, the leakage resonance
above the sweep, what is no winding refused, the values at the primary, the predicted low
−3 dB point against (ra' ∥ RL) / 2πLm, the mode in Simulate with the turns ratio from the
transformer sweep, the level limit, CSV, settings; a shorted turn, a load or a Zobel left on
flagged, a slow device close, the probe and no-CH2 refusals, the Simulate tags of the turns
ratio, the gain and the model; its Zs equal to the Thevenin impedance of
its own response, the Feedback loop tab's load what-if from one run with it as good as from
two runs); the output stage under drive (a gm mismatch hidden at idle
shown under drive, the conduction angle and class-A limit against a two-tube model, a known
bias shift, the power estimates, the refusals and stops of the steps, Live trim, CSV and
settings); the quick wins of the feature proposals (the least-damped pole's Q and decay
time in the Square wave result, the motorboating check's slow line and envelope pumping with
drift left out, and the FFT tab's H2 min-hold); dynamic headroom (the burst timing, the harmonic fit, finding
the burst and its droop, the power at the threshold, the supply time constant, the stepping
against a simulated sagging supply, the power and generator caps, a dead channel, Stop, CSV,
the reference, the settings, and the sequence keeping the sweep); the microphonics tap test
(ring frequency and decay time of known rings, a ring longer than the record, crackle, quiet
and slow taps, the trigger level, the spectrogram's calibration, the HS3 trigger set-up
against a fake scope with fewer pre-samples, the simulated taps through the worker with Stop,
a full list, Auto range and a level that does not fit, and the tab: mode switch, Arm and
Stop, the table, renaming, the reference, CSV, the busy guard, settings, the sequence keeping
hum & noise, a late `finished` of the other mode, and Stop all and leaving the tab);
the XY transfer analysis (gain and delay taken out, a crossover kink,
asymmetric clipping of an inverting amplifier, self-referenced against the output's own
fundamental); the bias and balance maths (imbalance and phase error, input impedance with the
HS3's input taken out, the open calibration, ripple of a cathode current); the Bode response summary
(−1 / −3 dB points of a band-pass, a 2nd-order peak, polarity, CH1 − CH2 balance, clipped
points left out); the FFT analysis (lobes of mains sidebands, harmonics at the band edge, window
leakage flagged, noise-corrected harmonics and upper limits); the oscilloscope readout (Vrms and
mean over whole periods, frequency with ripple and noise, fewer than one period); the Bode
calibration (a delay interpolated exactly, other input ranges flagged) and the reference CSV
reader (decimal comma, thousands separators, headerless and foreign-language files, `#` lines,
gain-only files); the test sequence's report helpers (tables, CSV with the device lines,
power-up thump figures) and step status rules; the load parser, the probe-gain check, the
lobe σ of each window and the "no harmonic in the band" case; and the FFT tab's mains lines
(hum levels and the mains frequency, supply sidebands, a line on the fundamental, no hum);
the probe factors (ranges and data of the Bode and FFT drivers in volts at the tip) and the
level units (W, V, dBV, dBu, typed and shown); the two-load output impedance (round trip,
a simulated sweep with the load change) and the speaker prediction (file formats, interpolation,
zero for an ideal amplifier); a harmonic just below Nyquist counted, at Nyquist left out; and
the false-harmonic rate in pure noise and the lobe-noise quantile against real windowed noise;
the Distortion tab's coherent frequency at K = 10 from 500 Hz to 2 kHz and its short
auto-range records at low frequencies; and the fixes of the second review (December 2026,
`test_review2_*.py`): no-harmonic and flat-record cases, IMD totals and thresholds, the
oscillation check's mask, levels and speed at low tones, the recovery guard, refused starts,
the THD sweeps' levelling and upper limits, level fields, sequence settings and gain, the
crosstalk threshold, the speaker choice restored, and the probe-range rounding; and the plot
layout (vertical axis titles next to their tick labels, the left and right margins, axes as
wide as their labels and stacked plots still lined up), the progress-bar
text colours and the selected tab in the dark theme, and the Qt message filter (the
harmless "precise timer" start-up warning), the THD vs frequency progress and empty-plot
range, the cursors on the Oscilloscope, Bode, FFT and Square & stability tabs, the FFT tab's
reference files (saved and loaded, saved again by a spreadsheet, from other programs), and the drawn
wiring sketches of the Amplifier and Output impedance tabs (in their tabs, following the
method, in the text and accent colours of both themes); and the fixes of the eleventh review
(`test_fix11_*.py`): a CH2 or CH1 lost mid-run in the Feedback loop and B+ sag never driving
past the limits, the divider foot's polarity range, Live trim never above its power, limits
lowered mid-step, the Simulate tags of the gain, the turns ratio, the transformer model, the
B+ map and the tap reference, a shorted turn and a Zobel flagged in the transformer model, a
slow device close, the crackle threshold following a rise in the noise (and the page's update
of an hours-long log), a B+ lead off mid-sag, B+ sag starting with
the device guard, the B+ node table in the settings, a missing settings file at start-up, and
the scope readouts in a narrow window and with ×10 probes (the time pair on the channel
table's header row, columns that keep their width); and garbage collection only in the GUI
thread (the program's timed collector; during the tests, `tests/conftest.py` switches automatic
collection off and collects after each test, as a worker thread that collected destroyed
leftover plots outside the GUI thread and hung); and the twelfth review's fixes (a Feedback
loop sweep whose loop gain falls below CH2's noise at the band end runs on, a stale what-if
and Suggest Cfb cleared when T changes, a sweep starting above the crossover, Zs from runs of
one kind; noise-like and ringing crackle bursts found while a lasting noise rise is not an
event, the crackle trend plots over the whole log, simulated taps marked in a mixed list; the
transformer model's CH2 check through a large series resistor, with a ×10 setting and with
mains hum on a floating tip; the scope readout as start-up tab; a supply that fails under
load in B+ sag); and the thirteenth review's fixes (`test_fix13_*.py`: a CH2 lead coming off
during an averaged Feedback loop point with series injection, the band end at few points per
decade, the wiring check for a mid-band first point, a sweep starting far above the crossover,
a lead coming off below a resonance, the what-if kept or cleared by what it used; crackle
bursts at a record's start or end and up to 0.5 s long, a rectifier buzz that is not a burst, a
new log's plots showing all of it; capacitive pickup on a loose CH2 tip in the transformer
model, its ×10 warning and its 20 µV message; the scope's channel table width when the probe
factor goes back down). And the fourteenth review's fixes (`test_fix14_*.py`: the blind
re-measure of a first Feedback loop point above 10 kHz kept within twice the target, a CH2 lead
coming back during an averaged point, mains hum not read as distortion, the refusal text below
100 Hz; a crackle burst on a rectifier buzz, at a record's edge and in the log's last record,
records analysed while the next one is recorded; the transformer model's pickup check with hum
and on a shorted-turn transformer, its re-read of quiet points and the probe settings and
warnings in its CSV). And the fifteenth review's fixes (`test_fix15_*.py`: a Feedback loop
point on a mains harmonic with hum, clipping at 50 and 100 Hz, the blind re-measure at low
targets and never with the loop closed; a pop at a record's start after a burst that ended in
the dead time; the transformer model's re-read within the generator limit, its pickup check on
a ×10 probe and its messages). And the sixteenth review's fixes (`test_fix16_*.py`: a CH2 lead
coming off around a Feedback loop point on a mains harmonic, ripple harmonics not read as
distortion, an averaged point re-ranged when a later capture clips, the first point of a
closed-loop sweep looked at first with a small level; a crackle burst that swells across the
dead time counted once; the transformer model's probe-tip hint, its ×10 tip tolerance, its
re-reads near mains and its readings scaled to a lowered generator limit). And the seventeenth
review's fixes (`test_fix17_*.py`: the Feedback loop's refinement after a CH2 lead comes off,
hum named only where the residual is mains hum, no raise after a distortion lowering; a noise
rise on a buzzing amplifier, a burst whose level varies or swells early and a click after a
rectifier ring in the crackle hunter; the transformer model's follow test, its series-element
test for pickup on a ×10 tip, its 'too faint' rule and Stop during the re-reads). And the
eighteenth review's fixes (`test_fix18_*.py`: an oscillation that starts during a Feedback loop
sweep or live trim at any target, noise and hum with the mains off nominal not read as
distortion, a slow wander of the output, a CH2 lead off or with a loose contact checked at
every frequency; long frying logged as one burst while steady hiss is a noise level, pops at
and after a noise rise, one event across two records; the transformer model's pickup check just
above the percentage bar and with the instrument's own errors, no model without its closing
re-reads; the Bode last-point row's warnings, tooltip and calibration, and the layout's gaps
and heights). And the nineteenth review's fixes (`test_fix19_*.py`: a Feedback loop sweep whose
CH2 lead is off from the start, noise and rectifier buzz at its first point, supply ripple on
the gain; frying seen in both channels, mains pulses, B+ values typed with their unit, a signal
below the converter's steps; the transformer model's pickup check with much hum, a load left
on, a core whose permeability depends on the level; the 3rd harmonic inside the band wherever a
THD limit ends a ramp, hum beside a harmonic, an output that falls when overdriven; Crosstalk
and Output impedance points moved off the mains, a square wave above 1 kHz that has not
settled, rings through the half period or carries an oscillation, a crossover kink moved off
zero; a sequence step's last warnings, a generator limit lowered during an offset ramp, a save
that fails half way, check boxes that depend on each other). And the twentieth review's fixes
(`test_fix20_*.py`: a load predicted only where Zs is known, an oscillation told from hum at
the lowest points, hum on a CH2 lead that is off, a Cfb proposed though better ones could not be
judged; a pencil that bounces and a slow decay in the tap test, B+ sag ended by hum or by
crossover distortion, its first level with a very sensitive input or a gain read in the
crossover notch, a negative B+, one channel logged by the crackle hunter; a clipped overshoot in
the square wave, also clipped differently up and down, a short burst with a high tone, the
kink's caution below 200 Hz, limits lowered during a capture; an external source that changes
its frequency, is switched off or is weaker than the hum, FFT references changed by a
spreadsheet and the other exports refused, reference files in the Windows code page or UTF-16,
the launcher without a console). `test_fix21_*.py` cover the twenty-first review and
`test_fix22_external.py` an external one (a Load changed during dynamic headroom, the same
harmonics at every burst length, a generator that does not switch off, clipped points and
measurements started by hand in a sequence, calibrations with a value missing, IMD upper limits
in a power sweep, files half written). `test_review22_*.py` cover the twenty-second review
(load margins where Zs is not known, ringing amplifiers during the climb and in repeated
rounds, ripple through the ground, transformers with a second resonance, a generator that stays
on, the window on a small screen). `test_fix23_external.py` covers a second external review (no
step after a generator that stays on, wiring messages while another run is on, more power than
allowed, a capture that never ends, clipped headroom points, gaps in a feedback loop sweep,
levels in volts, the device name in the report, the recovery file of a failed save).
`test_review23.py` covers the twenty-third review (gaps in a feedback loop sweep in the what-if
and Suggest Cfb, a cathode lead that comes off, limits raised during a climb, more power than
allowed at the point where another limit ends the sweep, references of other settings and in
other units, a sequence after the HS3 was unplugged). `test_fix24_external.py` covers a third
external review (too much power beside a channel without signal, the first small level with a
high gain and a low limit, clipped points and upper limits in the power at a THD, B+ sag on the
right range, stability across a gap, a second HS3 while the first one's generator is on,
measurements that need it off, the test power of each step, dBu and dBmV).
`test_fix25_external.py` covers a fourth external review (a Stop or a lower limit just before
the generator starts, closing the program during a sequence, a sequence after a clipped step,
the power of the Bode step, clipped points in a power at a THD and in Bode references, power
bandwidth around 1 kHz, frequencies in kHz, clicks in the thump plot). `test_fix27_external.py`
covers a fifth external review (a limit or a Stop while a tone is set up, a tone that does not
stop, a Bode step above Max. output power, a gain peak in a frequency sweep, B+ clipped with no
signal, bounds in the power bandwidth, the phase beside clipped points, units and simulated
files among the FFT references). `test_review24.py` covers the twenty-fourth review (a live trim
beside a narrow resonance and with lost points, two mains pulses in each half cycle, a dead
capacitor before a small series resistor, hum of the other mains frequency, files in kHz, the
level of the square wave and XY transfer with a crossover notch, an IMD level the amplifier
cannot give, an external source away from the Frequency box, module names). `test_review25.py`
covers the twenty-fifth review (B+ modes that never use AC coupling, titles, units and logarithms
in Bode and speaker files, dead channels in a Bode sweep and the gain test, limits lowered while
the amplifier compresses, the gain an IMD level is stated with, headroom with crossover
distortion, files that say they are simulated, a live trim at a moved f180 and across the sweep's
gaps, faint crackle beside mains pulses, a generating set). `test_review26.py` covers the
twenty-sixth review (no AC coupling advised on B+, dynamic headroom with cold output tubes, mains
pulses that only now and then pass the threshold, a volume turned down during a square wave run, an
IMD limit that is raised, levels and remarks of a live trim, ripple below a converter step, Bode
headers in more languages and LTspice's own export, a steep low-pass that is no dead channel, a
shorted primary). `test_review27.py` covers the twenty-seventh review (clear crackle among faint
clicks, B+ seen through a probe whose factor is off, the start of a branch in the ripple map, the
multitone level behind an output transformer, the quieter channel of a headroom run, an IMD sweep
of cold output tubes, the volume turned while the square wave's level is set or held, hum as large
as the square wave, a live trim with lost points and more than one crossover, LTspice files with
several traces, crosstalk in a dead channel).

65 tests check the distortion engine against synthetic signals with known harmonics, noise and
quantisation (including that a pure sine never reports noise as distortion, and the two-channel
cancellation for normal and inverting devices, with a flat or a measured device gain at the
harmonics), the record length at low frequencies, the single-capture case, the tab offscreen
(theme colours, export), the gain step of a harmonic near Nyquist, single-capture gain steps at
low frequencies, the simulator's frequency grid, the coherent frequency near the request, and
the clipping hints, the reference CSV and the early stop when H1's gain step fails; and the
ranges in volts at the tip with a probe factor, auto range at the test frequency, a range raise
deferred while a capture runs, the fetch deadline and the generator ramp-down.
