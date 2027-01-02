# HandyAudioAnalyzer — Amplifier Testing Guide

How to test and debug a stereo amplifier, mostly a **tube** amplifier, with a TiePie Handyscope
HS3 and HandyAudioAnalyzer: wiring, settings, what to click, and how to read the results.

This guide is the companion of the [User manual](MANUAL.md). The manual explains every tab and
setting; this guide gives the procedures. Where a setting needs more explanation, the guide
links to the manual section.

All screenshots in this guide were made in **Simulate** mode (a simulated amplifier), so the
numbers in them are examples, not measurements.

---

## Contents

1. [Safety first](#1-safety-first)
2. [Equipment](#2-equipment)
3. [Before you start](#3-before-you-start) (3.5: bias of the output tubes, 3.6: test sequence and report)
4. [Hum: measuring and hum balancing](#4-hum-measuring-and-hum-balancing) (4.10: the B+ supply, ripple map and sag)
5. [Noise and signal-to-noise ratio](#5-noise-and-signal-to-noise-ratio) (5.1: microphonic tubes, the tap test; 5.2: crackles that come and go)
6. [Frequency response of both channels](#6-frequency-response-of-both-channels) (6.5: output impedance and damping factor, 6.6: input impedance, 6.7: output transformer)
7. [THD at a fixed level](#7-thd-at-a-fixed-level) (7.4: THD vs output power, 7.5: IMD, 7.6: THD vs frequency and power bandwidth, 7.7: transfer curve, 7.8: dynamic headroom and the power supply)
8. [Low-level distortion without the generator's distortion](#8-low-level-distortion-without-the-generators-distortion)
9. [Channel balance](#9-channel-balance) (9.1: push-pull balance of the phase splitter, 9.2: output stage under drive)
10. [Oscillation and instability](#10-oscillation-and-instability) (square waves, capacitive load, overload recovery)
11. [Symptom → likely cause → which test](#11-symptom--likely-cause--which-test)
12. [Typical values for tube amplifiers](#12-typical-values-for-tube-amplifiers)

---

## 1. Safety first

> **Tube amplifiers contain lethal voltages.** B+ is typically 250–500 V DC, and the filter
> capacitors can hold that charge for minutes after switch-off, longer when a bleeder resistor
> has failed. Read this section before you connect anything.

> **⚠ DANGER: NO AC COUPLING ABOVE 200 V DC, NOT EVEN THROUGH A 1:10 PROBE.** With AC coupling the
> probe may not divide the DC: the full B+ can then reach the HS3 input, which takes 200 V at
> most. Until your HS3 has been checked with an ohmmeter, never choose AC coupling on the
> Oscilloscope, FFT or Hum & noise tab on such a point, and take the probe off it before you go to a
> mode for amplifier outputs that is AC coupled: Hum & noise (its default), the tap test, THD vs
> power, THD vs frequency. The modes made for B+ and
> plates (**B+ ripple map**, **B+ sag**, **Push-pull balance**) are DC coupled.
> Why, and how to check: [MANUAL: High voltage and AC coupling](MANUAL.md#high-voltage-and-ac-coupling).

**High voltage**
- Work on a powered amplifier only if you know how to do it safely. Keep one hand away from the
  chassis (in a pocket), use insulated tools, and never work alone.
- Before you touch anything inside, switch off, unplug, and **measure** B+ at the filter
  capacitors with a multimeter. Discharge them through a resistor (e.g. 1–10 kΩ, 5 W) if needed.
- Adjust trimmers (hum balance, bias) with an insulated trimming tool. The hum-balance pot itself
  carries only the heater voltage, but it often sits next to B+ wiring, and with heater
  elevation the whole heater circuit is at +20…+50 V or more.
- First power-up of an unknown or repaired amplifier: use a variac or a dim-bulb (series lamp)
  tester and watch the B+ and bias before connecting the HS3.

**Never run a tube amplifier without a load**
- A transformer-coupled tube amplifier without a load on its output can produce very high
  voltage peaks in the output transformer when driven. They can arc over and destroy the output
  transformer or the output tubes.
- Always connect a **dummy load** (a power resistor of the speaker impedance, e.g. 8 Ω) to
  **both** outputs before switching on, also for the channel you are not measuring, and also for
  measurements "without signal" such as hum and noise.
- Use the output tap that matches the load (8 Ω load on the 8 Ω tap).
- The load must take the amplifier's full power continuously: rate it at least the amplifier's
  rated power per channel, better twice that. It gets hot: keep it free-standing.

**The HS3 ground is the PC's ground**
- The HS3 inputs are single-ended. The outer contact (shell) of every BNC (CH1, CH2 and the
  generator output) is connected inside the HS3, and through the USB cable to the PC's ground,
  and on a desktop PC or a laptop on its charger to mains earth.
- So a BNC shell may only be connected to the amplifier's **ground**: the chassis, signal ground,
  the speaker terminal marked COM / − / 0 when that terminal is grounded.
- **Never** connect an HS3 ground to:
  - a **bridged (BTL) output**: neither speaker terminal is ground (many solid-state and class-D
    amplifiers). Connecting the ground clip there shorts the output.
  - a **floating output**: an output transformer secondary that is not connected to ground.
  - a **"hot" chassis**: AC/DC equipment without a mains transformer (old radios, some guitar
    amplifiers), or any amplifier whose chassis is not at earth potential. Use an isolation
    transformer for the amplifier, or do not measure it with the HS3.
  - anything inside the amplifier other than ground (B+, plates, cathodes, grids).
- Check with an ohmmeter, amplifier **off and unplugged**: the speaker COM terminal to the chassis
  should read about 0 Ω. If it does not, the output is floating or bridged: do not connect the
  HS3 ground there. You would need a differential probe.

**Input voltage limits**
- The HS3 input ranges are ±0.2, 0.4, 0.8, 2, 4, 8, 20, 40 and **±80 V**. Anything above ±80 V
  cannot be measured.
- The **absolute maximum input voltage is 200 V** (DC + AC peak, below 10 kHz) on every range
  ([HS3 datasheet](https://www.tiepie.com/en/usb-oscilloscope/handyscope-hs3)); 600 V only with
  a 1:10 probe and DC coupling. A tube amplifier's B+ (250–500 V), plate and screen voltages, and a coupling
  capacitor charged to B+, are far above it: **never connect an HS3 input to them directly**.
  Measure them with a multimeter, or with a 1:10 (better 1:100) probe rated for the voltage.
  Even "only signal" nodes in front of a coupling capacitor (plates, cathode-follower outputs)
  carry the full DC.
- The ±80 V range takes about 400 W into 8 Ω, so the output of any tube power amplifier can be
  connected directly, without an attenuator.
- Inside the amplifier (B+, plates, splitter outputs, 250–500 V DC plus signal) use only a
  **1:10 probe rated for the voltage** (600 V or more), with **DC coupling** (**never AC coupling
  above 200 V DC**, see the warning above), and never with the ground clip anywhere but ground. Enter its factor (10) under *Probes and units* on the
  Amplifier tab: every tab then reads volts at the probe tip (Bias & balance has its own
  probe setting).

**The generator can deliver far more than an amplifier input needs**
- The HS3 generator outputs up to **±12 V** (about 8.5 V rms). A typical power amplifier reaches
  full power with 0.5–2 V rms at its input; an amplifier with a phono stage needs only millivolts.
- Twelve volts into a power amplifier drives it far into clipping, and into its rated power or
  beyond. Always **start with a low amplitude** (0.05–0.1 V peak) and increase it while you watch
  the output.
- Never connect the generator to a phono (MM/MC) input without an attenuator.
- **Set the generator limit** on the **Amplifier** tab (*Limits and safety*): no tab can then
  set a larger amplitude. Set it a little above the input the amplifier needs for its rated
  power; the gain test ([3.4](#34-find-the-gain-and-the-input-level-for-a-given-output-power))
  measures that and suggests a value. Set **Max. output power** there too: the gain test stops
  above it, and the FFT and Distortion tabs warn.

**Stopping in a hurry**
- The red **Stop all** button at the top right of the window, or **F12** from anywhere in the
  program, stops every measurement on every tab (and the test sequence) at once. The generator is ramped
  down (0.3 s, set on the Amplifier tab) and switched off, so the sine stops without a click.
- Switching the generator output off still makes a short step (up to about 1.6 V measured at the
  HS3's own inputs) when its output relay opens. With a high-gain amplifier and speakers
  connected, turn the volume down before you stop. Dummy loads don't mind.

---

## 2. Equipment

| Item | Why |
|---|---|
| **Two dummy loads** (4, 8 or 16 Ω, non-inductive, ≥ the rated power per channel, better 2×) | Both outputs must be loaded. Wirewound resistors in aluminium housings on a heat sink are fine up to 100 kHz; for square waves prefer non-inductive (thick-film) types |
| **Two input shorting plugs** (RCA plug with centre pin soldered to the shell) | Hum and noise are measured with the inputs shorted |
| **Two terminating plugs**, optional (RCA plug with a 1 kΩ resistor; 50–600 Ω for a low-impedance input) | More realistic noise: the input sees the resistance of a real source instead of a short |
| **Two BNC shorting caps or 50 Ω BNC terminators** | To measure the HS3's own noise floor |
| **BNC T-piece** | Splits the generator to the amplifier input and CH1, or to both amplifier inputs |
| **Cables**: 2× BNC–RCA, 2× BNC–4 mm banana or BNC–crocodile clips | Generator to the inputs; CH1 / CH2 to the outputs |
| **1:10 probe rated ≥ 600 V**, optional | Only for measurements inside the amplifier |
| **Multimeter** | B+, bias currents, checking that the speaker COM terminal is grounded |
| **Laptop running on battery** | Avoids a ground loop through the measurement setup (see below) |
| Optional: film capacitors 0.1, 0.47, 1 and 2.2 µF (≥ 100 V) | Capacitive load for the stability test |

**Ground loops in the measurement setup.** When the HS3 is connected to a PC that is earthed
(a desktop PC, or a laptop on its charger) and the amplifier is earthed through its own mains
plug, there are two paths between the amplifier ground and earth: through the mains cable and
through the HS3 and the PC. Currents in that loop put 50 Hz into the measurement that the
amplifier does not produce. Therefore:
- Run the laptop **on battery** during hum and noise measurements. Unplug the charger, and also
  other earthed connections to the laptop (network cable, HDMI to a monitor, USB audio devices).
- Use short leads, keep them together and away from the power transformer.
- **Never** remove the safety earth of the amplifier to break a loop.
- A USB isolator can break the loop for a desktop PC, but it must support USB 2.0 high speed
  (480 Mbit/s); many simple isolators are full speed (12 Mbit/s) only.

---

## 3. Before you start

### 3.1 Prepare the amplifier
1. Connect the dummy loads to both outputs. Short both inputs or terminate them.
2. Set the volume control (if any) to maximum, tone controls flat, loudness and filters off,
   balance in the centre, unless a procedure says otherwise.
3. Switch on and let the amplifier **warm up for 15–30 minutes**. Hum, bias and gain all change
   while the tubes warm up.
4. Check the bias of the output tubes with the multimeter as the service manual describes.
   Measurements on a badly biased amplifier mean little.

### 3.2 Connect the HS3
- Plug the HS3 into the laptop (on battery), start the program (`python tiepie_gui.py`) and
  check that **Simulate** is unchecked on the tab you use.
- The program uses the HS3 for one tab at a time. Leaving a tab stops a continuous measurement
  there (see [MANUAL: General behaviour](MANUAL.md#4-general-behaviour)).
- **File → Save settings as…** after you have set up a procedure (e.g. `hum_balance.xml`,
  `thd_1W.xml`). Next time you open it and start at once. See
  [MANUAL: Settings files](MANUAL.md#21-settings-files-file-menu).

### 3.3 Measure the HS3's own noise floor (once per session)
The HS3's own noise (about 54 µV unweighted, 43 µV A-weighted on the ±0.2 V range in 20 Hz –
20 kHz) is not far below the output noise of a quiet amplifier. Measure it once, so that the Hum &
noise tab can subtract it and flag results that are too close to it.

1. Disconnect the HS3 from the amplifier. Put a BNC shorting cap or a 50 Ω terminator on CH1
   and CH2.
2. **Hum & noise** tab: set **Band low / Band high** (normally 20 and 20k) and **Resolution** as
   you will use them.
3. Click **Measure instrument floor…**, then **OK**. The tab measures the ranges ±0.2 … ±8 V. The
   result is shown in the *Instrument floor* box and kept until the program closes.
4. Measure it again when you change the band.

### 3.4 Find the gain and the input level for a given output power

Many procedures use a fixed output power, e.g. **1 W into 8 Ω**. The output voltage for a power
P into a load R is V<sub>rms</sub> = √(P·R); the peak voltage is 1.414 × V<sub>rms</sub>:

| Power | 4 Ω | 8 Ω | 16 Ω |
|---|---|---|---|
| 0.1 W | 0.63 V rms (0.89 V pk) | 0.89 V rms (1.26 V pk) | 1.26 V rms (1.79 V pk) |
| 1 W | 2.00 V rms (2.83 V pk) | 2.83 V rms (4.00 V pk) | 4.00 V rms (5.66 V pk) |
| 10 W | 6.32 V rms (8.94 V pk) | 8.94 V rms (12.6 V pk) | 12.6 V rms (17.9 V pk) |
| 50 W | 14.1 V rms (20.0 V pk) | 20.0 V rms (28.3 V pk) | 28.3 V rms (40.0 V pk) |
| 100 W | 20.0 V rms (28.3 V pk) | 28.3 V rms (40.0 V pk) | 40.0 V rms (56.6 V pk) |

The generator amplitude in the program is in **V peak**: to get a given output, set it to
*output V pk ÷ gain*. The **gain test** on the **Amplifier** tab measures the gain of both
channels and does that arithmetic for you
([MANUAL: Amplifier tab](MANUAL.md#5-amplifier-tab)).

![Amplifier tab after a gain test](screenshots/amplifier.png)

*Amplifier tab after a gain test (Simulate: a simulated amplifier with a gain of 20 and 18).*

```
 AWG out ──T──► amplifier L input      L output (on its dummy load) ──► CH1
           └──► amplifier R input      R output (on its dummy load) ──► CH2
```

1. **Amplifier** tab, *Amplifier*: set **Load** to your dummy loads, **Rated power** per
   channel, and **Mains** (50 or 60 Hz). The other tabs use these.
2. Wire as above: the generator through a T-piece to **both** inputs, each output on its dummy
   load to CH1 / CH2. Volume control fully up (or where you want to measure).
3. *Gain test*: **Frequency** 1k, **First level** 10 mV rms (safe for any power amplifier),
   **Then measure at 1 W** ticked. Click **Measure gain**.
4. The table shows per channel and per level: output voltage and power, **gain**, phase and
   **polarity**. Below: the **channel balance**, the **input needed for 1 W** and **for the
   rated power** (extrapolated from the 1 W gain; a tube amplifier compresses a little towards
   full power), and how much the gain changed from 10 mV to 1 W.
5. Read the notes under the table: opposite polarity of the channels, a balance worse than
   1 dB, and a suggested **generator limit**. Enter that limit under *Limits and safety*.

Example: gain 20 (26 dB): 1 W into 8 Ω (4.0 V pk out) needs 4.0 ÷ 20 = **0.2 V pk** from the
generator; 25 W rated (20 V pk out) needs 1.0 V pk, so a generator limit of about 1.3 V pk.

A capture above *Max. output power* is lowered at once and measured again (one more than 5 %
above it is named in the final status); the test stops if the output cannot be brought below
it, or when an input clips. If the
generator limit is too low for the 1 W step, it measures only the first level and says so.

### 3.5 Check the bias (cathode currents)

In a push-pull output stage the two tubes should draw the same idle current, at the level the
design asks for. Too cold gives crossover distortion ([7.7](#77-transfer-curve-crossover-and-clipping)),
too hot shortens the tubes' life, and a mismatch gives H2 and 100 Hz hum
([4.3](#43-which-hum-is-it-reading-the-hum-lines)). The **Bias & balance** tab, mode *Bias
(cathode currents)*, reads both currents at once. Details:
[MANUAL: Bias & balance tab](MANUAL.md#12-bias--balance-tab).

Most amplifiers built for bias adjustment have a 1–10 Ω sense resistor in each output tube's
cathode, with test points. Where there is none, a cathode resistor shared by both tubes gives the
total only.

1. Amplifier **off**: clip CH1's probe to one sense resistor, CH2's to the other, the ground
   clips to the amplifier's ground. The test points are at a few hundred mV, but B+ is close by:
   connect everything before switching on.
2. Enter both resistors; for the dissipation also the plate voltage (B+ minus the cathode
   voltage) and the tubes' rated dissipation.
3. Switch on, **Start**. The trend shows the currents settle over the first minutes.
4. Before trusting small differences: with the amplifier off, short the probe tips to their
   ground clips and click **Zero** (the HS3 reads a few mV at 0 V).
5. Adjust the bias pot(s) with an insulated tool until each current is at the design value and
   the difference reads *well matched* (within 2 %).

Typical idle dissipation in class AB is 60–70 % of the tube's rating (an EL34 at 25 W: 15–17 W).
The **ripple** at twice the mains frequency is the B+ ripple through the tube; a large difference
between the two tubes, or a 50 Hz ripple well above the 100 Hz one, points to the bias supply
(often a half-wave rectifier with a small capacitor).

### 3.6 The whole amplifier in one run: test sequence and report
Once the bias is right and the gain known, the **Test sequence** tab measures the amplifier as a
whole and writes one report: useful as a record before and after a repair, or to compare two
amplifiers. See the [manual](MANUAL.md#6-test-sequence-tab) for the details.

1. On the **Amplifier** tab fill in **Device** and **Notes** (e.g. "after recapping"); they head
   the report and every CSV.
2. Set each tab's own settings once (frequency range, averages, THD limit): the sequence uses
   them. Calibrate the Bode stereo mode first ([6.2](#62-loop-back-calibration-first-and-whenever-the-settings-change)).
3. On the **Test sequence** tab tick the steps, set the **test power** (1 W is the usual
   reference) and click **Start sequence**.
4. Before each change of wiring the program stops and shows what to connect: generator to both
   inputs, then the inputs shorted (hum and noise), one input driven with the other shorted
   (crosstalk), and the series-resistor injection for the output impedance. *Skip these steps*
   leaves out the steps of one wiring.
5. At the end **Open report** shows the HTML page; `report.pdf`, `summary.csv` and a CSV and
   picture per step are in the same folder (`Documents\HandyAudioAnalyzer\reports\…`).

The whole sequence takes 2–5 minutes plus the rewiring. Steps marked *check* in the summary
stopped early or reached a limit (clipping, the THD limit at a low power), or have a ⚠ in their
result (a crossover kink, for example): read that section.

**Power-up thump.** With the amplifier off, the input shorted and the dummy loads on CH1 / CH2,
click **Record power-up thump…**, and switch the amplifier on when the status line says
*switch the amplifier on now*. The record (10.7 s) shows how
far each output jumps when the B+ comes up, and the peak power a loudspeaker would get. A tube
amplifier with a capacitor-coupled or transformer output typically jumps a few hundred mV to a
volt or two and settles within a second; several volts, or a DC level left at the end, point to
a leaky coupling capacitor, a missing bleeder, or (with an output transformer) a large DC
imbalance in the output stage.

---

## 4. Hum: measuring and hum balancing

Hum is the most common complaint about tube amplifiers. The **Hum & noise** tab measures the hum
lines at 50, 100, 150 Hz … separately, per channel, and its **Continuous** mode turns the hum bars
into a live meter for adjusting a hum-balance pot or heater elevation. For the tab's settings
and results see [MANUAL: Hum & noise tab](MANUAL.md#20-hum--noise-tab).

![Hum & noise tab in Continuous mode](guide/hum_live.png)

*Hum & noise tab, Continuous, 1 average, bars in mV (Simulate: a simulated tube amplifier with
1.5 mV of 50 Hz and 2.5 mV of 100 Hz on CH1).*

### 4.1 Wiring

```
 Amplifier inputs:   L ── shorting plug             R ── shorting plug
                         (or 1 kΩ terminating plug)      (or 1 kΩ terminating plug)

 L output (+) ──┬── dummy load L ──┐     R output (+) ──┬── dummy load R ──┐
                │                  │                    │                  │
             CH1 tip       L COM (ground)            CH2 tip       R COM (ground)
                                   │                                       │
             CH1 shell ────────────┘               CH2 shell ──────────────┘

 HS3 generator (AWG out): NOT connected.     Laptop on battery.
```

- Connect CH1 and CH2 across the dummy loads at the amplifier's speaker terminals.
- The generator is switched off by the tab, but disconnect its cable anyway: it adds a second
  ground connection to the amplifier input.

### 4.2 First measurement: what is there?

| Setting | Value |
|---|---|
| Channels | **CH1 + CH2** |
| Range | **Auto** (picks ±0.2 V for normal hum levels) |
| Coupling | **AC** |
| Band low / Band high | **20** / **20k** |
| Hum lines | **10** |
| Resolution | **0.75 Hz (1.3 s)** |
| Averages | **8** |
| Reference power | **1 W** |

The mains frequency (50 or 60 Hz) and the load used for S/N are shown next to
*Load (Amplifier tab)*: check that they match your mains and dummy load.

1. Click **Measure**. A result takes 10–15 s.
2. Read the **Hum (all lines)** tile per channel, then the **table**: per hum line the level in
   each channel and its **likely cause**. Lines shown grey as "< x µV" are below the noise.
3. Click **Export CSV…** and save it, e.g. `myamp_hum_before.csv`. This is your *before*
   record.
4. If the status line says that a channel carries more than 100 mV rms, the input is not shorted
   or the amplifier oscillates: see [section 10](#10-oscillation-and-instability).

### 4.3 Which hum is it? Reading the hum lines

The frequency of a hum line tells you where it comes from:

| Line (50 Hz mains) | Usual source in a tube amplifier | What it looks like |
|---|---|---|
| **50 Hz** | AC heaters (heater–cathode leakage, capacitive or magnetic coupling from heater wiring), a ground loop, magnetic pick-up by input wiring or the output transformer | 50 Hz clearly larger than 150 Hz. Changes with the hum-balance pot or heater elevation when it comes from the heaters |
| **100 Hz** (with 200, 300 Hz …) | Ripple after full-wave rectification: B+ filtering (aged or too small filter capacitors, a missing choke), a DC heater supply with too little filtering | 100 Hz the largest line; the even multiples (200, 300, 400 Hz) fall off slowly because the rectifier conducts in short pulses ("buzz") |
| **150, 250, 350 Hz** (odd) | The stray magnetic field of the power transformer (its magnetising current is far from sinusoidal) or a choke, picked up by the output transformer, an input transformer or wiring loops | 150 Hz comparable to or larger than 50 Hz. Mains itself has a few % of 150 Hz, so 150 Hz 20–30 dB below the 50 Hz line is normal |
| **200, 300, 400 Hz** (even) | Ripple harmonics: rectifier buzz; charging current pulses of the reservoir capacitor flowing through a shared ground wire | Strong even lines with a 100 Hz line: look at the ground return of the reservoir capacitor |

More clues:
- **Both channels the same** → a common cause: the power supply, the power transformer, the
  heater supply, a ground loop.
- **One channel only** → that channel's tubes or wiring. Swap the input and driver tubes between
  the channels (amplifier off): if the hum moves with the tube, the tube has heater–cathode
  leakage.
- **Push-pull amplifiers** cancel B+ ripple in the output transformer. A strong 100 Hz line in a
  push-pull amplifier means the output stage is unbalanced (bias, tubes) or the ripple enters
  through the driver or phase splitter supply.
- **Single-ended amplifiers** have no such cancellation: B+ ripple goes straight through the
  output transformer, so 100 Hz is usually their largest line. Better B+ filtering (choke, larger
  capacitors) is the remedy.
- **Directly heated triodes** (2A3, 300B …) with AC filaments: the hum-balance pot
  ("humdinger") on the filament nulls the 50 Hz line; a residual 100 Hz from the filament
  temperature ripple cannot be balanced out.
- If the table shows a line that is **not** at a multiple of the mains frequency, it is not hum:
  look for an oscillation (an ultrasonic oscillation can fold back into the band, see
  [section 10](#10-oscillation-and-instability)) or a nearby interfering device.

### 4.4 Live meter settings for adjusting

For adjusting, the bars must update quickly:

| Setting | Value |
|---|---|
| Resolution | **1.5 Hz (0.67 s)** |
| Averages | **1** (about one update per second) |
| Hum lines in (above the bars) | **mV** for a pot (linear: the null is easy to see); **dBV** for a deep null or small lines |

Click **Continuous**. The status line reads "Measuring continuously…". The settings on the left
are locked while it runs: click **Stop** to change them. Zooming the spectrum is kept while it
runs.

Continuous with *Range* **Auto** picks the range once at the start and only switches to a larger
range when the signal clips. If the hum was large at the start and you have reduced it a lot,
click **Stop** and **Continuous** again so a smaller range (less noise) is chosen.

### 4.5 Adjusting a hum-balance pot

A hum-balance pot (100–500 Ω, wirewound) across the heater winding, with its wiper to ground or
to the elevation voltage, makes the heater circuit symmetrical about ground so that the
50 Hz coupling from the two heater wires cancels.

```
 heater winding (6.3 V AC)
   o──────────┬──────────────────► to the heaters (wire 1)
              │
             ┌┴┐
             │ │◄──── wiper ──► ground, or the elevation voltage (4.6)
             │ │  hum-balance pot, 100–250 Ω wirewound
             └┬┘
              │
   o──────────┴──────────────────► to the heaters (wire 2)
```

1. Amplifier warmed up, wiring as in 4.1, live meter as in 4.4. Click **Continuous**.
2. Watch the **first bar (50 Hz)** of both channels.
3. Turn the pot slowly, a few degrees at a time, and **wait two updates** (about 2 s) after each
   step. The 50 Hz bar falls, passes a minimum and rises again. Go back to the minimum.
4. The minimum is often sharp. Near it, switch the bars to **dBV** for a finer view.
5. One pot usually serves both channels (one heater winding). Set it for the best compromise:
   the minimum of the worse channel, or the minimum of the **Hum (all lines)** tile summed over
   both channels.
6. If the 50 Hz bar **does not change at all** while you turn the pot, the 50 Hz does not come
   from the heaters: check for a ground loop (4.7) or magnetic pick-up (4.8).
7. When the 50 Hz bar stops falling at some level, another mechanism dominates there. Look at
   the remaining lines (table): 100 Hz → ripple, 150 Hz → transformer field.
8. Click **Stop**, then make an *after* record: Resolution **0.75 Hz**, Averages **8**,
   **Measure**, **Export CSV…** (`myamp_hum_after_pot.csv`).

**Virtual centre tap.** A heater winding without a centre tap is often referenced to ground
with two equal resistors (typically 47–100 Ω) from each heater wire to ground. If hum is a
problem, replace the two resistors by a 100–250 Ω wirewound pot (wiper to ground) and adjust it
as above. Amplifier off and discharged while you solder.

### 4.6 Heater elevation

Lifting the heater circuit to a positive DC voltage (heater elevation) keeps the heaters
positive relative to the cathodes of the small-signal tubes. This reduces hum from
heater–cathode leakage and emission, and is especially effective for stages with a high
cathode voltage (cathode followers, SRPP, cascodes, a concertina phase splitter).

```
 B+ ──[ R1 ]──┬──[ R2 ]── ground          typical: +20…+50 V at the tap,
              │                                    R1 + R2 ≈ 200–500 kΩ
              ├──|C|── ground  (47–100 µF, bypasses the ripple)
              │
              └──► heater centre tap, or the hum-balance pot's wiper
```

1. Make a *before* record (4.2, Export CSV).
2. Amplifier off and discharged: connect the heater centre tap (or the pot wiper, or the junction
   of the virtual centre-tap resistors) to the elevation divider instead of to ground. Choose the
   voltage so that the heater–cathode voltage of every tube stays within its datasheet maximum.
3. Switch on, wait for warm-up, and measure again with **Measure** (Averages 8) or watch it live.
4. Compare the 50 Hz line before and after. With a hum-balance pot, adjust it again (4.5): the
   minimum often moves.
5. **If 100 Hz rose** after adding the elevation, the divider's bypass capacitor is missing or too
   small: B+ ripple reaches the heaters and couples into the cathodes.

### 4.7 Ground loops

A ground loop is a current path through ground wires that is closed through more than one
connection. The current in it (mostly 50 Hz with odd harmonics) causes voltage drops that the
amplifier amplifies or that appear directly in the measurement.

**First: is it the measurement?** Use the live meter (4.4) and do these one at a time:
1. **Unplug the laptop charger** (and any network or monitor cable). If the 50 Hz bar changes,
   the hum came (partly) through the measurement setup. Measure on battery from now on.
2. **Move the HS3 cables**: change their route, twist the pair to each dummy load, keep them away
   from the power transformer. If the bars change, the leads pick up the transformer's magnetic
   field: keep the loop area of the leads small.
3. **One channel at a time**: set *Channels* to **CH1**, remove the CH2 cable entirely, and
   compare with CH1 measured in **CH1 + CH2**. If CH1 changes when the second lead is connected,
   the two HS3 grounds form a loop through the amplifier (for example when the L and R grounds
   are not joined at the speaker terminals).
4. **Mains plug orientation** (unpolarised plugs, e.g. Schuko): switch off, turn the amplifier's
   mains plug around, measure again. If the hum differs, capacitive leakage from the power
   transformer's primary flows through the ground system; keep the orientation with the lower
   hum. This matters most for amplifiers without a protective earth (class II).

**Then: is it inside the amplifier?**
- **Volume-pot test** (amplifier with a volume control): turn the volume from minimum to maximum
  while you watch the bars. If the hum **changes with the volume**, it enters **before** the
  volume pot: input jacks, input wiring, a ground loop through the input cable's shield, the
  input selector. If it does **not** change, it enters **after** the pot: the driver or output
  stage, the power supply, the output transformer.
- **Tube swap / tube removal**: swapping tubes between channels (amplifier off) tells you whether
  a tube causes it. Pulling the input tube (amplifier off, then on again) tells you whether the
  hum enters before or after it. Only do this where the circuit allows it: B+ rises when a tube
  is removed (check the capacitor voltage ratings), series-connected heaters go out, and
  **never** remove output tubes from a running amplifier.
- **Star ground**: all ground returns should meet at one point, with the reservoir capacitor's
  return going directly to the rectifier's centre tap (or bridge minus). A ground wire that
  carries the reservoir capacitor's charging pulses and also the input stage's ground return
  shows up as 100, 200, 300 Hz … in the output.

### 4.8 Heater wiring and transformer orientation

**Heater wiring dress.** AC heater wiring radiates a 50 Hz electric and magnetic field.
- Twist the heater wires tightly, run them along the chassis (in a corner), away from grid wiring
  and input jacks. Cross signal wires at 90°.
- Compare the 50 Hz line before and after re-routing (measure with the amplifier switched off
  during the change; moving powered wiring needs an insulated stick and experience).

**Transformer orientation.** The power transformer's stray field induces hum (50 Hz plus strong
150, 250 Hz) in the output transformer, chokes and input transformers.
- Mount the output transformer with its core and winding axis at **90°** to those of the power
  transformer, as far from it as practical. A choke likewise.
- **Isolation test** (advanced, amplifier off between steps): with the output tubes removed, any
  hum at the output (load connected) is induced in the output transformer by a magnetic field,
  because no signal current flows in its primary. B+ rises without the output tubes' load: check
  the capacitor ratings first.
- A **search coil** finds stray fields: an old relay coil or a small inductor (a few hundred
  turns) on a BNC cable to CH2, in the Hum & noise tab with *Channels* **CH2** and the live
  meter. Move it around the chassis; where the 50/150 Hz bars are largest, the field is strongest.
  Rotate it to find the field direction.

### 4.9 Recording before and after

Every change should be checked with the same measurement:
- Use the same settings for every record: Band 20–20k, Resolution 0.75 Hz, Averages 8, the
  same load and reference power. Save them as a settings file (**File → Save settings as…**).
- **Export CSV…** after each step with a name that says what was changed, e.g.
  `myamp_hum_1_before.csv`, `myamp_hum_2_pot.csv`, `myamp_hum_3_elevation.csv`.
- The CSV holds the summary per channel (hum, noise, A-weighted, S/N, measured mains frequency)
  and the hum-line table with the likely causes. Keep a note of what you changed next to it.

### 4.10 The B+ supply: ripple map and sag

> **⚠ DANGER: B+ is lethal, and above what the HS3 input takes.** Only through a 1:10 probe rated
> for it, clipped on with the amplifier off and discharged. Both modes here are DC coupled; take
> the probe off B+ before you go to an AC coupled tab ([section 1](#1-safety-first),
> [MANUAL](MANUAL.md#high-voltage-and-ac-coupling)).

When the hum is mostly 100 Hz (4.3), follow the ripple along the B+ chain to the stage that
lets it through. **Hum & noise → Mode → B+ ripple map**; the HS3 on CH1 through a **1:10
probe** (factor 10 in the Amplifier tab, Probes and units). With the amplifier off and the capacitors
discharged, clip the probe ground to the chassis; switch on, input shorted, and let it warm
up. Keep one hand away from the chassis while you move the probe.

1. Enter the chain in the table: the reservoir, then each stage with its filter (RC: the
   series resistor and the node's capacitor; LC: the choke and the capacitor), from the
   schematic or the parts.
2. Probe the reservoir, **Measure node**; then the next node, and so on. Ripple under about
   0.2–0.5 mV cannot be read: the quiet nodes at the end show *at least* so many dB.
3. Read **C works as**: below half its marking a capacitor is dried out or open; replace it
   and measure again. At *check*, first repeat with the probe ground moved to its minus lead
   (amplifier off, discharged). A stage without values shows only its attenuation (under 6 dB:
   hardly any).
4. At the reservoir, a mains component above 20 % of the 100 Hz ripple means the rectifier's
   halves differ: try another rectifier tube, check the diodes.

**Sag under load**: **THD vs power → Mode → B+ sag** with CH2 on B+ through the 1:10 probe and
CH1 on one output (both channels driven): B+ against output power. 5–15 % is normal with a
tube rectifier; more points at a tired rectifier, a weak winding or a small reservoir. *No
verdict* means that the run ended before full power (generator limit, or distortion at a small
output). Store a reference before you change a rectifier or capacitor.

---

## 5. Noise and signal-to-noise ratio

Same wiring as for hum ([4.1](#41-wiring)), same tab. Noise is what remains between the hum lines:
hiss from resistors and tubes, and from the input stage most of all.

1. Measure the instrument floor first ([3.3](#33-measure-the-hs3s-own-noise-floor-once-per-session)).
2. **Hum & noise** tab: Channels **CH1 + CH2**, Range **Auto**, Coupling **AC**, Band **20** –
   **20k**, Resolution **1.5 Hz (0.67 s)**, Averages **16**.
3. *Signal-to-noise reference*: check that *Load (Amplifier tab)* shows your dummy load;
   **Reference power** = **1 W** (to compare amplifiers) or the amplifier's **rated power** (as in specification sheets).
4. Click **Measure**.

Resolution 1.5 Hz samples fastest (195 kSa/s): the HS3 has no steep anti-alias filter, so this is
the safest choice when the amplifier has ultrasonic noise.

**Reading the result**
- **Noise without hum**: the hiss alone. With a stored instrument floor the sub-line shows
  "amp only ≈ …" (the floor subtracted). **⚠ within 3 dB of the HS3 floor** means the amplifier
  is quieter than the HS3 can resolve: the result is only an upper limit.
- **Hum (all lines)** vs **Noise without hum**: tells you what to work on. If hum dominates, go
  back to [section 4](#4-hum-measuring-and-hum-balancing).
- **Hum + noise, A-weighted** and **S/N (A)**: the figure that matches what you hear. A-weighting
  reduces 50 Hz by 30 dB and 100 Hz by 19 dB.
- **Hum + noise, unweighted** and the unweighted S/N: what an AC voltmeter with a 20 Hz – 20 kHz
  filter would show; much worse than A-weighted when hum dominates.
- **Shorted vs terminated input**: measure once with shorting plugs and once with 1 kΩ (or the
  source impedance of your preamplifier). The difference is the noise of the source resistance
  plus the input stage's current noise. With the input **open**, noise and hum are much higher
  and the result is meaningless.

**Will I hear it?** At 1 m from a speaker, the hum and noise level is roughly
*speaker sensitivity (dB/1 W/1 m) − S/N re 1 W*. Example: S/N (A) 80 dB re 1 W on a 95 dB/W
speaker gives about 15 dB(A) at 1 m: inaudible in a normal room. With 105 dB/W horns the same
amplifier gives 25 dB(A): just audible near the speaker in a quiet room.

**Hunting crackle and noisy parts.** Run **Continuous** (Averages 1) and watch the *Noise without
hum* tile: a noisy input tube or carbon-composition plate resistor makes it jump around. To find
a microphonic tube, use the tap test ([5.1](#51-microphonic-tubes-the-tap-test)). For crackle
that comes only now and then, or once the amplifier is warm, use the long log
([5.2](#52-crackles-that-come-and-go-the-crackle-hunter)).

### 5.1 Microphonic tubes: the tap test

A microphonic tube rings like a bell when knocked: a *ping* or *bong* in the speaker when you
tap it, a howl with loud bass or with the speaker close by. The preamplifier tubes are the
usual suspects (the highest gain). The **Hum & noise** tab's *Microphonics tap test* records
every tap and shows which one rings.

1. Wiring as for hum ([4.1](#41-wiring)): inputs shorted, generator disconnected, the output of
   the channel you test on its load to **CH1** (the other channel to CH2 if you like). Volume
   as in use.
2. **Mode → Microphonics tap test**, Channels **CH1** (or CH1 + CH2), Range **Auto**,
   Trigger **5 × idle rms**.
3. Click **Arm** and keep your hands off for 3 seconds (the idle noise). When the status says
   *Armed*, tap each tube once with a pencil or a wooden stick (insulated: B+ is near), the
   same way each time, about every two seconds, in a fixed order. Two thumps in the waveform:
   the pencil bounced, tap again. Tap the chassis between them too, for comparison.
4. **Stop**. Double-click each tap's name and type the tube (V1a, V1b, V2 …).

Reading the result:
- **★ rings at 2.3 kHz for 180 ms**: a microphonic tube. A horizontal line in the spectrogram
  that fades out slowly. Swap it with the same type from the other channel: the ring moves
  with the tube. Replace it, or try a tube damper.
- **Quiet** with a short thump: normal; every tap couples some knock through the socket.
  Compare tubes of the same type: one that rings much longer than its neighbours is the bad one.
- **Crackle (7 bursts …)**: separate broadband bursts, vertical streaks in the spectrogram: a
  cracked solder joint, a loose socket contact, a tube with a loose electrode. Wiggle the tube
  and the wiring around it, clean or re-tension the socket pins, reflow the joints.
- **Decays slowly (no clear tone)**: a loose part near the tube (a shield, a capacitor, a wire)
  or a tube on the edge of microphony; tap the parts around it.
- **Before and after**: *Store as reference*, swap the tube, *Clear taps*, Arm and tap in the
  same order (or give the taps the same names): the *Reference* column shows the old verdict
  next to the new one.

### 5.2 Crackles that come and go: the crackle hunter

A crackle that comes every few minutes, or only once the amplifier is warm, is hard to catch
by listening. **Hum & noise → Mode → Crackle hunter / warm-up log** records both outputs (input
shorted, outputs on their loads, as in 4.1) for the time you choose and marks every click with
its time, its size and whether the other channel had it too.

1. For the warm-up as well, start the log with the amplifier **off** (Duration 30 min or 1 h),
   then switch it on.
2. Leave it; the log runs on while you look at other tabs. Afterwards read the summary:
   - **one channel only** (both logged), a rate of one a minute or more: a part in that channel.
     With one channel logged the summary can't tell it from the mains or the supply. Keep the log
     running (*Until Stop*) and tap, warm (hair dryer) or cool (freezer spray) one part at a
     time: carbon plate resistors first, then the coupling capacitors, the tubes (swap L↔R:
     the crackle moves with a tube), the solder joints.
   - **both channels at once**: the mains or the shared supply. A pop when the fridge or a
     thermostat switches is the mains; otherwise the power switch, the fuse holder, the
     rectifier, the B+ capacitors.
3. The hum plot shows when the amplifier has warmed up (the summary gives the time the hum
   settled): measure hum and noise (4.2, 5) after that.

---

## 6. Frequency response of both channels

The **Bode plot** tab in **stereo mode** measures both channels at once. First make a loop-back
calibration, so the generator's own response is removed. Settings:
[MANUAL: Bode plot tab](MANUAL.md#8-bode-plot-tab).

![Bode plot, stereo mode](guide/bode_stereo.png)

*Bode plot in stereo mode, 10 Hz – 100 kHz (Simulate: two simulated amplifier channels), CH1
on the left axes, CH2 on the right. ▽ marks the −3 dB points, △ a peak; the summary is in the
Response and balance box on the left.*

### 6.1 Settings

| Setting | Value |
|---|---|
| Mode | **Stereo: CH1 and CH2 vs generator** |
| Start / Stop frequency | **10** / **100k** (tube amplifiers: the output transformer sets both ends) |
| Points / decade | **9** (or 12–20 with *Even on log axis* for narrow peaks) |
| Amplitude | the generator level for **1 W** (see [3.4](#34-find-the-gain-and-the-input-level-for-a-given-output-power)), e.g. 0.2 V pk |
| Resolution (bit) | **12** or **14**. In stereo mode 16 bit samples too slowly for good phase above a few kHz |

### 6.2 Loop-back calibration (first, and whenever the settings change)

```
 AWG out ──T──► CH1
           └──► CH2          (no amplifier)
```

1. Connect the generator through the T-piece straight to CH1 and CH2.
2. Click **Measure calibration…**, then **OK** in the dialog. The tab sweeps with the current
   settings and stores the result for stereo mode.
3. Read the status line: it says whether the calibration was stored. A flat plot alone does not
   confirm it. A stored calibration's sweep is shown corrected by itself, so it is flat at
   0 dB / 0° by construction; untick **Apply to the results** to see it as measured. A sweep
   that does not read like a loop-back is refused, shown as measured, and the previous
   calibration stays. In stereo mode it is refused for a gain more than 3 dB from 0 dB on either
   channel (6 dB above 1 MHz, and at 14/16 bit above a quarter of the sample rate); in transfer
   mode for a gain CH2 / CH1 more than 3 dB from 0 dB, or a phase more than 30° off below
   100 kHz. The status line then names the likely cause: the amplifier still in the loop, a lead
   not connected, or a probe factor that does not match the cable. The text above the button
   shows the stored calibration's range, amplitude and resolution.
4. Calibrate with the **same frequencies, amplitude and resolution** as the measurement. A ⚠ in
   the calibration text means the amplitude now differs from the calibration's. Real
   calibrations are stored and loaded again at the next start
   ([MANUAL: Loop-back calibration](MANUAL.md#loop-back-calibration)).

### 6.3 Measuring the amplifier

```
 AWG out ──T──► amplifier L input      amplifier L output (on dummy load) ──► CH1
           └──► amplifier R input      amplifier R output (on dummy load) ──► CH2
```

1. Connect the generator through the T-piece to **both** amplifier inputs, the loaded outputs to
   CH1 (left) and CH2 (right).
2. Check **Apply to the results** in the *Loop-back calibration* box.
3. Click **Start sweep**. A sweep from 10 Hz takes a few minutes: the low frequencies need long
   captures, and points near 50 and 100 Hz are averaged 8 times against hum. Exactly on 50 or
   100 Hz that does not help: a small step there is hum, not the amplifier.
4. Hover over the plot to read a point; **Fit axes** scales all axes to the data.
5. **Store** the sweep in one of the four reference slots above the plots, so the next sweep
   (e.g. after replacing capacitors) can be compared with it, and **Save CSV…**.

The stereo gain is the output relative to the set generator amplitude, so the gain plot shows the
amplifier's voltage gain directly (e.g. +26 dB).

### 6.4 Reading the response

The **Response and balance** box (left, under the buttons) reads the sweep for you, relative to
the *Reference* frequency (1 kHz):
- **−3 dB and −1 dB points** at both ends, marked ▽ on the gain plot. "< 10 Hz" or
  "> 100 kHz" means the gain did not fall that far inside the sweep.
- **HF peak**: the gain rising above the 1 kHz value before the roll-off (△). More than 1–2 dB
  (often at 30–100 kHz) means a small stability margin in the feedback loop: do the square-wave
  test of [section 10](#10-oscillation-and-instability). Use 12–20 points per decade with
  *Even on log axis* to catch a narrow peak.
- **LF peak** (a rise below ~20 Hz before the roll-off): low-frequency instability risk;
  motorboating in extreme cases.
- **Polarity**: *normal* or *inverted* per channel (phase at 1 kHz near 0° or near ±180°). An
  amplifier that inverts is fine if both channels do it.
- **Left vs right**: *CH1 − CH2* should stay within ±0.5 dB from 20 Hz to 20 kHz; see
  [section 9](#9-channel-balance).

- **Level dependence**: repeat at 0.1 W and at a higher power. At high power and low frequency the
  output transformer saturates; a sweep there shows a drop at the low end. Keep high-power sweeps
  short (the dummy loads heat up).

*View* → **Normalised to the reference** puts both channels at 0 dB at 1 kHz on one axis, so
the shapes of their roll-offs can be compared directly.

For one channel with the highest accuracy, use **Transfer: CH2 / CH1** mode instead: the generator
through the T-piece to the amplifier input **and** CH1, the amplifier output to CH2. CH1 measures
what actually arrives at the input, so the generator and cables cancel out.

### 6.5 Output impedance and damping factor

The **Output impedance** tab measures how stiff each output is: its output impedance Zout from
20 Hz to 100 kHz and the damping factor DF = load ÷ |Zout|. A loudspeaker's impedance varies
with frequency, so a high Zout changes its response: with 3 Ω, the bass resonance of a speaker
gets a few dB louder. Details: [MANUAL: Output impedance tab](MANUAL.md#13-output-impedance-tab).

**Wiring**, one channel at a time:
1. Amplifier on, warmed up, **input shorted** (shorting plug), dummy load on the output.
2. Generator to CH1, and through a 22 Ω / 1 W resistor (Rs) to the amplifier output (+).
3. The amplifier output (+) also to CH2. All grounds together at the output − terminal.
4. Enter Rs and the dummy load as measured with a multimeter.

Start the sweep (2 V pk is enough: a few millivolts at the output). Measure Left, rewire, set
*Channel* to Right and measure again; both curves stay on the plot.

*Two loads* is the alternative without Rs: the generator drives the amplifier input (0.1 V pk)
and CH1, the output on an 8 Ω load goes to CH2; after the first sweep the generator switches
off and you are asked to change the load to 16 Ω. It needs two dummy loads and is less precise
for a very low Zout. Under *On a speaker*, choose the typical speaker model or load your
speaker's impedance file (from REW, ARTA, LIMP …) to see how Zout changes the response on it.

**Reading it**
- Mid-band (1 kHz): push-pull with feedback about 0.5–2 Ω (DF 4–16 into 8 Ω); single-ended
  without feedback 2–8 Ω (DF 1–4).
- Zout rising at low frequencies: less feedback there and the output transformer's primary
  inductance. A strong rise above 50 Hz points to a small transformer or a weak coupling
  capacitor.
- Zout rising at high frequencies with a phase towards +90°: leakage inductance. A peak, or a
  dip followed by a sharp rise, means the feedback loop is near its limit, as in [6.4](#64-reading-the-response).
- Left and Right should agree within about 20 %. A higher Zout on one side with the same gain
  means less feedback there: a weaker output tube, a different feedback resistor, a tap wired
  wrongly.
- Using the 4 Ω tap? Set the load to 4 Ω on the Amplifier tab so DF refers to it.

### 6.6 Input impedance

A tube amplifier's input is normally 47 kΩ … 1 MΩ, set by the volume pot and the first grid
resistor; it falls at high frequencies through the Miller capacitance of the first stage. A low or
falling input impedance loads the preamplifier, and a cracked volume pot shows as a value that
changes with the knob. **Bias & balance** tab, mode *Input impedance*.

1. A series resistor of about the expected input impedance (100 kΩ, measured with a multimeter).
   Generator to CH1 and to one end; the other end to CH2 only (amplifier input unplugged).
2. **Measure open**: stores what the HS3 input and the cable load that point with.
3. Connect the resistor's free end to the amplifier input as well. Amplifier on, dummy loads
   connected, volume up. **Start sweep**.

The Result box gives |Z| and its equivalent R ∥ C at 20 Hz, 1 kHz and 20 kHz. Expect the R to
match the volume pot (or the input resistor) within 20 % and a C of 50–300 pF. A much larger C
means a high-gain first stage without a grid stopper, or long shielded input wiring.

### 6.7 Output transformer (unpowered)

The output transformer sets the low- and high-frequency limits and how much feedback the
amplifier can take. Measured from the secondary with the amplifier **off and unplugged**
(the generator's 0.5 V on the secondary gives tens of volts on the primary, harmless but not
zero: keep fingers off the plate ends during the sweep). **Bias & balance** tab, mode *Output
transformer (unpowered)*.

1. Generator to the secondary tap the amplifier uses (8 Ω) and to CH1; the secondary's common to
   ground. The speaker terminals are a convenient place.
2. CH2 to one plate end of the primary (an output-tube plate pin, tube removed), the other plate
   end to ground. Set CH2's probe factor if you use one.
3. **Start sweep** (20 Hz … 200 kHz).

- **Turns ratio** at 1 kHz: n² × the load is the plate-to-plate impedance, e.g. 25 : 1 on 8 Ω is
  5 kΩ. A value far from the data or from the other channel's transformer: a wrong tap, a
  shorted turn (the ratio then falls with frequency).
- **Resonance**: the primary's leakage inductance and capacitance. Typically 40–100 kHz for a
  push-pull transformer; lower means less room for feedback, and a sharp peak calls for the
  amplifier's compensation network.
- **Primary halves**: mode *Push-pull balance* with the centre tap to ground and CH1 / CH2 on the
  two plate ends (the generator still on the secondary). The two halves should match within
  1–2 % and 1–2° up to 20 kHz.
- **The model**: mode *Output transformer model*, after the sweep above (it takes the turns
  ratio from it). Generator → 100 Ω → the secondary, CH1 on the generator side, CH2 on the
  secondary, the primary open. It gives the primary inductance (at a low flux: a few volts),
  the leakage inductance and the winding capacitance, and the bandwidth the output stage can
  have without feedback for the tubes' plate resistance. Typical for a push-pull transformer:
  Lp 10–100 H, leakage 5–30 mH, a few hundred pF to a few nF. A low Lp (or one far below the
  other channel's) is a weak bass or a shorted turn; a large leakage, a low resonance and
  little room for feedback. With Source (ra-a) set, the model also gives the Feedback loop
  tab its Zs (*Zs from → Output transformer model*): one loop-gain run then predicts the
  margins at other loads.

---

## 7. THD at a fixed level

The **FFT** tab measures THD, THD+N and the individual harmonics of both channels at once, at one
frequency and level. Settings: [MANUAL: FFT tab](MANUAL.md#15-fft-tab).

![FFT tab, 997 Hz, both channels](guide/fft_997.png)

*FFT tab at 997 Hz, both channels (Simulate: a simulated push-pull amplifier, H3 larger than H2).*

### 7.1 Wiring

```
 AWG out ──T──► amplifier L input      amplifier L output (on dummy load) ──► CH1
           └──► amplifier R input      amplifier R output (on dummy load) ──► CH2
```

### 7.2 Settings and measurement

| Setting | Value |
|---|---|
| Source / Waveform | **Internal generator** / **Sine** |
| Frequency | **997** |
| Amplitude | the generator level for 1 W (see [3.4](#34-find-the-gain-and-the-input-level-for-a-given-output-power)) |
| Channel / Range / Coupling | **CH1 + CH2** / **Auto** / **AC** |
| Harmonics / Averages | **10** / **4–8** |
| Record length / Window | **64 k** (default) / **Blackman-Harris 7-term** |
| THD+N bandwidth | **20k** (otherwise noise up to half the sample rate counts) |
| THD+N low edge | **20** (hum counts in THD+N) or **400** (hum left out) |
| Sampling | **Automatic** |

1. Start with a low amplitude, click **Measure**, check the output level in the **Fundamental**
   tile (V rms, and the power into the load), and adjust the amplitude until you are at the
   level you want.
2. Read **THD** (% and dB) per channel, then the harmonics table and bar chart.
3. **Export CSV…** to keep the result.

**Why 997 Hz and not 1 kHz?** 1 kHz is a multiple of 50 Hz. Rectifier buzz has lines at 100,
200, 300 … Hz, so with a 1 kHz test tone they land exactly on the fundamental (1000 Hz) and on
every harmonic (2000, 3000 Hz …) and are counted as distortion. 997 Hz is not a multiple of 50 or
60 Hz, so hum and buzz stay separate lines between the harmonics.

### 7.3 Reading the result

- **Which harmonics**: a push-pull output stage cancels the even harmonics, so **H3** dominates.
  A large **H2** in a push-pull amplifier points to imbalance: mismatched output tubes, unequal
  bias, an unbalanced phase splitter. A single-ended stage produces mostly **H2**, falling off
  smoothly with order.
- **THD+N much larger than THD**: noise and hum dominate. Set *THD+N low edge* to 400 to see
  whether it is hum.
- **Sidebands** at 997 ± 50 Hz or 997 ± 100 Hz in the spectrum (zoom in around the fundamental,
  linear frequency axis): the B+ ripple modulates the signal (power-supply intermodulation).
- **⚠ / CLIPPED** in the tiles: the HS3 input clipped; the result is not valid.
- **THD vs level** and **low frequencies** (output transformer saturation): use the THD vs power
  tab, [section 7.4](#74-thd-vs-output-power).

The HS3's own THD (generator plus input) is about −70 dB (0.03 %), mostly the generator's H2. A
result near that level is limited by the instrument: use [section 8](#8-low-level-distortion-without-the-generators-distortion).

### 7.4 THD vs output power

The **THD vs power** tab steps the output power up and measures both channels at every step:
the curve shows where the amplifier starts to compress and clip, and its power at 1, 3, 5 and
10 % THD. Settings: [MANUAL: THD vs power tab](MANUAL.md#16-thd-vs-power-tab).

![THD vs power tab](screenshots/thd_vs_power.png)

*THD vs power at 1 kHz and 30 Hz (Simulate: a simulated tube amplifier; CH2 has more H2, and
the 30 Hz curves rise at a third of the power: output transformer saturation).*

Wiring as in [7.1](#71-wiring). Before you start:

1. On the **Amplifier** tab set the load, **Max. output power** (the rated power, or a little
   above it to see the clipping knee) and **Max. THD** (10 % is enough to see clipping; 3 % is
   gentler on the amplifier). Run the gain test once: it shows that both channels are wired.
2. Make sure the dummy loads take the power: a sweep to 10 % THD spends a minute or so near
   full power at each frequency.

Measurement:

1. **Frequencies** `997` first. **Start sweep**. The tab measures the gain at 10 mV, then steps
   from 10 mW up (6 steps per decade), re-levelling the generator from the gain it just
   measured, and stops at the THD or power limit. Stop at any time with **Stop** or **F12**.
2. For output transformer saturation run again with **`997, 43, 23`** (each frequency gets its
   own curves; 43 and 23 Hz rather than 40 and 20 Hz, so the harmonics miss the hum lines).
   Use a lower Max. output power for this: a transformer that saturates also loads the output
   tubes hard.
3. **Export CSV…** keeps the points and the power-at-THD table.

Reading the result:

- **Power at 1 % / 3 % / 10 %** (table on the left): the usable output power. A tube amplifier
  is usually rated at 1–5 % THD; compare with the rating and between the channels. A channel
  that reaches its THD level at much lower power has a weak output tube, low B+ on that side,
  or a fault in its driver.
- **Shape of the curve**: THD that rises slowly and evenly (H2 and H3 growing together) is the
  soft compression of a tube stage; a sharp knee where H3 shoots up is clipping. A curve that
  *falls* from the start power before rising is noise and hum at low level (compare THD with
  THD+N there).
- **Gain compression** (lower plot; P −0.5 dB and P −1 dB in the table): the power where the gain
  has fallen by that much. Clipping alone gives about 2 % THD or more at 0.5 dB. A gain that is
  down while THD is still well below that points to B+ sagging or the bias shifting. *not flat*:
  lower the start power.
- **H2 against H3** (dotted and dash-dot): in push-pull H3 should dominate up to clipping. H2
  that grows faster than H3 with power points to unbalanced output tubes or bias; single-ended
  amplifiers show H2 above H3.
- **Low frequencies**: the 43 Hz and 23 Hz curves sitting at a lower power than 997 Hz, with H3
  rising first, is output transformer saturation. Some is normal (small transformers, single
  ended); compare with the specifications and between the channels.
- **"generator limit reached"**: the generator could not drive the amplifier further (12 V pk
  maximum, or the limit set on the Amplifier tab). An amplifier with low gain needs a preamp
  in front for a full sweep.
- **Clipped** (⚠ in the Range column) means the HS3 input clipped: the output exceeded ±80 V,
  which does not happen below about 300 W into 8 Ω.

### 7.5 Intermodulation distortion (IMD)

Two tones at once show distortion that a single sine hides: products where no harmonic falls,
and the bass modulating the treble. Settings: [MANUAL: IMD tab](MANUAL.md#18-imd-tab).

**Wiring**: as for THD (generator to both inputs, outputs on their loads to CH1 / CH2).

1. *Method* **SMPTE**, *Output power* **1 W**, *Averages* 4, **Measure** (about 11 s).
2. Repeat at a higher power (e.g. half the rated power) and with **DIN**.
3. **CCIF / DFD** at 1 W for the high-frequency behaviour.
4. When SMPTE reads below about 0.3 %: measure each channel in **Reference** mode (generator
   also to CH1, that channel's output to CH2). Stereo mode cannot read below the generator's own
   0.1 %.

**Reading it**
- SMPTE at 1 W: push-pull with feedback about 0.05–0.5 %; single-ended without feedback
  several %. Roughly 3–4 × the THD at the same level is normal.
- **d2 dominant** (f2 ± f1): asymmetry, as H2 in THD: unmatched push-pull tubes, an
  unbalanced phase splitter, single-ended operation.
- **d3 dominant** (f2 ± 2·f1): symmetrical compression: output stage near its limit, low bias.
- SMPTE much worse than DIN, with **2·f1 / 3·f1** up: the output transformer saturates at 60 Hz.
- SMPTE rising quickly with power while THD stays low: the power supply sags with the bass (B+
  modulation) or the bias shifts.
- **CCIF d2** (1 kHz) high: asymmetry at high frequencies; **d3** (18 / 21 kHz) high: the
  feedback loop running out of gain or the driver stage slewing.
- Left and right should agree within about 2 ×.

### 7.6 THD vs frequency and power bandwidth

THD at one level across the band shows where the amplifier is worst: at low frequencies the
output transformer, at high frequencies the feedback running out and slewing. The power
bandwidth shows how much power is left at each end. Settings:
[MANUAL: THD vs frequency tab](MANUAL.md#17-thd-vs-frequency-tab).

![THD vs frequency tab](screenshots/thd_vs_frequency.png)

*THD, H2 and H3 at 1 W from 20 Hz to 20 kHz (Simulate: the simulated output transformer saturates
below 60 Hz).*

Wiring as in [7.1](#71-wiring), limits on the Amplifier tab as for [7.4](#74-thd-vs-output-power).

1. **THD at fixed power**, *Output power* **1 W**, 20 Hz … 20 kHz, 6 per decade. **Start
   sweep** (about a minute). Each frequency is re-levelled to the same power.
2. Repeat at half the rated power: the low-frequency rise grows much faster with power than the
   rest.
3. **Power bandwidth**, *THD level* **1 %** (or the level the amplifier is rated at), 3–4
   frequencies per decade. Each frequency gets a power ramp, so this takes several minutes and
   spends time near full power at both ends: check the dummy loads.

Reading the result:
- **Flat THD from 100 Hz to 5 kHz**, rising below and above, is normal. A rise **below
  50–100 Hz with H3** leading is output transformer saturation (more at higher power); with H2
  leading, an unbalanced push-pull stage or single-ended transformer.
- A rise **above 5–10 kHz** means less feedback there (the open-loop gain falls) or a driver
  stage that slews. Harmonics above *THD+N band high* (default 80 kHz) are not measured, so H3
  is there up to a test frequency of about 26 kHz.
- **Power bandwidth**: a good push-pull amplifier keeps its 1 % power from about 30 Hz to beyond
  20 kHz; the −3 dB (half power) points in the Result box show where it falls to half. A small
  or single-ended output transformer loses power below 50–80 Hz.
- Left and right should be close; a channel that loses power earlier at one end has a different
  transformer, coupling capacitor or feedback network.

### 7.7 Transfer curve: crossover and clipping

THD gives one number; the **XY transfer** tab shows *where* in the cycle the distortion
happens. It plots the output against the input with the straight line taken out, so the
remaining bends are easy to see. Details: [MANUAL: XY transfer tab](MANUAL.md#11-xy-transfer-tab).

![XY transfer tab](screenshots/xy_transfer.png)

*Simulated push-pull amplifier at 6 W: CH1 compresses symmetrically and has a slight crossover
kink, CH2 flattens its positive peaks first.*

Wiring as in [7.1](#71-wiring) (*Both outputs*), or with the generator also on CH1 and one
output on CH2 (*Input and output*: shows the real input, polarity and phase too).

1. *Output power* **0.5 W**: the crossover region. A step or dip in the lower plot around zero,
   and *⚠ crossover kink* in the Result box, mean the output stage's idle current is too low.
   Check the bias ([3.5](#35-check-the-bias-cathode-currents)); with **Repeat until Stop** you
   can watch the kink shrink while adjusting it.
2. *Output power* near the rated power: the ends bend over. **Compressing** (gain at the peak
   20–90 %) is the soft onset of clipping that tube amplifiers are liked for; **hard
   clipping** (below 20 %) is the output stage running out of voltage.
3. Compare the + and − peaks: if one end bends much earlier, the output stage clips
   asymmetrically: a weak output tube, an unbalanced phase splitter
   ([9.1](#91-push-pull-balance-phase-splitter)), or the driver running into grid current on
   one side. In a single-ended amplifier some asymmetry is normal (it is the H2).

### 7.8 Dynamic headroom and the power supply

Music has short peaks, and the reservoir capacitors hold B+ up through them: a tube amplifier
reaches a higher power in a short burst than with a continuous sine. The **THD vs power**
tab's *Dynamic headroom* mode measures both with the IHF burst (20 ms of 1 kHz, then 480 ms
at −20 dB) and gives the difference in dB.

1. Wiring as for 7.4: the generator to both inputs, both outputs on their loads to CH1 / CH2.
   Both channels are driven at once, since they share the supply.
2. Set Max. output power on the Amplifier tab to the rated power or a little above: the bursts
   may go to twice it.
3. **Mode → Dynamic headroom (IHF tone burst)**, keep *Also 50, 100, 200 ms bursts* on,
   **Start**. It takes 2–3 minutes.

Reading the result:
- **Continuous power at 1 % THD** is the amplifier's real continuous rating. Compare it with the
  specifications: well below, with a large headroom, is a supply that sags too much (a weak
  rectifier tube, dried-out reservoir capacitors, a mains transformer at its limit, low mains).
- **Dynamic headroom**: a valve rectifier and a modest reservoir give more of it; a stiff supply
  (silicon rectifier, large reservoir) gives close to 0 dB, with a higher continuous power.
  Compare the two channels, and the amplifier before and after a change, rather than with a
  fixed number.
- **Supply τ** (from the longer bursts): how fast B+ sags. Larger reservoir capacitors make it
  longer.
- **Droop** of the burst's peaks that differs between the + and − halves points at one output
  tube, or at its share of the supply (a screen supply that sags on one side).
- **Before and after**: *Store as reference* before a rectifier swap, a capacitor change or a
  new mains transformer, then measure again. Both continuous power and headroom change; the
  plots show the old result dashed.

---

## 8. Low-level distortion without the generator's distortion

A good push-pull amplifier with feedback reaches 0.01–0.05 % at low power: the same level as the
HS3 generator's own distortion (H2 ≈ −70 dBc). The **Distortion** tab in **reference mode**
measures the amplifier's input and output together and removes the part of the output's
harmonics that came from the generator. Its floor is about −80 dB THD, and averaging many
captures pulls harmonics far below the noise. Method and settings:
[MANUAL: Distortion tab](MANUAL.md#19-distortion-tab).

![Distortion tab, reference mode](guide/distortion_reference.png)

*Distortion tab in reference mode (Simulate: a simulated amplifier with gain 10, H2 −74 dB,
H3 −80 dB). The outlined bars are the total output; the solid bars the amplifier's own
harmonics, with the generator's distortion removed.*

### 8.1 Wiring (one channel at a time)

```
 AWG out ──T──────────────► amplifier L input
           │
           └──► CH1                 amplifier L output (on dummy load) ──► CH2

 amplifier R input: shorting plug;  R output: on its dummy load
```

Put the T-piece at the amplifier input, so CH1 sees exactly what the amplifier sees.

### 8.2 Settings and measurement

| Setting | Value |
|---|---|
| Use the HS3 generator | ✓ |
| Frequency | **1k** (locked to the sample clock it becomes 998.38 Hz, which is not a multiple of 50 Hz) |
| Amplitude | for the output level you want, e.g. 0.1 W or 1 W (see [3.4](#34-find-the-gain-and-the-input-level-for-a-given-output-power)) |
| Lock to sample clock (coherent) | ✓ |
| Channel | **CH2** (the amplifier output) |
| Reference mode (other channel = device input) | ✓ |
| Polarity / Range | **auto** / **Auto** |
| Harmonics K | **23** (default) |
| Captures | **64** (0 = until Stop) |
| Record length / Resolution | **16384** / **Auto** |

1. Click **Start**. The tiles update while the captures accumulate. Wait for all 64.
2. Read **THD** (dB and %), the **Largest harmonics** and the **Gain** tile (dB, factor, phase and
   polarity of the amplifier).
3. **Export CSV…**. Then move the cables to the right channel and repeat.
4. Repeat at several levels (e.g. 10 mW, 100 mW, 1 W): with class AB output stages THD often
   **rises at low level** because of crossover distortion.

### 8.3 Reading the result

- **Solid bars** are harmonics that are really there; **pale bars** are upper limits (not found
  above the noise of the average, the red mark). If THD reads "< −95 dB", nothing was found: use
  more captures.
- The **residual** plot shows the distortion waveform over one period:
  - a smooth single wave per period (two humps) → H2, as from a single-ended stage;
  - sharp kinks at the zero crossings (0° and 180°) → **crossover distortion**: bias of a class AB
    stage too cold, or mismatched output tubes;
  - flat or bent peaks → the start of clipping or grid current.
- **Gain tile polarity**: *inverting* is normal for some amplifiers; both channels should agree.

**Limits of reference mode.** It assumes that the amplifier's gain is the same at the fundamental
and at its harmonics. A tube amplifier's coupling capacitors and output transformer make the gain
fall off at the low and high end, and then the generator's own harmonics are not cancelled
exactly: small false harmonics can appear. Test at **1 kHz**, where the response is flat, and
check that the highest harmonic you rely on (K × 1 kHz) is still inside the flat part of the Bode
plot ([section 6](#6-frequency-response-of-both-channels)). Avoid reference mode at frequencies
near the response's roll-off.

---

## 9. Channel balance

The two channels of a stereo amplifier should match. Differences point to aged or mismatched
tubes, drifted resistors, or a fault in one channel.

**Gain balance at 1 kHz**: the **gain test** on the Amplifier tab
([3.4](#34-find-the-gain-and-the-input-level-for-a-given-output-power)) shows the **channel
balance** (CH2 − CH1, in dB) and the polarity of each channel directly.
1. Run the gain test, with the volume control where you want to check it.
2. Read *Channel balance*. Good: within **0.5 dB**. More than 1 dB (the tab adds a note):
   find the cause.
3. Without the Amplifier tab's wiring, the FFT tab with *Channel* **CH1 + CH2** gives the same
   from the **Fundamental** tile: 20·log<sub>10</sub>(V<sub>CH2</sub> ÷ V<sub>CH1</sub>).
4. With a volume control, repeat at several positions (full, −10 dB, −30 dB): a dual pot that
   does not track gives a balance error that changes with the volume, worst at low settings.

**Response balance**: after a Bode stereo sweep ([section 6](#6-frequency-response-of-both-channels))
choose *View* → **Difference CH1 − CH2**. The gain plot shows CH1 − CH2 in dB with a green
±0.5 dB band, the phase plot the phase difference.

![Bode plot, difference view](guide/bode_balance.png)

*Difference view of the simulated sweep of section 6: CH2 is 0.8 dB lower at 1 kHz, peaks
before CH1 rolls off, and then falls faster (a different feedback network or output
transformer). A real stereo amplifier should stay inside the band from 20 Hz to 20 kHz.*

- **A constant offset** across the band: a gain difference (tubes, feedback resistors, volume
  pot tracking), the same as the gain test's balance.
- **Diverging only at the ends**: the channels' −3 dB points differ: output transformers,
  coupling capacitors, or the feedback network's compensation capacitor.
- **A phase difference** that grows at high frequencies goes with a different roll-off; one
  near 180° everywhere is reversed polarity (the summary says so and leaves the 180° out).

The summary under *CH1 − CH2* gives the difference at 1 kHz, the largest gain and phase
difference in 20 Hz – 20 kHz, and whether the channels stay within ±0.5 dB.

**Distortion balance**: the FFT tab's THD tiles and harmonics table show both channels side by
side. A channel with clearly more H2 (push-pull) has an imbalance in its output stage or phase
splitter.

**Hum and noise balance**: the Hum & noise tab shows both channels in every tile. One noisy or
humming channel: swap tubes between channels ([4.3](#43-which-hum-is-it-reading-the-hum-lines)).

**Polarity**: both channels must have the same phase. The gain test shows *in phase* /
*inverted* per channel and warns when they differ. The Bode stereo sweep's summary shows the
polarity of each channel and warns about opposite polarity; on the oscilloscope (generator to both inputs, outputs to CH1 and CH2)
the two waveforms should be in phase. A channel 180° out of phase has its output wiring reversed
(output transformer leads or speaker terminals). With global feedback taken from the
secondary, a reversed output transformer would make that channel oscillate instead.

**Crosstalk**: the **Crosstalk** tab ([MANUAL: Crosstalk tab](MANUAL.md#14-crosstalk-tab)).
1. Generator to the left input, the right input shorted, dummy loads on both outputs; the left
   output to CH1, the right output to CH2. *Direction* Left → Right, *Output power* 1 W.
2. Start the sweep, then swap everything round for Right → Left.
3. Once per session: *HS3 floor* with the generator straight to CH1 and CH2 shorted, to see the
   limit of the measurement.

Tube amplifiers typically reach −50…−70 dB at 1 kHz. Worse below ~100 Hz: the channels share
the power supply, so check the B+ decoupling capacitors between the channels. Worse towards
20 kHz, rising 6 dB per octave: capacitive coupling between the channels' wiring (input leads,
the volume pot, grid wiring); a phase near +90° confirms it. Very different values in the two
directions point to one channel's layout or a shared ground return carrying one channel's
output current.

### 9.1 Push-pull balance (phase splitter)

Inside each channel, the phase splitter must drive the two output tubes equally and in
opposite phase. An unbalanced splitter gives H2 in a push-pull amplifier, uneven clipping
([7.7](#77-transfer-curve-crossover-and-clipping)) and less hum cancellation. **Bias & balance**
tab, mode *Push-pull balance*.

> The splitter's outputs sit at 100–300 V DC. Use **1:10 probes rated for B+**, connect them with
> the amplifier off, and set both probe factors to 10×.
>
> This mode is DC coupled, so the probes divide the DC as well. Choose **16 bit**: at 12 bit a weak
> signal does not show beside the DC.

1. Generator to the amplifier input (0.1 V pk), dummy loads connected.
2. CH1 and CH2 on the two output-tube grids (or the two splitter outputs before the coupling
   capacitors), probe grounds to the amplifier ground.
3. **Start sweep** (20 Hz … 100 kHz).

- Within **±2 % and ±2°** from 100 Hz to 10 kHz is good. A constant imbalance: the splitter's
  load resistors (a cathodyne's plate and cathode resistors, a long-tailed pair's plate
  resistors) differ, or one tube is weak.
- A phase error growing above 10–20 kHz is normal for a long-tailed pair (one side is driven
  through the tail); it should stay below about 5° at 20 kHz.
- Measured at the grids, a difference at low frequencies points to the coupling capacitors or
  grid resistors.
- The tab warns when the two signals are in phase: one probe is on the wrong point.

### 9.2 Output stage under drive (tube match and AC balance)

Equal idle currents ([3.5](#35-check-the-bias-cathode-currents)) do not make a matched pair. A
tube with less transconductance carries less of the signal, which shows only under drive, as H2
and uneven clipping. **Bias & balance** tab, mode *Output stage under drive*. Details:
[MANUAL: Output stage under drive](MANUAL.md#output-stage-under-drive).

It needs **fixed bias with an unbypassed 1–10 Ω sense resistor in each output tube's cathode**.
A cathode-bias resistor, or one shared by both tubes, is refused.

1. Amplifier **off**: CH1 across one sense resistor, CH2 across the other (as for the bias
   check), the ground clips to the amplifier ground. Dummy load on the output, generator to the
   input.
2. Enter both resistors. Give the tab the output power: the output transformer's turns ratio
   (best, from [6.7](#67-output-transformer-unpowered) or the datasheet: √(Zprimary / Zload)), or
   the amplifier gain. Left at 0, the tab takes them from the last Output transformer sweep and
   the Amplifier tab's gain test.
3. Set Max. output power on the Amplifier tab, switch on, let the bias settle, **Start steps**.

Reading the result:
- **AC balance** within 5 % is a matched pair; above 10 % the weaker tube is named. Swap the
  tubes between the sockets: if the imbalance follows the tube, it is the tube; if it stays, it
  is the drive (phase splitter, grid resistors, coupling capacitors, see
  [9.1](#91-push-pull-balance-phase-splitter)).
- A **DC difference** that grows with power puts a DC flux offset in the output transformer
  (low-frequency distortion, earlier core saturation).
- **Mean currents** rise under drive in class AB. A mean current that **falls** points to grid
  current charging the coupling capacitors, or a bias supply that moves (see
  [10.3](#103-overload-recovery-grid-blocking)).
- **Conduction angle**: the stage is in class A up to the power where a tube first cuts off. Many
  class AB designs leave class A at 1–5 W.

**Trimming the AC balance.** Where the amplifier has an AC-balance pot (or a pot that trims the
splitter), use **Live trim** at a power that matters, for example a third of the rated power.
Turn the pot for the lowest *H2 of i_d*. The difference current is what the output transformer
passes on, so this is the balance the speaker hears. It is not the same as equal idle currents,
so set the DC balance first ([3.5](#35-check-the-bias-cathode-currents)), then trim the AC
balance under drive, then check the idle currents again.

Without sense resistors, trim from the output instead: the **FFT** tab in Continuous mode with
the output on CH1, at the same power. Its *H2 (lowest held)* tile keeps the lowest H2 reached
while you turn the pot; *Reset H2 min* starts again.

---

## 10. Oscillation and instability

An amplifier that oscillates may still seem to work, but it runs hot, distorts and can destroy
its output tubes. Signs: output tubes with glowing (red) plates, a warm dummy load at idle,
distortion that is too high, THD+N far above THD, a "thick" or fuzzy trace. The **Square &
stability** tab has three checks for this; settings and method:
[MANUAL: Square & stability tab](MANUAL.md#10-square--stability-tab).

Wiring for all three: as for THD ([7.1](#71-wiring)): generator to both inputs, each output on
its dummy load to CH1 / CH2.

### 10.1 Oscillation check (idle and driven)

1. *Mode* **Oscillation check**, *Output level* **2 V pk**, *Test tone* **1k**. **Measure**
   (a few seconds): one capture with the generator at 0 V, one with the sine.
2. Repeat at higher levels (half and full rated power: about 0.7 and 1.0 × √(2·P·R) V pk) and
   with the capacitive load of [10.2](#102-square-wave-and-capacitive-load-stability-margin):
   many parasitic oscillations only start with a signal or a capacitor.

Reading it:
- **none** on both lines: no line above 2 mV between 20 kHz and 5 MHz.
- **⚠ oscillation** with a frequency of **tens to hundreds of kHz**: the global feedback loop
  (too little phase margin; compensation, Zobel network). **Hundreds of kHz to MHz**: a local
  parasitic oscillation in one tube: grid- and screen-stopper resistors, lead dress.
- **Only when driven**, with the bursts in the lower plot on the **positive or the negative
  peaks only**: the output tube conducting there oscillates: its grid stopper.
- **check** (2–10 mV) at a fixed frequency also present idle with the amplifier **off**: radio
  pickup in the wiring, not the amplifier.

**Motorboating** (a slow "putt-putt") is below this band: use the **Oscilloscope** tab with
inputs shorted, *Time span* **1 s** or **2 s**, coupling **DC**: slow regular bursts or a
wandering baseline. Usual cause: dried-out decoupling capacitors between the stages. For a
quick look at the waveform itself the Oscilloscope tab at 12 bit, *Time span* 20 µs … 2 ms also
shows an oscillation directly ([MANUAL: Oscilloscope tab](MANUAL.md#7-oscilloscope-tab)).

![Oscilloscope with a square wave](guide/scope_square.png)

*Oscilloscope, 1 kHz square wave (Simulate: CH2 is a simulated RC low-pass).*

### 10.2 Square wave and capacitive load (stability margin)

![Square & stability tab](screenshots/square_stability.png)

*Square wave at 1 kHz (Simulate: CH2 rings at 44 kHz with ζ 0.2, as a lightly damped amplifier
does into a capacitive load).*

1. *Mode* **Square wave**, *Frequency* **1k**, *Output level* **2 V pk** (0.5 W into 8 Ω; keep
   square waves low: they heat the load twice as much as a sine), *Load* `8 Ω`. **Measure**.
2. **Resistive load**: a clean edge with at most one or two small, quickly decaying overshoots
   is good. Click **Store** in the slot **Ref 1** above the plots.
3. **Capacitive load**: amplifier off, put a film capacitor **in parallel with the dummy load**
   (0.1 µF, then 0.47, 1 and 2.2 µF), write it in *Load* (`8 Ω ∥ 1 µF`), switch on and measure
   again. The ringing grows with C and its frequency falls; the dashed trace (Ref 1) is
   the resistive load.
4. **10k** shows the high-frequency response of a fast amplifier in more detail. If the Result
   box says *⚠ not settled within the half period*, use the figures at **1k**. **40** and
   **90** show the tilt of the flat tops (at 50 or 100 Hz mains hum would be part of it).
5. Adjusting a compensation capacitor or Zobel network: tick **Repeat until Stop**.

Reading it:
- **Rise time**: a few µs (0.35 / t<sub>r</sub> ≈ the −3 dB bandwidth: 3.5 µs ≈ 100 kHz).
  Left and right within about 20 %.
- **Overshoot and ζ**: with a resistive load little overshoot (< 10 %) and ζ above 0.5. With a
  capacitive load a stable amplifier still rings down within a few cycles; **ζ below 0.2**
  (marked ⚠) is close to oscillation, and ringing that does not die out, or the oscillation check
  flagging with the capacitor, means the feedback loop has too little phase margin.
- **Tilt** at 40 Hz: 8 to 40 % is normal for a push-pull amplifier with feedback, up to 65 %
  for a single-ended one; f<sub>L</sub> is the corner of a first-order high-pass with the same
  tilt (8 % is 2 Hz, 37 % is 10 Hz, 66 % is 20 Hz). Left and right should match; much
  more tilt on one side points to a coupling capacitor or the output transformer.

**Never** test with a capacitor alone (without the dummy load): for a tube amplifier that is an
open output at low frequencies.

### 10.3 Overload recovery (grid blocking)

When a tube amplifier is driven into clipping, grid current charges the coupling capacitors of the
output (or driver) stage. After the overload the bias is shifted and the gain drops until they
discharge: on music a "farting" or choked sound after loud passages. Settings:
[MANUAL: Overload recovery](MANUAL.md#10-square--stability-tab).

1. On the **Amplifier** tab set *Max. output power* to about the **clipping power** (from
   [7.4](#74-thd-vs-output-power): the power at 3–5 % THD). The burst level is relative to it.
2. *Mode* **Overload recovery**, *Tone* **1k**, *Burst* **50 ms**, *Overdrive* **+6 dB**.
   **Measure** (about 15 s). **Dummy load only.**
3. Repeat with **+12 dB** and **100 ms**: blocking grows with both.

Reading it:
- **Dip** and the time **within 1 dB**: a well-behaved amplifier shows less than 1 dB and is
  back within a few ms. Several dB recovering over **tens to hundreds of ms** is grid blocking;
  long times point to large coupling capacitors or high grid resistors, and a dip that grows a
  lot from +6 to +12 dB to a driver that cannot supply grid current.
- **LF shift**: a low-frequency jump of the output after the burst; large values (hundreds of mV)
  go with blocking or a power supply that sags and recovers.
- During the burst the gain change shows how hard it clipped (−3 to −10 dB is normal at +6 dB).

---

## 11. Symptom → likely cause → which test

| Symptom | Likely cause | Test |
|---|---|---|
| 50 Hz hum that changes with the hum-balance pot | Heater hum, heater circuit not balanced | [4.5](#45-adjusting-a-hum-balance-pot) hum-balance pot, [4.6](#46-heater-elevation) elevation |
| 50 Hz that ignores the pot but changes with the charger or cables | Ground loop in the measurement setup | [4.7](#47-ground-loops), laptop on battery |
| 50 Hz hum that changes with the volume control | Hum enters before the volume pot: input wiring, input ground | [4.7](#47-ground-loops) volume-pot test |
| Strong 150 / 250 Hz with the 50 Hz | Stray field of the power transformer or a choke | [4.8](#48-heater-wiring-and-transformer-orientation) orientation, search coil |
| 100 Hz largest, then 200, 300 Hz | B+ ripple: aged or small filter capacitors, missing choke | [4.3](#43-which-hum-is-it-reading-the-hum-lines), [4.10](#410-the-b-supply-ripple-map-and-sag) ripple map (which stage) |
| 100 Hz in a push-pull amplifier | Output stage unbalanced (bias, tubes), ripple via the driver supply | [4.3](#43-which-hum-is-it-reading-the-hum-lines), bias check, [7](#7-thd-at-a-fixed-level) (H2) |
| 100 Hz rose after adding heater elevation | Elevation divider not bypassed | [4.6](#46-heater-elevation) |
| Strong 50 Hz and 100 Hz, pot has no effect | One half of the rectifier weak (unbalanced ripple) | [4.3](#43-which-hum-is-it-reading-the-hum-lines); [4.10](#410-the-b-supply-ripple-map-and-sag) ripple map at the reservoir; check the rectifier |
| Hum or hiss in one channel only | A tube in that channel (heater–cathode leakage, noisy) | Swap tubes L↔R, [4.3](#43-which-hum-is-it-reading-the-hum-lines), [5](#5-noise-and-signal-to-noise-ratio) |
| Hiss, crackle, popping | Noisy or microphonic tube, carbon-composition resistor | [5](#5-noise-and-signal-to-noise-ratio) Continuous, [5.1](#51-microphonic-tubes-the-tap-test) tap test; [10.1](#101-oscillation-check-idle-and-driven) |
| Crackle or pops now and then, or only once warm | A part in one channel (resistor, capacitor, tube, joint), or the mains / supply when both channels | [5.2](#52-crackles-that-come-and-go-the-crackle-hunter) crackle hunter: one channel or both |
| Ringing or howl when a tube is tapped, with loud bass or with the speaker close | Microphonic tube (a loose grid or plate); crackle when tapped: a cracked joint or a loose socket | [5.1](#51-microphonic-tubes-the-tap-test) tap test, swap tubes L↔R |
| Noise tile shows ⚠ | The amplifier is quieter than the HS3 floor | [3.3](#33-measure-the-hs3s-own-noise-floor-once-per-session); the result is an upper limit |
| Output tubes red-plating, warm load at idle | Parasitic or ultrasonic oscillation | [10.1](#101-oscillation-check-idle-and-driven) |
| Fuzz on one half of the sine wave | Parasitic oscillation in one output tube | [10.1](#101-oscillation-check-idle-and-driven) driven, grid stoppers |
| Slow "putt-putt" | Motorboating: dried-out decoupling capacitors | [10.1](#101-oscillation-check-idle-and-driven) with *Motorboating check* (0.2–20 Hz line, hum pumping) |
| Loud thump in the speakers at switch-on | Leaky coupling capacitor, no grid-leak or bleeder path, DC imbalance in the output stage | [3.6](#36-the-whole-amplifier-in-one-run-test-sequence-and-report) power-up thump |
| HF peak in the Bode plot (△, *HF peak* in the summary), ringing on square waves | Small stability margin in the feedback loop | [6.4](#64-reading-the-response), [10.2](#102-square-wave-and-capacitive-load-stability-margin) |
| Bode *CH1 − CH2* outside ±0.5 dB at the ends only | Different output transformers, coupling capacitors or feedback compensation | [9](#9-channel-balance) difference view |
| Hum-like bass or a narrow stereo image; one channel audible in the other | Crosstalk: shared B+ decoupling (low frequencies), wiring or ground return (high frequencies) | [9](#9-channel-balance) Crosstalk tab, both directions |
| Left and right gain differ by more than 1 dB | Aged or mismatched tubes, drifted resistors, volume pot tracking | [9](#9-channel-balance) |
| High H2 in a push-pull amplifier | Mismatched output tubes or bias, unbalanced phase splitter | [7.3](#73-reading-the-result), [3.5](#35-check-the-bias-cathode-currents) bias, [9.2](#92-output-stage-under-drive-tube-match-and-ac-balance) under drive, [9.1](#91-push-pull-balance-phase-splitter) splitter |
| Idle currents match, yet H2 is high or one half clips first | Output tubes with unequal transconductance: matched at idle, not under drive | [9.2](#92-output-stage-under-drive-tube-match-and-ac-balance) AC balance, swap the tubes |
| One half of the sine clips earlier | Weak output tube, unbalanced splitter, driver grid current | [7.7](#77-transfer-curve-crossover-and-clipping) + / − peaks, [9.1](#91-push-pull-balance-phase-splitter) |
| Output tubes run hot or wear quickly, or one glows more | Bias too hot or mismatched | [3.5](#35-check-the-bias-cathode-currents) |
| Preamplifier sounds dull or loses level into this amplifier | Low or strongly capacitive input impedance | [6.6](#66-input-impedance) |
| Little feedback margin, HF peak, after a transformer swap | Output transformer with a low primary resonance, wrong tap | [6.7](#67-output-transformer-unpowered) |
| THD rises at low level, kinks at the zero crossings | Crossover distortion: class AB bias too cold | [7.7](#77-transfer-curve-crossover-and-clipping) at 0.5 W, [3.5](#35-check-the-bias-cathode-currents), [8.3](#83-reading-the-result) residual |
| Sidebands at f ± 100 Hz around the test tone | B+ ripple modulates the signal | [7.3](#73-reading-the-result) |
| THD+N much larger than THD | Hum, noise or out-of-band content | [7.3](#73-reading-the-result): low edge 400, bandwidth 20k; [4](#4-hum-measuring-and-hum-balancing), [5](#5-noise-and-signal-to-noise-ratio) |
| THD at 43 Hz ≫ THD at 997 Hz (high power) | Output transformer saturation | [7.4](#74-thd-vs-output-power), frequencies `997, 43, 23` |
| Bass boomy or thin on one channel only, both measure flat into the load | Output impedance differs: less feedback on that side, output tube | [6.5](#65-output-impedance-and-damping-factor) Left vs Right |
| Less power than specified, or less after a rectifier swap | B+ sags: weak rectifier tube, dried-out reservoir capacitors, a soft mains transformer | [7.8](#78-dynamic-headroom-and-the-power-supply) |
| Bass makes the treble rough; THD fine | Intermodulation: bias shift or B+ sag with the bass, output transformer | [7.5](#75-intermodulation-distortion-imd) SMPTE vs DIN, 2·f1 / 3·f1 |
| Choked, "farting" sound after loud passages | Grid blocking: coupling capacitors charged by grid current during clipping | [10.3](#103-overload-recovery-grid-blocking) |
| Oscillates only with a speaker or long cable, fine on the dummy load | Too little phase margin with a capacitive load | [10.2](#102-square-wave-and-capacitive-load-stability-margin) with 0.1–2.2 µF, [10.1](#101-oscillation-check-idle-and-driven) |
| Bass or treble harsh at high level only | Output transformer (low end) or slewing / feedback (high end) | [7.6](#76-thd-vs-frequency-and-power-bandwidth) THD vs frequency, power bandwidth |
| One channel reaches 1 % THD at much lower power | Weak output tube, low B+ or bias on that side | [7.4](#74-thd-vs-output-power), swap tubes L↔R |

---

## 12. Typical values for tube amplifiers

Rough guidance from experience, not specifications: individual designs differ widely. Compare
an amplifier mostly with itself (before / after, left / right) and with its own specifications.

| Quantity | Push-pull with feedback | Single-ended, little or no feedback | Look for a fault when |
|---|---|---|---|
| Hum + noise at the output, unweighted, 20 Hz – 20 kHz | 0.1–1 mV | 0.5–3 mV | > 5 mV, or one channel far above the other |
| S/N A-weighted re 1 W into 8 Ω | 80–95 dB | 70–85 dB | < 70 dB |
| Largest hum line | 50 Hz or 100 Hz, < 0.5 mV | 100 Hz, < 2 mV | a line > 3 mV |
| THD at 1 W, 997 Hz | 0.05–0.5 %, mostly H3 | 0.5–3 %, mostly H2 | H2 > H3 in push-pull; channels differ > 2× |
| SMPTE IMD at 1 W | 0.05–0.5 % | 1–5 % | channels differ > 2×, d2 ≫ d3 in push-pull |
| −3 dB bandwidth at 1 W | 2…10 Hz – 50…100 kHz | 10…20 Hz – 20…40 kHz | HF peak > 2 dB |
| Gain difference L / R at 1 kHz | < 0.5 dB | < 0.5 dB | > 1 dB |
| Crosstalk at 1 kHz | −50…−70 dB | −50…−70 dB | > −40 dB |
| Square-wave rise time (10–90 %) | 2–7 µs | 5–15 µs | channels differ > 30 % |
| Overshoot, resistive / with 1 µF across the load | < 10 % / < 40 %, dies out in 2–3 cycles | similar | ζ < 0.2, or ringing that does not die out |
| Tilt of a 40 Hz square wave | 8–40 % | 35–65 % | channels differ > 2× |
| Power bandwidth at 1 % THD (half power) | 30 Hz – > 20 kHz | 50 Hz – 15…20 kHz | one end far narrower on one channel |
| Gain dip after a +6 dB, 50 ms overload | < 1 dB, back within 20 ms | < 2 dB, back within 50 ms | several dB for > 100 ms |
| Output impedance at 1 kHz (8 Ω tap) | 0.5–2 Ω (DF 4–16) | 2–8 Ω (DF 1–4) | channels differ > 20 %, sharp HF peak |
| Idle current match of the two output tubes | within 2–5 % | – | > 10 %, or drifting after warm-up |
| Idle plate dissipation (class AB) | 60–70 % of the rating | 70–90 % (class A) | > 100 % |
| Phase splitter balance, 100 Hz – 10 kHz | ±2 %, ±2° | – | > 5 %, or > 5° at 20 kHz |
| Smallest gain near zero (XY transfer, 0.5 W) | 95–100 % | 95–100 % | below 95 % (marked ⚠): crossover kink |
| Input impedance at 1 kHz | 47 kΩ – 1 MΩ ∥ 50–300 pF | same | far below the volume pot's value |
| Output transformer primary resonance | 40–100 kHz | 30–80 kHz | < 30 kHz, or > 15 dB high |

The HS3's own limits for comparison: noise floor about 54 µV (unweighted) on the ±0.2 V range,
single-channel THD about −70 dB, reference-mode floor about −80 dB THD
([MANUAL: Measured performance of the HS3](MANUAL.md#24-measured-performance-of-the-hs3)).
