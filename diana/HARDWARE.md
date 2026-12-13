# Target hardware: TiePie Handyscope HS3-10

Measured on 2026-12-12 with python-libtiepie 1.5.7 (LibTiePie-hw 1.5.7.3), generator output
split with a T straight into CH1 and CH2. Constants live in `config.py`.

## Section 0 answers

| Question | Answer (evidence) |
|---|---|
| How to talk to it | Vendor SDK: `libtiepie` (python-libtiepie), block mode, no trigger (`trigger.timeout = 0`). |
| Record length | Up to **131 072** samples per channel at every resolution. `record_length_max` reports 262 144, but the HS3 sets 131 072 at most (read back, also with one channel enabled). Default here 16 384. |
| A/D resolution | 12, 14, 16 bit (8 bit is refused: `InvalidValueError`). 14/16 are "enhanced" (oversampled 12-bit): at 16 bit the codes run −32768 … +32752 (= 2047·16), at 14 bit −8192 … +8188. |
| Raw codes | `ch.data_raw_value_min/zero/max` read **0** through the Python bindings and `get_data_raw()` needs ctypes buffers. Instead: `get_data()` volts are exact multiples of range/2^(bits−1) (checked at 12/14/16 bit), so codes = round(volts/lsb) is exact. Clip check uses these codes against −2^(bits−1) … 2047·2^(bits−12), margin one 12-bit step. |
| Sample rates | 16 bit: max **195.3 kS/s** (195 312.5/2^k), 14 bit: max **3.125 MS/s**, 12 bit: max 10 MS/s, as in the datasheet. `sample_rate_max` reports 390.6 kS/s and 6.25 MS/s, but setting those gives 195.3 k and 3.125 M (read back 2026-12-13, with one and with two channels enabled), so `HS3Scope.fs_max` reads back the real maximum. Requests are rounded **down** to the grid, so the driver steps the request up until the actual rate covers what is needed. |
| Input ranges | ±0.2, 0.4, 0.8, 2, 4, 8, 20, 40, 80 V. **2 V and up switch in an attenuator** (see below). |
| Signal source | Built-in AWG. Sine frequencies are quantised: near 1 kHz to multiples of 10 MHz/2^24 = 0.596 Hz (1000 → 1000.166 Hz), finer below (0.0298 Hz near 100 Hz), coarser above. `frequency_mode` for the sine is signal-frequency only; arbitrary mode has 256 Ki points and up to 50 MS/s. |
| Shared clock? | **Yes.** Measured frequency = generator's reported frequency to **2.2·10⁻⁹** relative; std 4 µHz, drift −7 µHz over 23 s (a separate crystal would differ by 10⁻⁵…10⁻⁴). A frequency of exactly M·fs/N (M odd) can be set (read-back identical), and then the rectangular FFT puts the fundamental in one bin: neighbours −99 … −106 dB (= the noise floor per bin) against −12 dB for a non-coherent 1000.166 Hz. So path A works; path B is kept for external signals and as a fallback. |
| Capture rate | 16 bit, 48.8 kS/s, N 16 384: ≈ 2.8/s (record 336 ms). 16 bit, 97.7 kS/s, 16 384: 5.55/s; 195 kS/s: 10.4/s; 12 bit 1 MS/s: 35/s; 16 bit 97.7 kS/s, N 4096: 21/s. Overhead ≈ 12 ms per capture. |
| Captures in flight after a change | None in block mode when settings are changed between captures: the 1st capture after a range change already has the right scale (ratio 1.0005 / 1.0000 / 0.9997 over 8/2/4 V). The driver still drops 1 capture after any hardware change and tags every frame with a settings key. |
| Two channels | Yes, both always enabled; reference mode uses the other channel as the device input. |

## Front end and ranges (0.15 V pk, 998 Hz, 16 bit, 16 captures)

| Range | THD | THD+N | noise |
|---|---|---|---|
| 0.2 V (75 % FS) | −61.8 dB | −59.3 | −63.0 |
| 0.4 V | −68.3 | −61.2 | −62.2 |
| 0.8 V | −68.5 | −60.4 | −61.1 |
| 2 V | −68.9 | −50.0 | −50.1 |
| 4 V | −61.2 | −46.8 | −47.0 |
| 8 V | −54.7 | −43.9 | −44.4 |

The noise jumps ~12 dB between 0.8 V and 2 V: ranges ≥ 2 V use an attenuated path. For a small
signal use the 0.4 / 0.8 V range (the tab shows a hint). Near full scale the converter adds
distortion (0.2 V range at 75 % FS: H2 −62 dB), so auto range aims for a peak ≤ 60 % of full scale.

## Generator + scope, single channel (2 V range, 16 bit, path A)

| Amplitude | THD | H2 | THD+N |
|---|---|---|---|
| 0.25 V pk | −71.6 | −79.5 | −54.4 |
| 0.5 V pk | −72.9 / −72.4 | −74.2 / −73.6 | −60.2 |
| 1.0 V pk | −70.2 (64 captures) | −70.4 | −64.9 |
| 1.5 V pk (generator switches to its 12 V amplitude range) | −66.8 | −67.1 | −63.8 |

H2 rises about 4–5 dB per doubling of the level, i.e. a second-order source grows ~ like the level.
With one generator and one scope the two can't be fully separated; the two-channel loop-back
(below) shows the scope inputs differ by about −80 dB, so the −70 dB H2 is mostly the generator's.

THD vs frequency (1 V pk, 24 captures): 1 kHz −69.9, 3.3 kHz −69.5, 10 kHz −72.8, 20 kHz −73.0,
100 kHz −71.7 dB (H2–H9 only).

Noise of the average per harmonic falls as √N: H2 noise −112 dB at 16 captures, −119 dB at 64.

## Two-channel loop-back floor (both channels on the bare generator)

64 captures, 998.378 Hz, 1 V pk, 2 V ranges: gain 1.00014 (+0.001 dB), phase +0.04°, polarity
normal (phase), **device THD −79.6 dB** (H2 −87.4, H3 −88.1, many higher ones about −90 dB).
This is the difference between the two inputs' own distortion: the floor of reference mode.
The source's H2 (−70.2 dB) is cancelled.

## Arbitrary generator (two-tone IMD, 2026-12-13)

- `ST_ARBITRARY` with `FM_SAMPLERATE`; `data_length_max` 262 144 (only readable in arbitrary
  mode). `set_data` needs an `array.array('f')`.
- **Buffer lengths are rounded up to a power of two** and the data stretched to it: 1000 → 1024,
  100 000 → 131 072, 250 000 → 262 144 (a 250 000-point buffer played 5 % slow).
- **Sample rates are 50 MHz ÷ an integer**, rounded to the nearest: 2.62144 M → 2.5 M, 3 M →
  3.125 M, 1.31072 M → 1.3158 M. 3.125 MSa/s (÷ 16) with 262 144 points gives 11.92 Hz per
  buffer = 16 bins of a 131 072-point capture at 97.66 kSa/s: every tone is coherent.
- Tone amplitudes at 1 V pk: within 0.3 % at 60 Hz / 7 kHz, −2.7 % at 19 / 20 kHz.
- Two-tone floor, generator on CH1 and CH2, 1 V pk, 8 captures: SMPTE 0.10 % (d2 −60 dB,
  2·f1 −71 dB), DIN 0.10 %, CCIF / DFD 0.016 % (d2 −76 dB). Reference mode (CH2 − gain × CH1):
  SMPTE 0.017 %. 8 captures of 1.34 s take 12.5 s.
- **The data is scaled to peak 1** (2026-12-13): a buffer whose peak is 0.25 plays exactly as
  loud as one at 1.0 (0.997 V pk at amplitude 1 V both times). Levels must be set with the
  amplitude; only the ratios inside one buffer count (the overload-recovery burst uses this).
- Switching from arbitrary back to sine resets `frequency_mode` to signal frequency; the tabs
  set it explicitly anyway. `amplitude = 0` is accepted (idle oscillation check).

## Square wave and wideband floor (2026-12-13)

- The generator's square-wave edges are faster than 0.1 µs: one sample at 10 MSa/s. After a
  step the inputs settle by 1–2 % within the first µs (a small hook), so in loop-back a 10–90 %
  rise time reads 0.09–0.2 µs, no overshoot, no tilt.
- 12 bit, 10 MSa/s, 131 072 points, 20 kHz – 5 MHz without the test tone's harmonics: idle on the
  0.2 V range the largest line is 0.15 mV (3.56 MHz), band 0.3–0.4 mV rms; with a 1 kHz 4 V pk
  sine on the 8 V range 1 mV at 4.6 MHz, band 4.6 mV rms (12-bit quantisation and the generator's
  noise).

## DC offset and the generator output (2026-12-13)

- DC coupled, 16 bit, generator driving 0 V into a loop-back: +0.4 / −2.9 mV (CH1 / CH2) on the
  2 V range, +9 / +1 mV on the 8 V range. The Bias & balance tab's *Zero* takes this out.
- With the generator output **disabled** the looped-back inputs float: 1.6 V at first, decaying
  to tens of mV, with 0.16 V rms of pickup on the 8 V range. Not an offset; with the probes on a
  low-impedance point (a cathode resistor) it does not occur.

## Pitfalls checked (brief section 6)

1. **Timing glitches:** none. Residual after removing harmonics at 16 bit 19.5 k–390 kS/s, 14 bit
   781 kS/s, 12 bit 10 MS/s: max/rms 4.3–5.6 (Gaussian ≈ 4.5), no steps.
2. **Captures in flight:** none (see above).
3. **Signal changes:** handled by the engine (restart at > 1 % frequency / > 10 % amplitude).
4. **Range-dependent front end:** yes, attenuator from 2 V up (table above).
5. **Non-harmonic spurs:** the largest non-harmonic bins sit at −75 … −83 dB re the fundamental:
   near-DC (bins 7–10, i.e. 25–220 Hz) at 1–10 kHz; a component 2.7 kHz below a 100 kHz carrier;
   at 20 kHz a tone at 4.92·f. They raise THD+N, not THD. No regular inter-harmonic spurs from
   uneven DDS steps were seen above about −100 dB, so no "even-step" frequency list was needed:
   any coherent frequency on the generator grid works.
6. **Clipping:** checked on codes per channel used, including the reference channel.
7. **Inversion:** the HS3 API has no channel-invert option; nothing to force off.
