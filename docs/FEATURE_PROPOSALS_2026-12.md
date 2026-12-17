# H2A: proposed new features for valve-amp work, with the priority on feedback loops

I am writing this as the lead designer. I built it on the three reports and checked their claims against the repo (read-only). The repo was not changed and the HS3 was not touched.

I also ran an independent nodal model of a toy valve amp to check the key formulas. It has:
- a triode V1 with cathode feedback and a plate step network;
- an output transformer (OPT) resonance at 400 kHz;
- three low-frequency poles;
- about 20 dB of feedback.

The scripts are in `C:\Users\istea\AppData\Local\Temp\h2a_features\lead\`: `model2.py`, `run2.py`, `whatif.py`, `loadwhatif.py`, `check_methods.py`. Numbers marked "toy" below come from that model. They show that the methods work; they do not predict any real amplifier.

---

## 1. Ranked candidate features

Effort: S = small, M = medium, L = large.

| # | Feature | Value for valve-amp work | Effort | HS3 feasible |
|---|---|---|---|---|
| 1 | **Feedback-loop tab: loop gain T(f) and stability margins.** The global loop is opened at the feedback-resistor (Rfb) end and driven by the generator. It reports high- and low-frequency phase margin and gain margin, the sensitivity peak Ms, the amount of feedback, a polarity verdict, Nyquist and Nichols plots, a table across loads, and a live trim mode. | Very high. It is the only direct stability measurement, and it checks polarity safely after an OPT swap. | M for the core, L for everything | Yes |
| 2 | **Compensation and load what-if** (inside #1). From measured T it predicts the margins, the closed-loop Bode and the square wave for other values of the lead capacitor Cfb, Rfb or a step network. With T measured open and at 8 Ω, it also predicts them for **any load**: R∥C, a capacitor alone, a Zobel, or a speaker file. | High. Tune before soldering, and see the worst case across loads. | M | Yes (computed; needs #1) |
| 3 | **Output stage under drive** (extends Bias & balance). Each tube's cathode current against power: DC shift, AC balance, the second harmonic (H2) of the difference current, conduction angle and where class A ends, and a live trim for the AC balance. | High for repair: weak or mismatched tube, bias shift | M | Partly: needs a separate sense resistor per tube |
| 4 | Crackle hunter and warm-up logger | High for repair | M | Partly: about 12 ms dead time per block capture |
| 5 | B+ ripple map (transfer from each node to the output, rejection, share of the hum) plus B+ sag against power | Medium–high | M | Partly: needs a 1:10 or 1:100 high-voltage probe |
| 6 | Loop-gain wirings that keep the loop closed: series injection through a transformer, and divider-foot injection with no transformer | Medium: for DC-coupled loops, or where Rfb cannot be lifted | M (after #1) | Partly: external transformer, or the network values |
| 7 | Grid blocking seen at the output-tube grid during the existing burst (extends Overload recovery) | Medium | S | Yes (1:10 probe, DC coupled) |
| 8 | OPT model: primary inductance at low flux, leakage inductance, winding capacitance (extends the unpowered OPT test; feeds #2) | Medium | M | Partly: 12 V pk gives only a low flux |
| 9 | Dynamic headroom / IHF burst power (reuses `step_analysis.burst_buffer`) | Medium (rectifier and supply changes) | S | Yes |
| 10 | Microphonics tap test (triggered capture plus spectrogram) | Medium (preamps) | S | Yes |

---

## 2. Top 3 designs

### 2.1 Feedback-loop tab: loop gain and margins (`loop_gain.py` + `loop_tab.py`)

**Choice of default wiring: open the loop at the Rfb end and drive it.** The two reports disagreed here: the valve-amp report preferred opening the loop, the feedback report preferred series injection through a transformer. I chose opening the loop because:
- It needs no extra hardware and no network values.
- It works from DC to 2 MHz, so it covers the low-frequency margins and motorboating that a transformer's low end misses.
- It is the only wiring in which a reversed-polarity loop cannot oscillate.
- In the toy it matched the true return ratio within 0.015 dB / 0.04° up to 500 kHz at 8 Ω. With no load and 220 pF of Cfb the error stayed within 0.06 dB / 1° below 1 MHz.

It is valid for any OPT-coupled amplifier: the secondary sits at 0 V DC, so the operating point does not change. It must be refused for DC-coupled global loops (OTL designs, DC servos). Item 6 covers those.

**What the user does** (power off and capacitors discharged before rewiring):
1. Lift the secondary end of Rfb (with Cfb) and call that end X.
2. Fit R_keep, 47 Ω from X to ground. It holds X at ground when the generator is off or unplugged. That is the defined "loop open, Rfb end grounded" state: same DC, same loading on the cathode.
3. Connect the generator to X, with its shell on the amplifier ground.
4. Connect CH1 to X and CH2 to the secondary tap Rfb came from. Both 1:1 and DC coupled.
5. Keep the dummy load connected. Short the input, or terminate it with its normal source impedance.

```
 V1 cathode ──┬──[Rfb ∥ Cfb]──┬── X ◄── HS3 GEN (offset 0 V)
             [Rk]        [R_keep 47 Ω]   └──► CH1  Vx
              │               │
             gnd             gnd
 OPT secondary tap (Rfb removed) ──┬──────────► CH2  Vy
                       [dummy 8 Ω (∥ C under test) or open]
 OPT common ───────────────────────┴── gnd = HS3 ground (USB/PC earth)
 Amplifier input: shorted, or the normal source impedance
```

**Stimulus**
- Stepped sine in transfer mode, levelled at each point so the output stays constant:
  Vx(f) = clamp(Vy_target / |T_prev(f)|, 2 mV pk, Vx_max)
  - Vy_target defaults to 0.3 V rms (11 mW into 8 Ω).
  - Vx_max defaults to 1 V pk and never exceeds the generator limit.
- Order:
  1. Idle check with the generator at 0 V.
  2. 1 kHz at 5 mV pk.
  3. Sweep up to 2 MHz.
  4. Sweep down to 1 Hz.
- Grid: 12 points per decade, plus three bisection points in log f at each crossing found.
- Below 20 Hz, settle for at least 10 periods. The coupling capacitors and OPT have long time constants.
- Resolution per band, as the Gain test does it: 16 bit below about 60 kHz, 14 bit up to about 1 MHz, 12 bit above.

**Maths** (closed loop = A/(1+T); for negative feedback T is real and positive at mid-band)
- T = −Vy/Vx = −H, with H = CH2/CH1 from `measure_point`. Unwrap ∠T from 1 kHz.
- **Polarity:** if |T(1 kHz)| > 1 and |∠T(1 kHz)| > 90°, the feedback is positive. Swap the secondary (or OPT primary) leads before closing the loop.
- **Feedback amount:** 20·log|1+T(1 kHz)|.
- **High-frequency side:**
  - fc_HF is where |T| = 1; PM_HF = 180° + ∠T(fc_HF).
  - f180_HF is where ∠T = −180°; GM_HF = −20·log|T(f180_HF)|.
- **Low-frequency side:**
  - PM_LF = 180° − ∠T(fc_LF).
  - GM_LF is read where ∠T = +180°.
- **Peaks:**
  - Ms = max 1/|1+T|, which is 1 over the shortest distance to −1.
  - Mt = max |T/(1+T)|.
- **Conditional stability:** a ±180° crossing while |T| > 1. Flag it, and count the encirclements of −1 by 1+T. Venable notes that step tests cannot reveal conditional stability.
- **Coverage:** warn if |T| > −10 dB at the lowest or highest swept frequency. The margin there is then outside the sweep.

**Display**
- Bode of T: |T| with |1+T| and |S| = 1/|1+T|, and ∠T with ±180° lines. Markers at fc and f180 on both sides, with PM and GM arrows.
- Nyquist plot with a compressed radius ρ = log₂(1+|T|), which keeps the unit circle and the −1 point. Show the −1 point and a circle of radius 1/Ms around it.
- Nichols view (∠T against |T| in dB) with the critical points (±180°, 0 dB) and contours at 0, +1, +3 and +6 dB.
- Result box:
  - feedback amount and polarity;
  - fc_HF and PM_HF; f180_HF and GM_HF;
  - fc_LF and PM_LF; GM_LF;
  - Ms and its frequency.
- Verdict colours: good for PM ≥ 45° with GM ≥ 10 dB; marginal for PM 30–45° or GM 6–10 dB; poor otherwise. Basis: TI says "usually 45° to 60°"; Venable says 30° PM gives about 5 dB GM and 10 dB GM needs about 60°.
- **Load table:** one stored run per load (8 Ω; 8 Ω ∥ 0.1/0.22/0.47/1/2.2 µF; open; capacitor alone), in `bode_refs` slots. Columns: fc, PM, GM, Ms on each side. The worst case is highlighted.
- **Live trim:** 12 points from fc/3 to 3·f180, repeated. Large PM, GM and Ms digits, with the change against a reference. Meant for a trimmer across Rfb, which sits at low voltage.

**Safety limits and checks**
- Start checklist: the wiring was changed with the power off, R_keep is fitted, the dummy load is connected (or "open" is declared, small signal only), and the input is shorted.
- Generator offset is forced to 0 V.
- Vy must stay within ±3 dB of the target. A capture above 2× the target, or a clipped one, cuts the drive with `crosstalk_tab.relevel_amplitude` and measures again. Three failures, or Vy above 2 V rms, stop the run.
- Idle check with the loop open, using `step_analysis.oscillation` on CH2. It stops if the amplifier oscillates on its own (an unstable local loop).
- The generator stays on at 0 V between points and ends with `hs3_common.ramp_down`. The relay step (up to 1.6 V pk-pk, MANUAL §5) lands on R_keep. I have not measured how big the residual step is: dummy load only.
- After the test, reconnect Rfb (swapped if the polarity verdict was "positive"). Then confirm with Square and the Oscillation check.

**Building blocks reused**
- `bode_hs3`: `measure_point` (transfer mode, autorange, `hum_terms`, clip and dead-CH1 flags), `unwrap_deg`, `gain_db`, `clear_rate`.
- `tiepie_gui`: `freq_grid`, `FreqAxis`, and the stop/restart pattern of `SweepWorker`.
- `crosstalk_tab.relevel_amplitude`.
- `bode_balance`: `_crossing`, `interp_logf`, `wrap_deg`.
- `bode_cal.Calibration`: a transfer-mode loop-back calibration with both leads on the generator. It removes the 0.09 dB / 0.3° CH1/CH2 step near 12 kHz.
- `bode_refs`: `RefPanel`, `save_bode_csv` and `load_bode_csv`, which can also overlay an LTspice T exported with Wiedmann's probe.
- `step_analysis.oscillation`.
- `plot_cursors.FreqXCursor`.
- `hs3_common`: `ramp_down`, `generator_off`.
- AmpTab: `gen_limit_vpk`, `load_ohm`.
- `settings_store`, DeviceGuard, `MainWindow._measuring_tabs` and `stop_all`.

**Accuracy limits on the HS3**
- **Phase and gain:** transfer-mode loop-back is flat within 0.12 dB / 0.4° from 10 Hz to 2 MHz without calibration (MANUAL §8). So PM is good to about ±0.5° and GM to about ±0.15 dB, plus noise.
- **Noise:** with levelling, both channels stay at 5 mV or more. The feedback report estimates about 4 µV after the sine fit, so noise is negligible (an estimate).
- **Systematic error of the method:** Rfb no longer loads the secondary, so T reads high by a factor (1 + Zs/Zin), where:
  - Zs is the open-loop source impedance at the secondary, in parallel with the load;
  - Zin = Zfb + Zk.

  That is under 0.1 dB below 1 MHz in the toy. It can be corrected with Zs from §2.2.
- **Below 10 Hz:** not characterised in the manual. AC coupling (−3 dB at 1.5 Hz) must be off.
- **Below 1 Hz:** the low-frequency crossover can fall below 1 Hz (0.4–0.5 Hz in the toy; 1.96 Hz in the feedback report's toy), and H2A stops at 1 Hz. The datasheet calls the generator a DC-coupled direct-digital-synthesis (DDS) source, "DC to 2 MHz", but libtiepie's lowest sine frequency is **unverified**.
- **Small signal only:** valve gm and OPT inductance change with level, so repeat at a second level, for example 3 V rms.
- **Hum:** with the loop open, the output hum is 20–30 dB higher. The existing hum terms and the 8 captures near mains lines handle it.
- **Sweep time (estimate):** 3–5 min for 1 Hz–2 MHz, about 2–3 s per live-trim pass.

**Testing in simulation**
- `loop_gain.py` tests:
  - analytic loops with known margins (PM within 0.1°, GM within 0.05 dB);
  - polarity detection (T → −T);
  - a conditionally stable case;
  - coverage warnings;
  - random stable loops checked against the Mt and Ms bounds;
  - bisection refinement finding fc within 0.5 %.
- `SimLoop(bode_hs3.Simulated)`:
  - Its `transfer_h(f)` returns −T from a nodal triode model (step network, OPT resonance through a load-dependent Thevenin source, three low-frequency poles), as in `model2.py`.
  - It clips CH2 above a set maximum and scales the hum by the open-loop gain.
- Worker tests:
  - Vy stays within the band and never exceeds the cap;
  - the generator ends at 0 V;
  - Stop works.

### 2.2 Compensation and load what-if (in the Feedback-loop tab)

**Inputs**
- The T measured in #1. For load predictions: at least T_open and T_8Ω.
- Rk (as a full impedance Zk, including any bypassed part), Rfb and the present Cfb.
- Optionally:
  - the step-network node resistance R (≈ R_L∥r_p∥R_g, typed in or fitted from one trial with a known network);
  - the square-wave period stored by the Square tab (`chans[ch]["y"]`) and a Bode sweep.

**Maths**
- Feedback network:
  - β(f) = Zk/(Zk + Zfb), with Zfb = Rfb/(1 + jωRfb·Cfb).
  - T′ = T·β′/β.
- Lead capacitor:
  - maximum lead arcsin((1−β₀)/(1+β₀)) at √(fz·fp), with fz = 1/(2πRfb·Cfb) and fp = fz/β₀;
  - this is 66° for 4.7 kΩ / 220 Ω;
  - starting value Cfb = 1/(2πRfb·fc_HF) (Valve Wizard, from a search excerpt only).
- Step network: N(f) = (1 + jωRs·Cs)/(1 + jω(R+Rs)·Cs), and T′ = T·N′/N.
- **Load:**
  - Zs(f) = 8 Ω·(T_open/T_8 − 1), then T(Z_L) = T_open·Z_L/(Z_L + Zs).
  - Z_L can be R∥C, a capacitor alone, plus a Zobel Rz + 1/(jωCz), or a speaker curve from `impedance_tab.load_speaker`.
  - By-product (Blackman): the closed-loop output impedance is Zs/(1+T_open), which can be checked against the Zout tab.
- Combined: T′ = T_open · [Z_L′/(Z_L′+Zs)] · (β′/β) · (N′/N).
- Closed loop: A_cl′ = A_cl·(1+T)/(1+T′), applied to the measured Bode.
- **Square wave:** take the FFT of the measured folded period. Multiply harmonic k by (1+T(kf₀))/(1+T′(kf₀)), then inverse FFT and run `step_analysis.square_metrics`. The ratio tends to 1 where |T| ≪ 1, so cutting the data off at 2 MHz does no harm.
  - With no measured square wave, use `step_analysis.periodic_square` with h = (β₀/β′)·T′/(1+T′), labelled "loop only".
- **Search:** Cfb over E12 values from 0 to 1 nF and step-network grids. For each candidate, compute the worst case across the load set of PM, GM and Ms. Plot them against Cfb and propose the value with the lowest worst-case Ms, keeping PM ≥ 45° at the nominal load.

**Display**
- T against T′ overlay; a table of candidates against loads with the worst case marked.
- Predicted closed-loop Bode and square wave, overlaid on the measured ones.
- A warning when a change raises the high-frequency |T| near the OPT resonance (GM drops).

**Checks in the toy**
- Load prediction from open plus 8 Ω was exact to numerical precision for 8 Ω ∥ 0.1–2.2 µF, a capacitor alone, and a Zobel.
- Cfb prediction:
  - T′ error at most 0.04 dB / 1.6° at 200 kHz, and 0.5 dB / 6° at 1 MHz, for Cfb up to 470 pF;
  - predicted PM within 0.1–2.4° and GM within 0.1–0.4 dB, on the pessimistic side.
  - The error comes from the assumption that the forward gain stays fixed: Cfb lowers the cathode-node impedance Zk∥Zfb a little.
- Closed-loop prediction error at most 0.04 dB / 0.5° up to 200 kHz.
- The same model shows why GM and Ms must be displayed: with a step network, adding 220 pF across Rfb **lowered** PM_HF from 118° to 41° and GM from 6.4 to 3.9 dB, and 470 pF made the loop unstable. The feedback report's toy shows the same trend.

**Safety:** it only computes. It is labelled "verify by measurement (#1) after soldering". Capacitor-only and open loads are predicted rather than driven closed-loop.

**Reuse**
- `loop_gain.py`; `bode_balance.interp_logf`; `balance_tab.interp_complex` (complex interpolation on a log grid).
- `step_analysis`: `square_metrics`, `periodic_square`.
- Step tab results; `impedance_tab`: `load_speaker`, `speaker_at`; `bode_refs`.

**Limits**
- Small signal and linear only.
- Both load runs must use the same tap and level, and the feedback must come from the load node. A 16 Ω feedback tap with the load on the 8 Ω tap is a two-port, so the prediction does not hold.
- A Zobel on the **primary**, or any change inside the forward path, must be measured, not predicted.

**Tests**
- Nodal-model truth compared with predictions for Cfb, step-network and load changes, as in `whatif.py` and `loadwhatif.py`.
- Square-wave prediction by the ratio method compared with direct `periodic_square` on the true closed loop.
- Fitting R for the step network from synthetic data.

### 2.3 Output stage under drive (new mode in Bias & balance)

**Wiring** (as Bias mode). Fixed bias, or an unbypassed per-tube sense resistor.

```
 B+ ─ OPT primary CT ─┬─ plate A ─ tube A ─ cathode A ─┬─► CH1   (R_sA 1–10 Ω to gnd)
                      └─ plate B ─ tube B ─ cathode B ─┬─► CH2   (R_sB 1–10 Ω to gnd)
 HS3 GEN ─► amplifier input        dummy load on the secondary        DC coupled, 1:1
```

**Stimulus**
- Sine at 1 kHz; 40 Hz and 10 kHz as options. At low frequency the OPT primary inductance makes the load reactive.
- Log power steps from 0.1 W up to the maximum power setting or clipping.
- Drive = √(2PR)/gain, using the AmpTab gain.
- Optional gain pass: CH1 on the output at the same steps, to catch compression near clipping. Generator and sampling share a clock, so the passes stay coherent.

**Measurement**
- 16 bit, coherent rate (`diana.scope.choose_rate` / `imd_analysis.plan`), 65–131 k points.
- Cycles folded with `xy_analysis.fold`.
- Currents: i_A = v_A/R_sA and i_B = v_B/R_sB (measured resistor values).

**Maths per step**
- Mean currents Ī_A and Ī_B, and their shift from idle.
- DC difference Ī_A − Ī_B, which is the DC flux imbalance in the OPT.
- Fundamental phasors from `bode_hs3.sine_fit`:
  - AC balance |I_B1|/|I_A1| − 1;
  - phase error 180° − |∠(I_B1/I_A1)|.
- Difference current i_d = i_A − i_B: its H2 and H3. Cocking argues the balance trim should go for minimum H2 under drive, not for equal idle currents.
- Conduction angle: 360°·(1 − the fraction of the period with i < i_cut), with i_cut = 2 % of idle or 0.5 mA. "Class A up to P W" is interpolated at the first step below 360°.
- Peak current per tube.
- Cross-check of power: P ≈ ((n/2)·I_d1,rms)²·R_L, with n = Np/Ns from the unpowered-OPT mode. It reads high by the screen current.

**Display**
- One period of both currents per step, with the idle lines.
- Plots against power: mean currents, imbalance %, phase error, H2(i_d), conduction angle.
- A verdict, for example "tube B gives 18 % less AC current at 10 W: weak or mismatched".
- A live mode: one step repeated, with large H2(i_d) and DC-imbalance readouts while the AC-balance pot is trimmed.

**Safety and checks**
- The probes go only on sense resistors. At idle the tab checks that each channel reads a plausible cathode voltage (≤ 1–2 V); far more means the probe is on the wrong node, and it stops.
- Power limit from AmpTab. Dummy load only.
- With a shared or bypassed cathode resistor it refuses, or shows only the DC shift: the AC goes through the bypass capacitor.
- **Optional dynamic load line** (CH1 = plate through a 1:100 probe, CH2 = cathode current):
  - needs a probe rated at least 1.5–2 kV, because the plate swings to about 2× B+;
  - needs the probe factor set to 100 and an explicit confirmation;
  - flagged as advanced.

**Reuse**
- `balance_tab`: `BiasWorker`, `bias_reading`, Zero offsets, probe factors, the OPT turns ratio.
- `power_tab`: step and stop logic (`PowerSweepWorker`, `gain_slope`).
- `xy_analysis`: `fold`, `fundamental`, `align_to`.
- `bode_hs3.sine_fit`; `thd_analysis` (harmonics); AmpTab gain, load and power.

**Accuracy**
- 16 bit is ample.
- CH1/CH2 front-end mismatch of 0.09 dB / 0.3° gives about 1 % / 0.3° of balance error. It can be cancelled with a swapped-probe second pass or a loop-back calibration.
- Sense-resistor tolerance goes 1:1 into the balance figure.
- The current includes the screen current.
- Power from the gain is optimistic near clipping unless the gain pass is used.

**Tests:** `SimPushPull`, a two-tube model with a 3/2-power law and fixed bias.
- Gm mismatch of 10 % with equal idle currents must show as dynamic imbalance.
- Known conduction angle and class-A limit.
- Known bias shift.
- Fold and fundamental on coherent records.

---

## 3. Quick wins that reuse existing data

1. **Bode tab: guaranteed lower bounds on the margins.**
   - Mt = the closed-loop peak divided by the 1 kHz value, with the peak interpolated parabolically in dB against log f. Today the peak is just the highest sweep point.
   - Then PM ≥ 2·arcsin(1/(2Mt)) and GM ≥ 20·log(1 + 1/Mt). Normalising by the mid-band value only makes the bound more conservative.
   - Valid only if there is no lead capacitor, or Rfb/Rk/Cfb are entered so the response can be divided by 1/β(jω), and if no input filter outside the loop hides the peak. Put CH1 at V1's grid.
   - Toy: a 2.31 dB peak gives PM ≥ 45° and GM ≥ 4.9 dB; the true values are 118° and 6.4 dB.
   - Effort S.
2. **Bode reference arithmetic: Ref A / Ref B.**
   - 1+T = H_ol/H_cl. Make the open-loop sweep with the Rfb end grounded and the amplitude lowered by the feedback factor.
   - Feed the result to `loop_gain.py`.
   - Good near the crossover; poor where |T| ≪ 1. Toy: 0.25 dB error at |T| = −27 dB, 13 dB at −55 dB.
   - It is the same ratio for Zout open/closed in the Zout tab.
   - Effort S–M.
3. **Square tab: relabel ζ.**
   - Show "least-damped closed-loop pole: ζ, Q = 1/(2ζ), decay τ = 1/(2π·f_ring·ζ)" — read as how close the amp is to oscillating.
   - The ringing frequency is close to the high-frequency crossover only for a dominant second-order loop.
   - **Do not show a PM derived from ζ** (the valve-amp report's "PM ≈ 100ζ"). In the feedback report's toy, 220 pF of Cfb gave a decay ζ of 0.17 with a true PM of 67.9°.
   - Effort S.
4. **Motorboating check in Square & stability.**
   - Idle, DC coupled, 16 bit at 6.1 kSa/s (195.3 k/32), 131 072 points = 21.5 s.
   - Report the largest non-mains line between 0.2 and 20 Hz, and any pumping of the envelope, with thresholds like the Oscillation check.
   - Reuses `oscillation` (or a small low-frequency variant) and `hum_terms`.
   - Effort S.
5. **FFT tab: large H2 readout with min-hold**, for trimming the AC balance to minimum H2. Effort S.

---

## 4. Corrections and uncertain points

- **HS3 accuracy for loop gain.** The feedback report quoted the *stereo-mode calibrated* figures (±1–3° at 0.5–1 MHz, −2.6° at 2 MHz). Those are limited by jitter on the generator trigger. Loop gain uses **transfer mode**, where MANUAL §8 gives 0.12 dB / 0.4° from 10 Hz to 2 MHz without calibration. Below 10 Hz is not specified.
- **B-WIT 100 injection transformer.** The fetched product page confirms 1 Hz–10 MHz usable, −3 dB at 7 Hz–5 MHz typical, 1:1, 600 V CAT II, and 120 pF primary-to-secondary (the report said 110 pF). It does **not** list the "4 V rms maximum input" — check the datasheet before setting a cap.
- **Below 1 Hz:** the generator is DDS and DC-coupled ("DC to 2 MHz"), but its lowest frequency in libtiepie is unverified.
- **R_keep:** that it suppresses the relay step is my expectation; it has not been measured.
- **Divider-foot method** (item 6): T = X/(1−X) with X = −H·Zk/Zfb. My separate nodal model confirmed it: PM within 0.3–1.8°, GM within about 0.1 dB. It depends on knowing Zk, including the electrolytic bypass, which makes the low-frequency side uncertain.
- **Margin targets:** TI's "45° to 60°" and Venable's guidance were checked in the PDF text. Ms ≤ 2 (6 dB) is a control rule of thumb that I did not check here. Treat "a worst case of 20–30° across loads" as a suggestion only.
- **Sources only seen as excerpts:** the Valve Wizard PDFs returned 404 again today, and the diyAudio material is anecdotal. All toy-model numbers only illustrate the methods.

---

## 5. Sources

- **Repo:** `C:\Users\istea\ClaudeCode\HandyAudioAnalyzer\docs\MANUAL.md` §5 (relay step), §8 Accuracy and §11 (Bias / Push-pull); `diana\HARDWARE.md`; `bode_hs3.py`, `step_analysis.py`, `crosstalk_tab.py`, `balance_tab.py`.
- **TI SLUP386**, Considerations for Measuring Loop Gain: https://e2e.ti.com/cfs-file/__key/communityserver-discussions-components-files/196/slup386.pdf
- **Venable TP-02**, margin targets and conditional stability: https://www.mikrocontroller.net/attachment/297587/tp-02_Specify_gain_and_phase_margins_on_all_your_loops.pdf ; TP-01: https://www.mikrocontroller.net/attachment/297557/basics_smps_venable_testing_power_sources_for_stability_tp-01.pdf
- **OMICRON:**
  - Loop Gain note (Middlebrook conditions): https://iwatsu.co.jp/wp-content/uploads/2024/05/Bode_Info_LoopGain_V1_1.pdf
  - Noise note: https://www.omicron-lab.com/fileadmin/assets/Bode_100/InformationNotes/Bode_Info_LoopGainNoise_V1_1.pdf
  - Non-invasive stability (NISM): https://www.omicron-lab.com/fileadmin/assets/Bode_100/ApplicationNotes/Noninvasive_Stability/App_Note_Traditional_NoninvasiveStability_V3.0.pdf
  - B-WIT 100 injection transformer: https://www.omicron-lab.com/bode-100/accessories/injection-transformer.html
- **Middlebrook 1975:** https://doi.org/10.1080/00207217508920421
- **Tian et al. 2001:** https://kenkundert.com/docs/cd2001-01.pdf ; **Wiedmann LTspice loop-gain probe:** https://sites.google.com/site/frankwiedmann/loopgain
- **Blackman's theorem:** https://en.wikipedia.org/wiki/Blackman%27s_theorem
- **PM against ζ:** https://pressbooks.library.torontomu.ca/controlsystems/chapter/12-2-model-from-open-loop-frequency-response/ ; **Ms bounds:** https://www.control.lth.se/fileadmin/control/Education/EngineeringProgram/FRTF05_China/L5_updated_20181121.pdf
- **Valve Wizard, Stabilising Amplifiers** (excerpts only): https://valvewizard.co.uk/StabilisingAmplifiersPart1.pdf , https://valvewizard.co.uk/StabilisingAmplifiersPart2.pdf
- **Williamson amplifier:** https://en.wikipedia.org/wiki/Williamson_amplifier ; **Motorboating:** https://en.wikipedia.org/wiki/Motorboating_(electronics)
- **Cocking 1947, push-pull balance:** https://r-type.org/articles/art-297.htm ; **Hagerman VacuTrace:** https://manuals.online/hagerman-audio-labs/gps/vacutrace/user-manual/1hmel
- **TiePie HS3:** https://download.tiepie.com/Documents/Datasheets/Datasheet-HS3.pdf , https://www.tiepie.com/en/usb-oscilloscope/handyscope-hs3
- **For items 4–10:**
  - Aiken, blocking: https://aikenamps.com/index.php/what-is-blocking-distortion
  - Aiken, sag: https://aikenamps.com/index.php/what-is-sag
  - Mitchell, dynamic headroom (AES): https://www.aes.org/e-lib/browse.cfm?elib=4898
  - Mullard microphonics: https://dalmura.com.au/static/Microphonics%20in%20valves.pdf
  - diyAudio, B+ ripple: https://www.diyaudio.com/community/threads/how-do-you-measure-ripple-on-the-b.65347
