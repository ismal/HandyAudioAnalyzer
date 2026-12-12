# diana: averaging harmonic distortion analyzer for the TiePie HS3

Measures THD, THD+N, the individual harmonics and the residual waveform, averaging the
harmonics as complex numbers aligned to the fundamental's phase, so noise falls as √N while
distortion stays (method from DiAna). Hardware facts: see `HARDWARE.md`.

## Files
- `engine.py` – pure numpy analysis: `analyse` (path B, windowed), `analyse_coherent` (path A),
  `Accumulator`, `analyse_pair` / `PairAccumulator` (two-channel reference mode with auto
  polarity), `margin`, `kmax`, `limit_db`.
- `scope.py` – `HS3Scope` (libtiepie) and `FakeScope`; `choose_rate`, coherent frequency choice.
- `runner.py` – Qt-free measurement loop: auto range, drop-after-change, clip check, restarts,
  `export_csv`.
- `distortion_tab.py` – `DistortionTab(busy=None)` Qt widget; `python -m diana` runs it alone.
- `tests/` – `python -m pytest diana/tests -q -s` (22 tests).

## Use
1. Generator on, frequency (e.g. `1k`), amplitude; keep "Lock to sample clock" on: the HS3's
   generator and sampling share one clock, so the nearest frequency with a whole number of
   periods per record is used and analysed exactly (path A).
2. Channel, range Auto (keeps the peak ≤ 60 % of full scale), harmonics K, captures (0 = until
   Stop), optional THD+N band (e.g. `20k`).
3. Reference mode: put the other channel on the device's **input** and the selected channel on
   its **output**. The generator's own distortion is then cancelled. The floor of this mode is
   the mismatch between the two inputs: about −80 dB THD on the HS3 (loop-back).
4. A harmonic counts as found only when it is significantly above the noise of the average
   (noise alone passes once in 1000); others are drawn pale at their upper limit. With no
   harmonic found, THD is shown as an upper limit ("< −95 dB").

## Notes
- Ranges of 2 V and up use an attenuator: about 12 dB more noise. Use 0.4/0.8 V for small signals.
- The HS3 has no anti-alias filter in front of the A/D at the slow 16-bit rates other than its
  oversampling average; aliased non-harmonic content raises THD+N, not THD. A THD+N band removes
  what lies above it after sampling, not images aliased into the band.
- Deviations from the brief: frequency is polished with a Gauss-Newton step after the golden-section
  search; THD+N and noise use a window-weighted rms (same estimator as the band, no
  partial-period error); auto-polarity's 2× residual-ratio test also requires the larger residual
  to be significant (guards the pure-noise case).
