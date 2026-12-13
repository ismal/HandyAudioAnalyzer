# diana: averaging harmonic distortion analyzer for the TiePie HS3

Measures THD, THD+N, the individual harmonics and the residual waveform, averaging the
harmonics as complex numbers aligned to the fundamental's phase, so noise falls as √N while
distortion stays (method from DiAna). Hardware facts: see `HARDWARE.md`.

## Files
- `engine.py` – pure numpy analysis: `analyse` (path B, windowed), `analyse_coherent` (path A),
  `Accumulator`, `analyse_pair` / `PairAccumulator` (two-channel reference mode with auto
  polarity or measured gains), `model_gains`, `tone_pair`, `margin`, `kmax`, `limit_db`.
- `scope.py` – `HS3Scope` (libtiepie) and `FakeScope` (simulated device with gain, delay,
  polarity, own harmonics and an optional first-order high-pass / low-pass); `choose_rate`
  (with `min_rate`), coherent frequency choice.
- `runner.py` – Qt-free measurement loop: auto range, device gain at the harmonics
  (`measure_gains`), drop-after-change, clip check, restarts, `export_csv`.
- `distortion_tab.py` – `DistortionTab(busy=None)` Qt widget; `python -m diana` runs it alone.
- `tests/` – `python -m pytest diana/tests -q -s` (48 tests; `test_tab_qt.py` runs the tab
  offscreen).

## Use
1. Generator on, frequency (e.g. `1k`), amplitude; keep "Lock to sample clock" on: the HS3's
   generator and sampling share one clock, so the nearest frequency with a whole number of
   periods per record is used and analysed exactly (path A); if none lies within one bin or
   0.5 % of the request, the requested frequency is used (path B).
2. Channel, range Auto (keeps the peak ≤ 60 % of full scale), harmonics K, captures (0 = until
   Stop), optional THD+N band (e.g. `20k`).
3. Reference mode: put the other channel on the device's **input** and the selected channel on
   its **output**. The generator's own distortion is then cancelled. The floor of this mode is
   the mismatch between the two inputs: about −80 dB THD on the HS3 (loop-back).
   With "Measure device gain at the harmonics" (default on) the generator is first stepped to
   f, 2f … Kf at a quarter of the amplitude, same rate and ranges, short records of ≥ 8
   periods (and ≥ 2 bins below Nyquist), 2–5 captures each until two agree (a record longer
   than 0.5 s, i.e. below ~16 Hz, counts alone when its two halves agree), and G(kf)/G(f) is used instead of a flat gain
   with a pure delay (a 20 Hz coupling high-pass at 250 Hz otherwise shows a false H2 near
   −90 dB). About 1.5 s at 1 kHz / K = 23, 6 s at 20 Hz, ≈ 40 s at 1 Hz (status line: time left);
   if H1 can't be measured the other steps are skipped.
   THD and the harmonics are then the device's own; THD+N and noise are the whole output's.
4. A harmonic counts as found only when it is significantly above the noise of the average:
   noise alone makes one of H2…HK look found in at most 1 update in 1000 (Bonferroni over
   the K−1 harmonics); others are drawn pale at their upper limit. With no harmonic found,
   THD is shown as an upper limit ("< −95 dB"). With a single capture the noise is unknown:
   THD is "unknown" and no harmonic is tested.
5. Auto rate: the slowest max/2^k rate that covers the K harmonics, but a record lasts at most
   2 s (1–2 s on the grid), or 10–20 periods below 5 Hz.

## Notes
- Ranges of 2 V and up use an attenuator: about 12 dB more noise. Use 0.4/0.8 V for small signals.
- The HS3 has no anti-alias filter in front of the A/D at the slow 16-bit rates other than its
  oversampling average; aliased non-harmonic content raises THD+N, not THD. A THD+N band removes
  what lies above it after sampling, not images aliased into the band.
- Deviations from the brief: frequency is polished with a Gauss-Newton step after the golden-section
  search; THD+N and noise use a window-weighted rms (same estimator as the band, no
  partial-period error); auto-polarity's 2× residual-ratio test also requires the larger residual
  to be significant (guards the pure-noise case).
