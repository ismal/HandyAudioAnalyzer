"""All hardware and analysis constants in one place (see HARDWARE.md for the evidence)."""

# --- Handyscope HS3-10, measured / read from the device ---
RANGES_V = [0.2, 0.4, 0.8, 2.0, 4.0, 8.0, 20.0, 40.0, 80.0]   # full-scale, +- volts
RESOLUTIONS = [12, 14, 16]                                      # bits (14/16 = enhanced)
# max sample rate per resolution: what the HS3-10 really sets (read back, = datasheet). The
# driver's scp.sample_rate_max reports twice this at 14 and 16 bit, so the real driver reads
# back instead (scope.HS3Scope.fs_max); the simulator uses these values.
SAMPLE_RATE_MAX = {12: 10e6, 14: 3.125e6, 16: 195312.5}
RECORD_LENGTHS = [4096, 8192, 16384, 32768, 65536]
DEFAULT_RECORD_LENGTH = 16384

GEN_FREQ_MAX = 2e6
GEN_AMPLITUDE_MAX = 12.0

# A capture counts as clipped when any raw code is within this many codes of
# the converter's limits (checked on raw codes, before conversion to volts).
CLIP_MARGIN_CODES = 1   # unused for the HS3: scope.clip_limits() gives one native 12-bit step

# After a hardware settings change, drop this many captures (brief 6.2).
DROP_AFTER_CHANGE = 1   # HS3: the 1st capture after a change is already right (measured); 1 for safety

# A capture not ready this long after its record time is given up with an error (the HS3
# aborted the block or stopped responding) instead of waiting until Stop.
FETCH_TIMEOUT_S = 5.0

# --- analysis ---
DEFAULT_HARMONICS = 23
FOLD_BINS = 256
MIN_PERIODS = 4.0          # refuse below
WARN_PERIODS = 10.0        # hint below
MIN_FUND_LSB = 4.0         # refuse a fundamental smaller than this many A/D steps (peak)
RESTART_FREQ_REL = 0.01    # restart average if frequency moves > 1 %
RESTART_AMPL_REL = 0.10    # ... or fundamental amplitude > 10 %
FLOOR_DB = -200.0          # what a ratio of 0 is shown as
FOUND_P = 0.001            # chance that noise alone makes one update report a false harmonic;
                           # shared by all harmonics tested (Bonferroni, review B14)

# --- automatic sample rate (review B12) ---
RECORD_MAX_S = 2.0         # the auto rate keeps a record at most this long (1-2 s on the 2^k grid)
AUTO_MIN_PERIODS = 10.0    # ... but with at least this many periods (below ~5 Hz the record
                           # is longer: 10-20 periods)

# --- reference mode: device gain at the harmonics (review B10) ---
GAIN_STEP_LEVEL = 0.25     # generator amplitude for the stepped tones, re the test amplitude
                           # (a linear measurement; keeps HF power in Zobel networks low)
GAIN_STEP_PERIODS = 8      # periods of the stepped tone per record (record is a power of 2)
GAIN_STEP_MIN_N = 1024     # shortest record for a step
GAIN_STEP_CAPTURES = 2     # captures per step (at least; averaged)
GAIN_STEP_MAX_CAPTURES = 5  # take more while consecutive captures still disagree (settling)
GAIN_STEP_TOL = 1e-3       # relative agreement of two consecutive captures
GAIN_STEP_LONG_S = 0.5     # a step record longer than this (only below ~16 Hz) counts on its own
                           # when its two halves agree within GAIN_STEP_TOL

# --- coherent generator frequency (path A) ---
COHERENT_MAX_REL = 0.005   # farthest a coherent frequency may be from the request (or one bin)
COHERENT_RATE_STEPS = 2    # no coherent frequency at the rate: try up to 2^this × the rate

# --- auto range ---
AUTORANGE_START_V = 8.0    # HS3 range (V at the HS3 input) the auto range starts on
AUTORANGE_SHORT_S = 1.0    # records longer than this: auto range on a short record ...
AUTORANGE_PERIODS = 2.5    # ... of at least this many periods (the peak is all it needs)
