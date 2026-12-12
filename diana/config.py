"""All hardware and analysis constants in one place (see HARDWARE.md for the evidence)."""

# --- Handyscope HS3-10 (serial 20828), measured / read from the device ---
RANGES_V = [0.2, 0.4, 0.8, 2.0, 4.0, 8.0, 20.0, 40.0, 80.0]   # full-scale, +- volts
RESOLUTIONS = [12, 14, 16]                                      # bits (14/16 = enhanced)
# max sample rate per resolution is read from the device (scp.sample_rate_max)
# after setting the resolution; these are the values seen on the HS3-10:
SAMPLE_RATE_MAX = {12: 10e6, 14: 6.25e6, 16: 390625.0}   # measured (datasheet: 3.125 M / 195 k)
RECORD_LENGTHS = [4096, 8192, 16384, 32768, 65536]
DEFAULT_RECORD_LENGTH = 16384

GEN_FREQ_MAX = 2e6
GEN_AMPLITUDE_MAX = 12.0

# A capture counts as clipped when any raw code is within this many codes of
# the converter's limits (checked on raw codes, before conversion to volts).
CLIP_MARGIN_CODES = 1   # unused for the HS3: scope.clip_limits() gives one native 12-bit step

# After a hardware settings change, drop this many captures (brief 6.2).
DROP_AFTER_CHANGE = 1   # HS3: the 1st capture after a change is already right (measured); 1 for safety

# --- analysis ---
DEFAULT_HARMONICS = 23
FOLD_BINS = 256
MIN_PERIODS = 4.0          # refuse below
WARN_PERIODS = 10.0        # hint below
MIN_FUND_LSB = 4.0         # refuse a fundamental smaller than this many A/D steps (peak)
RESTART_FREQ_REL = 0.01    # restart average if frequency moves > 1 %
RESTART_AMPL_REL = 0.10    # ... or fundamental amplitude > 10 %
FLOOR_DB = -200.0          # what a ratio of 0 is shown as
