"""Shared evidence thresholds for the scheduler, review API and terminal."""

# Each row belongs to one group. All later groups require blind responses.
FIT_ROWS = 24
CALIBRATION_ROWS = 12
TEST_ROWS = 24
MIN_REVIEWS = FIT_ROWS + CALIBRATION_ROWS + TEST_ROWS
TRIAL_ROWS = 24
MIN_TASKS = 6
MIN_PER_CLASS = 6
MIN_CHANGES = 12
SAMPLE_RATE = 0.10
