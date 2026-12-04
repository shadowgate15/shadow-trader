"""The words a Ledger record's ``outcome`` and ``reason`` and a run's stop
reason take, defined once."""

import enum

# A record's outcome: the baseline's, ``kept``, ``rejected`` (only
# below_threshold) or ``failed`` (every other reason code).
BASELINE, KEPT, REJECTED, FAILED = "baseline", "kept", "rejected", "failed"
# The outcomes whose code is the Incumbent's.
INCUMBENT = (BASELINE, KEPT)
# The outcomes that count towards the consecutive-rejection stop.
REJECTIONS = (REJECTED, FAILED)

# Reason codes. The checks after implement are named by theirs: TESTS, RUFF, TY.
BELOW_THRESHOLD = "below_threshold"
TESTS, RUFF, TY = "tests", "ruff", "ty"
FROZEN_SNAPSHOT = "frozen_snapshot"
TRAIN_ERROR = "train_error"
TIMEOUT = "timeout"
SESSION_ERROR = "session_error"
NO_FURTHER_CHANGE = "no_further_change"


class StopReason(enum.StrEnum):
    """Why a run stopped. Anything but ``SUCCESS`` reads "not achievable under
    current scope"."""

    SUCCESS = "success"  # the Incumbent is Profitable and Safe
    REJECTIONS = "consecutive_rejections"  # limits.max_rejections in a row
    ITERATION_CAP = "iteration_cap"  # limits.max_iterations iterations run
    NO_FURTHER_CHANGE = NO_FURTHER_CHANGE  # diagnose proposed nothing


# What every stop but success means.
NOT_ACHIEVABLE = "not achievable under current scope"


def verdict(stop: str) -> str:
    """A stop reason's value, with what it means unless it is success."""
    return stop if stop == StopReason.SUCCESS else f"{stop}; {NOT_ACHIEVABLE}"
