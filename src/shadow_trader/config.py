"""Every value a run depends on, pinned explicitly in one flat module.

No CLI flag overrides any configuration value. Flags name a run (its seed and
where it writes), never how the Agent is trained.
The 1e4 observation scaling is a stated constant elsewhere, not a key here.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

# Root for everything written to disk: raw/ (vendor files verbatim), later
# derived datasets, models and metrics.
DATA_DIR = Path("data")

HISTORY_START = datetime(2016, 1, 4, tzinfo=UTC)
HISTORY_END = datetime(2024, 8, 23, tzinfo=UTC)

# Weeks inside History the vendor does not publish: (first, last) moment the
# week would cover. FXCM serves a header-only placeholder for 2023 file 27, so
# the week of 2023-07-02 to 07-07 is a Gap, not a failure. Any other missing
# week still aborts ingest. This is not patched from a second vendor.
KNOWN_MISSING_WEEKS = (
    (datetime(2023, 7, 2, 22, tzinfo=UTC), datetime(2023, 7, 7, 21, 59, tzinfo=UTC)),
)

# Chronological train / validation / test fractions.
SPLIT = (0.70, 0.15, 0.15)

# Floor, in pips, on the per-Bar Spread cost: a Position change decided at a Bar
# pays half of max(that Bar's close Spread, SPREAD_PIPS) per unit changed.
SPREAD_PIPS = 1.0

BAR_INTERVAL = timedelta(minutes=5)
GAP_THRESHOLD = timedelta(hours=4)
GAP_THRESHOLD_BARS = GAP_THRESHOLD // BAR_INTERVAL  # 48 M5 Bars

WINDOW_SIZE = 24  # N
EPISODE_LENGTH = 288  # Bars

# Feature horizons in Bars, one tuple per family (M5: 48 = 4 h, 144 = 12 h,
# 288 = 1 day). The Feature count and the required lookback derive from these.
RETURN_HORIZONS = (48, 144, 288)
SMA_SPANS = (48, 288)
VOLATILITY_HORIZONS = (48, 288)
RANGE_HORIZONS = (48, 288)

TOTAL_TIMESTEPS = 1_000_000
# Validation is scored every this many PPO rollouts (a count, so it never
# misaligns with update boundaries), plus once at the final rollout.
CHECKPOINT_EVERY_ROLLOUTS = 25
SEED = 42
N_BASELINE_DRAWS = 20
DEVICE = "cpu"  # pinned, never automatic selection
# Torch threads in every train and evaluate run, so parallel seeds never contend
# for cores. Not a flag: the thread count never changes results.
TORCH_THREADS = 1

# PPO block, written out verbatim (SB3 2.9). SDE parameters are omitted: they
# do not apply to a Discrete action space.
PPO = {
    "policy": "MlpPolicy",
    "learning_rate": 3e-4,
    "n_steps": 2048,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "clip_range_vf": None,
    "normalize_advantage": True,
    # The one deliberate deviation from the SB3 default (0.0).
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "target_kl": None,
    "policy_kwargs": {"net_arch": {"pi": [64, 64], "vf": [64, 64]}},
    "device": DEVICE,
    "seed": SEED,
}
