"""The configured values the frozen rules read: History, Split, Spread, seed."""

from datetime import UTC, datetime, timedelta

from shadow_trader import config


def test_history_range_and_known_missing_week_are_pinned():
    assert datetime(2016, 1, 4, tzinfo=UTC) == config.HISTORY_START
    assert datetime(2024, 8, 23, tzinfo=UTC) == config.HISTORY_END
    week_2023_27 = (
        datetime(2023, 7, 2, 22, tzinfo=UTC),
        datetime(2023, 7, 7, 21, 59, tzinfo=UTC),
    )
    assert (week_2023_27,) == config.KNOWN_MISSING_WEEKS


def test_split_and_gap_threshold_are_pinned():
    assert config.SPLIT == (0.70, 0.15, 0.15)
    assert timedelta(minutes=5) == config.BAR_INTERVAL
    assert timedelta(hours=4) == config.GAP_THRESHOLD
    assert config.GAP_THRESHOLD_BARS == 48


def test_spread_floor_and_baseline_seeding_are_pinned():
    assert config.SPREAD_PIPS == 1.0
    assert config.SEED == 42
    assert config.N_BASELINE_DRAWS == 20
