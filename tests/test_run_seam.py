"""The per-run seam: ``train``/``evaluate`` take ``--seed`` and ``--out``."""

import json

import pytest
import torch
from stable_baselines3 import PPO
from test_training import TINY_PPO, stored_bars, weights  # noqa: F401

from shadow_trader import cli, config

TRAIN_OUTPUTS = {
    "ppo_eurusd.zip",
    "learning_curve.csv",
    "learning_curve.png",
}


@pytest.fixture
def tiny(stored_bars, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "TOTAL_TIMESTEPS", 128)
    monkeypatch.setattr(config, "PPO", TINY_PPO)
    monkeypatch.setattr(config, "CHECKPOINT_EVERY_ROLLOUTS", 1)
    return config.DATA_DIR


def test_train_seed_and_out_put_every_output_under_out_with_that_seed(tiny):
    out = tiny / "runs" / "seed-7"
    cli.main(["train", "--seed", "7", "--out", str(out)])
    assert {p.name for p in out.iterdir()} >= TRAIN_OUTPUTS
    assert not (tiny / "model").exists()
    assert PPO.load(out / "ppo_eurusd.zip", device="cpu").seed == 7


def test_two_seeds_train_different_agents(tiny):
    cli.main(["train", "--seed", "1", "--out", str(tiny / "a")])
    cli.main(["train", "--seed", "2", "--out", str(tiny / "b")])
    a = PPO.load(tiny / "a" / "ppo_eurusd.zip", device="cpu")
    b = PPO.load(tiny / "b" / "ppo_eurusd.zip", device="cpu")
    assert not all(
        torch.equal(x, y) for x, y in zip(weights(a), weights(b), strict=True)
    )


EVALUATE_OUTPUTS = {"test_trace.parquet", "test_viewer.html", "results.json"}


def trained(tiny, seed=7, name="run"):
    out = tiny / name
    cli.main(["train", "--seed", str(seed), "--out", str(out)])
    return out


def test_evaluate_out_loads_the_agent_there_and_writes_every_output_there(tiny, capsys):
    out = trained(tiny)
    capsys.readouterr()
    cli.main(["evaluate", "--seed", "7", "--out", str(out)])
    stdout = capsys.readouterr().out
    assert {p.name for p in out.iterdir()} >= EVALUATE_OUTPUTS
    assert not (tiny / "model").exists()
    assert "VERDICT" in stdout


SCORE_KEYS = {
    "net_pips",
    "net_pct",
    "sharpe",
    "max_drawdown_pips",
    "max_drawdown_pct",
    "bars",
    "segments",
    "position_changes",
    "gross_pips",
    "spread_cost_pips",
}


def evaluated(tiny, capsys, seed=7, out=None):
    out = out or trained(tiny, seed)
    capsys.readouterr()
    cli.main(["evaluate", "--seed", str(seed), "--out", str(out)])
    return json.loads((out / "results.json").read_text()), capsys.readouterr().out


def row(stdout, first_cell, name):
    """The numbers of ``name``'s row in the table whose header holds ``first_cell``."""
    lines = stdout.splitlines()
    start = next(i for i, ln in enumerate(lines) if first_cell in ln)
    line = next(ln for ln in lines[start:] if ln.startswith(f"{name:14}"))
    return [float(c) for c in line[14:].split()]


def test_results_json_holds_every_field_and_agrees_with_the_printed_report(
    tiny, capsys
):
    r, stdout = evaluated(tiny, capsys)
    assert set(r) == {
        "seed",
        "checkpoint",
        "agent",
        "behaviour",
        "buy_and_hold",
        "random_baseline",
        "verdict",
    }
    assert r["seed"] == 7
    kind, steps = r["checkpoint"]["kind"], r["checkpoint"]["timesteps"]
    assert f"checkpoint: {kind} @ {steps:,} steps" in stdout
    assert set(r["agent"]) == set(r["buy_and_hold"]) == SCORE_KEYS
    assert set(r["behaviour"]) == {
        "segments_after_day_one",
        "share_after_day_one",
        "median_time_in_position",
    }
    rb = r["random_baseline"]
    assert set(rb) == {"seed", "draws", "mean", "beat_fraction"}
    assert (rb["seed"], rb["draws"]) == (42, config.N_BASELINE_DRAWS)
    assert set(rb["mean"]) == SCORE_KEYS
    assert set(rb["beat_fraction"]) == {"net", "sharpe"}
    for key, name in (
        ("agent", "Agent"),
        ("buy_and_hold", "buy-and-hold"),
        ("random_baseline", "random (mean)"),
    ):
        s = r[key]["mean"] if key == "random_baseline" else r[key]
        printed = row(stdout, "net (pips)", name)
        assert printed == pytest.approx(
            [
                s["net_pips"],
                s["net_pct"],
                s["sharpe"],
                s["max_drawdown_pips"],
                s["max_drawdown_pct"],
            ],
            abs=1e-4,
        )
        gross, cost, _ = row(stdout, "gross (pips)", name)
        assert (gross, cost) == pytest.approx(
            (s["gross_pips"], s["spread_cost_pips"]), abs=1e-4
        )
    assert f"Agent position changes: {r['agent']['position_changes']}" in stdout
    beat = rb["beat_fraction"]
    assert (
        f"Agent beats {beat['net']:.0%} of draws on net return, "
        f"{beat['sharpe']:.0%} on Sharpe"
    ) in stdout
    v = r["verdict"]
    assert set(v) == {"passed", "reasons"}
    expected = "VERDICT: PASS" if v["passed"] else "VERDICT: FAIL"
    assert expected in stdout
    assert all(f"  - {reason}" in stdout for reason in v["reasons"])
    assert v["passed"] or v["reasons"]


def test_the_random_baseline_ignores_the_agents_seed(tiny, capsys):
    out = trained(tiny, seed=7)
    a, _ = evaluated(tiny, capsys, seed=7, out=out)
    b, _ = evaluated(tiny, capsys, seed=8, out=out)
    assert (a["seed"], b["seed"]) == (7, 8)
    assert a["random_baseline"] == b["random_baseline"]
    assert a["random_baseline"]["seed"] == config.SEED


def test_no_flags_writes_under_data_model_with_the_configured_seed(tiny, capsys):
    cli.main(["train"])
    cli.main(["evaluate"])
    out = tiny / "model"
    assert {p.name for p in out.iterdir()} >= TRAIN_OUTPUTS | EVALUATE_OUTPUTS
    assert PPO.load(out / "ppo_eurusd.zip", device="cpu").seed == config.SEED
    assert json.loads((out / "results.json").read_text())["seed"] == config.SEED


@pytest.fixture
def threads():
    before = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(before)


def test_train_runs_torch_on_one_thread(tiny, threads):
    trained(tiny)
    assert torch.get_num_threads() == config.TORCH_THREADS == 1


def test_evaluate_runs_torch_on_one_thread(tiny, capsys, threads):
    out = trained(tiny)
    torch.set_num_threads(4)
    evaluated(tiny, capsys, out=out)
    assert torch.get_num_threads() == 1
