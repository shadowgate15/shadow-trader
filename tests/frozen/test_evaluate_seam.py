"""The per-run seam on the evaluate side: ``evaluate --seed S --out DIR`` loads
the Agent from ``DIR``, writes every output there, and labels the run with
``S`` while the random Baseline stays seeded with ``config.SEED``.

The Agent is ``run_dir``'s untrained policy (see conftest.py).
"""

import json

from shadow_trader import cli, config

EVALUATE_OUTPUTS = {"test_trace.parquet", "test_viewer.html", "results.json"}


def evaluate(out, seed):
    cli.main(["evaluate", "--seed", str(seed), "--out", str(out)])
    return json.loads((out / "results.json").read_text())


def test_evaluate_loads_the_agent_from_out_and_writes_every_output_there(
    run_dir, capsys
):
    data = config.DATA_DIR
    assert not (data / "model").exists()  # the Agent is only under --out
    evaluate(run_dir, 7)
    assert {p.name for p in run_dir.iterdir()} >= EVALUATE_OUTPUTS
    assert not (data / "model").exists()
    assert "VERDICT" in capsys.readouterr().out


def test_the_random_baseline_is_the_same_whatever_the_agents_seed(run_dir, capsys):
    a = evaluate(run_dir, 7)
    b = evaluate(run_dir, 8)
    assert (a["seed"], b["seed"]) == (7, 8)
    assert a["random_baseline"]["seed"] == config.SEED
    assert a["random_baseline"] == b["random_baseline"]
