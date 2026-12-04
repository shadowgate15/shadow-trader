# Throwaway: multi-seed timing (ticket #241)

This branch is never merged. These are the scripts used to time a 5-seed `train` + `evaluate` at `9675964` on an
Apple M1 Max (8P + 2E cores, 32 GB). The findings are in the resolution comment on #241.

- `run_seed.py <seed>`: patches `config.PPO["seed"]` (an optional `THREADS` env var
  sets `torch.set_num_threads`), runs `training.run()` then `evaluation.run()` in
  the cwd's `data/`, and prints a `TIMING` JSON line.
- `launch.sh <label> <seed> [threads]`: makes `runs/<label>/seed<seed>/data/`
  with `bars` symlinked to the real Bars, and runs the above under `/usr/bin/time -l`.
- `from_trace.py <test_trace.parquet>`: rebuilds every Agent number `evaluate`
  prints (net, %, Sharpe, max DD, changes, cost, gross, (a)-(c)) from the trace.
