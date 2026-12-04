"""Throwaway: train + evaluate one seed in the cwd's data/, no code changes."""
import json, os, resource, sys, time
import torch
from shadow_trader import config, evaluation, training

seed = int(sys.argv[1])
if os.environ.get("THREADS"):
    torch.set_num_threads(int(os.environ["THREADS"]))
config.PPO["seed"] = seed  # SEED itself is captured at import; PPO dict is what fit() reads
t0 = time.time()
training.run()
t1 = time.time()
evaluation.run()
t2 = time.time()
print("TIMING " + json.dumps({
    "seed": seed, "threads": torch.get_num_threads(),
    "train_s": round(t1 - t0, 1), "evaluate_s": round(t2 - t1, 1),
    "maxrss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20),
}), flush=True)
