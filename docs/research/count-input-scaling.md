# Scaling an unbounded count input for SB3 PPO

Research for the ticket "Practice for scaling an unbounded count input to SB3 PPO" (map: "Stop flat becoming permanent"). Question: how should Time in position (a raw Bar count, 0 to about 1,400 at evaluation and never above 288 in training) be fed to a Stable-Baselines3 PPO `MlpPolicy` next to order-1 inputs? What would `VecNormalize` mean for this project?

Versions checked: stable-baselines3 2.9.2, gymnasium 1.4.0, torch 2.14.1 (`uv.lock`). Code read at `66133d9`.

## Answer in brief

- **Practice is unanimous that inputs must be normalised.** SB3, the largest empirical PPO study, and general ML guidance all say so. When the bounds are known, SB3 prefers a fixed rescale; when they are not, it points to `VecNormalize`.
- **The swamping failure is real here, not hypothetical.** It is measured on the saved Agent (`0c54efc`, `data/model/ppo_eurusd_best.zip`). At a Time in position of 20 Bars, the market inputs' influence on the policy's first layer already drops (correlation 0.82 on validation Observations). By 100 Bars it is 0.40, by 288 it is 0.17 and by 1,400 it is 0.06. Training *grew* the Time in position weights (mean |w| 0.12, against 0.07 for the other inputs), so PPO did not learn to shrink the input. This matches the motivating evidence: no Position change was ever decided with Time in position above 5.
- **Best fit for this project: a fixed transform inside the environment.** Cap at the Episode length (288), then divide by 288, so the input runs 0 to 1 in training and evaluation never leaves that range. `log1p(min(t, 288)) / log1p(288)` is the variant that keeps resolution at short holds. Both match how the Features are already scaled (fixed constants, no running statistics).
- **`VecNormalize` is a poor fit.** On this Box Observation it standardises all 291 slots and cannot target one slot. That overrides the deliberately chosen Feature scales. It does not fix extrapolation either: 1,400 still lands far outside the training range and is simply clipped at ±10. It also adds a pickled statistics file that every Checkpoint save, the validation scorer and `evaluate` would have to carry. Today none of them would apply it, because they call `model.predict` on raw `TradingEnv` Observations.
- **Side finding (outside this question):** on real validation Observations, the trained first layer is already about 72% saturated with Time in position at 0. The raw-return and Feature slots have standard deviations of about 1.7 to 2.5, not 1. Rescaling Time in position removes the dominant term but does not, alone, give the first layer order-1 inputs.

## 1. What practice says

### Normalise inputs; with known bounds, rescale

- SB3, *RL Tips and Tricks*, general advice: "you should always normalize the input to the agent (e.g. using `VecNormalize` for PPO/A2C)". Under PPO/A2C: "Normalization is critical for those algorithms." ([rl_tips.md](https://github.com/DLR-RM/stable-baselines3/blob/master/docs/guide/rl_tips.md), fetched via Context7 `/dlr-rm/stable-baselines3` and the raw file)
- SB3, *Tips and Tricks when creating a custom environment*: "always normalize your observation space if you can, i.e. if you know the boundaries". (same file)
- SB3 `examples.md`: "Normalizing input features may be essential for successful training of an RL agent (by default, images are scaled, but other types of input are not)". In other words, SB3 does nothing to a `Box` vector by itself; the `MlpPolicy` feature extractor is just `Flatten` (`custom_policy.md`).
- Andrychowicz et al., *What Matters in On-Policy RL? A Large-Scale Empirical Study* (ICLR 2021, [arXiv:2006.05990](https://arxiv.org/abs/2006.05990)), Sec. 3.3: "Input normalization (C64) is crucial for good performance on all environments apart from Hopper". The paper's recommendation: "Always use observation normalization". Its C64 is a running mean/std, like `VecNormalize`. On clipping the normalised observation, it found "little evidence that clipping normalized observations (C65) helps … but it might be worth using if there is a risk of extremely high observations".
- Google ML Crash Course, *Numerical data: normalization* ([page](https://developers.google.com/machine-learning/crash-course/numerical-data/normalization)): "Without feature scaling, the model pays too much attention to features with wide ranges", and training may "fail to converge entirely". Its decision rules are as follows. Linear scaling applies when the feature is "approximately uniformly distributed across its range" with no extreme outliers. Log scaling applies "when the data conforms to a power law distribution". Clipping is "a technique to minimize the influence of extreme outliers".

### The closest published precedent: a time input to PPO

Pardo et al., *Time Limits in Reinforcement Learning* (ICML 2018, [arXiv:1712.00378](https://arxiv.org/abs/1712.00378)) add a time count to PPO's input. That is the nearest analogue to Time in position. Their encoding: "the remaining time represented by a scalar (normalized from −1 to 1)" (Sec. 3, experimental setup). This is a fixed linear rescale by a known bound (the time limit), not running statistics.

## 2. The "large input swamps the first layer" failure: mechanism and measurement

### Mechanism (from SB3 source)

`ActorCriticPolicy` defaults to `activation_fn=nn.Tanh` and `ortho_init=True`. It applies orthogonal initialisation with gain `sqrt(2)` to the `mlp_extractor` (`stable_baselines3/common/policies.py`, `init_weights` and `_build`, lines 309–314 and 612–631 in 2.9.2). With a 291-wide input and 64 units, each first-layer weight is about `sqrt(2/291) ≈ 0.08`. A count of 288 therefore adds a pre-activation of about ±23 to each unit, against about ±1.4 from 290 unit-variance inputs. tanh saturates, its derivative goes to about 0, and two things follow:

1. The unit's output depends on the sign of `w·t` and hardly at all on the market inputs, so the policy cannot condition on them.
2. Gradient through a saturated unit vanishes for every input weight, not just this one, so the network cannot easily learn its way out.

### Measured at initialisation (this project's policy shape)

Script: build the configured `PPO("MlpPolicy", net_arch pi=[64,64], vf=[64,64])` on a 291-slot Box. Feed N(0,1) inputs plus a Position in {−1, 0, 1}, then vary Time in position only. "Saturated" means |pre-activation| > 2.65 (tanh′ < 0.02). "corr" is the correlation of the 64 first-layer outputs with their Time in position = 0 values: how much of the market-driven pattern survives. Three seeds, which agree to ±0.05:

| Time in position | 0 | 5 | 20 | 288 | 1,400 |
|---|---|---|---|---|---|
| saturated units (seed 0) | 6% | 7% | 24% | 95% | 98% |
| corr with t = 0 output | 1.00 | 0.94 | 0.52 | 0.03 | 0.01 |

### Measured on the saved Agent (`0c54efc`)

First-layer weights of `data/model/ppo_eurusd_best.zip` (the selected Checkpoint): the mean |w| on the Time in position column is 0.122 in the policy net (0.153 in the value net). The other 290 columns average 0.074 (0.077), so training made the input's weight *larger* than average. The same holds for the final model's policy net (0.201 against 0.108).

Run on **validation** Observations: 10 random validation Segments, random Actions, up to 600 Bars each. Time in position was set to the listed value in the policy net:

| Time in position | 0 | 5 | 20 | 100 | 288 | 1,400 |
|---|---|---|---|---|---|---|
| saturated units | 72% | 72% | 76% | 88% | 95% | 99% |
| mean tanh′ | 0.109 | 0.107 | 0.090 | 0.046 | 0.018 | 0.003 |
| corr with t = 0 output | 1.00 | 0.98 | 0.82 | 0.40 | 0.17 | 0.06 |

Read: by about 100 Bars into a hold (about 8 h), the market inputs barely reach the policy's first layer, and by a day (288) almost not at all. This is consistent with, though not proof of, the motivating evidence: every Position change on test was decided at Time in position ≤ 5, and the Agent sits flat. Once flat has lasted a while, the policy's output is set mostly by Time in position, so flat locks in. No test data was used for these measurements.

Real input scales on validation (per-slot standard deviation): Spread cost 0.48, raw-return slots median 2.45, Feature slots median 1.74 (max 3.09). Those larger-than-unit inputs are why 72% of units are saturated even at t = 0. This is a separate scale issue, noted here and not pursued.

## 3. Out-of-training-range extrapolation

Training Episodes are 288 Bars and start flat at 0 (`env.py` `reset`), so the policy never sees t > 288. Evaluation Segments reach about 1,400 (limitations 10–11).

- A tanh MLP fed a raw count does not extrapolate meaningfully: beyond the training range the units it drives are already pinned at ±1. The table above shows that 288 and 1,400 give essentially the same first-layer output. In effect, "more than a day" already behaves like a cap, but a cap that also erases the market inputs.
- With ReLU in place of tanh, the behaviour would differ but would not be better: ReLU MLPs "quickly converge to linear functions along any direction from the origin" (Xu et al., *How Neural Networks Extrapolate*, ICLR 2021, [arXiv:2009.11848](https://arxiv.org/abs/2009.11848)), so out-of-range counts would push logits linearly without bound.
- Any transform that keeps evaluation values inside the training range removes the question. Capping at 288 does this exactly. An unbounded transform (divide by 288, log) only shrinks it: evaluation reaches 4.9 (linear) or 1.28 (log1p normalised by log1p(288)).

## 4. The options compared

| Option | Training range | Evaluation range (t ≤ 1,407) | Swamping | Extrapolation | Fits "fixed constants, no running statistics" | Change size |
|---|---|---|---|---|---|---|
| Raw (today) | 0–288 | 0–1,407 | Severe (measured) | Pinned and saturated | Yes | — |
| Divide by constant (e.g. 288) | 0–1 | 0–4.9 | Removed in range; mild beyond 288 | Up to 4.9× the trained range | Yes | One constant in `_observation` |
| Cap at 288, then divide by 288 | 0–1 | 0–1 | Removed | None: always in range | Yes | Cap + constant |
| `log1p(t) / log1p(288)` | 0–1 | 0–1.28 | Removed | Small (1.28) | Yes | One expression |
| `log1p(min(t,288)) / log1p(288)` | 0–1 | 0–1 | Removed | None | Yes | One expression |
| Bucketing / one-hot (e.g. 0, 1–5, 6–24, 25–96, 97+) | {0,1}^K | {0,1}^K | Removed | None if top bucket is open-ended | Yes | K new slots; widens the Observation and changes its layout |
| `VecNormalize` | z-scores (drifting) | Clipped to ±10 | Removed in range | 1,400 still maps far outside, then clips | **No** (all 291 slots) | Wrapper + stats file through train, Checkpoints, evaluate |

Notes:

- **Constant vs log.** Holds in this Agent are 1–6 Bars, and the decision that matters is at short ages. Under a linear /288, ages 1 to 6 span only 0.003 to 0.02, a tiny signal. log1p spreads them out: 0.12 to 0.34. Pardo et al. used linear only because their time span was fixed and known. The Google guidance's power-law criterion fits hold lengths that are mostly short with a long tail.
- **Bucketing.** SB3 one-hot encodes `Discrete` Observation spaces automatically (`common/preprocessing.py`, `preprocess_obs`), but only as a whole space. Mixing it with this Box would need a `Dict` space and `MultiInputPolicy`, or hand-built one-hot slots in the Box. Bucket edges are a new design choice with no evidence behind them yet. gymnasium's `DiscretizeObservation` discretises a whole Box into one `Discrete`, so it does not fit here.
- **Capping alone (no rescale)** does not help: a value of 288 still swamps.

## 5. What `VecNormalize` would mean for this project

Facts from SB3 2.9.2 source (`common/vec_env/vec_normalize.py`, `common/running_mean_std.py`) and docs:

1. **All slots or none.** For a `Box` Observation it keeps one `RunningMeanStd` over the full shape and standardises every element: `clip((obs − mean) / sqrt(var + eps), −clip_obs, clip_obs)`, default `clip_obs=10.0`. `norm_obs_keys` only works for `Dict` spaces and raises a `ValueError` otherwise. Position, Spread cost, the raw returns and every Feature would be re-centred and re-scaled by train-Period statistics. That replaces the deliberate fixed scales in `env.py` (`RETURN_SCALE`, `RETURN_FEATURE_SCALES`, "Fixed constants, no clipping, no running statistics") and the "no clipping, transform or scale" choice for the Spread cost. Normalising only Time in position would mean writing a custom wrapper, which is just a fixed transform with extra steps.
2. **Non-stationary input during training.** Statistics update on every training step while `training=True`, so the same raw Observation maps to different network inputs as training goes on. The Time in position distribution also depends on the policy itself (a flat-sitting policy makes long holds common), so its mean and variance drift with the policy.
3. **Extrapolation is not fixed.** Statistics come from training, where t ≤ 288. An evaluation count of 1,400 becomes many standard deviations out and is clipped to +10: still far outside anything trained, just bounded.
4. **Statistics must travel with every saved model.** `model.save` does not include them. Per SB3's example you must `vec_env.save("vec_normalize.pkl")`, then at evaluation `VecNormalize.load(path, venv)` with `training = False` and `norm_reward = False`. `CheckpointCallback` has `save_vecnormalize` for the same reason. In this repo:
   - `training.fit` passes a bare `TradingEnv` to `PPO`, and `_CheckpointCallback._score` calls `self.model.predict(obs)` on a separate raw validation `TradingEnv`. `model.predict` does not apply a training env's `VecNormalize`, so validation scoring would silently feed unnormalised Observations. It would have to normalise by hand (`normalize_obs`) or wrap the validation env and call `sync_envs_normalization` (`common/vec_env/__init__.py`), as `EvalCallback` does.
   - The best Checkpoint (`ppo_eurusd_best.zip`) is saved mid-run, so the statistics must be snapshotted at the same moment; later updates would otherwise mismatch the saved weights. The same applies to `ppo_eurusd.zip`.
   - `evaluation.py` loads with `PPO.load` and predicts on a raw test `TradingEnv`. It would need the matching `.pkl` for whichever model it loads.
   - The stats file is a pickle of the whole wrapper (`save`/`load` use `pickle`), so it is tied to SB3's class layout across versions.
5. **Train-regime statistics applied to later Periods.** Statistics would be fitted on the train Period (pre-2022 regime, limitation 1) and applied to validation and test (post-2022). Fixed constants have no such fitted dependency.

Overall: `VecNormalize` is SB3's generic answer when bounds are unknown. Here the bound is known (the Episode length), so SB3's own custom-environment advice points to a fixed rescale.

## 6. Limits of this research

- The saturation measurements are first-layer only and use random-Action trajectories, so Time in position was set synthetically rather than reached by the Agent. They show the mechanism; they do not prove it causes the Segment-start clustering. The horizon mismatch (limitation 10: Episodes always start flat at t = 0) remains a competing or compounding cause, and no scaling fixes it.
- One trained run (one seed, limitation 8).
- LeCun et al., *Efficient BackProp* (1998), the classic source on input normalisation, was fetched but its text could not be extracted, so it is not quoted.
