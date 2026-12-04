# Changes must carry to live trading: no artificial constraints on the Agent's Actions

A change to the training system must either be part of what a deployed Agent carries (its Observation, its learned weights, and how it was trained and its Checkpoint chosen) or make the environment a more faithful picture of the live market. No training or evaluation environment, and no rule shipped with the Agent, may constrain or alter its Actions in a way live trading would not. That rules out action persistence (deciding only every k Bars), minimum holds, action masking and cooldowns, whether they are built into the environment or wrapped around the Agent. Holding longer must be learned, through the Observation, the learning algorithm and its settings, how training Episodes are built, or Reward shaping.

We chose this knowing it gives up the largest gain measured so far. In "Experiment: does lowering turnover pressure fix the collapse?" (#170), persistence at k=6 lifted the 5-seed validation net from -14.7k to -3.4k pips, about 8× the noise floor. That was under the old fixed 1-pip cost and the old Observation. A constraint like this lives in the environment, not in the Agent, so a live deployment would not have it, or would have to carry it over as a hand-written rule. It would also meet the "holds not degenerate" criterion of Safe automatically instead of through learning. "Pick the one improvement to spec" (#172) first rejected persistence. "Grilling: the diagnose session's rules of engagement" (#243) widened that rejection into this rule for the evaluate-change loop and for any other work.

## Considered Options

- **Allow persistence as an environment lever**: rejected. It is the artificial environment change this rule forbids.
- **Ship persistence as a wrapper inside the Agent**: rejected. It technically carries to live trading, but it is still a fixed rule rather than learned behaviour, and it meets Safe's hold criterion automatically.
