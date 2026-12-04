"""Score a policy on the test Period, Segment by Segment, ending flat.

:func:`score` rolls any policy (a callable ``observation -> Action``) through
every scoreable Segment of an environment. ``evaluate`` and the Baselines both
use it, so every policy is treated identically.

Ending flat. The environment does not force the Position flat, so after the
last Bar's move the scorer closes whatever Position is open at that Bar's Mid
and charges the usual Spread cost for it, at the Segment's last Bar (half the
per-Bar cost per unit of Position crossed). That cost is subtracted from the
Segment's final net P&L and counts as one Position change. A Segment is entered
flat, so no Position crosses a Gap.

Segments with fewer than ``window_size + 2`` Bars are skipped entirely: 25 Bars
give one Observation but no net P&L, so there is nothing to score.

Notional. Percentages are of one unit at the first evaluated Mid: the Mid close
of the first scored Bar (index ``first + window_size``, where the first Action
falls) of the first scored Segment. Buy-and-hold's % thus reads close to the
pair's price change over the test Period.

Scoring reads each Bar's unshaped net P&L (``info["net P&L"]``, in pips, after
Spread cost) and never the Reward the environment returns, so Reward shaping
cannot change a score. Equity is one continuous
 additive-pip curve across Segments (Segment two starts
where one ended). Sharpe is computed over the per-Bar net P&L of each Segment
joined together; each Segment's net P&L is its own, so no cross-Gap return is
ever in the series.

Baselines. Both go through :func:`score` on the same env, so they pay the same
Spread cost and are flattened the same way.

* Buy-and-hold is long from each Segment's first Action to its end, then the
  shared final flatten closes it: two Position changes per Segment, never held
  across a Gap.
* The random Baseline is turnover-matched per Segment. A Segment's count of
  Position changes includes the final flatten (the Agent's does too, see
  above), so a plan with ``c`` changes picks ``c`` of the ``K + 1`` transitions
  in ``flat, a_1 .. a_K, flat`` uniformly, and gives each a random new Position
  different from the one before it (no no-op changes). The last change must land
  on flat, so ``c = 1`` cannot occur (an Agent's count is 0 or at least 2).
  Draw ``d`` is seeded with ``[config.SEED, d]``, so the verdict reproduces.

Behavioural measures. Every :class:`Score` carries (a), (b) and (c) over the
roll's decided Position changes (the final flatten is never one), with or
without a trace; see :func:`behaviour`. Day one is the first ``DAY_ONE``
decision Bars after Warm-up.

Verdict. See :func:`verdict`: strictly greater on net return and Sharpe against
both Baselines, plus at least one Position change.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from stable_baselines3 import PPO

from shadow_trader import config, training, viewer
from shadow_trader.env import PIP, POSITION_NAMES, POSITIONS, TradingEnv

Policy = Callable[[np.ndarray], int]


@dataclass(frozen=True)
class Metrics:
    net_pips: float
    net_pct: float  # percentage of notional
    sharpe: float  # per-Bar, un-annualised, ddof=1; 0.0 on zero variance
    max_drawdown_pips: float  # from a zero starting peak
    max_drawdown_pct: float  # percentage of notional
    bars: int  # Bars that earn a net P&L
    segments: int


@dataclass(frozen=True)
class Behaviour:
    """Behavioural measures over a roll's decided Position changes (never the
    final flatten); see :func:`behaviour`. None means empty, not zero."""

    segments_after_day_one: int = 0  # (a)
    share_after_day_one: float | None = None  # (b)
    median_time_in_position: float | None = None  # (c)


@dataclass(frozen=True)
class Score:
    metrics: Metrics
    position_changes: tuple[int, ...]  # per scored Segment, final flatten included
    cost_pips: float = 0.0  # total Spread cost paid, final flatten included
    behaviour: Behaviour = Behaviour()
    # the per-Bar trace, when :func:`score` was given the Bars' times
    trace: pa.Table | None = field(default=None, compare=False, repr=False)

    @property
    def gross_pips(self) -> float:
        """Net before Spread cost: what the Positions earned on Mid alone."""
        return self.metrics.net_pips + self.cost_pips


def compute_metrics(pnl: Sequence[np.ndarray], notional: float) -> Metrics:
    """Metrics from per-Segment net P&L in pips, one array per Segment.

    ``notional`` is the Mid level net return and drawdown are expressed against.
    """
    pips = np.concatenate([np.asarray(r, dtype=np.float64) for r in pnl] or [[]])
    if len(pips) == 0:
        return Metrics(0.0, 0.0, 0.0, 0.0, 0.0, 0, len(pnl))
    equity = np.cumsum(pips)
    peak = np.maximum(np.maximum.accumulate(equity), 0.0)
    drawdown = float(np.max(peak - equity))
    net = float(equity[-1])
    sd = float(np.std(pips, ddof=1)) if len(pips) > 1 else 0.0
    sharpe = float(pips.mean()) / sd if sd > 1e-12 else 0.0
    to_pct = PIP / notional * 100
    return Metrics(
        net, net * to_pct, sharpe, drawdown, drawdown * to_pct, len(pips), len(pnl)
    )


DAY_ONE = config.EPISODE_LENGTH  # decision Bars after Warm-up that make day one


@dataclass(frozen=True)
class Decided:
    """One decided Position change: its decision index within the Segment
    (0 = the first Action after Warm-up) and, for a change out of long or
    short, the raw Time in position at that decision (None out of flat)."""

    index: int
    time_in_position: int | None


def behaviour(decided: Sequence[Sequence[Decided]]) -> Behaviour:
    """Measures (a), (b), (c) from each scored Segment's decided changes.

    (a) Segments with a decided change at decision index ``DAY_ONE`` or later;
    (b) the share of decided changes there, None with no decided change;
    (c) the median Time in position at decided changes out of long or short,
    pooled across Segments, None when there are none.
    """
    every = [d for seg in decided for d in seg]
    late = [d for d in every if d.index >= DAY_ONE]
    exits = [d.time_in_position for d in every if d.time_in_position is not None]
    return Behaviour(
        sum(any(d.index >= DAY_ONE for d in seg) for seg in decided),
        len(late) / len(every) if every else None,
        float(np.median(exits)) if exits else None,
    )


ACTIONS = tuple(POSITION_NAMES[p] for p in POSITIONS)  # Action -> its trace text

TRACE_SCHEMA = pa.schema(
    [
        ("time", pa.timestamp("us", tz="UTC")),
        ("segment", pa.int64()),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("action", pa.string()),
        ("position", pa.float64()),
        ("net_pnl", pa.float64()),
        ("cost_charged", pa.float64()),
        ("bar_spread_cost", pa.float64()),
        ("time_in_position", pa.int64()),
    ]
)


class _Trace:
    """The per-Bar trace of one :func:`score` roll, one row per Bar.

    Rows cover each scored Segment from its first Bar to its last: Warm-up rows
    (no Action, net P&L or Time in position), one row per Action, then the last
    Bar (no Action, flat, no net P&L, and no Time in position: nothing is
    decided there). ``position`` is the one held after the row's Action, so
    it earns that row's net P&L (``net_pnl``, never the Reward). The final
    flatten is folded into the last Action row's ``net_pnl`` and ``cost_charged``, as
    :func:`score` books it, so the columns reconcile with the :class:`Score`.
    ``bar_spread_cost`` is the Bar's Spread cost (``env.cost_pips``) and
    ``time_in_position`` the environment's raw count (``env.time_in_position``),
    both as seen at the decision.
    """

    def __init__(self, env: TradingEnv, times: Sequence[datetime]) -> None:
        if len(times) != len(env.mid):
            raise ValueError("times needs one value per Bar")
        self._env, self._times = env, times
        self._rows: dict[str, list] = {name: [] for name in TRACE_SCHEMA.names}
        self._segment, self._bar = 0, 0

    def _row(self, bar: int, action: int | None, time_in_position: int | None) -> None:
        r, env = self._rows, self._env
        r["time"].append(self._times[bar])
        r["segment"].append(self._segment)
        for k, name in enumerate(("open", "high", "low", "close")):
            r[name].append(float(env.mid[bar, k]))
        r["action"].append(None if action is None else ACTIONS[action])
        r["position"].append(0.0 if action is None else POSITIONS[action])
        r["net_pnl"].append(None)
        r["cost_charged"].append(0.0)
        r["bar_spread_cost"].append(float(env.cost_pips[bar]))
        r["time_in_position"].append(time_in_position)

    def warm_up(self, segment: int, first: int) -> None:
        self._segment, self._bar = segment, first + self._env.window_size
        for bar in range(first, self._bar):
            self._row(bar, None, None)

    def decide(self, action: int) -> None:
        self._row(self._bar, action, self._env.time_in_position)
        self._bar += 1

    def earn(self, net_pnl: float, cost: float) -> None:
        self._rows["net_pnl"][-1] = net_pnl
        self._rows["cost_charged"][-1] = cost

    def end(self, flatten: float) -> None:
        self._rows["net_pnl"][-1] -= flatten
        self._rows["cost_charged"][-1] += flatten
        self._row(self._bar, None, None)

    def table(self) -> pa.Table | None:
        return pa.table(self._rows, schema=TRACE_SCHEMA)


class _NoTrace(_Trace):
    """A :class:`_Trace` that records nothing: :func:`score` without ``times``."""

    def __init__(self) -> None:
        pass

    def warm_up(self, segment: int, first: int) -> None:
        pass

    def decide(self, action: int) -> None:
        pass

    def earn(self, net_pnl: float, cost: float) -> None:
        pass

    def end(self, flatten: float) -> None:
        pass

    def table(self) -> None:
        return None


def score(
    env: TradingEnv, policy: Policy, *, times: Sequence[datetime] | None = None
) -> Score:
    """Roll ``policy`` through each scoreable Segment of ``env`` and measure it.

    With ``times`` (every Bar's open time, indexed like ``env.mid``) the
    :attr:`Score.trace` of the roll is recorded too; see :class:`_Trace`.
    """
    pnl, changes, notional, cost = [], [], None, 0.0
    decided: list[list[Decided]] = []
    trace = _NoTrace() if times is None else _Trace(env, times)
    for i, (first, stop) in enumerate(env.segments):
        if stop - first < env.window_size + 2:
            continue
        obs, _ = env.reset(options={"segment": i})
        trace.warm_up(i, first)
        rs, held, truncated = [], [0.0], False
        decided.append([])
        while not truncated:
            action = int(policy(obs))
            if POSITIONS[action] != held[-1]:
                leaves_long_or_short = held[-1] != 0.0
                decided[-1].append(
                    Decided(
                        len(rs),
                        env.time_in_position if leaves_long_or_short else None,
                    )
                )
            trace.decide(action)
            obs, _, _, truncated, info = env.step(action)  # the Reward is ignored
            rs.append(info["net P&L"])
            cost += info["cost"]
            held.append(POSITIONS[action])
            trace.earn(info["net P&L"], info["cost"])
        flatten = env.flatten_cost()
        rs[-1] -= flatten  # the final flatten, at the last Bar
        cost += flatten
        held.append(0.0)
        trace.end(flatten)
        pnl.append(np.array(rs))
        changes.append(int(np.count_nonzero(np.diff(held))))
        if notional is None:
            notional = float(env.mid[first + env.window_size, 3])
    return Score(
        compute_metrics(pnl, notional or 1.0),
        tuple(changes),
        cost,
        behaviour(decided),
        trace.table(),
    )


def write_trace(trace: pa.Table, path: Path) -> None:
    """Write a per-Bar trace (:attr:`Score.trace`) to ``path`` as Parquet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(trace, path)


def _scored_lengths(env: TradingEnv) -> list[int]:
    """Action count of each Segment :func:`score` would score, in order."""
    return [
        stop - first - env.window_size - 1
        for first, stop in env.segments
        if stop - first >= env.window_size + 2
    ]


def buy_and_hold(env: TradingEnv) -> Score:
    """Long from each scored Segment's start; the final flatten exits it."""
    return score(env, lambda obs: 2)


def turnover_matched_plan(
    rng: np.random.Generator, n_actions: int, changes: int
) -> np.ndarray:
    """Random Actions for one Segment with exactly ``changes`` Position changes.

    The count includes the final flatten, as :func:`score` counts it.
    """
    plan = np.ones(n_actions, dtype=np.int64)
    if changes == 0 or n_actions == 0:
        return plan
    changes = min(max(changes, 2), n_actions + 1)
    # transition j (0..K) is the change into Action j; j == K is the final flatten
    times = np.sort(rng.choice(n_actions + 1, size=changes, replace=False))
    held = [0]  # held[k] is the Position after change k-1; it starts and ends flat
    for k in range(1, changes):
        options = [x for x in (-1, 0, 1) if x != held[-1]]
        if k == changes - 1:  # the move before the closing flat must be a real one
            options = [x for x in options if x != 0]
        held.append(int(rng.choice(options)))
    held.append(0)
    for k in range(changes):
        end = n_actions if k == changes - 1 else int(times[k + 1])
        plan[int(times[k]) : end] = held[k + 1] + 1
    return plan


def random_baseline(
    env: TradingEnv,
    agent_changes: Sequence[int],
    draws: int = config.N_BASELINE_DRAWS,
    seed: int = config.SEED,
    progress: Callable[[int, int], None] | None = None,
) -> list[Score]:
    """Score ``draws`` seeded random policies matching ``agent_changes`` per Segment.

    ``agent_changes`` is the Agent's :attr:`Score.position_changes` on ``env``.
    ``progress(done, total)`` is called after each draw.
    """
    lengths = _scored_lengths(env)
    scores = []
    for d in range(draws):
        rng = np.random.default_rng([seed, d])
        plan = np.concatenate(
            [
                turnover_matched_plan(rng, n, c)
                for n, c in zip(lengths, agent_changes, strict=True)
            ]
        )
        actions = iter(plan)
        scores.append(score(env, lambda obs, a=actions: int(next(a))))
        if progress:
            progress(d + 1, draws)
    return scores


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reasons: tuple[str, ...]  # why it failed; empty on a pass

    def render(self) -> str:
        if self.passed:
            return "VERDICT: PASS"
        return "\n".join(["VERDICT: FAIL", *(f"  - {r}" for r in self.reasons)])


def verdict(
    *,
    agent_net: float,
    agent_sharpe: float,
    hold_net: float,
    hold_sharpe: float,
    random_net: float,
    random_sharpe: float,
    agent_changes: int,
) -> Verdict:
    """Pass only if the Agent is strictly greater on net return and Sharpe against
    both Baselines (random's means over its draws) and made a Position change."""
    reasons = []
    for name, net, sharpe in (
        ("buy-and-hold", hold_net, hold_sharpe),
        ("random", random_net, random_sharpe),
    ):
        if not agent_net > net:
            reasons.append(f"net return not above {name}: {agent_net:.2f} vs {net:.2f}")
        if not agent_sharpe > sharpe:
            reasons.append(
                f"Sharpe not above {name}: {agent_sharpe:.4f} vs {sharpe:.4f}"
            )
    if agent_changes < 1:
        reasons.append("no Position change over the test period")
    return Verdict(not reasons, tuple(reasons))


def _mean_metrics(scores: Sequence[Score]) -> Metrics:
    ms = [s.metrics for s in scores]

    def mean(field: str) -> float:
        return float(np.mean([getattr(m, field) for m in ms]))

    return Metrics(
        mean("net_pips"),
        mean("net_pct"),
        mean("sharpe"),
        mean("max_drawdown_pips"),
        mean("max_drawdown_pct"),
        ms[0].bars,
        ms[0].segments,
    )


EMPTY = "\u2013"  # an en dash: how an empty measure prints


def _measure_lines(s: Score) -> list[tuple[str, str]]:
    """(a), (b) and (c) of ``s`` as labelled text, ``EMPTY`` when undefined."""
    b = s.behaviour
    share, median = b.share_after_day_one, b.median_time_in_position
    return [
        ("Segments with a change after day one", str(b.segments_after_day_one)),
        ("share of changes after day one", EMPTY if share is None else f"{share:.1%}"),
        (
            "median Time in position at changes out of long/short (Bars)",
            EMPTY if median is None else f"{median:g}",
        ),
    ]


def _score_fields(
    m: Metrics, position_changes: int, gross: float, cost: float
) -> dict[str, float | int]:
    """One policy's scores as ``results.json`` holds them."""
    return {
        **asdict(m),
        "position_changes": position_changes,
        "gross_pips": gross,
        "spread_cost_pips": cost,
    }


def write_results(results: dict, path: Path) -> None:
    """Write one evaluate run's scores to ``path`` as JSON (see :func:`run`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


def _say(text: str = "") -> None:
    print(text, flush=True)


def run(seed: int = config.SEED, out: Path | None = None) -> None:
    """Score the Agent in ``out`` on the test Period and write its outputs there.

    ``seed`` names the run (the Agent's training seed) in ``results.json``; the
    random Baseline is always seeded with ``config.SEED``.
    """
    training.pin_threads()
    _say("loading Bars and the trained Agent")
    market = training.load_market()
    best_path = training.best_model_path(out)
    checkpoint = "best" if best_path.exists() else "final"
    if checkpoint == "best":
        model = PPO.load(best_path, device=config.DEVICE)
        _say(f"checkpoint: best @ {model.num_timesteps:,} steps ({best_path.name})")
    else:
        model = PPO.load(training.model_path(out), device=config.DEVICE)
        _say(
            f"checkpoint: final @ {model.num_timesteps:,} steps "
            f"({best_path.name} not found: no checkpoint had a Position change)"
        )

    def policy(obs: np.ndarray) -> int:
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    env = market.make_env(market.structure.split.test)
    _say("scoring the Agent on the test Period")
    agent = score(env, policy, times=market.times)
    if agent.trace is not None:
        write_trace(agent.trace, training.test_trace_path(out))
        html = training.test_viewer_path(out)
        try:
            viewer.write_viewer(agent.trace, html)
            _say(f"saved the test-period viewer to {html} (open it in a browser)")
        except Exception as e:  # cosmetic: never lose the run over the viewer
            _say(f"warning: viewer render failed: {type(e).__name__}: {e}")
    _say("scoring buy-and-hold")
    hold = buy_and_hold(env)

    def progress(done: int, total: int) -> None:
        if done % 5 == 0 or done == total:
            _say(f"scoring random Baseline: draw {done}/{total}")

    draws = random_baseline(env, agent.position_changes, progress=progress)
    rand = _mean_metrics(draws)
    am, hm = agent.metrics, hold.metrics
    beat_net = float(np.mean([am.net_pips > d.metrics.net_pips for d in draws]))
    beat_sharpe = float(np.mean([am.sharpe > d.metrics.sharpe for d in draws]))
    changes = sum(agent.position_changes)

    _say()
    _say(f"bars: {am.bars}")
    _say(f"segments: {am.segments}")
    _say(f"Agent position changes: {changes}")
    _say()
    header = ("net (pips)", "net (% notional)", "sharpe", "max DD (pips)", "max DD (%)")
    _say(f"{'':14}" + "".join(f"{h:>18}" for h in header))
    for name, m in (("Agent", am), ("buy-and-hold", hm), ("random (mean)", rand)):
        cells = (
            m.net_pips,
            m.net_pct,
            m.sharpe,
            m.max_drawdown_pips,
            m.max_drawdown_pct,
        )
        _say(f"{name:14}" + "".join(f"{c:18.4f}" for c in cells))
    _say("sharpe is per-Bar, un-annualised; max drawdown is from a zero starting peak")
    _say()
    rand_cost = float(np.mean([d.cost_pips for d in draws]))
    rand_gross = float(np.mean([d.gross_pips for d in draws]))
    _say(f"{'':14}{'gross (pips)':>18}{'cost (pips)':>18}{'cost / change':>18}")
    for name, gross, cost, n in (
        ("Agent", agent.gross_pips, agent.cost_pips, changes),
        ("buy-and-hold", hold.gross_pips, hold.cost_pips, sum(hold.position_changes)),
        ("random (mean)", rand_gross, rand_cost, changes),
    ):
        per = cost / n if n else 0.0
        _say(f"{name:14}{gross:18.4f}{cost:18.4f}{per:18.4f}")
    _say("gross = net + Spread cost: the Positions' P&L on Mid before any cost")
    _say()
    _say("Agent behaviour (decided changes; the final flatten is not one):")
    for label, value in _measure_lines(agent):
        _say(f"  {label}: {value}")
    _say()
    _say(
        f"random Baseline: {len(draws)} seeded draws, turnover matched per Segment; "
        f"Agent beats {beat_net:.0%} of draws on net return, "
        f"{beat_sharpe:.0%} on Sharpe"
    )
    v = verdict(
        agent_net=am.net_pips,
        agent_sharpe=am.sharpe,
        hold_net=hm.net_pips,
        hold_sharpe=hm.sharpe,
        random_net=rand.net_pips,
        random_sharpe=rand.sharpe,
        agent_changes=changes,
    )
    _say()
    _say(v.render())
    results = {
        "seed": seed,
        "checkpoint": {"kind": checkpoint, "timesteps": int(model.num_timesteps)},
        "agent": _score_fields(am, changes, agent.gross_pips, agent.cost_pips),
        "behaviour": asdict(agent.behaviour),
        "buy_and_hold": _score_fields(
            hm, sum(hold.position_changes), hold.gross_pips, hold.cost_pips
        ),
        "random_baseline": {
            "seed": config.SEED,
            "draws": len(draws),
            "mean": _score_fields(rand, changes, rand_gross, rand_cost),
            "beat_fraction": {"net": beat_net, "sharpe": beat_sharpe},
        },
        "verdict": {"passed": v.passed, "reasons": list(v.reasons)},
    }
    write_results(results, training.results_path(out))
