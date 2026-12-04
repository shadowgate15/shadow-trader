# Shadow Trader

A reinforcement-learning forex trading bot. The MVP learns a trading policy from historical prices and is judged offline against simple baselines.

## Language

**Bar**:
One time-bucketed price record for the traded pair, holding an open, high, low and close for the bid side and for the ask side. The MVP uses five-minute bars.
_Avoid_: Candle, tick, row

**Mid**:
The price midway between a Bar's bid and ask. The single price series the Agent observes.
_Avoid_: Price, close, mid-market

**Spread**:
The ask minus the bid on a Bar. An indicative quantity rather than a price anyone could trade at: in History it is frequently zero and sometimes negative. It sets the Spread cost, floored so that zero and crossed values never count as free: see Spread cost.
_Avoid_: Bid-ask, gap

**History**:
The fixed series of Bars the MVP trains on and is judged against: one pair, one source, one pinned date range.
_Avoid_: Dataset, data, prices, feed

**Agent**:
The learned policy that chooses an Action at each Bar.
_Avoid_: Bot, model, strategy

**Observation**:
Everything the Agent sees at a Bar: how Mid moved over a Window, Features derived from Mid, its own current Position, how long it has held that Position (Time in position), and the Spread cost of the current Bar as a single number in pips. Nothing else: no clock, no volume, no raw Spread, and no history of past Spread costs. Time in position as the Agent sees it is capped at one Episode's length and compressed to between 0 and 1, so a day flat and a week flat look the same.
_Avoid_: State, input

**Time in position**:
How many Bars the Agent has held its current Position as of the Bar it is deciding on: the Bars since the last Position change, for every Position including flat. A direct reversal is a Position change and starts the count again at 0, as does the start of an Episode or a Segment. It is a plain count of Bars.
_Avoid_: Holding period, hold time, age, duration

**Feature**:
A quantity derived only from Mid up to and including a Bar, with one value per Bar across the Window, carried alongside the raw Window.
_Avoid_: Indicator, signal, input

**Window**:
The fixed-length run of consecutive Bars ending at the current Bar whose Mid movement the Observation carries. Never spans a large Gap.
_Avoid_: Lookback, buffer, context

**Action**:
The Agent's choice at a Bar: go short, go flat, or go long.
_Avoid_: Signal, order

**Position**:
The Agent's current exposure: short, flat, or long, always one fixed size.
_Avoid_: Trade, holding

**Spread cost**:
The cost charged whenever the Position changes, set per Bar by the Spread: the Spread on the Bar where the Action is decided, floored at the configured floor (`SPREAD_PIPS`), so zero and crossed Spreads never make trading free. Half of it is charged for each unit of Position crossed, so a round trip and a direct reversal each pay one full spread. Genuine widening (rollover, week open) costs more than the floor. The same rule prices Agent Actions, the final flatten and both Baselines. The Agent sees the current Bar's Spread cost; the Baselines do not.
_Avoid_: Fee, commission, slippage

**Reward**:
The net profit or loss of one Bar after Spread cost, with no shaping.
_Avoid_: Score, return

**Episode**:
One fixed-length contiguous stretch of Bars the Agent trades through during training, starting at a random Bar and lying entirely within a single Segment.
_Avoid_: Run, session

**Split**:
The chronological division of History into train, validation, and test periods. Validation belongs to training: it chooses the Checkpoint. Test is never seen by training or the Agent; it judges a trained configuration and guides what to change in the training system next.
_Avoid_: Fold, partition

**Checkpoint**:
A point during training at which the deterministic Agent is scored on the validation period. The best-scoring Checkpoint that has changed Position at least once is the Agent that `evaluate` loads.
_Avoid_: Snapshot, save point

**Baseline**:
A simple policy the Agent must beat on the test period under the same Spread cost. There are two: buy-and-hold, which holds a long Position through each Segment and is flat over weekends; and random, which makes Actions at random while matching the Agent's own trading frequency, so the comparison is about timing rather than how often each trades.
_Avoid_: Benchmark

**Configuration**:
Everything that determines how an Agent is trained and which Checkpoint is selected, except the seed. Judged on test over several seeds, never on a single run: the seed varies between runs of one Configuration and is never part of it.
_Avoid_: Setup, settings, variant

**Profitable**:
An Agent configuration whose test net return, averaged over several seeds, is above zero and above buy-and-hold by more than the noise between seeds, with a positive Sharpe, and which is net positive on nearly every seed. Never judged on a single run.
_Avoid_: Winning, working, good

**Safe**:
An Agent configuration whose test max drawdown is no worse than buy-and-hold's, whose holds are not degenerate (it does not exit long or short almost immediately after entering), and whose results do not vary widely from seed to seed.
_Avoid_: Low-risk, stable, robust

**Gap**:
A break in the Bar series, such as a weekend or missing data. Windows, Episodes and Segments never span a large Gap; Features are the exception and look back across it by Bar count.
_Avoid_: Hole, missing data

**Segment**:
One contiguous stretch of Bars between large Gaps, in practice a trading week. Evaluation runs Segment by Segment, and every policy starts and ends flat in each. Distinct from an Episode, which is a training stretch starting at a random Bar.
_Avoid_: Session, week, run

**Warm-up**:
The Bars at the start of a Segment before a full Window exists. The Agent takes no Action there and no Reward accrues, so they are not judged.
_Avoid_: Burn-in, priming, ramp
