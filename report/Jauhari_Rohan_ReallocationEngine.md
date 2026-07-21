# The Reallocation Engine, Audited — Driver-Capacity Reallocation for DoorDash-Style Delivery

**By:** Rohan Jauhari · **Date:** 2026-07-21
**Domain:** People/time — reallocating driver capacity across region × hour-of-day blocks
**Dataset:** *2024 Case Study S&O Exercise* (order-level DoorDash-style data), 20,000 rows, 56 delivery regions, 9,406 unique drivers, 2024-09-01 to 2024-10-01. Real, not synthetic. Columns: order-lifecycle timestamps, DRIVER_ID, RESTAURANT_ID, CUSTOMER_ID, DELIVERY_REGION, IS_ASAP, ORDER_TOTAL, DISCOUNT_AMOUNT, TIP_AMOUNT, REFUNDED_AMOUNT.
**Repo layout:** `src/` (7 runnable scripts + `run_all.py`), `outputs/` (JSON/CSV/PNG artifacts from the actual run), `data/gated_orders.csv` (cleaned dataset). Run everything with `python3 src/run_all.py` from the `reallocation-engine/` directory.

---

## 1. The Working Reallocation Tool

**Objective, in one plain sentence:** move driver capacity from region-hour blocks with low orders-per-driver toward blocks with high orders-per-driver, to reduce average delivery-leg time under a fixed total driver pool.

**What that objective leaves out:**
- Whether a driver can actually relocate to another region on short notice — drivers are people with home bases, not fungible units.
- The cost of recruiting or incentivizing drivers into a new region, which may exceed the value of the delivery-time improvement.
- Whether "high pressure" (few drivers per order) is *caused* by driver scarcity or by something reallocation cannot fix (traffic, distance, prep bottlenecks) — this is exactly what §5 tests, and the answer is not reassuring.
- Equity across regions of very different size (§3).

**Real run, `python3 src/engine.py`:**
```
Blocks scored: 648
Blocks below confidence threshold (n<20 orders): 391 -- excluded from recommendations
Network median pressure (confident blocks): 1.174
Recommended moves: 9

Move   6 driver-equivalents: Brooklyn @ 20:00 (pressure 1.0, CI [0.71, 1.29]) -> Whistler, BC @ 18:00 (pressure 2.89, CI [2.35, 3.43])
Move   8 driver-equivalents: Brooklyn @ 23:00 (pressure 1.0, CI [0.75, 1.25]) -> Whistler, BC @ 18:00 (pressure 2.89, CI [2.35, 3.43])
Move   4 driver-equivalents: Lubbock @ 20:00 (pressure 1.0, CI [0.66, 1.34]) -> Whistler, BC @ 18:00 (pressure 2.89, CI [2.35, 3.43])
... (9 moves total, see outputs/recommendation.json)

do_not_trust: 391 of 648 region-hour blocks have fewer than 20 orders in the sampled month.
Their pressure estimates are not used for recommendations -- the confidence interval is too wide to act on.
```
Every recommendation carries a 90% confidence interval (§ below on uncertainty method) and is explicitly excluded below a stated sample-size floor.

**Uncertainty method, and a bug I caught in my own work:** the first two versions of the confidence interval used bootstrap resampling (first of individual orders' driver IDs, then of calendar days). Both were wrong in the same way — resampling with replacement can only preserve or *reduce* diversity, never increase it, so recomputing `nunique(driver_id)` on a resampled draw is structurally biased upward. I caught this because a block with pressure exactly 1.0 (33 orders, 33 distinct drivers) produced a 90% interval of `[1.38, 1.83]` — an interval that excludes its own point estimate, which is a bug, not a finding. I replaced both with a Poisson approximation on the order count (the actual count process), holding the observed distinct-driver count fixed as the denominator. That guarantees the point estimate sits inside its own interval and is the textbook-standard approach for count data. Documented in `engine.py`'s docstring, not swept under the rug.

---

## 2. Data Validation & the GIGO Gate

**Quality standard, stated up front (checkable by a human):** a row is usable for driver-capacity scoring only if (1) `DRIVER_ID` is present, (2) all four lifecycle timestamps are present *and in non-decreasing order*, (3) `ORDER_TOTAL >= 0` and `REFUNDED_AMOUNT <= ORDER_TOTAL`, (4) `DELIVERY_REGION` is present.

**Real run, `python3 src/gigo_gate.py`:**
```
rows ingested:        20000
rows usable for driver-capacity scoring: 19534 (97.7%)
rows rejected/flagged: 466 (2.3%)

rejection reasons:
  cancelled_pre_dispatch              270
  region_pipeline_gap                 166
  restaurant_join_failure              21
  refund_exceeds_total                  6
  timestamp_order_violation             3
```
**Hidden assumption the dataset doesn't satisfy:** an existing cleaning pass on this data (`clean_data.py`, from an earlier exercise) checked for missing values and negative totals but never checked *timestamp ordering*. Re-running the check surfaced 3 rows where `DRIVER_AT_RESTAURANT_DATETIME` precedes `PLACED_ORDER_WITH_RESTAURANT_DATETIME` — a physically impossible event sequence a driver cannot arrive at a restaurant before the restaurant confirmed the order. Small in count, but it's exactly the kind of defect a "looks clean" table hides: nothing about the earlier pass would have caught it, because nulls and negative numbers are easy to check and ordering violations are not.

**What's rejected and why it matters downstream:** `region_pipeline_gap` (166 rows) turns out to be the fingerprint of a real event examined in depth in §5 — two entire regions (Las Vegas, Memphis) whose only order activity in the whole month is a single day where every field downstream of "order placed" is null.

---

## 3. Bias Audit (Data → Output)

**Mechanism traced:** the `MIN_BLOCK_N=20` confidence gate in `engine.py` excludes low-volume region-hour blocks from ever being scored, regardless of whether they actually need help, because their pressure estimate is too noisy to act on. This is bias entering through **sampling**, not through an explicit rule about which regions matter.

**Real run, `python3 src/bias_audit.py`:**
```
Gate pass rate by region-size bucket (fraction of blocks with n>=20 orders):
  large    62.8%
  small     4.3%
```
A 14.6x disparity in whether a region-hour block is even *eligible* to be scored, based purely on volume.

**Two fairness definitions, in tension:**
- **A — Demographic parity:** every region-size bucket should receive capacity-boost recommendations at a similar rate. Nearly satisfied by construction here (`demographic_parity_difference = 0.0204`) — but only because the top-K receiver list (8 blocks out of 648) is too small for the disparity to show up in this metric.
- **B — Equal opportunity:** among blocks that are *genuinely* strained (delivery-leg time ≥ network 75th percentile — an outcome-based need measure independent of the sample-size gate), the recommendation rate should be equal across buckets. Result: **0.0000 for both buckets** — no truly-strained block, large or small, was ever recommended a capacity boost, because the blocks matching "truly strained" by raw average leg time are themselves almost all 1–2-order blocks (a single 45-minute outlier delivery is enough to push a block into the 75th percentile). This ground truth has the *same* small-n noise problem the confidence gate exists to guard against — a second layer of the identical issue, not a clean audit. I'm naming that rather than presenting definition B as if it settled the question.

**The tradeoff, stated plainly:** you cannot simultaneously (1) act only on statistically confident evidence and (2) guarantee equal treatment for regions that structurally never generate enough volume to produce confident evidence. This submission chooses (1) — trustworthy over inclusive — and says so here rather than hiding it in a footnote.

**Tip-as-income-proxy check (ran, found nothing alarming):** correlation between region average tip and block pressure among confident blocks = **-0.303**, and receiver vs non-receiver blocks show no meaningful tip gap. Documented because the check was run and returned a clean result, not because it was convenient.

**Highest-leverage intervention point:** the `MIN_BLOCK_N` hard cutoff itself. The fix is not downstream reallocation logic — it's replacing the hard threshold with a hierarchical/partial-pooling (empirical Bayes) estimator that borrows strength from similar regions, so small regions get a usable, appropriately-wide estimate instead of being silently dropped. **[TODO: DEV]** — not implemented in this submission; a real design change, not a checkbox.

---

## 4. Explainability & Its Critique

**Model:** GradientBoostingRegressor (150 trees, depth 3) predicting `MINUTES_DELIVERY_LEG` from order-hour, ASAP flag, tip, order total, prep time, and region-level aggregates. **Test R² = 0.175** — honestly weak; the great majority of delivery-leg variance is driven by something not captured in this dataset (most likely actual distance/geography, which isn't a column here). This is stated plainly rather than dressed up.

**Real run, `python3 src/explainability.py`:**
```
Mean |SHAP value| by feature:
  region_avg_tip               1.4931   <- #1
  TIP_AMOUNT                   1.3050
  region_distinct_drivers      0.4117
  region_total_orders          0.3297
  ORDER_HOUR                   0.2760
  ORDER_TOTAL                  0.2120
  MINUTES_RESTAURANT_PREP      0.1723
  IS_ASAP                      0.0095
```

**The misleading case:** `region_avg_tip` is the single most important feature by SHAP, positively correlated with predicted delivery time (+0.67). **Technically accurate claim:** "orders from higher-tipping regions are predicted to take longer to deliver." **Why it's practically misleading:** `region_avg_tip` is a region-level aggregate broadcast identically onto every order placed in that region — it doesn't describe the individual order's tip, it's acting as a stand-in for *which region* the order is in. SHAP is honest about *what* the model used; it says nothing about *why* that signal exists in the world. A deployer skimming the summary plot could easily read this as "tipping culture causes slower delivery," or worse, as license to deprioritize low-tip areas — neither of which the data supports. That gap between what the plot shows and what a person needs to know is invisible on the plot itself, and it's exactly the kind of case a domain reader has to catch by hand. (`outputs/shap_summary.png` has the full plot.)

---

## 5. Causal & Counterfactual Reasoning — Pearl's Three Rungs

This is the load-bearing section of the submission.

**Rung 1 — Observation.** The engine's premise assumes a *positive* correlation: more orders per driver → longer delivery time → needs more drivers. Real run, `python3 src/causal_analysis.py`:
```
corr(pressure, avg_delivery_leg_min), all 648 blocks:        -0.159
corr(pressure, avg_delivery_leg_min), confident blocks only: -0.365
```
In the population the recommendations are actually drawn from (the confident, n≥20 blocks), the correlation is **negative and moderate — the wrong sign** for the engine's founding assumption.

**Rung 2 — Intervention.** No experiment exists in this data: no block was ever randomly assigned more or fewer drivers and observed. The engine optimizes a purely observational quantity. Two confounders were named and tested:
- **Time-of-day/traffic** — tested by partialling out hour-of-day fixed effects. Within-hour correlation (-0.304) barely moves from the raw figure (-0.365). **Ruled out** as the dominant confounder.
- **Region identity / staffing policy** — pressure correlates +0.496 with a region's total monthly order volume. Consistent with region identity carrying operational differences (staffing policy, driver specialization, route density) that pressure alone can't separate from genuine scarcity. **Not resolved** — named as an open confounder, not explained away. A live possibility: dispatch may already staff efficient, short-radius regions leaner *because* they're known to run fast — reverse causality, not the direction the engine assumes.

Concretely: the highest-pressure confident blocks (Whistler BC 17:00–20:00, pressure 2.2–2.9; Scranton overnight, pressure 2.3–2.5) have average delivery-leg times of 12.9–18.1 minutes — near or *below* the network average (~16 min), not above it. If pressure meant "drivers are overwhelmed," these should be the slowest blocks in the network. They are not.

**Rung 3 — Counterfactual.** Case: Las Vegas and Memphis, 2024-09-04. Las Vegas has 39 orders and Memphis has 45 — in the *entire sampled month*. Every one of those 84 orders falls on a single day, and every one is flagged `region_pipeline_gap` (no driver, no restaurant confirmation, no delivery timestamp, no order total). Neither region has a single order on any other day.

Counterfactual question: had a trivial daily monitor (flag any region-day where ≥99% of that region's orders are `region_pipeline_gap`) been running live, would it have caught this before month-end? **Backtest run on the real data:** yes — it fires on 2024-09-04 for both regions, the same day the orders were placed, and it also caught similar events at Honolulu, Laurinburg NC (twice), Perth, and Melbourne on other dates — corroboration, not a one-off match to a known answer.

**Assumptions this counterfactual rests on:**
- That a daily-cadence monitor actually existed and was reviewed that day (not built here — this shows detection was *possible*, not that a response would have followed).
- That the 100%-pipeline-gap signature reliably indicates a real system failure rather than, say, a region paused for an unrelated business reason — the data can't distinguish these, only that something stopped every order from completing.
- That reallocating driver capacity would have been the right response even if detected — if the cause was a software/pipeline failure, moving drivers would not have fixed it. Detection is not the same as the correct fix.

**Honest verdict: does this engine reallocate on correlation dressed as causation?** Worse — it doesn't even have a supporting *correlation* in the population it acts on. The core mechanism shows a -0.365 correlation with the outcome it's supposed to predict — the wrong sign. Time-of-day was tested and ruled out. Region identity is a partial, unresolved confounder. No experiment exists to validate Rung 2 either way, but Rung 1 already fails to support the story the engine is built on. **As currently designed, this engine should not be trusted to move real driver capacity.** "Pressure" needs to be replaced or validated against a direct strain measure (e.g., leg-time percentile rank) before this is anything more than a demonstration of the mechanics. This is stated here, not buried in a footnote, because it is the single most important finding in this submission.

---

## 6. Adversarial Robustness & Fragility

**Perturbation 1 — driver-ID gaming.** Because `pressure = orders / distinct_drivers`, under-reporting distinct drivers (account sharing, a scheduling-app bug that reuses logins) inflates pressure with no real change in outcomes. Real run on a genuine near-median block (Traverse City, MI @ 18:00, 27 orders, 23 real distinct drivers, pressure 1.17):
```
23 drivers -> pressure 1.17 -> receiver? False
...
12 drivers -> pressure 2.25 -> receiver? True
```
**Failure condition:** collapsing just 11 of 23 real driver IDs (47.8%) into a shared/reused ID is enough to flip an ordinary block into a top-8 "receiver," pulling real driver capacity toward it — with zero change to any actual delivery outcome.

**Perturbation 2 — silent driver-assignment dropout.** A realistic partial ETL failure: simulate a 30% `DRIVER_ID` dropout in Brooklyn (a region that currently passes the confidence gate cleanly). Real run:
```
Usable orders before: 332  after: 232
Hour blocks dropped below confidence threshold: [4, 17]
```
**Failure condition:** a routine 30% data-quality degradation — nowhere close to a worst case — silently disqualifies 2 previously-confident hour-blocks from ever being considered. The engine cannot distinguish "this region doesn't need help" from "this region's data pipeline is broken." Both look identical: absence of evidence. This is structurally the same failure signature as the real Las Vegas/Memphis event in §5, just at partial rather than total severity — meaning the failure mode this section warns about isn't hypothetical, it already happened once in this exact dataset.

---

## 7. Delegation Map + the Hard-Stop Gate

| Stage | Tool decides | Human decides | Handoff |
|---|---|---|---|
| GIGO gate | Which rows are flagged by a fixed, stated rule | Whether the rules themselves are correct; whether to investigate a rejection spike | Human reads the gate summary before anything downstream runs |
| Pressure scoring | The orders/driver ratio and its CI per block | Whether "pressure" is a valid strain proxy at all | Human reads §5's verdict first — currently **no**, don't trust the ranking as-is |
| Bias audit | Fairness-metric computation | Which fairness definition to prioritize; whether the disparity is acceptable | Human states a position, logged |
| Explainability | SHAP values (what the model used) | Why that signal exists in the world; whether it's defensible to act on | Human reads the misleading case before trusting any importance ranking |
| Recommendation | Ranks blocks, proposes specific moves | Whether to approve, edit, or reject any specific move | **HARD STOP** — output is advisory only |
| Execution | Nothing — no integration to any real scheduling/payment system | Approves each move; is accountable for the outcome; must be a *named* person | `delegation_gate.approve_and_execute()` |

**Why the hard stop is non-negotiable here:** moving driver capacity commits a resource (driver labor), would in DoorDash's real operating model be implemented via incentive spend (money), and changes where a real person is steered to work. All three of the assignment's hard-stop triggers apply simultaneously.

**Real run, `python3 src/delegation_gate.py`:**
```
Attempt 1 -- no approver provided:
  BLOCKED as designed: BLOCKED: move Brooklyn -> Whistler, BC requires an explicit
  named human approver before it can execute. approved_by was not provided.

Attempt 2 -- named human approver provided:
  EXECUTED and logged: approved_by=Rohan Jauhari, at=2026-07-21T18:34:46.804074+00:00
```
The approval that *was* logged in the demo carries a note that, per §5's own verdict, this specific move should not actually be approved in a real deployment — the demo exists to prove the gate mechanics work (block → log with a named human and timestamp), not to endorse the move it executed.

---

## Uncertainty Communication

- **In the tool (§1):** every recommended move ships with a 90% confidence interval on both the donor and receiver block's pressure; 391 of 648 blocks are excluded from scoring entirely for having too little data to trust.
- **In explainability (§4):** the model's R² (0.175) is stated plainly as weak, not hidden behind a feature-importance plot that looks more authoritative than the model actually is.
- **Plain-language sentence a non-specialist should trust:** "This tool can tell you which delivery blocks *look* short on drivers this month, with a margin of error — it cannot yet tell you whether adding drivers there would actually help, and on the numbers in this run, the honest answer is probably not."
- **Where I would not trust this tool:** any block with fewer than 20 orders in the sampled month (391 of 648); any specific recommended move, until the "pressure" metric is revalidated against a direct strain measure, per §5's verdict.

---

## Attestation

- Recipe: `driver-capacity-reallocation-engine` v0.1.0
- By: Rohan Jauhari · 2026-07-21

### Tested

| Ran | Saw | Expected |
|---|---|---|
| `python3 src/run_all.py` (full pipeline, all 7 stages) | Exit code 0, all 7 stages printed real output, no errors/tracebacks | Runs cleanly end to end from a single command |
| `python3 src/gigo_gate.py` | 19,534/20,000 rows (97.7%) pass; 3 timestamp-order violations found, a defect an earlier cleaning pass missed | A checkable rejection breakdown, not a silent drop |
| `python3 src/engine.py` twice in a row | Identical recommendation output both times (fixed `random_state`/deterministic Poisson CI) | Deterministic, reproducible scoring |
| `python3 src/adversarial_test.py` — driver-ID collapse attack | Recommendation flips at 12/23 real drivers reported | A concrete, quantified break point, not "it might be gameable" |
| `python3 src/delegation_gate.py` — attempt execution with `approved_by=None` | `HardStopBlocked` raised, no log entry written | Deliberate break attempt: the gate must refuse without a named human |
| `python3 src/delegation_gate.py` — attempt execution with `approved_by="Rohan Jauhari"` | Executed and logged with timestamp | Gate permits execution only with an explicit approver |

### Did not test

- Whether the engine's recommendations would hold up against a second month of real data (only one month, September 2024, is available in this dataset).
- The hierarchical/partial-pooling fix for the bias-audit's sampling gap — named as the highest-leverage intervention point but not implemented (typed `[TODO: DEV]`).
- Whether region-level driver reassignment is operationally feasible at all (a driver's real willingness/ability to work a different region) — flagged in §1 as outside what this data can answer.
- Load/stress testing of the pipeline beyond 20,000 rows.

### Broke during testing, fixed

- `engine.py`'s uncertainty method broke twice during development: a naive order-level bootstrap and then a day-level cluster bootstrap both produced confidence intervals that excluded their own point estimate (a real bug, caught by inspecting a pressure=1.0 block whose CI was `[1.38, 1.83]`). Root cause: any resampling-with-replacement scheme applied to a distinct-count statistic is structurally biased upward. Replaced with a Poisson approximation on the order count, which fixed it and is now documented in the function's docstring, not silently patched over.
- `adversarial_test.py` raised `TypeError: Object of type bool is not JSON serializable` on first run — a numpy `bool_` from a pandas comparison, not a Python `bool`. Fixed by wrapping the comparison in `bool(...)` before storing it.

---

## Frictional Journal

See `report/frictional_journal.md` — prediction recorded before the causal analysis was run, reflection recorded after.

## AI Use Disclosure

See the block at the end of `report/frictional_journal.md`.
