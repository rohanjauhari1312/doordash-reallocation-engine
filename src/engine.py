"""
Driver-Capacity Reallocation Engine
====================================
OBJECTIVE (plain sentence, required by the assignment):
  The engine recommends moving driver capacity from region x hour-of-day
  blocks with LOW orders-per-driver toward blocks with HIGH orders-per-driver,
  to reduce the average delivery-leg time (driver-at-restaurant -> delivered)
  across the network, under a fixed total driver pool.

WHAT THE OBJECTIVE LEAVES OUT (required):
  - Whether a driver can actually work a different region on short notice
    (drivers are people with home bases, not fungible units).
  - The cost of recruiting/incentivizing a driver into a new region, which
    may exceed the value of the delivery-time improvement.
  - Whether "high pressure" (few drivers per order) is actually CAUSED by
    driver scarcity, or by something reallocating capacity cannot fix
    (traffic, distance, restaurant prep bottlenecks). See causal_analysis.py
    -- this engine optimizes an OBSERVATIONAL correlation, not a proven
    interventional effect. That gap is the subject of the causal analysis,
    not swept under this engine's rug.
  - Equity across regions of very different size (see bias_audit.py).

Unit of the recommendation: "driver-equivalents" -- a proxy for the typical
number of distinct drivers observed active in that region-hour block across
the sampled month. Moving capacity means shifting incentive/scheduling
priority, not literally reassigning a named driver.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gigo_gate import load_and_gate

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
MIN_BLOCK_N = 20          # below this order count, confidence is too low to act on
BOOTSTRAP_ITERS = 1000
CI_LOW, CI_HIGH = 5, 95   # percentile bounds -> a 90% interval
TOP_K = 8                 # how many highest-pressure blocks to recommend receiving capacity
MAX_MOVE_FRACTION = 0.20  # cap: never recommend moving more than 20% of a donor block's drivers


def build_blocks(df: pd.DataFrame) -> pd.DataFrame:
    g = df[df["USABLE_FOR_DRIVER_METRICS"]].copy()
    blocks = (
        g.groupby(["DELIVERY_REGION", "ORDER_HOUR"])
        .agg(
            orders=("DRIVER_ID", "count"),
            distinct_drivers=("DRIVER_ID", "nunique"),
            avg_delivery_leg_min=("MINUTES_DELIVERY_LEG", "mean"),
            avg_prep_min=("MINUTES_RESTAURANT_PREP", "mean"),
            avg_tip=("TIP_AMOUNT", "mean"),
        )
        .reset_index()
    )
    blocks["pressure"] = blocks["orders"] / blocks["distinct_drivers"]
    return blocks, g


def bootstrap_pressure_ci(g: pd.DataFrame, region: str, hour: int, iters: int = BOOTSTRAP_ITERS):
    """90% interval on the orders-per-driver pressure statistic, via a Poisson
    approximation on the order COUNT (the numerator), holding the observed
    distinct-driver count fixed as the denominator.

    Two earlier versions of this function used bootstrap resampling and were
    both WRONG in the same way: any resampling-with-replacement scheme that
    recomputes nunique(driver_id) on the resampled draw is structurally
    biased upward, because resampling can only preserve or REDUCE diversity,
    never increase it (a repeated order or a repeated day just duplicates a
    driver ID that was already counted). Both versions produced a CI that
    excluded the point estimate entirely for a pressure=1.0 block -- a CI
    that doesn't contain its own point estimate is a bug, not a finding.
    Order arrivals are the actual random/count process here; driver count
    for an observed block is closer to a census than a sample, so a Poisson
    CI on the numerator (sqrt(n) scaling, standard for count data) avoids
    the distinct-count bias entirely. Real limitation this still leaves:
    driver count itself could differ in another month -- this interval does
    not capture that source of uncertainty (documented in the report)."""
    sub = g[(g["DELIVERY_REGION"] == region) & (g["ORDER_HOUR"] == hour)]
    n = len(sub)
    if n == 0:
        return None
    distinct = sub["DRIVER_ID"].nunique()
    z = 1.645  # 90% two-sided normal critical value
    se = np.sqrt(n)  # Poisson approx: Var(count) = count
    lo_orders = max(0.0, n - z * se)
    hi_orders = n + z * se
    lo = lo_orders / distinct if distinct > 0 else np.nan
    hi = hi_orders / distinct if distinct > 0 else np.nan
    return float(lo), float(hi), n


def recommend(blocks: pd.DataFrame, g: pd.DataFrame) -> dict:
    scored = blocks.copy()
    ci_lo, ci_hi, confident = [], [], []
    for _, row in scored.iterrows():
        result = bootstrap_pressure_ci(g, row["DELIVERY_REGION"], int(row["ORDER_HOUR"]))
        lo, hi, n = result
        ci_lo.append(lo)
        ci_hi.append(hi)
        confident.append(n >= MIN_BLOCK_N)
    scored["pressure_ci_low"] = ci_lo
    scored["pressure_ci_high"] = ci_hi
    scored["ci_width"] = scored["pressure_ci_high"] - scored["pressure_ci_low"]
    scored["confident"] = confident

    confident_blocks = scored[scored["confident"]].copy()

    receivers = confident_blocks.sort_values("pressure", ascending=False).head(TOP_K)
    donors = confident_blocks.sort_values("pressure", ascending=True).head(TOP_K)

    moves = []
    # simple greedy pairing: rank-match highest-pressure receivers to lowest-pressure donors
    donor_pool = donors.copy().reset_index(drop=True)
    donor_pool["remaining_movable"] = (donor_pool["distinct_drivers"] * MAX_MOVE_FRACTION).apply(np.floor)

    for _, recv in receivers.iterrows():
        # gap = how many more driver-equivalents would bring this block's pressure
        # down to the network median pressure among confident blocks
        median_pressure = confident_blocks["pressure"].median()
        target_drivers = recv["orders"] / median_pressure if median_pressure > 0 else recv["distinct_drivers"]
        need = max(0, int(np.ceil(target_drivers - recv["distinct_drivers"])))
        if need == 0:
            continue
        for i in donor_pool.index:
            if need == 0:
                break
            avail = int(donor_pool.at[i, "remaining_movable"])
            if avail <= 0:
                continue
            move_qty = min(avail, need)
            moves.append(
                {
                    "from_region": donor_pool.at[i, "DELIVERY_REGION"],
                    "from_hour": int(donor_pool.at[i, "ORDER_HOUR"]),
                    "from_pressure": round(float(donor_pool.at[i, "pressure"]), 2),
                    "to_region": recv["DELIVERY_REGION"],
                    "to_hour": int(recv["ORDER_HOUR"]),
                    "to_pressure": round(float(recv["pressure"]), 2),
                    "recommended_driver_equivalents": int(move_qty),
                    "to_block_ci_90": [round(recv["pressure_ci_low"], 2), round(recv["pressure_ci_high"], 2)],
                    "from_block_ci_90": [
                        round(float(donor_pool.at[i, "pressure_ci_low"]), 2),
                        round(float(donor_pool.at[i, "pressure_ci_high"]), 2),
                    ],
                }
            )
            donor_pool.at[i, "remaining_movable"] -= move_qty
            need -= move_qty

    result = {
        "objective": (
            "Move driver capacity from region-hour blocks with low orders-per-driver "
            "toward blocks with high orders-per-driver, to reduce average delivery-leg "
            "time under a fixed total driver pool."
        ),
        "objective_leaves_out": [
            "Whether a driver can actually relocate to another region on short notice.",
            "The cost of recruiting/incentivizing drivers into a new region.",
            "Whether high pressure is CAUSED by driver scarcity or by something capacity "
            "reallocation cannot fix (traffic, distance, prep bottlenecks) -- see causal_analysis.py.",
            "Equity across regions of very different baseline size -- see bias_audit.py.",
        ],
        "min_block_n_for_confidence": MIN_BLOCK_N,
        "total_blocks_scored": int(len(scored)),
        "blocks_below_confidence_threshold": int((~scored["confident"]).sum()),
        "network_median_pressure_confident_blocks": round(float(confident_blocks["pressure"].median()), 3),
        "recommended_moves": moves,
        "do_not_trust": (
            f"{int((~scored['confident']).sum())} of {len(scored)} region-hour blocks have fewer than "
            f"{MIN_BLOCK_N} orders in the sampled month. Their pressure estimates are not used for "
            f"recommendations -- the confidence interval is too wide to act on."
        ),
    }
    return result, scored


def main():
    df = load_and_gate(verbose=False)
    blocks, g = build_blocks(df)
    result, scored = recommend(blocks, g)

    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "recommendation.json", "w") as f:
        json.dump(result, f, indent=2)
    scored.to_csv(OUT_DIR / "block_pressure_scores.csv", index=False)

    print("RECOMMENDATION -- Driver-Capacity Reallocation Engine")
    print("=" * 60)
    print(f"Objective: {result['objective']}")
    print()
    print(f"Blocks scored: {result['total_blocks_scored']}")
    print(
        f"Blocks below confidence threshold (n<{MIN_BLOCK_N} orders): "
        f"{result['blocks_below_confidence_threshold']} -- excluded from recommendations"
    )
    print(f"Network median pressure (confident blocks): {result['network_median_pressure_confident_blocks']}")
    print()
    print(f"Recommended moves: {len(result['recommended_moves'])}")
    print("-" * 60)
    for m in result["recommended_moves"][:10]:
        print(
            f"  Move {m['recommended_driver_equivalents']:3d} driver-equivalents: "
            f"{m['from_region']} @ {m['from_hour']:02d}:00 (pressure {m['from_pressure']}, "
            f"CI {m['from_block_ci_90']}) -> {m['to_region']} @ {m['to_hour']:02d}:00 "
            f"(pressure {m['to_pressure']}, CI {m['to_block_ci_90']})"
        )
    if len(result["recommended_moves"]) > 10:
        print(f"  ... and {len(result['recommended_moves']) - 10} more (see outputs/recommendation.json)")
    print()
    print(f"do_not_trust: {result['do_not_trust']}")
    print()
    print(f"Wrote {OUT_DIR / 'recommendation.json'} and {OUT_DIR / 'block_pressure_scores.csv'}")


if __name__ == "__main__":
    main()
