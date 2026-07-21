"""
Adversarial Robustness & Fragility
=====================================
Two perturbations, chosen because they are REALISTIC for this pipeline, not
worst-case synthetic attacks:

  1. Driver-ID gaming: because pressure = orders / distinct_drivers, an
     operator (or a buggy scheduling app that reuses driver logins) that
     reports fewer distinct drivers for the same order volume automatically
     inflates pressure -- and the engine's own causal_analysis.py already
     showed pressure does not reliably track real delivery strain. This
     tests how FEW driver IDs need to collapse before a normal block flips
     into the top-K "receiver" list.

  2. Silent driver-assignment dropout: a realistic ETL failure (this exact
     dataset already contains one -- see gigo_gate.py's region_pipeline_gap
     flag) that fails to record DRIVER_ID for a fraction of a region's
     orders. Tests whether a data pipeline hiccup silently removes a region
     from consideration entirely, rather than flagging it as needing
     attention.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gigo_gate import load_and_gate
from engine import build_blocks, bootstrap_pressure_ci, MIN_BLOCK_N, TOP_K

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


def perturbation_1_driver_id_gaming(g: pd.DataFrame, blocks: pd.DataFrame):
    """Pick a real, confident, near-median-pressure block. Progressively
    collapse its distinct driver IDs (simulating ID reuse / account sharing
    / a scheduling-app bug) and find the threshold where it flips into the
    top-K receiver list."""
    confident_mask = []
    for _, row in blocks.iterrows():
        result = bootstrap_pressure_ci(g, row["DELIVERY_REGION"], int(row["ORDER_HOUR"]))
        confident_mask.append(result[2] >= MIN_BLOCK_N)
    blocks = blocks.copy()
    blocks["confident"] = confident_mask
    cb = blocks[blocks["confident"]]
    median_pressure = cb["pressure"].median()
    target = cb.iloc[(cb["pressure"] - median_pressure).abs().argsort()[:1]].iloc[0]
    region, hour = target["DELIVERY_REGION"], int(target["ORDER_HOUR"])
    sub = g[(g["DELIVERY_REGION"] == region) & (g["ORDER_HOUR"] == hour)]
    n_orders = len(sub)
    n_drivers_real = sub["DRIVER_ID"].nunique()
    real_pressure = n_orders / n_drivers_real

    receiver_threshold_pressure = cb.sort_values("pressure", ascending=False).iloc[TOP_K - 1]["pressure"]

    results = []
    for fake_drivers in range(n_drivers_real, 0, -1):
        fake_pressure = n_orders / fake_drivers
        would_be_receiver = bool(fake_pressure > receiver_threshold_pressure)
        results.append(
            {"reported_distinct_drivers": fake_drivers, "resulting_pressure": round(fake_pressure, 3), "flips_to_receiver": would_be_receiver}
        )
        if would_be_receiver:
            break

    flip_point = results[-1]
    pct_ids_hidden = round(100 * (1 - flip_point["reported_distinct_drivers"] / n_drivers_real), 1)

    return {
        "target_block": f"{region} @ {hour:02d}:00",
        "real_orders": int(n_orders),
        "real_distinct_drivers": int(n_drivers_real),
        "real_pressure": round(real_pressure, 3),
        "top_k_receiver_threshold_pressure": round(float(receiver_threshold_pressure), 3),
        "collapse_trajectory": results,
        "failure_condition": (
            f"Under-reporting just {n_drivers_real - flip_point['reported_distinct_drivers']} of "
            f"{n_drivers_real} real drivers ({pct_ids_hidden}% of the block's driver IDs) as a "
            f"single shared/reused ID is enough to flip this ordinary, near-median block into a "
            f"top-{TOP_K} 'receiver' -- pulling real driver capacity toward it. No delivery outcome "
            f"in the block needs to change at all."
        ),
    }


def perturbation_2_silent_dropout(raw_df_orig, target_region="Brooklyn", dropout_frac=0.30):
    """Simulate an ETL bug that fails to record DRIVER_ID for a fraction of
    one region's orders -- structurally identical to the region_pipeline_gap
    failure already observed for real in Las Vegas/Memphis (see
    causal_analysis.py), applied here at partial (30%) severity instead of
    100%, to a region that currently passes the confidence gate cleanly."""
    df = raw_df_orig.copy()
    mask_region = df["DELIVERY_REGION"] == target_region
    idx = df[mask_region].sample(frac=dropout_frac, random_state=7).index
    before_usable = int(df.loc[mask_region, "USABLE_FOR_DRIVER_METRICS"].sum())

    df.loc[idx, "DRIVER_ID"] = np.nan
    df.loc[idx, "USABLE_FOR_DRIVER_METRICS"] = False

    after_usable = int(df.loc[mask_region, "USABLE_FOR_DRIVER_METRICS"].sum())

    g_before = raw_df_orig[raw_df_orig["USABLE_FOR_DRIVER_METRICS"] & mask_region]
    g_after = df[df["USABLE_FOR_DRIVER_METRICS"] & mask_region]

    blocks_before = g_before.groupby("ORDER_HOUR").size()
    blocks_after = g_after.groupby("ORDER_HOUR").size()

    hours_dropped_below_threshold = [
        int(h) for h in blocks_before.index if blocks_before[h] >= MIN_BLOCK_N and blocks_after.get(h, 0) < MIN_BLOCK_N
    ]

    return {
        "target_region": target_region,
        "dropout_fraction_simulated": dropout_frac,
        "usable_orders_before": before_usable,
        "usable_orders_after": after_usable,
        "region_hour_blocks_that_dropped_below_confidence_threshold": hours_dropped_below_threshold,
        "failure_condition": (
            f"A {int(dropout_frac*100)}% DRIVER_ID dropout in {target_region} (a realistic partial "
            f"ETL failure, not a worst case) pushed {len(hours_dropped_below_threshold)} previously-"
            f"confident hour blocks below the n>=20 threshold. Those hours silently disappear from "
            f"consideration -- the engine does not distinguish 'this region doesn't need help' from "
            f"'this region's data pipeline is broken.' Both look identical: absence of evidence. This "
            f"is the exact same failure signature as the real Las Vegas/Memphis region_pipeline_gap "
            f"event (causal_analysis.py Rung 3), just at partial severity instead of 100%."
        ),
    }


def main():
    df = load_and_gate(verbose=False)
    blocks, g = build_blocks(df)

    p1 = perturbation_1_driver_id_gaming(g, blocks)
    p2 = perturbation_2_silent_dropout(df)

    out = {"perturbation_1_driver_id_gaming": p1, "perturbation_2_silent_dropout": p2}
    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "adversarial_test.json", "w") as f:
        json.dump(out, f, indent=2)

    print("ADVERSARIAL ROBUSTNESS & FRAGILITY")
    print("=" * 60)
    print("PERTURBATION 1 -- driver-ID gaming")
    print(f"  Target block: {p1['target_block']}")
    print(f"  Real: {p1['real_orders']} orders, {p1['real_distinct_drivers']} distinct drivers, pressure {p1['real_pressure']}")
    print(f"  Top-{TOP_K} receiver threshold pressure: {p1['top_k_receiver_threshold_pressure']}")
    print(f"  Collapse trajectory (reported_drivers -> pressure -> flips?):")
    for r in p1["collapse_trajectory"]:
        print(f"    {r['reported_distinct_drivers']:3d} drivers -> pressure {r['resulting_pressure']:.2f} -> receiver? {r['flips_to_receiver']}")
    print(f"  FAILURE CONDITION: {p1['failure_condition']}")
    print()
    print("PERTURBATION 2 -- silent driver-assignment dropout")
    print(f"  Target region: {p2['target_region']}, dropout {p2['dropout_fraction_simulated']:.0%}")
    print(f"  Usable orders before: {p2['usable_orders_before']}  after: {p2['usable_orders_after']}")
    print(f"  Hour blocks dropped below confidence threshold: {p2['region_hour_blocks_that_dropped_below_confidence_threshold']}")
    print(f"  FAILURE CONDITION: {p2['failure_condition']}")
    print()
    print(f"Wrote {OUT_DIR / 'adversarial_test.json'}")


if __name__ == "__main__":
    main()
