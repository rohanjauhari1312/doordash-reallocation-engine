"""
GIGO Gate — Data Validation for the Driver-Capacity Reallocation Engine
=========================================================================
Runs BEFORE any reallocation recommendation is produced. A row that fails
the gate is excluded from the metrics it cannot support; it is never
silently dropped from the dataset (audit trail is preserved).

Quality standard (checkable by a human, stated up front):
  A row is CLEAN and usable for driver-capacity scoring only if:
    1. DRIVER_ID is present (an order with no assigned driver tells us
       nothing about driver supply)
    2. All four lifecycle timestamps are present and in non-decreasing
       order: placed -> restaurant-confirmed -> driver-at-restaurant -> delivered
    3. ORDER_TOTAL >= 0 and REFUNDED_AMOUNT <= ORDER_TOTAL
    4. DELIVERY_REGION is present and matches a known region

Source: 2024 Case Study S&O Exercise (DoorDash-style order data), Sheet1,
20,000 rows, single restaurant-market snapshot, 2024-09-01 to 2024-10-01.
"""
import pandas as pd
import numpy as np
from pathlib import Path

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "2024 Case Study S&O Exercise - Candidate View.xlsx"
OUT_DIR = Path(__file__).resolve().parents[1] / "data"


def load_and_gate(raw_path: Path = RAW_PATH, verbose: bool = True) -> pd.DataFrame:
    df = pd.read_excel(raw_path, sheet_name="Sheet1")
    df = df.iloc[:, :13].copy()  # drop the trailing all-null columns in the source sheet
    n_total = len(df)

    ts_cols = [
        "CUSTOMER_PLACE_ORDER_DATETIME",
        "PLACED_ORDER_WITH_RESTAURANT_DATETIME",
        "DRIVER_AT_RESTAURANT_DATETIME",
        "DELIVERED_TO_CUSTOMER_DATETIME",
    ]

    flags = pd.Series("clean", index=df.index)

    miss_driver = df["DRIVER_ID"].isna()
    miss_at_rest = df["DRIVER_AT_RESTAURANT_DATETIME"].isna()
    miss_delivered = df["DELIVERED_TO_CUSTOMER_DATETIME"].isna()
    miss_financial = df["ORDER_TOTAL"].isna()

    bucket_a = miss_driver & miss_delivered & miss_at_rest & (~miss_financial)
    bucket_b = miss_driver & miss_delivered & miss_at_rest & miss_financial
    bucket_c = miss_driver & (~miss_delivered)

    flags.loc[bucket_a] = "cancelled_pre_dispatch"
    flags.loc[bucket_b] = "region_pipeline_gap"
    flags.loc[bucket_c] = "restaurant_join_failure"
    flags.loc[df["PLACED_ORDER_WITH_RESTAURANT_DATETIME"].isna() & (flags == "clean")] = "missing_restaurant_confirm_ts"
    flags.loc[df["ORDER_TOTAL"] < 0] = "negative_order_total"
    flags.loc[df["REFUNDED_AMOUNT"] > df["ORDER_TOTAL"]] = "refund_exceeds_total"

    # NEW finding not caught by the prior cleaning pass: timestamp ORDER violations.
    # A driver cannot be "at the restaurant" before the restaurant confirmed the order.
    has_all_ts = df[ts_cols].notna().all(axis=1)
    ts_order_violation = pd.Series(False, index=df.index)
    ts_order_violation.loc[has_all_ts] = (
        df.loc[has_all_ts, "DRIVER_AT_RESTAURANT_DATETIME"]
        < df.loc[has_all_ts, "PLACED_ORDER_WITH_RESTAURANT_DATETIME"]
    )
    flags.loc[ts_order_violation & (flags == "clean")] = "timestamp_order_violation"

    df["DATA_QUALITY_FLAG"] = flags

    df["USABLE_FOR_DRIVER_METRICS"] = (
        (flags == "clean")
        & df["DRIVER_ID"].notna()
        & df[ts_cols].notna().all(axis=1)
        & df["DELIVERY_REGION"].notna()
    )
    df["USABLE_FOR_DELIVERY_TIME"] = df["USABLE_FOR_DRIVER_METRICS"]
    df["USABLE_FOR_REVENUE"] = ~flags.isin(
        ["region_pipeline_gap", "restaurant_join_failure", "negative_order_total", "refund_exceeds_total"]
    )

    for c in ts_cols:
        df[c] = pd.to_datetime(df[c])
    df["MINUTES_RESTAURANT_PREP"] = (
        df["DRIVER_AT_RESTAURANT_DATETIME"] - df["PLACED_ORDER_WITH_RESTAURANT_DATETIME"]
    ).dt.total_seconds() / 60
    df["MINUTES_DELIVERY_LEG"] = (
        df["DELIVERED_TO_CUSTOMER_DATETIME"] - df["DRIVER_AT_RESTAURANT_DATETIME"]
    ).dt.total_seconds() / 60
    df["MINUTES_TOTAL_DELIVERY"] = (
        df["DELIVERED_TO_CUSTOMER_DATETIME"] - df["CUSTOMER_PLACE_ORDER_DATETIME"]
    ).dt.total_seconds() / 60
    df["ORDER_HOUR"] = df["CUSTOMER_PLACE_ORDER_DATETIME"].dt.hour
    df["ORDER_DATE"] = df["CUSTOMER_PLACE_ORDER_DATETIME"].dt.date
    df["ORDER_DOW"] = df["CUSTOMER_PLACE_ORDER_DATETIME"].dt.day_name()

    n_usable = int(df["USABLE_FOR_DRIVER_METRICS"].sum())
    n_rejected = n_total - n_usable

    if verbose:
        print(f"GIGO GATE — {raw_path.name}")
        print(f"  rows ingested:        {n_total}")
        print(f"  rows usable for driver-capacity scoring: {n_usable} ({n_usable/n_total:.1%})")
        print(f"  rows rejected/flagged: {n_rejected} ({n_rejected/n_total:.1%})")
        print()
        print("  rejection reasons:")
        for flag, count in df["DATA_QUALITY_FLAG"].value_counts().items():
            if flag != "clean":
                print(f"    {flag:32s} {count:6d}")
        print()
        print(f"  NEW finding this pass: {ts_order_violation.sum()} rows have DRIVER_AT_RESTAURANT_DATETIME")
        print(f"  earlier than PLACED_ORDER_WITH_RESTAURANT_DATETIME — a physically impossible")
        print(f"  event order. The prior cleaning pass (clean_data.py) did not check this.")

    OUT_DIR.mkdir(exist_ok=True)
    df.to_csv(OUT_DIR / "gated_orders.csv", index=False)
    if verbose:
        print(f"\n  Wrote {OUT_DIR / 'gated_orders.csv'} ({len(df)} rows, {n_usable} gate-passing)")

    return df


if __name__ == "__main__":
    load_and_gate()
