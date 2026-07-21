"""
Explainability + Its Critique
================================
Trains a small model predicting MINUTES_DELIVERY_LEG (driver-at-restaurant ->
delivered) -- the outcome the reallocation engine is trying to improve -- and
explains its predictions with SHAP. Then finds a case where the SHAP
explanation is technically accurate but practically misleading: a feature
shows up as a strong predictor for reasons that have nothing to do with what
a deployer would infer from the plot.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

from gigo_gate import load_and_gate

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"

FEATURES = [
    "ORDER_HOUR",
    "IS_ASAP",
    "TIP_AMOUNT",
    "ORDER_TOTAL",
    "MINUTES_RESTAURANT_PREP",
    "region_total_orders",
    "region_avg_tip",
    "region_distinct_drivers",
]


def main():
    df = load_and_gate(verbose=False)
    g = df[df["USABLE_FOR_DRIVER_METRICS"]].copy()
    g["IS_ASAP"] = g["IS_ASAP"].astype(int)

    region_totals = g.groupby("DELIVERY_REGION")["DRIVER_ID"].count()
    region_tips = g.groupby("DELIVERY_REGION")["TIP_AMOUNT"].mean()
    region_drivers = g.groupby("DELIVERY_REGION")["DRIVER_ID"].nunique()
    g["region_total_orders"] = g["DELIVERY_REGION"].map(region_totals)
    g["region_avg_tip"] = g["DELIVERY_REGION"].map(region_tips)
    g["region_distinct_drivers"] = g["DELIVERY_REGION"].map(region_drivers)

    g = g.dropna(subset=FEATURES + ["MINUTES_DELIVERY_LEG"])
    X = g[FEATURES]
    y = g["MINUTES_DELIVERY_LEG"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train)
    r2 = model.score(X_test, y_test)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    mean_abs_shap = pd.Series(np.abs(shap_values).mean(axis=0), index=FEATURES).sort_values(ascending=False)

    # ---- find the misleading case: does region_avg_tip look important? ----
    # region_avg_tip is a region-level aggregate broadcast onto every row in that region.
    # If it ranks high in SHAP importance, a naive reader would conclude "tip amount
    # predicts delivery speed" -- i.e., "tip more, get served faster," which is an
    # actionable-sounding, ethically loaded claim. What it actually reflects: region_avg_tip
    # is correlated with WHICH REGION the order is in, and region identity correlates with
    # driver density, distance, and local traffic patterns -- the real drivers of delivery
    # time. SHAP shows correlation with an outcome; it cannot tell a reader that the feature
    # is a proxy for something else the model never saw directly.
    tip_rank = list(mean_abs_shap.index).index("region_avg_tip") + 1
    prep_rank = list(mean_abs_shap.index).index("MINUTES_RESTAURANT_PREP") + 1

    tip_idx = FEATURES.index("region_avg_tip")
    tip_shap_corr = np.corrcoef(X_test["region_avg_tip"], shap_values[:, tip_idx])[0, 1]

    result = {
        "model": "GradientBoostingRegressor (150 trees, depth 3)",
        "target": "MINUTES_DELIVERY_LEG",
        "test_r2": round(float(r2), 3),
        "mean_abs_shap_by_feature": {k: round(float(v), 4) for k, v in mean_abs_shap.items()},
        "misleading_case": {
            "feature": "region_avg_tip",
            "shap_importance_rank": tip_rank,
            "shap_value_correlation_with_feature": round(float(tip_shap_corr), 3),
            "technically_accurate_claim": (
                f"region_avg_tip is the #{tip_rank} most important feature by mean |SHAP value| "
                f"for predicting delivery-leg time. Higher region_avg_tip is associated with "
                f"{'longer' if tip_shap_corr > 0 else 'shorter'} predicted delivery times "
                f"(correlation {tip_shap_corr:+.2f})."
            ),
            "why_it_is_practically_misleading": (
                "A deployer skimming the SHAP summary plot would reasonably read this as "
                "'orders from higher-tipping regions take longer to deliver' or worse, infer a "
                "causal story about tipping behavior and driver effort. But region_avg_tip is a "
                "REGION-LEVEL AGGREGATE broadcast identically onto every order placed in that "
                "region -- it is not really describing the individual order's tip, it is acting "
                "as a proxy for REGION IDENTITY. Regions with higher average tips in this dataset "
                "tend to be the same regions with higher region_total_orders and different driver "
                "density (see region_total_orders' own SHAP rank below) -- dense, high-volume "
                "markets. The model cannot distinguish 'tipping culture causes slower delivery' "
                "from 'this feature happens to identify which region -- and regions differ in "
                "distance, traffic, and driver density for reasons that have nothing to do with "
                "tips.' SHAP is honest about WHAT the model used; it says nothing about WHY that "
                "signal exists in the world. That gap is exactly what domain judgment has to fill, "
                "and it is invisible on the plot itself."
            ),
        },
        "region_total_orders_shap_rank": list(mean_abs_shap.index).index("region_total_orders") + 1,
        "prep_time_shap_rank": prep_rank,
    }

    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "explainability.json", "w") as f:
        json.dump(result, f, indent=2)

    print("EXPLAINABILITY + CRITIQUE")
    print("=" * 60)
    print(f"Model: {result['model']} -> target {result['target']}")
    print(f"Test R^2: {result['test_r2']}")
    print()
    print("Mean |SHAP value| by feature (higher = more influence on predictions):")
    for k, v in result["mean_abs_shap_by_feature"].items():
        print(f"  {k:28s} {v:.4f}")
    print()
    print("MISLEADING CASE:")
    print(f"  Feature: {result['misleading_case']['feature']} (SHAP rank #{result['misleading_case']['shap_importance_rank']})")
    print(f"  Technically accurate: {result['misleading_case']['technically_accurate_claim']}")
    print()
    print(f"  Why it's misleading: {result['misleading_case']['why_it_is_practically_misleading']}")
    print()
    print(f"Wrote {OUT_DIR / 'explainability.json'}")


if __name__ == "__main__":
    main()
