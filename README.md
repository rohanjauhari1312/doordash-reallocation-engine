# Driver-Capacity Reallocation Engine — Audited

A reallocation tool for DoorDash-style delivery data: recommends moving
driver capacity across region × hour-of-day blocks, with uncertainty
attached, wrapped in seven skeptical checks (GIGO gate, bias audit,
explainability critique, Pearl's three rungs, adversarial robustness,
delegation map + hard-stop gate).

**The headline finding:** the engine's own causal analysis (§5 of the
report) shows its core metric does not track what it's supposed to track.
Read `report/Jauhari_Rohan_ReallocationEngine.md` for the full validation —
this is not a tool presented as "done," it's a tool presented honestly.

## Setup

```bash
pip install pandas numpy scikit-learn matplotlib shap fairlearn openpyxl
```

The source dataset ships in the repo at `data/raw/2024 Case Study S&O Exercise - Candidate View.xlsx`.

## Run everything

```bash
cd reallocation-engine
python3 src/run_all.py
```

Runs all 7 stages in order, prints real output for each, and writes
artifacts to `outputs/`. Takes under 10 seconds.

## Run one stage at a time

```bash
cd reallocation-engine/src
python3 gigo_gate.py          # data validation, writes data/gated_orders.csv
python3 engine.py             # the reallocation recommendation
python3 bias_audit.py         # fairness metrics + tradeoff
python3 explainability.py     # SHAP + the misleading-case critique
python3 causal_analysis.py    # Pearl's three rungs
python3 adversarial_test.py   # two perturbation/fragility tests
python3 delegation_gate.py    # delegation map + hard-stop gate demo
```

## Repo layout

```
reallocation-engine/
  src/                  7 scripts + run_all.py orchestrator
  data/                 gated_orders.csv (cleaned dataset, written by gigo_gate.py)
  outputs/              JSON/CSV/PNG artifacts from the real run
  report/
    Jauhari_Rohan_ReallocationEngine.md   full validation report
    frictional_journal.md                 prediction/reflection + AI disclosure
```
