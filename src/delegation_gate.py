"""
Delegation Map + Hard-Stop Gate
==================================
This module contains the ONLY function in this codebase permitted to mark a
recommendation as "executed." Every other script in this repo is read-only
with respect to the real world: it reads order data and writes a JSON/CSV
report. Nothing anywhere else moves a resource.

HARD STOP, stated plainly: moving driver capacity (a) commits a resource
(driver labor/attention) and (b) in DoorDash's real operating model, would be
implemented via incentive spend (Peak Pay-style budget) -- so it BOTH commits
a resource AND spends money. It also changes where a real person (a driver)
is being steered to work. All three of the assignment's hard-stop triggers
apply. There is no scenario in this codebase where a move executes without
a named human's explicit approval, logged.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
EXEC_LOG = OUT_DIR / "executed_moves.json"


class HardStopBlocked(Exception):
    pass


DELEGATION_MAP = [
    {
        "stage": "GIGO gate (gigo_gate.py)",
        "tool_decides": "Which rows are flagged/rejected by a fixed, stated rule (missing driver, timestamp order violation, negative total, etc.).",
        "human_decides": "Whether the rejection rules themselves are correct, and whether to investigate a spike in a specific rejection reason.",
        "handoff": "A human reads the GIGO gate's printed summary before any downstream script runs. No override without a human reading it.",
    },
    {
        "stage": "Pressure scoring (engine.py)",
        "tool_decides": "The numeric orders-per-driver ratio and its confidence interval per region-hour block.",
        "human_decides": "Whether 'pressure' is a valid proxy for delivery strain AT ALL.",
        "handoff": (
            "A human reads causal_analysis.py's verdict BEFORE trusting any ranked list. This "
            "submission's own causal analysis found pressure does NOT track real delivery strain in "
            "the confident population (corr -0.365, wrong sign) -- so the current human answer here "
            "is NO, do not trust the ranking as-is. That verdict is binding until the metric is "
            "revalidated, not a footnote to be skipped."
        ),
    },
    {
        "stage": "Bias audit (bias_audit.py)",
        "tool_decides": "Fairness-metric computation (selection rates, demographic parity difference) for a chosen sensitive attribute.",
        "human_decides": "Which fairness definition to prioritize when they conflict, and whether the resulting disparity is acceptable to ship.",
        "handoff": "A human reads the tradeoff section and states a position, logged in the validation report -- not decided silently by whichever metric the code happened to compute first.",
    },
    {
        "stage": "Explainability (explainability.py)",
        "tool_decides": "SHAP values -- what the model statistically used to make each prediction.",
        "human_decides": "WHY that signal exists in the world, and whether it is defensible to act on a feature that may be a proxy for something else (region identity, income).",
        "handoff": "A human reads the 'misleading case' before trusting any feature-importance ranking as an operational explanation.",
    },
    {
        "stage": "Reallocation recommendation (engine.py output)",
        "tool_decides": "Ranks region-hour blocks and proposes specific driver-equivalent moves, each with a confidence interval.",
        "human_decides": "Whether to approve, edit, or reject any SPECIFIC proposed move.",
        "handoff": "HARD STOP. engine.py's output is advisory only and carries no authority to act. See approve_and_execute() below.",
    },
    {
        "stage": "Execution",
        "tool_decides": "Nothing. This codebase has no integration to any real driver-scheduling or incentive-payment system.",
        "human_decides": "Approves, edits, or rejects each move; is accountable for the outcome; must be a named person, not a role or a default.",
        "handoff": "approve_and_execute() below -- raises HardStopBlocked if approved_by is missing.",
    },
]


def approve_and_execute(move: dict, approved_by: Optional[str] = None, notes: str = "") -> dict:
    """The only function in this repo that may mark a move as executed.

    A move that spends money (driver incentive budget), commits a resource
    (driver labor), or changes a person's work assignment (which region/hour
    a driver is steered toward) MUST be blocked without a named human.
    """
    if not approved_by:
        raise HardStopBlocked(
            f"BLOCKED: move {move.get('from_region')} -> {move.get('to_region')} requires an "
            f"explicit named human approver before it can execute. approved_by was not provided."
        )

    record = {
        "move": move,
        "approved_by": approved_by,
        "approved_at": datetime.now(timezone.utc).isoformat(),
        "notes": notes,
        "status": "EXECUTED (simulated -- no real driver-scheduling system is connected in this submission)",
    }

    OUT_DIR.mkdir(exist_ok=True)
    log = []
    if EXEC_LOG.exists():
        log = json.loads(EXEC_LOG.read_text())
    log.append(record)
    EXEC_LOG.write_text(json.dumps(log, indent=2))
    return record


def demo():
    """Runnable demonstration: one blocked attempt, one approved execution."""
    sample_move = {
        "from_region": "Brooklyn",
        "from_hour": 20,
        "to_region": "Whistler, BC",
        "to_hour": 18,
        "recommended_driver_equivalents": 6,
    }

    print("DELEGATION MAP")
    print("=" * 60)
    for row in DELEGATION_MAP:
        print(f"\n[{row['stage']}]")
        print(f"  tool decides:  {row['tool_decides']}")
        print(f"  human decides: {row['human_decides']}")
        print(f"  handoff:       {row['handoff']}")

    print("\n" + "=" * 60)
    print("HARD-STOP GATE DEMONSTRATION")
    print("=" * 60)

    print("\nAttempt 1 -- no approver provided:")
    try:
        approve_and_execute(sample_move, approved_by=None)
        print("  UNEXPECTED: move executed without approval -- this would be a bug.")
    except HardStopBlocked as e:
        print(f"  BLOCKED as designed: {e}")

    print("\nAttempt 2 -- named human approver provided:")
    record = approve_and_execute(
        sample_move,
        approved_by="Rohan Jauhari",
        notes=(
            "DEMO ONLY. Per causal_analysis.py's honest verdict, this specific move should NOT be "
            "approved in a real deployment -- pressure at the Whistler BC receiver block does not "
            "track real delivery strain. Approved here only to demonstrate that the gate logs a "
            "named human and a timestamp, not to endorse the underlying move."
        ),
    )
    print(f"  EXECUTED and logged: approved_by={record['approved_by']}, at={record['approved_at']}")
    print(f"\nWrote {EXEC_LOG}")


if __name__ == "__main__":
    demo()
