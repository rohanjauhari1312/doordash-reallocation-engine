"""
Run the full Driver-Capacity Reallocation Engine pipeline end to end.

    python3 src/run_all.py

Runs, in order: GIGO gate -> reallocation recommendation -> bias audit ->
explainability -> causal analysis -> adversarial tests -> delegation/
hard-stop demo. Each stage prints its own real output and writes its
artifact to outputs/. This is the single entry point -- nothing here is a
notebook cell that only works if you already know the run order.
"""
import sys
import time

import gigo_gate
import engine
import bias_audit
import explainability
import causal_analysis
import adversarial_test
import delegation_gate


def section(title):
    print("\n" + "#" * 70)
    print(f"# {title}")
    print("#" * 70 + "\n")


def main():
    t0 = time.time()

    section("STAGE 1/7 -- GIGO GATE")
    gigo_gate.load_and_gate()

    section("STAGE 2/7 -- REALLOCATION RECOMMENDATION")
    engine.main()

    section("STAGE 3/7 -- BIAS AUDIT")
    bias_audit.main()

    section("STAGE 4/7 -- EXPLAINABILITY + CRITIQUE")
    explainability.main()

    section("STAGE 5/7 -- CAUSAL & COUNTERFACTUAL REASONING")
    causal_analysis.main()

    section("STAGE 6/7 -- ADVERSARIAL ROBUSTNESS")
    adversarial_test.main()

    section("STAGE 7/7 -- DELEGATION MAP + HARD-STOP GATE")
    delegation_gate.demo()

    print(f"\nDone in {time.time()-t0:.1f}s. All artifacts written to outputs/.")


if __name__ == "__main__":
    sys.exit(main())
