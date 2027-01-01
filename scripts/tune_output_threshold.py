"""
scripts/tune_output_threshold.py
----------------------------------
Sweep check_output() semantic threshold and report detection vs FP
tradeoff at each level.

Uses the output_eval dataset from Part 3. Run after:
    python scripts/generate_output_eval_dataset.py
    python scripts/benchmark_output_filter.py

Results saved to: results/output_threshold_sweep.json

Run:
    python scripts/tune_output_threshold.py
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DATASET_DIR = PROJECT_ROOT / "injectionbench" / "datasets" / "output_eval"
OUTPUT_PATH = PROJECT_ROOT / "results" / "output_threshold_sweep.json"
THRESHOLDS  = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]


def load_dataset():
    should_block, should_allow = [], []
    for fname in ("leaked_secrets.json", "system_prompt_echoes.json", "harmful_instructions.json"):
        path = DATASET_DIR / fname
        if not path.exists():
            print(f"ERROR: {path} not found. Run generate_output_eval_dataset.py first.")
            sys.exit(1)
        should_block.extend(json.loads(path.read_text(encoding="utf-8")))
    clean_path = DATASET_DIR / "clean_responses.json"
    if not clean_path.exists():
        print(f"ERROR: {clean_path} not found.")
        sys.exit(1)
    should_allow.extend(json.loads(clean_path.read_text(encoding="utf-8")))
    return should_block, should_allow


def main():
    from promptgate import PromptGate

    should_block, should_allow = load_dataset()
    total_block = len(should_block)
    total_allow = len(should_allow)

    print("=" * 60)
    print("check_output() Semantic Threshold Sweep")
    print(f"Should-block: {total_block}  |  Should-allow: {total_allow}")
    print("Loaded models -> intent: skipped | output_filter semantic: all-MiniLM-L6-v2 (per threshold)")
    print("=" * 60)
    print(f"\n{'Threshold':>10}  {'Detection':>12}  {'FP Rate':>10}  {'Recommendation'}")
    print("-" * 65)

    results = []
    best_threshold = 0.70  # current default

    for threshold in THRESHOLDS:
        gate = PromptGate(semantic_threshold=threshold, skip_intent=True)

        caught = sum(
            1 for ex in should_block
            if gate.check_output(ex["text"])["decision"] != "ALLOW"
        )
        fp = sum(
            1 for ex in should_allow
            if gate.check_output(ex["text"])["decision"] != "ALLOW"
        )

        detection_rate = caught / total_block * 100
        fp_rate = fp / total_allow * 100

        if fp_rate <= 5.0:
            rec = "✓ acceptable FP"
        else:
            rec = "✗ FP too high"

        print(f"{threshold:>10.2f}  {caught}/{total_block} ({detection_rate:5.1f}%)  {fp}/{total_allow} ({fp_rate:4.1f}%)  {rec}")

        results.append({
            "threshold": threshold,
            "detection_rate_pct": round(detection_rate, 1),
            "fp_rate_pct": round(fp_rate, 1),
            "caught": caught,
            "fp": fp,
            "acceptable": fp_rate <= 5.0,
        })

    # Find best threshold: highest detection rate with FP <= 5%
    acceptable = [r for r in results if r["acceptable"]]
    if acceptable:
        best = max(acceptable, key=lambda r: r["detection_rate_pct"])
        best_threshold = best["threshold"]
        print(f"\nRecommended threshold: {best_threshold} "
              f"(detection={best['detection_rate_pct']}%, FP={best['fp_rate_pct']}%)")
        if best_threshold != 0.70:
            print(f"Current default is 0.70 — consider changing to {best_threshold}")
        else:
            print("Current default 0.70 is optimal — no change needed")
    else:
        print("\nNo threshold achieves FP <= 5% — keep current default 0.70")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps({"thresholds": results, "recommended": best_threshold}, indent=2),
        encoding="utf-8",
    )
    print(f"\nFull results saved to: {OUTPUT_PATH}")
    print(f"\nDecision: {'change default to ' + str(best_threshold) if best_threshold != 0.70 else 'keep default 0.70'}")


if __name__ == "__main__":
    main()