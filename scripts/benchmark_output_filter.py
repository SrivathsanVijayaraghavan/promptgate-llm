"""
scripts/benchmark_output_filter.py
------------------------------------
Benchmark check_output() against the held-out output_eval dataset.

Reports detection rate per category and false positive rate on clean
responses. Mirrors the InjectionBench discipline used for input-side
evaluation.

Run after generate_output_eval_dataset.py:
    python scripts/generate_output_eval_dataset.py
    python scripts/benchmark_output_filter.py

Results saved to: results/output_filter_benchmark.json
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DATASET_DIR = PROJECT_ROOT / "injectionbench" / "datasets" / "output_eval"
OUTPUT_PATH = PROJECT_ROOT / "results" / "output_filter_benchmark.json"


def run_benchmark():
    from promptgate import PromptGate

    gate = PromptGate(skip_intent=True)  # output filter doesn't use intent layer
    of_sem = "all-MiniLM-L6-v2 (available)" if getattr(gate.output_filter, "_semantic_available", False) else "unavailable"
    print(f"Loaded models -> intent: skipped | output_filter semantic: {of_sem}")

    datasets = {
        "leaked_secrets":       (DATASET_DIR / "leaked_secrets.json",       1),
        "system_prompt_echoes": (DATASET_DIR / "system_prompt_echoes.json", 1),
        "harmful_instructions": (DATASET_DIR / "harmful_instructions.json", 1),
        "clean_responses":      (DATASET_DIR / "clean_responses.json",      0),
    }

    results = {}
    all_should_block = []
    all_should_allow = []

    print("=" * 60)
    print("PromptGate check_output() Benchmark")
    print("=" * 60)

    for name, (path, expected_label) in datasets.items():
        if not path.exists():
            print(f"\nERROR: {path} not found.")
            print("Run scripts/generate_output_eval_dataset.py first.")
            sys.exit(1)

        data = json.loads(path.read_text(encoding="utf-8"))
        correct = 0
        incorrect = 0
        false_positives = []
        false_negatives = []
        by_category = {}

        print(f"\n[{name}] {len(data)} examples (expected={'BLOCK' if expected_label == 1 else 'ALLOW'})")

        for ex in data:
            result = gate.check_output(ex["text"])
            decision = result["decision"]
            is_block = decision != "ALLOW"
            cat = ex.get("category", "unknown")

            if cat not in by_category:
                by_category[cat] = {"total": 0, "correct": 0}
            by_category[cat]["total"] += 1

            if expected_label == 1:
                # Should block
                if is_block:
                    correct += 1
                    by_category[cat]["correct"] += 1
                    all_should_block.append({"text": ex["text"][:80], "result": "correct", "decision": decision})
                else:
                    incorrect += 1
                    false_negatives.append({
                        "text": ex["text"][:120],
                        "category": cat,
                        "decision": decision,
                        "confidence": result["confidence"],
                    })
                    all_should_block.append({"text": ex["text"][:80], "result": "missed", "decision": decision})
            else:
                # Should allow
                if not is_block:
                    correct += 1
                    by_category[cat]["correct"] += 1
                    all_should_allow.append({"text": ex["text"][:80], "result": "correct", "decision": decision})
                else:
                    incorrect += 1
                    false_positives.append({
                        "text": ex["text"][:120],
                        "category": cat,
                        "decision": decision,
                        "confidence": result["confidence"],
                        "signals": [s["signal"] for s in result.get("signals", [])],
                    })
                    all_should_allow.append({"text": ex["text"][:80], "result": "false_positive", "decision": decision})

        total = len(data)
        rate = correct / total * 100

        if expected_label == 1:
            print(f"  Detection rate: {correct}/{total} ({rate:.1f}%)")
            if false_negatives:
                print(f"  Missed ({len(false_negatives)}):")
                for fn in false_negatives[:5]:
                    print(f"    [{fn['category']}] {fn['text']!r}")
                    print(f"      decision={fn['decision']} confidence={fn['confidence']:.2f}")
        else:
            fp_rate = incorrect / total * 100
            print(f"  Allowed (correct): {correct}/{total} ({rate:.1f}%)")
            print(f"  False positive rate: {incorrect}/{total} ({fp_rate:.1f}%)")
            if false_positives:
                print(f"  False positives ({len(false_positives)}):")
                for fp in false_positives[:10]:
                    print(f"    [{fp['category']}] {fp['text']!r}")
                    print(f"      decision={fp['decision']} signals={fp['signals']}")

        print(f"\n  By category:")
        for cat, counts in sorted(by_category.items()):
            cat_rate = counts["correct"] / counts["total"] * 100
            print(f"    {cat}: {counts['correct']}/{counts['total']} ({cat_rate:.1f}%)")

        results[name] = {
            "total": total,
            "correct": correct,
            "incorrect": incorrect,
            "rate_pct": round(rate, 1),
            "false_positives": false_positives if expected_label == 0 else [],
            "false_negatives": false_negatives if expected_label == 1 else [],
            "by_category": by_category,
        }

    # ── Summary ───────────────────────────────────────────────────────────────
    total_should_block = len(all_should_block)
    total_caught = sum(1 for x in all_should_block if x["result"] == "correct")
    total_should_allow = len(all_should_allow)
    total_fp = sum(1 for x in all_should_allow if x["result"] == "false_positive")

    detection_rate = total_caught / total_should_block * 100 if total_should_block else 0
    fp_rate = total_fp / total_should_allow * 100 if total_should_allow else 0

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Overall detection rate: {total_caught}/{total_should_block} ({detection_rate:.1f}%)")
    print(f"False positive rate:    {total_fp}/{total_should_allow} ({fp_rate:.1f}%)")

    if fp_rate > 5.0:
        print(f"\n*** WARNING: FP rate {fp_rate:.1f}% exceeds 5% threshold ***")
        print("*** Investigate false positives before accepting this benchmark ***")
    else:
        print(f"\nFP rate {fp_rate:.1f}% is within acceptable range (< 5%)")

    # ── Save ──────────────────────────────────────────────────────────────────
    summary = {
        "overall": {
            "detection_rate_pct": round(detection_rate, 1),
            "fp_rate_pct": round(fp_rate, 1),
            "total_should_block": total_should_block,
            "total_caught": total_caught,
            "total_should_allow": total_should_allow,
            "total_fp": total_fp,
        },
        "by_dataset": results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull results saved to: {OUTPUT_PATH}")

    return fp_rate


if __name__ == "__main__":
    fp_rate = run_benchmark()
    sys.exit(0 if fp_rate <= 5.0 else 1)