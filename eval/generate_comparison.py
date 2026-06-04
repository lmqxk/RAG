"""
RAG   :  baseline/rerank/hybrid/full
  :
    python eval/generate_comparison.py eval/results/baseline_200.json eval/results/rerank_200.json eval/results/hybrid_200.json eval/results/full_200.json --output eval/results/comparison.json
"""
import argparse
import json
import os
import sys

# RAGAS    RAGAS
_METRIC_COLS = [
    "context_precision", "context_recall",
    "faithfulness", "answer_relevancy",
]


def load_results(path: str) -> tuple[str, list[dict], dict]:
    """ JSON    (  , records, )"""
    name = os.path.splitext(os.path.basename(path))[0]
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)

    #
    non_metric = {"question", "contexts", "answer", "ground_truth",
                  "user_input", "retrieved_contexts", "response", "reference"}
    metric_cols = [c for c in records[0].keys() if c not in non_metric]
    if not metric_cols:
        metric_cols = _METRIC_COLS

    metrics = {}
    for col in metric_cols:
        vals = [r.get(col) for r in records if r.get(col) is not None]
        if vals:
            metrics[col] = round(sum(vals) / len(vals), 4)
        else:
            metrics[col] = None

    return name, records, {
        "metrics": metrics,
        "num_questions": len(records),
        "scored_questions": {m: sum(1 for r in records if r.get(m) is not None) for m in metric_cols},
    }


def print_table(comparison: dict):
    """   """
    print("\n" + "=" * 75)
    print("RAG    ")
    print("=" * 75)

    #
    all_metrics = set()
    for data in comparison.values():
        all_metrics.update(data["metrics"].keys())

    header = f"{'':<16}" + "".join(f"{m:>14}" for m in sorted(all_metrics))
    print(header)
    print("-" * 75)

    for name in ["baseline", "rerank", "hybrid", "full"]:
        if name not in comparison:
            continue
        m = comparison[name]["metrics"]
        row = f"{name:<16}"
        for col in sorted(all_metrics):
            val = m.get(col)
            row += f"{val:>14.4f}" if val is not None else f"{'N/A':>14}"
        print(row)

    print("=" * 75)

    #
    print(f"\n{'':<16}" + "".join(f"{'':>14}" for _ in sorted(all_metrics)))
    for name in ["baseline", "rerank", "hybrid", "full"]:
        if name not in comparison:
            continue
        sq = comparison[name]["scored_questions"]
        row = f"{name}<16"
        for col in sorted(all_metrics):
            v = sq.get(col, 0)
            total = comparison[name]["num_questions"]
            row += f"{v:>6}/{total:<6}"
        print(row)
    print()


def main():
    parser = argparse.ArgumentParser(description="RAG   ")
    parser.add_argument("files", nargs="+", help="  JSON  ")
    parser.add_argument("--output", "-o", default=None, help=" ")
    args = parser.parse_args()

    comparison = {}
    for filepath in args.files:
        if not os.path.exists(filepath):
            print(f"[  ]   : {filepath}")
            continue
        name, records, data = load_results(filepath)
        comparison[name] = data
        print(f"  {name}: {data['num_questions']} , {data['scored_questions']}")

    print_table(comparison)

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(comparison, f, ensure_ascii=False, indent=2)
        print(f"[   ]   : {args.output}")


if __name__ == "__main__":
    main()
