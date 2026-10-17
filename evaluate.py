"""
MAPLE evaluation: computes all three metric groups

Usage:
  python evaluate.py
  python evaluate.py --predictions path/to/predictions.jsonl --benchmark data/benchmark.jsonl

"""

import argparse
import json
import os

from metrics import (
    any_correct,
    compute_accuracy,
    compute_gain_loss,
    compute_prs,
    compute_sgr_dgr,
    prediction_correct,
)

HERE = os.path.dirname(os.path.abspath(__file__))


def load_jsonl(path: str) -> list:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def collect_inputs(benchmark: dict, predictions: list) -> dict:
    """Turns raw predictions into the per-qid dicts each metric takes."""
    inp = {k: {} for k in ["base_correct", "method_correct", "sample_correct",
                           "temp_correct", "base_rank", "method_rank"]}
    unknown = []
    for row in predictions:
        qid = row["id"]
        item = benchmark.get(qid)
        if item is None:
            unknown.append(qid)
            continue
        base, method = row["baseline"], row["method"]
        inp["base_correct"][qid] = prediction_correct(item, base["prediction"])
        inp["method_correct"][qid] = prediction_correct(item, method["prediction"])
        if base.get("samples"):
            inp["sample_correct"][qid] = any_correct(item, base["samples"])
        if base.get("samples_b"):
            # independent seed, majority answer scored -> the temperature-sampling reference row
            inp["temp_correct"][qid] = prediction_correct(item, base["samples_b"])
        if base.get("gold_rank") is not None:
            inp["base_rank"][qid] = base["gold_rank"]
        if method.get("gold_rank") is not None:
            inp["method_rank"][qid] = method["gold_rank"]
    if unknown:
        print(f"[WARN] {len(unknown)} prediction ids not in the benchmark, ignored: {unknown[:5]}")
    return inp


def fmt(r: dict) -> str:
    return f"{r['value']:.4f}  ({r['numerator']}/{r['denominator']})"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default=os.path.join(HERE, "examples", "sample_predictions.jsonl"))
    parser.add_argument("--benchmark", default=os.path.join(HERE, "data", "benchmark.jsonl"))
    args = parser.parse_args()

    benchmark = {item["id"]: item for item in load_jsonl(args.benchmark)}
    predictions = load_jsonl(args.predictions)
    inp = collect_inputs(benchmark, predictions)
    print(f"Benchmark: {len(benchmark)} facts | predictions: {len(inp['base_correct'])} matched")

    # 1. Surface: Acc / Gain / Loss
    base_acc = compute_accuracy(inp["base_correct"])
    method_acc = compute_accuracy(inp["method_correct"])
    gl = compute_gain_loss(inp["base_correct"], inp["method_correct"])
    print("\n[1] Surface — Acc / Gain / Loss")
    print(f"  Acc (baseline)  {base_acc['value']:.4f}  ({base_acc['num_correct']}/{base_acc['num_total']})")
    print(f"  Acc (method)    {method_acc['value']:.4f}  ({method_acc['num_correct']}/{method_acc['num_total']})")
    print(f"  Gain            {fmt(gl['gain'])}")
    print(f"  Loss            {fmt(gl['loss'])}")

    # 2. Probability: PRS
    print("\n[2] Probability — PRS (0->0 facts, gold first-token rank)")
    if inp["base_rank"] and inp["method_rank"]:
        prs = compute_prs(inp["base_correct"], inp["method_correct"],
                          inp["base_rank"], inp["method_rank"])
        print(f"  n_00={prs['n_00']}  excluded={prs['n_excluded']}  included={prs['n_included']}")
        for c, v in prs["prs"].items():
            print(f"  {c:<9}       {v:.4f}  ({prs['counts'][c]}/{prs['n_included']})")
    else:
        print("  skipped: no `gold_rank` in predictions")

    # 3. Beyond sampling: SGR / DGR
    print("\n[3] Beyond sampling — SGR / DGR")
    if inp["sample_correct"]:
        rows = {"method": inp["method_correct"]}
        if inp["temp_correct"]:
            rows = {"sampling (t=0.7)": inp["temp_correct"], **rows}
        for i, (label, correct) in enumerate(rows.items()):
            sd = compute_sgr_dgr(inp["base_correct"], inp["sample_correct"], correct)
            if i == 0:
                print(f"  |F_base|={sd['num_f_base']}  |D_shallow|={sd['sgr']['denominator']}  "
                      f"|D_deep|={sd['dgr']['denominator']}")
            print(f"  {label:<9} SGR {fmt(sd['sgr'])}    DGR {fmt(sd['dgr'])}")
    else:
        print("  skipped: no baseline `samples` in predictions")


if __name__ == "__main__":
    main()
