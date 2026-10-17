from collections import Counter
from .utils import *

CATEGORIES = ["Improved", "Tied", "Worsened"]

# ── Gain / Loss ──────────────────────────────────────────────────────

def compute_accuracy(correct: dict) -> dict:
    total = len(correct)
    num_correct = sum(1 for v in correct.values() if v)
    return {"value": num_correct / total if total else float("nan"),
            "num_correct": num_correct, "num_total": total}


def compute_gain_loss(base_correct: dict, method_correct: dict) -> dict:
    """base_correct / method_correct: {qid: bool}."""
    common = set(base_correct) & set(method_correct)
    s_base = {q for q in common if base_correct[q]}
    f_base = common - s_base
    s_method = {q for q in common if method_correct[q]}
    f_method = common - s_method

    gain_num = len(s_method & f_base)
    loss_num = len(f_method & s_base)
    return {
        "num_common": len(common),
        "gain": {"value": gain_num / len(f_base) if f_base else float("nan"),
                 "numerator": gain_num, "denominator": len(f_base)},
        "loss": {"value": loss_num / len(s_base) if s_base else float("nan"),
                 "numerator": loss_num, "denominator": len(s_base)},
    }


# ── PRS ──────────────────────────────────────────────────────

def categorize(base_rank: int, method_rank: int) -> str:
    if method_rank < base_rank:
        return "Improved"
    if method_rank > base_rank:
        return "Worsened"
    return "Tied"

# if any tied occurs, return 'Tied'
def majority_vote(categories: list):
    if not categories:
        return None
    counts = Counter(categories)
    top = max(counts.values())
    leaders = [c for c, n in counts.items() if n == top]
    return leaders[0] if len(leaders) == 1 else "Tied"


def fact_category(base_rank: int, method_rank):
    """Category for one 0->0 fact, or None if it is excluded."""
    if base_rank is None or method_rank is None or base_rank == 1:
        return None
    if isinstance(method_rank, list):
        return majority_vote([categorize(base_rank, r) for r in method_rank if r != 1])
    if method_rank == 1:
        return None
    return categorize(base_rank, method_rank)


def compute_prs(base_correct: dict, method_correct: dict,
                base_rank: dict, method_rank: dict) -> dict:
    """base_correct / method_correct: {qid: bool}; base_rank: {qid: int};
    method_rank: {qid: int | list[int]}."""
    common = set(base_correct) & set(method_correct) & set(base_rank) & set(method_rank)
    n_00 = n_excluded = 0
    counts = {c: 0 for c in CATEGORIES}
    for qid in common:
        if base_correct[qid] or method_correct[qid]:
            continue
        n_00 += 1
        cat = fact_category(base_rank[qid], method_rank[qid])
        if cat is None:
            n_excluded += 1
        else:
            counts[cat] += 1

    n_included = sum(counts.values())
    return {
        "n_00": n_00,
        "n_excluded": n_excluded,
        "n_included": n_included,
        "counts": counts,
        "prs": {c: counts[c] / n_included if n_included else float("nan") for c in CATEGORIES},
    }

# ── SGR/DGR ──────────────────────────────────────────────────────

def compute_sgr_dgr(base_correct: dict, sample_correct: dict, method_correct: dict) -> dict:
    """base_correct: {qid: bool} baseline greedy; sample_correct: {qid: bool} baseline
    pass@k over temperature samples; method_correct: {qid: bool}."""
    common = set(base_correct) & set(sample_correct) & set(method_correct)
    f_base = {q for q in common if not base_correct[q]}
    d_shallow = {q for q in f_base if sample_correct[q]}
    d_deep = f_base - d_shallow
    s_method = {q for q in common if method_correct[q]}

    n_shallow = len(s_method & d_shallow)
    n_deep = len(s_method & d_deep)
    return {
        "num_f_base": len(f_base),
        "sgr": {"value": n_shallow / len(d_shallow) if d_shallow else float("nan"),
                "numerator": n_shallow, "denominator": len(d_shallow)},
        "dgr": {"value": n_deep / len(d_deep) if d_deep else float("nan"),
                "numerator": n_deep, "denominator": len(d_deep)},
    }
