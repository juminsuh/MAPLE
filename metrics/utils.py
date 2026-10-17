import re
import unicodedata
from collections import Counter


# ── text normalization ───────────────────────────────────────────────

def normalize(text: str) -> str:
    text = str(text).lower().strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"_", "", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return " ".join(text.split())


def clean_generation_prediction(prediction: str) -> str:
    """Keep only the first non-empty line and strip a leading 'Answer:' / 'A:' prefix."""
    pred = prediction.strip()
    lines = [line.strip() for line in pred.splitlines() if line.strip()]
    pred = lines[0] if lines else pred
    pred = re.sub(r"^(answer|a)\s*[:\-]\s*", "", pred, flags=re.IGNORECASE).strip()
    return pred


# ── correctness ──────────────────────────────────────────────────────

def _match_stage(pred_norm: str, candidate: str) -> str:
    cand_norm = normalize(candidate)
    if not cand_norm:
        return "none"
    if pred_norm == cand_norm:
        return "exact_match"
    if re.search(r"\b" + re.escape(cand_norm) + r"\b", pred_norm):
        return "boundary"
    return "none"


def is_correct(item: dict, prediction: str) -> bool:
    """2-stage correctness of a single prediction against a benchmark item."""
    pred_norm = normalize(clean_generation_prediction(prediction))
    aliases = item.get("metadata", {}).get("alias", []) or []
    candidates = [c for c in (item.get("answer_text", []) + aliases) if c]
    return any(_match_stage(pred_norm, c) != "none" for c in candidates)


def majority_prediction(preds: list) -> str:
    """Mode over raw predictions (exact string match); ties broken by first occurrence."""
    return Counter(preds).most_common(1)[0][0]


def prediction_correct(item: dict, prediction) -> bool:
    """A single string is scored directly; a list of predictions (multi-trial methods,
    e.g. RECITE) is first reduced to its majority answer."""
    if isinstance(prediction, list):
        prediction = majority_prediction(prediction) if prediction else ""
    return is_correct(item, prediction)


def any_correct(item: dict, preds: list) -> bool:
    """pass@k-style correctness: True if ANY of the predictions is correct."""
    return any(is_correct(item, p) for p in preds)