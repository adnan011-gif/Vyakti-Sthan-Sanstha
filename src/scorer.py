"""Entity-level NER scorer for strict JSON outputs with multiset matching and bootstrap CIs."""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config

VALID_ENTITY_TYPES: frozenset[str] = frozenset(config.ENTITY_TYPES)


def normalize_entity_text(text: str) -> str:
    """Normalize entity text using Unicode NFC and single-space whitespace collapsing.

    Preserves all characters and punctuation (no punctuation stripping or lowercasing).
    """
    return " ".join(unicodedata.normalize("NFC", text).split())


def has_complete_json_object(text: str) -> bool:
    """Return True as soon as text starting with '{' closes its top-level JSON object.

    Tracks JSON string literals and backslash escapes so braces inside entity text
    do not trigger premature termination. Returns False if text does not start with '{'
    (ignoring leading whitespace) or if the outer object is still open.
    """
    stripped = text.lstrip()
    if not stripped.startswith("{"):
        return False

    depth = 0
    in_string = False
    escaped = False
    for ch in stripped:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return True
    return False


def validate_entities_payload(obj: Any) -> tuple[bool, list[dict[str, str]], str | None]:
    """Validate that a parsed object conforms strictly to {'entities': [{'text', 'type'}]}."""
    if not isinstance(obj, dict) or set(obj.keys()) != {"entities"}:
        return False, [], "top_level_keys"
    raw_entities = obj["entities"]
    if not isinstance(raw_entities, list):
        return False, [], "entities_not_list"

    cleaned: list[dict[str, str]] = []
    for item in raw_entities:
        if not isinstance(item, dict) or set(item.keys()) != {"text", "type"}:
            return False, [], "item_keys"
        text = item["text"]
        etype = item["type"]
        if not isinstance(text, str) or not text.strip():
            return False, [], "invalid_text"
        if not isinstance(etype, str) or etype not in VALID_ENTITY_TYPES:
            return False, [], "invalid_type"
        cleaned.append({"text": text, "type": etype})

    return True, cleaned, None


def parse_prediction(raw_output: str | dict[str, Any]) -> tuple[bool, list[dict[str, str]], str | None]:
    """Strictly parse and validate one model prediction string or parsed dict.

    Returns:
        (is_valid_json_schema, entities_list, error_reason)
        Invalid outputs return (False, [], reason) and are scored as predicting no entities.
    """
    if isinstance(raw_output, dict):
        return validate_entities_payload(raw_output)
    if not isinstance(raw_output, str):
        return False, [], "not_string_or_dict"

    stripped = raw_output.strip()
    if not stripped:
        return False, [], "empty_output"
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return False, [], "json_decode_error"
    return validate_entities_payload(parsed)


def _entities_to_multiset_by_type(
    entities: Sequence[dict[str, str]],
) -> dict[str, Counter[str]]:
    by_type: dict[str, Counter[str]] = {t: Counter() for t in config.ENTITY_TYPES}
    for ent in entities:
        norm_txt = normalize_entity_text(ent["text"])
        etype = ent["type"]
        if norm_txt and etype in by_type:
            by_type[etype][norm_txt] += 1
    return by_type


def _prf_from_counts(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def _row_counts(
    gold_entities: Sequence[dict[str, str]],
    pred_entities: Sequence[dict[str, str]],
) -> dict[str, tuple[int, int, int]]:
    gold_ms = _entities_to_multiset_by_type(gold_entities)
    pred_ms = _entities_to_multiset_by_type(pred_entities)
    counts: dict[str, tuple[int, int, int]] = {}
    for etype in config.ENTITY_TYPES:
        g = gold_ms[etype]
        p = pred_ms[etype]
        tp = sum((p & g).values())
        fp = sum((p - g).values())
        fn = sum((g - p).values())
        counts[etype] = (tp, fp, fn)
    return counts


def score_predictions(
    gold_rows: Sequence[Sequence[dict[str, str]] | dict[str, Any]],
    pred_rows: Sequence[str | dict[str, Any]],
) -> dict[str, Any]:
    """Score predictions against gold entities on entity-level P/R/F1 and JSON validity.

    Matching rules:
      1. Strict JSON schema check on each prediction; invalid outputs count toward
         invalid_json_share and are scored as empty entity lists ([]).
      2. Entity text is normalized with Unicode NFC + whitespace collapsing.
      3. Per-sentence multiset (Counter) matching on (normalized_text, type):
         each occurrence is matched at most min(pred_count, gold_count) times, so
         duplicate hallucinated predictions count as false positives.
      4. Overall precision, recall, and F1 are micro-averaged across PER, ORG, and LOC.
    """
    if len(gold_rows) != len(pred_rows):
        raise ValueError(f"Row count mismatch: {len(gold_rows)} gold vs {len(pred_rows)} pred")

    n_rows = len(gold_rows)
    invalid_count = 0
    invalid_reasons: Counter[str] = Counter()
    exact_row_matches = 0
    totals_by_type: dict[str, list[int]] = {t: [0, 0, 0] for t in config.ENTITY_TYPES}
    per_row_tp_fp_fn: list[dict[str, tuple[int, int, int]]] = []

    for gold_item, pred_item in zip(gold_rows, pred_rows):
        if isinstance(gold_item, dict):
            ok_g, gold_ents, err_g = validate_entities_payload(gold_item)
            if not ok_g:
                raise ValueError(f"Invalid gold payload ({err_g}): {gold_item}")
        else:
            gold_ents = list(gold_item)

        is_valid, pred_ents, reason = parse_prediction(pred_item)
        if not is_valid:
            invalid_count += 1
            if reason:
                invalid_reasons[reason] += 1

        rc = _row_counts(gold_ents, pred_ents)
        per_row_tp_fp_fn.append(rc)

        row_fp_fn = 0
        for etype in config.ENTITY_TYPES:
            tp, fp, fn = rc[etype]
            totals_by_type[etype][0] += tp
            totals_by_type[etype][1] += fp
            totals_by_type[etype][2] += fn
            row_fp_fn += fp + fn
        if is_valid and row_fp_fn == 0:
            exact_row_matches += 1

    per_type = {
        etype: _prf_from_counts(*totals_by_type[etype]) for etype in config.ENTITY_TYPES
    }
    tot_tp = sum(totals_by_type[t][0] for t in config.ENTITY_TYPES)
    tot_fp = sum(totals_by_type[t][1] for t in config.ENTITY_TYPES)
    tot_fn = sum(totals_by_type[t][2] for t in config.ENTITY_TYPES)
    overall = _prf_from_counts(tot_tp, tot_fp, tot_fn)

    return {
        "n_rows": n_rows,
        "valid_json_count": n_rows - invalid_count,
        "invalid_json_count": invalid_count,
        "invalid_json_share": round(invalid_count / n_rows, 6) if n_rows else 0.0,
        "invalid_reasons": dict(invalid_reasons),
        "exact_row_match_count": exact_row_matches,
        "exact_row_match_share": round(exact_row_matches / n_rows, 6) if n_rows else 0.0,
        "overall": overall,
        "per_type": per_type,
        "matching_rules": {
            "text_normalization": "Unicode NFC + strip + single-space whitespace collapse",
            "matching": "Exact (normalized_text, type) multiset (Counter) match per sentence",
            "invalid_json_handling": "Counted in invalid_json_share and scored as empty predictions []",
            "overall_aggregation": "Micro-averaged across PER, ORG, LOC",
        },
        "_per_row_counts": per_row_tp_fp_fn,
    }


def _extract_row_matrix(
    gold_rows: Sequence[Sequence[dict[str, str]] | dict[str, Any]],
    pred_rows: Sequence[str | dict[str, Any]],
) -> np.ndarray:
    """Return shape (N, 3, 3) int64 array: axis1=entity_type, axis2=(tp, fp, fn)."""
    res = score_predictions(gold_rows, pred_rows)
    mat = np.zeros((len(gold_rows), len(config.ENTITY_TYPES), 3), dtype=np.int64)
    for i, rc in enumerate(res["_per_row_counts"]):
        for j, etype in enumerate(config.ENTITY_TYPES):
            mat[i, j, :] = rc[etype]
    return mat


def _f1_from_sums(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    num = 2.0 * tp
    denom = (2 * tp + fp + fn).astype(np.float64)
    out = np.zeros_like(denom, dtype=np.float64)
    np.divide(num, denom, out=out, where=denom > 0)
    return out


def bootstrap_ci(
    gold_rows: Sequence[Sequence[dict[str, str]] | dict[str, Any]],
    pred_rows: Sequence[str | dict[str, Any]],
    n_bootstrap: int = 1000,
    seed: int = config.SEED,
) -> dict[str, Any]:
    """Compute percentile 95% bootstrap confidence intervals for overall and per-type F1."""
    n = len(gold_rows)
    if n == 0:
        raise ValueError("Cannot bootstrap empty evaluation set.")
    mat = _extract_row_matrix(gold_rows, pred_rows)
    rng = np.random.default_rng(seed)

    idx = rng.integers(0, n, size=(n_bootstrap, n))
    # Sum over rows for each bootstrap replicate -> (B, 3, 3)
    boot_sums = mat[idx].sum(axis=1)
    overall_sums = boot_sums.sum(axis=1)  # (B, 3)
    overall_f1s = _f1_from_sums(overall_sums[:, 0], overall_sums[:, 1], overall_sums[:, 2])

    def _summarize(arr: np.ndarray) -> dict[str, float]:
        return {
            "mean": round(float(np.mean(arr)), 6),
            "std": round(float(np.std(arr, ddof=1)), 6),
            "ci95_low": round(float(np.percentile(arr, 2.5)), 6),
            "ci95_high": round(float(np.percentile(arr, 97.5)), 6),
        }

    per_type_ci = {}
    for j, etype in enumerate(config.ENTITY_TYPES):
        t_f1s = _f1_from_sums(boot_sums[:, j, 0], boot_sums[:, j, 1], boot_sums[:, j, 2])
        per_type_ci[etype] = _summarize(t_f1s)

    return {
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "overall_f1": _summarize(overall_f1s),
        "per_type_f1": per_type_ci,
    }


def paired_bootstrap_test(
    gold_rows: Sequence[Sequence[dict[str, str]] | dict[str, Any]],
    pred_baseline: Sequence[str | dict[str, Any]],
    pred_candidate: Sequence[str | dict[str, Any]],
    n_bootstrap: int = 1000,
    seed: int = config.SEED,
) -> dict[str, Any]:
    """Paired bootstrap comparison testing whether candidate overall F1 > baseline overall F1."""
    n = len(gold_rows)
    mat_a = _extract_row_matrix(gold_rows, pred_baseline).sum(axis=1)  # (N, 3)
    mat_b = _extract_row_matrix(gold_rows, pred_candidate).sum(axis=1)  # (N, 3)

    obs_a = float(_f1_from_sums(mat_a[:, 0].sum(), mat_a[:, 1].sum(), mat_a[:, 2].sum()))
    obs_b = float(_f1_from_sums(mat_b[:, 0].sum(), mat_b[:, 1].sum(), mat_b[:, 2].sum()))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    sum_a = mat_a[idx].sum(axis=1)
    sum_b = mat_b[idx].sum(axis=1)

    f1_a = _f1_from_sums(sum_a[:, 0], sum_a[:, 1], sum_a[:, 2])
    f1_b = _f1_from_sums(sum_b[:, 0], sum_b[:, 1], sum_b[:, 2])
    deltas = f1_b - f1_a
    p_value = float(np.mean(deltas <= 0.0))

    return {
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "baseline_f1": round(obs_a, 6),
        "candidate_f1": round(obs_b, 6),
        "observed_delta_f1": round(obs_b - obs_a, 6),
        "delta_ci95_low": round(float(np.percentile(deltas, 2.5)), 6),
        "delta_ci95_high": round(float(np.percentile(deltas, 97.5)), 6),
        "delta_std": round(float(np.std(deltas, ddof=1)), 6),
        "one_sided_p_value": round(p_value, 6),
    }


def load_jsonl(path: Path | str) -> list[str]:
    """Read raw lines from a JSONL file (preserving exact order and invalid lines)."""
    return Path(path).read_text(encoding="utf-8").splitlines()


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Hindi NER JSONL predictions.")
    parser.add_argument("--gold", type=Path, required=True, help="Gold JSONL file")
    parser.add_argument("--pred", type=Path, required=True, help="Predicted JSONL file")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap replicates")
    args = parser.parse_args()

    gold_lines = [
        {"entities": obj["entities"]} if isinstance(obj, dict) and "entities" in obj else obj
        for obj in (json.loads(line) for line in load_jsonl(args.gold))
    ]
    pred_lines = load_jsonl(args.pred)

    result = score_predictions(gold_lines, pred_lines)
    result.pop("_per_row_counts", None)
    if args.bootstrap > 0:
        result["bootstrap_ci"] = bootstrap_ci(gold_lines, pred_lines, n_bootstrap=args.bootstrap)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
