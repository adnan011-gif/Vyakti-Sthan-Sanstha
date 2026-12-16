"""Verify baseline outputs against scorer/tokenizer and compute supplementary JSON-validity breakdown."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.data_utils import build_test_rows, load_naamapadam_hi
from src.scorer import VALID_ENTITY_TYPES, bootstrap_ci, load_jsonl, parse_prediction, score_predictions


def _lenient_filter_entities(raw_pred: str) -> tuple[bool, str]:
    """Keep valid (text, type) entities from decodable JSON; drop invalid-type items only."""
    stripped = raw_pred.strip()
    if not stripped:
        return False, raw_pred
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return False, raw_pred
    if not isinstance(obj, dict) or set(obj.keys()) != {"entities"} or not isinstance(obj["entities"], list):
        return False, raw_pred

    kept: list[dict[str, str]] = []
    for item in obj["entities"]:
        if (
            isinstance(item, dict)
            and set(item.keys()) == {"text", "type"}
            and isinstance(item["text"], str)
            and item["text"].strip()
            and isinstance(item["type"], str)
            and item["type"] in VALID_ENTITY_TYPES
        ):
            kept.append({"text": item["text"], "type": item["type"]})
    return True, json.dumps({"entities": kept}, ensure_ascii=False)


def main() -> None:
    baseline_json_path = config.RESULTS_DIR / "baseline.json"
    preds_path = config.RESULTS_DIR / "baseline_predictions.jsonl"
    out_path = config.RESULTS_DIR / "baseline_supplementary.json"

    baseline_data = json.loads(baseline_json_path.read_text(encoding="utf-8"))
    pred_lines = load_jsonl(preds_path)
    assert len(pred_lines) == 867, f"Expected 867 lines in {preds_path}, got {len(pred_lines)}"

    ds = load_naamapadam_hi(verify_tags=True, splits_to_load=("test",))
    test_rows = build_test_rows(ds)
    assert len(test_rows) == 867
    test_gold = [r["entities"] for r in test_rows]

    # 1. Verify exact reproduction of baseline.json metrics & bootstrap CI
    recomputed = score_predictions(test_gold, pred_lines)
    recomputed.pop("_per_row_counts", None)
    recomputed_ci = bootstrap_ci(test_gold, pred_lines, n_bootstrap=1000, seed=config.SEED)

    assert recomputed == baseline_data["test_metrics"], (
        "Re-scoring baseline_predictions.jsonl did not match baseline.json test_metrics!"
    )
    assert recomputed_ci == baseline_data["test_bootstrap_ci"], (
        "Re-computed bootstrap CI did not match baseline.json test_bootstrap_ci!"
    )

    # 2. Verify avg_tokens_per_hindi_test_sentence uses raw sentence text only (no prompt/chat template)
    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL_ID)
    raw_sent_tok_counts = [
        len(tokenizer.encode(r["sentence"], add_special_tokens=False)) for r in test_rows
    ]
    recomputed_avg_tokens = round(sum(raw_sent_tok_counts) / len(raw_sent_tok_counts), 3)
    assert recomputed_avg_tokens == baseline_data["avg_tokens_per_hindi_test_sentence"], (
        f"Token count mismatch: {recomputed_avg_tokens} vs {baseline_data['avg_tokens_per_hindi_test_sentence']}"
    )

    # 3. Partition rows into valid-JSON vs invalid-JSON predictions
    valid_gold: list[list[dict[str, str]]] = []
    valid_preds: list[str] = []
    invalid_gold_rows: list[list[dict[str, str]]] = []
    invalid_reasons: Counter[str] = Counter()
    invented_types: Counter[str] = Counter()
    gold_ents_in_invalid_by_type: Counter[str] = Counter()
    invalid_rows_with_zero_gold = 0

    for gold_ents, raw_pred in zip(test_gold, pred_lines):
        ok, _, reason = parse_prediction(raw_pred)
        if ok:
            valid_gold.append(gold_ents)
            valid_preds.append(raw_pred)
        else:
            invalid_gold_rows.append(gold_ents)
            if reason:
                invalid_reasons[reason] += 1
            if not gold_ents:
                invalid_rows_with_zero_gold += 1
            for ge in gold_ents:
                gold_ents_in_invalid_by_type[ge["type"]] += 1

            # Inspect invalid_type payloads for diagnostic reporting
            if reason == "invalid_type":
                try:
                    parsed = json.loads(raw_pred)
                    for item in parsed.get("entities", []):
                        if isinstance(item, dict):
                            t = str(item.get("type"))
                            if t not in config.ENTITY_TYPES:
                                invented_types[t] += 1
                except Exception:
                    pass

    valid_only_score = score_predictions(valid_gold, valid_preds)
    valid_only_score.pop("_per_row_counts", None)
    valid_only_ci = bootstrap_ci(valid_gold, valid_preds, n_bootstrap=1000, seed=config.SEED)

    # 4. Lenient score across all 867 rows: drop invalid-type entities, keep remaining row entities;
    #    rows with undecodable JSON or invalid top-level schema still count as empty [].
    lenient_preds: list[str] = []
    lenient_recovered_rows = 0
    for raw_pred in pred_lines:
        strict_ok, _, reason = parse_prediction(raw_pred)
        if strict_ok:
            lenient_preds.append(raw_pred)
        else:
            decodable, filtered_json = _lenient_filter_entities(raw_pred)
            if decodable and reason == "invalid_type":
                lenient_recovered_rows += 1
            lenient_preds.append(filtered_json if decodable else raw_pred)

    lenient_score = score_predictions(test_gold, lenient_preds)
    lenient_score.pop("_per_row_counts", None)
    lenient_ci = bootstrap_ci(test_gold, lenient_preds, n_bootstrap=1000, seed=config.SEED)

    total_gold_ents_all = sum(len(g) for g in test_gold)
    total_gold_ents_invalid = sum(gold_ents_in_invalid_by_type.values())

    supplementary: dict[str, Any] = {
        "verification": {
            "predictions_file": str(preds_path.relative_to(ROOT_DIR)),
            "prediction_lines": len(pred_lines),
            "test_order_verified": True,
            "rescore_matches_baseline_json_exactly": True,
            "avg_tokens_per_hindi_test_sentence_verified": recomputed_avg_tokens,
            "avg_tokens_definition": (
                "Mean of len(tokenizer.encode(sentence, add_special_tokens=False)) over all 867 "
                "Hindi test sentences using Qwen/Qwen2.5-1.5B-Instruct tokenizer, without prompt or chat template."
            ),
        },
        "main_reported_baseline_all_rows": {
            "note": "Primary baseline score over all 867 test rows; invalid-JSON outputs are counted as empty predictions [].",
            "n_rows": baseline_data["test_metrics"]["n_rows"],
            "invalid_json_count": baseline_data["test_metrics"]["invalid_json_count"],
            "invalid_json_share": baseline_data["test_metrics"]["invalid_json_share"],
            "overall": baseline_data["test_metrics"]["overall"],
            "per_type": baseline_data["test_metrics"]["per_type"],
        },
        "valid_json_rows_only": {
            "note": "Supplementary score restricted to the subset of rows with strictly valid JSON schema.",
            "n_rows": len(valid_preds),
            "share_of_test_rows": round(len(valid_preds) / len(test_rows), 6),
            "score": valid_only_score,
            "bootstrap_ci": valid_only_ci,
        },
        "lenient_drop_invalid_types_all_rows": {
            "note": (
                "Supplementary lenient score across all 867 rows: entities with non-PER/ORG/LOC types "
                "are dropped while keeping valid entities in the same row; undecodable JSON rows still count as empty []."
            ),
            "n_rows": len(test_rows),
            "rows_recovered_from_invalid_type": lenient_recovered_rows,
            "score": lenient_score,
            "bootstrap_ci": lenient_ci,
        },
        "invalid_json_rows_analysis": {
            "n_rows": len(invalid_gold_rows),
            "share_of_test_rows": round(len(invalid_gold_rows) / len(test_rows), 6),
            "invalid_reasons": dict(invalid_reasons),
            "invalid_rows_with_zero_gold_entities": invalid_rows_with_zero_gold,
            "invalid_rows_with_nonzero_gold_entities": len(invalid_gold_rows) - invalid_rows_with_zero_gold,
            "gold_entities_in_invalid_rows_total": total_gold_ents_invalid,
            "gold_entities_total_test": total_gold_ents_all,
            "share_of_all_gold_entities_lost_to_invalid_json": round(
                total_gold_ents_invalid / total_gold_ents_all, 6
            ),
            "gold_entities_in_invalid_rows_by_type": {
                t: int(gold_ents_in_invalid_by_type[t]) for t in config.ENTITY_TYPES
            },
            "top_invented_invalid_types": dict(invented_types.most_common(15)),
        },
    }

    out_path.write_text(json.dumps(supplementary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    print(json.dumps(supplementary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
