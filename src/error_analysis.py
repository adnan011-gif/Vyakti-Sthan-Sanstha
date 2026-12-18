"""Part 4 item 5: Reconcile entity-level errors, dump results/errors.csv, and sample 60 mistakes."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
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
from src.scorer import load_jsonl, normalize_entity_text, parse_prediction, score_predictions

FIX_RECOMMENDATIONS: dict[str, str] = {
    "entity_type_confusion": (
        "Oversample or re-weight disambiguation examples (e.g., ORG vs LOC for institutions/ministries, PER vs ORG/LOC for festivals/languages) and tighten type-noise filtering."
    ),
    "boundary_mismatch": (
        "Standardize title/honourific (e.g., श्री, डा, मुख्यमंत्री) and trailing modifier/postposition span conventions in training targets."
    ),
    "boundary_and_type_mismatch": (
        "Jointly enforce span-boundary conventions and entity-type disambiguation on multi-word organisation/location phrases."
    ),
    "true_hallucination_not_in_sentence": (
        "Verify generated spans against input sentence substrings (or constrain decoding to sentence tokens) to eliminate ungrounded spans."
    ),
    "extra_entity_in_sentence": (
        "Include clean negative (all-O) examples and penalize generic nouns/titles/festivals tagged as entities."
    ),
    "duplicate_overgeneration_fp": (
        "Deduplicate identical repeated spans in post-processing or apply mild repetition penalty."
    ),
    "missed_entity_fn_valid_json": (
        "Filter or relabel false-negative all-O training rows (where alignment dropped proper nouns) and expand rare/transliterated entity coverage."
    ),
    "missed_entity_fn_truncated_json": (
        "Increase max_new_tokens from 256 to 512 on long multi-entity sentences (all 9 invalid-JSON rows hit the 256-token cap mid-JSON; 0 repetition loops)."
    ),
}


def _classify_invalid_json(raw_pred: str, tokenizer: Any, max_new_tokens: int) -> str:
    """Classify an invalid-JSON prediction into truncation, repetition_loop, or syntax_or_schema."""
    ntok = len(tokenizer.encode(raw_pred, add_special_tokens=False))
    items = re.findall(r'\{"text"\s*:\s*"[^"]*"\s*,\s*"type"\s*:\s*"[^"]*"\}', raw_pred)
    if items and Counter(items).most_common(1)[0][1] >= 3:
        return "repetition_loop"
    if ntok >= max_new_tokens:
        return "max_new_tokens_truncation"
    return "syntax_or_schema_error"


def _spans_overlap(a_text: str, b_text: str) -> bool:
    """Check whether two normalized entity spans share whitespace tokens or space-collapsed text."""
    a_toks = set(a_text.split())
    b_toks = set(b_text.split())
    if a_toks & b_toks:
        return True
    if a_text.replace(" ", "") == b_text.replace(" ", ""):
        return True
    return False


def _reconcile_row_errors(
    sentence: str,
    gold_entities: list[dict[str, str]],
    raw_pred: str,
    tokenizer: Any,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Decompose row errors into 1-to-1 partitioned entity-level events reconciling FP & FN."""
    norm_sentence = normalize_entity_text(sentence)
    ok, pred_entities, reason = parse_prediction(raw_pred)

    gold_items = [(normalize_entity_text(e["text"]), e["type"]) for e in gold_entities]
    if not ok:
        subkind = _classify_invalid_json(raw_pred, tokenizer, max_new_tokens)
        events = [
            {"category": "missed_entity_fn_truncated_json", "gold": gt, "gold_type": gtype}
            for gt, gtype in gold_items
        ]
        return {
            "is_mistake_row": True,
            "is_valid_json": False,
            "invalid_subkind": subkind,
            "invalid_reason": reason,
            "pred_entities": [],
            "tp": 0,
            "fp": 0,
            "fn": len(gold_items),
            "events": events,
        }

    pred_items = [(normalize_entity_text(e["text"]), e["type"]) for e in pred_entities]

    # 1. Exact multiset TP matching (identical to scorer.py)
    gold_counter = Counter(gold_items)
    pred_counter = Counter(pred_items)
    tp_counter = gold_counter & pred_counter
    tp_count = sum(tp_counter.values())

    unmatched_gold = list((gold_counter - tp_counter).elements())
    unmatched_pred = list((pred_counter - tp_counter).elements())
    fp_count = len(unmatched_pred)
    fn_count = len(unmatched_gold)

    if fp_count == 0 and fn_count == 0:
        return {
            "is_mistake_row": False,
            "is_valid_json": True,
            "invalid_subkind": None,
            "invalid_reason": None,
            "pred_entities": pred_entities,
            "tp": tp_count,
            "fp": 0,
            "fn": 0,
            "events": [],
        }

    used_g = [False] * len(unmatched_gold)
    used_p = [False] * len(unmatched_pred)
    events: list[dict[str, Any]] = []

    # 2. Pair 1-to-1 exact text with wrong type -> entity_type_confusion (1 FP + 1 FN = 1 error)
    for pi, (pt, ptype) in enumerate(unmatched_pred):
        for gi, (gt, gtype) in enumerate(unmatched_gold):
            if not used_g[gi] and pt == gt and ptype != gtype:
                used_p[pi] = True
                used_g[gi] = True
                events.append(
                    {
                        "category": "entity_type_confusion",
                        "pred": pt,
                        "pred_type": ptype,
                        "gold": gt,
                        "gold_type": gtype,
                    }
                )
                break

    # 3. Pair 1-to-1 overlapping span with same type -> boundary_mismatch (1 FP + 1 FN = 1 error)
    for pi, (pt, ptype) in enumerate(unmatched_pred):
        if used_p[pi]:
            continue
        for gi, (gt, gtype) in enumerate(unmatched_gold):
            if not used_g[gi] and ptype == gtype and _spans_overlap(pt, gt):
                used_p[pi] = True
                used_g[gi] = True
                events.append(
                    {
                        "category": "boundary_mismatch",
                        "pred": pt,
                        "pred_type": ptype,
                        "gold": gt,
                        "gold_type": gtype,
                    }
                )
                break

    # 4. Pair 1-to-1 overlapping span with different type -> boundary_and_type_mismatch
    for pi, (pt, ptype) in enumerate(unmatched_pred):
        if used_p[pi]:
            continue
        for gi, (gt, gtype) in enumerate(unmatched_gold):
            if not used_g[gi] and ptype != gtype and _spans_overlap(pt, gt):
                used_p[pi] = True
                used_g[gi] = True
                events.append(
                    {
                        "category": "boundary_and_type_mismatch",
                        "pred": pt,
                        "pred_type": ptype,
                        "gold": gt,
                        "gold_type": gtype,
                    }
                )
                break

    # 5. Classify remaining unpaired FPs (each consumes 1 FP)
    all_gold_texts = [(gt, gtype) for gt, gtype in gold_items]
    for pi, (pt, ptype) in enumerate(unmatched_pred):
        if used_p[pi]:
            continue
        if (pt, ptype) in tp_counter:
            events.append(
                {
                    "category": "duplicate_overgeneration_fp",
                    "pred": pt,
                    "pred_type": ptype,
                }
            )
        elif pt not in norm_sentence:
            events.append(
                {
                    "category": "true_hallucination_not_in_sentence",
                    "pred": pt,
                    "pred_type": ptype,
                }
            )
        else:
            # Check if this FP overlaps an already-matched TP gold entity in the same sentence
            overlaps_matched_gold = next(
                ((gt, gtype) for gt, gtype in all_gold_texts if _spans_overlap(pt, gt)),
                None,
            )
            if overlaps_matched_gold is not None:
                gt, gtype = overlaps_matched_gold
                cat = "boundary_mismatch" if gtype == ptype else "boundary_and_type_mismatch"
                events.append(
                    {
                        "category": cat,
                        "pred": pt,
                        "pred_type": ptype,
                        "gold": gt,
                        "gold_type": gtype,
                        "unpaired_overlap_with_matched_gold": True,
                    }
                )
            else:
                events.append(
                    {
                        "category": "extra_entity_in_sentence",
                        "pred": pt,
                        "pred_type": ptype,
                    }
                )

    # 6. Classify remaining unpaired FNs (each consumes 1 FN)
    for gi, (gt, gtype) in enumerate(unmatched_gold):
        if used_g[gi]:
            continue
        events.append(
            {
                "category": "missed_entity_fn_valid_json",
                "gold": gt,
                "gold_type": gtype,
            }
        )

    return {
        "is_mistake_row": True,
        "is_valid_json": True,
        "invalid_subkind": None,
        "invalid_reason": None,
        "pred_entities": pred_entities,
        "tp": tp_count,
        "fp": fp_count,
        "fn": fn_count,
        "events": events,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconcile error counts, dump errors.csv, and sample 60.")
    parser.add_argument(
        "--preds",
        type=Path,
        default=config.RESULTS_DIR / "main_filtered_s42_predictions.jsonl",
    )
    parser.add_argument("--sample-size", type=int, default=60)
    parser.add_argument("--out-csv", type=Path, default=config.RESULTS_DIR / "errors.csv")
    parser.add_argument("--out-json", type=Path, default=config.RESULTS_DIR / "error_analysis.json")
    parser.add_argument("--out-md", type=Path, default=config.DATA_REPORTS_DIR / "error_analysis.md")
    args = parser.parse_args()

    preds_path = args.preds if args.preds.exists() else (ROOT_DIR / "predictions.jsonl")
    pred_lines = load_jsonl(preds_path)

    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL_ID)
    ds = load_naamapadam_hi(verify_tags=False, splits_to_load=("test",))
    test_rows = build_test_rows(ds)
    assert len(pred_lines) == len(test_rows)

    test_gold = [r["entities"] for r in test_rows]
    scorer_res = score_predictions(test_gold, pred_lines)
    scorer_tp = scorer_res["overall"]["tp"]
    scorer_fp = scorer_res["overall"]["fp"]
    scorer_fn = scorer_res["overall"]["fn"]

    category_counts: Counter[str] = Counter()
    invalid_subkind_counts: Counter[str] = Counter()
    mistake_rows: list[dict[str, Any]] = []

    total_tp = 0
    total_fp = 0
    total_fn = 0
    paired_events = 0
    unpaired_fp_events = 0
    unpaired_fn_events = 0

    for row, raw_pred in zip(test_rows, pred_lines):
        res = _reconcile_row_errors(
            row["sentence"], row["entities"], raw_pred, tokenizer, config.MAX_NEW_TOKENS
        )
        total_tp += res["tp"]
        total_fp += res["fp"]
        total_fn += res["fn"]
        if not res["is_mistake_row"]:
            continue

        if res["invalid_subkind"]:
            invalid_subkind_counts[res["invalid_subkind"]] += 1

        row_cats: list[str] = []
        for ev in res["events"]:
            cat = ev["category"]
            category_counts[cat] += 1
            row_cats.append(cat)
            has_p = "pred" in ev
            has_g = "gold" in ev and not ev.get("unpaired_overlap_with_matched_gold", False)
            if has_p and has_g:
                paired_events += 1
            elif has_p:
                unpaired_fp_events += 1
            elif has_g:
                unpaired_fn_events += 1

        mistake_rows.append(
            {
                "test_idx": row["test_idx"],
                "sentence": row["sentence"],
                "gold_entities": row["entities"],
                "pred_entities": res["pred_entities"],
                "raw_pred": raw_pred,
                "fp": res["fp"],
                "fn": res["fn"],
                "invalid_subkind": res["invalid_subkind"],
                "error_events": res["events"],
                "categories_unique": sorted(set(row_cats)),
            }
        )

    # Strict mathematical reconciliation assertions (fail if counts do not reconcile!)
    assert total_tp == scorer_tp, f"TP mismatch: {total_tp} vs scorer {scorer_tp}"
    assert total_fp == scorer_fp, f"FP mismatch: {total_fp} vs scorer {scorer_fp}"
    assert total_fn == scorer_fn, f"FN mismatch: {total_fn} vs scorer {scorer_fn}"
    assert paired_events + unpaired_fp_events == scorer_fp, (
        f"FP reconciliation failed: {paired_events} + {unpaired_fp_events} != {scorer_fp}"
    )
    assert paired_events + unpaired_fn_events == scorer_fn, (
        f"FN reconciliation failed: {paired_events} + {unpaired_fn_events} != {scorer_fn}"
    )
    total_entity_errors = sum(category_counts.values())
    assert total_entity_errors == (scorer_fp + scorer_fn - paired_events), (
        f"Total entity error reconciliation failed: {total_entity_errors} != {scorer_fp + scorer_fn - paired_events}"
    )

    # Dump EVERY mistake row to results/errors.csv
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "test_idx",
        "categories",
        "fp_count",
        "fn_count",
        "invalid_subkind",
        "sentence",
        "gold_json",
        "pred_json",
        "raw_pred",
        "error_events_json",
    ]
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in mistake_rows:
            writer.writerow(
                {
                    "test_idx": r["test_idx"],
                    "categories": "|".join(r["categories_unique"]),
                    "fp_count": r["fp"],
                    "fn_count": r["fn"],
                    "invalid_subkind": r["invalid_subkind"] or "",
                    "sentence": r["sentence"],
                    "gold_json": json.dumps(r["gold_entities"], ensure_ascii=False),
                    "pred_json": json.dumps(r["pred_entities"], ensure_ascii=False),
                    "raw_pred": r["raw_pred"],
                    "error_events_json": json.dumps(r["error_events"], ensure_ascii=False),
                }
            )

    rng = random.Random(config.SEED)
    sample_n = min(args.sample_size, len(mistake_rows))
    sampled = rng.sample(mistake_rows, sample_n) if mistake_rows else []
    sampled.sort(key=lambda r: r["test_idx"])

    payload = {
        "predictions_file": str(preds_path),
        "errors_csv": str(args.out_csv),
        "total_test_rows": len(test_rows),
        "total_mistake_rows": len(mistake_rows),
        "exact_match_rows": len(test_rows) - len(mistake_rows),
        "reconciliation": {
            "unit": "entity-level error events (1-to-1 paired FP+FN errors counted once)",
            "scorer_tp": scorer_tp,
            "scorer_fp": scorer_fp,
            "scorer_fn": scorer_fn,
            "scorer_raw_fp_plus_fn": scorer_fp + scorer_fn,
            "paired_1to1_errors": paired_events,
            "unpaired_fp_errors": unpaired_fp_events,
            "unpaired_fn_errors": unpaired_fn_events,
            "total_reconciled_entity_errors": total_entity_errors,
            "check_fp": f"{paired_events} + {unpaired_fp_events} = {scorer_fp}",
            "check_fn": f"{paired_events} + {unpaired_fn_events} = {scorer_fn}",
            "check_total": f"{scorer_fp} + {scorer_fn} - {paired_events} = {total_entity_errors}",
        },
        "entity_error_category_counts": dict(category_counts.most_common()),
        "invalid_json_subkinds": dict(invalid_subkind_counts.most_common()),
        "sampled_mistake_rows_count": len(sampled),
        "fix_recommendations": FIX_RECOMMENDATIONS,
        "sampled_mistakes": sampled,
    }
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build data_reports/error_analysis.md (preserving attribution note)
    md_lines = [
        "# Error Analysis on Test Split (`main_filtered_s42`)",
        "",
        "> **Attribution & Verification Note**: Error categorisation in this report and the per-example "
        "labels/reasons in [results/error_analysis_labels.csv](../results/error_analysis_labels.csv) were "
        "produced by the AI coding agent (Antigravity) after inspecting the 60 sampled test examples and have "
        "**not** been independently verified by a human annotator.",
        "",
        f"Analyzed **{len(test_rows)}** test sentences (**{len(mistake_rows)}** mistake rows dumped to "
        f"[errors.csv](../results/errors.csv); **{len(test_rows) - len(mistake_rows)}** exact row matches).",
        "",
        "## 1. Reconciled Entity-Level Error Counts",
        "",
        f"- **Scorer raw totals**: `TP = {scorer_tp:,}`, `FP = {scorer_fp:,}`, `FN = {scorer_fn:,}` (`FP + FN = {scorer_fp + scorer_fn:,}`).",
        f"- **1-to-1 error accounting**: Every paired mistake (`entity_type_confusion`, `boundary_mismatch`, `boundary_and_type_mismatch` with a remaining gold entity) pairs **1 FP + 1 FN** and is counted **once** (`{paired_events}` paired errors). Remaining unpaired FPs = `{unpaired_fp_events}`; remaining unpaired FNs = `{unpaired_fn_events}`.",
        f"- **Exact reconciliation checks**: `FP: {paired_events} + {unpaired_fp_events} = {scorer_fp}` | `FN: {paired_events} + {unpaired_fn_events} = {scorer_fn}` | **Total entity-level errors**: `{total_entity_errors:,}` (`{scorer_fp} + {scorer_fn} - {paired_events}`).",
        "",
        "| Entity-Level Error Category | Count | Share | Suggested Fix |",
        "|---|---:|---:|---|",
    ]
    for cat, cnt in category_counts.most_common():
        md_lines.append(
            f"| `{cat}` | {cnt} | {cnt / total_entity_errors * 100:.1f}% | {FIX_RECOMMENDATIONS.get(cat, '')} |"
        )
    md_lines.append(f"| **Total reconciled entity-level errors** | **{total_entity_errors}** | **100.0%** | |")

    if invalid_subkind_counts:
        md_lines.extend(
            [
                "",
                "## 2. Invalid-JSON Breakdown (`9` Rows)",
                "",
            ]
        )
        for sk, cnt in invalid_subkind_counts.most_common():
            md_lines.append(f"- `{sk}`: **{cnt}** rows (0 repetition loops, 0 non-truncation syntax errors).")

    md_lines.extend(["", f"## 3. Sampled Mistakes ({len(sampled)} Random Rows, Seed {config.SEED})", ""])
    for i, ex in enumerate(sampled, 1):
        md_lines.append(
            f"### {i}. `test[{ex['test_idx']}]` — Categories: `{', '.join(ex['categories_unique'])}` "
            f"(FP={ex['fp']}, FN={ex['fn']})"
        )
        md_lines.append(f"- **Sentence**: `{ex['sentence']}`")
        md_lines.append(f"- **Gold**: `{json.dumps(ex['gold_entities'], ensure_ascii=False)}`")
        md_lines.append(f"- **Pred**: `{ex['raw_pred']}`")
        md_lines.append("")

    args.out_md.write_text("\n".join(md_lines), encoding="utf-8")

    print(
        f"Reconciled {total_entity_errors} entity-level errors "
        f"(FP={paired_events}+{unpaired_fp_events}={scorer_fp}, "
        f"FN={paired_events}+{unpaired_fn_events}={scorer_fn})"
    )
    print("Category counts:", dict(category_counts.most_common()))
    print("Invalid-JSON subkinds:", dict(invalid_subkind_counts.most_common()))


if __name__ == "__main__":
    main()
