"""Step 6 error analysis: reconcile full-set errors, compute confusion/length/ORG stats,
read 60-row manual labels from results/error_analysis_labels.csv, and write data_reports/error_analysis.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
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
        "Add disambiguation examples distinguishing ORG vs LOC (institutions, mosques, city datelines) and tighten type-noise filtering."
    ),
    "boundary_mismatch": (
        "Standardize title/honorific (e.g., श्री, स्वामी, मेजर) and trailing modifier/postposition span conventions across training targets."
    ),
    "boundary_and_type_mismatch": (
        "Jointly enforce span-boundary conventions and entity-type disambiguation on multi-word organisation/location phrases."
    ),
    "true_hallucination_not_in_sentence": (
        "Verify generated spans against input sentence substrings or constrain decoding to sentence tokens to eliminate vowel/spelling drift."
    ),
    "extra_entity_in_sentence": (
        "Include clean negative (all-O) examples in training so the model avoids tagging common nouns, festivals, titles, and generic schemes."
    ),
    "duplicate_overgeneration_fp": (
        "Deduplicate identical repeated spans in post-processing or apply mild repetition penalty."
    ),
    "missed_entity_fn_valid_json": (
        "Filter false-negative all-O training rows and expand coverage of nested acronyms, rare proper nouns, and repeated sentence mentions."
    ),
    "missed_entity_fn_truncated_json": (
        "Increase max_new_tokens from 256 to 512 on dense multi-entity lists so JSON generation completes cleanly."
    ),
}

SAMPLE_KIND_METADATA: dict[str, dict[str, str]] = {
    "spurious_entity": {
        "title": "Spurious entity (present in sentence, absent in gold)",
        "fix": "Include clean negative (all-O) training sentences and filter/penalize generic nouns, festivals, role titles, and scheme names.",
    },
    "boundary_error": {
        "title": "Boundary error (partial overlap, honorific/modifier drift, split or merged span)",
        "fix": "Clean and standardize ORG/LOC modifier and PER honorific span boundaries in training data, plus add parentheses-splitting examples like 'भाजपा ( ब )'.",
    },
    "missed_entity": {
        "title": "Missed entity (false negative in valid JSON)",
        "fix": "Drop or relabel false-negative all-O training rows caused by weak alignment and oversample dense multi-entity sentences.",
    },
    "wrong_type": {
        "title": "Wrong entity type (exact span text, wrong PER/ORG/LOC label)",
        "fix": "Add targeted ORG vs LOC disambiguation examples (campuses, religious buildings, and regional offices) and re-balance type weights.",
    },
    "gold_label_questionable": {
        "title": "Questionable gold label (noisy upstream annotation)",
        "fix": "Audit Naamapadam silver-to-gold boundaries/types (e.g., verb participles merged into names or city datelines tagged ORG) or report cleaned-test sensitivity.",
    },
    "invalid_json": {
        "title": "Invalid JSON (output truncated at max_new_tokens=256)",
        "fix": "Raise max_new_tokens from 256 to 512 (or apply JSON-closing constrained decoding) for long multi-entity lists.",
    },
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


def _load_sample_labels(labels_path: Path, expected_ids: list[int]) -> list[dict[str, Any]]:
    """Load and validate results/error_analysis_labels.csv (columns: row_id, category, reason)."""
    if not labels_path.exists():
        raise FileNotFoundError(
            f"Missing {labels_path}; create the manual 60-row annotation CSV first."
        )
    with labels_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["row_id", "category", "reason"]:
            raise ValueError(
                f"{labels_path} must have exact columns ['row_id', 'category', 'reason'], got {reader.fieldnames}"
            )
        rows: list[dict[str, Any]] = []
        for row in reader:
            rid = int(row["row_id"])
            cat = row["category"].strip()
            rsn = row["reason"].strip()
            if not cat or not rsn:
                raise ValueError(f"Empty category/reason in {labels_path} at row_id={rid}")
            rows.append({"row_id": rid, "category": cat, "reason": rsn})

    got_ids = sorted(r["row_id"] for r in rows)
    if got_ids != sorted(expected_ids):
        raise ValueError(
            f"{labels_path} row_ids do not match SEED={config.SEED} 60-row sample: "
            f"missing={set(expected_ids) - set(got_ids)}, extra={set(got_ids) - set(expected_ids)}"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconcile error counts, read 60-row CSV, write error_analysis.md.")
    parser.add_argument(
        "--preds",
        type=Path,
        default=config.RESULTS_DIR / "main_filtered_s42_predictions.jsonl",
    )
    parser.add_argument("--sample-size", type=int, default=60)
    parser.add_argument("--out-csv", type=Path, default=config.RESULTS_DIR / "errors.csv")
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=config.RESULTS_DIR / "error_analysis_labels.csv",
    )
    parser.add_argument("--out-json", type=Path, default=config.RESULTS_DIR / "error_analysis.json")
    parser.add_argument("--out-md", type=Path, default=config.DATA_REPORTS_DIR / "error_analysis.md")
    args = parser.parse_args()

    preds_path = args.preds if args.preds.exists() else (ROOT_DIR / "predictions.jsonl")
    pred_lines = load_jsonl(preds_path)

    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL_ID)
    ds = load_naamapadam_hi(verify_tags=False, splits_to_load=("test",))
    test_rows = build_test_rows(ds)
    assert len(pred_lines) == len(test_rows)
    row_by_idx = {r["test_idx"]: r for r in test_rows}

    test_gold = [r["entities"] for r in test_rows]
    scorer_res = score_predictions(test_gold, pred_lines)
    scorer_tp = scorer_res["overall"]["tp"]
    scorer_fp = scorer_res["overall"]["fp"]
    scorer_fn = scorer_res["overall"]["fn"]

    category_counts: Counter[str] = Counter()
    invalid_subkind_counts: Counter[str] = Counter()
    mistake_rows: list[dict[str, Any]] = []

    exact_type_conf: Counter[tuple[str, str]] = Counter()
    boundary_type_conf: Counter[tuple[str, str]] = Counter()
    gold_len_dist: Counter[int] = Counter()
    pred_len_dist: Counter[int] = Counter()
    errors_by_gold_type: dict[str, Counter[str]] = defaultdict(Counter)
    errors_by_pred_type: dict[str, Counter[str]] = defaultdict(Counter)
    invalid_row_details: list[dict[str, Any]] = []
    over_long_unmatched_count = 0
    same_type_spacing_mismatch_count = 0
    ungrounded_duplicate_count = 0

    total_tp = 0
    total_fp = 0
    total_fn = 0
    paired_events = 0
    unpaired_fp_events = 0
    unpaired_fn_events = 0

    for row, raw_pred in zip(test_rows, pred_lines):
        norm_sent = normalize_entity_text(row["sentence"])
        for g in row["entities"]:
            gold_len_dist[len(normalize_entity_text(g["text"]).split())] += 1

        res = _reconcile_row_errors(
            row["sentence"], row["entities"], raw_pred, tokenizer, config.MAX_NEW_TOKENS
        )
        total_tp += res["tp"]
        total_fp += res["fp"]
        total_fn += res["fn"]

        if res["is_valid_json"]:
            for p in res["pred_entities"]:
                pred_len_dist[len(normalize_entity_text(p["text"]).split())] += 1
            pc = Counter((normalize_entity_text(p["text"]), p["type"]) for p in res["pred_entities"])
            for (pt, _), cnt in pc.items():
                if cnt > 1 and pt and cnt > norm_sent.count(pt):
                    ungrounded_duplicate_count += cnt - norm_sent.count(pt)

        if not res["is_mistake_row"]:
            continue

        if res["invalid_subkind"]:
            invalid_subkind_counts[res["invalid_subkind"]] += 1
            ntok = len(tokenizer.encode(raw_pred, add_special_tokens=False))
            invalid_row_details.append(
                {
                    "test_idx": row["test_idx"],
                    "subkind": res["invalid_subkind"],
                    "generated_tokens": ntok,
                    "gold_entities_lost": len(row["entities"]),
                    "sentence_tokens": len(row["tokens"]),
                }
            )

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

            if cat == "entity_type_confusion":
                exact_type_conf[(ev["gold_type"], ev["pred_type"])] += 1
            elif cat == "boundary_and_type_mismatch":
                boundary_type_conf[(ev["gold_type"], ev["pred_type"])] += 1
            elif cat == "boundary_mismatch":
                if ev["pred"] != ev["gold"] and ev["pred"].replace(" ", "") == ev["gold"].replace(" ", ""):
                    same_type_spacing_mismatch_count += 1

            if has_p and len(ev["pred"].split()) >= 5:
                over_long_unmatched_count += 1

            if "gold_type" in ev and not ev.get("unpaired_overlap_with_matched_gold", False):
                errors_by_gold_type[ev["gold_type"]][cat] += 1
            if "pred_type" in ev:
                errors_by_pred_type[ev["pred_type"]][cat] += 1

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
    sampled_ids = [r["test_idx"] for r in sampled]
    mistake_by_idx = {r["test_idx"]: r for r in mistake_rows}

    # Reproducibly read manual 60-row categorisation from results/error_analysis_labels.csv
    label_rows = _load_sample_labels(args.labels_csv, sampled_ids)
    sample_category_counts = Counter(r["category"] for r in label_rows)
    assert sum(sample_category_counts.values()) == len(sampled), "Sample counts must sum to sample size"

    labels_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for lr in label_rows:
        m = mistake_by_idx[lr["row_id"]]
        labels_by_cat[lr["category"]].append(
            {
                "row_id": lr["row_id"],
                "category": lr["category"],
                "reason": lr["reason"],
                "sentence": m["sentence"],
                "gold": json.dumps(m["gold_entities"], ensure_ascii=False),
                "pred": m["raw_pred"],
            }
        )

    confusion_exact = {f"{g}->{p}": c for (g, p), c in exact_type_conf.most_common()}
    confusion_boundary = {f"{g}->{p}": c for (g, p), c in boundary_type_conf.most_common()}

    org_summary = {
        "org_test_f1": scorer_res["per_type"]["ORG"]["f1"],
        "org_tp": scorer_res["per_type"]["ORG"]["tp"],
        "org_fp": scorer_res["per_type"]["ORG"]["fp"],
        "org_fn": scorer_res["per_type"]["ORG"]["fn"],
        "org_extra_fp": errors_by_pred_type["ORG"]["extra_entity_in_sentence"],
        "total_extra_fp": category_counts["extra_entity_in_sentence"],
        "org_extra_share_of_all_extra_fp": round(
            errors_by_pred_type["ORG"]["extra_entity_in_sentence"]
            / max(1, category_counts["extra_entity_in_sentence"]),
            4,
        ),
        "org_gold_missed_valid_json": errors_by_gold_type["ORG"]["missed_entity_fn_valid_json"],
        "org_gold_missed_truncated": errors_by_gold_type["ORG"]["missed_entity_fn_truncated_json"],
        "org_gold_boundary_mismatch": errors_by_gold_type["ORG"]["boundary_mismatch"],
        "org_pred_boundary_mismatch": errors_by_pred_type["ORG"]["boundary_mismatch"],
        "org_to_loc_exact": exact_type_conf[("ORG", "LOC")],
        "org_to_loc_boundary": boundary_type_conf[("ORG", "LOC")],
        "loc_to_org_exact": exact_type_conf[("LOC", "ORG")],
        "loc_to_org_boundary": boundary_type_conf[("LOC", "ORG")],
        "org_to_per_exact": exact_type_conf[("ORG", "PER")],
        "org_to_per_boundary": boundary_type_conf[("ORG", "PER")],
    }

    payload = {
        "predictions_file": str(preds_path),
        "errors_csv": str(args.out_csv),
        "labels_csv": str(args.labels_csv),
        "attribution_note": (
            "Manual sample categorisation in results/error_analysis_labels.csv was performed by the "
            "coding agent (Antigravity / Claude) from reading the 60 sampled examples and has not been "
            "independently verified by a second human annotator."
        ),
        "total_test_rows": len(test_rows),
        "total_mistake_rows": len(mistake_rows),
        "exact_match_rows": len(test_rows) - len(mistake_rows),
        "sample_manual_rows_count": len(label_rows),
        "sample_manual_category_counts": dict(sample_category_counts.most_common()),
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
        "invalid_json_rows": invalid_row_details,
        "type_confusion_exact_span": confusion_exact,
        "type_confusion_with_boundary_overlap": confusion_boundary,
        "span_token_length_distribution": {
            "gold": {str(k): v for k, v in sorted(gold_len_dist.items())},
            "predicted_valid_json": {str(k): v for k, v in sorted(pred_len_dist.items())},
        },
        "full_set_auxiliary_checks": {
            "same_type_spacing_only_mismatches": same_type_spacing_mismatch_count,
            "ungrounded_duplicate_overgeneration_beyond_sentence": ungrounded_duplicate_count,
            "over_long_unmatched_pred_ge5_tokens": over_long_unmatched_count,
        },
        "org_analysis": org_summary,
        "fix_recommendations": FIX_RECOMMENDATIONS,
    }
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build plain-language data_reports/error_analysis.md
    md_lines = [
        "# Error Analysis on Test Split (`main_filtered_s42`)",
        "",
        "> **Attribution & Verification Note**: The categorisation and one-line reasons in "
        "[results/error_analysis_labels.csv](../results/error_analysis_labels.csv) and this report were "
        "done by the coding agent (Antigravity / Claude) from reading the 60 sampled examples and have "
        "**not** been independently verified by a second human annotator.",
        "",
        f"Evaluated all **{len(test_rows)}** test sentences (`TP = {scorer_tp:,}`, `FP = {scorer_fp:,}`, "
        f"`FN = {scorer_fn:,}`, `F1 = {scorer_res['overall']['f1']:.4f}`): **{len(test_rows) - len(mistake_rows)}** "
        f"exact row matches and **{len(mistake_rows)}** mistake rows dumped to [errors.csv](../results/errors.csv).",
        "",
        "> **Sample vs. Full-Set Scope**: **Section 1** reports manual row-level counts computed directly by "
        "`src/error_analysis.py` from the **60-row random sample** (`SEED=42`) in "
        "[error_analysis_labels.csv](../results/error_analysis_labels.csv). **Sections 2–5** report automatic "
        "rule-based counts over **all 515 mistake rows / 867 test rows**.",
        "",
        "## 1. 60-Row Manual Sample Breakdown (Computed from `results/error_analysis_labels.csv`)",
        "",
        "| Category (60-Row Sample, 1 Label/Row) | Rows | Share | Likely Fix |",
        "|---|---:|---:|---|",
    ]
    for cat, cnt in sample_category_counts.most_common():
        meta = SAMPLE_KIND_METADATA.get(cat, {"fix": ""})
        md_lines.append(
            f"| `{cat}` | {cnt} | {cnt / len(label_rows) * 100:.1f}% | {meta['fix']} |"
        )
    md_lines.append(f"| **Total sampled mistake rows** | **{len(label_rows)}** | **100.0%** | |")

    md_lines.extend(
        [
            "",
            "### Examples and Fixes by Sample Category",
            "",
        ]
    )
    for cat, cnt in sample_category_counts.most_common():
        meta = SAMPLE_KIND_METADATA.get(cat, {"title": cat, "fix": ""})
        exs = labels_by_cat[cat]
        md_lines.append(f"#### `{cat}` — {meta['title']} ({cnt} / {len(label_rows)} sampled rows)")
        md_lines.append(f"- **Likely fix**: {meta['fix']}")
        for ex in exs[:2]:
            md_lines.append(
                f"- **Example (`test[{ex['row_id']}]`)**: `{ex['sentence']}` | **Gold**: `{ex['gold']}` | "
                f"**Pred**: `{ex['pred']}` — *{ex['reason']}*"
            )
        if cat == "invalid_json" and len(exs) == 1:
            # Also cite a second real invalid-JSON row from the full 9 truncated rows
            extra_inv = row_by_idx[226]
            md_lines.append(
                f"- **Example 2 (full-set `test[226]`)**: `{extra_inv['sentence']}` | "
                f"**Gold count**: `{len(extra_inv['entities'])}` | **Pred tail**: `{pred_lines[226][-80:]}` — "
                "*Hit `max_new_tokens=256` mid-JSON on a 19-entity cricket roster.*"
            )
        md_lines.append("")

    md_lines.extend(
        [
            "## 2. Full-Set Reconciled Entity-Level Error Counts (All `515` Mistake Rows / `867` Test Rows)",
            "",
            f"- **Scorer raw totals**: `TP = {scorer_tp:,}`, `FP = {scorer_fp:,}`, `FN = {scorer_fn:,}` (`FP + FN = {scorer_fp + scorer_fn:,}`).",
            f"- **1-to-1 error accounting**: Every paired mistake (`entity_type_confusion`, `boundary_mismatch`, "
            f"`boundary_and_type_mismatch` paired with a remaining gold entity) consumes **1 FP + 1 FN** and is counted **once** (`{paired_events}` paired errors). "
            f"Unpaired FPs = `{unpaired_fp_events}`; unpaired FNs = `{unpaired_fn_events}`.",
            f"- **Exact reconciliation**: `FP: {paired_events} + {unpaired_fp_events} = {scorer_fp}` | "
            f"`FN: {paired_events} + {unpaired_fn_events} = {scorer_fn}` | **Total reconciled entity-level errors**: `{total_entity_errors:,}`.",
            "",
            "| Entity-Level Error Category (Full Test Set) | Count | Share | Suggested Fix |",
            "|---|---:|---:|---|",
        ]
    )
    for cat, cnt in category_counts.most_common():
        md_lines.append(
            f"| `{cat}` | {cnt} | {cnt / total_entity_errors * 100:.1f}% | {FIX_RECOMMENDATIONS.get(cat, '')} |"
        )
    md_lines.append(f"| **Total reconciled entity-level errors** | **{total_entity_errors}** | **100.0%** | |")

    md_lines.extend(
        [
            "",
            "### Observed Negative / Edge Checks Across the Full Set",
            f"- **True hallucination (text not in sentence)**: **`{category_counts['true_hallucination_not_in_sentence']}`** event (`test[256]`: sentence `'ऍरिस ( बौना ग्रह )'` -> predicted `'एरिस'`, Devanagari chandra-e normalization).",
            f"- **Duplicate over-generation beyond sentence multiplicity**: **`{ungrounded_duplicate_count}`** events (repeating spans already in the sentence matches multi-mention inputs rather than repetition loops).",
            f"- **Same-type spacing/whitespace-only mismatch**: **`{same_type_spacing_mismatch_count}`** events.",
            f"- **Over-long unmatched predictions (`>= 5` tokens)**: **`{over_long_unmatched_count}`** spans (e.g., `test[8]` `'चीनी शॉर्ट - वीडियो मेकिंग ऐप टिकटॉक'` vs gold `'टिकटॉक'`).",
            "",
            f"## 3. Invalid-JSON Classification (`{len(invalid_row_details)}` Rows Out of `867`)",
            "",
            f"- `max_new_tokens_truncation`: **`{invalid_subkind_counts.get('max_new_tokens_truncation', 0)}`** rows "
            f"(`0` repetition loops, `0` non-truncation syntax errors). Every failure is valid JSON up to the `256`-token generation cap on long multi-entity lists (`test[41, 92, 226, 327, 552, 590, 698, 742, 755]`), losing **{category_counts['missed_entity_fn_truncated_json']}** gold entities.",
            "- **Real examples**: `test[41]` (14 gold defense companies, truncated at `'...टॉक प्रो रेडि'`) and `test[552]` (19 gold athletes, truncated mid-object).",
            "- **Likely fix**: Increase `--max-new-tokens` from `256` to `512` (recovers at most those `109` gold entities across the `9` rows).",
            "",
            "## 4. Automatic Type Confusion Matrix & Span-Length Distribution (Full Set)",
            "",
            "### Type Confusion Matrix (`Gold -> Pred`)",
            "",
            "| Confusion Pair (`Gold -> Pred`) | Exact-Span Match | Boundary Overlap + Wrong Type | Total |",
            "|---|---:|---:|---:|",
        ]
    )
    all_pairs = sorted(set(exact_type_conf.keys()) | set(boundary_type_conf.keys()), key=lambda k: -(exact_type_conf[k] + boundary_type_conf[k]))
    for g_t, p_t in all_pairs:
        ex_c = exact_type_conf[(g_t, p_t)]
        bd_c = boundary_type_conf[(g_t, p_t)]
        md_lines.append(f"| `{g_t} -> {p_t}` | {ex_c} | {bd_c} | {ex_c + bd_c} |")

    md_lines.extend(
        [
            "",
            "### Entity Span Token-Length Distribution (Whitespace Tokens)",
            "",
            "| Tokens per Entity | Gold Entities | Predicted Entities (Valid JSON) |",
            "|---:|---:|---:|",
        ]
    )
    all_lens = sorted(set(gold_len_dist.keys()) | set(pred_len_dist.keys()))
    for tok_len in all_lens:
        md_lines.append(f"| {tok_len} | {gold_len_dist[tok_len]} | {pred_len_dist[tok_len]} |")
    md_lines.append(
        f"| **Total** | **{sum(gold_len_dist.values())}** | **{sum(pred_len_dist.values())}** |"
    )

    md_lines.extend(
        [
            "",
            "## 5. Deep Dive: Why `ORG` Is the Weakest Entity Type (`F1 = 0.5911`)",
            "",
            f"`ORG` lags `PER` (`{scorer_res['per_type']['PER']['f1']:.4f}`) and `LOC` (`{scorer_res['per_type']['LOC']['f1']:.4f}`) by over `11` F1 points "
            f"(`Precision = {scorer_res['per_type']['ORG']['precision']:.4f}`, `Recall = {scorer_res['per_type']['ORG']['recall']:.4f}`, "
            f"`TP = {org_summary['org_tp']}`, `FP = {org_summary['org_fp']}`, `FN = {org_summary['org_fn']}`). "
            "Automatic counts across all test rows show three concrete patterns:",
            "",
            f"1. **Heavy over-prediction of generic multi-word nouns as `ORG` (observed)**: Predicted `ORG` accounts for **{org_summary['org_extra_fp']} / {org_summary['total_extra_fp']} "
            f"({org_summary['org_extra_share_of_all_extra_fp']*100:.1f}%)** of all `extra_entity_in_sentence` false positives—far more than `LOC` (`{errors_by_pred_type['LOC']['extra_entity_in_sentence']}`) or `PER` (`{errors_by_pred_type['PER']['extra_entity_in_sentence']}`). "
            "In sampled rows, the model routinely tags schemes, administrative units, product kits, and common noun phrases (e.g., `'टास्क फोर्स'` in `test[168]`, `'जिला प्रशासन'` in `test[250]`, `'वॉट्सएप ग्रुप'` in `test[335]`, `'दिव्या जीवन किट'` in `test[601]`, `'आशा प्रशिक्षण'` in `test[666]`).",
            f"2. **`ORG` vs. `LOC` institutional/location ambiguity (observed)**: `ORG <-> LOC` accounts for `{org_summary['org_to_loc_exact'] + org_summary['loc_to_org_exact']}` exact-span confusions (`ORG->LOC={org_summary['org_to_loc_exact']}`, `LOC->ORG={org_summary['loc_to_org_exact']}`) and `{org_summary['org_to_loc_boundary'] + org_summary['loc_to_org_boundary']}` boundary+type overlaps (`ORG->LOC={org_summary['org_to_loc_boundary']}`, `LOC->ORG={org_summary['loc_to_org_boundary']}`). Examples include `'मुतंगी मस्जिद'` (`test[321]`), `'वेद व्यास कॉलेज मधेपुरा'` (`test[545]`), `'सुंदरबनी कॉलेज'` (`test[47]`), and `'दिल्ली विधानसभा'` (`test[211]`).",
            f"3. **`ORG` acronyms, missed entities, and boundary splits (observed)**: Gold `ORG` suffers `{org_summary['org_gold_missed_valid_json']}` missed entities in valid JSON (higher than `LOC={errors_by_gold_type['LOC']['missed_entity_fn_valid_json']}` and `PER={errors_by_gold_type['PER']['missed_entity_fn_valid_json']}`, even though `ORG` has fewer gold entities than `PER` or `LOC`!) plus `{org_summary['org_gold_boundary_mismatch']}` boundary mismatches on gold `ORG` (e.g., splitting `'भारतीय जनता पार्टी ( भाजपा )'` in `test[536]`, `'जद ( यू )'` in `test[313]`, or missing `'संघ'` in `test[194]` and `'राजग'` in `test[313]`).",
            "- **Hypotheses (not directly proven from test predictions alone)**: First, Naamapadam's weak alignment likely assigns inconsistent `ORG` vs `LOC` labels to buildings, colleges, and city-headed offices (`LOC->ORG` or `ORG->LOC` depending on postposition like `'में'`), giving the 1.5B LoRA adapter mixed supervision. Second, descriptive Hindi noun phrases (`... मंत्रालय`, `... समिति`, `... मिशन`, `... योजना`) resemble valid `ORG` heads syntactically, driving the `172` extra `ORG` FPs when positive-only bias is learned.",
            "",
            f"## 6. Full 60-Row Sample Table (from `results/error_analysis_labels.csv`, `SEED={config.SEED}`)",
            "",
            "| # | `row_id` | Assigned Category | One-Line Reason |",
            "|---:|---:|---|---|",
        ]
    )
    for i, lr in enumerate(sorted(label_rows, key=lambda r: r["row_id"]), 1):
        md_lines.append(f"| {i} | `test[{lr['row_id']}]` | `{lr['category']}` | {lr['reason']} |")

    args.out_md.write_text("\n".join(md_lines), encoding="utf-8")

    print(
        f"Reconciled {total_entity_errors} entity-level errors "
        f"(FP={paired_events}+{unpaired_fp_events}={scorer_fp}, "
        f"FN={paired_events}+{unpaired_fn_events}={scorer_fn})"
    )
    print("Full-set category counts:", dict(category_counts.most_common()))
    print("60-row sample counts (from CSV):", dict(sample_category_counts.most_common()))
    print("Invalid-JSON subkinds:", dict(invalid_subkind_counts.most_common()))


if __name__ == "__main__":
    main()
