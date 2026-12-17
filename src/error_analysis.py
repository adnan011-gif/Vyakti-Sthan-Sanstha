"""Part 4 item 5: Dump every mistake to results/errors.csv and print 60 random mistakes."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.data_utils import build_test_rows, load_naamapadam_hi
from src.scorer import load_jsonl, normalize_entity_text, parse_prediction

FIX_RECOMMENDATIONS: dict[str, str] = {
    "invalid_json_or_schema": (
        "Add constrained JSON decoding (grammar/FSM) at inference and verify max_new_tokens headroom on long sentences."
    ),
    "entity_type_confusion": (
        "Weight or oversample hard disambiguation cases (e.g., ORG vs LOC for ministries/institutions, PER vs ORG for eponymous bodies) and clean probe-type noise more aggressively."
    ),
    "boundary_mismatch": (
        "Audit honourific/title conventions (e.g., श्री, मुख्यमंत्री) and trailing postposition stripping across training annotations so boundary rules stay consistent."
    ),
    "missed_entity_fn": (
        "Filter false-negative all-O training rows (where proper nouns were unlabelled by English-Hindi projection) and increase training coverage on rare/transliterated entities."
    ),
    "spurious_hallucination_fp": (
        "Verify generated spans against input sentence substrings and include clean negative (all-O) examples without generic noun/title over-tagging."
    ),
    "duplicate_overgeneration_fp": (
        "Deduplicate identical repeated spans in post-processing or penalize repetition during decoding."
    ),
}


def _analyze_row_mistakes(
    gold_entities: list[dict[str, str]],
    raw_pred: str,
) -> dict[str, Any] | None:
    """Return structured mistake details for a row, or None if exact match."""
    ok, pred_entities, reason = parse_prediction(raw_pred)
    if not ok:
        return {
            "kinds": ["invalid_json_or_schema"],
            "pred_entities": [],
            "wrong_type": [],
            "boundary": [],
            "fn": [{"text": e["text"], "type": e["type"]} for e in gold_entities],
            "fp": [],
            "dup_fp": [],
            "reason": reason,
        }

    gold_counts = Counter((normalize_entity_text(e["text"]), e["type"]) for e in gold_entities)
    pred_counts = Counter((normalize_entity_text(e["text"]), e["type"]) for e in pred_entities)
    if gold_counts == pred_counts:
        return None

    kinds: set[str] = set()
    dup_fp: list[dict[str, Any]] = []
    for key, pcnt in pred_counts.items():
        if key in gold_counts and pcnt > gold_counts[key]:
            kinds.add("duplicate_overgeneration_fp")
            dup_fp.append({"text": key[0], "type": key[1], "extra": pcnt - gold_counts[key]})

    unmatched_preds = list((pred_counts - gold_counts).elements())
    unmatched_gold = list((gold_counts - pred_counts).elements())

    gold_by_text: dict[str, set[str]] = {}
    for gt, gtype in unmatched_gold:
        gold_by_text.setdefault(gt, set()).add(gtype)

    wrong_type: list[dict[str, str]] = []
    boundary: list[dict[str, str]] = []
    spurious_fp: list[dict[str, str]] = []
    matched_gold_from_type_or_boundary: set[tuple[str, str]] = set()

    for pt, ptype in unmatched_preds:
        if pt in gold_by_text and ptype not in gold_by_text[pt]:
            kinds.add("entity_type_confusion")
            gtypes = sorted(gold_by_text[pt])
            wrong_type.append({"text": pt, "gold_type": "/".join(gtypes), "pred_type": ptype})
            for gtype in gtypes:
                matched_gold_from_type_or_boundary.add((pt, gtype))
        else:
            matched_gt = None
            for gt, gtype in unmatched_gold:
                if gtype == ptype and pt and gt and (pt in gt or gt in pt):
                    matched_gt = (gt, gtype)
                    break
            if matched_gt is not None:
                kinds.add("boundary_mismatch")
                boundary.append({"gold": matched_gt[0], "pred": pt, "type": ptype})
                matched_gold_from_type_or_boundary.add(matched_gt)
            else:
                kinds.add("spurious_hallucination_fp")
                spurious_fp.append({"text": pt, "type": ptype})

    missed_fn: list[dict[str, str]] = []
    for gt, gtype in unmatched_gold:
        if (gt, gtype) in matched_gold_from_type_or_boundary:
            continue
        if any(pt == gt and ptype != gtype for pt, ptype in unmatched_preds):
            continue
        if any(ptype == gtype and pt and gt and (pt in gt or gt in pt) for pt, ptype in unmatched_preds):
            continue
        kinds.add("missed_entity_fn")
        missed_fn.append({"text": gt, "type": gtype})

    if not kinds:
        kinds.add("missed_entity_fn" if missed_fn else "spurious_hallucination_fp")

    return {
        "kinds": sorted(kinds),
        "pred_entities": pred_entities,
        "wrong_type": wrong_type,
        "boundary": boundary,
        "fn": missed_fn,
        "fp": spurious_fp,
        "dup_fp": dup_fp,
        "reason": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump all mistakes to CSV and print 60 random ones.")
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

    ds = load_naamapadam_hi(verify_tags=False, splits_to_load=("test",))
    test_rows = build_test_rows(ds)
    assert len(pred_lines) == len(test_rows), (
        f"Expected {len(test_rows)} predictions, got {len(pred_lines)}"
    )

    kind_counts: Counter[str] = Counter()
    mistake_rows: list[dict[str, Any]] = []

    for row, raw_pred in zip(test_rows, pred_lines):
        detail = _analyze_row_mistakes(row["entities"], raw_pred)
        if detail is None:
            continue
        for k in detail["kinds"]:
            kind_counts[k] += 1
        mistake_rows.append(
            {
                "test_idx": row["test_idx"],
                "sentence": row["sentence"],
                "gold_entities": row["entities"],
                "pred_entities": detail["pred_entities"],
                "raw_pred": raw_pred,
                "mistake_kinds": detail["kinds"],
                "wrong_type": detail["wrong_type"],
                "boundary": detail["boundary"],
                "fn": detail["fn"],
                "fp": detail["fp"],
                "dup_fp": detail["dup_fp"],
            }
        )

    # Dump EVERY mistake row to results/errors.csv
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "test_idx",
        "mistake_kinds",
        "sentence",
        "gold_json",
        "pred_json",
        "raw_pred",
        "wrong_type",
        "boundary",
        "missed_fn",
        "spurious_fp",
        "duplicate_fp",
    ]
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in mistake_rows:
            writer.writerow(
                {
                    "test_idx": r["test_idx"],
                    "mistake_kinds": "|".join(r["mistake_kinds"]),
                    "sentence": r["sentence"],
                    "gold_json": json.dumps(r["gold_entities"], ensure_ascii=False),
                    "pred_json": json.dumps(r["pred_entities"], ensure_ascii=False),
                    "raw_pred": r["raw_pred"],
                    "wrong_type": json.dumps(r["wrong_type"], ensure_ascii=False),
                    "boundary": json.dumps(r["boundary"], ensure_ascii=False),
                    "missed_fn": json.dumps(r["fn"], ensure_ascii=False),
                    "spurious_fp": json.dumps(r["fp"], ensure_ascii=False),
                    "duplicate_fp": json.dumps(r["dup_fp"], ensure_ascii=False),
                }
            )

    rng = random.Random(config.SEED)
    sample_n = min(args.sample_size, len(mistake_rows))
    sampled = rng.sample(mistake_rows, sample_n) if mistake_rows else []
    sampled.sort(key=lambda r: r["test_idx"])

    sampled_kind_counts: Counter[str] = Counter()
    for r in sampled:
        for k in r["mistake_kinds"]:
            sampled_kind_counts[k] += 1

    payload = {
        "predictions_file": str(preds_path),
        "errors_csv": str(args.out_csv),
        "total_test_rows": len(test_rows),
        "total_mistake_rows": len(mistake_rows),
        "exact_match_rows": len(test_rows) - len(mistake_rows),
        "all_mistakes_kind_counts": dict(kind_counts.most_common()),
        "sampled_mistake_rows_count": len(sampled),
        "sampled_kind_counts": dict(sampled_kind_counts.most_common()),
        "fix_recommendations": FIX_RECOMMENDATIONS,
        "sampled_mistakes": sampled,
    }
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Error Analysis on Test Split",
        "",
        f"Analyzed predictions from `{preds_path.name}` across **{len(test_rows)}** test sentences "
        f"(**{len(mistake_rows)}** mistake rows dumped to `{args.out_csv.name}`; **{len(test_rows) - len(mistake_rows)}** exact matches).",
        "",
        "## 1. Mistake Counts by Kind",
        "",
        "| Mistake Kind | All Test Mistake Rows | Sampled Audit Rows (N=" + str(len(sampled)) + ") | Suggested Fix |",
        "|---|---:|---:|---|",
    ]
    for kind, cnt in kind_counts.most_common():
        md_lines.append(
            f"| `{kind}` | {cnt} | {sampled_kind_counts.get(kind, 0)} | {FIX_RECOMMENDATIONS.get(kind, '')} |"
        )

    md_lines.extend(["", f"## 2. Sampled Mistakes ({len(sampled)} Random Rows, Seed {config.SEED})", ""])
    for i, ex in enumerate(sampled, 1):
        md_lines.append(f"### {i}. `test[{ex['test_idx']}]` — Kinds: `{', '.join(ex['mistake_kinds'])}`")
        md_lines.append(f"- **Sentence**: `{ex['sentence']}`")
        md_lines.append(f"- **Gold**: `{json.dumps(ex['gold_entities'], ensure_ascii=False)}`")
        md_lines.append(f"- **Pred**: `{ex['raw_pred']}`")
        md_lines.append("")

    args.out_md.write_text("\n".join(md_lines), encoding="utf-8")

    print(
        f"Dumped {len(mistake_rows)} mistake rows to {args.out_csv}; "
        f"saved {args.out_json} and {args.out_md}"
    )
    print(f"\n=== {len(sampled)} Random Mistakes (seed={config.SEED}) ===")
    for i, ex in enumerate(sampled, 1):
        print(f"[{i}/{len(sampled)}] test[{ex['test_idx']}] ({', '.join(ex['mistake_kinds'])})")
        print(f"  SENT: {ex['sentence']}")
        print(f"  GOLD: {json.dumps(ex['gold_entities'], ensure_ascii=False)}")
        print(f"  PRED: {ex['raw_pred']}")


if __name__ == "__main__":
    main()
