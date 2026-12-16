"""Step 4: Build hygiene-cleaned validation/ablation sets and noise-filtered training set."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from transformers import AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.analyze_noise_overlap import (
    HI_FUNCTION_WORDS,
    LEADING_COMBINING_RE,
    PROPER_NOUN_EXPECTED,
    ZERO_WIDTH_RE,
    _is_numeric_span,
    _is_punct_token,
)
from src.data_utils import (
    build_clean_validation_rows,
    build_test_rows,
    entities_to_json,
    extract_entity_spans,
    get_label_feature,
    load_naamapadam_hi,
    normalize_text,
    tags_to_names,
    tokens_to_sentence,
)
from src.prompts import build_sft_messages, render_chat_prompt

PROCESSED_DIR = config.DATA_DIR / "processed"


def _compute_split_stats(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    """Compute entity-type mix and sentence-length distribution for a row list."""
    n = len(rows)
    lengths = np.array([len(r["tokens"]) for r in rows], dtype=np.int64)
    type_counts: Counter[str] = Counter()
    all_o_rows = 0

    for r in rows:
        ents = r["entities"]
        if not ents:
            all_o_rows += 1
        for ent in ents:
            type_counts[ent["type"]] += 1

    total_ents = sum(type_counts.values())
    type_mix = {
        t: {
            "count": int(type_counts[t]),
            "share": round(type_counts[t] / total_ents, 6) if total_ents else 0.0,
        }
        for t in config.ENTITY_TYPES
    }

    length_dist = {
        "min": int(lengths.min()) if n else 0,
        "p25": round(float(np.percentile(lengths, 25)), 2) if n else 0.0,
        "median": round(float(np.median(lengths)), 2) if n else 0.0,
        "mean": round(float(lengths.mean()), 2) if n else 0.0,
        "p75": round(float(np.percentile(lengths, 75)), 2) if n else 0.0,
        "p95": round(float(np.percentile(lengths, 95)), 2) if n else 0.0,
        "p99": round(float(np.percentile(lengths, 99)), 2) if n else 0.0,
        "max": int(lengths.max()) if n else 0,
    }

    return {
        "label": label,
        "rows": n,
        "all_o_rows": all_o_rows,
        "all_o_share": round(all_o_rows / n, 6) if n else 0.0,
        "total_entities": int(total_ents),
        "entities_per_row": round(total_ents / n, 4) if n else 0.0,
        "entity_type_mix": type_mix,
        "sentence_length_tokens": length_dist,
    }


def _analyze_conflicting_duplicate_groups(raw_train_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Count duplicate groups in raw train that carry conflicting labels."""
    by_exact: dict[tuple[str, ...], list[int]] = defaultdict(list)
    by_norm: dict[str, list[int]] = defaultdict(list)

    for idx, r in enumerate(raw_train_rows):
        by_exact[tuple(r["tokens"])].append(idx)
        nm = normalize_text(r["tokens"])
        if nm:
            by_norm[nm].append(idx)

    exact_dup_groups = 0
    exact_conflict_tag_groups = 0
    exact_conflict_entity_groups = 0
    exact_conflict_rows = 0
    examples: list[dict[str, Any]] = []

    for tok_key, idxs in by_exact.items():
        if len(idxs) < 2:
            continue
        exact_dup_groups += 1
        tag_seqs = {tuple(raw_train_rows[i]["tag_names"]) for i in idxs}
        ent_jsons = {raw_train_rows[i]["target_json"] for i in idxs}
        if len(tag_seqs) > 1:
            exact_conflict_tag_groups += 1
        if len(ent_jsons) > 1:
            exact_conflict_entity_groups += 1
            exact_conflict_rows += len(idxs)
            if len(examples) < 3:
                examples.append(
                    {
                        "sentence": raw_train_rows[idxs[0]]["sentence"],
                        "occurrences": len(idxs),
                        "distinct_entity_outputs": sorted(ent_jsons),
                    }
                )

    norm_dup_groups = 0
    norm_conflict_entity_groups = 0
    norm_conflict_rows = 0
    norm_examples: list[dict[str, Any]] = []
    for nm_key, idxs in by_norm.items():
        if len(idxs) < 2:
            continue
        norm_dup_groups += 1
        ent_jsons = {raw_train_rows[i]["target_json"] for i in idxs}
        if len(ent_jsons) > 1:
            norm_conflict_entity_groups += 1
            norm_conflict_rows += len(idxs)
            if len(norm_examples) < 3:
                norm_examples.append(
                    {
                        "sentence": raw_train_rows[idxs[0]]["sentence"],
                        "occurrences": len(idxs),
                        "distinct_entity_outputs": sorted(ent_jsons),
                    }
                )

    return {
        "exact_duplicate_groups": exact_dup_groups,
        "exact_groups_conflicting_bio_tags": exact_conflict_tag_groups,
        "exact_groups_conflicting_entities": exact_conflict_entity_groups,
        "exact_rows_in_conflicting_entity_groups": exact_conflict_rows,
        "normalised_duplicate_groups": norm_dup_groups,
        "normalised_groups_conflicting_entities": norm_conflict_entity_groups,
        "normalised_rows_in_conflicting_entity_groups": norm_conflict_rows,
        "examples": examples if examples else norm_examples,
    }


def _row_noise_reasons(row: dict[str, Any]) -> dict[str, bool]:
    """Evaluate all 8 locked Step 4 noise predicates on a single row (train/val only)."""
    tokens: list[str] = row["tokens"]
    tag_names: list[str] = row["tag_names"]
    spans: list[dict[str, Any]] = row["spans"]
    orphan_cnt: int = row["orphan_i_count"]

    n1_orphan = orphan_cnt > 0
    n2_over_ext = any(len(sp["tokens"]) >= 8 for sp in spans)
    n3_punct = any(
        all(_is_punct_token(t) for t in sp["tokens"])
        or _is_punct_token(sp["tokens"][0])
        or _is_punct_token(sp["tokens"][-1])
        for sp in spans
    )
    n4_func = any(
        len(sp["tokens"]) == 1 and sp["tokens"][0] in HI_FUNCTION_WORDS for sp in spans
    )
    n5_num = any(_is_numeric_span(sp["tokens"]) for sp in spans)

    n6_adj_b = any(
        tag_names[i].startswith("B-") and tag_names[i + 1] == tag_names[i]
        for i in range(len(tag_names) - 1)
    )

    n7_broken = any(
        LEADING_COMBINING_RE.match(t) or ZERO_WIDTH_RE.search(t)
        for sp in spans
        for t in sp["tokens"]
    )
    if not n7_broken:
        for i in range(1, len(tokens)):
            if LEADING_COMBINING_RE.match(tokens[i]) and (
                tag_names[i] != "O" or tag_names[i - 1] != "O"
            ):
                n7_broken = True
                break

    n8_probe_conf = False
    for tok, tag in zip(tokens, tag_names):
        exp = PROPER_NOUN_EXPECTED.get(tok)
        if exp is None or tag == "O":
            continue
        ttype = tag[2:]
        if (
            (exp == "LOC" and ttype == "PER")
            or (exp == "PER" and ttype in ("LOC", "ORG"))
            or (exp == "ORG" and ttype in ("PER", "LOC"))
        ):
            n8_probe_conf = True
            break

    return {
        "N1_orphan_i": n1_orphan,
        "N2_over_extended_ge8": n2_over_ext,
        "N3_punct_only_or_edge": n3_punct,
        "N4_function_word_entity": n4_func,
        "N5_numeric_only_entity": n5_num,
        "N6_adjacent_same_b": n6_adj_b,
        "N7_broken_devanagari_or_zw": n7_broken,
        "N8_probe_type_confusion": n8_probe_conf,
    }


def _estimate_qwen_token_budget(
    rows: list[dict[str, Any]],
    model_id: str,
    max_seq_len: int,
    num_runs: int = 3,
    epochs: int = 1,
) -> dict[str, Any]:
    """Compute exact Qwen SFT sequence lengths and T4 GPU time-budget estimates."""
    tok = AutoTokenizer.from_pretrained(model_id)
    sentences = [r["sentence"] for r in rows]
    rendered_list = [
        render_chat_prompt(
            tok,
            build_sft_messages(r["sentence"], r["target_json"]),
            add_generation_prompt=False,
        )
        for r in rows
    ]
    sent_lengths: list[int] = []
    sft_lengths: list[int] = []
    batch_sz = 1000
    for start in range(0, len(rows), batch_sz):
        s_enc = tok(
            sentences[start : start + batch_sz],
            add_special_tokens=False,
            return_length=True,
        )
        r_enc = tok(
            rendered_list[start : start + batch_sz],
            add_special_tokens=False,
            return_length=True,
        )
        sent_lengths.extend(s_enc["length"])
        sft_lengths.extend(r_enc["length"])

    sft_arr = np.array(sft_lengths, dtype=np.int64)
    sent_arr = np.array(sent_lengths, dtype=np.int64)
    exceeding_cap = int(np.sum(sft_arr > max_seq_len))
    effective_toks_per_ex = float(np.minimum(sft_arr, max_seq_len).mean())
    total_tokens_per_run = int(effective_toks_per_ex * len(rows) * epochs)

    # Conservative T4 (16 GB, fp16/QLoRA + grad checkpointing) throughput range: 2,000 - 3,000 tok/s
    est_hours_low = total_tokens_per_run / 3000.0 / 3600.0
    est_hours_high = total_tokens_per_run / 2000.0 / 3600.0

    return {
        "model_id": model_id,
        "subset_size": len(rows),
        "epochs": epochs,
        "max_seq_len": max_seq_len,
        "sentence_qwen_tokens": {
            "mean": round(float(sent_arr.mean()), 2),
            "median": round(float(np.median(sent_arr)), 2),
            "p95": round(float(np.percentile(sent_arr, 95)), 2),
            "p99": round(float(np.percentile(sent_arr, 99)), 2),
            "max": int(sent_arr.max()),
        },
        "sft_example_qwen_tokens": {
            "mean": round(float(sft_arr.mean()), 2),
            "median": round(float(np.median(sft_arr)), 2),
            "p95": round(float(np.percentile(sft_arr, 95)), 2),
            "p99": round(float(np.percentile(sft_arr, 99)), 2),
            "max": int(sft_arr.max()),
            "rows_exceeding_cap": exceeding_cap,
            "share_exceeding_cap": round(exceeding_cap / len(rows), 6),
        },
        "effective_mean_tokens_per_example": round(effective_toks_per_ex, 2),
        "tokens_per_run": total_tokens_per_run,
        "estimated_t4_hours_per_run_range": [
            round(est_hours_low, 3),
            round(est_hours_high, 3),
        ],
        "planned_runs": num_runs,
        "estimated_t4_hours_total_3_runs_range": [
            round(est_hours_low * num_runs, 3),
            round(est_hours_high * num_runs, 3),
        ],
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = ("sentence", "entities", "target_json", "tokens", "tag_names")
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            rec = {k: r[k] for k in keys}
            if "test_idx" in r:
                rec["test_idx"] = r["test_idx"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _write_step4_report(summary: dict[str, Any], out_path: Path) -> None:
    rule_log = summary["rule_log"]
    dups = summary["conflicting_duplicate_groups"]
    budget = summary["gpu_time_budget"]
    cmp_rows = summary["distributions"]

    lines = [
        "# Step 4: Data Preparation, Filtering Log & Budget Report",
        "",
        "Built reproducibly by `src/prepare_data.py` following [step4_decisions.md](step4_decisions.md).",
        "",
        "## 1. Sequential Rule Log (`train` & `validation`)",
        "",
        "| Stage / Rule | Group | Rows Before | Rows Removed | Rows After | % Removed (of stage input) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for entry in rule_log:
        pct = (entry["removed"] / entry["before"] * 100) if entry["before"] else 0.0
        lines.append(
            f"| `{entry['rule']}` | {entry['group']} | {entry['before']:,} | "
            f"{entry['removed']:,} | {entry['after']:,} | {pct:.3f}% |"
        )

    vs = summary["validation_cleaning"]
    lines.extend(
        [
            "",
            f"- **Validation cleaning**: `{vs['raw_validation_rows']:,}` raw $\\to$ "
            f"`-{vs['removed_test_overlap']}` test overlaps $\\to$ "
            f"`-{vs['removed_exact_duplicates']}` exact duplicates $\\to$ "
            f"**`{vs['clean_validation_rows']:,}`** clean validation rows.",
            f"- **Test set**: **`{summary['test_rows']}`** rows preserved in exact original order (never filtered or dropped).",
            "",
            "## 2. Conflicting-Label Duplicate Groups in Raw `train`",
            "",
            f"- Exact-token duplicate groups (`count >= 2`): **{dups['exact_duplicate_groups']:,}**",
            f"  - Groups with conflicting BIO tag sequences: **{dups['exact_groups_conflicting_bio_tags']:,}**",
            f"  - Groups with conflicting extracted entity JSONs: **{dups['exact_groups_conflicting_entities']:,}** (spanning {dups['exact_rows_in_conflicting_entity_groups']:,} rows)",
            f"- Normalised-text duplicate groups (`count >= 2`): **{dups['normalised_duplicate_groups']:,}**",
            f"  - Groups with conflicting extracted entity JSONs: **{dups['normalised_groups_conflicting_entities']:,}** (spanning {dups['normalised_rows_in_conflicting_entity_groups']:,} rows)",
            "",
        ]
    )
    if dups["examples"]:
        lines.append("### Sample Conflicting-Label Duplicate Groups")
        lines.append("")
        for i, ex in enumerate(dups["examples"], 1):
            lines.append(f"- **Group {i}** ({ex['occurrences']}x): `{ex['sentence']}`")
            for variant in ex["distinct_entity_outputs"][:3]:
                lines.append(f"  - `{variant}`")
        lines.append("")

    lines.extend(
        [
            "## 3. Before vs. After Distribution Comparison",
            "",
            "| Dataset Stage | Rows | All-O Rows (%) | Total Entities | Entities/Row | PER (%) | ORG (%) | LOC (%) | Len Min/Med/Mean/P95/Max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for d in cmp_rows:
        m = d["entity_type_mix"]
        ld = d["sentence_length_tokens"]
        lines.append(
            f"| {d['label']} | {d['rows']:,} | {d['all_o_rows']:,} ({d['all_o_share']*100:.2f}%) | "
            f"{d['total_entities']:,} | {d['entities_per_row']:.3f} | "
            f"{m['PER']['share']*100:.2f}% | {m['ORG']['share']*100:.2f}% | {m['LOC']['share']*100:.2f}% | "
            f"{ld['min']} / {ld['median']:.0f} / {ld['mean']:.2f} / {ld['p95']:.0f} / {ld['max']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Training Size & T4 GPU Time-Budget Estimate",
            "",
            f"- **Chosen training size (`N`)**: **`{budget['subset_size']:,}`** rows (1 epoch; paired with `{budget['subset_size']:,}`-row unfiltered ablation set from the hygiene-cleaned pool).",
            f"- **Tokenizer**: `{budget['model_id']}`",
            f"- **Sentence tokens (Qwen)**: mean `{budget['sentence_qwen_tokens']['mean']}`, median `{budget['sentence_qwen_tokens']['median']}`, p95 `{budget['sentence_qwen_tokens']['p95']}`, p99 `{budget['sentence_qwen_tokens']['p99']}`, max `{budget['sentence_qwen_tokens']['max']}`",
            f"- **Formatted SFT example tokens (system + sentence + chat template + target JSON)**: mean `{budget['sft_example_qwen_tokens']['mean']}`, median `{budget['sft_example_qwen_tokens']['median']}`, p95 `{budget['sft_example_qwen_tokens']['p95']}`, p99 `{budget['sft_example_qwen_tokens']['p99']}`, max `{budget['sft_example_qwen_tokens']['max']}`",
            f"- **Sequence length cap (`MAX_SEQ_LEN`)**: **`{budget['max_seq_len']}`** tokens (`{budget['sft_example_qwen_tokens']['rows_exceeding_cap']}` / {budget['subset_size']:,} = `{budget['sft_example_qwen_tokens']['share_exceeding_cap']*100:.3f}%` exceed cap).",
            f"- **Effective tokens per training run**: `{budget['tokens_per_run']:,}` tokens.",
            f"- **Estimated free-tier T4 (16 GB) GPU time** (at conservative 2,000–3,000 tok/s with QLoRA/LoRA + grad checkpointing): **`{budget['estimated_t4_hours_per_run_range'][0]:.2f}–{budget['estimated_t4_hours_per_run_range'][1]:.2f} hours` per run** (`{budget['estimated_t4_hours_total_3_runs_range'][0]:.2f}–{budget['estimated_t4_hours_total_3_runs_range'][1]:.2f} hours` total across 3 planned runs: 2 filtered seeds + 1 unfiltered ablation).",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")


def _sample_unique_norm(
    pool: list[dict[str, Any]],
    k: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically sample k rows from pool with zero normalised-text duplicates."""
    rng = random.Random(seed)
    indices = list(range(len(pool)))
    rng.shuffle(indices)
    chosen: list[dict[str, Any]] = []
    seen_norm: set[str] = set()
    for idx in indices:
        row = pool[idx]
        nm = normalize_text(row["tokens"])
        if nm in seen_norm:
            continue
        seen_norm.add(nm)
        chosen.append(row)
        if len(chosen) == k:
            break
    if len(chosen) < k:
        raise RuntimeError(f"Only {len(chosen)} unique-norm rows available, needed {k}")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Step 4 filtered, ablation, val, and test JSONL sets.")
    parser.add_argument("--subset-size", type=int, default=config.TRAIN_SUBSET_SIZE)
    parser.add_argument("--max-seq-len", type=int, default=config.MAX_SEQ_LEN)
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.DATA_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    ds = load_naamapadam_hi(verify_tags=True)
    label_feature = get_label_feature(ds)

    clean_val_rows, val_stats = build_clean_validation_rows(ds)
    test_rows = build_test_rows(ds)

    # Build lookup sets for test and validation leakage checks (text only, never test labels!)
    test_exact = {tuple(r["tokens"]) for r in test_rows}
    test_norm = {normalize_text(r["tokens"]) for r in test_rows if normalize_text(r["tokens"])}
    val_exact = {tuple(t) for t in ds["validation"]["tokens"]}
    val_norm = {normalize_text(t) for t in ds["validation"]["tokens"] if normalize_text(t)}

    # Load all raw train rows with canonical BIO->JSON extraction
    raw_train_rows: list[dict[str, Any]] = []
    for tokens, tag_ids in zip(ds["train"]["tokens"], ds["train"]["ner_tags"]):
        tag_names = tags_to_names(tag_ids, label_feature)
        spans, orphan_cnt = extract_entity_spans(tokens, tag_names)
        entities = [{"text": sp["text"], "type": sp["type"]} for sp in spans]
        raw_train_rows.append(
            {
                "tokens": list(tokens),
                "tag_names": tag_names,
                "spans": spans,
                "orphan_i_count": orphan_cnt,
                "sentence": tokens_to_sentence(tokens),
                "entities": entities,
                "target_json": entities_to_json(entities),
            }
        )

    conflict_summary = _analyze_conflicting_duplicate_groups(raw_train_rows)
    raw_stats = _compute_split_stats(raw_train_rows, "Raw train")

    rule_log: list[dict[str, Any]] = []

    # HYGIENE RULES (applied to BOTH filtered and unfiltered ablation pools)
    # H1: remove test overlap
    after_h1 = []
    for r in raw_train_rows:
        ex = tuple(r["tokens"])
        nm = normalize_text(r["tokens"])
        if ex in test_exact or (nm != "" and nm in test_norm):
            continue
        after_h1.append(r)
    rule_log.append(
        {
            "rule": "H1_remove_test_overlap",
            "group": "HYGIENE",
            "before": len(raw_train_rows),
            "removed": len(raw_train_rows) - len(after_h1),
            "after": len(after_h1),
        }
    )

    # H2: remove validation overlap
    after_h2 = []
    for r in after_h1:
        ex = tuple(r["tokens"])
        nm = normalize_text(r["tokens"])
        if ex in val_exact or (nm != "" and nm in val_norm):
            continue
        after_h2.append(r)
    rule_log.append(
        {
            "rule": "H2_remove_validation_overlap",
            "group": "HYGIENE",
            "before": len(after_h1),
            "removed": len(after_h1) - len(after_h2),
            "after": len(after_h2),
        }
    )

    # H3: dedupe exact duplicates
    seen_exact: set[tuple[str, ...]] = set()
    hygiene_pool: list[dict[str, Any]] = []
    for r in after_h2:
        ex = tuple(r["tokens"])
        if ex in seen_exact:
            continue
        seen_exact.add(ex)
        hygiene_pool.append(r)
    rule_log.append(
        {
            "rule": "H3_dedupe_exact_duplicates",
            "group": "HYGIENE",
            "before": len(after_h2),
            "removed": len(after_h2) - len(hygiene_pool),
            "after": len(hygiene_pool),
        }
    )

    hygiene_stats = _compute_split_stats(hygiene_pool, "Hygiene-only pool (ablation source)")

    # NOISE RULES (applied sequentially to filtered pool only; drop whole rows, never repair)
    noise_rules = (
        "N1_orphan_i",
        "N2_over_extended_ge8",
        "N3_punct_only_or_edge",
        "N4_function_word_entity",
        "N5_numeric_only_entity",
        "N6_adjacent_same_b",
        "N7_broken_devanagari_or_zw",
        "N8_probe_type_confusion",
    )

    # Precompute noise flags once per hygiene row, then apply sequentially to log exact order
    flagged = [(r, _row_noise_reasons(r)) for r in hygiene_pool]
    current = flagged
    for rule_name in noise_rules:
        next_rows = [(r, fl) for (r, fl) in current if not fl[rule_name]]
        rule_log.append(
            {
                "rule": rule_name,
                "group": "NOISE",
                "before": len(current),
                "removed": len(current) - len(next_rows),
                "after": len(next_rows),
            }
        )
        current = next_rows

    filtered_pool = [r for (r, _) in current]
    filtered_pool_stats = _compute_split_stats(filtered_pool, "Filtered pool (Hygiene + Noise)")

    # Subsample equal-sized training sets with fixed SEED=42 and zero normalised-text duplicates
    target_n = min(args.subset_size, len(filtered_pool), len(hygiene_pool))
    train_filtered = _sample_unique_norm(filtered_pool, target_n, config.SEED)
    train_ablation = _sample_unique_norm(hygiene_pool, target_n, config.SEED)

    filtered_sub_stats = _compute_split_stats(
        train_filtered, f"Filtered train subset (N={len(train_filtered):,})"
    )
    ablation_sub_stats = _compute_split_stats(
        train_ablation, f"Unfiltered ablation subset (N={len(train_ablation):,})"
    )

    # Write processed JSONL splits
    _write_jsonl(PROCESSED_DIR / "train_filtered.jsonl", train_filtered)
    _write_jsonl(PROCESSED_DIR / "train_ablation_unfiltered.jsonl", train_ablation)
    _write_jsonl(PROCESSED_DIR / "validation.jsonl", clean_val_rows)
    _write_jsonl(PROCESSED_DIR / "test.jsonl", test_rows)

    budget = _estimate_qwen_token_budget(
        train_filtered,
        model_id=config.BASE_MODEL_ID,
        max_seq_len=args.max_seq_len,
        num_runs=3,
        epochs=1,
    )

    summary = {
        "seed": config.SEED,
        "subset_size": len(train_filtered),
        "validation_cleaning": val_stats,
        "test_rows": len(test_rows),
        "rule_log": rule_log,
        "conflicting_duplicate_groups": conflict_summary,
        "distributions": [
            raw_stats,
            hygiene_stats,
            filtered_pool_stats,
            filtered_sub_stats,
            ablation_sub_stats,
        ],
        "gpu_time_budget": budget,
    }

    json_out = config.RESULTS_DIR / "step4_data_summary.json"
    json_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md_out = config.DATA_REPORTS_DIR / "step4_data_report.md"
    _write_step4_report(summary, md_out)

    print(f"Saved processed JSONLs to {PROCESSED_DIR}")
    print(f"Saved {json_out} and {md_out}")
    for entry in rule_log:
        print(f"  [{entry['group']}] {entry['rule']}: {entry['before']:,} -> {entry['after']:,} (-{entry['removed']:,})")
    print("Budget:", json.dumps(budget, indent=2))


if __name__ == "__main__":
    main()
