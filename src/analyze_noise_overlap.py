"""Step 2: Audit label noise (train/val only) and exact/normalised split overlaps."""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import ClassLabel, Dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.data_utils import (
    bio_to_entities,
    extract_entity_spans,
    get_label_feature,
    load_naamapadam_hi,
    normalize_text,
    tags_to_names,
)

# Token-level regexes for train/val noise auditing
LEADING_COMBINING_RE = re.compile(
    r"^[\u0900-\u0903\u093A-\u094F\u0951-\u0957\u0962-\u0963\u094D]"
)
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff]")
DIGIT_ONLY_RE = re.compile(r"^[0-9\u0966-\u096F.,:/\-]+$")

# Unambiguous Hindi closed-class function words (pronouns, postpositions, conjunctions, auxiliaries).
# Intentionally excludes 'आप' because it can legitimately denote 'आम आदमी पार्टी' (ORG).
HI_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "मैं",
        "हम",
        "तुम",
        "उन्होंने",
        "उसने",
        "मैंने",
        "हमने",
        "अपने",
        "अपनी",
        "अपना",
        "में",
        "के",
        "का",
        "की",
        "को",
        "से",
        "पर",
        "ने",
        "तक",
        "द्वारा",
        "है",
        "हैं",
        "था",
        "थे",
        "थी",
        "हूँ",
        "हूं",
        "हो",
        "होगा",
        "होगी",
        "होंगे",
        "और",
        "तथा",
        "एवं",
        "या",
        "कि",
        "तो",
        "भी",
        "ही",
        "नहीं",
        "ना",
        "यह",
        "वह",
        "ये",
        "वे",
        "इस",
        "उस",
        "इन",
        "उन",
        "कर",
        "किया",
        "कहा",
        "गया",
        "गई",
        "गए",
        "रहा",
        "रही",
        "रहे",
        "लिए",
        "साथ",
        "बाद",
        "पहले",
        "लेकिन",
        "मगर",
        "परंतु",
        "हालांकि",
        "क्योंकि",
        "इसलिए",
    }
)

# High-confidence proper-noun probe tokens to measure type confusion & false negatives in train/val
PROPER_NOUN_EXPECTED: dict[str, str] = {
    "भारत": "LOC",
    "दिल्ली": "LOC",
    "पाकिस्तान": "LOC",
    "मोदी": "PER",
    "कांग्रेस": "ORG",
    "भाजपा": "ORG",
}

MAX_EXAMPLES_PER_KIND = 4
MAX_READABLE_EXAMPLE_LEN = 36


def _is_punct_token(tok: str) -> bool:
    stripped = tok.strip()
    if not stripped:
        return False
    return all(unicodedata.category(ch).startswith(("P", "S")) for ch in stripped)


def _is_numeric_span(span_tokens: list[str]) -> bool:
    joined = "".join(t.strip() for t in span_tokens)
    return bool(DIGIT_ONLY_RE.match(joined)) and any(ch.isdigit() for ch in joined)


def _make_example(
    split_name: str,
    row_idx: int,
    tokens: list[str],
    tag_names: list[str],
    entities: list[dict[str, str]],
    note: str,
) -> dict[str, Any]:
    return {
        "split": split_name,
        "row_idx": row_idx,
        "tokens": list(tokens),
        "tags": list(tag_names),
        "extracted_entities": list(entities),
        "note": note,
    }


def _maybe_add_example(
    bucket: list[dict[str, Any]],
    example: dict[str, Any],
    seen_rows: set[tuple[str, int]],
) -> None:
    key = (example["split"], example["row_idx"])
    if len(bucket) >= MAX_EXAMPLES_PER_KIND or key in seen_rows:
        return
    # Prefer concise readable sentences for first slots, but always collect up to quota
    if len(example["tokens"]) <= MAX_READABLE_EXAMPLE_LEN or len(bucket) >= MAX_EXAMPLES_PER_KIND - 1:
        bucket.append(example)
        seen_rows.add(key)


def analyze_split_noise(
    ds_split: Dataset,
    split_name: str,
    label_feature: ClassLabel,
) -> dict[str, Any]:
    """Analyze machine-generated label noise on train or validation (never call on test)."""
    if split_name == "test":
        raise ValueError("Rule/noise analysis must only run on train/validation, never test.")

    n_rows = len(ds_split)
    counts: Counter[str] = Counter()
    examples: dict[str, list[dict[str, Any]]] = {
        "orphan_i_tags": [],
        "over_extended_spans": [],
        "punct_only_entities": [],
        "punct_edged_entities": [],
        "adjacent_same_b_splits": [],
        "function_word_entities": [],
        "numeric_only_entities": [],
        "broken_devanagari_or_zw": [],
        "type_confusion_proper_nouns": [],
        "missed_proper_nouns_in_all_o": [],
    }
    seen_per_kind: dict[str, set[tuple[str, int]]] = {k: set() for k in examples}
    probe_stats: dict[str, Counter[str]] = {tok: Counter() for tok in PROPER_NOUN_EXPECTED}

    for row_idx, (tokens, tag_ids) in enumerate(zip(ds_split["tokens"], ds_split["ner_tags"])):
        tag_names = tags_to_names(tag_ids, label_feature)
        spans, orphan_i_cnt = extract_entity_spans(tokens, tag_names)
        entities = [{"text": sp["text"], "type": sp["type"]} for sp in spans]

        if orphan_i_cnt > 0:
            counts["orphan_i_rows"] += 1
            counts["orphan_i_tags"] += orphan_i_cnt
            _maybe_add_example(
                examples["orphan_i_tags"],
                _make_example(
                    split_name,
                    row_idx,
                    tokens,
                    tag_names,
                    entities,
                    f"{orphan_i_cnt} orphan I-* tag(s) treated as entity start",
                ),
                seen_per_kind["orphan_i_tags"],
            )

        has_over_ext = False
        has_punct_only = False
        has_punct_edge = False
        has_func_ent = False
        has_num_ent = False
        has_broken_dev = False

        for sp in spans:
            sp_toks = sp["tokens"]
            if len(sp_toks) >= 8:
                has_over_ext = True
                _maybe_add_example(
                    examples["over_extended_spans"],
                    _make_example(
                        split_name,
                        row_idx,
                        tokens,
                        tag_names,
                        entities,
                        f"Span of {len(sp_toks)} tokens ({sp['type']}): '{sp['text']}'",
                    ),
                    seen_per_kind["over_extended_spans"],
                )
            if all(_is_punct_token(t) for t in sp_toks):
                has_punct_only = True
                _maybe_add_example(
                    examples["punct_only_entities"],
                    _make_example(
                        split_name,
                        row_idx,
                        tokens,
                        tag_names,
                        entities,
                        f"Punctuation-only entity '{sp['text']}' ({sp['type']})",
                    ),
                    seen_per_kind["punct_only_entities"],
                )
            elif _is_punct_token(sp_toks[0]) or _is_punct_token(sp_toks[-1]):
                has_punct_edge = True
                _maybe_add_example(
                    examples["punct_edged_entities"],
                    _make_example(
                        split_name,
                        row_idx,
                        tokens,
                        tag_names,
                        entities,
                        f"Punctuation on span edge: '{sp['text']}' ({sp['type']})",
                    ),
                    seen_per_kind["punct_edged_entities"],
                )

            if len(sp_toks) == 1 and sp_toks[0] in HI_FUNCTION_WORDS:
                has_func_ent = True
                _maybe_add_example(
                    examples["function_word_entities"],
                    _make_example(
                        split_name,
                        row_idx,
                        tokens,
                        tag_names,
                        entities,
                        f"Closed-class function word '{sp_toks[0]}' tagged as {sp['type']}",
                    ),
                    seen_per_kind["function_word_entities"],
                )

            if _is_numeric_span(sp_toks):
                has_num_ent = True
                _maybe_add_example(
                    examples["numeric_only_entities"],
                    _make_example(
                        split_name,
                        row_idx,
                        tokens,
                        tag_names,
                        entities,
                        f"Numeric/date-only span '{sp['text']}' tagged as {sp['type']}",
                    ),
                    seen_per_kind["numeric_only_entities"],
                )

            if any(LEADING_COMBINING_RE.match(t) or ZERO_WIDTH_RE.search(t) for t in sp_toks):
                has_broken_dev = True
                _maybe_add_example(
                    examples["broken_devanagari_or_zw"],
                    _make_example(
                        split_name,
                        row_idx,
                        tokens,
                        tag_names,
                        entities,
                        f"Broken Devanagari matra/zero-width char inside '{sp['text']}' ({sp['type']})",
                    ),
                    seen_per_kind["broken_devanagari_or_zw"],
                )

        # Also catch leading-combining token sitting next to a tagged entity boundary
        if not has_broken_dev:
            for i in range(1, len(tokens)):
                if LEADING_COMBINING_RE.match(tokens[i]) and (
                    tag_names[i] != "O" or tag_names[i - 1] != "O"
                ):
                    has_broken_dev = True
                    _maybe_add_example(
                        examples["broken_devanagari_or_zw"],
                        _make_example(
                            split_name,
                            row_idx,
                            tokens,
                            tag_names,
                            entities,
                            f"Broken Devanagari boundary '{tokens[i-1]} | {tokens[i]}' ({tag_names[i-1]} | {tag_names[i]})",
                        ),
                        seen_per_kind["broken_devanagari_or_zw"],
                    )
                    break

        # Adjacent same-type B-X B-X splits
        has_adj_same_b = False
        for i in range(len(tag_names) - 1):
            if tag_names[i].startswith("B-") and tag_names[i + 1] == tag_names[i]:
                has_adj_same_b = True
                _maybe_add_example(
                    examples["adjacent_same_b_splits"],
                    _make_example(
                        split_name,
                        row_idx,
                        tokens,
                        tag_names,
                        entities,
                        f"Adjacent {tag_names[i]} tags on '{tokens[i]}' and '{tokens[i+1]}'",
                    ),
                    seen_per_kind["adjacent_same_b_splits"],
                )
                break

        # Probe unambiguous proper nouns for type confusion & missed entities (false negatives)
        is_all_o = all(t == "O" for t in tag_names)
        if is_all_o:
            counts["all_o_rows"] += 1

        row_type_confused = False
        row_missed_in_all_o = False
        for tok, tag in zip(tokens, tag_names):
            expected_type = PROPER_NOUN_EXPECTED.get(tok)
            if expected_type is None:
                continue
            probe_stats[tok][tag] += 1
            if tag == "O":
                if is_all_o:
                    row_missed_in_all_o = True
                    _maybe_add_example(
                        examples["missed_proper_nouns_in_all_o"],
                        _make_example(
                            split_name,
                            row_idx,
                            tokens,
                            tag_names,
                            entities,
                            f"All-O row contains proper noun '{tok}' (expected {expected_type})",
                        ),
                        seen_per_kind["missed_proper_nouns_in_all_o"],
                    )
            else:
                tag_type = tag[2:]
                # Flag clear cross-category confusions: PER vs LOC or ORG vs PER on unambiguous probes
                if (expected_type == "LOC" and tag_type == "PER") or (
                    expected_type == "PER" and tag_type in ("LOC", "ORG")
                ) or (expected_type == "ORG" and tag_type in ("PER", "LOC")):
                    row_type_confused = True
                    _maybe_add_example(
                        examples["type_confusion_proper_nouns"],
                        _make_example(
                            split_name,
                            row_idx,
                            tokens,
                            tag_names,
                            entities,
                            f"Probe '{tok}' (expected {expected_type}) tagged as {tag}",
                        ),
                        seen_per_kind["type_confusion_proper_nouns"],
                    )

        counts["over_extended_rows"] += int(has_over_ext)
        counts["punct_only_rows"] += int(has_punct_only)
        counts["punct_edged_rows"] += int(has_punct_edge)
        counts["adjacent_same_b_rows"] += int(has_adj_same_b)
        counts["function_word_rows"] += int(has_func_ent)
        counts["numeric_only_rows"] += int(has_num_ent)
        counts["broken_devanagari_or_zw_rows"] += int(has_broken_dev)
        counts["type_confusion_probe_rows"] += int(row_type_confused)
        counts["missed_proper_noun_all_o_rows"] += int(row_missed_in_all_o)

    return {
        "split": split_name,
        "rows": n_rows,
        "counts": dict(counts),
        "probe_tag_distributions": {tok: dict(cnt) for tok, cnt in probe_stats.items()},
        "examples": examples,
    }


def _within_split_dups(keys: list[Any], ignore_empty: bool = False) -> dict[str, int]:
    c = Counter(k for k in keys if not (ignore_empty and k == ""))
    total_non_empty = sum(c.values())
    unique_keys = len(c)
    dup_clusters = sum(1 for v in c.values() if v > 1)
    rows_in_dup_clusters = sum(v for v in c.values() if v > 1)
    extra_dup_rows = total_non_empty - unique_keys
    return {
        "total_rows": len(keys),
        "non_empty_rows": total_non_empty,
        "empty_key_rows": len(keys) - total_non_empty,
        "unique_keys": unique_keys,
        "duplicate_clusters": dup_clusters,
        "rows_in_duplicate_clusters": rows_in_dup_clusters,
        "extra_duplicate_rows": extra_dup_rows,
    }


def _cross_split_overlap(
    keys_a: list[Any],
    keys_b: list[Any],
    name_a: str,
    name_b: str,
    ignore_empty: bool = False,
) -> dict[str, Any]:
    ca = Counter(k for k in keys_a if not (ignore_empty and k == ""))
    cb = Counter(k for k in keys_b if not (ignore_empty and k == ""))
    inter = set(ca) & set(cb)
    return {
        "pair": f"{name_a}-{name_b}",
        "unique_overlapping_keys": len(inter),
        f"{name_a}_rows_matching": sum(ca[k] for k in inter),
        f"{name_b}_rows_matching": sum(cb[k] for k in inter),
    }


def analyze_overlaps(ds: Any) -> dict[str, Any]:
    """Compute within-split and cross-split overlaps on exact tokens and normalised text."""
    # Only read tokens (text) across splits; never read test labels here.
    exact_keys = {s: [tuple(toks) for toks in ds[s]["tokens"]] for s in ("train", "validation", "test")}
    norm_keys = {s: [normalize_text(toks) for toks in ds[s]["tokens"]] for s in ("train", "validation", "test")}

    within = {
        "exact": {
            "train-train": _within_split_dups(exact_keys["train"], ignore_empty=False),
            "validation-validation": _within_split_dups(exact_keys["validation"], ignore_empty=False),
            "test-test": _within_split_dups(exact_keys["test"], ignore_empty=False),
        },
        "normalised": {
            "train-train": _within_split_dups(norm_keys["train"], ignore_empty=True),
            "validation-validation": _within_split_dups(norm_keys["validation"], ignore_empty=True),
            "test-test": _within_split_dups(norm_keys["test"], ignore_empty=True),
        },
    }

    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    cross = {
        "exact": {
            f"{a}-{b}": _cross_split_overlap(exact_keys[a], exact_keys[b], a, b, ignore_empty=False)
            for a, b in pairs
        },
        "normalised": {
            f"{a}-{b}": _cross_split_overlap(norm_keys[a], norm_keys[b], a, b, ignore_empty=True)
            for a, b in pairs
        },
    }

    # Compute exact-OR-normalised leakage unions against test (for Step 3 & Step 4 cleanup)
    test_exact_set = set(exact_keys["test"])
    test_norm_set = {k for k in norm_keys["test"] if k != ""}

    train_leak_indices = [
        i
        for i, (ex, nm) in enumerate(zip(exact_keys["train"], norm_keys["train"]))
        if ex in test_exact_set or (nm != "" and nm in test_norm_set)
    ]
    val_leak_indices = [
        i
        for i, (ex, nm) in enumerate(zip(exact_keys["validation"], norm_keys["validation"]))
        if ex in test_exact_set or (nm != "" and nm in test_norm_set)
    ]

    val_exact_set = set(exact_keys["validation"])
    val_norm_set = {k for k in norm_keys["validation"] if k != ""}
    train_val_overlap_indices = [
        i
        for i, (ex, nm) in enumerate(zip(exact_keys["train"], norm_keys["train"]))
        if ex in val_exact_set or (nm != "" and nm in val_norm_set)
    ]

    return {
        "within_split": within,
        "cross_split": cross,
        "leakage_summary": {
            "train_rows_overlapping_test_exact_or_norm": len(train_leak_indices),
            "validation_rows_overlapping_test_exact_or_norm": len(val_leak_indices),
            "train_rows_overlapping_val_exact_or_norm": len(train_val_overlap_indices),
        },
    }


def verify_test_integrity(ds_test: Dataset, label_feature: ClassLabel) -> dict[str, Any]:
    """Verify all 867 test rows remain intact in order and serialize cleanly with orphan-I convention."""
    assert len(ds_test) == 867, f"Expected 867 test rows, got {len(ds_test)}"
    empty_row_indices: list[int] = []
    orphan_i_rows = 0
    for idx, (tokens, tag_ids) in enumerate(zip(ds_test["tokens"], ds_test["ner_tags"])):
        if len(tokens) == 0:
            empty_row_indices.append(idx)
        tag_names = tags_to_names(tag_ids, label_feature)
        _, orph = bio_to_entities(tokens, tag_names)
        if orph > 0:
            orphan_i_rows += 1
    return {
        "test_rows": len(ds_test),
        "empty_row_indices": empty_row_indices,
        "test_orphan_i_rows_handled_by_convention": orphan_i_rows,
    }


def write_noise_overlap_report(report: dict[str, Any], out_path: Path) -> None:
    """Write data_reports/noise_and_overlap.md with tables and real examples."""
    tr = report["noise"]["train"]
    va = report["noise"]["validation"]
    ov = report["overlaps"]

    lines: list[str] = [
        "# Step 2: Label Noise & Split Overlap Audit (`ai4bharat/naamapadam`, config `hi`)",
        "",
        "Generated reproducibly by `src/analyze_noise_overlap.py`. All label-noise findings and "
        "examples below come strictly from `train` and `validation` (never `test`).",
        "",
        "## 1. Tag Mapping & Orphan `I-` Convention",
        "",
        f"- **ClassLabel mapping**: All tag IDs are mapped exclusively via `ClassLabel.names` (`{report['class_label_names']}`) with a full round-trip assertion against raw JSON string tags across all splits.",
        "- **Orphan `I-` convention**: Any `I-<TYPE>` tag not immediately preceded by `B-<TYPE>` or `I-<TYPE>` (sentence start, after `O`, or after a different entity type) is treated as **`B-<TYPE>` (entity start)**. Applied identically across `train`, `validation`, and `test`.",
        f"- **Rows affected by orphan `I-` convention**: **`{tr['counts'].get('orphan_i_rows', 0):,}`** `train` rows ({tr['counts'].get('orphan_i_rows', 0) / tr['rows'] * 100:.3f}%, {tr['counts'].get('orphan_i_tags', 0):,} tags) and **`{va['counts'].get('orphan_i_rows', 0):,}`** `validation` rows ({va['counts'].get('orphan_i_rows', 0) / va['rows'] * 100:.3f}%, {va['counts'].get('orphan_i_tags', 0):,} tags).",
        f"- **Test split integrity check**: All **`{report['test_integrity']['test_rows']}`** test rows preserved in exact order (including the {len(report['test_integrity']['empty_row_indices'])} empty rows at indices `{report['test_integrity']['empty_row_indices']}`).",
        "",
        "## 2. Label Error Summary (`train` & `validation` Only)",
        "",
        "| Error Kind | Train Rows (% of 985,787) | Validation Rows (% of 13,460) |",
        "|---|---:|---:|",
    ]

    kind_rows = [
        ("orphan_i_rows", "Orphan `I-` tags (`O`/`other -> I-X`)"),
        ("over_extended_rows", "Over-extended spans (`>= 8` tokens)"),
        ("punct_only_rows", "Punctuation-only entities"),
        ("punct_edged_rows", "Punctuation on entity span edges"),
        ("adjacent_same_b_rows", "Adjacent same-type `B-X B-X` splits"),
        ("function_word_rows", "Hindi closed-class function word as entity"),
        ("numeric_only_rows", "Numeric/date-only entity span"),
        ("broken_devanagari_or_zw_rows", "Broken Devanagari matra / zero-width char near entity"),
        ("type_confusion_probe_rows", "High-confidence proper-noun type confusion (probe set)"),
        ("missed_proper_noun_all_o_rows", "All-`O` rows containing unambiguous proper noun (probe FN)"),
    ]
    for key, label in kind_rows:
        tc = tr["counts"].get(key, 0)
        vc = va["counts"].get(key, 0)
        lines.append(
            f"| {label} | {tc:,} ({tc / tr['rows'] * 100:.3f}%) | {vc:,} ({vc / va['rows'] * 100:.3f}%) |"
        )

    lines.extend(
        [
            "",
            "### High-Confidence Proper Noun Probe (`train`)",
            "",
            "| Token (Expected) | O (Missed) | B-PER / I-PER | B-ORG / I-ORG | B-LOC / I-LOC |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for tok, exp in PROPER_NOUN_EXPECTED.items():
        d = tr["probe_tag_distributions"][tok]
        lines.append(
            f"| `{tok}` (`{exp}`) | {d.get('O', 0):,} | "
            f"{d.get('B-PER', 0):,} / {d.get('I-PER', 0):,} | "
            f"{d.get('B-ORG', 0):,} / {d.get('I-ORG', 0):,} | "
            f"{d.get('B-LOC', 0):,} / {d.get('I-LOC', 0):,} |"
        )

    lines.extend(["", "## 3. Real Examples per Label-Error Kind (`train`)", ""])
    section_titles = [
        ("orphan_i_tags", "3.1 Orphan `I-` Tags (Treated as Entity Start)"),
        ("over_extended_spans", "3.2 Over-Extended / Alignment-Bleed Spans (`>= 8` Tokens)"),
        ("punct_only_entities", "3.3 Punctuation-Only Entities"),
        ("punct_edged_entities", "3.4 Punctuation on Entity Span Edges"),
        ("adjacent_same_b_splits", "3.5 Adjacent Same-Type `B-X B-X` Splits"),
        ("function_word_entities", "3.6 Hindi Closed-Class Function Words Tagged as Entities"),
        ("numeric_only_entities", "3.7 Numeric / Date-Only Entities"),
        ("broken_devanagari_or_zw", "3.8 Broken Devanagari Matra Splits / Zero-Width Artifacts"),
        ("type_confusion_proper_nouns", "3.9 Entity-Type Confusion on Unambiguous Proper Nouns"),
        ("missed_proper_nouns_in_all_o", "3.10 Missed Entities (False Negatives) in All-`O` Rows"),
    ]

    for key, title in section_titles:
        lines.append(f"### {title}")
        lines.append("")
        for i, ex in enumerate(tr["examples"][key], 1):
            lines.append(f"**Example {i}** (`{ex['split']}[{ex['row_idx']}]` — {ex['note']}):")
            lines.append(f"- `tokens`: `{ex['tokens']}`")
            lines.append(f"- `tags`: `{ex['tags']}`")
            lines.append(f"- `extracted_entities`: `{json.dumps(ex['extracted_entities'], ensure_ascii=False)}`")
            lines.append("")

    lines.extend(
        [
            "## 4. Split Overlap & Duplicate Audit",
            "",
            "Normalised text = Unicode `NFC`, Unicode punctuation (`P*`) replaced with spaces, whitespace collapsed. "
            "Empty normalised strings (`''`, occurring only in 5 `test` rows: 3 empty + 2 punctuation-only; 0 in `train`/`validation`) "
            "are excluded from normalised duplicate/overlap matching.",
            "",
            "### 4.1 Within-Split Duplicates",
            "",
            "| Split | Total Rows | Exact Unique | Exact Extra Dups | Normalised Non-Empty Rows | Normalised Unique | Normalised Extra Dups |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for pair_key, s_label in [
        ("train-train", "train"),
        ("validation-validation", "validation"),
        ("test-test", "test (read-only; never dropped)"),
    ]:
        we = ov["within_split"]["exact"][pair_key]
        wn = ov["within_split"]["normalised"][pair_key]
        lines.append(
            f"| {s_label} | {we['total_rows']:,} | {we['unique_keys']:,} | {we['extra_duplicate_rows']:,} | "
            f"{wn['non_empty_rows']:,} | {wn['unique_keys']:,} | {wn['extra_duplicate_rows']:,} |"
        )

    lines.extend(
        [
            "",
            "### 4.2 Cross-Split Overlaps",
            "",
            "| Split Pair (A-B) | Exact Unique | Exact A Rows | Exact B Rows | Normalised Unique | Normalised A Rows | Normalised B Rows |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        pk = f"{a}-{b}"
        ce = ov["cross_split"]["exact"][pk]
        cn = ov["cross_split"]["normalised"][pk]
        lines.append(
            f"| `{pk}` | {ce['unique_overlapping_keys']:,} | {ce[f'{a}_rows_matching']:,} | {ce[f'{b}_rows_matching']:,} | "
            f"{cn['unique_overlapping_keys']:,} | {cn[f'{a}_rows_matching']:,} | {cn[f'{b}_rows_matching']:,} |"
        )

    ls = ov["leakage_summary"]
    lines.extend(
        [
            "",
            "### 4.3 Combined Leakage Summary (Exact OR Normalised)",
            "",
            f"- **`train` rows overlapping `test`**: **{ls['train_rows_overlapping_test_exact_or_norm']:,}** (to remove from `train` in Step 3).",
            f"- **`validation` rows overlapping `test`**: **{ls['validation_rows_overlapping_test_exact_or_norm']:,}** (critical: ~2.67% of validation / ~41.4% of test! Must be removed from `validation` before checkpoint selection).",
            f"- **`train` rows overlapping `validation`**: **{ls['train_rows_overlapping_val_exact_or_norm']:,}** (to remove from `train` in Step 3 so validation stays clean).",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.DATA_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    ds = load_naamapadam_hi(verify_tags=True)
    label_feature = get_label_feature(ds)

    test_integrity = verify_test_integrity(ds["test"], label_feature)
    train_noise = analyze_split_noise(ds["train"], "train", label_feature)
    val_noise = analyze_split_noise(ds["validation"], "validation", label_feature)
    overlaps = analyze_overlaps(ds)

    report: dict[str, Any] = {
        "dataset": config.DATASET_NAME,
        "config": config.DATASET_CONFIG,
        "class_label_names": list(label_feature.names),
        "orphan_i_convention": "Treat any orphan I-<TYPE> tag as B-<TYPE> (entity start).",
        "test_integrity": test_integrity,
        "noise": {
            "train": train_noise,
            "validation": val_noise,
        },
        "overlaps": overlaps,
    }

    json_out = config.RESULTS_DIR / "step2_noise_overlap.json"
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_out = config.DATA_REPORTS_DIR / "noise_and_overlap.md"
    write_noise_overlap_report(report, md_out)

    print(f"Saved {json_out} and {md_out}")
    print("Orphan-I train rows:", train_noise["counts"].get("orphan_i_rows", 0))
    print("Leakage summary:", overlaps["leakage_summary"])


if __name__ == "__main__":
    main()
