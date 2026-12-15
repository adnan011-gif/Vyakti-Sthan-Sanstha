"""Step 1: Load ai4bharat/naamapadam (hi), inspect splits, and check against the dataset card."""

from __future__ import annotations

import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from datasets import ClassLabel, Dataset, DatasetDict, Features, Sequence, Value
from huggingface_hub import hf_hub_download

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config

TAG_NAMES = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
TAG2ID = {name: i for i, name in enumerate(TAG_NAMES)}

LATIN_RE = re.compile(r"[A-Za-z]")
ASCII_DIGIT_RE = re.compile(r"[0-9]")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
DEVANAGARI_DIGIT_RE = re.compile(r"[\u0966-\u096F]")
# Combining Devanagari signs at token start (indicates broken syllable/matra split)
LEADING_COMBINING_RE = re.compile(r"^[\u0900-\u0903\u093A-\u094F\u0951-\u0957\u0962-\u0963]")
PUNCT_CHARS = set(".,!?;:\"'()[]{}।॥-/–—…|«»‘’“”")
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff]")

# Expected counts from the HF dataset card table (ai4bharat/naamapadam README.md)
CARD_SPLIT_COUNTS = {"train": 985787, "validation": 13460, "test": 437}

RAW_SPLIT_FILES = {
    "train": "hi_train.json",
    "validation": "hi_val.json",
    "test": "hi_test.json",
}


def load_naamapadam_hi() -> DatasetDict:
    """Load ai4bharat/naamapadam config 'hi' from the Hub archive into a DatasetDict.

    Reads data/hi_IndicNER_v1.0.zip directly so loading works across datasets>=4.0
    (where legacy dataset scripts like naamapadam.py are no longer executed),
    while preserving the exact schema defined in naamapadam.py.
    """
    zip_path = hf_hub_download(
        repo_id=config.DATASET_NAME,
        filename="data/hi_IndicNER_v1.0.zip",
        repo_type="dataset",
    )
    features = Features(
        {
            "tokens": Sequence(Value("string")),
            "ner_tags": Sequence(ClassLabel(names=TAG_NAMES)),
        }
    )
    splits: dict[str, Dataset] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for split_name, json_name in RAW_SPLIT_FILES.items():
            tokens_col: list[list[str]] = []
            tags_col: list[list[int]] = []
            with zf.open(json_name) as f:
                for line in f:
                    row = json.loads(line)
                    tokens_col.append(row["words"])
                    tags_col.append(
                        [TAG2ID[t] if isinstance(t, str) else int(t) for t in row["ner"]]
                    )
            splits[split_name] = Dataset.from_dict(
                {"tokens": tokens_col, "ner_tags": tags_col},
                features=features,
            )
    return DatasetDict(splits)


def inspect_raw_schema() -> dict[str, Any]:
    """Inspect raw JSON keys and tag value types inside hi_IndicNER_v1.0.zip."""
    zip_path = hf_hub_download(
        repo_id=config.DATASET_NAME,
        filename="data/hi_IndicNER_v1.0.zip",
        repo_type="dataset",
    )
    info: dict[str, Any] = {}
    with zipfile.ZipFile(zip_path) as zf:
        info["zip_files"] = zf.namelist()
        for split_name, json_name in RAW_SPLIT_FILES.items():
            key_sets: set[tuple[str, ...]] = set()
            tag_values: Counter[str] = Counter()
            tag_types: set[str] = set()
            with zf.open(json_name) as f:
                for line in f:
                    row = json.loads(line)
                    key_sets.add(tuple(sorted(row.keys())))
                    for t in row["ner"]:
                        tag_types.add(type(t).__name__)
                        tag_values[str(t)] += 1
            info[split_name] = {
                "raw_keys": [list(k) for k in sorted(key_sets)],
                "raw_tag_types": sorted(tag_types),
                "raw_tag_counts": dict(tag_values),
            }
    return info


def _has_attached_punct(tok: str) -> bool:
    if len(tok) <= 1:
        return False
    return any(ch in PUNCT_CHARS for ch in tok) and not all(ch in PUNCT_CHARS for ch in tok)


def inspect_split(ds: Dataset, split_name: str) -> dict[str, Any]:
    """Compute structural, length, entity, tokenisation, and script statistics for one split."""
    n_rows = len(ds)
    lengths: list[int] = []
    len_mismatch_rows = 0
    empty_rows = 0
    all_o_rows = 0

    b_counts: Counter[str] = Counter()
    i_counts: Counter[str] = Counter()
    orphan_i_counts: Counter[str] = Counter()

    total_tokens = 0
    empty_str_tokens = 0
    ws_inside_tokens = 0
    edge_ws_tokens = 0
    attached_punct_tokens = 0
    standalone_punct_tokens = 0
    leading_combining_tokens = 0
    latin_tokens = 0
    ascii_digit_tokens = 0
    devanagari_digit_tokens = 0
    zero_width_tokens = 0

    examples: dict[str, list[str]] = {
        "ws_inside": [],
        "attached_punct": [],
        "leading_combining": [],
        "latin": [],
        "zero_width": [],
        "spaced_entity": [],
    }

    for tokens, tags in zip(ds["tokens"], ds["ner_tags"]):

        if len(tokens) != len(tags):
            len_mismatch_rows += 1
        if len(tokens) == 0:
            empty_rows += 1
        lengths.append(len(tokens))

        if all(t == 0 for t in tags):
            all_o_rows += 1

        prev_type: str | None = None
        for pos, (tok, tag_id) in enumerate(zip(tokens, tags)):
            total_tokens += 1
            tag = TAG_NAMES[tag_id]
            if tag.startswith("B-"):
                etype = tag[2:]
                b_counts[etype] += 1
                prev_type = etype
                # Check if entity span has a single-letter/combining-like spaced fragment
                if len(examples["spaced_entity"]) < 5 and pos + 1 < len(tokens):
                    nxt_tag = TAG_NAMES[tags[pos + 1]]
                    if nxt_tag == f"I-{etype}" and LEADING_COMBINING_RE.match(tokens[pos + 1]):
                        span = [tok]
                        j = pos + 1
                        while j < len(tokens) and TAG_NAMES[tags[j]] == f"I-{etype}":
                            span.append(tokens[j])
                            j += 1
                        examples["spaced_entity"].append(f"{' | '.join(span)} ({etype})")
            elif tag.startswith("I-"):
                etype = tag[2:]
                i_counts[etype] += 1
                if prev_type != etype:
                    orphan_i_counts[etype] += 1
                prev_type = etype
            else:
                prev_type = None

            if tok == "":
                empty_str_tokens += 1
            if tok != tok.strip():
                edge_ws_tokens += 1
            if any(ch.isspace() for ch in tok.strip()):
                ws_inside_tokens += 1
                if len(examples["ws_inside"]) < 5:
                    examples["ws_inside"].append(repr(tok))
            if all(ch in PUNCT_CHARS for ch in tok) and tok:
                standalone_punct_tokens += 1
            elif _has_attached_punct(tok):
                attached_punct_tokens += 1
                if len(examples["attached_punct"]) < 5:
                    examples["attached_punct"].append(tok)
            if LEADING_COMBINING_RE.match(tok):
                leading_combining_tokens += 1
                if len(examples["leading_combining"]) < 5:
                    ctx = " ".join(tokens[max(0, pos - 1) : min(len(tokens), pos + 2)])
                    examples["leading_combining"].append(f"{repr(tok)} in '{ctx}'")
            if LATIN_RE.search(tok):
                latin_tokens += 1
                if len(examples["latin"]) < 5:
                    examples["latin"].append(tok)
            if ASCII_DIGIT_RE.search(tok):
                ascii_digit_tokens += 1
            if DEVANAGARI_DIGIT_RE.search(tok):
                devanagari_digit_tokens += 1
            if ZERO_WIDTH_RE.search(tok):
                zero_width_tokens += 1
                if len(examples["zero_width"]) < 5:
                    examples["zero_width"].append(repr(tok))

    arr = np.array(lengths, dtype=np.int64)
    length_stats = {
        "min": int(arr.min()) if n_rows else 0,
        "p25": float(np.percentile(arr, 25)) if n_rows else 0.0,
        "median": float(np.median(arr)) if n_rows else 0.0,
        "mean": float(arr.mean()) if n_rows else 0.0,
        "p75": float(np.percentile(arr, 75)) if n_rows else 0.0,
        "p95": float(np.percentile(arr, 95)) if n_rows else 0.0,
        "p99": float(np.percentile(arr, 99)) if n_rows else 0.0,
        "max": int(arr.max()) if n_rows else 0,
    }

    return {
        "split": split_name,
        "rows": n_rows,
        "card_rows": CARD_SPLIT_COUNTS[split_name],
        "row_diff_vs_card": n_rows - CARD_SPLIT_COUNTS[split_name],
        "len_mismatch_rows": len_mismatch_rows,
        "empty_rows": empty_rows,
        "all_o_rows": all_o_rows,
        "all_o_share": round(all_o_rows / n_rows, 6) if n_rows else 0.0,
        "length_distribution": length_stats,
        "entity_b_counts": {k: int(b_counts[k]) for k in config.ENTITY_TYPES},
        "entity_i_counts": {k: int(i_counts[k]) for k in config.ENTITY_TYPES},
        "orphan_i_counts": {k: int(orphan_i_counts[k]) for k in config.ENTITY_TYPES},
        "total_entities_b": int(sum(b_counts.values())),
        "total_tokens": total_tokens,
        "token_stats": {
            "empty_str_tokens": empty_str_tokens,
            "edge_ws_tokens": edge_ws_tokens,
            "ws_inside_tokens": ws_inside_tokens,
            "standalone_punct_tokens": standalone_punct_tokens,
            "attached_punct_tokens": attached_punct_tokens,
            "leading_combining_tokens": leading_combining_tokens,
            "latin_tokens": latin_tokens,
            "ascii_digit_tokens": ascii_digit_tokens,
            "devanagari_digit_tokens": devanagari_digit_tokens,
            "zero_width_tokens": zero_width_tokens,
        },
        "examples": examples,
    }


def write_card_vs_data_report(report: dict[str, Any], out_path: Path) -> None:
    """Write data_reports/card_vs_data.md detailing all card vs data mismatches and stats."""
    splits = report["splits"]
    raw = report["raw_schema"]
    tag_map = {str(i): name for i, name in enumerate(TAG_NAMES)}

    lines = [
        "# Dataset Card vs. Real Data Verification (`ai4bharat/naamapadam`, config `hi`)",
        "",
        "Generated reproducibly by `src/inspect_data.py`.",
        "",
        "## 1. Mismatches Between Dataset Card / Loading Script and Real Data",
        "",
        "1. **Test split row count mismatch**:",
        f"   - Dataset card (`README.md` Data Splits table) states `hi` test = **{CARD_SPLIT_COUNTS['test']}** rows.",
        f"   - Actual `hi_test.json` has **{splits['test']['rows']}** rows (+{splits['test']['row_diff_vs_card']} rows; matches the 867 figure in the assessment brief).",
        f"   - Train (**{splits['train']['rows']:,}**) and validation (**{splits['validation']['rows']:,}**) match the card counts.",
        "2. **Tag ID -> Name mapping mismatch in card `Data Instances` example vs. `naamapadam.py` & real data**:",
        "   - Card `Data Instances` shows integer IDs `[0, 3, 0, 1, 0, 0, 0, 0, 3, 0, 5, 6, 6, 0, 0, 0, 0]` where `शिकांगों` (Chicago, LOC) and `वाशिंगटन` (Washington, LOC) are tagged `3`, and `रूसी व्यापार संघ` (ORG) is tagged `5, 6, 6`.",
        f"   - In `naamapadam.py` (`ClassLabel`), the actual mapping is `{tag_map}`: **`3`/`4` are `B-ORG`/`I-ORG` and `5`/`6` are `B-LOC`/`I-LOC`** (swapped relative to the card example).",
        f"   - Moreover, the raw JSON files in `data/hi_IndicNER_v1.0.zip` do **not** store integers at all; `ner` contains string BIO tags (`{raw['test']['raw_tag_types']}`), which `ClassLabel` converts to IDs on load.",
        "3. **Field names mismatch**:",
        "   - Card `Data Fields` & `Data Instances` document `words` and `ner` (the raw JSON keys inside `hi_IndicNER_v1.0.zip`).",
        "   - Loading via `datasets` (`naamapadam.py`) exposes `tokens` and `ner_tags` instead.",
        "4. **Usage snippet on the card fails as written**:",
        "   - Card shows `load_dataset('ai4bharat/naamapadam')` without a config name, whereas `naamapadam.py` defines 11 language configs (`hi` must be passed explicitly).",
        "   - Furthermore, `datasets>=4.0` raises `RuntimeError: Dataset scripts are no longer supported, but found naamapadam.py`, and `revision='refs/convert/parquet'` only exposes `'default'` rather than `'hi'`. Our loader reads `data/hi_IndicNER_v1.0.zip` directly via `huggingface_hub` using the exact `naamapadam.py` schema.",
        "5. **Licence mismatch between card and loading script**:",
        "   - Card metadata and Licensing section declare **CC0-1.0** (`cc0-1.0`).",
        "   - `naamapadam.py` sets `_LICENSE = \"Creative Commons Attribution-NonCommercial 4.0 International Public License\"` (CC BY-NC 4.0).",
        "6. **Tokenisation style vs. card example**:",
        "   - Card `Data Instances` displays clean whole-word tokens like `'वाशिंगटन'`.",
        "   - Real data contains broken Devanagari syllable/matra splits across adjacent tokens (e.g. leading combining marks/matras in a separate token) and attached punctuation (details below).",
        "",
        "## 2. Schema and Tag Mapping",
        "",
        f"- **Dataset features (`datasets` schema)**: `{report['features_str']}`",
        f"- **Tag ID -> Name mapping (`ClassLabel`)**: `{tag_map}`",
        f"- **Raw JSON keys (`hi_train.json`, `hi_val.json`, `hi_test.json`)**: `{raw['train']['raw_keys'][0]}`",
        "",
        "## 3. Split-Level Summary",
        "",
        "| Split | Actual Rows | Card Rows | Len Mismatches | Empty Rows | All-O Rows (%) | B-PER | B-ORG | B-LOC | Total Entities (B-*) | Orphan I-* |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("train", "validation", "test"):
        s = splits[name]
        b = s["entity_b_counts"]
        orph = sum(s["orphan_i_counts"].values())
        lines.append(
            f"| {name} | {s['rows']:,} | {s['card_rows']:,} | {s['len_mismatch_rows']} | "
            f"{s['empty_rows']} | {s['all_o_rows']:,} ({s['all_o_share']*100:.2f}%) | "
            f"{b['PER']:,} | {b['ORG']:,} | {b['LOC']:,} | {s['total_entities_b']:,} | {orph:,} |"
        )

    lines.extend(
        [
            "",
            "## 4. Token-Length Distribution (Tokens per Sentence)",
            "",
            "| Split | Min | P25 | Median | Mean | P75 | P95 | P99 | Max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name in ("train", "validation", "test"):
        ld = splits[name]["length_distribution"]
        lines.append(
            f"| {name} | {ld['min']} | {ld['p25']:.1f} | {ld['median']:.1f} | "
            f"{ld['mean']:.2f} | {ld['p75']:.1f} | {ld['p95']:.1f} | {ld['p99']:.1f} | {ld['max']} |"
        )

    lines.extend(
        [
            "",
            "## 5. Token Surface & Script Oddities",
            "",
            "| Metric | Train | Validation | Test |",
            "|---|---:|---:|---:|",
        ]
    )
    metric_labels = [
        ("total_tokens", "Total tokens"),
        ("empty_str_tokens", "Empty string tokens (`''`)"),
        ("edge_ws_tokens", "Tokens with leading/trailing whitespace"),
        ("ws_inside_tokens", "Tokens with internal whitespace"),
        ("standalone_punct_tokens", "Standalone punctuation tokens"),
        ("attached_punct_tokens", "Tokens with attached punctuation"),
        ("leading_combining_tokens", "Tokens starting with Devanagari combining mark/matra"),
        ("latin_tokens", "Tokens containing Latin letters (`A-Za-z`)"),
        ("ascii_digit_tokens", "Tokens containing ASCII digits (`0-9`)"),
        ("devanagari_digit_tokens", "Tokens containing Devanagari digits (`०-९`)"),
        ("zero_width_tokens", "Tokens containing zero-width/BOM chars"),
    ]
    for key, label in metric_labels:
        vals = []
        for name in ("train", "validation", "test"):
            if key == "total_tokens":
                vals.append(f"{splits[name]['total_tokens']:,}")
            else:
                cnt = splits[name]["token_stats"][key]
                tot = splits[name]["total_tokens"]
                vals.append(f"{cnt:,} ({cnt / tot * 100:.3f}%)")
        lines.append(f"| {label} | {vals[0]} | {vals[1]} | {vals[2]} |")

    lines.extend(["", "## 6. Observed Token / Entity Examples", ""])
    for name in ("train", "test"):
        ex = splits[name]["examples"]
        lines.append(f"### {name.capitalize()} Examples")
        for k, vals in ex.items():
            lines.append(f"- **{k}**: {vals if vals else 'None observed'}")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.DATA_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_schema = inspect_raw_schema()
    ds = load_naamapadam_hi()

    report: dict[str, Any] = {
        "dataset": config.DATASET_NAME,
        "config": config.DATASET_CONFIG,
        "features_str": str(ds["train"].features),
        "tag_id_to_name": {i: name for i, name in enumerate(TAG_NAMES)},
        "raw_schema": raw_schema,
        "splits": {
            split_name: inspect_split(ds[split_name], split_name)
            for split_name in ("train", "validation", "test")
        },
    }

    json_out = config.RESULTS_DIR / "step1_inspect.json"
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_out = config.DATA_REPORTS_DIR / "card_vs_data.md"
    write_card_vs_data_report(report, md_out)

    print(f"Saved {json_out} and {md_out}")
    for split_name in ("train", "validation", "test"):
        s = report["splits"][split_name]
        print(
            f"[{split_name}] rows={s['rows']:,} (card={s['card_rows']:,}), "
            f"all_O={s['all_o_share']*100:.2f}%, entities={s['entity_b_counts']}, "
            f"orphan_I={s['orphan_i_counts']}, median_len={s['length_distribution']['median']}"
        )


if __name__ == "__main__":
    main()
