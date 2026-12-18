---
language:
- hi
license: cc-by-nc-4.0
pretty_name: Vyakti-Sthan-Sanstha Hindi NER (Cleaned & Ablation Splits)
size_categories:
- 10K<n<100K
source_datasets:
- ai4bharat/naamapadam
task_categories:
- token-classification
- text-generation
tags:
- ner
- hindi
- devanagari
- json-extraction
- data-cleaning
---

# Vyakti-Sthan-Sanstha Hindi NER Dataset (`maiadnanhoon/vyakti-sthan-sanstha-data`)

Processed Hindi Named Entity Recognition (`PER`, `ORG`, `LOC`) dataset derived from [`ai4bharat/naamapadam`](https://huggingface.co/datasets/ai4bharat/naamapadam) (`hi` config) for structured JSON entity extraction.

## Overview & Splits

Each row contains `sentence` (space-joined Hindi tokens), `entities` (`[{"text": ..., "type": "PER|ORG|LOC"}]`), `target_json` (canonical JSON string `{"entities": ...}`), `tokens` (original token list), and `ner_tags` (string BIO tags mapped via `ClassLabel.names`).

| Split | Rows | Source & Cleaning Applied |
|---|---:|---|
| `train` | 20,000 | Hygiene + 8 Noise-filtering rules (whole-row drops only, deterministic `SEED=42`, zero normalised-text duplicates) |
| `ablation_unfiltered` | 20,000 | Hygiene rules only (no noise rules; equal size `20,000`, `SEED=42`, zero normalised-text duplicates) |
| `validation` | 13,096 | Raw `hi` validation (`13,460`) with `359` test-overlapping rows and `5` exact duplicates removed |

> **Test split policy:** The `867`-row human-annotated `hi` test split is **not** redistributed here and was never modified or inspected when designing filtering rules; it was used solely to detect and remove overlapping sentences from `train` and `validation`.

## Source Data & Card Verification

- Upstream source: `ai4bharat/naamapadam` (`data/hi_IndicNER_v1.0.zip`, config `hi`).
- Upstream licence note: `ai4bharat/naamapadam`'s README declares `cc0-1.0`, while `naamapadam.py` sets `Creative Commons Attribution-NonCommercial 4.0 International Public License` (`cc-by-nc-4.0`). This repository adopts the stricter `cc-by-nc-4.0` attribution/non-commercial constraint.
- Raw JSON `ner` string tags were mapped exclusively through `ClassLabel.names` (`['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC']`) with a full round-trip assertion across all splits (`3`/`4` = `ORG`, `5`/`6` = `LOC`).
- Canonical orphan-`I-` convention (for `ablation_unfiltered` and `validation`): any `I-<TYPE>` tag not immediately preceded by `B-<TYPE>` or `I-<TYPE>` is treated as `B-<TYPE>` (entity start).

## Construction Pipeline (Whole-Row Filtering Policy, Never Heuristic Repair)

Starting from `985,787` raw `hi` training rows:

### 1. Hygiene Rules (Applied to BOTH `train` and `ablation_unfiltered`)
1. `H1_remove_test_overlap`: removed **46** rows matching any `test` sentence (exact tokens or normalised text: Unicode NFC, `P*` punctuation $\to$ space, whitespace collapsed).
2. `H2_remove_validation_overlap`: removed **1,788** rows matching any `validation` sentence (exact or normalised).
3. `H3_dedupe_exact_duplicates`: removed **22,445** exact token duplicates, leaving **`961,508`** rows in the hygiene-only pool.

### 2. Noise Rules (Applied ONLY to `train` Filtered Pool)
4. `N1_orphan_i`: removed **3,721** rows containing orphan `I-` tags (dropped whole row rather than repairing).
5. `N2_over_extended_ge8`: removed **15,309** rows with alignment-bleed spans $\ge 8$ tokens.
6. `N3_punct_only_or_edge`: removed **5,493** rows with punctuation-only or punctuation-edged entity spans.
7. `N4_function_word_entity`: removed **3,731** rows with closed-class Hindi function words tagged as entities (excluding `आप` which can abbreviate `आम आदमी पार्टी`).
8. `N5_numeric_only_entity`: removed **194** rows with numeric/date-only entity spans.
9. `N6_adjacent_same_b`: removed **14,646** rows with consecutive `B-X B-X` splits of the same type.
10. `N7_broken_devanagari_or_zw`: removed **280** rows with broken Devanagari combining-mark/matra splits or zero-width characters near/inside entities.
11. `N8_probe_type_confusion`: removed **1,562** rows with unambiguous proper-noun category confusions on probe entities (`भारत`, `दिल्ली`, `पाकिस्तान`, `मोदी`, `कांग्रेस`, `भाजपा`), leaving **`916,572`** rows in the filtered pool.

### 3. Subsampling & Leakage Verification
- `20,000` rows were sampled deterministically (`SEED=42`) from each pool while enforcing **zero internal normalised-text duplicates** within each split.
- Programmatic verification (`src/format_check.py`) confirmed **0** invalid JSON targets, **0** entities missing from their sentence string, and **0** exact or normalised-text overlaps with `test` (or `validation`) in both `train` and `ablation_unfiltered` (and **0** test overlaps in `validation`).

## Downstream Fine-Tuning Benchmarks (`Qwen/Qwen2.5-1.5B-Instruct`, `test` 867 Rows)

Fine-tuning LoRA adapters (`SEED=42`, `fp16` on Tesla T4) trained on `train` (`main_filtered_s42`) vs `ablation_unfiltered` (`ablation_unfiltered_s42`):
- **Base (`few_shot`, strict / lenient / valid-JSON-only)**: `0.3869` / `0.4106` / `0.4351` Overall F1 (`14.76%` strict invalid JSON)
- **Fine-tuned Filtered (`main_filtered_s42`)**: **`0.6733`** (`[0.6463, 0.6990]`; `PER=0.7029`, `ORG=0.5911`, `LOC=0.7081`, `1.04%` invalid JSON)
- **Fine-tuned Ablation (`ablation_unfiltered_s42`)**: `0.6607` (`[0.6342, 0.6872]`; `PER=0.6830`, `ORG=0.5717`, `LOC=0.7102`, `0.92%` invalid JSON)
- **Paired bootstrap (`main_filtered_s42` vs. `ablation_unfiltered_s42`, 1,000 resamples)**: `ΔF1 = +0.0126` (`[-0.0025, +0.0274]`, `p = 0.0540`); since the 95% interval includes zero, the filtering improvement is within single-seed noise and not established (seed-to-seed variance was not measured).

## Citation

If you use this dataset, please cite the original Naamapadam paper:
```bibtex
@inproceedings{mhaske-etal-2023-naamapadam,
  title = "Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages",
  author = "Mhaske, Arnav and Kedia, Harshit and Doddapaneni, Sumanth and Khapra, Mitesh M. and Kumar, Pratyush and Murthy, Rudra and Kunchukuttan, Anoop",
  booktitle = "Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
  year = "2023",
  publisher = "Association for Computational Linguistics"
}
```
