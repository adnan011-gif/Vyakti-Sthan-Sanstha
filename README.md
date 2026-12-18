# Vyakti-Sthan-Sanstha (व्यक्ति-स्थान-संस्था: Person-Place-Organisation)

Fine-tuning an open-weight `< 2B` language model (`Qwen/Qwen2.5-1.5B-Instruct`) with LoRA to extract Hindi named entities (`PER`, `ORG`, `LOC`) from `ai4bharat/naamapadam` (`hi`) as strict JSON.

## Submission Links
- **Hugging Face Model Repo**: https://huggingface.co/maiadnanhoon/vyakti-sthan-sanstha-lora
- **Hugging Face Dataset Repo**: https://huggingface.co/datasets/maiadnanhoon/vyakti-sthan-sanstha-data
- **Test Predictions (`main_filtered_s42`, 867 rows)**: [predictions.jsonl](predictions.jsonl)
- **Resume**: [Resume](<RESUME_LINK>)

## Model Choice & Hindi Tokenizer Efficiency

- **Chosen base model**: `Qwen/Qwen2.5-1.5B-Instruct` (`1,543,714,304` total `safetensors` parameters, `1.54B` on model card; `apache-2.0` licence).
- **Hindi tokenizer efficiency** (measured on 500 clean `validation` sentences in [tokenizer_comparison.md](data_reports/tokenizer_comparison.md)): `98.79` tokens/sentence, `4.557` tokens/word, `2.820` UTF-8 bytes/token, `0.0%` `<unk>` — outperforming `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`117.42` tokens/sentence) and `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (`116.02` tokens/sentence).
- **Excluded / unmeasured candidates**: `meta-llama/Llama-3.2-1B-Instruct` and `google/gemma-3-1b-it` were not measured because unauthenticated Hub downloads failed on their gated repositories; `Qwen/Qwen3-1.7B` was excluded because although its card states `1.7B` (`1.4B` non-embedding), its `safetensors` total is `2,031,739,904` (`2.03B`), exceeding `2,000,000,000`.

## 1. Results Table (`test` Split, `867` Rows)

### Matching, Decoding & Variance Rules ([src/scorer.py](src/scorer.py), [src/inference_utils.py](src/inference_utils.py))
- **Strict JSON validity**: Outputs must parse as `{"entities": [{"text": "...", "type": "PER|ORG|LOC"}]}` (no markdown fences or extra keys). Invalid outputs are counted in `Invalid JSON` and scored as empty `[]` (contributing `0` TP/FP and full FN).
- **Entity matching**: Exact `(normalized_text, type)` multiset (`Counter`) match per sentence after Unicode `NFC` normalization and whitespace collapsing; duplicate predictions beyond gold multiplicity count as false positives; overall metrics are micro-averaged across `PER`, `ORG`, and `LOC`.
- **Early-stop-on-JSON-close decoding rule**: Greedy decoding (`do_sample=False`, `batch_size=16`, `max_new_tokens=256`, `fp16` on Tesla T4) stops each generation as soon as a balanced closing brace `}` forms a complete JSON object (`early_stop_on_json_close=True`) or `<|im_end|>` (`151645`) is reached.
- **Prompt & inference speed caveat**: Validation prompt selection ([baseline_val_comparison.json](results/baseline_val_comparison.json)) chose the **3-shot** prompt for the untuned base model (`0.3861` vs `0.2667` zero-shot F1 on 200 validation rows), averaging `558.83` prompt tokens/row vs `220.83` for the shorter zero-shot fine-tuning prompt (`~2.5x` shorter prompt). However, wall-clock inference time dropped from `724.8s` to `674.6s` — **the inference speed-up is only about `7%`** (`6.9%`) because autoregressive generation of output JSON tokens dominates prefill latency.
- **Variance methodology**: **Seed-to-seed variance was not measured** (`seed_to_seed_variance_measured=False`, both runs used `SEED=42`). Uncertainty is quantified via `1,000`-resample single-run and paired bootstrap 95% CIs.

| Model / Variant | Overall P | Overall R | Overall F1 (95% Bootstrap CI) | PER F1 | ORG F1 | LOC F1 | Invalid JSON | Avg Toks/Sent | Inf. Time (s) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Base (`few_shot`, strict all-rows) | 0.3913 | 0.3826 | **0.3869** ([0.3592, 0.4145]) | 0.4271 | 0.3169 | 0.4045 | 14.76% | 102.36 | 724.8 |
| Base (supplementary: lenient drop-invalid-types) | 0.3859 | 0.4386 | 0.4106 ([0.3846, 0.4359]) | 0.4447 | 0.3456 | 0.4331 | 3.92% | 102.36 | 724.8 |
| Base (supplementary: valid-JSON rows only, n=739) | 0.3913 | 0.4900 | 0.4351 ([0.4089, 0.4612]) | 0.4853 | 0.3560 | 0.4496 | 0.00% | 102.36 | 724.8 |
| Fine-tuned Filtered (`main_filtered_s42`) | 0.6492 | 0.6993 | **0.6733** ([0.6463, 0.6990]) | 0.7029 | 0.5911 | 0.7081 | 1.04% | 102.36 | 674.6 |
| Fine-tuned Ablation (`ablation_unfiltered_s42`) | 0.6325 | 0.6915 | **0.6607** ([0.6342, 0.6872]) | 0.6830 | 0.5717 | 0.7102 | 0.92% | 102.36 | 669.7 |

- **Gain over baseline (`main_filtered_s42` vs. strict baseline)**: `ΔF1 = +0.2864` (95% paired bootstrap CI `[+0.2576, +0.3146]`, p < 0.001 (0 of 1,000 bootstrap resamples)), reducing invalid JSON from `14.76%` to `1.04%`. Against all three baseline scorings (strict `0.387`, lenient `0.411`, valid-JSON-only `0.435`), the gain over the best of them (`0.435`) is **`+0.2382`** (~`0.24` F1).
- **Data-filtering ablation (`main_filtered_s42` vs. `ablation_unfiltered_s42`)**: `ΔF1 = +0.0126` overall (95% paired bootstrap CI `[-0.0025, +0.0274]`, `p = 0.0540`); per-type deltas: `PER` `+0.0199` (`[-0.0026, +0.0437]`), `ORG` `+0.0194` (`[-0.0115, +0.0537]`), `LOC` `-0.0021` (`[-0.0241, +0.0186]`). Since the 95% paired bootstrap confidence interval includes zero overall and across every entity type, the observed improvement from noise filtering over the hygiene-only ablation is **within single-seed noise and not established**.

## 2. Data Decisions and Why

- **Card vs. data audit & licence discrepancy** ([card_vs_data.md](data_reports/card_vs_data.md)): Upstream `hi` `test` contains `867` rows (not `437` on the model/dataset card); `ClassLabel` IDs `3/4` (`ORG`) and `5/6` (`LOC`) are swapped relative to the card's prose `Data Instances` example; raw JSON stores string tags under `words`/`ner`. We mapped tags solely via `ClassLabel.names` with full round-trip assertions. Furthermore, `naamapadam.py` declares `CC BY-NC 4.0` while the upstream dataset card lists `CC0-1.0` — our processed Hub dataset card (`maiadnanhoon/vyakti-sthan-sanstha-data`) uses `cc-by-nc-4.0` conservatively.
- **Overlap & leakage removal** ([noise_and_overlap.md](data_reports/noise_and_overlap.md)): Found **`359`** `validation` sentences (`41.4%` of `test`!) and **`46`** `train` rows overlapping `test` (exact or normalised text), plus `1,833` `train`–`validation` overlaps and `22,613` extra exact `train` duplicates. Removed all `test` overlaps and duplicates from `validation` (leaving `13,096` clean rows) and enforced `0` test/validation leakage in both training splits.
- **Whole-row noise filtering** ([step4_decisions.md](data_reports/step4_decisions.md), [step4_data_report.md](data_reports/step4_data_report.md)): From `985,787` raw `train` rows (`961,508` after hygiene rules `H1`–`H3`), dropped whole rows (never heuristic repair) across 8 noise rules observed strictly in `train`/`validation`: orphan `I-` (`3,721`), spans `>= 8` tokens (`15,309`), punctuation-only/edged entities (`5,493`), closed-class Hindi function words (`3,731`), numeric-only entities (`194`), adjacent same-type `B-X B-X` splits (`14,646`), broken Devanagari matra / zero-width chars (`280`), and probe proper-noun category confusions (`1,562`), leaving `916,572` filtered candidates.
- **Training budget & ablation parity**: Sampled `20,000` rows (`SEED=42`, `0` internal normalised-text duplicates) from the filtered pool and `20,000` rows from the hygiene-only pool (`ablation_unfiltered`), evaluated every `250` steps on an identical `1,500`-row clean validation subset (`eval_subset_consistent=True`).
- **Pilot & full training hardware** ([pilot_benchmark.json](results/pilot_benchmark.json)): 50-step `fp16` LoRA pilot on Tesla T4 measured `768.76` tok/s and `8864.05` MB peak VRAM; full 1-epoch runs completed in `2.0202` h (`main_filtered_s42`) and `2.2871` h (`ablation_unfiltered_s42`).

## 3. What Did Not Work

- **Tesla T4 emulated `bf16` stall (first run >30 min without progress)**: `torch.cuda.is_bf16_supported()` returns `True` on Turing T4 (`cc 7.5`) via slow software emulation, causing our first baseline run on Kaggle to stall for over 30 minutes with zero visible progress. Fixed by gating `bf16` strictly on `torch.cuda.get_device_capability(0)[0] >= 8`, running `fp16` on T4, and adding `tqdm` + batch checkpointing.
- **Kaggle `torchao 0.10.0` vs `peft 0.21.2` conflict**: Preinstalled `torchao` triggered an `ImportError` at `get_peft_model`; resolved by uninstalling `torchao` in the notebook before training.
- **`transformers 5.24.1` `warmup_ratio` removal**: `warmup_ratio` was removed from `TrainingArguments` in `transformers 5.x`; fixed by computing `warmup_steps` explicitly.
- **`Qwen/Qwen3-1.7B` parameter-count exclusion**: Listed as `1.7B` on its card, but `safetensors` total is `2,031,739,904` (`2.03B`), exceeding `< 2B`.
- **Normalised duplicates in initial 20k subsamples**: Exact-only deduplication (`H3`) still left normalised-text duplicates in initial 20k samples; resolved via `_sample_unique_norm` and enforced in [src/format_check.py](src/format_check.py).

## 4. What We Would Do Next (1 Week & Bigger GPU)

- **Raise `max_new_tokens=256` truncation cap to `512`**: All `9` invalid-JSON outputs in `main_filtered_s42` were valid JSON prefixes cut off at `256` tokens on dense multi-entity lists (`0` repetition loops); a `512`-token cap would recover at most the `109` gold entities in those `9` truncated rows.
- **Multi-seed runs**: Re-run `main_filtered` across 3+ seeds (`42, 43, 44`) to measure seed-to-seed variance directly and test whether the `+0.0126` filtering delta holds across seeds.
- **Targeted `ORG` boundary & negative-example cleaning**: Lower-precision `ORG` (`0.5911` F1) drives `45.7%` of all extra spurious FPs (`172/376`) — curate clean `all-O` negatives and standardize college/office/parenthetical acronym spans.
- **Scale `N` & cross-lingual checks**: Train on `100k–200k` filtered rows for 2–3 epochs on an A10G/A100 (`bf16`), and evaluate on additional `naamapadam` languages.

## 5. Error Analysis

Evaluated all **867** test rows: **352** exact row matches and **515** mistake rows exported to [errors.csv](results/errors.csv). Reconciled full-set counts and manual labels from the **60-row sample** ([error_analysis_labels.csv](results/error_analysis_labels.csv)) are reported in [error_analysis.md](data_reports/error_analysis.md) *(categorisation and one-line reasons written by the coding agent from reading the examples and not independently verified by a second human annotator)*.
- **60-row manual sample (`SEED=42`, 1 label/row from `error_analysis_labels.csv`, n=60)**: `spurious_entity`=27, `boundary_error`=21, `missed_entity`=5, `gold_label_questionable`=4, `wrong_type`=2, `invalid_json`=1.
- **Full-set reconciled entity-level error accounting**: Scorer totals `FP = 729`, `FN = 580` (`FP + FN = 1309`). Pairing `306` 1-to-1 boundary/type errors once yields **`1,003`** total entity-level errors (`FP: 306 + 423 = 729`; `FN: 306 + 274 = 580`).
- **Invalid-JSON breakdown (`9` rows)**: `max_new_tokens_truncation`=9 (`0` repetition loops; `0` non-truncation syntax errors).
- **Weakest type (`ORG`, F1 `0.5911`)**: Predicted `ORG` contributes `172/376` (`45.7%`) of all spurious extra entities, plus `68` missed gold `ORG`s in valid JSON and `55` `ORG<->LOC` confusions/overlaps.

| Full-Set Reconciled Entity-Level Category | Count | Share | Suggested Fix |
|---|---:|---:|---|
| `extra_entity_in_sentence` | 376 | 37.5% | Include clean negative (all-O) examples in training so the model avoids tagging common nouns, festivals, titles, and generic schemes. |
| `boundary_mismatch` | 243 | 24.2% | Standardize title/honorific (e.g., श्री, स्वामी, मेजर) and trailing modifier/postposition span conventions across training targets. |
| `missed_entity_fn_valid_json` | 165 | 16.5% | Filter false-negative all-O training rows and expand coverage of nested acronyms, rare proper nouns, and repeated sentence mentions. |
| `missed_entity_fn_truncated_json` | 109 | 10.9% | Increase max_new_tokens from 256 to 512 on dense multi-entity lists so JSON generation completes cleanly. |
| `boundary_and_type_mismatch` | 61 | 6.1% | Jointly enforce span-boundary conventions and entity-type disambiguation on multi-word organisation/location phrases. |
| `entity_type_confusion` | 48 | 4.8% | Add disambiguation examples distinguishing ORG vs LOC (institutions, mosques, city datelines) and tighten type-noise filtering. |
| `true_hallucination_not_in_sentence` | 1 | 0.1% | Verify generated spans against input sentence substrings or constrain decoding to sentence tokens to eliminate vowel/spelling drift. |
| **Total reconciled entity-level errors** | **1003** | **100.0%** | |

## 6. Reproduce Test Scores from the Published Adapter

```bash
pip install -r requirements.txt
python src/evaluate.py \
  --run-name main_filtered_s42 \
  --adapter-path maiadnanhoon/vyakti-sthan-sanstha-lora \
  --adapter-subfolder main_filtered_s42/final_adapter \
  --batch-size 16 --max-new-tokens 256 \
  --baseline-preds results/baseline_predictions.jsonl \
  --out-preds predictions.jsonl
```

To score `predictions.jsonl` offline against the gold test split:
```bash
python src/prepare_data.py
python src/scorer.py --gold data/processed/test.jsonl --pred predictions.jsonl
```

## 7. Resources & Citations

- **Dataset**: Mhaske et al. (2023), *Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages*, ACL 2023 (`ai4bharat/naamapadam`, config `hi`).
- **Base Model**: Qwen Team (2024), *Qwen2.5 Model Card* (`Qwen/Qwen2.5-1.5B-Instruct`, Apache-2.0).
- **Fine-Tuning Method**: Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models* (`peft`).
- **Platform & Libraries**: Kaggle T4 GPU notebooks; Hugging Face `transformers`, `datasets`, `peft`, `accelerate`, `huggingface_hub`.
- **Coding Assistance**: Built with AI coding-agent assistance (**Antigravity / Claude**) for data auditing, script scaffolding, unit tests, and manual error-analysis labelling; all code, data checks, and reported metrics were executed directly against repository artifacts.
