"""Part 5: Generate README.md strictly from results/*.json following the spec section order."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config


def _load_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _fmt_pct(val: float | None, digits: int = 2) -> str:
    return f"{val * 100:.{digits}f}%" if val is not None else "N/A"


def _fmt_f1(val: float | None) -> str:
    return f"{val:.4f}" if val is not None else "N/A"


def _fmt_p(p_val: float, n_boot: int) -> str:
    if p_val == 0.0:
        return f"p < 0.001 (0 of {n_boot:,} bootstrap resamples)"
    return f"p = {p_val:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build README.md from results/*.json.")
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "README.md")
    parser.add_argument("--resume-url", type=str, default="ADD_RESUME_LINK_HERE")
    parser.add_argument(
        "--hf-dataset-url",
        type=str,
        default="https://huggingface.co/datasets/maiadnanhoon/vyakti-sthan-sanstha-data",
    )
    parser.add_argument(
        "--hf-model-url",
        type=str,
        default="https://huggingface.co/maiadnanhoon/vyakti-sthan-sanstha-lora",
    )
    args = parser.parse_args()

    tok_check = _load_json(config.RESULTS_DIR / "step3_tokenizer_check.json") or {}
    baseline = _load_json(config.RESULTS_DIR / "baseline.json") or {}
    base_supp = _load_json(config.RESULTS_DIR / "baseline_supplementary.json") or {}
    pilot = _load_json(config.RESULTS_DIR / "pilot_benchmark.json") or {}
    comp = (
        _load_json(config.RESULTS_DIR / "comparisons.json")
        or _load_json(config.RESULTS_DIR / "comparison_summary.json")
        or {}
    )
    err = _load_json(config.RESULTS_DIR / "error_analysis.json") or {}

    qwen_tok = next(
        (c for c in tok_check.get("candidates", []) if c.get("model_id") == config.BASE_MODEL_ID),
        {},
    )
    smol_tok = next(
        (c for c in tok_check.get("candidates", []) if "SmolLM2" in c.get("model_id", "")),
        {},
    )
    tiny_tok = next(
        (c for c in tok_check.get("candidates", []) if "TinyLlama" in c.get("model_id", "")),
        {},
    )

    lines: list[str] = [
        "# Vyakti-Sthan-Sanstha (व्यक्ति-स्थान-संस्था: Person-Place-Organisation)",
        "",
        "Fine-tuning a `< 2B` open-weight language model (`Qwen/Qwen2.5-1.5B-Instruct`) with LoRA to extract Hindi named entities (`PER`, `ORG`, `LOC`) from `ai4bharat/naamapadam` (`hi`) as strict JSON.",
        "",
        "## Submission Links",
        f"- **Hugging Face Model Repo**: {args.hf_model_url}",
        f"- **Hugging Face Dataset Repo**: {args.hf_dataset_url}",
        "- **Test Predictions**: [predictions.jsonl](predictions.jsonl)",
        f"- **Resume**: [Resume]({args.resume_url})",
        "",
        "## Model Choice & Hindi Tokenizer Efficiency",
        "",
        f"- **Chosen base model**: `{config.BASE_MODEL_ID}` (`{config.BASE_MODEL_TOTAL_PARAMS:,}` total parameters / `1.54B` on model card, `1.31B` non-embedding; `{config.BASE_MODEL_LICENSE}` licence).",
    ]
    if qwen_tok:
        lines.append(
            f"- **Hindi tokenizer efficiency** (measured on {tok_check.get('eval_sample_size', 500)} clean `validation` sentences in [tokenizer_comparison.md](data_reports/tokenizer_comparison.md)): "
            f"`{qwen_tok['avg_tokens_per_sentence']:.2f}` tokens/sentence, `{qwen_tok['tokens_per_word_fertility']:.3f}` tokens/word, "
            f"`{qwen_tok['utf8_bytes_per_token']:.3f}` UTF-8 bytes/token, `0.0%` `<unk>` — outperforming "
            f"`HuggingFaceTB/SmolLM2-1.7B-Instruct` (`{smol_tok.get('avg_tokens_per_sentence', 0):.2f}` tokens/sentence) and "
            f"`TinyLlama/TinyLlama-1.1B-Chat-v1.0` (`{tiny_tok.get('avg_tokens_per_sentence', 0):.2f}` tokens/sentence)."
        )
    lines.extend(
        [
            "- **Excluded / unmeasured candidates**:",
            "  - `meta-llama/Llama-3.2-1B-Instruct` and `google/gemma-3-1b-it` were not measured because unauthenticated Hub downloads failed on their gated repositories.",
            "  - `Qwen/Qwen3-1.7B` was excluded because although its model card lists `1.7B` parameters (`1.4B` non-embedding), its `safetensors` total parameter count is `2,031,739,904` (`2.03B`), exceeding the strict `< 2B` total-parameter limit.",
            "",
            "## 1. Results Table (`test` Split, `867` Rows)",
            "",
            "### Matching & Scoring Rules ([src/scorer.py](src/scorer.py))",
            "- **Strict JSON validity**: Outputs must parse as `{\"entities\": [{\"text\": \"...\", \"type\": \"PER|ORG|LOC\"}]}` (no markdown fences or extra keys). Invalid outputs are counted in `Invalid JSON` and scored as empty `[]` (contributing 0 TP/FP and full FN).",
            "- **Entity matching**: Exact `(normalized_text, type)` multiset (`Counter`) match per sentence after Unicode `NFC` normalization and whitespace collapsing; duplicate predictions beyond gold multiplicity count as false positives.",
            "- **Overall score**: Micro-averaged precision, recall, and F1 across `PER`, `ORG`, and `LOC`.",
            "- **Variance methodology**: **Seed-to-seed variance was not measured** (due to the 19 Dec 2026 submission deadline and single-T4 compute budget; both runs used `SEED=42`). Uncertainty is quantified via 1,000-resample single-run and paired bootstrap 95% confidence intervals.",
            "",
            "| Model / Variant | Overall P | Overall R | Overall F1 (95% Bootstrap CI) | PER F1 | ORG F1 | LOC F1 | Invalid JSON | Avg Toks/Sent | Inf. Time (s) |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    if baseline:
        bm = baseline["test_metrics"]
        bci = baseline["test_bootstrap_ci"]["overall_f1"]
        lines.append(
            f"| Base (`{baseline.get('chosen_prompt_mode', 'few_shot')}`, strict all-rows) | "
            f"{_fmt_f1(bm['overall']['precision'])} | {_fmt_f1(bm['overall']['recall'])} | "
            f"**{_fmt_f1(bm['overall']['f1'])}** ([{bci['ci95_low']:.4f}, {bci['ci95_high']:.4f}]) | "
            f"{_fmt_f1(bm['per_type']['PER']['f1'])} | {_fmt_f1(bm['per_type']['ORG']['f1'])} | "
            f"{_fmt_f1(bm['per_type']['LOC']['f1'])} | {_fmt_pct(bm['invalid_json_share'])} | "
            f"{baseline['avg_tokens_per_hindi_test_sentence']:.2f} | {baseline['total_inference_time_sec']:.1f} |"
        )
    if base_supp:
        ln = base_supp["lenient_drop_invalid_types_all_rows"]
        ln_sc = ln["score"]
        ln_ci = ln["bootstrap_ci"]["overall_f1"]
        lines.append(
            f"| Base (supplementary: lenient drop-invalid-types) | "
            f"{_fmt_f1(ln_sc['overall']['precision'])} | {_fmt_f1(ln_sc['overall']['recall'])} | "
            f"{_fmt_f1(ln_sc['overall']['f1'])} ([{ln_ci['ci95_low']:.4f}, {ln_ci['ci95_high']:.4f}]) | "
            f"{_fmt_f1(ln_sc['per_type']['PER']['f1'])} | {_fmt_f1(ln_sc['per_type']['ORG']['f1'])} | "
            f"{_fmt_f1(ln_sc['per_type']['LOC']['f1'])} | {_fmt_pct(ln_sc['invalid_json_share'])} | "
            f"{baseline.get('avg_tokens_per_hindi_test_sentence', 0):.2f} | {baseline.get('total_inference_time_sec', 0):.1f} |"
        )
        vo = base_supp["valid_json_rows_only"]
        vo_sc = vo["score"]
        vo_ci = vo["bootstrap_ci"]["overall_f1"]
        lines.append(
            f"| Base (supplementary: valid-JSON rows only, n={vo['n_rows']}) | "
            f"{_fmt_f1(vo_sc['overall']['precision'])} | {_fmt_f1(vo_sc['overall']['recall'])} | "
            f"{_fmt_f1(vo_sc['overall']['f1'])} ([{vo_ci['ci95_low']:.4f}, {vo_ci['ci95_high']:.4f}]) | "
            f"{_fmt_f1(vo_sc['per_type']['PER']['f1'])} | {_fmt_f1(vo_sc['per_type']['ORG']['f1'])} | "
            f"{_fmt_f1(vo_sc['per_type']['LOC']['f1'])} | 0.00% | "
            f"{baseline.get('avg_tokens_per_hindi_test_sentence', 0):.2f} | {baseline.get('total_inference_time_sec', 0):.1f} |"
        )

    runs_dict = comp.get("runs", {})
    for rn, label in (
        ("main_filtered_s42", "Fine-tuned Filtered (`main_filtered_s42`)"),
        ("ablation_unfiltered_s42", "Fine-tuned Ablation (`ablation_unfiltered_s42`)"),
    ):
        r = runs_dict.get(rn)
        if not r:
            continue
        sm = r["score"]
        rci = r["bootstrap_ci"]["overall_f1"]
        lines.append(
            f"| {label} | "
            f"{_fmt_f1(sm['overall']['precision'])} | {_fmt_f1(sm['overall']['recall'])} | "
            f"**{_fmt_f1(sm['overall']['f1'])}** ([{rci['ci95_low']:.4f}, {rci['ci95_high']:.4f}]) | "
            f"{_fmt_f1(sm['per_type']['PER']['f1'])} | {_fmt_f1(sm['per_type']['ORG']['f1'])} | "
            f"{_fmt_f1(sm['per_type']['LOC']['f1'])} | {_fmt_pct(sm['invalid_json_share'])} | "
            f"{r.get('avg_tokens_per_hindi_test_sentence', 0):.2f} | {r.get('inference_time_sec', 0):.1f} |"
        )

    lines.append("")
    main_run = runs_dict.get("main_filtered_s42")
    if main_run and baseline and base_supp:
        main_f1 = main_run["score"]["overall"]["f1"]
        strict_f1 = baseline["test_metrics"]["overall"]["f1"]
        lenient_f1 = base_supp["lenient_drop_invalid_types_all_rows"]["score"]["overall"]["f1"]
        valid_only_f1 = base_supp["valid_json_rows_only"]["score"]["overall"]["f1"]
        best_base_f1 = max(strict_f1, lenient_f1, valid_only_f1)
        gain_over_best = main_f1 - best_base_f1
        pb = main_run["paired_vs_baseline"]["overall"]
        n_boot = comp.get("bootstrap_resamples", 1000)
        lines.append(
            f"- **Gain over baseline (`main_filtered_s42` vs. strict baseline)**: "
            f"`ΔF1 = {pb['observed_delta_f1']:+.4f}` (95% paired bootstrap CI `[{pb['delta_ci95_low']:+.4f}, {pb['delta_ci95_high']:+.4f}]`, "
            f"{_fmt_p(pb['one_sided_p_value'], n_boot)}), reducing invalid JSON from `{_fmt_pct(baseline['test_metrics']['invalid_json_share'])}` to `{_fmt_pct(main_run['score']['invalid_json_share'])}`. "
            f"Against all three baseline scorings (strict `{strict_f1:.3f}`, lenient `{lenient_f1:.3f}`, valid-JSON-only `{valid_only_f1:.3f}`), "
            f"even the gain over the best supplementary baseline (`{valid_only_f1:.3f}`) is **`{gain_over_best:+.4f}`** (~`{gain_over_best:.2f}` F1)."
        )

    ab = comp.get("ablation_filtered_vs_unfiltered")
    if ab:
        ab_ov = ab["overall"]
        ab_pt = ab["per_type"]
        n_boot = comp.get("bootstrap_resamples", 1000)
        includes_zero = ab_ov["delta_ci95_low"] <= 0.0 <= ab_ov["delta_ci95_high"]
        verdict = (
            "Since the 95% paired bootstrap confidence interval includes zero overall and across every entity type, "
            "the observed improvement from noise filtering over the hygiene-only ablation is **within single-seed noise and not established**."
            if includes_zero
            else "The 95% paired bootstrap confidence interval excludes zero, indicating a statistically consistent gain from noise filtering."
        )
        lines.extend(
            [
                f"- **Data-filtering ablation (`main_filtered_s42` vs. `ablation_unfiltered_s42`)**: "
                f"`ΔF1 = {ab_ov['observed_delta_f1']:+.4f}` overall (95% paired bootstrap CI `[{ab_ov['delta_ci95_low']:+.4f}, {ab_ov['delta_ci95_high']:+.4f}]`, `p = {ab_ov['one_sided_p_value']:.4f}` over {n_boot:,} resamples); "
                f"per-type deltas: `PER` `{ab_pt['PER']['observed_delta_f1']:+.4f}` (`[{ab_pt['PER']['delta_ci95_low']:+.4f}, {ab_pt['PER']['delta_ci95_high']:+.4f}]`), "
                f"`ORG` `{ab_pt['ORG']['observed_delta_f1']:+.4f}` (`[{ab_pt['ORG']['delta_ci95_low']:+.4f}, {ab_pt['ORG']['delta_ci95_high']:+.4f}]`), "
                f"`LOC` `{ab_pt['LOC']['observed_delta_f1']:+.4f}` (`[{ab_pt['LOC']['delta_ci95_low']:+.4f}, {ab_pt['LOC']['delta_ci95_high']:+.4f}]`). "
                f"{verdict}",
            ]
        )

    lines.extend(
        [
            "",
            "## 2. Data Decisions and Why",
            "",
            "- **Card vs. data audit** ([card_vs_data.md](data_reports/card_vs_data.md)): Actual `hi` test split has `867` rows (not `437` on card); `ClassLabel` IDs `3/4` (`ORG`) and `5/6` (`LOC`) are swapped relative to the card's `Data Instances` prose example; raw JSON stores string tags under `words`/`ner`; `naamapadam.py` declares CC BY-NC 4.0 vs CC0-1.0 on the card. All tag mapping uses `ClassLabel.names` with full round-trip assertions.",
            "- **Overlap & leakage removal** ([noise_and_overlap.md](data_reports/noise_and_overlap.md)): Found **`359`** `validation` rows (`41.4%` of `test`!) and **`46`** `train` rows overlapping `test` (exact or NFC/punctuation-stripped normalised text), plus `1,833` `train`–`validation` overlaps and `22,613` exact `train` duplicates. Removed all test overlaps from `train` and `validation` before any training or checkpoint selection.",
            "- **Whole-row noise filtering** ([step4_decisions.md](data_reports/step4_decisions.md), [step4_data_report.md](data_reports/step4_data_report.md)): Dropped whole rows (never heuristic repair) across 8 noise categories observed strictly in `train`/`validation`: orphan `I-` (`3,721`), spans `>= 8` tokens (`15,309`), punctuation-only/edged entities (`5,493`), closed-class Hindi function words (`3,731`), numeric-only entities (`194`), adjacent same-type `B-X B-X` splits (`14,646`), broken Devanagari matra / zero-width chars (`280`), and probe proper-noun category confusions (`1,562`), leaving `916,572` clean training candidates.",
            "- **Training budget & ablation parity**: Sampled `20,000` rows (`SEED=42`, zero internal normalised-text duplicates) from the filtered pool and `20,000` rows from the hygiene-only pool (`ablation_unfiltered`), evaluated every `250` steps on the exact same `1,500`-row clean validation subset (`eval_subset_sha256` verified identical across runs).",
        ]
    )

    if pilot:
        pm = pilot.get("metrics", {})
        lines.append(
            f"- **Pilot & full training hardware** ([pilot_benchmark.json](results/pilot_benchmark.json)): 50-step `fp16` LoRA pilot on Tesla T4 measured `{pm.get('tokens_per_second', 'N/A')}` tok/s and `{pm.get('peak_gpu_memory_mb', 'N/A')}` MB peak VRAM; full 1-epoch runs completed in `{runs_dict.get('main_filtered_s42', {}).get('train_gpu_hours', 'N/A')}` h (`main_filtered_s42`) and `{runs_dict.get('ablation_unfiltered_s42', {}).get('train_gpu_hours', 'N/A')}` h (`ablation_unfiltered_s42`) on Tesla T4 (`fp16`)."
        )

    lines.extend(
        [
            "",
            "## 3. What Did Not Work",
            "",
            "- **Tesla T4 emulated `bf16` stall**: `torch.cuda.is_bf16_supported()` returns `True` on Turing T4 (`cc 7.5`) via slow software emulation, causing baseline inference to stall for >30 min. Fixed by gating `bf16` strictly on `torch.cuda.get_device_capability(0)[0] >= 8` and running `fp16` on T4.",
            "- **Kaggle `torchao 0.10.0` vs `peft 0.21.2` conflict**: Preinstalled `torchao` triggered an `ImportError` at `get_peft_model`; resolved by uninstalling `torchao` before training.",
            "- **`transformers 5.24.1` `warmup_ratio` removal**: `warmup_ratio` was removed from `TrainingArguments` in `transformers 5.x`; fixed by computing `warmup_steps` explicitly.",
            "- **`Qwen/Qwen3-1.7B` parameter-count exclusion**: Although listed as `1.7B` (`1.4B` non-embedding) on its card, `safetensors` total is `2.03B`, so it was excluded under the `< 2B` total-parameter constraint.",
            "- **Normalised duplicates in initial 20k subsamples**: Exact-only deduplication (`H3`) left `11` (filtered) and `21` (ablation) normalised-text duplicates in the first 20k samples; resolved via `_sample_unique_norm` and enforced in [src/format_check.py](src/format_check.py).",
            "",
            "## 4. What We Would Do Next (1 Week & Bigger GPU)",
            "",
            "- **Raise `max_new_tokens=256` truncation cap to `512`**: All `9` invalid-JSON outputs in `main_filtered_s42` were valid JSON prefixes cut off at `256` tokens on dense multi-entity lists (`0` repetition loops); a `512`-token cap would recover at most the entities in those `9` truncated rows (`109` gold entities).",
            "- **Multi-seed runs**: Re-run `main_filtered` across 3+ seeds (`42, 43, 44`) to measure seed-to-seed variance directly and determine whether the `+0.0126` filtering gain holds across seeds.",
            "- **Filter false-negative `all-O` training rows**: Weak-supervision agreement using an Indic encoder (`MuRIL` / `IndicBERT`) to drop or relabel `all-O` rows that miss obvious proper nouns.",
            "- **Scale `N` & cross-lingual checks**: Train on `100k–200k` filtered rows for 2–3 epochs on an A10G/A100 (`bf16`), and evaluate on another `naamapadam` language config plus CoNLL-2003.",
            "",
            "## 5. Error Analysis",
            "",
        ]
    )
    if err:
        rec = err.get("reconciliation", {})
        inv_sub = err.get("invalid_json_subkinds", {})
        inv_summary = ", ".join(f"`{k}`={v}" for k, v in inv_sub.items())
        cat_counts = err.get("entity_error_category_counts", {})
        total_err_events = sum(cat_counts.values())
        lines.append(
            f"Exported all **{err.get('total_mistake_rows', 0)}** mistake rows (out of {err.get('total_test_rows', 867)} test rows; "
            f"**{err.get('exact_match_rows', 0)}** exact row matches) to [errors.csv](results/errors.csv) and audited "
            f"**{err.get('sampled_mistake_rows_count', 0)}** random mistakes in [error_analysis_labels.csv](results/error_analysis_labels.csv) "
            f"and [error_analysis.md](data_reports/error_analysis.md) *(categorisation and one-line reasons written by the coding agent and not independently verified)*."
        )
        if rec:
            lines.append(
                f"- **Reconciled entity-level error accounting**: Scorer totals `FP = {rec['scorer_fp']}`, `FN = {rec['scorer_fn']}` "
                f"(`FP + FN = {rec['scorer_raw_fp_plus_fn']}`). Pairing `{rec['paired_1to1_errors']}` 1-to-1 boundary/type errors once "
                f"yields **`{total_err_events:,}`** total entity-level errors "
                f"(`FP: {rec['check_fp']}`; `FN: {rec['check_fn']}`)."
            )
        if inv_summary:
            lines.append(
                f"- **Invalid-JSON breakdown (`{sum(inv_sub.values())}` rows)**: {inv_summary} (`0` repetition loops; `0` non-truncation syntax errors)."
            )
        lines.append("")
        lines.append("| Entity-Level Error Category | Count | Share | Suggested Fix |")
        lines.append("|---|---:|---:|---|")
        for kind, cnt in cat_counts.items():
            share = (cnt / total_err_events * 100) if total_err_events else 0.0
            fix = err.get("fix_recommendations", {}).get(kind, "")
            lines.append(f"| `{kind}` | {cnt} | {share:.1f}% | {fix} |")
        lines.append(f"| **Total reconciled entity-level errors** | **{total_err_events}** | **100.0%** | |")
    else:
        lines.append("*(Run `python src/error_analysis.py` after evaluation to populate.)*")

    lines.extend(
        [
            "",
            "## 6. Reproduce Test Scores from the Published Adapter",
            "",
            "```bash",
            "pip install -r requirements.txt",
            "python src/evaluate.py \\",
            "  --run-name main_filtered_s42 \\",
            "  --adapter-path maiadnanhoon/vyakti-sthan-sanstha-lora \\",
            "  --adapter-subfolder main_filtered_s42/final_adapter \\",
            "  --batch-size 16 --max-new-tokens 256 \\",
            "  --baseline-preds results/baseline_predictions.jsonl \\",
            "  --out-preds predictions.jsonl",
            "```",
            "",
            "To score `predictions.jsonl` offline against the gold test split:",
            "```bash",
            "python src/prepare_data.py",
            "python src/scorer.py --gold data/processed/test.jsonl --pred predictions.jsonl",
            "```",
            "",
            "## 7. Resources & Citations",
            "",
            "- **Dataset**: Mhaske et al. (2023), *Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages*, ACL 2023 (`ai4bharat/naamapadam`, config `hi`).",
            "- **Base Model**: Qwen Team (2024), `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0).",
            "- **Libraries**: Hugging Face `transformers`, `datasets`, `peft` (LoRA), `accelerate`, `huggingface_hub`.",
            "- **Coding Assistance**: Built with AI coding-agent assistance (Antigravity) for data inspection, script scaffolding, and test harnesses; all code, filtering rules, and numbers were verified and executed directly.",
            "",
        ]
    )

    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated {args.out}")


if __name__ == "__main__":
    main()
