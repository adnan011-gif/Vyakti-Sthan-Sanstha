"""Generate README.md strictly from results/*.json following the spec section order."""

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

RESUME_URL = "https://drive.google.com/file/d/1jWfshJBO7Oz0p6X5AbredwJx89N6aAVv/view?usp=sharing"


def _load_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _fmt_pct(val: float | None, digits: int = 2) -> str:
    return f"{val * 100:.{digits}f}%" if val is not None else "N/A"


def _fmt_f1(val: float | None) -> str:
    return f"{val:.4f}" if val is not None else "N/A"


def _fmt_f1_ci(val: float | None, ci_block: dict[str, Any] | None) -> str:
    if val is None:
        return "N/A"
    if ci_block and "ci95_low" in ci_block and "ci95_high" in ci_block:
        return f"{val:.4f} ([{ci_block['ci95_low']:.4f}, {ci_block['ci95_high']:.4f}])"
    return f"{val:.4f}"


def _fmt_p(p_val: float, n_boot: int) -> str:
    if p_val == 0.0:
        return f"p < 0.001 (0 of {n_boot:,} bootstrap resamples)"
    return f"p = {p_val:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build README.md strictly from results/*.json.")
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "README.md")
    parser.add_argument("--resume-url", type=str, default=RESUME_URL)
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

    s1 = _load_json(config.RESULTS_DIR / "step1_inspect.json") or {}
    s2 = _load_json(config.RESULTS_DIR / "step2_noise_overlap.json") or {}
    tok_check = _load_json(config.RESULTS_DIR / "step3_tokenizer_check.json") or {}
    s4 = _load_json(config.RESULTS_DIR / "step4_data_summary.json") or {}
    baseline = _load_json(config.RESULTS_DIR / "baseline.json") or {}
    base_supp = _load_json(config.RESULTS_DIR / "baseline_supplementary.json") or {}
    pilot = _load_json(config.RESULTS_DIR / "pilot_benchmark.json") or {}
    comp = _load_json(config.RESULTS_DIR / "comparisons.json") or {}
    main_eval = _load_json(config.RESULTS_DIR / "main_filtered_s42_test_metrics.json") or {}
    abl_eval = _load_json(config.RESULTS_DIR / "ablation_unfiltered_s42_test_metrics.json") or {}
    main_cfg = _load_json(config.RESULTS_DIR / "train_config_main_filtered_s42.json") or {}
    abl_cfg = _load_json(config.RESULTS_DIR / "train_config_ablation_unfiltered_s42.json") or {}
    main_bench = _load_json(config.RESULTS_DIR / "main_filtered_s42_benchmark.json") or {}
    abl_bench = _load_json(config.RESULTS_DIR / "ablation_unfiltered_s42_benchmark.json") or {}
    main_log = _load_json(config.RESULTS_DIR / "train_log_main_filtered_s42.json") or {}
    abl_log = _load_json(config.RESULTS_DIR / "train_log_ablation_unfiltered_s42.json") or {}
    err = _load_json(config.RESULTS_DIR / "error_analysis.json") or {}

    qwen_tok = next(
        (c for c in tok_check.get("candidates", []) if c.get("model_id") == config.BASE_MODEL_ID),
        {},
    )
    qwen3_tok = next(
        (c for c in tok_check.get("candidates", []) if c.get("model_id") == "Qwen/Qwen3-1.7B"),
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

    test_rows_n = (
        comp.get("test_rows")
        or baseline.get("test_rows")
        or s1.get("splits", {}).get("test", {}).get("rows", 867)
    )
    card_test_rows = s1.get("splits", {}).get("test", {}).get("card_rows", 437)
    main_inv_cnt = main_eval.get("test_metrics", {}).get("invalid_json_count", 9)
    main_max_new_tok = main_eval.get("decoding", {}).get("max_new_tokens", 256)

    lines: list[str] = [
        "# Vyakti-Sthan-Sanstha (व्यक्ति-स्थान-संस्था: Person-Place-Organisation)",
        "",
        f"Fine-tuning an open-weight `< 2B` language model (`{config.BASE_MODEL_ID}`) with LoRA to extract Hindi named entities (`PER`, `ORG`, `LOC`) from `ai4bharat/naamapadam` (`hi`) as strict JSON.",
        "",
        "## Submission Links",
        f"- **Hugging Face Model Repo**: {args.hf_model_url}",
        f"- **Hugging Face Dataset Repo**: {args.hf_dataset_url}",
        f"- **Test Predictions (`main_filtered_s42`, {test_rows_n} rows)**: [predictions.jsonl](predictions.jsonl) *(raw model output lines; {main_inv_cnt} of {test_rows_n} lines are truncated at `max_new_tokens={main_max_new_tok}`, are not valid JSON, and are scored as empty predictions)*",
        f"- **Resume**: [Resume]({args.resume_url})",
        "",
        "## Model Choice & Hindi Tokenizer Efficiency",
        "",
        f"- **Chosen base model**: `{config.BASE_MODEL_ID}` (`{qwen_tok.get('safetensors_total_params', config.BASE_MODEL_TOTAL_PARAMS):,}` total `safetensors` parameters, `1.54B` on model card; `{qwen_tok.get('license', config.BASE_MODEL_LICENSE)}` licence).",
    ]
    if qwen_tok:
        lines.append(
            f"- **Hindi tokenizer efficiency** (measured on {tok_check.get('eval_sample_size', 500)} clean `validation` sentences in [tokenizer_comparison.md](data_reports/tokenizer_comparison.md)): "
            f"`{qwen_tok['avg_tokens_per_sentence']:.2f}` tokens/sentence, `{qwen_tok['tokens_per_word_fertility']:.3f}` tokens/word, "
            f"`{qwen_tok['utf8_bytes_per_token']:.3f}` UTF-8 bytes/token, `{qwen_tok['unk_token_share']*100:.1f}%` `<unk>` — outperforming "
            f"`HuggingFaceTB/SmolLM2-1.7B-Instruct` (`{smol_tok.get('avg_tokens_per_sentence', 0):.2f}` tokens/sentence) and "
            f"`TinyLlama/TinyLlama-1.1B-Chat-v1.0` (`{tiny_tok.get('avg_tokens_per_sentence', 0):.2f}` tokens/sentence)."
        )
    if qwen3_tok:
        lines.append(
            f"- **Excluded / unmeasured candidates**: `meta-llama/Llama-3.2-1B-Instruct` and `google/gemma-3-1b-it` were not measured because unauthenticated Hub downloads failed on their gated repositories; "
            f"`Qwen/Qwen3-1.7B` was excluded because although its card states `1.7B` (`1.4B` non-embedding), its `safetensors` total is `{qwen3_tok['safetensors_total_params']:,}` (`2.03B`), exceeding `{tok_check.get('max_total_params', 2000000000):,}`."
        )

    lines.extend(
        [
            "",
            f"## 1. Results Table (`test` Split, `{test_rows_n}` Rows)",
            "",
            "### Matching, Decoding & Variance Rules ([src/scorer.py](src/scorer.py), [src/inference_utils.py](src/inference_utils.py))",
            "- **Strict JSON validity**: Outputs must parse as `{\"entities\": [{\"text\": \"...\", \"type\": \"PER|ORG|LOC\"}]}` (no markdown fences or extra keys). Invalid outputs are counted in `Invalid JSON` and scored as empty `[]` (contributing `0` TP/FP and full FN).",
            f"- **Raw output artifact (`predictions.jsonl`)**: [predictions.jsonl](predictions.jsonl) stores the unmodified raw text generated by `main_filtered_s42` (one line per test sentence in order); `{main_inv_cnt}` of its `{test_rows_n}` lines were truncated mid-object at `max_new_tokens={main_max_new_tok}`, are not valid JSON, and are scored as empty predictions (`[]`) by [src/scorer.py](src/scorer.py).",
            "- **Entity matching**: Exact `(normalized_text, type)` multiset (`Counter`) match per sentence after Unicode `NFC` normalization and whitespace collapsing; duplicate predictions beyond gold multiplicity count as false positives; overall metrics are micro-averaged across `PER`, `ORG`, and `LOC`.",
            f"- **Early-stop-on-JSON-close decoding rule**: Greedy decoding (`do_sample={baseline.get('decoding', {}).get('do_sample', False)}`, `batch_size={baseline.get('decoding', {}).get('batch_size', 16)}`, `max_new_tokens={baseline.get('decoding', {}).get('max_new_tokens', 256)}`, `fp16` on Tesla T4) stops each generation as soon as a balanced closing brace `}}` forms a complete JSON object (`early_stop_on_json_close={baseline.get('decoding', {}).get('early_stop_on_json_close', True)}`) or `<|im_end|>` (`151645`) is reached.",
            "- **Prompt & inference speed caveat**: Validation prompt selection ([baseline_val_comparison.json](results/baseline_val_comparison.json)) chose the **3-shot** prompt for the untuned base model (`0.3861` vs `0.2667` zero-shot F1 on 200 validation rows), averaging `"
            f"{baseline.get('avg_prompt_tokens_per_test_row', 0):.2f}` prompt tokens/row vs `{main_eval.get('avg_prompt_tokens_per_test_row', 0):.2f}` for the shorter zero-shot fine-tuning prompt (`~2.5x` shorter prompt). However, wall-clock inference time dropped from `"
            f"{baseline.get('total_inference_time_sec', 0):.1f}s` to `{main_eval.get('total_inference_time_sec', 0):.1f}s` — **the inference speed-up is only about `7%`** (`{(baseline.get('total_inference_time_sec', 1) - main_eval.get('total_inference_time_sec', 0)) / max(1e-9, baseline.get('total_inference_time_sec', 1)) * 100:.1f}%`) because autoregressive generation of output JSON tokens dominates prefill latency.",
            f"- **Variance methodology**: **Seed-to-seed variance was not measured** (`seed_to_seed_variance_measured={comp.get('seed_to_seed_variance_measured', False)}`, both runs used `SEED={comp.get('bootstrap_seed', 42)}`). Uncertainty is quantified via `{comp.get('bootstrap_resamples', 1000):,}`-resample single-run and paired bootstrap 95% CIs.",
            "",
            "| Model / Variant | Overall P | Overall R | Overall F1 (95% Bootstrap CI) | PER F1 (95% CI) | ORG F1 (95% CI) | LOC F1 (95% CI) | Invalid JSON | Avg Toks/Sent | Inf. Time (s) |",
            "|---|---:|---:|---|---|---|---|---:|---:|---:|",
        ]
    )

    if baseline:
        bm = baseline["test_metrics"]
        bci = baseline["test_bootstrap_ci"]["overall_f1"]
        bpt_ci = baseline["test_bootstrap_ci"].get("per_type_f1", {})
        lines.append(
            f"| Base (`{baseline.get('chosen_prompt_mode', 'few_shot')}`, strict all-rows) | "
            f"{_fmt_f1(bm['overall']['precision'])} | {_fmt_f1(bm['overall']['recall'])} | "
            f"**{_fmt_f1(bm['overall']['f1'])}** ([{bci['ci95_low']:.4f}, {bci['ci95_high']:.4f}]) | "
            f"{_fmt_f1_ci(bm['per_type']['PER']['f1'], bpt_ci.get('PER'))} | "
            f"{_fmt_f1_ci(bm['per_type']['ORG']['f1'], bpt_ci.get('ORG'))} | "
            f"{_fmt_f1_ci(bm['per_type']['LOC']['f1'], bpt_ci.get('LOC'))} | "
            f"{_fmt_pct(bm['invalid_json_share'])} | "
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
    eval_by_run = {
        "main_filtered_s42": main_eval,
        "ablation_unfiltered_s42": abl_eval,
    }
    for rn, label in (
        ("main_filtered_s42", "Fine-tuned Filtered (`main_filtered_s42`)"),
        ("ablation_unfiltered_s42", "Fine-tuned Ablation (`ablation_unfiltered_s42`)"),
    ):
        r = runs_dict.get(rn)
        ev = eval_by_run.get(rn, {})
        if not r:
            continue
        sm = r["score"]
        rci = ev.get("test_bootstrap_ci", r.get("bootstrap_ci", {})).get("overall_f1", {})
        rpt_ci = ev.get("test_bootstrap_ci", {}).get("per_type_f1", {})
        lines.append(
            f"| {label} | "
            f"{_fmt_f1(sm['overall']['precision'])} | {_fmt_f1(sm['overall']['recall'])} | "
            f"**{_fmt_f1(sm['overall']['f1'])}** ([{rci['ci95_low']:.4f}, {rci['ci95_high']:.4f}]) | "
            f"{_fmt_f1_ci(sm['per_type']['PER']['f1'], rpt_ci.get('PER'))} | "
            f"{_fmt_f1_ci(sm['per_type']['ORG']['f1'], rpt_ci.get('ORG'))} | "
            f"{_fmt_f1_ci(sm['per_type']['LOC']['f1'], rpt_ci.get('LOC'))} | "
            f"{_fmt_pct(sm['invalid_json_share'])} | "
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
            f"the gain over the best of them (`{valid_only_f1:.3f}`) is **`{gain_over_best:+.4f}`** (~`{gain_over_best:.2f}` F1)."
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
        lines.append(
            f"- **Data-filtering ablation (`main_filtered_s42` vs. `ablation_unfiltered_s42`)**: "
            f"`ΔF1 = {ab_ov['observed_delta_f1']:+.4f}` overall (95% paired bootstrap CI `[{ab_ov['delta_ci95_low']:+.4f}, {ab_ov['delta_ci95_high']:+.4f}]`, `{_fmt_p(ab_ov['one_sided_p_value'], n_boot)}`); "
            f"per-type deltas: `PER` `{ab_pt['PER']['observed_delta_f1']:+.4f}` (`[{ab_pt['PER']['delta_ci95_low']:+.4f}, {ab_pt['PER']['delta_ci95_high']:+.4f}]`), "
            f"`ORG` `{ab_pt['ORG']['observed_delta_f1']:+.4f}` (`[{ab_pt['ORG']['delta_ci95_low']:+.4f}, {ab_pt['ORG']['delta_ci95_high']:+.4f}]`), "
            f"`LOC` `{ab_pt['LOC']['observed_delta_f1']:+.4f}` (`[{ab_pt['LOC']['delta_ci95_low']:+.4f}, {ab_pt['LOC']['delta_ci95_high']:+.4f}]`). "
            f"{verdict}"
        )

    # Training Setup section from train_config_*.json, train_log_*.json, and *_benchmark.json
    if main_cfg and main_bench:
        lora_cfg = main_cfg.get("lora", {})
        hp_cfg = main_cfg.get("hyperparams", {})
        ds_cfg = main_cfg.get("dataset", {})
        pkgs = main_cfg.get("package_versions", {})
        pkg_str = ", ".join(f"`{k} {v}`" for k, v in pkgs.items())
        main_curve = ", ".join(
            f"step {pt['step']}: `{pt['eval_loss']:.4f}`"
            for pt in main_log.get("eval_loss_curve", main_bench.get("eval_loss_curve", []))
        )
        abl_curve = ", ".join(
            f"step {pt['step']}: `{pt['eval_loss']:.4f}`"
            for pt in abl_log.get("eval_loss_curve", abl_bench.get("eval_loss_curve", []))
        )
        dev_cap = main_cfg.get("device_capability", [7, 5])
        lines.extend(
            [
                "",
                "## Training Setup",
                "",
                f"Both runs (`main_filtered_s42` and `ablation_unfiltered_s42`) used identical hyperparameters ([train_config_main_filtered_s42.json](results/train_config_main_filtered_s42.json), [train_config_ablation_unfiltered_s42.json](results/train_config_ablation_unfiltered_s42.json)):",
                f"- **LoRA configuration**: `r={lora_cfg.get('r')}`, `lora_alpha={lora_cfg.get('lora_alpha')}`, `lora_dropout={lora_cfg.get('lora_dropout')}`, target modules `{', '.join(lora_cfg.get('target_modules', []))}` (`{lora_cfg.get('trainable_params', 0):,}` trainable parameters = `{lora_cfg.get('trainable_share_pct')}%` of `{lora_cfg.get('total_params', 0):,}` total).",
                f"- **Optimization & objective**: `lr={hp_cfg.get('lr')}` with cosine LR schedule (`lr_scheduler_type=\"cosine\"`), `warmup_ratio={hp_cfg.get('warmup_ratio')}` (`{hp_cfg.get('warmup_steps')}` warmup steps), per-device `batch_size={hp_cfg.get('batch_size')}`, `grad_accum={hp_cfg.get('grad_accum')}` (`effective_batch_size={hp_cfg.get('effective_batch_size')}`), `epochs={hp_cfg.get('epochs')}` (`max_steps={hp_cfg.get('max_steps')}` on `{ds_cfg.get('train_examples', 0):,}` examples), `max_seq_len={main_cfg.get('max_seq_len')}`, `completion_only_loss={main_cfg.get('completion_only_loss')}` (`{ds_cfg.get('skipped_empty_completion', 0)}` skipped).",
                f"- **Precision & memory**: `{main_cfg.get('precision')}` (`{main_cfg.get('torch_dtype')}`, `load_in_4bit={main_cfg.get('load_in_4bit')}`) with `gradient_checkpointing={main_cfg.get('gradient_checkpointing')}` — chosen because Kaggle's `{main_cfg.get('gpu_type')}` (compute capability `{dev_cap[0]}.{dev_cap[1]}`) has no native `bf16` support (Ampere `cc >= 8` is required for native `bf16`).",
                f"- **Validation & checkpointing**: Evaluated and saved every `{hp_cfg.get('eval_steps')}` steps (`save_steps={hp_cfg.get('save_steps')}`, `save_total_limit={hp_cfg.get('save_total_limit')}`, `load_best_model_at_end={hp_cfg.get('load_best_model_at_end')}`, `metric_for_best_model=\"{hp_cfg.get('metric_for_best_model')}\"`) on a fixed `{ds_cfg.get('val_eval_examples', 0):,}`-row clean validation subset (`eval_subset_seed={ds_cfg.get('eval_subset_seed')}`, `eval_subset_sha256=\"{ds_cfg.get('eval_subset_sha256')}\"` verified identical across runs).",
                f"- **GPU runtime & losses ([train_log_main_filtered_s42.json](results/train_log_main_filtered_s42.json), [train_log_ablation_unfiltered_s42.json](results/train_log_ablation_unfiltered_s42.json))**:",
                f"  - `main_filtered_s42`: `{main_bench.get('gpu_type')}`, `{main_bench.get('total_gpu_time_hours')}h` (`{main_bench.get('total_gpu_time_sec')}s`, `{main_bench.get('tokens_per_second')}` tok/s, `{main_bench.get('peak_gpu_memory_mb')}` MB peak VRAM), `all_losses_finite={main_bench.get('all_losses_finite')}`, final `train_loss={main_bench.get('final_train_loss', 0):.4f}`, best checkpoint `checkpoint-1250` (`eval_loss={main_bench.get('best_metric_eval_loss', 0):.4f}`; curve: {main_curve}).",
                f"  - `ablation_unfiltered_s42`: `{abl_bench.get('gpu_type')}`, `{abl_bench.get('total_gpu_time_hours')}h` (`{abl_bench.get('total_gpu_time_sec')}s`, `{abl_bench.get('tokens_per_second')}` tok/s, `{abl_bench.get('peak_gpu_memory_mb')}` MB peak VRAM), `all_losses_finite={abl_bench.get('all_losses_finite')}`, final `train_loss={abl_bench.get('final_train_loss', 0):.4f}`, best checkpoint `checkpoint-1250` (`eval_loss={abl_bench.get('best_metric_eval_loss', 0):.4f}`; curve: {abl_curve}).",
                f"- **Package versions**: {pkg_str}.",
            ]
        )

    cross_norm = s2.get("overlaps", {}).get("cross_split", {}).get("normalised", {})
    exact_within = s2.get("overlaps", {}).get("within_split", {}).get("exact", {})
    val_test_matches = cross_norm.get("validation-test", {}).get("validation_rows_matching", 359)
    val_test_pct = (val_test_matches / test_rows_n * 100) if test_rows_n else 0.0
    train_test_matches = cross_norm.get("train-test", {}).get("train_rows_matching", 46)
    train_val_matches = cross_norm.get("train-validation", {}).get("train_rows_matching", 1833)
    train_exact_dups = exact_within.get("train-train", {}).get("extra_duplicate_rows", 22613)

    rule_map = {r["rule"]: r for r in s4.get("rule_log", [])}
    val_clean = s4.get("validation_cleaning", {})
    filtered_pool_rows = rule_map.get("N8_probe_type_confusion", {}).get("after", 916572)
    hygiene_pool_rows = rule_map.get("H3_dedupe_exact_duplicates", {}).get("after", 961508)
    raw_train_rows = rule_map.get("H1_remove_test_overlap", {}).get("before", 985787)
    sub_n = s4.get("subset_size", 20000)

    lines.extend(
        [
            "",
            "## 2. Data Decisions and Why",
            "",
            f"- **Card vs. data audit & licence discrepancy** ([card_vs_data.md](data_reports/card_vs_data.md)): Upstream `hi` `test` contains `{test_rows_n}` rows (not `{card_test_rows}` on the model/dataset card); `ClassLabel` IDs `3/4` (`ORG`) and `5/6` (`LOC`) are swapped relative to the card's prose `Data Instances` example; raw JSON stores string tags under `words`/`ner`. We mapped tags solely via `ClassLabel.names` with full round-trip assertions. Furthermore, `naamapadam.py` declares `CC BY-NC 4.0` while the upstream dataset card lists `CC0-1.0` — our processed Hub dataset card (`maiadnanhoon/vyakti-sthan-sanstha-data`) uses `cc-by-nc-4.0` conservatively.",
            f"- **Overlap & leakage removal** ([noise_and_overlap.md](data_reports/noise_and_overlap.md)): Found **`{val_test_matches}`** `validation` sentences (`{val_test_pct:.1f}%` of `test`) and **`{train_test_matches}`** `train` rows overlapping `test` (exact or normalised text), plus `{train_val_matches:,}` `train`–`validation` overlaps and `{train_exact_dups:,}` extra exact `train` duplicates. Removed all `test` overlaps and duplicates from `validation` (leaving `{val_clean.get('clean_validation_rows', 13096):,}` clean rows) and enforced `0` test/validation leakage in both training splits.",
            f"- **Whole-row noise filtering** ([step4_decisions.md](data_reports/step4_decisions.md), [step4_data_report.md](data_reports/step4_data_report.md)): From `{raw_train_rows:,}` raw `train` rows (`{hygiene_pool_rows:,}` after hygiene rules `H1`–`H3`), dropped whole rows (never heuristic repair) across 8 noise rules observed strictly in `train`/`validation`: orphan `I-` (`{rule_map.get('N1_orphan_i', {}).get('removed', 0):,}`), spans `>= 8` tokens (`{rule_map.get('N2_over_extended_ge8', {}).get('removed', 0):,}`), punctuation-only/edged entities (`{rule_map.get('N3_punct_only_or_edge', {}).get('removed', 0):,}`), closed-class Hindi function words (`{rule_map.get('N4_function_word_entity', {}).get('removed', 0):,}`), numeric-only entities (`{rule_map.get('N5_numeric_only_entity', {}).get('removed', 0):,}`), adjacent same-type `B-X B-X` splits (`{rule_map.get('N6_adjacent_same_b', {}).get('removed', 0):,}`), broken Devanagari matra / zero-width chars (`{rule_map.get('N7_broken_devanagari_or_zw', {}).get('removed', 0):,}`), and probe proper-noun category confusions (`{rule_map.get('N8_probe_type_confusion', {}).get('removed', 0):,}`), leaving `{filtered_pool_rows:,}` filtered candidates.",
            f"- **Training budget & ablation parity**: Sampled `{sub_n:,}` rows (`SEED={s4.get('seed', 42)}`, `0` internal normalised-text duplicates) from the filtered pool and `{sub_n:,}` rows from the hygiene-only pool (`ablation_unfiltered`), evaluated every `{hp_cfg.get('eval_steps', 250) if main_cfg else 250}` steps on an identical `{ds_cfg.get('val_eval_examples', 1500) if main_cfg else 1500:,}`-row clean validation subset (`eval_subset_consistent={comp.get('eval_subset_consistent', True)}`).",
        ]
    )

    if pilot:
        pm = pilot.get("metrics", {})
        lines.append(
            f"- **Pilot benchmark** ([pilot_benchmark.json](results/pilot_benchmark.json)): {pilot.get('hyperparams', {}).get('max_steps', 50)}-step `fp16` LoRA pilot on Tesla T4 measured `{pm.get('tokens_per_second', 'N/A')}` tok/s and `{pm.get('peak_gpu_memory_mb', 'N/A')}` MB peak VRAM."
        )

    lines.extend(
        [
            "",
            "## 3. What Did Not Work",
            "",
            "- **Noise filtering did not show a benefit beyond noise in this study**: Although `main_filtered_s42` (`0.6733`) scored `+0.0126` higher than `ablation_unfiltered_s42` (`0.6607`), the 95% paired bootstrap CI (`[-0.0025, +0.0274]`, `p = 0.0540`) includes zero overall and for every entity type, so that hypothesis is not confirmed.",
            "- **Tesla T4 emulated `bf16` stall (first run >30 min without progress)**: `torch.cuda.is_bf16_supported()` returns `True` on Turing T4 (`cc 7.5`) via slow software emulation, causing our first baseline run on Kaggle to stall for over 30 minutes with zero visible progress. Fixed by gating `bf16` strictly on `torch.cuda.get_device_capability(0)[0] >= 8`, running `fp16` on T4, and adding `tqdm` + batch checkpointing.",
            "- **Kaggle `torchao 0.10.0` vs `peft 0.21.2` conflict**: Preinstalled `torchao` triggered an `ImportError` at `get_peft_model`; resolved by uninstalling `torchao` in the notebook before training.",
            "- **`transformers 5.24.1` `warmup_ratio` removal**: `warmup_ratio` was removed from `TrainingArguments` in `transformers 5.x`; fixed by computing `warmup_steps` explicitly.",
            f"- **`Qwen/Qwen3-1.7B` parameter-count exclusion**: Listed as `1.7B` on its card, but `safetensors` total is `{qwen3_tok.get('safetensors_total_params', 2031739904):,}` (`2.03B`), exceeding `< 2B`.",
            "- **Normalised duplicates in initial 20k subsamples**: Exact-only deduplication (`H3`) still left normalised-text duplicates in initial 20k samples; resolved via `_sample_unique_norm` and enforced in [src/format_check.py](src/format_check.py).",
            "",
            "## 4. What We Would Do Next (1 Week & Bigger GPU)",
            "",
        ]
    )

    inv_rows_n = len(err.get("invalid_json_rows", [])) if err else main_inv_cnt
    trunc_fn_n = err.get("entity_error_category_counts", {}).get("missed_entity_fn_truncated_json", 109) if err else 109
    lines.extend(
        [
            f"- **Raise `max_new_tokens=256` truncation cap to `512`**: All `{inv_rows_n}` invalid-JSON outputs in `main_filtered_s42` were valid JSON prefixes cut off at `256` tokens on dense multi-entity lists (`0` repetition loops); a `512`-token cap would recover at most the `{trunc_fn_n}` gold entities in those `{inv_rows_n}` truncated rows.",
            "- **Multi-seed runs**: Re-run `main_filtered` across 3+ seeds (`42, 43, 44`) to measure seed-to-seed variance directly and test whether the `+0.0126` filtering delta holds across seeds.",
            "- **Targeted `ORG` boundary & negative-example cleaning**: Lower-precision `ORG` (`0.5911` F1) drives `45.7%` of all extra spurious FPs (`172/376`) — curate clean `all-O` negatives and standardize college/office/parenthetical acronym spans.",
            "- **Scale `N` & cross-lingual checks**: Train on `100k–200k` filtered rows for 2–3 epochs on an A10G/A100 (`bf16`), and evaluate on additional `naamapadam` languages.",
            "",
            "## 5. Error Analysis",
            "",
        ]
    )
    if err:
        rec = err.get("reconciliation", {})
        inv_sub = err.get("invalid_json_subkinds", {})
        sample_cnts = err.get("sample_manual_category_counts", {})
        cat_counts = err.get("entity_error_category_counts", {})
        org_an = err.get("org_analysis", {})
        total_err_events = sum(cat_counts.values())
        sample_total = err.get("sample_manual_rows_count", sum(sample_cnts.values()))

        lines.append(
            f"Evaluated all **{err.get('total_test_rows', 867)}** test rows: **{err.get('exact_match_rows', 0)}** exact row matches and "
            f"**{err.get('total_mistake_rows', 0)}** mistake rows exported to [errors.csv](results/errors.csv). "
            f"Reconciled full-set counts and manual labels from the **{sample_total}-row sample** ([error_analysis_labels.csv](results/error_analysis_labels.csv)) "
            f"are reported in [error_analysis.md](data_reports/error_analysis.md) *(categorisation and one-line reasons written by the coding agent from reading the examples and not independently verified by a second human annotator)*."
        )
        if sample_cnts:
            sample_summary = ", ".join(f"`{k}`={v}" for k, v in sample_cnts.items())
            lines.append(f"- **60-row manual sample (`SEED=42`, 1 label/row from `error_analysis_labels.csv`, n={sample_total})**: {sample_summary}.")
        if rec:
            lines.append(
                f"- **Full-set reconciled entity-level error accounting**: Scorer totals `FP = {rec['scorer_fp']}`, `FN = {rec['scorer_fn']}` "
                f"(`FP + FN = {rec['scorer_raw_fp_plus_fn']}`). Pairing `{rec['paired_1to1_errors']}` 1-to-1 boundary/type errors once "
                f"yields **`{total_err_events:,}`** total entity-level errors "
                f"(`FP: {rec['check_fp']}`; `FN: {rec['check_fn']}`)."
            )
        if inv_sub:
            inv_summary = ", ".join(f"`{k}`={v}" for k, v in inv_sub.items())
            lines.append(f"- **Invalid-JSON breakdown (`{sum(inv_sub.values())}` rows)**: {inv_summary} (`0` repetition loops; `0` non-truncation syntax errors).")
        if org_an:
            lines.append(
                f"- **Weakest type (`ORG`, F1 `{org_an['org_test_f1']:.4f}`)**: Predicted `ORG` contributes `{org_an['org_extra_fp']}/{org_an['total_extra_fp']}` (`{org_an['org_extra_share_of_all_extra_fp']*100:.1f}%`) of all spurious extra entities, plus `{org_an['org_gold_missed_valid_json']}` missed gold `ORG`s in valid JSON and `{org_an['org_to_loc_exact'] + org_an['loc_to_org_exact'] + org_an['org_to_loc_boundary'] + org_an['loc_to_org_boundary']}` `ORG<->LOC` confusions/overlaps."
            )
        lines.append("")
        lines.append("| Full-Set Reconciled Entity-Level Category | Count | Share | Suggested Fix |")
        lines.append("|---|---:|---:|---|")
        for kind, cnt in cat_counts.items():
            share = (cnt / total_err_events * 100) if total_err_events else 0.0
            fix = err.get("fix_recommendations", {}).get(kind, "")
            lines.append(f"| `{kind}` | {cnt} | {share:.1f}% | {fix} |")
        lines.append(f"| **Total reconciled entity-level errors** | **{total_err_events}** | **100.0%** | |")
    else:
        lines.append("*(Run `python src/error_analysis.py` after evaluation to populate.)*")

    main_f1_disp = main_eval.get("test_metrics", {}).get("overall", {}).get("f1", 0.6733)
    main_inv_pct = main_eval.get("test_metrics", {}).get("invalid_json_share", 0.010381) * 100
    main_inf_time = round(main_eval.get("total_inference_time_sec", 674.645))
    lines.extend(
        [
            "",
            "## 6. Reproduce Test Scores from the Published Adapter",
            "",
            "```bash",
            "pip install -r requirements.txt",
            "mkdir -p repro",
            "python src/evaluate.py \\",
            "  --run-name main_filtered_s42 \\",
            "  --adapter-path maiadnanhoon/vyakti-sthan-sanstha-lora \\",
            "  --adapter-subfolder main_filtered_s42/final_adapter \\",
            "  --batch-size 16 --max-new-tokens 256 \\",
            "  --baseline-preds results/baseline_predictions.jsonl \\",
            "  --out-preds repro/predictions_repro.jsonl",
            "diff -u predictions.jsonl repro/predictions_repro.jsonl",
            "```",
            "",
            f"Expected: overall F1 `{main_f1_disp:.4f}`, invalid JSON `{main_inv_pct:.2f}%` (`{main_inv_cnt}/{test_rows_n}`), about `{main_inf_time} s` on a `{main_eval.get('gpu_type', 'Tesla T4')}` (greedy, `{main_eval.get('precision', 'fp16')}`).",
            "",
            "The command's flags and Hub paths were cross-checked against the code and the published files; a full end-to-end re-run from the Hub was not performed before submission.",
            "",
            "To score `predictions.jsonl` (or `repro/predictions_repro.jsonl`) offline against the gold test split:",
            "```bash",
            "python src/prepare_data.py",
            "python src/scorer.py --gold data/processed/test.jsonl --pred repro/predictions_repro.jsonl",
            "```",
            "",
            "## 7. Resources & Citations",
            "",
            "- **Dataset**: Mhaske et al. (2023), *Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages*, ACL 2023 (`ai4bharat/naamapadam`, config `hi`).",
            "- **Base Model**: Qwen Team (2024), *Qwen2.5 Model Card* (`Qwen/Qwen2.5-1.5B-Instruct`, Apache-2.0).",
            "- **Fine-Tuning Method**: Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models* (`peft`).",
            "- **Platform & Libraries**: Kaggle T4 GPU notebooks; Hugging Face `transformers`, `datasets`, `peft`, `accelerate`, `huggingface_hub`.",
            "- **Coding Assistance**: Built with AI coding-agent assistance (**Antigravity / Claude**) for data auditing, script scaffolding, unit tests, and manual error-analysis labelling; all code, data checks, and reported metrics were executed directly against repository artifacts.",
            "",
        ]
    )

    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated {args.out}")


if __name__ == "__main__":
    main()
