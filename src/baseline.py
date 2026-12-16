"""Part 1 Baseline: select zero-shot vs few-shot on clean validation, then evaluate base model once on test."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.data_utils import (
    build_clean_validation_rows,
    build_test_rows,
    load_naamapadam_hi,
)
from src.prompts import build_inference_messages, render_chat_prompt
from src.scorer import bootstrap_ci, score_predictions


def _select_dtype_and_device() -> tuple[str, torch.dtype, str]:
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        if torch.cuda.is_bf16_supported():
            return "cuda", torch.bfloat16, f"bf16 ({gpu_name})"
        return "cuda", torch.float16, f"fp16 ({gpu_name})"
    return "cpu", torch.float32, "fp32 (CPU)"


def _to_single_line(raw_output: str) -> str:
    """Collapse internal newlines to spaces so JSONL remains strictly one line per row."""
    return " ".join(raw_output.replace("\r", "\n").splitlines()).strip()


@torch.inference_mode()
def generate_predictions(
    model: Any,
    tokenizer: Any,
    sentences: list[str],
    few_shot: bool,
    batch_size: int,
    max_new_tokens: int,
    device: str,
) -> tuple[list[str], float, float]:
    """Run batched greedy generation and return (single_line_outputs, elapsed_sec, avg_prompt_toks)."""
    prompts = [
        render_chat_prompt(
            tokenizer,
            build_inference_messages(sent, few_shot=few_shot),
            add_generation_prompt=True,
        )
        for sent in sentences
    ]
    prompt_tok_counts = [len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts]
    avg_prompt_toks = sum(prompt_tok_counts) / len(prompt_tok_counts) if prompt_tok_counts else 0.0

    outputs: list[str] = []
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        input_len = enc["input_ids"].shape[1]

        gen_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        new_tokens = gen_ids[:, input_len:]
        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        outputs.extend(_to_single_line(txt) for txt in decoded)

    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return outputs, elapsed, avg_prompt_toks


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate untuned base model on Hindi NER.")
    parser.add_argument("--model-id", type=str, default=config.BASE_MODEL_ID)
    parser.add_argument("--val-sample-size", type=int, default=config.BASELINE_VAL_SAMPLE_SIZE)
    parser.add_argument("--batch-size", type=int, default=config.EVAL_BATCH_SIZE)
    parser.add_argument("--max-new-tokens", type=int, default=config.MAX_NEW_TOKENS)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=config.RESULTS_DIR / "baseline.json",
    )
    parser.add_argument(
        "--out-preds",
        type=Path,
        default=config.RESULTS_DIR / "baseline_predictions.jsonl",
    )
    args = parser.parse_args()

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ds = load_naamapadam_hi(verify_tags=True, splits_to_load=("validation", "test"))
    clean_val_rows, val_clean_stats = build_clean_validation_rows(ds)
    test_rows = build_test_rows(ds)

    rng = random.Random(config.SEED)
    val_sample = rng.sample(clean_val_rows, min(args.val_sample_size, len(clean_val_rows)))
    val_sentences = [r["sentence"] for r in val_sample]
    val_gold = [r["entities"] for r in val_sample]

    device, torch_dtype, precision_label = _select_dtype_and_device()
    gpu_type = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    precision_str = "bf16" if torch_dtype == torch.bfloat16 else ("fp16" if torch_dtype == torch.float16 else "fp32")

    print(f"Loading {args.model_id} on {gpu_type} ({precision_label})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch_dtype,
    ).to(device)
    model.eval()
    # Clear sampling fields so greedy do_sample=False never emits warnings across transformers versions
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    # 1. Pick between zero-shot and few-shot on clean validation sample (never test)
    val_selection: dict[str, Any] = {}
    for mode_name, few_shot_flag in (("zero_shot", False), ("few_shot", True)):
        preds, elapsed, avg_ptoks = generate_predictions(
            model=model,
            tokenizer=tokenizer,
            sentences=val_sentences,
            few_shot=few_shot_flag,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            device=device,
        )
        sc = score_predictions(val_gold, preds)
        sc.pop("_per_row_counts", None)
        val_selection[mode_name] = {
            "few_shot": few_shot_flag,
            "val_sample_size": len(val_sample),
            "inference_time_sec": round(elapsed, 3),
            "avg_prompt_tokens": round(avg_ptoks, 2),
            "score": sc,
        }
        print(
            f"[val {mode_name}] F1={sc['overall']['f1']:.4f} "
            f"(P={sc['overall']['precision']:.4f}, R={sc['overall']['recall']:.4f}, "
            f"invalid_json={sc['invalid_json_share']*100:.2f}%)"
        )

    zero_f1 = val_selection["zero_shot"]["score"]["overall"]["f1"]
    few_f1 = val_selection["few_shot"]["score"]["overall"]["f1"]
    chosen_mode = "few_shot" if few_f1 > zero_f1 else "zero_shot"
    chosen_few_shot = chosen_mode == "few_shot"
    print(f"Selected prompt mode from validation: {chosen_mode} (zero_shot={zero_f1:.4f}, few_shot={few_f1:.4f})")

    # 2. Run chosen prompt ONCE on full 867-row test split in exact order
    test_sentences = [r["sentence"] for r in test_rows]
    test_gold = [r["entities"] for r in test_rows]
    test_sent_tok_counts = [
        len(tokenizer.encode(s, add_special_tokens=False)) for s in test_sentences
    ]
    avg_tokens_per_test_sentence = sum(test_sent_tok_counts) / len(test_sent_tok_counts)

    test_preds, test_elapsed_sec, test_avg_prompt_toks = generate_predictions(
        model=model,
        tokenizer=tokenizer,
        sentences=test_sentences,
        few_shot=chosen_few_shot,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        device=device,
    )
    assert len(test_preds) == 867, f"Expected 867 test predictions, got {len(test_preds)}"

    args.out_preds.write_text("\n".join(test_preds) + "\n", encoding="utf-8")

    test_score = score_predictions(test_gold, test_preds)
    test_score.pop("_per_row_counts", None)
    test_ci = bootstrap_ci(test_gold, test_preds, n_bootstrap=args.bootstrap, seed=config.SEED)

    out_preds_resolved = args.out_preds.resolve()
    preds_file_str = (
        str(out_preds_resolved.relative_to(ROOT_DIR))
        if out_preds_resolved.is_relative_to(ROOT_DIR)
        else str(args.out_preds)
    )

    summary: dict[str, Any] = {
        "model_id": args.model_id,
        "base_model_total_params": config.BASE_MODEL_TOTAL_PARAMS,
        "base_model_license": config.BASE_MODEL_LICENSE,
        "gpu_type": gpu_type,
        "precision": precision_str,
        "decoding": {
            "do_sample": False,
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
        },
        "validation_cleaning": val_clean_stats,
        "prompt_selection_on_validation": val_selection,
        "chosen_prompt_mode": chosen_mode,
        "test_rows": len(test_rows),
        "avg_tokens_per_hindi_test_sentence": round(avg_tokens_per_test_sentence, 3),
        "avg_prompt_tokens_per_test_row": round(test_avg_prompt_toks, 2),
        "total_inference_time_sec": round(test_elapsed_sec, 3),
        "test_metrics": test_score,
        "test_bootstrap_ci": test_ci,
        "predictions_file": preds_file_str,
    }

    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {args.out_json} and {args.out_preds} (867 lines)")
    print(
        f"[test {chosen_mode}] overall F1={test_score['overall']['f1']:.4f} "
        f"(P={test_score['overall']['precision']:.4f}, R={test_score['overall']['recall']:.4f}), "
        f"invalid_json={test_score['invalid_json_share']*100:.2f}%, "
        f"time={test_elapsed_sec:.1f}s, avg_toks/sent={avg_tokens_per_test_sentence:.2f}"
    )


if __name__ == "__main__":
    main()
