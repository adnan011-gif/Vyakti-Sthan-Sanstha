"""Part 1 Baseline: select zero-shot vs few-shot on clean validation, then evaluate base model once on test."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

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
from src.inference_utils import (
    generate_predictions_with_checkpoint,
    select_precision,
)
from src.scorer import bootstrap_ci, score_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate untuned base model on Hindi NER.")
    parser.add_argument("--model-id", type=str, default=config.BASE_MODEL_ID)
    parser.add_argument("--val-sample-size", type=int, default=config.BASELINE_VAL_SAMPLE_SIZE)
    parser.add_argument("--test-limit", type=int, default=None, help="Optional N-row smoke limit on test split")
    parser.add_argument("--batch-size", type=int, default=config.EVAL_BATCH_SIZE)
    parser.add_argument("--max-new-tokens", type=int, default=config.MAX_NEW_TOKENS)
    parser.add_argument("--checkpoint-every-batches", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Resume from saved val comparison / test checkpoint")
    parser.add_argument("--force-fp16", action="store_true", help="Force fp16 even on Ampere+ GPUs")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument(
        "--out-val-json",
        type=Path,
        default=config.RESULTS_DIR / "baseline_val_comparison.json",
    )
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
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_preds.parent.mkdir(parents=True, exist_ok=True)

    ds = load_naamapadam_hi(verify_tags=True, splits_to_load=("validation", "test"))
    clean_val_rows, val_clean_stats = build_clean_validation_rows(ds)
    test_rows = build_test_rows(ds)
    if args.test_limit is not None:
        if args.test_limit <= 0:
            raise ValueError("--test-limit must be > 0")
        test_rows = test_rows[: args.test_limit]

    rng = random.Random(config.SEED)
    val_sample = rng.sample(clean_val_rows, min(args.val_sample_size, len(clean_val_rows)))
    val_sentences = [r["sentence"] for r in val_sample]
    val_gold = [r["entities"] for r in val_sample]

    prec = select_precision(force_fp16=args.force_fp16, prefer_bf16=True)
    device = prec["device"]
    torch_dtype = prec["torch_dtype"]
    precision_str = prec["precision"]
    torch_dtype_str = prec["torch_dtype_str"]
    gpu_type = prec["gpu_type"]
    device_capability = prec["device_capability"]

    print(
        f"Loading {args.model_id} on {gpu_type} (cc={device_capability}, "
        f"precision={precision_str}, dtype={torch_dtype_str})...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch_dtype,
    ).to(device)
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    # 1. Pick between zero-shot and few-shot on clean validation sample (never test)
    val_selection: dict[str, Any] | None = None
    if args.resume and args.out_val_json.exists():
        cached_val = json.loads(args.out_val_json.read_text(encoding="utf-8"))
        if (
            cached_val.get("model_id") == args.model_id
            and cached_val.get("val_sample_size") == len(val_sample)
            and cached_val.get("precision") == precision_str
        ):
            val_selection = cached_val["prompt_selection_on_validation"]
            print(f"[resume] Reusing validation prompt comparison from {args.out_val_json}", flush=True)

    if val_selection is None:
        val_selection = {}
        for mode_name, few_shot_flag in (("zero_shot", False), ("few_shot", True)):
            preds, elapsed, avg_ptoks = generate_predictions_with_checkpoint(
                model=model,
                tokenizer=tokenizer,
                sentences=val_sentences,
                few_shot=few_shot_flag,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                device=device,
                desc=f"Val {mode_name}",
                checkpoint_path=None,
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
                f"invalid_json={sc['invalid_json_share']*100:.2f}%, time={elapsed:.1f}s)",
                flush=True,
            )

    zero_f1 = val_selection["zero_shot"]["score"]["overall"]["f1"]
    few_f1 = val_selection["few_shot"]["score"]["overall"]["f1"]
    chosen_mode = "few_shot" if few_f1 > zero_f1 else "zero_shot"
    chosen_few_shot = chosen_mode == "few_shot"

    val_partial_payload = {
        "model_id": args.model_id,
        "gpu_type": gpu_type,
        "device_capability": device_capability,
        "precision": precision_str,
        "torch_dtype": torch_dtype_str,
        "val_sample_size": len(val_sample),
        "validation_cleaning": val_clean_stats,
        "prompt_selection_on_validation": val_selection,
        "chosen_prompt_mode": chosen_mode,
    }
    args.out_val_json.write_text(
        json.dumps(val_partial_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Saved partial validation comparison to {args.out_val_json} | "
        f"selected={chosen_mode} (zero_shot={zero_f1:.4f}, few_shot={few_f1:.4f})",
        flush=True,
    )

    # 2. Run chosen prompt ONCE on test split (with batch checkpointing)
    test_sentences = [r["sentence"] for r in test_rows]
    test_gold = [r["entities"] for r in test_rows]
    test_sent_tok_counts = [
        len(tokenizer.encode(s, add_special_tokens=False)) for s in test_sentences
    ]
    avg_tokens_per_test_sentence = sum(test_sent_tok_counts) / len(test_sent_tok_counts)

    ckpt_path = args.out_preds.with_suffix(".ckpt.jsonl")
    ckpt_meta = {
        "model_id": args.model_id,
        "chosen_prompt_mode": chosen_mode,
        "precision": precision_str,
        "target_rows": len(test_rows),
        "max_new_tokens": args.max_new_tokens,
    }

    test_preds, test_elapsed_sec, test_avg_prompt_toks = generate_predictions_with_checkpoint(
        model=model,
        tokenizer=tokenizer,
        sentences=test_sentences,
        few_shot=chosen_few_shot,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        device=device,
        desc=f"Test ({chosen_mode})",
        checkpoint_path=ckpt_path,
        checkpoint_meta=ckpt_meta,
        checkpoint_every_batches=args.checkpoint_every_batches,
        resume=args.resume,
    )
    expected_rows = args.test_limit if args.test_limit is not None else 867
    assert len(test_preds) == expected_rows, f"Expected {expected_rows} test predictions, got {len(test_preds)}"

    args.out_preds.write_text("\n".join(test_preds) + "\n", encoding="utf-8")

    # Clean up temporary checkpoint files once final outputs are ready
    meta_path = ckpt_path.with_suffix(".meta.json")
    if ckpt_path.exists():
        ckpt_path.unlink()
    if meta_path.exists():
        meta_path.unlink()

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
        "device_capability": device_capability,
        "precision": precision_str,
        "torch_dtype": torch_dtype_str,
        "decoding": {
            "do_sample": False,
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
            "early_stop_on_json_close": True,
        },
        "is_smoke_run": args.test_limit is not None,
        "test_limit": args.test_limit,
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
    print(f"Saved {args.out_json} and {args.out_preds} ({len(test_preds)} lines)", flush=True)
    print(
        f"[test {chosen_mode}] overall F1={test_score['overall']['f1']:.4f} "
        f"(P={test_score['overall']['precision']:.4f}, R={test_score['overall']['recall']:.4f}), "
        f"invalid_json={test_score['invalid_json_share']*100:.2f}%, "
        f"time={test_elapsed_sec:.1f}s, avg_toks/sent={avg_tokens_per_test_sentence:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
