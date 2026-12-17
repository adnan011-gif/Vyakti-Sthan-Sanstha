"""Part 4: Evaluate fine-tuned adapter/model on the test split and save predictions.jsonl."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.data_utils import build_test_rows, load_naamapadam_hi
from src.inference_utils import (
    generate_predictions_with_checkpoint,
    select_precision,
)
from src.scorer import (
    bootstrap_ci,
    load_jsonl,
    paired_bootstrap_test,
    score_predictions,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned Hindi NER model on test.")
    parser.add_argument("--run-name", type=str, default="filtered_seed42")
    parser.add_argument("--base-model-id", type=str, default=config.BASE_MODEL_ID)
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="Local checkpoint/adapter dir or HF Hub repo ID (omit to evaluate base model)",
    )
    parser.add_argument(
        "--adapter-subfolder",
        type=str,
        default=None,
        help="Optional subfolder inside --adapter-path HF repo (e.g. main_filtered_s42/final_adapter)",
    )
    parser.add_argument("--few-shot", action="store_true", help="Default False (zero-shot) for fine-tuned model")
    parser.add_argument("--test-limit", type=int, default=None, help="Optional N-row smoke limit on test split")
    parser.add_argument("--batch-size", type=int, default=config.EVAL_BATCH_SIZE)
    parser.add_argument("--max-new-tokens", type=int, default=config.MAX_NEW_TOKENS)
    parser.add_argument("--checkpoint-every-batches", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Resume from prediction checkpoint")
    parser.add_argument("--force-fp16", action="store_true", help="Force fp16 even on Ampere+ GPUs")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument(
        "--baseline-preds",
        type=Path,
        default=config.RESULTS_DIR / "baseline_predictions.jsonl",
        help="Optional baseline predictions JSONL for paired bootstrap test",
    )
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-preds", type=Path, default=None)
    args = parser.parse_args()

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = args.out_json or (config.RESULTS_DIR / f"eval_{args.run_name}.json")
    out_preds = args.out_preds or (ROOT_DIR / "predictions.jsonl")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_preds.parent.mkdir(parents=True, exist_ok=True)

    ds = load_naamapadam_hi(verify_tags=True, splits_to_load=("test",))
    test_rows = build_test_rows(ds)
    if args.test_limit is not None:
        if args.test_limit <= 0:
            raise ValueError("--test-limit must be > 0")
        test_rows = test_rows[: args.test_limit]

    prec = select_precision(force_fp16=args.force_fp16, prefer_bf16=True)
    device = prec["device"]
    torch_dtype = prec["torch_dtype"]
    precision_str = prec["precision"]
    torch_dtype_str = prec["torch_dtype_str"]
    gpu_type = prec["gpu_type"]
    device_capability = prec["device_capability"]

    tok_source = args.adapter_path if args.adapter_path else args.base_model_id
    print(
        f"Loading model={args.base_model_id} adapter={args.adapter_path} subfolder={args.adapter_subfolder} "
        f"on {gpu_type} (cc={device_capability}, precision={precision_str}, dtype={torch_dtype_str})...",
        flush=True,
    )
    try:
        tok_kwargs = {"subfolder": args.adapter_subfolder} if (args.adapter_path and args.adapter_subfolder) else {}
        tokenizer = AutoTokenizer.from_pretrained(tok_source, **tok_kwargs)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.base_model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_id,
        torch_dtype=torch_dtype,
    )
    if args.adapter_path:
        peft_kwargs = {"subfolder": args.adapter_subfolder} if args.adapter_subfolder else {}
        model = PeftModel.from_pretrained(model, args.adapter_path, **peft_kwargs)
    model = model.to(device)
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    test_sentences = [r["sentence"] for r in test_rows]
    test_gold = [r["entities"] for r in test_rows]
    sent_tok_counts = [
        len(tokenizer.encode(s, add_special_tokens=False)) for s in test_sentences
    ]
    avg_tokens_per_test_sentence = sum(sent_tok_counts) / len(sent_tok_counts)

    ckpt_path = out_preds.with_suffix(".ckpt.jsonl")
    ckpt_meta = {
        "run_name": args.run_name,
        "base_model_id": args.base_model_id,
        "adapter_path": args.adapter_path,
        "adapter_subfolder": args.adapter_subfolder,
        "few_shot": args.few_shot,
        "precision": precision_str,
        "target_rows": len(test_rows),
        "max_new_tokens": args.max_new_tokens,
    }

    preds, elapsed_sec, avg_prompt_toks = generate_predictions_with_checkpoint(
        model=model,
        tokenizer=tokenizer,
        sentences=test_sentences,
        few_shot=args.few_shot,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        device=device,
        desc=f"Eval {args.run_name}",
        checkpoint_path=ckpt_path,
        checkpoint_meta=ckpt_meta,
        checkpoint_every_batches=args.checkpoint_every_batches,
        resume=args.resume,
    )
    expected_rows = args.test_limit if args.test_limit is not None else 867
    assert len(preds) == expected_rows, f"Expected {expected_rows} predictions, got {len(preds)}"

    out_preds.write_text("\n".join(preds) + "\n", encoding="utf-8")

    meta_path = ckpt_path.with_suffix(".meta.json")
    if ckpt_path.exists():
        ckpt_path.unlink()
    if meta_path.exists():
        meta_path.unlink()

    test_score = score_predictions(test_gold, preds)
    test_score.pop("_per_row_counts", None)
    test_ci = bootstrap_ci(test_gold, preds, n_bootstrap=args.bootstrap, seed=config.SEED)

    paired_vs_baseline: dict[str, Any] | None = None
    if args.baseline_preds and args.baseline_preds.exists():
        base_lines = load_jsonl(args.baseline_preds)
        if len(base_lines) >= len(test_gold):
            paired_vs_baseline = paired_bootstrap_test(
                test_gold,
                base_lines[: len(test_gold)],
                preds,
                n_bootstrap=args.bootstrap,
                seed=config.SEED,
            )

    out_preds_resolved = out_preds.resolve()
    preds_file_str = (
        str(out_preds_resolved.relative_to(ROOT_DIR))
        if out_preds_resolved.is_relative_to(ROOT_DIR)
        else str(out_preds)
    )

    summary: dict[str, Any] = {
        "run_name": args.run_name,
        "base_model_id": args.base_model_id,
        "adapter_path": args.adapter_path,
        "adapter_subfolder": args.adapter_subfolder,
        "few_shot": args.few_shot,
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
        "test_rows": len(test_rows),
        "avg_tokens_per_hindi_test_sentence": round(avg_tokens_per_test_sentence, 3),
        "avg_prompt_tokens_per_test_row": round(avg_prompt_toks, 2),
        "total_inference_time_sec": round(elapsed_sec, 3),
        "test_metrics": test_score,
        "test_bootstrap_ci": test_ci,
        "paired_bootstrap_vs_baseline": paired_vs_baseline,
        "predictions_file": preds_file_str,
    }

    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {out_json} and {out_preds} ({len(preds)} lines)", flush=True)
    print(
        f"[eval {args.run_name}] overall F1={test_score['overall']['f1']:.4f} "
        f"(P={test_score['overall']['precision']:.4f}, R={test_score['overall']['recall']:.4f}), "
        f"invalid_json={test_score['invalid_json_share']*100:.2f}%, time={elapsed_sec:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
