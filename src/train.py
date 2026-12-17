"""Step 5: Fine-tune Qwen2.5-1.5B-Instruct with plain fp16 LoRA and completion-only loss."""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import math
import random
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.inference_utils import select_precision
from src.prompts import build_inference_messages, build_sft_messages, render_chat_prompt

PROCESSED_DIR = config.DATA_DIR / "processed"
TRACKED_PACKAGES: tuple[str, ...] = (
    "torch",
    "transformers",
    "peft",
    "trl",
    "accelerate",
    "datasets",
    "huggingface_hub",
)


def _collect_package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def _load_rows(
    jsonl_path: Path | None,
    hf_dataset_id: str | None,
    hf_split: str,
) -> list[dict[str, Any]]:
    if jsonl_path is not None and jsonl_path.exists():
        return [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    if hf_dataset_id:
        ds = load_dataset(hf_dataset_id, split=hf_split)
        return [dict(row) for row in ds]
    raise FileNotFoundError(
        f"Neither local file ({jsonl_path}) nor --hf-dataset was provided/available."
    )


class CompletionSFTDataset(Dataset):
    """Tokenized SFT dataset masking prompt tokens with -100 so loss covers JSON completion only."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        max_seq_len: int,
    ) -> None:
        self.samples: list[dict[str, list[int]]] = []
        skipped_empty_completion = 0

        for row in rows:
            sentence = row["sentence"]
            target_json = row["target_json"]
            prompt_str = render_chat_prompt(
                tokenizer,
                build_inference_messages(sentence, few_shot=False),
                add_generation_prompt=True,
            )
            full_str = render_chat_prompt(
                tokenizer,
                build_sft_messages(sentence, target_json),
                add_generation_prompt=False,
            )
            prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
            full_ids = tokenizer.encode(full_str, add_special_tokens=False)

            if full_ids[: len(prompt_ids)] == prompt_ids:
                prompt_len = len(prompt_ids)
                input_ids = full_ids
            else:
                # Fallback if BPE boundary merges across prompt/completion seam
                comp_str = full_str[len(prompt_str) :] if full_str.startswith(prompt_str) else target_json
                comp_ids = tokenizer.encode(comp_str, add_special_tokens=False)
                prompt_len = len(prompt_ids)
                input_ids = prompt_ids + comp_ids

            input_ids = input_ids[:max_seq_len]
            masked_len = min(prompt_len, len(input_ids))
            labels = [-100] * masked_len + input_ids[masked_len:]

            if all(lbl == -100 for lbl in labels):
                skipped_empty_completion += 1
                continue

            self.samples.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": [1] * len(input_ids),
                    "labels": labels,
                }
            )

        self.skipped_empty_completion = skipped_empty_completion

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


@dataclass
class CompletionDataCollator:
    """Pad batch inputs and labels dynamically to the longest sequence in the batch."""

    pad_token_id: int

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids: list[list[int]] = []
        batch_attn: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attn.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attn, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


class DriveMirrorCallback(TrainerCallback):
    """Mirror saved checkpoints and final adapter weights to Google Drive / persistent storage."""

    def __init__(self, drive_dir: Path) -> None:
        self.drive_dir = drive_dir

    def _sync_dir(self, src_dir: Path, dst_dir: Path) -> None:
        dst_dir.parent.mkdir(parents=True, exist_ok=True)
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(src_dir, dst_dir)

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        ckpt_name = f"checkpoint-{state.global_step}"
        src = Path(args.output_dir) / ckpt_name
        if src.exists():
            self._sync_dir(src, self.drive_dir / ckpt_name)


class CompletionMetricsTrainer(Trainer):
    """Trainer subclass counting exact non-padding tokens processed during training steps."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.total_train_tokens = 0
        self.total_completion_tokens = 0

    def training_step(self, model: Any, inputs: dict[str, Any], *args: Any, **kwargs: Any) -> torch.Tensor:
        if "attention_mask" in inputs:
            self.total_train_tokens += int(inputs["attention_mask"].sum().item())
        if "labels" in inputs:
            self.total_completion_tokens += int((inputs["labels"] != -100).sum().item())
        return super().training_step(model, inputs, *args, **kwargs)


def _find_latest_checkpoint(search_dir: Path) -> Path | None:
    if not search_dir.exists():
        return None
    ckpts: list[tuple[int, Path]] = []
    for p in search_dir.iterdir():
        if p.is_dir():
            m = re.fullmatch(r"checkpoint-(\d+)", p.name)
            if m:
                ckpts.append((int(m.group(1)), p))
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return ckpts[-1][1]


def _resolve_resume_checkpoint(
    resume_arg: str | None,
    output_dir: Path,
    drive_dir: Path | None,
) -> str | None:
    if not resume_arg:
        return None
    if resume_arg != "auto":
        return resume_arg
    local_ckpt = _find_latest_checkpoint(output_dir)
    if local_ckpt is not None:
        return str(local_ckpt)
    if drive_dir is not None:
        drive_ckpt = _find_latest_checkpoint(drive_dir)
        if drive_ckpt is not None:
            restored = output_dir / drive_ckpt.name
            output_dir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(drive_ckpt, restored)
            return str(restored)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-1.5B-Instruct for Hindi NER JSON.")
    parser.add_argument("--run-name", type=str, default="filtered_seed42")
    parser.add_argument("--model-id", type=str, default=config.BASE_MODEL_ID)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train_filtered.jsonl")
    parser.add_argument("--val-file", type=Path, default=PROCESSED_DIR / "validation.jsonl")
    parser.add_argument("--hf-dataset", type=str, default=None, help="Optional HF dataset ID fallback (e.g. maiadnanhoon/vyakti-sthan-sanstha-data)")
    parser.add_argument("--hf-train-split", type=str, default="train", help="Split name if loading train from --hf-dataset")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "outputs" / "filtered_seed42")
    parser.add_argument("--drive-dir", type=Path, default=None, help="Optional Google Drive mirror folder for checkpoints")
    parser.add_argument("--hub-model-id", type=str, default=None, help="Optional HF Hub repo for checkpoint & adapter push")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None, help="'auto' or checkpoint path")

    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--max-seq-len", type=int, default=config.MAX_SEQ_LEN)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--eval-val-size", type=int, default=1000)

    # LoRA settings
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)

    # Precision / memory options (default: plain fp16 LoRA + gradient checkpointing; no 4-bit)
    parser.add_argument("--load-in-4bit", action="store_true", help="Fallback only if fp16 LoRA OOMs")
    parser.add_argument("--bf16", action="store_true", help="Use bf16 instead of fp16 (only on Ampere+ GPUs)")

    # Pilot mode (~50 steps throughput & memory benchmark)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--pilot-steps", type=int, default=50)
    parser.add_argument("--log-json", type=Path, default=config.RESULTS_DIR / "train_config.json")
    args = parser.parse_args()

    set_seed(args.seed)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pkg_versions = _collect_package_versions()
    print("Package versions:", json.dumps(pkg_versions), flush=True)

    prec = select_precision(force_fp16=not args.bf16, prefer_bf16=args.bf16)
    use_cuda = prec["device"] == "cuda"
    gpu_name = prec["gpu_type"]
    device_capability = prec["device_capability"]
    load_dtype = prec["torch_dtype"]
    precision_str = prec["precision"]
    torch_dtype_str = prec["torch_dtype_str"]
    use_bf16 = precision_str == "bf16"
    use_fp16 = precision_str == "fp16"
    print(
        f"Training config: {args.model_id} on {gpu_name} "
        f"(cc={device_capability}, precision={precision_str}, dtype={torch_dtype_str})",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_rows = _load_rows(args.train_file, args.hf_dataset, args.hf_train_split)
    val_rows_all = _load_rows(args.val_file, args.hf_dataset, "validation")

    val_sample_n = min(200 if args.pilot else args.eval_val_size, len(val_rows_all))
    rng_val = random.Random(config.SEED)
    val_rows = rng_val.sample(val_rows_all, val_sample_n)

    if args.pilot:
        eff_batch = args.batch_size * args.grad_accum
        # Keep enough rows for pilot_steps + small buffer without tokenizing all 20k rows
        pilot_row_cap = min(len(train_rows), max(args.pilot_steps * eff_batch + 32, 256))
        train_rows = train_rows[:pilot_row_cap]

    train_dataset = CompletionSFTDataset(train_rows, tokenizer, max_seq_len=args.max_seq_len)
    val_dataset = CompletionSFTDataset(val_rows, tokenizer, max_seq_len=args.max_seq_len)
    collator = CompletionDataCollator(pad_token_id=tokenizer.pad_token_id)

    model_kwargs: dict[str, Any] = {}
    if args.load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=load_dtype,
        )
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["torch_dtype"] = load_dtype

    model = AutoModelForCausalLM.from_pretrained(args.model_id, **model_kwargs)
    if not args.load_in_4bit and use_cuda:
        model = model.to("cuda")

    model.config.use_cache = False
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.enable_input_require_grads()
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)

    # Ensure trainable LoRA weights are fp32 when using AMP fp16 GradScaler
    if use_fp16:
        for param in model.parameters():
            if param.requires_grad:
                param.data = param.data.to(torch.float32)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    eval_steps = 25 if args.pilot else args.eval_steps
    save_strategy = "no" if args.pilot else "steps"
    logging_steps = 10 if args.pilot else 25
    steps_per_epoch = max(1, math.ceil(len(train_dataset) / (args.batch_size * args.grad_accum)))
    total_opt_steps = args.pilot_steps if args.pilot else max(1, int(steps_per_epoch * args.epochs))
    warmup_steps = max(1, int(total_opt_steps * args.warmup_ratio))

    ta_sig = inspect.signature(TrainingArguments.__init__)
    eval_kw = "eval_strategy" if "eval_strategy" in ta_sig.parameters else "evaluation_strategy"
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir),
        "run_name": args.run_name,
        "seed": args.seed,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": warmup_steps,
        "optim": "adamw_torch",
        "fp16": use_fp16,
        "bf16": use_bf16,
        "gradient_checkpointing": True,
        "logging_steps": logging_steps,
        eval_kw: "steps",
        "eval_steps": eval_steps,
        "save_strategy": save_strategy,
        "save_steps": args.save_steps,
        "save_total_limit": 2,
        "load_best_model_at_end": not args.pilot,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_pin_memory": use_cuda,
    }
    if args.pilot:
        ta_kwargs["max_steps"] = args.pilot_steps
        ta_kwargs["num_train_epochs"] = 1.0
    else:
        ta_kwargs["num_train_epochs"] = args.epochs

    if args.push_to_hub and args.hub_model_id and not args.pilot:
        ta_kwargs["push_to_hub"] = True
        ta_kwargs["hub_model_id"] = args.hub_model_id
        ta_kwargs["hub_strategy"] = "every_save"

    training_args = TrainingArguments(**ta_kwargs)

    callbacks: list[TrainerCallback] = []
    if args.drive_dir is not None and not args.pilot:
        callbacks.append(DriveMirrorCallback(args.drive_dir))

    trainer_sig = inspect.signature(Trainer.__init__)
    tok_kw = (
        {"processing_class": tokenizer}
        if "processing_class" in trainer_sig.parameters
        else {"tokenizer": tokenizer}
    )

    trainer = CompletionMetricsTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
        callbacks=callbacks,
        **tok_kw,
    )

    resume_ckpt = _resolve_resume_checkpoint(
        args.resume_from_checkpoint,
        args.output_dir,
        args.drive_dir,
    )

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    if use_cuda:
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - t0

    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2) if use_cuda else 0.0
    )
    toks_per_sec = (
        round(trainer.total_train_tokens / elapsed_sec, 2) if elapsed_sec > 0 else 0.0
    )

    losses = [
        entry["loss"] for entry in trainer.state.log_history if "loss" in entry
    ] + [
        entry["eval_loss"] for entry in trainer.state.log_history if "eval_loss" in entry
    ]
    all_finite = bool(losses) and all(math.isfinite(float(x)) for x in losses)

    if not args.pilot:
        final_adapter_dir = args.output_dir / "final_adapter"
        trainer.save_model(str(final_adapter_dir))
        tokenizer.save_pretrained(str(final_adapter_dir))
        if args.drive_dir is not None:
            dst_final = args.drive_dir / "final_adapter"
            if dst_final.exists():
                shutil.rmtree(dst_final)
            shutil.copytree(final_adapter_dir, dst_final)
        if args.push_to_hub and args.hub_model_id:
            trainer.push_to_hub(commit_message=f"Upload best adapter ({args.run_name})")

    log_payload: dict[str, Any] = {
        "mode": "pilot" if args.pilot else "full",
        "run_name": args.run_name,
        "model_id": args.model_id,
        "package_versions": pkg_versions,
        "gpu_type": gpu_name,
        "device_capability": device_capability,
        "precision": precision_str,
        "torch_dtype": torch_dtype_str,
        "load_in_4bit": args.load_in_4bit,
        "gradient_checkpointing": True,
        "completion_only_loss": True,
        "seed": args.seed,
        "max_seq_len": args.max_seq_len,
        "train_examples": len(train_dataset),
        "val_eval_examples": len(val_dataset),
        "skipped_empty_completion": train_dataset.skipped_empty_completion,
        "lora": {
            "r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "target_modules": list(lora_config.target_modules),
            "trainable_params": trainable_params,
            "total_params": total_params,
            "trainable_share_pct": round(trainable_params / total_params * 100, 4),
        },
        "hyperparams": {
            "epochs": args.epochs if not args.pilot else None,
            "max_steps": args.pilot_steps if args.pilot else trainer.state.max_steps,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch_size": args.batch_size * args.grad_accum,
            "lr": args.lr,
            "warmup_ratio": args.warmup_ratio,
            "warmup_steps": warmup_steps,
            "eval_steps": eval_steps,
            "save_steps": args.save_steps,
        },
        "metrics": {
            "total_gpu_time_sec": round(elapsed_sec, 2),
            "total_gpu_time_hours": round(elapsed_sec / 3600.0, 4),
            "total_non_pad_train_tokens": trainer.total_train_tokens,
            "total_completion_tokens": trainer.total_completion_tokens,
            "tokens_per_second": toks_per_sec,
            "peak_gpu_memory_mb": peak_mem_mb,
            "all_losses_finite": all_finite,
            "final_train_loss": train_result.training_loss,
            "best_metric_eval_loss": trainer.state.best_metric,
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
            "resumed_from_checkpoint": resume_ckpt,
        },
        "log_history": trainer.state.log_history,
    }

    if args.pilot:
        # Project 1-epoch 20k-row runtime using measured tokens/sec and Step 4 effective token total
        step4_summary_path = config.RESULTS_DIR / "step4_data_summary.json"
        if step4_summary_path.exists():
            s4 = json.loads(step4_summary_path.read_text(encoding="utf-8"))
            tokens_full = s4["gpu_time_budget"]["tokens_per_run"]
        else:
            tokens_full = 5_308_673
        proj_hours = (tokens_full / toks_per_sec / 3600.0) if toks_per_sec > 0 else None
        log_payload["pilot_projection"] = {
            "tokens_per_full_20k_run": tokens_full,
            "projected_hours_per_20k_run": round(proj_hours, 3) if proj_hours else None,
            "projected_hours_for_3_runs": round(proj_hours * 3, 3) if proj_hours else None,
        }
        pilot_out = config.RESULTS_DIR / "pilot_benchmark.json"
        pilot_out.write_text(json.dumps(log_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved pilot benchmark to {pilot_out}")

    args.log_json.write_text(json.dumps(log_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved training log to {args.log_json}")
    print(json.dumps(log_payload["metrics"], indent=2))
    if args.pilot:
        print("Pilot projection:", json.dumps(log_payload["pilot_projection"], indent=2))


if __name__ == "__main__":
    main()
