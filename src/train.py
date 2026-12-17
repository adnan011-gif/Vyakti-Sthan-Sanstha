"""Step 5: Fine-tune Qwen2.5-1.5B-Instruct with plain fp16 LoRA and completion-only loss."""

from __future__ import annotations

import argparse
import hashlib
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
from huggingface_hub import HfApi, snapshot_download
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
    if jsonl_path is not None and jsonl_path.exists() and not hf_dataset_id:
        return [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    if hf_dataset_id:
        ds = load_dataset(hf_dataset_id, split=hf_split)
        return [dict(row) for row in ds]
    if jsonl_path is not None and jsonl_path.exists():
        return [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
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
    """Mirror saved checkpoints to Google Drive / persistent storage."""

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


class HubSubfolderCallback(TrainerCallback):
    """Non-fatal upload of checkpoints, adapter, and results to a private HF Hub subfolder."""

    def __init__(self, repo_id: str, run_name: str, private: bool = True) -> None:
        self.repo_id = repo_id
        self.run_name = run_name
        self.private = private
        self.api = HfApi()
        self.upload_records: list[dict[str, Any]] = []
        self.repo_ready = False
        try:
            self.api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
            self.repo_ready = True
        except Exception as exc:
            msg = f"create_repo failed for {repo_id}: {exc}"
            print(f"[hub ERROR] {msg} — continuing training locally.", flush=True)
            self.upload_records.append({"target": "__create_repo__", "ok": False, "error": msg})

    def safe_upload_folder(self, folder_path: Path, path_in_repo: str, commit_message: str) -> bool:
        try:
            if not self.repo_ready:
                self.api.create_repo(
                    repo_id=self.repo_id, repo_type="model", private=self.private, exist_ok=True
                )
                self.repo_ready = True
            self.api.upload_folder(
                folder_path=str(folder_path),
                repo_id=self.repo_id,
                repo_type="model",
                path_in_repo=path_in_repo,
                commit_message=commit_message,
            )
            self.upload_records.append({"target": path_in_repo, "ok": True, "error": None})
            print(f"[hub] Uploaded {path_in_repo} to {self.repo_id}", flush=True)
            return True
        except Exception as exc:
            msg = str(exc)
            print(f"[hub ERROR] Failed to upload folder {path_in_repo}: {msg}", flush=True)
            self.upload_records.append({"target": path_in_repo, "ok": False, "error": msg})
            return False

    def safe_upload_file(self, file_path: Path, path_in_repo: str, commit_message: str) -> bool:
        try:
            if not self.repo_ready:
                self.api.create_repo(
                    repo_id=self.repo_id, repo_type="model", private=self.private, exist_ok=True
                )
                self.repo_ready = True
            self.api.upload_file(
                path_or_fileobj=str(file_path),
                path_in_repo=path_in_repo,
                repo_id=self.repo_id,
                repo_type="model",
                commit_message=commit_message,
            )
            self.upload_records.append({"target": path_in_repo, "ok": True, "error": None})
            print(f"[hub] Uploaded {path_in_repo} to {self.repo_id}", flush=True)
            return True
        except Exception as exc:
            msg = str(exc)
            print(f"[hub ERROR] Failed to upload file {path_in_repo}: {msg}", flush=True)
            self.upload_records.append({"target": path_in_repo, "ok": False, "error": msg})
            return False

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        ckpt_name = f"checkpoint-{state.global_step}"
        src = Path(args.output_dir) / ckpt_name
        if src.exists():
            self.safe_upload_folder(
                folder_path=src,
                path_in_repo=f"{self.run_name}/{ckpt_name}",
                commit_message=f"Checkpoint {ckpt_name} ({self.run_name})",
            )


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


def _list_checkpoints(search_dir: Path) -> list[tuple[int, Path]]:
    if not search_dir.exists():
        return []
    ckpts: list[tuple[int, Path]] = []
    for p in search_dir.iterdir():
        if p.is_dir():
            m = re.fullmatch(r"checkpoint-(\d+)", p.name)
            if m:
                ckpts.append((int(m.group(1)), p))
    ckpts.sort(key=lambda x: x[0])
    return ckpts


def _find_latest_checkpoint(search_dir: Path) -> Path | None:
    ckpts = _list_checkpoints(search_dir)
    return ckpts[-1][1] if ckpts else None


def _resolve_resume_checkpoint(
    resume_arg: str | None,
    output_dir: Path,
    drive_dir: Path | None,
    hub_model_id: str | None = None,
    run_name: str | None = None,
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
    if hub_model_id and run_name:
        try:
            api = HfApi()
            files = api.list_repo_files(repo_id=hub_model_id, repo_type="model")
            prefix = f"{run_name}/checkpoint-"
            steps = sorted(
                {
                    int(f[len(prefix) :].split("/", 1)[0])
                    for f in files
                    if f.startswith(prefix) and f[len(prefix) :].split("/", 1)[0].isdigit()
                }
            )
            if steps:
                latest_step = steps[-1]
                ckpt_sub = f"{run_name}/checkpoint-{latest_step}"
                snap_dir = Path(
                    snapshot_download(
                        repo_id=hub_model_id,
                        repo_type="model",
                        allow_patterns=f"{ckpt_sub}/*",
                    )
                )
                src = snap_dir / ckpt_sub
                if src.exists():
                    restored = output_dir / f"checkpoint-{latest_step}"
                    output_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(src, restored)
                    print(f"[resume] Restored {ckpt_sub} from HF Hub {hub_model_id}", flush=True)
                    return str(restored)
        except Exception as exc:
            print(f"[resume] HF Hub checkpoint lookup skipped ({exc})", flush=True)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-1.5B-Instruct for Hindi NER JSON.")
    parser.add_argument("--run-name", type=str, default="main_filtered_s42")
    parser.add_argument("--model-id", type=str, default=config.BASE_MODEL_ID)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train_filtered.jsonl")
    parser.add_argument("--val-file", type=Path, default=PROCESSED_DIR / "validation.jsonl")
    parser.add_argument(
        "--hf-dataset",
        type=str,
        default=None,
        help="Optional HF dataset ID (e.g. maiadnanhoon/vyakti-sthan-sanstha-data)",
    )
    parser.add_argument("--hf-train-split", type=str, default="train", help="Split name in --hf-dataset")
    parser.add_argument("--output-dir", type=Path, default=None, help="Defaults to outputs/<run-name>")
    parser.add_argument("--drive-dir", type=Path, default=None, help="Optional persistent mirror folder")
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=None,
        help="Optional bundle dir (defaults to /kaggle/working/outputs_for_download/<run-name> on Kaggle)",
    )
    parser.add_argument("--hub-model-id", type=str, default=None, help="Optional private HF Hub repo")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-public", action="store_true", help="Default is private HF repo")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None, help="'auto' or checkpoint path")

    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--max-seq-len", type=int, default=config.MAX_SEQ_LEN)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional optimizer step cap (for smoke tests)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--eval-steps", type=int, default=250)
    parser.add_argument("--save-steps", type=int, default=250)
    parser.add_argument(
        "--eval-subset-size",
        "--eval-val-size",
        dest="eval_subset_size",
        type=int,
        default=1500,
    )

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
    parser.add_argument("--log-json", type=Path, default=None, help="Optional extra combined log JSON path")
    args = parser.parse_args()

    output_dir = args.output_dir or (ROOT_DIR / "outputs" / args.run_name)
    set_seed(args.seed)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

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
        f"Run={args.run_name} | model={args.model_id} | split={args.hf_train_split} | seed={args.seed} | "
        f"gpu={gpu_name} (cc={device_capability}, precision={precision_str}, dtype={torch_dtype_str})",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_rows = _load_rows(args.train_file, args.hf_dataset, args.hf_train_split)
    val_rows_all = _load_rows(args.val_file, args.hf_dataset, "validation")

    # Always sample the FIXED validation subset using config.SEED (42), never args.seed
    val_sample_n = min(200 if args.pilot else args.eval_subset_size, len(val_rows_all))
    rng_val = random.Random(config.SEED)
    val_rows = rng_val.sample(val_rows_all, val_sample_n)
    eval_subset_hash = hashlib.sha256(
        "\n".join(r["sentence"] for r in val_rows).encode("utf-8")
    ).hexdigest()[:16]

    eff_batch = args.batch_size * args.grad_accum
    effective_max_steps = args.pilot_steps if args.pilot else args.max_steps
    if effective_max_steps is not None:
        cap = min(len(train_rows), max(effective_max_steps * eff_batch + 64, 256))
        train_rows = train_rows[:cap]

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

    if use_fp16:
        for param in model.parameters():
            if param.requires_grad:
                param.data = param.data.to(torch.float32)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    eval_steps = 25 if args.pilot else args.eval_steps
    save_steps = args.save_steps
    save_strategy = "no" if args.pilot else "steps"
    logging_steps = 10 if args.pilot else 25
    steps_per_epoch = max(1, math.ceil(len(train_dataset) / eff_batch))
    total_opt_steps = (
        effective_max_steps
        if effective_max_steps is not None
        else max(1, int(steps_per_epoch * args.epochs))
    )
    warmup_steps = max(1, int(total_opt_steps * args.warmup_ratio))

    ta_sig = inspect.signature(TrainingArguments.__init__)
    eval_kw = "eval_strategy" if "eval_strategy" in ta_sig.parameters else "evaluation_strategy"
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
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
        "save_steps": save_steps,
        "save_total_limit": 2,
        "load_best_model_at_end": not args.pilot,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_pin_memory": use_cuda,
    }
    if effective_max_steps is not None:
        ta_kwargs["max_steps"] = effective_max_steps
        ta_kwargs["num_train_epochs"] = 1.0
    else:
        ta_kwargs["num_train_epochs"] = args.epochs

    training_args = TrainingArguments(**ta_kwargs)

    callbacks: list[TrainerCallback] = []
    if args.drive_dir is not None and not args.pilot:
        callbacks.append(DriveMirrorCallback(args.drive_dir))
    hub_cb: HubSubfolderCallback | None = None
    if args.push_to_hub and args.hub_model_id and not args.pilot:
        hub_cb = HubSubfolderCallback(
            repo_id=args.hub_model_id,
            run_name=args.run_name,
            private=not args.hub_public,
        )
        callbacks.append(hub_cb)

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
        output_dir,
        args.drive_dir,
        hub_model_id=args.hub_model_id if args.push_to_hub else None,
        run_name=args.run_name,
    )

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    if use_cuda:
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - t0

    peak_mem_mb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2) if use_cuda else 0.0
    toks_per_sec = round(trainer.total_train_tokens / elapsed_sec, 2) if elapsed_sec > 0 else 0.0

    losses = [
        entry["loss"] for entry in trainer.state.log_history if "loss" in entry
    ] + [
        entry["eval_loss"] for entry in trainer.state.log_history if "eval_loss" in entry
    ]
    all_finite = bool(losses) and all(math.isfinite(float(x)) for x in losses)

    final_adapter_dir: Path | None = None
    saved_adapter_files: list[str] = []
    if not args.pilot:
        final_adapter_dir = output_dir / "final_adapter"
        trainer.save_model(str(final_adapter_dir))
        tokenizer.save_pretrained(str(final_adapter_dir))
        saved_adapter_files = sorted(p.name for p in final_adapter_dir.iterdir() if p.is_file())
        if args.drive_dir is not None:
            dst_final = args.drive_dir / "final_adapter"
            if dst_final.exists():
                shutil.rmtree(dst_final)
            shutil.copytree(final_adapter_dir, dst_final)
        if hub_cb is not None:
            hub_cb.safe_upload_folder(
                folder_path=final_adapter_dir,
                path_in_repo=f"{args.run_name}/final_adapter",
                commit_message=f"Upload best final_adapter ({args.run_name})",
            )

    saved_ckpts = [p.name for _, p in _list_checkpoints(output_dir)]
    eval_curve = [
        {"step": entry["step"], "eval_loss": entry["eval_loss"]}
        for entry in trainer.state.log_history
        if "eval_loss" in entry
    ]

    run_slug = "pilot" if args.pilot else args.run_name
    config_path = config.RESULTS_DIR / (
        "pilot_train_config.json" if args.pilot else f"train_config_{run_slug}.json"
    )
    log_path = config.RESULTS_DIR / f"train_log_{run_slug}.json"
    bench_path = config.RESULTS_DIR / (
        "pilot_benchmark.json" if args.pilot else f"{run_slug}_benchmark.json"
    )

    config_payload: dict[str, Any] = {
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
        "dataset": {
            "hf_dataset": args.hf_dataset,
            "hf_train_split": args.hf_train_split,
            "train_file": str(args.train_file) if args.train_file else None,
            "train_examples": len(train_dataset),
            "val_eval_examples": len(val_dataset),
            "eval_subset_seed": config.SEED,
            "eval_subset_sha256": eval_subset_hash,
            "skipped_empty_completion": train_dataset.skipped_empty_completion,
        },
        "seed": args.seed,
        "max_seq_len": args.max_seq_len,
        "lora": {
            "r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "target_modules": sorted(list(lora_config.target_modules)),
            "trainable_params": trainable_params,
            "total_params": total_params,
            "trainable_share_pct": round(trainable_params / total_params * 100, 4),
        },
        "hyperparams": {
            "epochs": args.epochs if effective_max_steps is None else None,
            "max_steps": effective_max_steps if effective_max_steps is not None else trainer.state.max_steps,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch_size": eff_batch,
            "lr": args.lr,
            "warmup_ratio": args.warmup_ratio,
            "warmup_steps": warmup_steps,
            "eval_steps": eval_steps,
            "save_steps": save_steps,
            "save_total_limit": 2,
            "load_best_model_at_end": not args.pilot,
            "metric_for_best_model": "eval_loss",
        },
        "hub": {
            "push_to_hub": bool(args.push_to_hub and args.hub_model_id and not args.pilot),
            "hub_model_id": args.hub_model_id,
            "subfolder": args.run_name,
            "private": not args.hub_public,
        },
    }

    metrics_payload: dict[str, Any] = {
        "run_name": args.run_name,
        "mode": "pilot" if args.pilot else "full",
        "gpu_type": gpu_name,
        "device_capability": device_capability,
        "precision": precision_str,
        "torch_dtype": torch_dtype_str,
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
        "saved_checkpoints_in_output_dir": saved_ckpts,
        "final_adapter_dir": str(final_adapter_dir) if final_adapter_dir else None,
        "saved_adapter_files": saved_adapter_files,
        "resumed_from_checkpoint": resume_ckpt,
        "eval_loss_curve": eval_curve,
    }

    if args.pilot:
        step4_summary_path = config.RESULTS_DIR / "step4_data_summary.json"
        if step4_summary_path.exists():
            s4 = json.loads(step4_summary_path.read_text(encoding="utf-8"))
            tokens_full = s4["gpu_time_budget"]["tokens_per_run"]
        else:
            tokens_full = 5_328_267
        proj_hours = (tokens_full / toks_per_sec / 3600.0) if toks_per_sec > 0 else None
        metrics_payload["pilot_projection"] = {
            "tokens_per_full_20k_run": tokens_full,
            "projected_hours_per_20k_run": round(proj_hours, 3) if proj_hours else None,
            "projected_hours_for_3_runs": round(proj_hours * 3, 3) if proj_hours else None,
        }

    log_payload: dict[str, Any] = {
        "run_name": args.run_name,
        "mode": "pilot" if args.pilot else "full",
        "eval_loss_curve": eval_curve,
        "log_history": trainer.state.log_history,
    }

    config_path.write_text(json.dumps(config_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    log_path.write_text(json.dumps(log_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    bench_path.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.log_json is not None:
        args.log_json.parent.mkdir(parents=True, exist_ok=True)
        args.log_json.write_text(
            json.dumps({"config": config_payload, "metrics": metrics_payload, "log_history": trainer.state.log_history}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if hub_cb is not None:
        for fp in (config_path, log_path, bench_path):
            hub_cb.safe_upload_file(
                file_path=fp,
                path_in_repo=f"{args.run_name}/results/{fp.name}",
                commit_message=f"Upload {fp.name} ({args.run_name})",
            )

    # Copy final_adapter and results JSONs to /kaggle/working/outputs_for_download/<run>/ on Kaggle (or --download-dir)
    download_dir: Path | None = args.download_dir
    if download_dir is None and Path("/kaggle/working").exists():
        download_dir = Path("/kaggle/working/outputs_for_download") / run_slug

    if download_dir is not None:
        download_dir.mkdir(parents=True, exist_ok=True)
        for fp in (config_path, log_path, bench_path):
            shutil.copy2(fp, download_dir / fp.name)
        if final_adapter_dir is not None and final_adapter_dir.exists():
            dst_adapter = download_dir / "final_adapter"
            if dst_adapter.exists():
                shutil.rmtree(dst_adapter)
            shutil.copytree(final_adapter_dir, dst_adapter)
        print(f"[download] Copied results JSONs and final_adapter to {download_dir}", flush=True)

    print(f"Saved config -> {config_path}", flush=True)
    print(f"Saved log    -> {log_path}", flush=True)
    print(f"Saved bench  -> {bench_path}", flush=True)
    print(f"Saved checkpoints in {output_dir}: {saved_ckpts}", flush=True)
    print(f"Eval losses: {eval_curve}", flush=True)
    print(
        f"Best checkpoint loaded: {trainer.state.best_model_checkpoint} "
        f"(eval_loss={trainer.state.best_metric})",
        flush=True,
    )
    if final_adapter_dir:
        print(
            f"Best LoRA adapter saved to {final_adapter_dir} | files={saved_adapter_files}",
            flush=True,
        )
    if hub_cb is not None:
        total_up = len(hub_cb.upload_records)
        failed_up = [r for r in hub_cb.upload_records if not r["ok"]]
        if not failed_up:
            print(
                f"[hub SUMMARY] All {total_up}/{total_up} HF Hub uploads succeeded to {hub_cb.repo_id}/{args.run_name}.",
                flush=True,
            )
        else:
            failed_names = [r["target"] for r in failed_up]
            print(
                f"[hub SUMMARY] WARNING: {len(failed_up)}/{total_up} HF Hub upload(s) failed ({failed_names}); "
                f"all local checkpoints and final_adapter are preserved.",
                flush=True,
            )


if __name__ == "__main__":
    main()
