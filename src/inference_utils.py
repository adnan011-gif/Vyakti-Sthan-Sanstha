"""Shared GPU precision selection, JSON-closing stopping criteria, and checkpointed generation."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from tqdm.auto import tqdm
from transformers import StoppingCriteria, StoppingCriteriaList

from src.prompts import build_inference_messages, render_chat_prompt
from src.scorer import has_complete_json_object


def select_precision(
    force_fp16: bool = False,
    prefer_bf16: bool = True,
) -> dict[str, Any]:
    """Select CUDA precision safely: bf16 ONLY on Ampere+ (cc major >= 8), else fp16.

    Avoids torch.cuda.is_bf16_supported(), which returns True on Tesla T4 (cc 7.5)
    due to slow software emulation.
    """
    if not torch.cuda.is_available():
        return {
            "device": "cpu",
            "torch_dtype": torch.float32,
            "precision": "fp32",
            "torch_dtype_str": str(torch.float32),
            "gpu_type": "CPU",
            "device_capability": None,
        }

    major, minor = torch.cuda.get_device_capability(0)
    gpu_name = torch.cuda.get_device_name(0)
    use_bf16 = bool(prefer_bf16 and not force_fp16 and major >= 8)
    torch_dtype = torch.bfloat16 if use_bf16 else torch.float16
    precision = "bf16" if use_bf16 else "fp16"

    return {
        "device": "cuda",
        "torch_dtype": torch_dtype,
        "precision": precision,
        "torch_dtype_str": str(torch_dtype),
        "gpu_type": gpu_name,
        "device_capability": [int(major), int(minor)],
    }


def to_single_line(raw_output: str) -> str:
    """Collapse internal newlines to spaces so JSONL remains strictly one line per row."""
    return " ".join(raw_output.replace("\r", "\n").splitlines()).strip()


class JsonClosingStoppingCriteria(StoppingCriteria):
    """Per-row stopping criteria that stops each sequence on EOS (<|im_end|>) or JSON close."""

    def __init__(
        self,
        tokenizer: Any,
        prompt_len: int,
        batch_size: int,
        eos_token_ids: int | list[int] | None = None,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.done_mask: list[bool] = [False] * batch_size
        raw_eos = eos_token_ids if eos_token_ids is not None else tokenizer.eos_token_id
        if raw_eos is None:
            self.eos_token_id_set: set[int] = set()
        elif isinstance(raw_eos, int):
            self.eos_token_id_set = {int(raw_eos)}
        else:
            self.eos_token_id_set = {int(x) for x in raw_eos}

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: tuple[torch.Tensor] | None,
        **kwargs: Any,
    ) -> torch.BoolTensor:
        for i in range(input_ids.shape[0]):
            if self.done_mask[i]:
                continue
            gen_ids = input_ids[i, self.prompt_len :]
            if gen_ids.numel() == 0:
                continue
            if self.eos_token_id_set and int(gen_ids[-1].item()) in self.eos_token_id_set:
                self.done_mask[i] = True
                continue
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            if has_complete_json_object(text):
                self.done_mask[i] = True

        return torch.tensor(self.done_mask, device=input_ids.device, dtype=torch.bool)


def _load_checkpoint(
    ckpt_path: Path,
    meta_path: Path,
    expected_meta: dict[str, Any],
) -> dict[int, str]:
    if not ckpt_path.exists() or not meta_path.exists():
        return {}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta != expected_meta:
        print(
            f"[checkpoint] Metadata mismatch ({meta} vs {expected_meta}); starting fresh.",
            flush=True,
        )
        return {}
    loaded: dict[int, str] = {}
    for line in ckpt_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        loaded[int(rec["idx"])] = str(rec["pred"])
    return loaded


@torch.inference_mode()
def generate_predictions_with_checkpoint(
    model: Any,
    tokenizer: Any,
    sentences: list[str],
    few_shot: bool,
    batch_size: int,
    max_new_tokens: int,
    device: str,
    desc: str = "Generating",
    checkpoint_path: Path | None = None,
    checkpoint_meta: dict[str, Any] | None = None,
    checkpoint_every_batches: int = 4,
    resume: bool = False,
) -> tuple[list[str], float, float]:
    """Run batched greedy generation with tqdm, JSON-closing early stop, and optional checkpointing."""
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

    total_rows = len(prompts)
    preds_by_idx: dict[int, str] = {}
    meta_path = checkpoint_path.with_suffix(".meta.json") if checkpoint_path else None

    if resume and checkpoint_path is not None and meta_path is not None and checkpoint_meta is not None:
        preds_by_idx = _load_checkpoint(checkpoint_path, meta_path, checkpoint_meta)
        if preds_by_idx:
            print(
                f"[resume] Loaded {len(preds_by_idx)}/{total_rows} completed rows from {checkpoint_path}",
                flush=True,
            )

    if checkpoint_path is not None and meta_path is not None and checkpoint_meta is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if not preds_by_idx:
            meta_path.write_text(json.dumps(checkpoint_meta, ensure_ascii=False, indent=2), encoding="utf-8")
            checkpoint_path.write_text("", encoding="utf-8")

    pending_indices = [i for i in range(total_rows) if i not in preds_by_idx]
    batch_starts = list(range(0, len(pending_indices), batch_size))

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    pbar = tqdm(
        enumerate(batch_starts, start=1),
        total=len(batch_starts),
        desc=desc,
        file=sys.stdout,
        mininterval=1.0,
    )
    buffer_records: list[tuple[int, str]] = []

    for batch_num, start in pbar:
        batch_idxs = pending_indices[start : start + batch_size]
        batch_prompts = [prompts[i] for i in batch_idxs]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        input_len = enc["input_ids"].shape[1]

        gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        eos_id_arg = gen_eos if gen_eos is not None else tokenizer.eos_token_id
        stopping_criteria = StoppingCriteriaList(
            [
                JsonClosingStoppingCriteria(
                    tokenizer,
                    prompt_len=input_len,
                    batch_size=len(batch_idxs),
                    eos_token_ids=eos_id_arg,
                )
            ]
        )

        gen_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            stopping_criteria=stopping_criteria,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_id_arg,
        )
        new_tokens = gen_ids[:, input_len:]
        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

        for row_idx, txt in zip(batch_idxs, decoded):
            clean_pred = to_single_line(txt)
            preds_by_idx[row_idx] = clean_pred
            buffer_records.append((row_idx, clean_pred))

        if checkpoint_path is not None and (
            batch_num % checkpoint_every_batches == 0 or batch_num == len(batch_starts)
        ):
            with checkpoint_path.open("a", encoding="utf-8") as cf:
                for r_idx, r_pred in buffer_records:
                    cf.write(json.dumps({"idx": r_idx, "pred": r_pred}, ensure_ascii=False) + "\n")
                cf.flush()
            buffer_records.clear()
            print(
                f"[{desc}] checkpointed {len(preds_by_idx)}/{total_rows} rows",
                flush=True,
            )

    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    sys.stdout.flush()

    ordered_preds = [preds_by_idx[i] for i in range(total_rows)]
    return ordered_preds, elapsed, avg_prompt_toks
