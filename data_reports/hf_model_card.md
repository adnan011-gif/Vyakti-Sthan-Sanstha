---
base_model: Qwen/Qwen2.5-1.5B-Instruct
datasets:
- maiadnanhoon/vyakti-sthan-sanstha-data
language:
- hi
license: apache-2.0
library_name: peft
pipeline_tag: text-generation
tags:
- ner
- hindi
- lora
- naamapadam
- json-extraction
---

# Vyakti-Sthan-Sanstha LoRA (`maiadnanhoon/vyakti-sthan-sanstha-lora`)

LoRA adapters fine-tuned from [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (`1.54B` total parameters) to extract named entities (`PER`, `ORG`, `LOC`) from Hindi sentences as strict JSON (`{"entities": [{"text": "...", "type": "PER|ORG|LOC"}]}`).

## Repository Layout (Per-Run Subfolders)

- `main_filtered_s42/final_adapter`: Primary adapter trained on `20,000` noise-filtered Hindi NER examples (`SEED=42`).
- `ablation_unfiltered_s42/final_adapter`: Ablation adapter trained on `20,000` hygiene-only (unfiltered) examples (`SEED=42`).

Each subfolder also stores its checkpoint history (`checkpoint-*`) and `results/` logs (`train_config_<run>.json`, `train_log_<run>.json`, `<run>_benchmark.json`).

## Training Configuration

- **Method**: Plain `fp16` LoRA with gradient checkpointing (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, target modules `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`, `18,464,768` trainable params = `1.182%` of total).
- **Objective**: Supervised fine-tuning with completion-only loss (prompt tokens masked with `-100`).
- **Schedule**: `1` epoch on `20,000` rows, effective batch size `16` (`4 x 4`), cosine LR `2e-4`, `warmup_ratio=0.05`, `max_seq_len=768`, best checkpoint selected on a fixed `1,500`-row clean validation subset (`eval_steps=250`, `save_steps=250`).
- **Hardware**: Single Tesla T4 (`16 GB`, `fp16`).

## Evaluation Results (`ai4bharat/naamapadam` `hi` test split, `867` rows, `avg_tokens_per_hindi_test_sentence = 102.36`)

| Model / Run | Overall P | Overall R | Overall F1 (95% CI) | PER F1 | ORG F1 | LOC F1 | Invalid JSON | Inf. Time (s) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Base (`Qwen2.5-1.5B-Instruct`, 3-shot, strict) | 0.3913 | 0.3826 | 0.3869 ([0.3592, 0.4145]) | 0.4271 | 0.3169 | 0.4045 | 14.76% | 724.8 |
| Base (lenient drop-invalid-types) | 0.3859 | 0.4386 | 0.4106 ([0.3846, 0.4359]) | 0.4447 | 0.3456 | 0.4331 | 3.92% | 724.8 |
| Base (valid-JSON rows only, n=739) | 0.3913 | 0.4900 | 0.4351 ([0.4089, 0.4612]) | 0.4853 | 0.3560 | 0.4496 | 0.00% | 724.8 |
| `main_filtered_s42` (filtered 20k, zero-shot) | 0.6492 | 0.6993 | **0.6733** ([0.6463, 0.6990]) | 0.7029 | 0.5911 | 0.7081 | 1.04% | 674.6 |
| `ablation_unfiltered_s42` (hygiene-only 20k, zero-shot) | 0.6325 | 0.6915 | 0.6607 ([0.6342, 0.6872]) | 0.6830 | 0.5717 | 0.7102 | 0.92% | 669.7 |

- Paired bootstrap (`main_filtered_s42` vs. strict baseline, 1,000 resamples): `ΔF1 = +0.2864` (`[+0.2576, +0.3146]`, `p < 0.001 (0 of 1,000 resamples)`), and `~+0.24` (`+0.2382`) F1 over the best supplementary baseline (`0.4351`).
- Paired bootstrap (`main_filtered_s42` vs. `ablation_unfiltered_s42`, 1,000 resamples): `ΔF1 = +0.0126` overall (`[-0.0025, +0.0274]`, `p = 0.0540`); per-type deltas: `PER +0.0199 [-0.0026, +0.0437]`, `ORG +0.0194 [-0.0115, +0.0537]`, `LOC -0.0021 [-0.0241, +0.0186]`. Since the interval includes zero, the gain over hygiene-only filtering is within single-seed noise and not established.
- Note: Seed-to-seed variance was not measured; variance is quantified via 1,000-resample bootstrap 95% CIs.
- Decoding note: Greedy (`do_sample=False`, `max_new_tokens=256`, `batch_size=16`, `fp16` on Tesla T4) with early stop on complete JSON close `}` or `<|im_end|>`. Although the zero-shot prompt (`220.83` tokens) is `~2.5x` shorter than the 3-shot baseline (`558.83`), wall-clock speed-up is only `~7%` (`724.8s` -> `674.6s`) because JSON token generation dominates inference time.

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen2.5-1.5B-Instruct"
adapter_repo = "maiadnanhoon/vyakti-sthan-sanstha-lora"
subfolder = "main_filtered_s42/final_adapter"

tokenizer = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float16).to("cuda")
model = PeftModel.from_pretrained(model, adapter_repo, subfolder=subfolder)
model.eval()
```

For full evaluation & reproducibility instructions, see the GitHub repository (`src/evaluate.py`).
