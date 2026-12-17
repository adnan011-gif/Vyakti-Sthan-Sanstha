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
- `main_filtered_s43/final_adapter`: Secondary-seed adapter (`SEED=43`) for seed-variance reporting.
- `ablation_unfiltered_s42/final_adapter`: Ablation adapter trained on `20,000` hygiene-only (unfiltered) examples (`SEED=42`).

Each subfolder also stores its checkpoint history (`checkpoint-*`) and `results/` logs (`train_config_<run>.json`, `train_log_<run>.json`, `<run>_benchmark.json`).

## Training Configuration

- **Method**: Plain `fp16` LoRA with gradient checkpointing (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, target modules `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`, `18,464,768` trainable params = `1.182%` of total).
- **Objective**: Supervised fine-tuning with completion-only loss (prompt tokens masked with `-100`).
- **Schedule**: `1` epoch on `20,000` rows, effective batch size `16` (`4 x 4`), cosine LR `2e-4`, `warmup_ratio=0.05`, `max_seq_len=768`, best checkpoint selected on a fixed `1,500`-row clean validation subset (`eval_steps=250`, `save_steps=250`).
- **Hardware**: Single Tesla T4 (`16 GB`, `fp16`).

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
