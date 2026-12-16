"""Step 3: Compare <2B open-weight candidate models on licence, param count, and Hindi tokenizer efficiency."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
from transformers import AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.data_utils import load_naamapadam_hi, normalize_text, tokens_to_sentence

MAX_TOTAL_PARAMS = 2_000_000_000  # Strict rule: fewer than 2B total parameters
EVAL_SAMPLE_SIZE = 500

CANDIDATE_MODELS: tuple[dict[str, str], ...] = (
    {"model_id": "Qwen/Qwen2.5-1.5B-Instruct", "notes": "Qwen2.5 1.5B instruction-tuned"},
    {"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "notes": "Qwen2.5 0.5B instruction-tuned"},
    {"model_id": "Qwen/Qwen3-1.7B", "notes": "Qwen3 1.7B (card 1.7B, safetensors 2.03B)"},
    {"model_id": "Qwen/Qwen3-0.6B", "notes": "Qwen3 0.6B instruction-tuned"},
    {"model_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "notes": "SmolLM2 1.7B instruction-tuned"},
    {"model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "notes": "TinyLlama 1.1B SentencePiece chat"},
    {"model_id": "meta-llama/Llama-3.2-1B-Instruct", "notes": "Llama 3.2 1B (gated)"},
    {"model_id": "google/gemma-3-1b-it", "notes": "Gemma 3 1B IT (gated)"},
)


def _sample_clean_validation_sentences(sample_size: int = EVAL_SAMPLE_SIZE) -> list[list[str]]:
    """Sample clean validation sentences (excluding any test overlap; never touches test labels)."""
    ds = load_naamapadam_hi(verify_tags=False)
    test_exact = {tuple(t) for t in ds["test"]["tokens"]}
    test_norm = {normalize_text(t) for t in ds["test"]["tokens"] if normalize_text(t)}

    clean_val = [
        list(toks)
        for toks in ds["validation"]["tokens"]
        if len(toks) > 0
        and tuple(toks) not in test_exact
        and normalize_text(toks) not in test_norm
    ]
    rng = random.Random(config.SEED)
    if len(clean_val) <= sample_size:
        return clean_val
    return rng.sample(clean_val, sample_size)


def _inspect_candidate(model_id: str, notes: str, sample_tokens: list[list[str]], api: HfApi) -> dict[str, Any]:
    entry: dict[str, Any] = {"model_id": model_id, "notes": notes}
    try:
        info = api.model_info(model_id)
    except GatedRepoError as exc:
        entry["status"] = "gated"
        entry["error"] = f"Gated repository (requires Hub access): {exc}"
        return entry
    except (RepositoryNotFoundError, HfHubHTTPError, OSError) as exc:
        entry["status"] = "unavailable"
        entry["error"] = str(exc)
        return entry

    card_license = getattr(info.card_data, "license", None) if info.card_data else None
    safetensors_total = getattr(info.safetensors, "total", None) if info.safetensors else None
    gated_flag = getattr(info, "gated", False)

    entry["license"] = card_license
    entry["gated_on_hub"] = gated_flag
    entry["safetensors_total_params"] = safetensors_total
    entry["under_2b_params"] = (
        safetensors_total is not None and int(safetensors_total) < MAX_TOTAL_PARAMS
    )

    try:
        tok = AutoTokenizer.from_pretrained(model_id)
    except (GatedRepoError, HfHubHTTPError, OSError) as exc:
        entry["status"] = "gated_or_download_failed"
        entry["error"] = str(exc)
        return entry

    total_sentences = len(sample_tokens)
    total_words = sum(len(t) for t in sample_tokens)
    sentences = [tokens_to_sentence(t) for t in sample_tokens]
    total_chars = sum(len(s) for s in sentences)
    total_utf8_bytes = sum(len(s.encode("utf-8")) for s in sentences)

    total_tok_count = 0
    unk_count = 0
    replacement_char_tok_count = 0
    unk_id = tok.unk_token_id

    for s in sentences:
        ids = tok.encode(s, add_special_tokens=False)
        total_tok_count += len(ids)
        if unk_id is not None:
            unk_count += sum(1 for i in ids if i == unk_id)
        for tid in ids:
            decoded_piece = tok.decode([tid], clean_up_tokenization_spaces=False)
            if "\ufffd" in decoded_piece:
                replacement_char_tok_count += 1

    entry["status"] = "ok"
    entry["vocab_size"] = len(tok)
    entry["has_chat_template"] = bool(getattr(tok, "chat_template", None))
    entry["sample_sentences"] = total_sentences
    entry["avg_tokens_per_sentence"] = round(total_tok_count / total_sentences, 3)
    entry["tokens_per_word_fertility"] = round(total_tok_count / total_words, 4)
    entry["chars_per_token"] = round(total_chars / total_tok_count, 4)
    entry["utf8_bytes_per_token"] = round(total_utf8_bytes / total_tok_count, 4)
    entry["unk_token_share"] = round(unk_count / total_tok_count, 6)
    entry["split_utf8_byte_token_share"] = round(replacement_char_tok_count / total_tok_count, 4)
    return entry


def write_tokenizer_report(results: list[dict[str, Any]], out_path: Path) -> None:
    lines = [
        "# Step 3: `<2B` Model & Hindi Tokenizer Comparison",
        "",
        f"Evaluated on **{EVAL_SAMPLE_SIZE}** clean `validation` Hindi sentences "
        "(test-overlapping validation rows excluded; `test` split untouched).",
        "",
        "| Model ID | Status | Licence | Total Params | < 2B? | Vocab | Avg Toks/Sent | Fertility (Tok/Word) | Chars/Tok | Bytes/Tok | Split-Byte Tok Share |",
        "|---|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        if r["status"] != "ok":
            p_str = f"{r['safetensors_total_params']:,}" if r.get("safetensors_total_params") else "N/A"
            u2b = "Yes" if r.get("under_2b_params") else ("No" if r.get("safetensors_total_params") else "?")
            lines.append(
                f"| `{r['model_id']}` | `{r['status']}` | `{r.get('license')}` | {p_str} | {u2b} | - | - | - | - | - | - |"
            )
        else:
            p_str = f"{r['safetensors_total_params']:,}" if r.get("safetensors_total_params") else "N/A"
            u2b = "Yes" if r.get("under_2b_params") else "No"
            lines.append(
                f"| `{r['model_id']}` | `ok` | `{r.get('license')}` | {p_str} | {u2b} | "
                f"{r['vocab_size']:,} | {r['avg_tokens_per_sentence']:.2f} | "
                f"{r['tokens_per_word_fertility']:.3f} | {r['chars_per_token']:.3f} | "
                f"{r['utf8_bytes_per_token']:.3f} | {r['split_utf8_byte_token_share']*100:.2f}% |"
            )

    gated = [r for r in results if r["status"] != "ok"]
    if gated:
        lines.extend(["", "## Gated / Unavailable Candidates", ""])
        for r in gated:
            lines.append(f"- `{r['model_id']}` (`{r['status']}`): {r.get('error', '').splitlines()[0]}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.DATA_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    sample_tokens = _sample_clean_validation_sentences(EVAL_SAMPLE_SIZE)
    api = HfApi()

    results = [
        _inspect_candidate(c["model_id"], c["notes"], sample_tokens, api)
        for c in CANDIDATE_MODELS
    ]

    payload = {
        "max_total_params": MAX_TOTAL_PARAMS,
        "eval_sample_size": len(sample_tokens),
        "sample_source": "clean validation (excluding test overlaps)",
        "candidates": results,
    }
    json_out = config.RESULTS_DIR / "step3_tokenizer_check.json"
    json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md_out = config.DATA_REPORTS_DIR / "tokenizer_comparison.md"
    write_tokenizer_report(results, md_out)

    print(f"Saved {json_out} and {md_out}")
    for r in results:
        if r["status"] == "ok":
            print(
                f"[ok] {r['model_id']} | params={r['safetensors_total_params']:,} | "
                f"lic={r['license']} | tok/sent={r['avg_tokens_per_sentence']:.2f} | "
                f"tok/word={r['tokens_per_word_fertility']:.3f} | "
                f"bytes/tok={r['utf8_bytes_per_token']:.3f} | "
                f"split_byte={r['split_utf8_byte_token_share']*100:.2f}%"
            )
        else:
            print(f"[{r['status']}] {r['model_id']} | params={r.get('safetensors_total_params')} | lic={r.get('license')}")


if __name__ == "__main__":
    main()
