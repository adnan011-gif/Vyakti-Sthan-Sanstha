"""Step 4/5: Upload processed dataset splits and dataset card to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, Features, Sequence, Value
from huggingface_hub import HfApi

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.format_check import run_format_and_leakage_checks

DEFAULT_HF_REPO = f"maiadnanhoon/{config.HF_DATASET_REPO_NAME}"
PROCESSED_DIR = config.DATA_DIR / "processed"
CARD_PATH = config.DATA_REPORTS_DIR / "hf_dataset_card.md"


def _load_split_as_dataset(jsonl_path: Path) -> Dataset:
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    cols: dict[str, list[Any]] = {
        "sentence": [r["sentence"] for r in rows],
        "target_json": [r["target_json"] for r in rows],
        "entities": [r["entities"] for r in rows],
        "tokens": [r["tokens"] for r in rows],
        "ner_tags": [r["tag_names"] for r in rows],
    }
    features = Features(
        {
            "sentence": Value("string"),
            "target_json": Value("string"),
            "entities": [
                {
                    "text": Value("string"),
                    "type": Value("string"),
                }
            ],
            "tokens": Sequence(Value("string")),
            "ner_tags": Sequence(Value("string")),
        }
    )
    return Dataset.from_dict(cols, features=features)


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload processed dataset to Hugging Face Hub.")
    parser.add_argument("--repo-id", type=str, default=DEFAULT_HF_REPO)
    parser.add_argument("--dry-run", action="store_true", help="Verify splits and card locally without uploading")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    if not CARD_PATH.exists():
        raise FileNotFoundError(f"Dataset card not found: {CARD_PATH}")

    # Always enforce zero-leakage and schema integrity before upload
    check = run_format_and_leakage_checks()
    assert check["status"] == "PASS"

    ds_dict = DatasetDict(
        {
            "train": _load_split_as_dataset(PROCESSED_DIR / "train_filtered.jsonl"),
            "ablation_unfiltered": _load_split_as_dataset(PROCESSED_DIR / "train_ablation_unfiltered.jsonl"),
            "validation": _load_split_as_dataset(PROCESSED_DIR / "validation.jsonl"),
        }
    )
    print(ds_dict)

    if args.dry_run:
        print(f"[dry-run] Verified DatasetDict and card ({CARD_PATH}) for repo '{args.repo_id}'. Not uploaded.")
        return

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=args.private, exist_ok=True)
    ds_dict.push_to_hub(
        args.repo_id,
        private=args.private,
        commit_message="Upload filtered train, unfiltered ablation train, and clean validation splits",
    )
    api.upload_file(
        path_or_fileobj=str(CARD_PATH),
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message="Upload dataset card documenting hygiene and noise-filtering pipeline",
    )
    print(f"Successfully uploaded dataset and README.md to https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
