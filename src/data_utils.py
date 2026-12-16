"""Shared dataset loading, ClassLabel tag mapping, BIO entity extraction, and text normalization."""

from __future__ import annotations

import json
import sys
import unicodedata
import zipfile
from pathlib import Path
from typing import Any, Sequence

from datasets import ClassLabel, Dataset, DatasetDict, Features, Sequence as HFSequence, Value
from huggingface_hub import hf_hub_download

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config

# Exact ClassLabel tag name list from ai4bharat/naamapadam/naamapadam.py (no hard-coded IDs)
NAAMAPADAM_TAG_NAMES: tuple[str, ...] = (
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC",
)

RAW_SPLIT_FILES: dict[str, str] = {
    "train": "hi_train.json",
    "validation": "hi_val.json",
    "test": "hi_test.json",
}


def build_label_feature() -> ClassLabel:
    """Create the ClassLabel feature directly from the naamapadam tag names."""
    return ClassLabel(names=list(NAAMAPADAM_TAG_NAMES))


def get_label_feature(ds: Dataset | DatasetDict) -> ClassLabel:
    """Retrieve the ClassLabel feature from a loaded Dataset or DatasetDict."""
    if isinstance(ds, DatasetDict):
        split = ds["train"] if "train" in ds else next(iter(ds.values()))
    else:
        split = ds
    feat = split.features["ner_tags"].feature
    if not isinstance(feat, ClassLabel):
        raise TypeError(f"Expected ClassLabel for ner_tags feature, got {type(feat)}")
    return feat


def tags_to_names(tag_ids: Sequence[int], label_feature: ClassLabel) -> list[str]:
    """Map integer tag IDs to BIO tag strings strictly through ClassLabel.names."""
    names = label_feature.names
    return [names[int(tid)] for tid in tag_ids]


def load_naamapadam_hi(
    verify_tags: bool = True,
    splits_to_load: tuple[str, ...] = ("train", "validation", "test"),
) -> DatasetDict:
    """Load ai4bharat/naamapadam config 'hi' with ClassLabel mapping and raw-tag assertion.

    Reads data/hi_IndicNER_v1.0.zip directly so loading works across datasets>=4.0
    while preserving the exact naamapadam.py ClassLabel schema. Maps raw string tags
    exclusively through ClassLabel.str2int and verifies round-trip agreement against
    the raw JSON string tags when verify_tags=True.
    """
    zip_path = hf_hub_download(
        repo_id=config.DATASET_NAME,
        filename="data/hi_IndicNER_v1.0.zip",
        repo_type="dataset",
    )
    label_feature = build_label_feature()
    str2int_map = {name: label_feature.str2int(name) for name in label_feature.names}
    features = Features(
        {
            "tokens": HFSequence(Value("string")),
            "ner_tags": HFSequence(label_feature),
        }
    )

    splits: dict[str, Dataset] = {}
    raw_tags_by_split: dict[str, list[list[str]]] = {}

    with zipfile.ZipFile(zip_path) as zf:
        for split_name in splits_to_load:
            json_name = RAW_SPLIT_FILES[split_name]
            tokens_col: list[list[str]] = []
            tag_ids_col: list[list[int]] = []
            raw_tags_col: list[list[str]] = []
            with zf.open(json_name) as f:
                for line in f:
                    row = json.loads(line)
                    raw_ner = row["ner"]
                    if not all(isinstance(t, str) and t in str2int_map for t in raw_ner):
                        raise ValueError(f"Unexpected raw tag in {split_name}: {raw_ner}")
                    tokens_col.append(row["words"])
                    tag_ids_col.append([str2int_map[t] for t in raw_ner])
                    if verify_tags:
                        raw_tags_col.append(raw_ner)

            ds_split = Dataset.from_dict(
                {"tokens": tokens_col, "ner_tags": tag_ids_col},
                features=features,
            )
            splits[split_name] = ds_split
            if verify_tags:
                raw_tags_by_split[split_name] = raw_tags_col

    ds = DatasetDict(splits)

    if verify_tags:
        for split_name, ds_split in ds.items():
            ds_label_feat = get_label_feature(ds_split)
            id_names = ds_label_feat.names
            assert list(id_names) == list(NAAMAPADAM_TAG_NAMES), (
                f"ClassLabel names mismatch in {split_name}: {id_names}"
            )
            for row_idx, (mapped_ids, raw_strs) in enumerate(
                zip(ds_split["ner_tags"], raw_tags_by_split[split_name])
            ):
                decoded = [id_names[tid] for tid in mapped_ids]
                assert decoded == raw_strs, (
                    f"Tag mapping mismatch in {split_name}[{row_idx}]: "
                    f"decoded={decoded} vs raw={raw_strs}"
                )

    return ds


def tokens_to_sentence(tokens: Sequence[str]) -> str:
    """Join tokens into a clean single-space-delimited sentence string."""
    return " ".join(tok.strip() for tok in tokens if tok.strip())


def extract_entity_spans(
    tokens: Sequence[str],
    tag_names: Sequence[str],
) -> tuple[list[dict[str, Any]], int]:
    """Extract ordered entity spans from BIO tags using one canonical orphan-I convention.

    Orphan I-<TYPE> convention: any I-<TYPE> tag that is not immediately preceded by
    B-<TYPE> or I-<TYPE> (i.e., at sentence start, after 'O', or after a different
    entity type) is treated as an entity start (equivalent to B-<TYPE>).

    Returns:
        (spans, orphan_i_count) where each span dict has:
        - text: joined entity surface string
        - type: entity type ('PER', 'ORG', or 'LOC')
        - tokens: list of surface tokens in the span
        - start: inclusive token index
        - end: exclusive token index
    """
    if len(tokens) != len(tag_names):
        raise ValueError(f"Length mismatch: {len(tokens)} tokens vs {len(tag_names)} tags")

    spans: list[dict[str, Any]] = []
    cur_tokens: list[str] = []
    cur_type: str | None = None
    cur_start: int = 0
    orphan_i_count = 0

    def _flush(end_idx: int) -> None:
        nonlocal cur_tokens, cur_type
        if cur_tokens and cur_type is not None:
            text = tokens_to_sentence(cur_tokens)
            if text:
                spans.append(
                    {
                        "text": text,
                        "type": cur_type,
                        "tokens": list(cur_tokens),
                        "start": cur_start,
                        "end": end_idx,
                    }
                )
        cur_tokens = []
        cur_type = None

    for idx, (tok, tag) in enumerate(zip(tokens, tag_names)):
        if tag == "O":
            _flush(idx)
        elif tag.startswith("B-"):
            _flush(idx)
            cur_type = tag[2:]
            cur_tokens = [tok]
            cur_start = idx
        elif tag.startswith("I-"):
            etype = tag[2:]
            if cur_type == etype:
                cur_tokens.append(tok)
            else:
                orphan_i_count += 1
                _flush(idx)
                cur_type = etype
                cur_tokens = [tok]
                cur_start = idx
        else:
            raise ValueError(f"Unknown BIO tag: {tag!r}")

    _flush(len(tokens))
    return spans, orphan_i_count


def bio_to_entities(
    tokens: Sequence[str],
    tag_names: Sequence[str],
) -> tuple[list[dict[str, str]], int]:
    """Extract JSON-format entities [{'text': ..., 'type': ...}] and orphan-I count."""
    spans, orphan_i_count = extract_entity_spans(tokens, tag_names)
    entities = [{"text": sp["text"], "type": sp["type"]} for sp in spans]
    return entities, orphan_i_count


def entities_to_json(entities: Sequence[dict[str, str]]) -> str:
    """Serialize entity list to the canonical JSON output format."""
    return json.dumps({"entities": list(entities)}, ensure_ascii=False)


def normalize_text(tokens: Sequence[str]) -> str:
    """Normalize a token sequence via NFC, punctuation stripping, and whitespace collapsing.

    Unicode punctuation characters (category 'P*') are replaced with spaces before
    collapsing whitespace so adjacent words separated only by punctuation do not fuse.
    """
    nfc = unicodedata.normalize("NFC", " ".join(tokens))
    no_punct = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in nfc)
    return " ".join(no_punct.split())


def build_clean_validation_rows(
    ds: DatasetDict,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Clean validation split: remove test overlaps (exact or normalised), then dedupe exact duplicates."""
    label_feature = get_label_feature(ds)
    test_exact = {tuple(t) for t in ds["test"]["tokens"]}
    test_norm = {normalize_text(t) for t in ds["test"]["tokens"] if normalize_text(t)}

    raw_count = len(ds["validation"])
    removed_test_overlap = 0
    removed_exact_dup = 0
    seen_exact: set[tuple[str, ...]] = set()
    clean_rows: list[dict[str, Any]] = []

    for tokens, tag_ids in zip(ds["validation"]["tokens"], ds["validation"]["ner_tags"]):
        ex_key = tuple(tokens)
        nm_key = normalize_text(tokens)
        if ex_key in test_exact or (nm_key != "" and nm_key in test_norm):
            removed_test_overlap += 1
            continue
        if ex_key in seen_exact:
            removed_exact_dup += 1
            continue
        seen_exact.add(ex_key)

        tag_names = tags_to_names(tag_ids, label_feature)
        entities, _ = bio_to_entities(tokens, tag_names)
        clean_rows.append(
            {
                "tokens": list(tokens),
                "tag_names": tag_names,
                "sentence": tokens_to_sentence(tokens),
                "entities": entities,
                "target_json": entities_to_json(entities),
            }
        )

    stats = {
        "raw_validation_rows": raw_count,
        "removed_test_overlap": removed_test_overlap,
        "removed_exact_duplicates": removed_exact_dup,
        "clean_validation_rows": len(clean_rows),
    }
    return clean_rows, stats


def build_test_rows(ds: DatasetDict) -> list[dict[str, Any]]:
    """Build gold test rows preserving all 867 rows in exact original order."""
    label_feature = get_label_feature(ds)
    rows: list[dict[str, Any]] = []
    for idx, (tokens, tag_ids) in enumerate(zip(ds["test"]["tokens"], ds["test"]["ner_tags"])):
        tag_names = tags_to_names(tag_ids, label_feature)
        entities, _ = bio_to_entities(tokens, tag_names)
        rows.append(
            {
                "test_idx": idx,
                "tokens": list(tokens),
                "tag_names": tag_names,
                "sentence": tokens_to_sentence(tokens),
                "entities": entities,
                "target_json": entities_to_json(entities),
            }
        )
    assert len(rows) == 867, f"Expected 867 test rows, got {len(rows)}"
    return rows
