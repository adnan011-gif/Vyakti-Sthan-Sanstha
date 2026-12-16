"""Step 4 verification: check JSON schema, entity alignment, test order, and zero test/val leakage."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.data_utils import build_test_rows, load_naamapadam_hi, normalize_text, tokens_to_sentence
from src.scorer import parse_prediction

PROCESSED_DIR = config.DATA_DIR / "processed"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing processed file: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def run_format_and_leakage_checks() -> dict[str, Any]:
    train_filt = _load_jsonl(PROCESSED_DIR / "train_filtered.jsonl")
    train_abl = _load_jsonl(PROCESSED_DIR / "train_ablation_unfiltered.jsonl")
    val_rows = _load_jsonl(PROCESSED_DIR / "validation.jsonl")
    test_rows = _load_jsonl(PROCESSED_DIR / "test.jsonl")

    # 1. Verify test split count and exact original order
    assert len(test_rows) == 867, f"Test must have 867 rows, got {len(test_rows)}"
    raw_ds = load_naamapadam_hi(verify_tags=False)
    expected_test = build_test_rows(raw_ds)
    for idx, (got, exp) in enumerate(zip(test_rows, expected_test)):
        assert got.get("test_idx") == idx, f"Test order mismatch at {idx}"
        assert got["tokens"] == exp["tokens"], f"Test tokens mismatch at {idx}"
        assert got["target_json"] == exp["target_json"], f"Test target_json mismatch at {idx}"

    # 2. Equal subset size check
    assert len(train_filt) == len(train_abl), (
        f"Filtered ({len(train_filt)}) and ablation ({len(train_abl)}) sizes differ"
    )

    # 3. Validate JSON schema, entity substring match, and internal exact deduplication
    split_map = {
        "train_filtered": train_filt,
        "train_ablation_unfiltered": train_abl,
        "validation": val_rows,
        "test": test_rows,
    }
    schema_stats: dict[str, dict[str, int]] = {}
    for name, rows in split_map.items():
        invalid_json = 0
        substring_misses = 0
        seen_exact: set[tuple[str, ...]] = set()
        seen_norm: set[str] = set()
        exact_dups = 0
        norm_dups = 0
        for r in rows:
            ok, ents, _ = parse_prediction(r["target_json"])
            if not ok:
                invalid_json += 1
            sent = tokens_to_sentence(r["tokens"])
            assert sent == r["sentence"], f"Sentence mismatch in {name}: {sent!r} vs {r['sentence']!r}"
            for e in ents:
                if e["text"] not in sent:
                    substring_misses += 1
            key = tuple(r["tokens"])
            if key in seen_exact:
                exact_dups += 1
            seen_exact.add(key)
            nm = normalize_text(r["tokens"])
            if nm:
                if nm in seen_norm:
                    norm_dups += 1
                seen_norm.add(nm)

        assert invalid_json == 0, f"{name} has {invalid_json} invalid JSON targets"
        assert substring_misses == 0, f"{name} has {substring_misses} entities not found in sentence"
        if name != "test":
            assert exact_dups == 0, f"{name} has {exact_dups} internal exact duplicates"
        if name.startswith("train_"):
            assert norm_dups == 0, f"{name} has {norm_dups} internal normalised-text duplicates"

        schema_stats[name] = {
            "rows": len(rows),
            "invalid_json": invalid_json,
            "substring_misses": substring_misses,
            "internal_exact_dups": exact_dups,
            "internal_norm_dups": norm_dups,
        }

    # 4. Programmatic zero-leakage check (exact tokens AND normalised text)
    test_exact = {tuple(r["tokens"]) for r in test_rows}
    test_norm = {normalize_text(r["tokens"]) for r in test_rows if normalize_text(r["tokens"])}
    val_exact = {tuple(r["tokens"]) for r in val_rows}
    val_norm = {normalize_text(r["tokens"]) for r in val_rows if normalize_text(r["tokens"])}

    leakage: dict[str, dict[str, int]] = {}
    for name, rows in (
        ("train_filtered", train_filt),
        ("train_ablation_unfiltered", train_abl),
        ("validation", val_rows),
    ):
        t_ex = sum(1 for r in rows if tuple(r["tokens"]) in test_exact)
        t_nm = sum(1 for r in rows if normalize_text(r["tokens"]) in test_norm)
        assert t_ex == 0 and t_nm == 0, f"Test leakage detected in {name}: exact={t_ex}, norm={t_nm}"
        leakage[name] = {"test_exact_matches": t_ex, "test_norm_matches": t_nm}

        if name != "validation":
            v_ex = sum(1 for r in rows if tuple(r["tokens"]) in val_exact)
            v_nm = sum(1 for r in rows if normalize_text(r["tokens"]) in val_norm)
            assert v_ex == 0 and v_nm == 0, f"Val leakage detected in {name}: exact={v_ex}, norm={v_nm}"
            leakage[name]["val_exact_matches"] = v_ex
            leakage[name]["val_norm_matches"] = v_nm

    return {
        "status": "PASS",
        "schema_checks": schema_stats,
        "leakage_checks": leakage,
    }


def main() -> None:
    report = run_format_and_leakage_checks()
    out_path = config.RESULTS_DIR / "step4_format_check.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
