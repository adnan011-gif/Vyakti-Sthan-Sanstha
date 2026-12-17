"""Compare baseline, filtered runs (seed variance), and unfiltered ablation on test & training logs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.data_utils import build_test_rows, load_naamapadam_hi
from src.scorer import bootstrap_ci, load_jsonl, paired_bootstrap_test, score_predictions

DEFAULT_RUNS = ("main_filtered_s42", "ablation_unfiltered_s42", "main_filtered_s43")


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _summarize_run(
    run_name: str,
    test_gold: list[list[dict[str, str]]],
    baseline_preds: list[str] | None,
    n_bootstrap: int,
) -> dict[str, Any] | None:
    preds_path = config.RESULTS_DIR / f"{run_name}_predictions.jsonl"
    if not preds_path.exists():
        alt = ROOT_DIR / "predictions.jsonl"
        if run_name == "main_filtered_s42" and alt.exists():
            preds_path = alt
        else:
            return None

    preds = load_jsonl(preds_path)
    if len(preds) != len(test_gold):
        raise ValueError(f"{preds_path} has {len(preds)} lines, expected {len(test_gold)}")

    sc = score_predictions(test_gold, preds)
    sc.pop("_per_row_counts", None)
    ci = bootstrap_ci(test_gold, preds, n_bootstrap=n_bootstrap, seed=config.SEED)
    paired_vs_base = (
        paired_bootstrap_test(test_gold, baseline_preds, preds, n_bootstrap=n_bootstrap, seed=config.SEED)
        if baseline_preds is not None
        else None
    )

    eval_meta = _load_optional_json(config.RESULTS_DIR / f"eval_{run_name}.json") or {}
    bench_meta = _load_optional_json(config.RESULTS_DIR / f"{run_name}_benchmark.json") or {}
    cfg_meta = _load_optional_json(config.RESULTS_DIR / f"train_config_{run_name}.json") or {}

    return {
        "run_name": run_name,
        "predictions_file": str(preds_path),
        "preds": preds,
        "score": sc,
        "bootstrap_ci": ci,
        "paired_vs_baseline": paired_vs_base,
        "eval_subset_sha256": cfg_meta.get("dataset", {}).get("eval_subset_sha256"),
        "seed": cfg_meta.get("seed"),
        "hf_train_split": cfg_meta.get("dataset", {}).get("hf_train_split"),
        "train_gpu_hours": bench_meta.get("total_gpu_time_hours"),
        "train_tokens_per_sec": bench_meta.get("tokens_per_second"),
        "peak_gpu_memory_mb": bench_meta.get("peak_gpu_memory_mb"),
        "best_eval_loss": bench_meta.get("best_metric_eval_loss"),
        "best_model_checkpoint": bench_meta.get("best_model_checkpoint"),
        "inference_time_sec": eval_meta.get("total_inference_time_sec"),
        "avg_tokens_per_hindi_test_sentence": eval_meta.get("avg_tokens_per_hindi_test_sentence"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare baseline and fine-tuned runs.")
    parser.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=config.RESULTS_DIR / "comparison_summary.json")
    args = parser.parse_args()

    ds = load_naamapadam_hi(verify_tags=False, splits_to_load=("test",))
    test_rows = build_test_rows(ds)
    test_gold = [r["entities"] for r in test_rows]

    base_preds_path = config.RESULTS_DIR / "baseline_predictions.jsonl"
    base_json = _load_optional_json(config.RESULTS_DIR / "baseline.json") or {}
    base_preds = load_jsonl(base_preds_path) if base_preds_path.exists() else None
    base_score = None
    base_ci = None
    if base_preds is not None:
        base_score = score_predictions(test_gold, base_preds)
        base_score.pop("_per_row_counts", None)
        base_ci = bootstrap_ci(test_gold, base_preds, n_bootstrap=args.bootstrap, seed=config.SEED)

    run_results: dict[str, dict[str, Any]] = {}
    for rn in args.runs:
        info = _summarize_run(rn, test_gold, base_preds, args.bootstrap)
        if info is not None:
            run_results[rn] = info

    # Seed variance across filtered runs (e.g., main_filtered_s42 and main_filtered_s43)
    filtered_runs = [
        r for k, r in run_results.items() if k.startswith("main_filtered")
    ]
    seed_variance: dict[str, Any] | None = None
    if len(filtered_runs) >= 2:
        overall_f1s = [r["score"]["overall"]["f1"] for r in filtered_runs]
        per_type_var = {}
        for t in config.ENTITY_TYPES:
            vals = [r["score"]["per_type"][t]["f1"] for r in filtered_runs]
            per_type_var[t] = {
                "mean_f1": round(float(np.mean(vals)), 6),
                "std_f1": round(float(np.std(vals, ddof=1)), 6),
                "min_f1": round(min(vals), 6),
                "max_f1": round(max(vals), 6),
            }
        seed_variance = {
            "runs": [r["run_name"] for r in filtered_runs],
            "overall_mean_f1": round(float(np.mean(overall_f1s)), 6),
            "overall_std_f1": round(float(np.std(overall_f1s, ddof=1)), 6),
            "per_type": per_type_var,
        }

    # Paired bootstrap comparison: filtered (s42) vs unfiltered ablation (s42)
    ablation_comparison: dict[str, Any] | None = None
    if "main_filtered_s42" in run_results and "ablation_unfiltered_s42" in run_results:
        ablation_comparison = paired_bootstrap_test(
            test_gold,
            run_results["ablation_unfiltered_s42"]["preds"],
            run_results["main_filtered_s42"]["preds"],
            n_bootstrap=args.bootstrap,
            seed=config.SEED,
        )

    # Verify identical validation subset hash across all logged runs
    hashes = {
        k: r["eval_subset_sha256"]
        for k, r in run_results.items()
        if r.get("eval_subset_sha256") is not None
    }
    val_hash_consistent = len(set(hashes.values())) <= 1

    # Strip raw prediction lists from serialized JSON
    serializable_runs = {
        k: {kk: vv for kk, vv in v.items() if kk != "preds"}
        for k, v in run_results.items()
    }

    summary = {
        "test_rows": len(test_gold),
        "baseline": {
            "score": base_score,
            "bootstrap_ci": base_ci,
            "inference_time_sec": base_json.get("total_inference_time_sec"),
            "avg_tokens_per_hindi_test_sentence": base_json.get("avg_tokens_per_hindi_test_sentence"),
            "chosen_prompt_mode": base_json.get("chosen_prompt_mode"),
        },
        "runs": serializable_runs,
        "seed_variance_filtered": seed_variance,
        "ablation_filtered_vs_unfiltered": ablation_comparison,
        "eval_subset_hashes": hashes,
        "eval_subset_consistent": val_hash_consistent,
    }

    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {args.out}")
    if base_score:
        print(
            f"[baseline] F1={base_score['overall']['f1']:.4f} "
            f"(invalid={base_score['invalid_json_share']*100:.2f}%)"
        )
    for k, r in serializable_runs.items():
        s = r["score"]
        d = r["paired_vs_baseline"]["observed_delta_f1"] if r["paired_vs_baseline"] else None
        p = r["paired_vs_baseline"]["one_sided_p_value"] if r["paired_vs_baseline"] else None
        print(
            f"[{k}] F1={s['overall']['f1']:.4f} "
            f"(PER={s['per_type']['PER']['f1']:.4f}, ORG={s['per_type']['ORG']['f1']:.4f}, LOC={s['per_type']['LOC']['f1']:.4f}) | "
            f"invalid={s['invalid_json_share']*100:.2f}% | delta_vs_base={d} (p={p})"
        )


if __name__ == "__main__":
    main()
