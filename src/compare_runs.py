"""Compare baseline, fine-tuned filtered run, and unfiltered ablation via paired bootstrap."""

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
from src.scorer import (
    _extract_row_matrix,
    _f1_from_sums,
    bootstrap_ci,
    load_jsonl,
    paired_bootstrap_test,
    score_predictions,
)

DEFAULT_RUNS = ("main_filtered_s42", "ablation_unfiltered_s42")


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _paired_bootstrap_full(
    gold_rows: list[list[dict[str, str]]],
    pred_a: list[str],
    pred_b: list[str],
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Paired bootstrap of F1 differences (overall and per-type) with 95% CIs."""
    overall = paired_bootstrap_test(
        gold_rows, pred_a, pred_b, n_bootstrap=n_bootstrap, seed=seed
    )
    mat_a = _extract_row_matrix(gold_rows, pred_a)  # (N, 3, 3)
    mat_b = _extract_row_matrix(gold_rows, pred_b)  # (N, 3, 3)
    n = len(gold_rows)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))

    per_type: dict[str, Any] = {}
    for j, etype in enumerate(config.ENTITY_TYPES):
        obs_a = float(_f1_from_sums(mat_a[:, j, 0].sum(), mat_a[:, j, 1].sum(), mat_a[:, j, 2].sum()))
        obs_b = float(_f1_from_sums(mat_b[:, j, 0].sum(), mat_b[:, j, 1].sum(), mat_b[:, j, 2].sum()))
        sa = mat_a[:, j, :][idx].sum(axis=1)
        sb = mat_b[:, j, :][idx].sum(axis=1)
        f1_a = _f1_from_sums(sa[:, 0], sa[:, 1], sa[:, 2])
        f1_b = _f1_from_sums(sb[:, 0], sb[:, 1], sb[:, 2])
        deltas = f1_b - f1_a
        per_type[etype] = {
            "a_f1": round(obs_a, 6),
            "b_f1": round(obs_b, 6),
            "observed_delta_f1": round(obs_b - obs_a, 6),
            "delta_ci95_low": round(float(np.percentile(deltas, 2.5)), 6),
            "delta_ci95_high": round(float(np.percentile(deltas, 97.5)), 6),
            "one_sided_p_value": round(float(np.mean(deltas <= 0.0)), 6),
        }

    return {"overall": overall, "per_type": per_type}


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
        _paired_bootstrap_full(test_gold, baseline_preds, preds, n_bootstrap=n_bootstrap, seed=config.SEED)
        if baseline_preds is not None
        else None
    )

    eval_meta = (
        _load_optional_json(config.RESULTS_DIR / f"{run_name}_test_metrics.json")
        or _load_optional_json(config.RESULTS_DIR / f"eval_{run_name}.json")
        or {}
    )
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


def _fmt_p(p_val: float, n_boot: int) -> str:
    if p_val == 0.0:
        return f"p < 0.001 (0 of {n_boot:,} resamples)"
    return f"p = {p_val:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare baseline and fine-tuned runs via paired bootstrap.")
    parser.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--out", type=Path, default=config.RESULTS_DIR / "comparisons.json")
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
        base_ci = bootstrap_ci(test_gold, base_preds, n_bootstrap=args.bootstrap, seed=args.seed)

    run_results: dict[str, dict[str, Any]] = {}
    for rn in args.runs:
        info = _summarize_run(rn, test_gold, base_preds, args.bootstrap)
        if info is not None:
            run_results[rn] = info

    ablation_comparison: dict[str, Any] | None = None
    if "main_filtered_s42" in run_results and "ablation_unfiltered_s42" in run_results:
        ablation_comparison = _paired_bootstrap_full(
            test_gold,
            run_results["ablation_unfiltered_s42"]["preds"],
            run_results["main_filtered_s42"]["preds"],
            n_bootstrap=args.bootstrap,
            seed=args.seed,
        )

    hashes = {
        k: r["eval_subset_sha256"]
        for k, r in run_results.items()
        if r.get("eval_subset_sha256") is not None
    }
    val_hash_consistent = len(set(hashes.values())) <= 1

    serializable_runs = {
        k: {kk: vv for kk, vv in v.items() if kk != "preds"}
        for k, v in run_results.items()
    }

    ablation_conclusion: str | None = None
    if ablation_comparison:
        ab_ov = ablation_comparison["overall"]
        includes_zero = ab_ov["delta_ci95_low"] <= 0.0 <= ab_ov["delta_ci95_high"]
        if includes_zero:
            ablation_conclusion = (
                f"Observed delta F1 = {ab_ov['observed_delta_f1']:+.4f} "
                f"(95% paired bootstrap CI [{ab_ov['delta_ci95_low']:+.4f}, {ab_ov['delta_ci95_high']:+.4f}], "
                f"{_fmt_p(ab_ov['one_sided_p_value'], args.bootstrap)}); since the interval includes zero, "
                "the improvement from noise filtering is within single-seed noise and not established."
            )
        else:
            ablation_conclusion = (
                f"Observed delta F1 = {ab_ov['observed_delta_f1']:+.4f} "
                f"(95% paired bootstrap CI [{ab_ov['delta_ci95_low']:+.4f}, {ab_ov['delta_ci95_high']:+.4f}], "
                f"{_fmt_p(ab_ov['one_sided_p_value'], args.bootstrap)}); the interval excludes zero."
            )

    summary = {
        "test_rows": len(test_gold),
        "bootstrap_resamples": args.bootstrap,
        "bootstrap_seed": args.seed,
        "seed_to_seed_variance_measured": False,
        "variance_note": (
            "Seed-to-seed variance was not measured due to the 19 Dec 2026 submission deadline; "
            "variance is quantified via 1,000-replicate paired and single-run bootstrap 95% CIs."
        ),
        "baseline": {
            "score": base_score,
            "bootstrap_ci": base_ci,
            "inference_time_sec": base_json.get("total_inference_time_sec"),
            "avg_tokens_per_hindi_test_sentence": base_json.get("avg_tokens_per_hindi_test_sentence"),
            "chosen_prompt_mode": base_json.get("chosen_prompt_mode"),
        },
        "runs": serializable_runs,
        "ablation_filtered_vs_unfiltered": ablation_comparison,
        "ablation_conclusion": ablation_conclusion,
        "eval_subset_hashes": hashes,
        "eval_subset_consistent": val_hash_consistent,
    }

    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {args.out}")
    if base_score:
        print(
            f"[baseline] F1={base_score['overall']['f1']:.4f} "
            f"(CI95=[{base_ci['overall_f1']['ci95_low']:.4f}, {base_ci['overall_f1']['ci95_high']:.4f}], "
            f"invalid={base_score['invalid_json_share']*100:.2f}%)"
        )
    for k, r in serializable_runs.items():
        s = r["score"]
        ov = r["paired_vs_baseline"]["overall"] if r["paired_vs_baseline"] else None
        delta_str = (
            f"delta={ov['observed_delta_f1']:+.4f} [{ov['delta_ci95_low']:+.4f}, {ov['delta_ci95_high']:+.4f}] {_fmt_p(ov['one_sided_p_value'], args.bootstrap)}"
            if ov
            else "delta=N/A"
        )
        print(
            f"[{k}] F1={s['overall']['f1']:.4f} "
            f"(PER={s['per_type']['PER']['f1']:.4f}, ORG={s['per_type']['ORG']['f1']:.4f}, LOC={s['per_type']['LOC']['f1']:.4f}) | "
            f"invalid={s['invalid_json_share']*100:.2f}% | {delta_str}"
        )
    if ablation_comparison:
        print(f"[ablation filtered vs unfiltered] {ablation_conclusion}")


if __name__ == "__main__":
    main()
