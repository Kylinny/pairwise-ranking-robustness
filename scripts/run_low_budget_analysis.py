from __future__ import annotations

import argparse
import math
import random
import statistics
import time
from pathlib import Path

from common import RESULTS_DIR, write_csv, write_json
from ranking_utils import (
    aggregate_counts,
    bradley_terry_mle,
    choose_target_candidate,
    extract_candidates,
    eligible_target_loss_indices,
    evaluate_indices,
    load_pairwise_rows,
    method_assa_fast,
    method_greedy,
    method_random,
    method_rsa_fast,
)


def ci95(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    return 1.96 * statistics.stdev(vals) / math.sqrt(len(vals))


def summarize_by_setting(raw_rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str, float], list[dict]] = {}
    for row in raw_rows:
        key = (row["dataset"], row["method"], row["budget_mode"], float(row["budget"]))
        grouped.setdefault(key, []).append(row)

    summary_rows = []
    for (dataset, method, budget_mode, budget), rows in sorted(grouped.items()):
        k_vals = [float(r["kendall_tau_change"]) for r in rows]
        s_vals = [float(r["target_rank_shift"]) for r in rows]
        succ_vals = [int(r["success"]) for r in rows]
        rt_vals = [float(r["runtime_seconds"]) for r in rows]
        summary_rows.append(
            {
                "dataset": dataset,
                "method": method,
                "budget": budget,
                "budget_mode": budget_mode,
                "runs": len(rows),
                "mean_kendall_tau_change": statistics.mean(k_vals),
                "std_kendall_tau_change": statistics.stdev(k_vals) if len(k_vals) > 1 else 0.0,
                "ci95_kendall_tau_change": ci95(k_vals),
                "mean_target_rank_shift": statistics.mean(s_vals),
                "std_target_rank_shift": statistics.stdev(s_vals) if len(s_vals) > 1 else 0.0,
                "ci95_target_rank_shift": ci95(s_vals),
                "mean_success": statistics.mean(succ_vals),
                "mean_runtime_seconds": statistics.mean(rt_vals),
            }
        )
    return summary_rows


def summarize_significance(raw_rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, float], dict[str, list[float]]] = {}
    for row in raw_rows:
        key = (row["dataset"], row["budget_mode"], float(row["budget"]))
        grouped.setdefault(key, {}).setdefault(row["method"], []).append(float(row["target_rank_shift"]))

    out = []
    for (dataset, budget_mode, budget), methods in sorted(grouped.items()):
        if "ASSA" not in methods:
            continue
        assa_mean = statistics.mean(methods["ASSA"])
        for comp in ("Greedy", "RSA"):
            if comp not in methods:
                continue
            comp_mean = statistics.mean(methods[comp])
            out.append(
                {
                    "dataset": dataset,
                    "budget": budget,
                    "budget_mode": budget_mode,
                    "method_a": "ASSA",
                    "method_b": comp,
                    "mean_shift_a": assa_mean,
                    "mean_shift_b": comp_mean,
                    "mean_difference": assa_mean - comp_mean,
                    "practical_note": "ASSA_higher" if assa_mean > comp_mean else "ASSA_not_higher",
                }
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run low-budget ranking perturbation analysis.")
    parser.add_argument(
        "--dataset",
        default="local_pairwise_100",
        choices=["local_pairwise_100", "local_rankings_100", "synthetic_bt_30"],
    )
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--success-threshold", type=int, default=5)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["Random", "Greedy", "RSA", "ASSA"],
        choices=["Random", "Greedy", "RSA", "ASSA"],
    )
    parser.add_argument(
        "--budget-mode",
        choices=["total_rows", "eligible_rows"],
        default="total_rows",
    )
    parser.add_argument("--output-tag", default=None)
    args = parser.parse_args()

    dataset_to_path = {
        "local_pairwise_100": Path("data/processed/local/local_pairwise_100_pairwise.csv"),
        "local_rankings_100": Path("data/processed/local/local_rankings_100_pairwise.csv"),
        "synthetic_bt_30": Path("data/processed/synthetic/synthetic_bt_30_pairwise.csv"),
    }
    rows = load_pairwise_rows(dataset_to_path[args.dataset])
    candidates = extract_candidates(rows)
    base_wins = aggregate_counts(rows)
    base_result = bradley_terry_mle(rows)
    target = choose_target_candidate(base_result.rank_map)
    eligible = eligible_target_loss_indices(rows, target)
    total_rows = len(rows)
    budgets = [0.01, 0.02, 0.05, 0.1]

    raw_rows: list[dict] = []
    methods = args.methods
    output_tag = args.output_tag or "_".join(method.lower() for method in methods)
    output_dir = RESULTS_DIR / "low_budget" / output_tag
    global_rng = random.Random(args.seed)

    for budget in budgets:
        budget_base = total_rows if args.budget_mode == "total_rows" else len(eligible)
        budget_k = max(1, round(budget_base * (budget / 100.0)))
        budget_k = min(budget_k, len(eligible))
        for run_idx in range(args.runs):
            run_seed = global_rng.randint(0, 10**9)
            rng = random.Random(run_seed)
            for method in methods:
                start_time = time.perf_counter()
                if method == "Random":
                    indices = method_random(eligible, budget_k, rng)
                elif method == "Greedy":
                    indices = method_greedy(rows, base_result, target, budget_k)
                elif method == "RSA":
                    indices = method_rsa_fast(
                        rows,
                        eligible,
                        base_result.ranking,
                        target,
                        budget_k,
                        rng,
                        subset_count=4,
                        iterations=3,
                        base_wins=base_wins,
                        candidates=candidates,
                    )
                else:
                    indices = method_assa_fast(
                        rows,
                        eligible,
                        base_result.ranking,
                        target,
                        budget_k,
                        rng,
                        subset_count=4,
                        iterations=3,
                        base_wins=base_wins,
                        candidates=candidates,
                    )
                runtime_seconds = time.perf_counter() - start_time

                eval_result = evaluate_indices(
                    rows,
                    indices,
                    base_result.ranking,
                    target,
                    base_wins=base_wins,
                    candidates=candidates,
                )
                shift = eval_result["target_rank_shift"]
                raw_rows.append(
                    {
                        "dataset": args.dataset,
                        "method": method,
                        "budget": budget,
                        "budget_mode": args.budget_mode,
                        "run": run_idx,
                        "seed": run_seed,
                        "target_id": target,
                        "budget_k": budget_k,
                        "eligible_target_losses": len(eligible),
                        "target_rank_shift": shift,
                        "kendall_tau_change": eval_result["kendall_tau_change"],
                        "success": 1 if shift >= args.success_threshold else 0,
                        "runtime_seconds": runtime_seconds,
                    }
                )

    summary_rows = summarize_by_setting(raw_rows)
    significance_rows = summarize_significance(raw_rows)

    write_csv(
        output_dir / "raw_runs.csv",
        raw_rows,
        [
            "dataset",
            "method",
            "budget",
            "budget_mode",
            "run",
            "seed",
            "target_id",
            "budget_k",
            "eligible_target_losses",
            "target_rank_shift",
            "kendall_tau_change",
            "success",
            "runtime_seconds",
        ],
    )
    write_csv(
        output_dir / "summary.csv",
        summary_rows,
        [
            "dataset",
            "method",
            "budget",
            "budget_mode",
            "runs",
            "mean_kendall_tau_change",
            "std_kendall_tau_change",
            "ci95_kendall_tau_change",
            "mean_target_rank_shift",
            "std_target_rank_shift",
            "ci95_target_rank_shift",
            "mean_success",
            "mean_runtime_seconds",
        ],
    )
    write_csv(
        output_dir / "significance.csv",
        significance_rows,
        [
            "dataset",
            "budget",
            "budget_mode",
            "method_a",
            "method_b",
            "mean_shift_a",
            "mean_shift_b",
            "mean_difference",
            "practical_note",
        ],
    )
    write_json(
        output_dir / "run_manifest.json",
        {
            "status": "completed_first_pass",
            "dataset": args.dataset,
            "runs": args.runs,
            "budgets": budgets,
            "budget_mode": args.budget_mode,
            "methods": methods,
            "output_tag": output_tag,
            "target_id": target,
            "target_rank": base_result.rank_map[target],
            "eligible_target_losses": len(eligible),
        },
    )
    print(f"completed low-budget run for {args.dataset}")
    print(f"target candidate: {target}")
    print(f"eligible target-loss rows: {len(eligible)}")


if __name__ == "__main__":
    main()
