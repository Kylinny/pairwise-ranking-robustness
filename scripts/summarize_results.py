from __future__ import annotations

import argparse
from pathlib import Path

from common import PROJECT_ROOT, read_csv_rows, write_csv


def collect_low_budget_summaries(root: Path) -> list[dict]:
    rows: list[dict] = []
    for summary_path in sorted(root.glob("*/summary.csv")):
        run_tag = summary_path.parent.name
        for row in read_csv_rows(summary_path):
            enriched = dict(row)
            enriched["run_tag"] = run_tag
            rows.append(enriched)
    return rows


def build_method_comparison(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str, str], dict[str, dict]] = {}
    for row in rows:
        key = (
            row["dataset"],
            row["budget_mode"],
            row["budget"],
            row["run_tag"],
        )
        grouped.setdefault(key, {})[row["method"]] = row

    comparison_rows: list[dict] = []
    for (dataset, budget_mode, budget, run_tag), methods in sorted(grouped.items()):
        if "Random" not in methods and "Greedy" not in methods and "ASSA" not in methods:
            continue

        def get_metric(method: str, key: str) -> float | None:
            if method not in methods:
                return None
            return float(methods[method][key])

        comparison_rows.append(
            {
                "dataset": dataset,
                "budget_mode": budget_mode,
                "budget": budget,
                "run_tag": run_tag,
                "random_mean_shift": get_metric("Random", "mean_target_rank_shift"),
                "greedy_mean_shift": get_metric("Greedy", "mean_target_rank_shift"),
                "assa_mean_shift": get_metric("ASSA", "mean_target_rank_shift"),
                "random_mean_kendall": get_metric("Random", "mean_kendall_tau_change"),
                "greedy_mean_kendall": get_metric("Greedy", "mean_kendall_tau_change"),
                "assa_mean_kendall": get_metric("ASSA", "mean_kendall_tau_change"),
                "random_runtime": get_metric("Random", "mean_runtime_seconds"),
                "greedy_runtime": get_metric("Greedy", "mean_runtime_seconds"),
                "assa_runtime": get_metric("ASSA", "mean_runtime_seconds"),
            }
        )
    return comparison_rows


def build_low_budget_table(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str], dict[str, dict]] = {}
    for row in rows:
        key = (
            row["dataset"],
            row["budget_mode"],
            row["budget"],
        )
        grouped.setdefault(key, {})[row["method"]] = row

    table_rows: list[dict] = []
    for (dataset, budget_mode, budget), methods in sorted(grouped.items(), key=lambda item: float(item[0][2])):
        table_rows.append(
            {
                "dataset": dataset,
                "budget_mode": budget_mode,
                "budget": budget,
                "random_shift_mean": methods.get("Random", {}).get("mean_target_rank_shift", ""),
                "random_shift_ci95": methods.get("Random", {}).get("ci95_target_rank_shift", ""),
                "greedy_shift_mean": methods.get("Greedy", {}).get("mean_target_rank_shift", ""),
                "greedy_shift_ci95": methods.get("Greedy", {}).get("ci95_target_rank_shift", ""),
                "rsa_shift_mean": methods.get("RSA", {}).get("mean_target_rank_shift", ""),
                "rsa_shift_ci95": methods.get("RSA", {}).get("ci95_target_rank_shift", ""),
                "assa_shift_mean": methods.get("ASSA", {}).get("mean_target_rank_shift", ""),
                "assa_shift_ci95": methods.get("ASSA", {}).get("ci95_target_rank_shift", ""),
                "random_runtime": methods.get("Random", {}).get("mean_runtime_seconds", ""),
                "greedy_runtime": methods.get("Greedy", {}).get("mean_runtime_seconds", ""),
                "rsa_runtime": methods.get("RSA", {}).get("mean_runtime_seconds", ""),
                "assa_runtime": methods.get("ASSA", {}).get("mean_runtime_seconds", ""),
            }
        )
    return table_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize experiment outputs for the paper.")
    parser.add_argument(
        "--experiment",
        choices=["low_budget"],
        default="low_budget",
    )
    args = parser.parse_args()

    if args.experiment == "low_budget":
        low_budget_root = PROJECT_ROOT / "results" / "low_budget"
        summary_rows = collect_low_budget_summaries(low_budget_root)
        write_csv(
            low_budget_root / "all_summaries.csv",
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
                "run_tag",
            ],
        )
        comparison_rows = build_method_comparison(summary_rows)
        write_csv(
            low_budget_root / "method_comparison.csv",
            comparison_rows,
            [
                "dataset",
                "budget_mode",
                "budget",
                "run_tag",
                "random_mean_shift",
                "greedy_mean_shift",
                "assa_mean_shift",
                "random_mean_kendall",
                "greedy_mean_kendall",
                "assa_mean_kendall",
                "random_runtime",
                "greedy_runtime",
                "assa_runtime",
            ],
        )
        full_method_rows = [row for row in summary_rows if row["run_tag"] in {"random_greedy_r5", "rsa_r5", "assa_r5"}]
        table_rows = build_low_budget_table(full_method_rows)
        write_csv(
            low_budget_root / "paper_low_budget_table.csv",
            table_rows,
            [
                "dataset",
                "budget_mode",
                "budget",
                "random_shift_mean",
                "random_shift_ci95",
                "greedy_shift_mean",
                "greedy_shift_ci95",
                "rsa_shift_mean",
                "rsa_shift_ci95",
                "assa_shift_mean",
                "assa_shift_ci95",
                "random_runtime",
                "greedy_runtime",
                "rsa_runtime",
                "assa_runtime",
            ],
        )
        print(f"wrote low-budget aggregate tables in {low_budget_root}")


if __name__ == "__main__":
    main()
