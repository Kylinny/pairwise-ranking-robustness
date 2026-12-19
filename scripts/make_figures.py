from __future__ import annotations

import argparse
from pathlib import Path

from common import PROJECT_ROOT, read_csv_rows, write_csv


def select_low_budget_rows(rows: list[dict], dataset: str) -> list[dict]:
    kept = []
    for row in rows:
        if row["dataset"] != dataset:
            continue
        if row["method"] not in {"Random", "Greedy", "ASSA"}:
            continue
        kept.append(
            {
                "budget": float(row["budget"]),
                "method": row["method"],
                "mean_target_rank_shift": float(row["mean_target_rank_shift"]),
                "ci95_target_rank_shift": float(row["ci95_target_rank_shift"]),
            }
        )
    kept.sort(key=lambda r: (r["method"], r["budget"]))
    return kept


def write_low_budget_plot(figures_dir: Path, rows: list[dict], dataset: str) -> None:
    csv_path = figures_dir / f"{dataset}_low_budget_plot.csv"
    tex_path = figures_dir / f"{dataset}_low_budget_plot.tex"
    write_csv(
        csv_path,
        rows,
        ["budget", "method", "mean_target_rank_shift", "ci95_target_rank_shift"],
    )
    tex_path.write_text(
        r"""\begin{figure}[t]
\caption{Low-budget response on the selected dataset. The plotted value is mean target-rank shift over repeated runs.}
\label{fig:low_budget}
\centering
\small
\begin{tikzpicture}
\begin{axis}[
    width=\columnwidth,
    height=0.6\columnwidth,
    xlabel={Budget (\% of total pairwise rows)},
    ylabel={Mean target-rank shift},
    xmin=0.008, xmax=0.102,
    ymin=0, ymax=16,
    xtick={0.01,0.02,0.05,0.1},
    xticklabels={0.01,0.02,0.05,0.10},
    ymajorgrids=true,
    grid style={dashed,gray!30},
    legend style={draw=none, at={(0.03,0.97)}, anchor=north west, fill=none},
]
\addplot+[mark=o, thick, color=black] table[x=budget,y=mean_target_rank_shift,col sep=comma] {results/figures/DATASET_random_plot.csv};
\addlegendentry{Random}
\addplot+[mark=square, thick, color=blue!70!black] table[x=budget,y=mean_target_rank_shift,col sep=comma] {results/figures/DATASET_greedy_plot.csv};
\addlegendentry{Greedy}
\addplot+[mark=triangle, thick, color=red!70!black] table[x=budget,y=mean_target_rank_shift,col sep=comma] {results/figures/DATASET_assa_plot.csv};
\addlegendentry{ASSA}
\end{axis}
\end{tikzpicture}
\end{figure}
""".replace("DATASET", dataset),
        encoding="utf-8",
    )


def write_method_csvs(figures_dir: Path, rows: list[dict], dataset: str) -> None:
    for method, name in [
        ("Random", f"{dataset}_random_plot.csv"),
        ("Greedy", f"{dataset}_greedy_plot.csv"),
        ("ASSA", f"{dataset}_assa_plot.csv"),
    ]:
        method_rows = [row for row in rows if row["method"] == method]
        write_csv(
            figures_dir / name,
            method_rows,
            ["budget", "method", "mean_target_rank_shift", "ci95_target_rank_shift"],
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate low-budget figure artifacts.")
    parser.add_argument("--input", type=Path, required=True, help="Path to a low-budget summary.csv file.")
    parser.add_argument("--dataset", default="synthetic_bt_30", help="Dataset identifier to plot.")
    args = parser.parse_args()

    figures_dir = PROJECT_ROOT / "results" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = read_csv_rows(args.input)
    rows = select_low_budget_rows(summary_rows, args.dataset)
    if not rows:
        raise ValueError(f"No Random, Greedy, or ASSA rows found for dataset '{args.dataset}'.")
    write_method_csvs(figures_dir, rows, args.dataset)
    write_low_budget_plot(figures_dir, rows, args.dataset)
    print(f"wrote low-budget figure assets to {figures_dir}")


if __name__ == "__main__":
    main()
