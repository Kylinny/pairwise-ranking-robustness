from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

from common import DATA_DIR, read_csv_rows, write_csv, write_json


def sample_strengths(candidate_count: int, rng: random.Random) -> list[float]:
    strengths = []
    for idx in range(candidate_count):
        center = (candidate_count - 1) / 2.0
        trend = 1.8 - 1.2 * (idx / max(1, candidate_count - 1))
        noise = rng.gauss(0.0, 0.08)
        strengths.append(math.exp(trend + noise - 0.015 * abs(idx - center)))
    return strengths


def generate_pairwise_rows(
    candidate_count: int,
    voter_count: int,
    comparisons_per_voter: int,
    seed: int,
) -> list[dict]:
    rng = random.Random(seed)
    strengths = sample_strengths(candidate_count, rng)
    candidates = [str(i) for i in range(candidate_count)]
    all_pairs = [(i, j) for i in range(candidate_count) for j in range(i + 1, candidate_count)]

    rows: list[dict] = []
    for voter_idx in range(voter_count):
        voter_rng = random.Random(seed * 1000 + voter_idx)
        selected_pairs = voter_rng.sample(all_pairs, min(comparisons_per_voter, len(all_pairs)))
        for i, j in selected_pairs:
            pi = strengths[i]
            pj = strengths[j]
            winner = i if voter_rng.random() < (pi / (pi + pj)) else j
            loser = j if winner == i else i
            rows.append(
                {
                    "VoterID": f"syn_v{voter_idx}",
                    "Candidate1": candidates[winner],
                    "Candidate2": candidates[loser],
                    "Preference": 1,
                }
            )
    return rows


def update_metadata(dataset_id: str, row_count: int, voter_count: int, candidate_count: int) -> None:
    metadata_path = DATA_DIR / "metadata" / "datasets_summary.csv"
    fieldnames = ["dataset_id", "source_type", "format", "rows", "voters", "candidates", "notes"]
    existing_rows = read_csv_rows(metadata_path) if metadata_path.exists() else []
    rows = []
    for row in existing_rows:
        normalized = {field: row.get(field, "") for field in fieldnames}
        if normalized.get("dataset_id") != dataset_id:
            rows.append(normalized)
    rows.append(
        {
            "dataset_id": dataset_id,
            "source_type": "synthetic",
            "format": "pairwise",
            "rows": row_count,
            "voters": voter_count,
            "candidates": candidate_count,
            "notes": "Synthetic Bradley-Terry style pairwise data",
        }
    )
    write_csv(
        metadata_path,
        rows,
        fieldnames,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic ranking datasets.")
    parser.add_argument("--dataset-id", default="synthetic_bt_30")
    parser.add_argument("--candidate-count", type=int, default=30)
    parser.add_argument("--voter-count", type=int, default=40)
    parser.add_argument("--comparisons-per-voter", type=int, default=120)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    out_dir = DATA_DIR / "processed" / "synthetic"
    out_path = out_dir / f"{args.dataset_id}_pairwise.csv"
    rows = generate_pairwise_rows(
        candidate_count=args.candidate_count,
        voter_count=args.voter_count,
        comparisons_per_voter=args.comparisons_per_voter,
        seed=args.seed,
    )
    write_csv(out_path, rows, ["VoterID", "Candidate1", "Candidate2", "Preference"])
    write_json(
        out_dir / f"{args.dataset_id}_manifest.json",
        {
            "dataset_id": args.dataset_id,
            "candidate_count": args.candidate_count,
            "voter_count": args.voter_count,
            "comparisons_per_voter": args.comparisons_per_voter,
            "seed": args.seed,
            "rows": len(rows),
        },
    )
    update_metadata(args.dataset_id, len(rows), args.voter_count, args.candidate_count)
    print(f"wrote {len(rows)} synthetic pairwise rows to {out_path}")


if __name__ == "__main__":
    main()
