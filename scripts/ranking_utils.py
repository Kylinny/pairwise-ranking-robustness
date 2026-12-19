from __future__ import annotations

import csv
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RankingResult:
    strengths: dict[str, float]
    ranking: list[str]
    rank_map: dict[str, int]


def load_pairwise_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def extract_candidates(rows: list[dict]) -> list[str]:
    candidates = set()
    for row in rows:
        candidates.add(row["Candidate1"])
        candidates.add(row["Candidate2"])
    return sorted(candidates, key=lambda x: int(x) if str(x).isdigit() else x)


def aggregate_counts(rows: list[dict]) -> dict[str, dict[str, int]]:
    wins: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        c1 = row["Candidate1"]
        c2 = row["Candidate2"]
        pref = int(row["Preference"])
        if pref == 1:
            wins[c1][c2] += 1
        else:
            wins[c2][c1] += 1
    return wins


def copy_wins(wins: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    return {winner: dict(losers) for winner, losers in wins.items()}


def bradley_terry_from_wins(
    wins: dict[str, dict[str, int]],
    candidates: list[str] | None = None,
    max_iter: int = 200,
    tol: float = 1e-9,
) -> RankingResult:
    if candidates is None:
        candidates = sorted(
            {candidate for candidate in wins} | {loser for losers in wins.values() for loser in losers},
            key=lambda x: int(x) if str(x).isdigit() else x,
        )
    p = {c: 1.0 for c in candidates}

    for _ in range(max_iter):
        new_p: dict[str, float] = {}
        max_delta = 0.0
        for i in candidates:
            wi = 0.0
            denom = 0.0
            for j in candidates:
                if i == j:
                    continue
                w_ij = wins[i].get(j, 0)
                w_ji = wins[j].get(i, 0)
                n_ij = w_ij + w_ji
                if n_ij == 0:
                    continue
                wi += w_ij
                denom += n_ij / (p[i] + p[j])
            if wi == 0 or denom == 0:
                new_val = p[i]
            else:
                new_val = wi / denom
            new_p[i] = max(new_val, 1e-12)
            max_delta = max(max_delta, abs(new_p[i] - p[i]))

        scale = sum(new_p.values()) / len(candidates)
        for c in candidates:
            new_p[c] /= scale
        p = new_p
        if max_delta < tol:
            break

    ranking = sorted(candidates, key=lambda c: (-p[c], c))
    rank_map = {c: idx + 1 for idx, c in enumerate(ranking)}
    return RankingResult(strengths=p, ranking=ranking, rank_map=rank_map)


def bradley_terry_mle(rows: list[dict], max_iter: int = 200, tol: float = 1e-9) -> RankingResult:
    candidates = extract_candidates(rows)
    wins = aggregate_counts(rows)
    return bradley_terry_from_wins(wins, candidates=candidates, max_iter=max_iter, tol=tol)


def kendall_tau_distance(rank_a: list[str], rank_b: list[str]) -> int:
    pos_b = {c: i for i, c in enumerate(rank_b)}
    distance = 0
    for i in range(len(rank_a)):
        for j in range(i + 1, len(rank_a)):
            a_i = rank_a[i]
            a_j = rank_a[j]
            if pos_b[a_i] > pos_b[a_j]:
                distance += 1
    return distance


def choose_target_candidate(rank_map: dict[str, int]) -> str:
    ordered = sorted(rank_map.items(), key=lambda kv: kv[1])
    return ordered[len(ordered) // 2][0]


def eligible_target_loss_indices(rows: list[dict], target: str) -> list[int]:
    idxs: list[int] = []
    for idx, row in enumerate(rows):
        if row["Candidate2"] == target and int(row["Preference"]) == 1:
            idxs.append(idx)
    return idxs


def flip_rows(rows: list[dict], indices: list[int]) -> list[dict]:
    out = [dict(r) for r in rows]
    for idx in indices:
        row = out[idx]
        row["Candidate1"], row["Candidate2"] = row["Candidate2"], row["Candidate1"]
        row["Preference"] = "1"
    return out


def apply_index_flips_to_wins(
    wins: dict[str, dict[str, int]],
    rows: list[dict],
    indices: list[int],
) -> dict[str, dict[str, int]]:
    updated = copy_wins(wins)
    for idx in indices:
        row = rows[idx]
        winner = row["Candidate1"]
        loser = row["Candidate2"]
        current = updated.get(winner, {}).get(loser, 0)
        if current <= 0:
            continue
        updated[winner][loser] = current - 1
        if updated[winner][loser] == 0:
            del updated[winner][loser]
        updated.setdefault(loser, {})
        updated[loser][winner] = updated[loser].get(winner, 0) + 1
    return updated


def method_random(eligible: list[int], budget_k: int, rng: random.Random) -> list[int]:
    return sorted(rng.sample(eligible, min(budget_k, len(eligible))))


def method_greedy(rows: list[dict], base_result: RankingResult, target: str, budget_k: int) -> list[int]:
    scored = []
    for idx in eligible_target_loss_indices(rows, target):
        opp = rows[idx]["Candidate1"]
        score = base_result.strengths.get(opp, 0.0)
        scored.append((score, idx))
    scored.sort(reverse=True)
    return sorted(idx for _, idx in scored[:budget_k])


def evaluate_indices(
    rows: list[dict],
    indices: list[int],
    base_ranking: list[str],
    target: str,
    base_wins: dict[str, dict[str, int]] | None = None,
    candidates: list[str] | None = None,
) -> dict:
    if base_wins is None:
        manipulated = flip_rows(rows, indices)
        res = bradley_terry_mle(manipulated)
    else:
        updated_wins = apply_index_flips_to_wins(base_wins, rows, indices)
        res = bradley_terry_from_wins(updated_wins, candidates=candidates)
    old_rank = {c: i + 1 for i, c in enumerate(base_ranking)}[target]
    new_rank = res.rank_map[target]
    return {
        "indices": indices,
        "target_rank_shift": old_rank - new_rank,
        "kendall_tau_change": kendall_tau_distance(base_ranking, res.ranking),
        "ranking_result": res,
    }


def method_rsa(rows: list[dict], eligible: list[int], base_ranking: list[str], target: str, budget_k: int, rng: random.Random, subset_count: int = 8, iterations: int = 6) -> list[int]:
    return method_rsa_fast(
        rows,
        eligible,
        base_ranking,
        target,
        budget_k,
        rng,
        subset_count=subset_count,
        iterations=iterations,
    )


def method_rsa_fast(
    rows: list[dict],
    eligible: list[int],
    base_ranking: list[str],
    target: str,
    budget_k: int,
    rng: random.Random,
    subset_count: int = 8,
    iterations: int = 6,
    base_wins: dict[str, dict[str, int]] | None = None,
    candidates: list[str] | None = None,
) -> list[int]:
    best_indices: list[int] = []
    best_score = -1
    for _ in range(iterations):
        shuffled = eligible[:]
        rng.shuffle(shuffled)
        chunk = max(1, math.ceil(budget_k / max(1, subset_count)))
        for start in range(0, len(shuffled), chunk):
            cand = sorted(shuffled[start : start + chunk][:budget_k])
            if not cand:
                continue
            score = evaluate_indices(
                rows,
                cand,
                base_ranking,
                target,
                base_wins=base_wins,
                candidates=candidates,
            )["target_rank_shift"]
            if score > best_score:
                best_score = score
                best_indices = cand
    return best_indices[:budget_k]


def method_assa(rows: list[dict], eligible: list[int], base_ranking: list[str], target: str, budget_k: int, rng: random.Random, subset_count: int = 8, iterations: int = 5) -> list[int]:
    return method_assa_fast(
        rows,
        eligible,
        base_ranking,
        target,
        budget_k,
        rng,
        subset_count=subset_count,
        iterations=iterations,
    )


def method_assa_fast(
    rows: list[dict],
    eligible: list[int],
    base_ranking: list[str],
    target: str,
    budget_k: int,
    rng: random.Random,
    subset_count: int = 8,
    iterations: int = 5,
    base_wins: dict[str, dict[str, int]] | None = None,
    candidates: list[str] | None = None,
) -> list[int]:
    pool = eligible[:]
    chosen: list[int] = []
    remaining = budget_k
    for _ in range(iterations):
        if remaining <= 0 or not pool:
            break
        rng.shuffle(pool)
        chunk = max(1, math.ceil(len(pool) / subset_count))
        good: list[int] = []
        base_score = (
            evaluate_indices(
                rows,
                chosen,
                base_ranking,
                target,
                base_wins=base_wins,
                candidates=candidates,
            )["target_rank_shift"]
            if chosen
            else 0
        )
        for start in range(0, len(pool), chunk):
            subset = pool[start : start + chunk]
            trial = sorted((chosen + subset)[:budget_k])
            score = evaluate_indices(
                rows,
                trial,
                base_ranking,
                target,
                base_wins=base_wins,
                candidates=candidates,
            )["target_rank_shift"]
            if score >= base_score:
                good.extend(subset)
        if not good:
            break
        selected = good[:remaining]
        chosen = sorted((chosen + selected)[:budget_k])
        remaining = budget_k - len(chosen)
        pool = [idx for idx in good if idx not in chosen]
    if not chosen:
        return method_rsa_fast(
            rows,
            eligible,
            base_ranking,
            target,
            budget_k,
            rng,
            subset_count=subset_count,
            iterations=iterations,
            base_wins=base_wins,
            candidates=candidates,
        )
    return chosen[:budget_k]
