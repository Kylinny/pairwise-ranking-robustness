# Pairwise Ranking Robustness

Reproducible research code for studying the sensitivity of maximum-likelihood pairwise rankings to small, targeted changes in pairwise comparison data.

The repository implements Bradley-Terry maximum-likelihood estimation, four perturbation-selection baselines, and a repeated-trial low-budget evaluation protocol:

- `Random`: uniform sampling from eligible target-loss comparisons.
- `Greedy`: a deterministic score-based baseline.
- `RSA`: randomized subset search.
- `ASSA`: adaptive subset search with iterative candidate evaluation.

## Scope and research status

This is a research artifact, not a security tool and not a production ranking system. The released experiment is designed to be reproducible on synthetic data. It does not claim that one method dominates across all ranking datasets, budget regimes, or perturbation models.

The repository intentionally excludes manuscript files, submission materials, author information, and local datasets whose redistribution status is not documented.

## Requirements

- Python 3.9 or newer
- No third-party Python packages

## Quick start

Run all commands from the repository root.

```bash
# Regenerate a 30-item synthetic Bradley-Terry dataset.
python3 scripts/prepare_synthetic_data.py --dataset-id synthetic_bt_30 --seed 17

# Run repeated low-budget experiments. Results are written under results/low_budget/.
# The full benchmark repeatedly fits Bradley-Terry models and can take several minutes.
python3 scripts/run_low_budget_analysis.py \
  --dataset synthetic_bt_30 \
  --runs 5 \
  --seed 7 \
  --output-tag synthetic_bt_30

# Create CSV data for the comparison figure.
python3 scripts/make_figures.py \
  --input results/low_budget/synthetic_bt_30/summary.csv \
  --dataset synthetic_bt_30
```

Use `--runs 1` for a smoke test. Increase `--runs` for uncertainty estimates; the script exports standard deviations and 95% confidence intervals.

## Repository layout

- `scripts/`: estimation, perturbation, preprocessing, and result-export code.
- `data/processed/synthetic/`: generated 30-item pairwise-comparison benchmark and manifest.
- `results/`: location for generated experiment outputs and plotting CSVs.

## Data and reproducibility

The included dataset contains synthetic candidate identifiers and simulated pairwise outcomes. It can be regenerated from the included generator. Do not interpret its results as evidence about a real population or decision process.

## License

The code and generated synthetic data are released under the MIT License. See [LICENSE](LICENSE).

## Citation

If you use this repository, please cite the associated paper when it is publicly available. Until then, cite this repository by its GitHub URL and commit hash.
