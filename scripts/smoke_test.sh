#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m py_compile $(find src -name '*.py')
rm -rf data/processed_toy runs/gnn_toy exports/gnn_graphsage_toy
python -m src.tools.create_toy_dataset --output data/processed_toy
python -m src.training.train_gnn --config configs/gnn_toy.yaml
python -m src.evaluation.compare_models --runs runs --exports exports --output runs/comparison_toy
python -m src.report.generate_excel --input runs/comparison_toy/metrics_summary.json --output reports/toy_model_comparison.xlsx
echo "Smoke test complete"
