$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
python -m py_compile (Get-ChildItem -Recurse src -Filter *.py | ForEach-Object { $_.FullName })
Remove-Item -Recurse -Force data/processed_toy,runs/gnn_toy,exports/gnn_graphsage_toy -ErrorAction SilentlyContinue
python -m src.tools.create_toy_dataset --output data/processed_toy
python -m src.training.train_gnn --config configs/gnn_toy.yaml
python -m src.evaluation.compare_models --runs runs --exports exports --output runs/comparison_toy
python -m src.report.generate_excel --input runs/comparison_toy/metrics_summary.json --output reports/toy_model_comparison.xlsx
Write-Host "Smoke test complete"
