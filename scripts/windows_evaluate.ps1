$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path ".venv")) {
  py -3.11 -m venv .venv
}
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-windows.txt
python -m src.evaluation.compare_models --runs runs --exports exports --output runs/comparison
python -m src.report.generate_excel --input runs/comparison/metrics_summary.json --output reports/model_comparison_windows.xlsx
Write-Host "Done. To launch demo: streamlit run src/demo/app.py"
