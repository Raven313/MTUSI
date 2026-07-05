.\.venv\Scripts\Activate.ps1
python -m src.preprocessing.prepare_funsd --input data/raw/FUNSD --output data/processed
python -m src.preprocessing.convert_to_yolo --input data/processed --output data/yolo
python -m src.preprocessing.build_llm_dataset --input data/processed --output data/processed/llm_dataset.jsonl
python -m src.training.train_yolo --config configs/yolo.yaml
python -m src.training.train_minilm --config configs/minilm.yaml
python -m src.training.train_gnn --config configs/gnn.yaml
python -m src.training.train_layoutlm --config configs/layoutlm.yaml
python -m src.evaluation.compare_models --runs runs --exports exports --output runs/comparison
python -m src.report.generate_excel --comparison runs/comparison/metrics_summary.json --output reports/comparison.xlsx
