from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class Step:
    title: str
    cmd: list[str]
    kind: str = "generic"  # generic | data | model | report
    model_key: str | None = None
    markers: list[str] = field(default_factory=list)
    force_group: str | None = None


def run_step(title: str, cmd: list[str], *, log_file: Path, env: dict[str, str]) -> None:
    print("\n" + "=" * 90, flush=True)
    print(f"[STEP] {title}", flush=True)
    print(f"[CMD]  {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    print("=" * 90, flush=True)
    t0 = time.perf_counter()
    with log_file.open("a", encoding="utf-8") as log:
        log.write("\n" + "=" * 90 + "\n")
        log.write(f"[{datetime.now().isoformat(timespec='seconds')}] STEP: {title}\n")
        log.write(f"CMD: {' '.join(shlex.quote(c) for c in cmd)}\n")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        code = proc.wait()
        elapsed = time.perf_counter() - t0
        log.write(f"\nEXIT={code} elapsed_sec={elapsed:.1f}\n")
    if code != 0:
        raise SystemExit(f"Step failed with exit code {code}: {title}")
    print(f"[DONE] {title} in {elapsed / 60:.1f} min", flush=True)


def _glob_exists(root: Path, pattern: str) -> Path | None:
    matches = sorted(root.glob(pattern))
    for p in matches:
        if p.exists():
            return p
    return None


def find_marker(root: Path, patterns: list[str]) -> Path | None:
    for pattern in patterns:
        # Absolute paths are not expected, but support them just in case.
        p = Path(pattern)
        if p.is_absolute():
            if p.exists():
                return p
            continue
        found = _glob_exists(root, pattern)
        if found is not None:
            return found
    return None


def data_ready(root: Path, required_patterns: list[str]) -> Path | None:
    """Return first existing marker only if all required markers exist; otherwise None."""
    found: Path | None = None
    for pattern in required_patterns:
        marker = find_marker(root, [pattern])
        if marker is None:
            return None
        found = found or marker
    return found


def should_force(step: Step, args: argparse.Namespace) -> bool:
    if args.force_all:
        return True
    if step.kind == "model" and args.force_retrain:
        return True
    if step.force_group == "download" and args.force_download:
        return True
    if step.force_group == "prepare" and args.force_prepare:
        return True
    if step.model_key and step.model_key in set(args.force_model or []):
        return True
    return False


def log_skip(title: str, reason: str, *, log_file: Path) -> None:
    msg = f"[SKIP] {title} — {reason}"
    print(msg, flush=True)
    with log_file.open("a", encoding="utf-8") as log:
        log.write(f"[{datetime.now().isoformat(timespec='seconds')}] {msg}\n")


def add_model_step(
    steps: list[Step],
    title: str,
    cmd: list[str],
    *,
    model_key: str,
    markers: list[str],
) -> None:
    steps.append(Step(title=title, cmd=cmd, kind="model", model_key=model_key, markers=markers))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Download FUNSD, prepare data and train all project models with visible progress. "
            "By default, finished models are skipped if a checkpoint/export bundle already exists."
        )
    )
    ap.add_argument("--include-gemma", action="store_true", help="Also train Gemma VLM LoRA. This can take much longer than the overnight core run.")
    ap.add_argument("--skip-download", action="store_true", help="Do not download FUNSD.")
    ap.add_argument("--skip-prepare", action="store_true", help="Do not rebuild processed datasets.")
    ap.add_argument("--augment-copies", type=int, default=2)
    ap.add_argument("--python", default=sys.executable)

    # New resume/force controls.
    ap.add_argument("--force-retrain", action="store_true", help="Retrain all model steps even if checkpoints/exports already exist.")
    ap.add_argument("--force-model", action="append", default=[], help="Retrain only this model even if it already has a checkpoint. Can be repeated. Values: yolo, minilm, deberta, gnn, layoutlmv3, gemma")
    ap.add_argument("--force-prepare", action="store_true", help="Rebuild data/processed and data/yolo even if they already exist. This removes old processed data.")
    ap.add_argument("--force-download", action="store_true", help="Download FUNSD again even if data/raw/FUNSD looks present.")
    ap.add_argument("--force-all", action="store_true", help="Force download/prepare/retrain all steps.")
    ap.add_argument("--no-skip-existing", action="store_true", help="Backward-compatible alias for --force-retrain.")
    args = ap.parse_args()
    if args.no_skip_existing:
        args.force_retrain = True

    root = Path.cwd()
    logs_dir = root / "runs" / "full_training_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / f"full_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    env = os.environ.copy()
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("PYTHONUNBUFFERED", "1")

    py = args.python
    print(f"[project] root={root}")
    print(f"[project] log={log_file}")
    print(f"[project] include_gemma={args.include_gemma}")
    print(f"[resume] force_retrain={args.force_retrain}, force_model={args.force_model}")

    if args.force_prepare or args.force_all:
        for cleanup in [root / "data" / "processed", root / "data" / "yolo"]:
            if cleanup.exists():
                print(f"[cleanup] removing {cleanup}", flush=True)
                shutil.rmtree(cleanup)

    steps: list[Step] = []

    # Dataset download marker: FUNSD normally contains these two folders after extraction.
    download_markers = [
        "data/raw/FUNSD/training_data",
        "data/raw/FUNSD/testing_data",
    ]
    if not args.skip_download:
        steps.append(
            Step(
                "download and unpack FUNSD",
                [py, "-m", "src.tools.download_datasets", "--output", "data/raw/FUNSD"],
                kind="data",
                markers=download_markers,
                force_group="download",
            )
        )

    if not args.skip_prepare:
        steps.extend(
            [
                Step(
                    "prepare FUNSD unified document JSON",
                    [py, "-m", "src.preprocessing.prepare_funsd", "--input", "data/raw/FUNSD", "--output", "data/processed", "--val-ratio", "0.15"],
                    kind="data",
                    markers=["data/processed/documents/*.json", "data/processed/splits/train.txt", "data/processed/splits/test.txt"],
                    force_group="prepare",
                ),
                # Augment step is safe to skip if augmented docs already exist. If there are no augmented docs,
                # it will run. Use --force-prepare to regenerate augmentation from scratch.
                Step(
                    "augment train documents without changing bbox",
                    [py, "-m", "src.preprocessing.augment_documents", "--input", "data/processed", "--copies", str(args.augment_copies)],
                    kind="data",
                    markers=["data/processed/documents/*_aug*.json"],
                    force_group="prepare",
                ),
                Step(
                    "convert unified dataset to YOLO format",
                    [py, "-m", "src.preprocessing.convert_to_yolo", "--input", "data/processed", "--output", "data/yolo"],
                    kind="data",
                    markers=["data/yolo/data.yaml", "data/yolo/labels/train/*.txt"],
                    force_group="prepare",
                ),
                Step(
                    "build Gemma/OCR instruction dataset",
                    [py, "-m", "src.preprocessing.build_llm_dataset", "--input", "data/processed", "--output", "data/processed/llm_dataset.jsonl"],
                    kind="data",
                    markers=["data/processed/llm_dataset.jsonl"],
                    force_group="prepare",
                ),
                Step(
                    "visualize dataset sanity check",
                    [py, "-m", "src.tools.visualize_dataset", "--input", "data/processed", "--output", "runs/dataset_preview", "--limit", "12"],
                    kind="data",
                    markers=["runs/dataset_preview/*.png"],
                    force_group="prepare",
                ),
            ]
        )

    # Model skip markers prefer stable UniversalModelBundle exports, but also accept training checkpoints.
    # This lets a rerun continue after a failed later step without retraining already finished models.
    add_model_step(
        steps,
        "train YOLO layout detector",
        [py, "-m", "src.training.train_yolo", "--config", "configs/macos_yolo.yaml"],
        model_key="yolo",
        markers=[
            "exports/yolo_doc_fields_macos/manifest.json",
            "runs/yolo/**/train/weights/best.pt",
            "runs/yolo/**/weights/best.pt",
        ],
    )
    add_model_step(
        steps,
        "train MiniLM + bbox classifier",
        [py, "-m", "src.training.train_minilm", "--config", "configs/macos_minilm.yaml"],
        model_key="minilm",
        markers=[
            "exports/minilm_bbox_macos/manifest.json",
            "runs/minilm/**/best.pt",
        ],
    )
    add_model_step(
        steps,
        "train DeBERTa-v3 + bbox classifier",
        [py, "-m", "src.training.train_minilm", "--config", "configs/macos_deberta_bbox.yaml"],
        model_key="deberta",
        markers=[
            "exports/deberta_v3_bbox_macos/manifest.json",
            "runs/deberta_bbox/**/best.pt",
        ],
    )
    add_model_step(
        steps,
        "train GraphSAGE document graph model",
        [py, "-m", "src.training.train_gnn", "--config", "configs/macos_gnn.yaml"],
        model_key="gnn",
        markers=[
            "exports/graph_sage_macos/manifest.json",
            "runs/gnn/**/best.pt",
        ],
    )
    add_model_step(
        steps,
        "train LayoutLMv3 multimodal document model",
        [py, "-m", "src.training.train_layoutlmv3", "--config", "configs/macos_layoutlmv3.yaml"],
        model_key="layoutlmv3",
        markers=[
            "exports/layoutlmv3_base_macos/manifest.json",
            "runs/layoutlmv3/**/best_hf/config.json",
            "runs/layoutlmv3/**/best_hf/model.safetensors",
            "runs/layoutlmv3/**/best_hf/pytorch_model.bin",
        ],
    )
    if args.include_gemma:
        add_model_step(
            steps,
            "train Gemma 3 4B VLM LoRA",
            [py, "-m", "src.training.train_gemma_vlm", "--config", "configs/macos_gemma_vlm.yaml"],
            model_key="gemma",
            markers=[
                "exports/gemma3_4b_vlm_lora_macos/manifest.json",
                "runs/gemma_vlm/**/adapter/adapter_config.json",
                "runs/gemma_vlm/**/adapter/adapter_model.safetensors",
            ],
        )

    steps.extend(
        [
            Step("collect model comparison JSON", [py, "-m", "src.evaluation.compare_models", "--runs", "runs", "--exports", "exports", "--output", "runs/comparison"], kind="report"),
            Step("generate Excel comparison", [py, "-m", "src.report.generate_excel", "--input", "runs/comparison/metrics_summary.json", "--output", "reports/model_comparison.xlsx"], kind="report"),
        ]
    )

    total = len(steps)
    for idx, step in enumerate(steps, 1):
        print(f"\n[progress] step {idx}/{total}: {step.title}", flush=True)

        force = should_force(step, args)
        if step.markers and not force:
            marker: Path | None
            if step.kind == "data" and len(step.markers) > 1:
                marker = data_ready(root, step.markers)
            else:
                marker = find_marker(root, step.markers)
            if marker is not None:
                if step.kind == "model":
                    reason = f"checkpoint/export already exists: {marker} (use --force-model {step.model_key} or --force-retrain to retrain)"
                elif step.force_group == "prepare":
                    reason = f"prepared artifact already exists: {marker} (use --force-prepare to rebuild)"
                elif step.force_group == "download":
                    reason = f"dataset already exists: {marker} (use --force-download to redownload)"
                else:
                    reason = f"artifact already exists: {marker}"
                log_skip(step.title, reason, log_file=log_file)
                continue

        run_step(step.title, step.cmd, log_file=log_file, env=env)

    print("\n[ALL DONE] Core training pipeline finished.")
    print(f"[ALL DONE] Full log: {log_file}")
    print("[NEXT] Copy `exports/`, `runs/comparison/`, and `reports/` to Windows for inference/evaluation/demo.")


if __name__ == "__main__":
    main()
