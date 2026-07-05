from __future__ import annotations
from pathlib import Path
from typing import Any
import shutil
from src.common.io import write_json

BUNDLE_VERSION = "1.0"


def create_bundle(
    export_dir: str | Path,
    *,
    model_name: str,
    architecture: str,
    task: str,
    labels: list[str],
    native_paths: list[str | Path] | None = None,
    onnx_path: str | Path | None = None,
    preprocess: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    runtime: dict[str, Any] | None = None,
    notes: str = "",
) -> Path:
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    native_dir = export_dir / "native"
    native_dir.mkdir(exist_ok=True)

    artifacts = {}
    if native_paths:
        artifacts["native"] = []
        for p in native_paths:
            p = Path(p)
            if not p.exists():
                continue
            dst = native_dir / p.name
            if p.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(p, dst)
            else:
                shutil.copy2(p, dst)
            artifacts["native"].append(str(dst.relative_to(export_dir)))

    if onnx_path:
        onnx_path = Path(onnx_path)
        if onnx_path.exists():
            dst = export_dir / "model.onnx"
            shutil.copy2(onnx_path, dst)
            artifacts["onnx"] = "model.onnx"

    labels_json = {"id2label": {str(i): v for i, v in enumerate(labels)}, "label2id": {v: i for i, v in enumerate(labels)}}
    write_json(export_dir / "labels.json", labels_json)
    write_json(export_dir / "preprocess.json", preprocess or {})
    write_json(export_dir / "metrics.json", metrics or {})
    write_json(export_dir / "runtime.json", runtime or {})
    write_json(export_dir / "predictions_schema.json", {
        "document_id": "string",
        "model": model_name,
        "entities": [{"id": "int", "text": "string", "label": "string", "bbox": [0, 0, 0, 0], "confidence": "float"}],
        "fields": [{"question": "string", "answer": "string", "question_bbox": [0, 0, 0, 0], "answer_bbox": [0, 0, 0, 0], "confidence": "float"}],
        "stats": {"processing_time_ms": "float"},
    })

    manifest = {
        "bundle_version": BUNDLE_VERSION,
        "model_name": model_name,
        "architecture": architecture,
        "task": task,
        "labels": labels,
        "artifacts": artifacts,
        "notes": notes,
    }
    write_json(export_dir / "manifest.json", manifest)
    (export_dir / "README.md").write_text(
        f"# {model_name}\n\nArchitecture: `{architecture}`\n\nTask: `{task}`\n\n{notes}\n",
        encoding="utf-8",
    )
    return export_dir
