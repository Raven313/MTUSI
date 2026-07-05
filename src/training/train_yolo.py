from __future__ import annotations
import argparse
from pathlib import Path
from src.common.config import load_config
from src.common.paths import run_dir
from src.common.io import write_json
from src.common.labels import LABELS
from src.export.universal_bundle import create_bundle


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); args = ap.parse_args()
    cfg = load_config(args.config)
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise RuntimeError("Install ultralytics: pip install ultralytics") from e

    rd = run_dir(cfg["runs_dir"], cfg["model_name"])
    model = YOLO(cfg.get("model", "yolov8n.pt"))
    device = None if cfg.get("device", "auto") == "auto" else cfg.get("device")
    results = model.train(
        data=cfg["data_yaml"],
        epochs=int(cfg.get("epochs", 50)),
        imgsz=int(cfg.get("imgsz", 512)),
        batch=int(cfg.get("batch", 1)),
        workers=int(cfg.get("workers", 0)),
        patience=int(cfg.get("patience", 20)),
        project=str(rd),
        name="train",
        device=device,
    )
    train_dir = rd / "train"
    best = train_dir / "weights" / "best.pt"
    metrics = {"ultralytics_results": str(results)}
    write_json(rd / "metrics.json", metrics)

    onnx_path = None
    if cfg.get("export_onnx", True) and best.exists():
        try:
            export_model = YOLO(str(best))
            export_model.export(format="onnx", imgsz=int(cfg.get("imgsz", 512)))
            candidate = best.with_suffix(".onnx")
            if candidate.exists():
                onnx_path = candidate
        except Exception as e:
            print(f"[WARN] YOLO ONNX export failed: {e}")

    create_bundle(cfg.get("exports_dir", f"exports/{cfg['model_name']}"), model_name=cfg["model_name"], architecture="YOLO", task="layout_object_detection", labels=LABELS, native_paths=[best] if best.exists() else [], onnx_path=onnx_path, preprocess={"imgsz": cfg.get("imgsz", 512), "classes": LABELS}, metrics=metrics, runtime={"framework": "ultralytics"}, notes="Detects document layout entities; OCR and QA-linking are performed after detection.")
    print(f"Saved YOLO run to {rd}")

if __name__ == "__main__":
    main()
