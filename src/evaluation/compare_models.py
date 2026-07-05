from __future__ import annotations
import argparse
from pathlib import Path
from src.common.io import read_json, write_json


def find_latest_metrics(base: Path):
    out = []
    for p in base.rglob("metrics.json"):
        try:
            out.append((p.stat().st_mtime, p, read_json(p)))
        except Exception:
            pass
    return sorted(out, key=lambda x: x[0], reverse=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--exports", default="exports")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    runs, exports, out = Path(args.runs), Path(args.exports), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for export in sorted(exports.glob("*")):
        if not export.is_dir():
            continue
        manifest = read_json(export / "manifest.json") if (export / "manifest.json").exists() else {}
        metrics = read_json(export / "metrics.json") if (export / "metrics.json").exists() else {}
        rows.append({
            "model_name": manifest.get("model_name", export.name),
            "architecture": manifest.get("architecture"),
            "task": manifest.get("task"),
            "macro_f1": metrics.get("macro_f1"),
            "accuracy": metrics.get("accuracy"),
            "latency_ms_per_entity": metrics.get("latency_ms_per_entity"),
            "latency_ms_per_token": metrics.get("latency_ms_per_token"),
            "native": manifest.get("artifacts", {}).get("native"),
            "onnx": manifest.get("artifacts", {}).get("onnx"),
        })
    write_json(out / "metrics_summary.json", {"models": rows})
    print(f"Wrote {out / 'metrics_summary.json'}")

if __name__ == "__main__":
    main()
