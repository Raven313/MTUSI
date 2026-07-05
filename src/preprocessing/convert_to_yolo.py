from __future__ import annotations
import argparse
from pathlib import Path
import shutil
import yaml
from src.common.io import read_json
from src.common.bbox import bbox_to_yolo
from src.common.labels import LABELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="processed dir")
    ap.add_argument("--output", required=True, help="YOLO dataset dir")
    args = ap.parse_args()
    inp, out = Path(args.input), Path(args.output)
    label2id = {l: i for i, l in enumerate(LABELS)}

    for split in ["train", "val", "test"]:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for doc_path in sorted((inp / "documents" / split).glob("*.json")):
            doc = read_json(doc_path)
            img = Path(doc["image_path"])
            if not img.exists():
                continue
            dst_img = out / "images" / split / img.name
            shutil.copy2(img, dst_img)
            lines = []
            for ent in doc.get("entities", []):
                cls = label2id.get(ent.get("label", "other"), label2id["other"])
                cx, cy, bw, bh = bbox_to_yolo(ent["bbox"], doc["width"], doc["height"])
                # skip degenerate boxes
                if bw <= 0 or bh <= 0:
                    continue
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            (out / "labels" / split / f"{img.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    data = {
        "path": str(out.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val" if (out / "images" / "val").exists() else "images/test",
        "test": "images/test",
        "names": {i: l for i, l in enumerate(LABELS)},
    }
    with open(out / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
    print(f"YOLO dataset written to {out}")

if __name__ == "__main__":
    main()
