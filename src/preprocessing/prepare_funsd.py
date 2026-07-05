from __future__ import annotations
import argparse
from pathlib import Path
from src.common.io import read_json, write_json, safe_copy
from src.common.labels import LABELS
from src.preprocessing.funsd import discover_funsd_split, parse_funsd_annotation, _find_image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--val-ratio", type=float, default=0.15, help="Take this part of train as val; 0 disables")
    args = ap.parse_args()

    src = Path(args.input)
    out = Path(args.output)
    (out / "documents").mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0, "test": 0}
    all_train_paths = []

    for split in ["train", "test"]:
        ann_dir, img_dir = discover_funsd_split(src, split)
        anns = sorted(ann_dir.glob("*.json"))
        if split == "train" and args.val_ratio > 0:
            n_val = max(1, int(len(anns) * args.val_ratio)) if len(anns) > 2 else 0
            val_set = set(p.name for p in anns[-n_val:]) if n_val else set()
        else:
            val_set = set()
        for ann_path in anns:
            actual_split = "val" if ann_path.name in val_set else split
            image_path = _find_image(img_dir, ann_path.stem)
            if image_path is None:
                print(f"[WARN] image not found for {ann_path.name}")
                continue
            obj = read_json(ann_path)
            doc = parse_funsd_annotation(obj, image_path, actual_split)
            local_image = out / "images" / actual_split / image_path.name
            safe_copy(image_path, local_image)
            doc["image_path"] = str(local_image.as_posix())
            write_json(out / "documents" / actual_split / f"{doc['doc_id']}.json", doc)
            counts[actual_split] += 1

    write_json(out / "labels.json", {"labels": LABELS, "label2id": {l: i for i, l in enumerate(LABELS)}})
    write_json(out / "dataset_summary.json", {"counts": counts, "labels": LABELS})
    print(f"Prepared FUNSD into {out}. Counts: {counts}")

if __name__ == "__main__":
    main()
