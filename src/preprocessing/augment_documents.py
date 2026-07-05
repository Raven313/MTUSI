from __future__ import annotations
import argparse
import random
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter
from src.common.io import read_json, write_json


def augment_image(img: Image.Image, variant: int) -> Image.Image:
    out = img.convert("RGB")
    if variant % 4 == 0:
        out = ImageEnhance.Brightness(out).enhance(0.75 + 0.1 * (variant % 3))
    elif variant % 4 == 1:
        out = ImageEnhance.Contrast(out).enhance(1.25 + 0.1 * (variant % 3))
    elif variant % 4 == 2:
        out = out.filter(ImageFilter.GaussianBlur(radius=0.5 + 0.25 * (variant % 3)))
    else:
        out = ImageEnhance.Sharpness(out).enhance(0.6)
    return out


def main():
    ap = argparse.ArgumentParser(description="Create bbox-preserving train augmentations for scanned documents.")
    ap.add_argument("--input", default="data/processed")
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    root = Path(args.input)
    docs_dir = root / "documents" / "train"
    img_dir = root / "images" / "train"
    if args.copies <= 0:
        print("[augment] copies <= 0, skip")
        return
    originals = [p for p in sorted(docs_dir.glob("*.json")) if "__aug" not in p.stem]
    made = 0
    for doc_path in originals:
        doc = read_json(doc_path)
        image_path = Path(doc["image_path"])
        if not image_path.exists():
            image_path = Path(str(doc["image_path"]).replace("\\", "/"))
        if not image_path.exists():
            print(f"[augment][WARN] image not found: {doc.get('image_path')}")
            continue
        with Image.open(image_path) as im:
            for i in range(args.copies):
                new_id = f"{doc['doc_id']}__aug{i+1}"
                new_img = augment_image(im, i)
                ext = image_path.suffix or ".png"
                new_img_path = img_dir / f"{new_id}{ext}"
                new_img.save(new_img_path)
                new_doc = dict(doc)
                new_doc["doc_id"] = new_id
                new_doc["image_path"] = str(new_img_path.as_posix())
                new_doc["augmentation"] = {"source_doc_id": doc["doc_id"], "variant": i + 1, "bbox_preserving": True}
                write_json(docs_dir / f"{new_id}.json", new_doc)
                made += 1
    print(f"[augment] created {made} augmented train documents from {len(originals)} originals")


if __name__ == "__main__":
    main()
