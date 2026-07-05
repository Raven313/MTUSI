from __future__ import annotations
from pathlib import Path
from PIL import Image
from src.common.bbox import union_boxes

VALID_LABELS = {"question", "answer", "header", "other"}


def _find_image(images_dir: Path, stem: str) -> Path | None:
    for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff"]:
        p = images_dir / f"{stem}{ext}"
        if p.exists():
            return p
    matches = list(images_dir.glob(f"{stem}.*"))
    return matches[0] if matches else None


def parse_funsd_annotation(json_obj: dict, image_path: Path, split: str) -> dict:
    with Image.open(image_path) as im:
        width, height = im.size

    entities = []
    words = []
    entity_id_map = {}

    for idx, item in enumerate(json_obj.get("form", [])):
        raw_label = item.get("label", "other")
        label = raw_label if raw_label in VALID_LABELS else "other"
        box = item.get("box") or union_boxes([w.get("box", [0,0,0,0]) for w in item.get("words", [])])
        text = item.get("text") or " ".join(w.get("text", "") for w in item.get("words", []))
        ent_id = item.get("id", idx)
        entity_id_map[ent_id] = len(entities)
        entities.append({
            "id": int(ent_id) if str(ent_id).isdigit() else idx,
            "text": text,
            "label": label,
            "bbox": [int(x) for x in box],
            "word_ids": [],
        })
        for w in item.get("words", []):
            wid = len(words)
            entities[-1]["word_ids"].append(wid)
            words.append({
                "id": wid,
                "text": w.get("text", ""),
                "bbox": [int(x) for x in w.get("box", box)],
                "label": label,
                "entity_id": entities[-1]["id"],
            })

    relations = []
    for idx, item in enumerate(json_obj.get("form", [])):
        src_raw = item.get("id", idx)
        src_idx = entity_id_map.get(src_raw)
        if src_idx is None:
            continue
        for link in item.get("linking", []):
            if not isinstance(link, list) or len(link) != 2:
                continue
            a, b = link
            if a in entity_id_map and b in entity_id_map:
                relations.append({"from": int(a) if str(a).isdigit() else a, "to": int(b) if str(b).isdigit() else b, "type": "question-answer"})

    doc_id = image_path.stem
    return {
        "doc_id": doc_id,
        "split": split,
        "image_path": str(image_path),
        "width": width,
        "height": height,
        "entities": entities,
        "words": words,
        "relations": relations,
    }


def discover_funsd_split(root: Path, split_name: str):
    # Accept official names: training_data/testing_data
    if split_name == "train":
        candidates = [root / "training_data", root / "train"]
    elif split_name == "test":
        candidates = [root / "testing_data", root / "test"]
    else:
        candidates = [root / split_name]
    for base in candidates:
        ann = base / "annotations"
        img = base / "images"
        if ann.exists() and img.exists():
            return ann, img
    raise FileNotFoundError(f"Cannot find FUNSD split {split_name} under {root}")
