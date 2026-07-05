from __future__ import annotations
import re
import numpy as np
from src.common.bbox import bbox_features


def text_features(text: str) -> list[float]:
    text = text or ""
    n = max(1, len(text))
    return [
        min(len(text), 100) / 100,
        1.0 if ":" in text else 0.0,
        1.0 if "?" in text else 0.0,
        1.0 if re.search(r"\d", text) else 0.0,
        sum(c.isupper() for c in text) / n,
        sum(c.isalpha() for c in text) / n,
        sum(c.isspace() for c in text) / n,
    ]


def entity_features(ent: dict, width: int, height: int) -> list[float]:
    return bbox_features(ent.get("bbox", [0,0,0,0]), width, height) + text_features(ent.get("text", ""))


def build_feature_matrix(doc: dict) -> np.ndarray:
    feats = [entity_features(e, doc["width"], doc["height"]) for e in doc.get("entities", [])]
    if not feats:
        return np.zeros((0, 16), dtype="float32")
    return np.asarray(feats, dtype="float32")
