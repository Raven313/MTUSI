from __future__ import annotations
from typing import Iterable


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def normalize_bbox(box, width: int, height: int, scale: int = 1000) -> list[int]:
    x0, y0, x1, y1 = box
    if width <= 0 or height <= 0:
        return [0, 0, 0, 0]
    return [
        int(clamp(x0 / width * scale, 0, scale)),
        int(clamp(y0 / height * scale, 0, scale)),
        int(clamp(x1 / width * scale, 0, scale)),
        int(clamp(y1 / height * scale, 0, scale)),
    ]


def union_boxes(boxes: Iterable[list[int | float]]) -> list[int]:
    boxes = list(boxes)
    if not boxes:
        return [0, 0, 0, 0]
    return [
        int(min(b[0] for b in boxes)),
        int(min(b[1] for b in boxes)),
        int(max(b[2] for b in boxes)),
        int(max(b[3] for b in boxes)),
    ]


def bbox_to_yolo(box, width: int, height: int):
    x0, y0, x1, y1 = box
    cx = ((x0 + x1) / 2) / width
    cy = ((y0 + y1) / 2) / height
    bw = (x1 - x0) / width
    bh = (y1 - y0) / height
    return [cx, cy, bw, bh]


def bbox_features(box, width: int, height: int) -> list[float]:
    x0, y0, x1, y1 = box
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    bw = max(0.0, x1 - x0)
    bh = max(0.0, y1 - y0)
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2
    return [x0 / w, y0 / h, x1 / w, y1 / h, bw / w, bh / h, cx / w, cy / h, (bw * bh) / (w * h)]


def iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    area_a = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    area_b = max(0, bx1 - bx0) * max(0, by1 - by0)
    den = area_a + area_b - inter
    return inter / den if den else 0.0
