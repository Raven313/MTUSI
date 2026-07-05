from __future__ import annotations
import math
from typing import Any


def center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def link_question_answer(entities: list[dict[str, Any]], max_dist: float = 0.35) -> list[dict[str, Any]]:
    questions = [e for e in entities if e.get("label") == "question"]
    answers = [e for e in entities if e.get("label") == "answer"]
    used = set()
    fields = []
    for q in questions:
        qcx, qcy = center(q["bbox"])
        best = None
        best_score = 1e9
        for a in answers:
            if a.get("id") in used:
                continue
            acx, acy = center(a["bbox"])
            dx, dy = acx - qcx, acy - qcy
            # prefer right on same row, then below
            same_row = abs(dy) < max(20, (q["bbox"][3] - q["bbox"][1]) * 1.5)
            right = dx >= -5
            below = dy >= -5
            if not (right or below):
                continue
            score = math.hypot(dx, dy)
            if same_row and right:
                score *= 0.45
            elif below:
                score *= 0.85
            if score < best_score:
                best_score = score
                best = a
        if best:
            used.add(best.get("id"))
            conf = float(q.get("confidence", 1.0)) * float(best.get("confidence", 1.0))
            fields.append({
                "question": q.get("text", ""),
                "answer": best.get("text", ""),
                "question_block": q.get("id"),
                "answer_block": best.get("id"),
                "question_bbox": q.get("bbox"),
                "answer_bbox": best.get("bbox"),
                "confidence": conf,
            })
    return fields


def gold_fields_from_doc(doc: dict) -> list[dict]:
    by_id = {e["id"]: e for e in doc.get("entities", [])}
    fields = []
    seen = set()
    for rel in doc.get("relations", []):
        a = by_id.get(rel.get("from"))
        b = by_id.get(rel.get("to"))
        if not a or not b:
            continue
        q, ans = (a, b) if a.get("label") == "question" else (b, a)
        if q.get("label") != "question" or ans.get("label") != "answer":
            continue
        key = (q["id"], ans["id"])
        if key in seen:
            continue
        seen.add(key)
        fields.append({
            "question": q.get("text", ""),
            "answer": ans.get("text", ""),
            "question_block": q["id"],
            "answer_block": ans["id"],
            "question_bbox": q.get("bbox"),
            "answer_bbox": ans.get("bbox"),
        })
    return fields
