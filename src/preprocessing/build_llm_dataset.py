from __future__ import annotations
import argparse, json
from pathlib import Path
from src.common.io import read_json, write_jsonl
from src.postprocessing.link_qa_pairs import gold_fields_from_doc

SYSTEM = "Ты система извлечения полей из сканов документов. Используй изображение и OCR-блоки. Верни только валидный JSON."


def blocks_text(doc: dict, max_blocks: int = 256) -> str:
    lines = []
    for ent in doc.get("entities", [])[:max_blocks]:
        lines.append(f'{ent["id"]}. label_hint="unknown" text={json.dumps(ent.get("text", ""), ensure_ascii=False)} bbox={ent.get("bbox")}')
    return "\n".join(lines)


def target_json(doc: dict) -> str:
    fields = gold_fields_from_doc(doc)
    return json.dumps({"fields": fields}, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = ap.parse_args()
    inp = Path(args.input)
    rows = []
    for split in args.splits:
        for doc_path in sorted((inp / "documents" / split).glob("*.json")):
            doc = read_json(doc_path)
            user_text = (
                "Извлеки пары вопрос-ответ из документа. "
                "Сохрани id блоков и текст. Формат ответа: {\"fields\":[{\"question\":...,\"answer\":...,\"question_block\":...,\"answer_block\":...}]}\n\n"
                f"OCR blocks:\n{blocks_text(doc)}"
            )
            rows.append({
                "doc_id": doc["doc_id"],
                "split": split,
                "image_path": doc["image_path"],
                "messages": [
                    {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                    {"role": "user", "content": [
                        {"type": "image", "image": doc["image_path"]},
                        {"type": "text", "text": user_text},
                    ]},
                    {"role": "assistant", "content": [{"type": "text", "text": target_json(doc)}]},
                ],
                "text_only_messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": target_json(doc)},
                ],
            })
    write_jsonl(args.output, rows)
    print(f"Wrote {len(rows)} LLM rows to {args.output}")

if __name__ == "__main__":
    main()
