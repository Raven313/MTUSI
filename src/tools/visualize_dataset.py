from __future__ import annotations
import argparse
from pathlib import Path
from PIL import Image, ImageDraw
from src.common.io import read_json

COLORS = {"question": "blue", "answer": "green", "header": "orange", "other": "gray"}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input", required=True); ap.add_argument("--output", required=True); ap.add_argument("--limit", type=int, default=20); args=ap.parse_args()
    inp=Path(args.input); out=Path(args.output); out.mkdir(parents=True, exist_ok=True)
    count=0
    for split in ["train","val","test"]:
        for doc_path in sorted((inp/"documents"/split).glob("*.json")):
            doc=read_json(doc_path)
            img=Image.open(doc["image_path"]).convert("RGB")
            d=ImageDraw.Draw(img)
            for e in doc.get("entities",[]):
                color=COLORS.get(e.get("label"),"red")
                d.rectangle(e["bbox"], outline=color, width=2)
                d.text((e["bbox"][0], max(0,e["bbox"][1]-12)), e.get("label",""), fill=color)
            img.save(out/f"{split}_{doc['doc_id']}.jpg")
            count+=1
            if count>=args.limit:
                print(f"Wrote {count} visualizations to {out}"); return
    print(f"Wrote {count} visualizations to {out}")

if __name__ == "__main__": main()
