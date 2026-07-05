from __future__ import annotations
import argparse
from pathlib import Path
from PIL import Image, ImageDraw
from src.common.io import write_json
from src.common.labels import LABELS


def make_doc(out: Path, split: str, idx: int):
    img_dir = out / "images" / split
    doc_dir = out / "documents" / split
    img_dir.mkdir(parents=True, exist_ok=True); doc_dir.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (640, 480), "white")
    d = ImageDraw.Draw(img)
    pairs = [("Name", "John Smith", 60, 60), ("Date", "12/05/2024", 60, 120)]
    entities=[]; words=[]; rel=[]; eid=0
    for q,a,x,y in pairs:
        qbox=[x,y,x+80,y+24]; abox=[x+180,y,x+340,y+24]
        d.rectangle(qbox, outline="black"); d.text((x+3,y+4), q, fill="black")
        d.rectangle(abox, outline="black"); d.text((x+183,y+4), a, fill="black")
        qid=eid; aid=eid+1; eid += 2
        entities.append({"id":qid,"text":q,"label":"question","bbox":qbox,"word_ids":[len(words)]})
        words.append({"id":len(words),"text":q,"bbox":qbox,"label":"question","entity_id":qid})
        entities.append({"id":aid,"text":a,"label":"answer","bbox":abox,"word_ids":[len(words)]})
        words.append({"id":len(words),"text":a,"bbox":abox,"label":"answer","entity_id":aid})
        rel.append({"from":qid,"to":aid,"type":"question-answer"})
    image_path = img_dir / f"toy_{idx}.png"
    img.save(image_path)
    doc={"doc_id":f"toy_{idx}","split":split,"image_path":str(image_path.as_posix()),"width":640,"height":480,"entities":entities,"words":words,"relations":rel}
    write_json(doc_dir / f"toy_{idx}.json", doc)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--output", required=True); args=ap.parse_args()
    out=Path(args.output)
    for split,n in [("train",4),("val",1),("test",1)]:
        for i in range(n): make_doc(out,split,i)
    write_json(out / "labels.json", {"labels": LABELS})
    print(f"Toy processed dataset written to {out}")

if __name__ == "__main__": main()
