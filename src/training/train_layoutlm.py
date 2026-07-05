from __future__ import annotations
import argparse, time
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import LayoutLMTokenizerFast, LayoutLMForTokenClassification
from src.common.config import load_config
from src.common.device import resolve_device
from src.common.paths import run_dir
from src.common.io import read_json, write_json
from src.common.bbox import normalize_bbox
from src.evaluation.metrics import classification_metrics
from src.export.universal_bundle import create_bundle


class LayoutLMDataset(Dataset):
    def __init__(self, processed_dir, split, tokenizer, labels, max_length=128):
        self.paths = sorted((Path(processed_dir) / "documents" / split).glob("*.json"))
        self.tokenizer = tokenizer
        self.labels = labels
        self.label2id = {l: i for i, l in enumerate(labels)}
        self.max_length = max_length

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        doc = read_json(self.paths[idx])
        words = [w.get("text", "") for w in doc.get("words", [])]
        boxes = [normalize_bbox(w.get("bbox", [0,0,0,0]), doc["width"], doc["height"]) for w in doc.get("words", [])]
        word_labels = [self.label2id.get(w.get("label", "other"), self.label2id["other"]) for w in doc.get("words", [])]
        if not words:
            words, boxes, word_labels = [""], [[0,0,0,0]], [self.label2id["other"]]
        enc = self.tokenizer(words, boxes=boxes, is_split_into_words=True, truncation=True, padding="max_length", max_length=self.max_length, return_tensors="pt")
        word_ids = enc.word_ids(batch_index=0)
        labels = []
        prev_word = None
        for wi in word_ids:
            if wi is None:
                labels.append(-100)
            elif wi != prev_word:
                labels.append(word_labels[wi])
            else:
                labels.append(-100)
            prev_word = wi
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(labels, dtype=torch.long)
        return item


def evaluate(model, loader, device, labels):
    model.eval(); y_true=[]; y_pred=[]; total=0; toks=0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            t0=time.perf_counter(); out=model(**batch); total += time.perf_counter()-t0
            pred = out.logits.argmax(-1).cpu()
            lab = batch["labels"].cpu()
            mask = lab != -100
            y_true.extend(lab[mask].tolist()); y_pred.extend(pred[mask].tolist()); toks += int(mask.sum())
    m = classification_metrics(y_true, y_pred, labels)
    m["latency_ms_per_token"] = total / max(1, toks) * 1000
    return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); args = ap.parse_args()
    cfg = load_config(args.config)
    labels = cfg["labels"]
    device = resolve_device(cfg.get("device", "auto"))
    rd = run_dir(cfg["runs_dir"], cfg["model_name"])
    tokenizer = LayoutLMTokenizerFast.from_pretrained(cfg["base_model"])
    model = LayoutLMForTokenClassification.from_pretrained(cfg["base_model"], num_labels=len(labels), id2label={i:l for i,l in enumerate(labels)}, label2id={l:i for i,l in enumerate(labels)})
    if cfg.get("freeze_base", True):
        for p in model.layoutlm.parameters():
            p.requires_grad = False
    model.to(device)

    train_ds = LayoutLMDataset(cfg["processed_dir"], "train", tokenizer, labels, cfg.get("max_length", 128))
    val_split = "val" if (Path(cfg["processed_dir"]) / "documents" / "val").exists() else "test"
    val_ds = LayoutLMDataset(cfg["processed_dir"], val_split, tokenizer, labels, cfg.get("max_length", 128))
    train_loader = DataLoader(train_ds, batch_size=cfg.get("batch_size", 1), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.get("batch_size", 1), shuffle=False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(cfg.get("learning_rate", 5e-5)))
    accum = int(cfg.get("gradient_accumulation_steps", 1))
    best_f1=-1; best_dir=rd/"best_hf"
    step=0
    for epoch in range(1, int(cfg.get("epochs", 3))+1):
        model.train(); losses=[]; opt.zero_grad()
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / accum
            loss.backward(); step += 1
            if step % accum == 0:
                opt.step(); opt.zero_grad()
            losses.append(float(loss.detach().cpu()) * accum)
        metrics = evaluate(model, val_loader, device, labels)
        metrics["epoch"] = epoch; metrics["train_loss"] = sum(losses)/max(1,len(losses))
        print(f"epoch {epoch}: f1={metrics['macro_f1']:.4f} loss={metrics['train_loss']:.4f}")
        write_json(rd / f"metrics_epoch_{epoch}.json", metrics)
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            model.save_pretrained(best_dir); tokenizer.save_pretrained(best_dir)

    model = LayoutLMForTokenClassification.from_pretrained(best_dir).to(device)
    metrics = evaluate(model, val_loader, device, labels)
    write_json(rd / "metrics.json", metrics)
    create_bundle(cfg.get("exports_dir", f"exports/{cfg['model_name']}"), model_name=cfg["model_name"], architecture="LayoutLM", task="token_classification", labels=labels, native_paths=[best_dir], onnx_path=None, preprocess={"max_length": cfg.get("max_length", 128), "bbox_scale": 1000}, metrics=metrics, runtime={"framework": "transformers"}, notes="Reference artifact is Hugging Face LayoutLM directory. ONNX export disabled by default for weak local GPUs.")
    print(f"Saved run to {rd}")

if __name__ == "__main__":
    main()
