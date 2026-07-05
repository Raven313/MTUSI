from __future__ import annotations
import argparse, time
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification
from src.common.config import load_config
from src.common.device import print_device_banner
from src.common.io import read_json, write_json
from src.common.bbox import normalize_bbox
from src.common.paths import run_dir
from src.evaluation.metrics import classification_metrics
from src.export.universal_bundle import create_bundle


class LayoutLMv3Dataset(Dataset):
    def __init__(self, processed_dir, split, processor, labels, max_length=512):
        self.paths = sorted((Path(processed_dir) / "documents" / split).glob("*.json"))
        self.processor = processor
        self.labels = labels
        self.label2id = {l: i for i, l in enumerate(labels)}
        self.max_length = max_length

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        doc = read_json(self.paths[idx])
        img_path = Path(doc["image_path"])
        image = Image.open(img_path).convert("RGB")
        words = [w.get("text", "") or "" for w in doc.get("words", [])]
        boxes = [normalize_bbox(w.get("bbox", [0, 0, 0, 0]), doc["width"], doc["height"]) for w in doc.get("words", [])]
        word_labels = [self.label2id.get(w.get("label", "other"), self.label2id["other"]) for w in doc.get("words", [])]
        if not words:
            words, boxes, word_labels = [""], [[0, 0, 0, 0]], [self.label2id["other"]]
        enc = self.processor(
            image,
            words,
            boxes=boxes,
            word_labels=word_labels,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {k: v.squeeze(0) for k, v in enc.items()}


def evaluate(model, loader, device, labels):
    model.eval()
    y_true, y_pred = [], []
    total, toks = 0.0, 0
    with torch.no_grad():
        pbar = tqdm(loader, desc="eval layoutlmv3", leave=False)
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            t0 = time.perf_counter()
            out = model(**batch)
            total += time.perf_counter() - t0
            pred = out.logits.argmax(-1).detach().cpu()
            lab = batch["labels"].detach().cpu()
            mask = lab != -100
            y_true.extend(lab[mask].tolist())
            y_pred.extend(pred[mask].tolist())
            toks += int(mask.sum())
    m = classification_metrics(y_true, y_pred, labels)
    m["latency_ms_per_token"] = total / max(1, toks) * 1000
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    labels = cfg["labels"]
    device = print_device_banner(cfg.get("device", "auto"))
    rd = run_dir(cfg["runs_dir"], cfg["model_name"])

    processor = LayoutLMv3Processor.from_pretrained(cfg["base_model"], apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        cfg["base_model"],
        num_labels=len(labels),
        id2label={i: l for i, l in enumerate(labels)},
        label2id={l: i for i, l in enumerate(labels)},
    )
    if bool(cfg.get("freeze_base", False)):
        for p in model.layoutlmv3.parameters():
            p.requires_grad = False
    if bool(cfg.get("gradient_checkpointing", True)) and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
            print("[layoutlmv3] gradient checkpointing enabled")
        except (ValueError, NotImplementedError, AttributeError) as exc:
            print(f"[layoutlmv3] gradient checkpointing not supported by this model/version; continuing without it: {exc}")
    model.to(device)

    train_ds = LayoutLMv3Dataset(cfg["processed_dir"], "train", processor, labels, int(cfg.get("max_length", 512)))
    val_split = "val" if (Path(cfg["processed_dir"]) / "documents" / "val").exists() else "test"
    val_ds = LayoutLMv3Dataset(cfg["processed_dir"], val_split, processor, labels, int(cfg.get("max_length", 512)))
    train_loader = DataLoader(train_ds, batch_size=int(cfg.get("batch_size", 1)), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=int(cfg.get("batch_size", 1)), shuffle=False)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(cfg.get("learning_rate", 3e-5)), weight_decay=float(cfg.get("weight_decay", 0.01)))
    accum = int(cfg.get("gradient_accumulation_steps", 1))
    epochs = int(cfg.get("epochs", 10))
    best_f1 = -1.0
    best_dir = rd / "best_hf"
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        opt.zero_grad(set_to_none=True)
        pbar = tqdm(train_loader, desc=f"layoutlmv3 epoch {epoch}/{epochs}")
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / accum
            loss.backward()
            global_step += 1
            if global_step % accum == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
            raw_loss = float(loss.detach().cpu()) * accum
            losses.append(raw_loss)
            pbar.set_postfix(loss=f"{raw_loss:.4f}")
        if global_step % accum != 0:
            opt.step()
            opt.zero_grad(set_to_none=True)
        metrics = evaluate(model, val_loader, device, labels)
        metrics["epoch"] = epoch
        metrics["train_loss"] = sum(losses) / max(1, len(losses))
        print(f"[layoutlmv3] epoch {epoch}: macro_f1={metrics['macro_f1']:.4f} acc={metrics['accuracy']:.4f} loss={metrics['train_loss']:.4f}")
        write_json(rd / f"metrics_epoch_{epoch}.json", metrics)
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            model.save_pretrained(best_dir)
            processor.save_pretrained(best_dir)
            print(f"[layoutlmv3] new best: {best_f1:.4f} -> {best_dir}")

    model = LayoutLMv3ForTokenClassification.from_pretrained(best_dir).to(device)
    metrics = evaluate(model, val_loader, device, labels)
    write_json(rd / "metrics.json", metrics)
    create_bundle(
        cfg.get("exports_dir", f"exports/{cfg['model_name']}"),
        model_name=cfg["model_name"],
        architecture="LayoutLMv3",
        task="multimodal_token_classification",
        labels=labels,
        native_paths=[best_dir],
        onnx_path=None,
        preprocess={"max_length": cfg.get("max_length", 512), "bbox_scale": 1000, "image": True},
        metrics=metrics,
        runtime={"framework": "transformers", "device": device, "base_model": cfg["base_model"]},
        notes="Reference artifact is a Hugging Face LayoutLMv3 directory. ONNX export is intentionally disabled.",
    )
    print(f"[layoutlmv3] saved run to {rd}")


if __name__ == "__main__":
    main()
