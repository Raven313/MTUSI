from __future__ import annotations
import argparse, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from torch import nn
from transformers import AutoTokenizer, AutoModel
from src.common.config import load_config
from src.common.device import print_device_banner
from src.common.paths import run_dir
from src.common.io import write_json
from src.common.bbox import bbox_features
from src.data.document_dataset import EntityDataset
from src.models.minilm_model import MiniLMBBoxClassifier
from src.evaluation.metrics import classification_metrics
from src.export.universal_bundle import create_bundle


def collate(batch, tokenizer, label2id, max_length):
    texts = [x["entity"].get("text", "") or "" for x in batch]
    toks = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    feats, y = [], []
    for x in batch:
        doc, ent = x["doc"], x["entity"]
        feats.append(bbox_features(ent["bbox"], doc["width"], doc["height"]))
        y.append(label2id.get(ent.get("label", "other"), label2id["other"]))
    toks["bbox_features"] = torch.tensor(feats, dtype=torch.float32)
    toks["labels"] = torch.tensor(y, dtype=torch.long)
    return toks


def evaluate(model, loader, device, labels):
    model.eval()
    y_true, y_pred = [], []
    total_time = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            labels_t = batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            t0 = time.perf_counter()
            logits = model(**batch)
            total_time += time.perf_counter() - t0
            pred = logits.argmax(dim=-1).cpu().tolist()
            y_true.extend(labels_t.tolist())
            y_pred.extend(pred)
            n += len(pred)
    m = classification_metrics(y_true, y_pred, labels)
    m["latency_ms_per_entity"] = total_time / max(1, n) * 1000
    return m, y_true, y_pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    labels = cfg["labels"]
    label2id = {l: i for i, l in enumerate(labels)}
    device = print_device_banner(cfg.get("device", "auto"))
    rd = run_dir(cfg["runs_dir"], cfg["model_name"])

    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    encoder = AutoModel.from_pretrained(cfg["base_model"])
    hidden = encoder.config.hidden_size
    model = MiniLMBBoxClassifier(encoder, hidden, 9, len(labels), cfg.get("hidden_dim", 256), cfg.get("dropout", 0.1))

    if cfg.get("freeze_encoder", True):
        for p in model.encoder.parameters():
            p.requires_grad = False

    model.to(device)
    train_ds = EntityDataset(cfg["processed_dir"], "train", labels)
    val_split = "val" if (Path(cfg["processed_dir"]) / "documents" / "val").exists() else "test"
    val_ds = EntityDataset(cfg["processed_dir"], val_split, labels)
    train_loader = DataLoader(train_ds, batch_size=cfg.get("batch_size", 8), shuffle=True, collate_fn=lambda b: collate(b, tokenizer, label2id, cfg.get("max_length", 64)))
    val_loader = DataLoader(val_ds, batch_size=cfg.get("batch_size", 8), shuffle=False, collate_fn=lambda b: collate(b, tokenizer, label2id, cfg.get("max_length", 64)))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(cfg.get("learning_rate", 2e-4)))
    loss_fn = nn.CrossEntropyLoss()

    best_f1 = -1.0
    best_path = rd / "best.pt"
    for epoch in range(1, int(cfg.get("epochs", 5)) + 1):
        model.train()
        losses = []
        epochs = int(cfg.get("epochs", 5))
        pbar = tqdm(train_loader, desc=f"{cfg['model_name']} epoch {epoch}/{epochs}")
        for batch in pbar:
            y = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step(); opt.zero_grad()
            loss_value = float(loss.detach().cpu())
            losses.append(loss_value)
            pbar.set_postfix(loss=f"{loss_value:.4f}")
        metrics, _, _ = evaluate(model, val_loader, device, labels)
        metrics["epoch"] = epoch
        metrics["train_loss"] = sum(losses) / max(1, len(losses))
        print(f"[{cfg['model_name']}] epoch {epoch}: macro_f1={metrics['macro_f1']:.4f} acc={metrics['accuracy']:.4f} loss={metrics['train_loss']:.4f}")
        write_json(rd / f"metrics_epoch_{epoch}.json", metrics)
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            torch.save({"model_state": model.state_dict(), "cfg": cfg, "labels": labels}, best_path)

    # final eval
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    metrics, _, _ = evaluate(model, val_loader, device, labels)
    write_json(rd / "metrics.json", metrics)
    tokenizer.save_pretrained(rd / "tokenizer")
    model.encoder.save_pretrained(rd / "encoder")

    onnx_path = None
    if cfg.get("export_onnx", True):
        try:
            model.eval()
            sample = next(iter(val_loader))
            sample.pop("labels")
            sample = {k: v.to(device) for k, v in sample.items()}
            onnx_path = rd / "model.onnx"
            torch.onnx.export(
                model, (sample["input_ids"], sample["attention_mask"], sample["bbox_features"]), onnx_path,
                input_names=["input_ids", "attention_mask", "bbox_features"], output_names=["logits"],
                dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "bbox_features": {0: "batch"}, "logits": {0: "batch"}},
                opset_version=17,
            )
        except Exception as e:
            print(f"[WARN] ONNX export failed: {e}")

    create_bundle(cfg.get("exports_dir", f"exports/{cfg['model_name']}"), model_name=cfg["model_name"], architecture=cfg.get("architecture_name", "TextTransformer+bbox"), task="entity_classification", labels=labels, native_paths=[best_path, rd / "tokenizer", rd / "encoder"], onnx_path=onnx_path, preprocess={"max_length": cfg.get("max_length", 64), "bbox_features": True}, metrics=metrics, runtime={"framework": "pytorch+transformers"})
    print(f"Saved run to {rd}")

if __name__ == "__main__":
    main()
