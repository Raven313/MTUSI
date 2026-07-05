from __future__ import annotations
import argparse, time
from pathlib import Path
import torch
from torch import nn
from src.common.config import load_config
from src.common.device import print_device_banner
from src.common.paths import run_dir
from src.common.io import write_json
from src.data.document_dataset import DocumentGraphDataset
from src.features.graph import graph_tensors
from src.models.gnn_model import GraphSAGEClassifier
from src.evaluation.metrics import classification_metrics
from src.export.universal_bundle import create_bundle
from tqdm.auto import tqdm


def eval_model(model, ds, labels, device, k):
    model.eval()
    y_true, y_pred = [], []
    total_time, nodes = 0.0, 0
    with torch.no_grad():
        for doc in ds:
            x, adj, y = graph_tensors(doc, labels, k=k)
            if x.shape[0] == 0:
                continue
            x, adj = x.to(device), adj.to(device)
            t0 = time.perf_counter()
            logits = model(x, adj)
            total_time += time.perf_counter() - t0
            pred = logits.argmax(dim=-1).cpu().tolist()
            y_true.extend(y.tolist())
            y_pred.extend(pred)
            nodes += len(pred)
    m = classification_metrics(y_true, y_pred, labels)
    m["latency_ms_per_entity"] = total_time / max(1, nodes) * 1000
    return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); args = ap.parse_args()
    cfg = load_config(args.config)
    labels = cfg["labels"]
    device = print_device_banner(cfg.get("device", "auto"))
    rd = run_dir(cfg["runs_dir"], cfg["model_name"])
    train_ds = DocumentGraphDataset(cfg["processed_dir"], "train", labels)
    val_split = "val" if (Path(cfg["processed_dir"]) / "documents" / "val").exists() else "test"
    val_ds = DocumentGraphDataset(cfg["processed_dir"], val_split, labels)

    # infer feature dim from first non-empty doc
    in_dim = None
    for doc in train_ds:
        x, _, _ = graph_tensors(doc, labels, k=cfg.get("k_neighbors", 4))
        if x.shape[0] > 0:
            in_dim = x.shape[1]
            break
    if in_dim is None:
        raise RuntimeError("No graph nodes found. Did you run prepare_funsd?")

    model = GraphSAGEClassifier(in_dim, cfg.get("hidden_dim", 96), len(labels), cfg.get("num_layers", 2), cfg.get("dropout", 0.2)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("learning_rate", 1e-3)))
    loss_fn = nn.CrossEntropyLoss()
    best_f1, best_path = -1.0, rd / "best.pt"

    epochs = int(cfg.get("epochs", 50))
    for epoch in range(1, epochs + 1):
        model.train(); losses=[]
        pbar = tqdm(train_ds, desc=f"gnn epoch {epoch}/{epochs}", leave=False)
        for doc in pbar:
            x, adj, y = graph_tensors(doc, labels, k=cfg.get("k_neighbors", 4))
            if x.shape[0] == 0:
                continue
            x, adj, y = x.to(device), adj.to(device), y.to(device)
            logits = model(x, adj)
            loss = loss_fn(logits, y)
            loss.backward(); opt.step(); opt.zero_grad()
            loss_value = float(loss.detach().cpu())
            losses.append(loss_value)
            pbar.set_postfix(loss=f"{loss_value:.4f}")
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            metrics = eval_model(model, val_ds, labels, device, cfg.get("k_neighbors", 4))
            metrics["epoch"] = epoch; metrics["train_loss"] = sum(losses)/max(1,len(losses))
            print(f"[gnn] epoch {epoch}: macro_f1={metrics['macro_f1']:.4f} acc={metrics['accuracy']:.4f} loss={metrics['train_loss']:.4f}")
            write_json(rd / f"metrics_epoch_{epoch}.json", metrics)
            if metrics["macro_f1"] > best_f1:
                best_f1 = metrics["macro_f1"]
                torch.save({"model_state": model.state_dict(), "cfg": cfg, "labels": labels, "in_dim": in_dim}, best_path)

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    metrics = eval_model(model, val_ds, labels, device, cfg.get("k_neighbors", 4))
    write_json(rd / "metrics.json", metrics)

    onnx_path = None
    if cfg.get("export_onnx", True):
        try:
            for doc in val_ds:
                x, adj, _ = graph_tensors(doc, labels, k=cfg.get("k_neighbors", 4))
                if x.shape[0] > 0:
                    break
            x, adj = x.to(device), adj.to(device)
            onnx_path = rd / "model.onnx"
            torch.onnx.export(model, (x, adj), onnx_path, input_names=["x", "adj"], output_names=["logits"], dynamic_axes={"x": {0: "nodes"}, "adj": {0: "nodes", 1: "nodes"}, "logits": {0: "nodes"}}, opset_version=17)
        except Exception as e:
            print(f"[WARN] ONNX export failed: {e}")

    create_bundle(cfg.get("exports_dir", f"exports/{cfg['model_name']}"), model_name=cfg["model_name"], architecture="GraphSAGE", task="entity_classification", labels=labels, native_paths=[best_path], onnx_path=onnx_path, preprocess={"k_neighbors": cfg.get("k_neighbors", 4), "feature_dim": in_dim}, metrics=metrics, runtime={"framework": "pytorch"}, notes="ONNX graph model uses dynamic node axis; native PyTorch checkpoint is the reference artifact.")
    print(f"Saved run to {rd}")

if __name__ == "__main__":
    main()
