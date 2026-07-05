from __future__ import annotations
import numpy as np
from src.features.entity_features import build_feature_matrix


def centers(doc: dict) -> np.ndarray:
    out = []
    for e in doc.get("entities", []):
        x0, y0, x1, y1 = e.get("bbox", [0,0,0,0])
        out.append([(x0 + x1) / 2, (y0 + y1) / 2])
    return np.asarray(out, dtype="float32")


def adjacency_knn(doc: dict, k: int = 4) -> np.ndarray:
    c = centers(doc)
    n = len(c)
    adj = np.zeros((n, n), dtype="float32")
    if n <= 1:
        return adj
    dist = ((c[:, None, :] - c[None, :, :]) ** 2).sum(axis=-1)
    for i in range(n):
        order = np.argsort(dist[i])
        for j in order[1:k+1]:
            adj[i, j] = 1.0
            adj[j, i] = 1.0
    return adj


def graph_tensors(doc: dict, labels: list[str], k: int = 4):
    import torch
    label2id = {l: i for i, l in enumerate(labels)}
    x = torch.tensor(build_feature_matrix(doc), dtype=torch.float32)
    adj = torch.tensor(adjacency_knn(doc, k=k), dtype=torch.float32)
    y = torch.tensor([label2id.get(e.get("label", "other"), label2id["other"]) for e in doc.get("entities", [])], dtype=torch.long)
    return x, adj, y
