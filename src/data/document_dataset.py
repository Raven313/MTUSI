from __future__ import annotations
from pathlib import Path
from torch.utils.data import Dataset
from src.common.io import read_json


class EntityDataset(Dataset):
    def __init__(self, processed_dir: str | Path, split: str, labels: list[str]):
        self.processed_dir = Path(processed_dir)
        self.split = split
        self.labels = labels
        self.label2id = {l: i for i, l in enumerate(labels)}
        self.items = []
        for p in sorted((self.processed_dir / "documents" / split).glob("*.json")):
            doc = read_json(p)
            for ent in doc.get("entities", []):
                self.items.append({"doc": doc, "entity": ent})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class DocumentGraphDataset(Dataset):
    def __init__(self, processed_dir: str | Path, split: str, labels: list[str]):
        self.processed_dir = Path(processed_dir)
        self.split = split
        self.labels = labels
        self.label2id = {l: i for i, l in enumerate(labels)}
        self.docs = [read_json(p) for p in sorted((self.processed_dir / "documents" / split).glob("*.json"))]

    def __len__(self):
        return len(self.docs)

    def __getitem__(self, idx):
        return self.docs[idx]
