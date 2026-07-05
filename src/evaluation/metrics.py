from __future__ import annotations
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score


def classification_metrics(y_true, y_pred, labels: list[str]) -> dict:
    ids = list(range(len(labels)))
    report = classification_report(y_true, y_pred, labels=ids, target_names=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=ids).tolist()
    macro = precision_recall_fscore_support(y_true, y_pred, labels=ids, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, labels=ids, average="weighted", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)) if y_true else 0.0,
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "classification_report": report,
        "confusion_matrix": cm,
    }


def relation_f1(gold_pairs: set[tuple], pred_pairs: set[tuple]) -> dict:
    tp = len(gold_pairs & pred_pairs)
    fp = len(pred_pairs - gold_pairs)
    fn = len(gold_pairs - pred_pairs)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2*p*r/(p+r) if p+r else 0.0
    return {"relation_precision": p, "relation_recall": r, "relation_f1": f1, "tp": tp, "fp": fp, "fn": fn}
