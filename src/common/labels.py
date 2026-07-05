LABELS = ["question", "answer", "header", "other"]
LABEL2ID = {v: i for i, v in enumerate(LABELS)}
ID2LABEL = {i: v for v, i in LABEL2ID.items()}


def label_maps(labels=None):
    labels = labels or LABELS
    label2id = {v: i for i, v in enumerate(labels)}
    id2label = {i: v for v, i in label2id.items()}
    return label2id, id2label
