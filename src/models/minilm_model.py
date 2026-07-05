import torch
from torch import nn

class MiniLMBBoxClassifier(nn.Module):
    def __init__(self, encoder, encoder_hidden_dim: int, bbox_dim: int = 9, num_labels: int = 4, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Sequential(
            nn.Linear(encoder_hidden_dim + bbox_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels)
        )

    def forward(self, input_ids, attention_mask, bbox_features, **kwargs):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = outputs.last_hidden_state[:, 0, :]
        x = torch.cat([cls_emb, bbox_features], dim=-1)
        logits = self.classifier(x)
        return logits
