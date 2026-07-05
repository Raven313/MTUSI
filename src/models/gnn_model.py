import torch
from torch import nn

class GraphSAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.lin = nn.Linear(in_dim * 2, out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, adj):
        deg = adj.sum(dim=-1, keepdim=True)
        deg = torch.clamp(deg, min=1.0)
        neigh = torch.matmul(adj, x) / deg
        combined = torch.cat([x, neigh], dim=-1)
        out = self.lin(combined)
        out = torch.relu(out)
        out = self.drop(out)
        return out

class GraphSAGEClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.layers = nn.ModuleList()
        current_dim = in_dim
        for _ in range(num_layers):
            self.layers.append(GraphSAGELayer(current_dim, hidden_dim, dropout))
            current_dim = hidden_dim
        self.out = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, adj):
        for layer in self.layers:
            x = layer(x, adj)
        return self.out(x)
