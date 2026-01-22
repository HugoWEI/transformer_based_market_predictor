import torch
import torch.nn as nn

class TransformerClassifier(nn.Module):
    def __init__(
        self,
        F: int,
        T: int = 100,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        num_classes: int = 3,
    ):
        super().__init__()
        self.in_proj = nn.Linear(F, d_model)

        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, T + 1, d_model))  # +1 for CLS

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=False,   # avoid warning + often more stable
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,T,F)
        B, T, _ = x.shape
        h = self.in_proj(x)  # (B,T,d_model)

        cls = self.cls.expand(B, -1, -1)   # (B,1,d_model)
        h = torch.cat([cls, h], dim=1)     # (B,T+1,d_model)
        h = h + self.pos[:, :T+1, :]       # add positional embeddings

        h = self.encoder(h)                # (B,T+1,d_model)
        h = self.norm(h[:, 0, :])          # CLS token
        return self.head(h)
    