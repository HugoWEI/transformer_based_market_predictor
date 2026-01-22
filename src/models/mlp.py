import torch
import torch.nn as nn

class MLPClassifier(nn.Module):
    """
    Baseline: flatten (T,F) -> MLP -> 3 classes
    """
    def __init__(self, T: int, F: int, hidden: int = 512, dropout: float = 0.2, num_classes: int = 3):
        super().__init__()
        in_dim = T * F
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,T,F)
        x = x.flatten(1)  # (B, T*F)
        return self.net(x)
