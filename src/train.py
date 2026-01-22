import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

from src.models.mlp import MLPClassifier
from src.models.transformer import TransformerClassifier


class LOBWindowDataset(Dataset):
    def __init__(self, Xw: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(Xw).float()   # (N,T,F)
        self.y = torch.from_numpy(y).long()     # (N,)
    def __len__(self):
        return self.X.shape[0]
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    ys, ps = [], []
    for X, y in loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(X)
        pred = torch.argmax(logits, dim=1)
        ys.append(y.cpu().numpy())
        ps.append(pred.cpu().numpy())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    return acc, macro_f1, cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data_np")
    ap.add_argument("--model", type=str, choices=["mlp", "transformer"], default="mlp")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)

    # transformer knobs
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--num_layers", type=int, default=3)

    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    data_dir = Path(args.data_dir)
    Xw_train = np.load(data_dir / "Xw_train.npy")
    yw_train = np.load(data_dir / "yw_train.npy")
    Xw_test = np.load(data_dir / "Xw_test.npy")
    yw_test = np.load(data_dir / "yw_test.npy")

    assert Xw_train.ndim == 3, f"Expected (N,T,F) got {Xw_train.shape}"
    N, T, F = Xw_train.shape
    print("Train:", Xw_train.shape, yw_train.shape)
    print("Test :", Xw_test.shape, yw_test.shape)

    # class weights (inverse frequency)
    counts = np.bincount(yw_train, minlength=3)
    weights = counts.sum() / (3.0 * counts)
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
    print("Class counts:", counts, "Class weights:", weights)

    train_ds = LOBWindowDataset(Xw_train, yw_train)
    test_ds = LOBWindowDataset(Xw_test, yw_test)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    if args.model == "mlp":
        model = MLPClassifier(T=T, F=F).to(device)
    else:
        model = TransformerClassifier(F=F, T=T, d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers).to(device)


    loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    out_dir = Path("results")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_f1 = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for X, y in train_loader:
            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            logits = model(X)
            loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item() * X.size(0)

        train_loss = running / len(train_ds)
        acc, macro_f1, cm = evaluate(model, test_loader, device)
        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | test_acc={acc:.4f} | test_macroF1={macro_f1:.4f}")

        history.append({"epoch": epoch, "train_loss": float(train_loss), "test_acc": float(acc), "test_macro_f1": float(macro_f1)})

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            ckpt_path = ckpt_dir / f"best_{args.model}.pt"
            torch.save(
                {
                    "model": args.model,
                    "state_dict": model.state_dict(),
                    "T": T,
                    "F": F,
                    "args": vars(args),
                },
                ckpt_path,
            )
            # Save confusion matrix for best model
            with open(out_dir / f"best_{args.model}_cm.json", "w") as f:
                json.dump({"cm": cm.tolist()}, f, indent=2)

    with open(out_dir / f"history_{args.model}.json", "w") as f:
        json.dump(history, f, indent=2)

    print("Best macro-F1:", best_f1)
    print("Saved:", out_dir / f"history_{args.model}.json")
    print("Checkpoint:", ckpt_dir / f"best_{args.model}.pt")


if __name__ == "__main__":
    main()
