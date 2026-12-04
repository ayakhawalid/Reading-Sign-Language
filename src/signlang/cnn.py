"""Stage 3: the fixed CNN from the course PDF, plain PyTorch (decision D-3).

Conv(1->16, 3x3) -> ReLU -> MaxPool 2x2 -> Conv(16->32, 3x3) -> ReLU -> MaxPool 2x2
-> Flatten -> Linear(1568 -> 24). No dropout, no batch norm, no augmentation.
Early stopping on validation loss is the only device against overfitting.
"""

import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import LETTERS

N_CLASSES = len(LETTERS)
N_FEATURES = 32 * 7 * 7


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(N_FEATURES, N_CLASSES)

    def features(self, x):
        """(n, 1, 28, 28) -> (n, 1568): what the CNN sees before the last layer."""
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        return x.flatten(1)

    def forward(self, x):
        """Logits; the softmax lives in the cross-entropy loss."""
        return self.fc(self.features(x))


def as_tensor_images(X):
    """(n, 784), (n, 28, 28) or (n, 1, 28, 28) array -> float32 tensor (n, 1, 28, 28)."""
    X = np.asarray(X, dtype=np.float32)
    return torch.from_numpy(X.reshape(-1, 1, 28, 28).copy())


def count_parameters(model):
    """Per-layer trainable parameter counts (weights + biases) and the total."""
    rows = []
    for name, module in model.named_children():
        n = sum(p.numel() for p in module.parameters() if p.requires_grad)
        if n:
            rows.append((name, n))
    return rows, sum(n for _, n in rows)


@torch.no_grad()
def _evaluate(model, X, y, loss_fn, batch_size=1024):
    """Mean loss and accuracy of `model` on tensors X, y, without updating weights."""
    model.eval()
    total_loss, correct = 0.0, 0
    for i in range(0, len(X), batch_size):
        logits = model(X[i:i + batch_size])
        yb = y[i:i + batch_size]
        total_loss += loss_fn(logits, yb).item() * len(yb)
        correct += (logits.argmax(1) == yb).sum().item()
    return total_loss / len(X), correct / len(X)


def train(model, Xtr, ytr, Xva, yva, max_epochs=30, batch_size=128, lr=1e-3,
          patience=5, seed=42, device="cpu", verbose=True):
    """Adam + cross-entropy with mini-batches; early stopping on validation loss.

    After each epoch, loss and accuracy are computed on the full training and
    validation sets in eval mode. Training stops when validation loss has not
    improved for `patience` epochs; the weights of the best epoch are restored.
    Returns a DataFrame with columns epoch, train_loss, train_acc, val_loss,
    val_acc, seconds (time of the epoch's weight updates); `history.attrs`
    holds best_epoch, epochs_run and stopped_early.
    """
    model.to(device)
    Xtr_t, Xva_t = as_tensor_images(Xtr).to(device), as_tensor_images(Xva).to(device)
    ytr_t = torch.as_tensor(np.asarray(ytr), dtype=torch.long, device=device)
    yva_t = torch.as_tensor(np.asarray(yva), dtype=torch.long, device=device)

    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    rows, best_loss, best_epoch, best_state, bad = [], np.inf, 0, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        start = time.perf_counter()
        order = torch.randperm(len(Xtr_t), generator=gen).to(device)
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        seconds = time.perf_counter() - start

        tr_loss, tr_acc = _evaluate(model, Xtr_t, ytr_t, loss_fn)
        va_loss, va_acc = _evaluate(model, Xva_t, yva_t, loss_fn)
        rows.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                     "val_loss": va_loss, "val_acc": va_acc, "seconds": seconds})
        if verbose:
            print(f"epoch {epoch:2d}  train loss {tr_loss:.4f}  val loss {va_loss:.4f}  "
                  f"({seconds:.1f} s)")

        if va_loss < best_loss:
            best_loss, best_epoch, bad = va_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    history = pd.DataFrame(rows)
    history.attrs.update(best_epoch=best_epoch, epochs_run=len(rows),
                         stopped_early=len(rows) < max_epochs)
    return history


@torch.no_grad()
def predict_proba(model, X, batch_size=1024):
    """Class probabilities, shape (n, 24)."""
    model.eval()
    Xt = as_tensor_images(X)
    out = [F.softmax(model(Xt[i:i + batch_size]), dim=1) for i in range(0, len(Xt), batch_size)]
    return torch.cat(out).numpy()


def predict(model, X, batch_size=1024):
    """Predicted labels 0-23."""
    return predict_proba(model, X, batch_size).argmax(1)


@torch.no_grad()
def extract_features(model, X, batch_size=1024):
    """The 1568 features before the last layer, as a numpy array (n, 1568)."""
    model.eval()
    Xt = as_tensor_images(X)
    out = [model.features(Xt[i:i + batch_size]) for i in range(0, len(Xt), batch_size)]
    return torch.cat(out).numpy()


def save(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return path


def load(path):
    model = SmallCNN()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model
