"""Train the CNN of the live camera demo.

Same architecture as Stage 3 (`signlang.cnn.SmallCNN`). It is trained from scratch
by default, which did better on the validation signer than starting from the
Stage 3 weights (`--init stage3`). Unlike Stage 3, this training uses outside
datasets and augmentation, so the model is for the demo only: it is saved as
`models/demo_cnn.pt`, and `models/stage3_cnn.pt` is only read.

The epoch is chosen on Surrey signer E, who is not in the training data. The test
images and our own photos are only used after training, never to choose settings.

    python demo/train_demo_cnn.py
"""

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from signlang import cnn
from signlang.data import LETTERS, load_test
from signlang.seed import set_seed
from tools.prepare_own_hands import load_own_hands

DATA = ROOT / "data" / "demo" / "demo_data.npz"
MODELS = ROOT / "models"


def to_input(X):
    """(n, 64, 64) uint8 tensor -> (n, 1, 28, 28) float in [0, 1], area averaging."""
    return F.interpolate(X[:, None].float() / 255.0, size=(28, 28), mode="area")


def augment(X, gen, strength=1.0):
    """Random webcam-like changes to a (n, 64, 64) uint8 batch -> (n, 1, 28, 28).

    Mirror (either hand, flipped previews), rotation up to 15 degrees, zoom,
    shift, uneven light, contrast, brightness and a little noise. `strength` scales
    every change except the mirroring.
    """
    n = len(X)

    def u(low, high, neutral=0.0):
        value = torch.rand(n, generator=gen) * (high - low) + low
        return neutral + strength * (value - neutral)

    angle, zoom = u(-15, 15) * math.pi / 180, u(0.8, 1.25, 1.0)
    flip = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle) * zoom, torch.sin(angle) * zoom
    theta = torch.stack([torch.stack([cos * flip, -sin, u(-0.2, 0.2)], 1),
                         torch.stack([sin * flip, cos, u(-0.2, 0.2)], 1)], 1)
    grid = F.affine_grid(theta, (n, 1, 64, 64), align_corners=False)
    out = F.grid_sample(X[:, None].float() / 255.0, grid, padding_mode="border", align_corners=False)
    out = F.interpolate(out, size=(28, 28), mode="area")

    ramp = torch.linspace(-1, 1, 28)
    light = u(-0.15, 0.15)[:, None, None] * ramp[None, None, :] + u(-0.15, 0.15)[:, None, None] * ramp[None, :, None]
    mean = out.mean((2, 3), keepdim=True)
    out = (out - mean) * u(0.6, 1.4, 1.0)[:, None, None, None] + mean + u(-0.2, 0.2)[:, None, None, None]
    out = out + light[:, None] + 0.02 * strength * torch.randn(out.shape, generator=gen)
    return out.clamp(0, 1)


def scores(model, X, y):
    """Accuracy, top-3 accuracy and mean cross-entropy."""
    P = cnn.predict_proba(model, X)
    y = np.asarray(y)
    top3 = (np.argsort(-P, axis=1)[:, :3] == y[:, None]).any(1).mean()
    loss = -np.log(P[np.arange(len(y)), y] + 1e-12).mean()
    return float((P.argmax(1) == y).mean()), float(top3), float(loss)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--limit", type=int, default=None, help="smoke test on this many training images")
    parser.add_argument("--init", choices=["stage3", "scratch"], default="scratch", help="starting weights")
    parser.add_argument("--strength", type=float, default=0.5, help="augmentation strength")
    parser.add_argument("--tune", action="store_true", help="validation only: save nothing, skip the test images")
    args = parser.parse_args()

    set_seed(42)
    gen = torch.Generator().manual_seed(42)
    data = np.load(DATA)
    Xtr, ytr = torch.from_numpy(data["X_train"]), torch.from_numpy(data["y_train"]).long()
    if args.limit:
        keep = torch.randperm(len(Xtr), generator=gen)[:args.limit]
        Xtr, ytr = Xtr[keep], ytr[keep]
    Xva, yva = to_input(torch.from_numpy(data["X_val"])).numpy(), data["y_val"]

    start_model = cnn.load(MODELS / "stage3_cnn.pt")
    model = copy.deepcopy(start_model) if args.init == "stage3" else cnn.SmallCNN()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps = args.epochs * math.ceil(len(Xtr) / args.batch_size)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    acc, top3, loss = scores(model, Xva, yva)
    print(f"{len(Xtr)} training images; before training: val acc {acc:.3f}, loss {loss:.3f}", flush=True)
    best = {"loss": loss, "epoch": 0, "state": copy.deepcopy(model.state_dict())}
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total = time.perf_counter(), 0.0
        for idx in torch.randperm(len(Xtr), generator=gen).split(args.batch_size):
            opt.zero_grad()
            batch_loss = F.cross_entropy(model(augment(Xtr[idx], gen, args.strength)), ytr[idx])
            batch_loss.backward()
            opt.step()
            schedule.step()
            total += batch_loss.item() * len(idx)
        acc, top3, loss = scores(model, Xva, yva)
        history.append({"epoch": epoch, "train_loss": total / len(Xtr), "val_loss": loss,
                        "val_acc": acc, "val_top3": top3})
        print(f"epoch {epoch:2d}  train loss {total / len(Xtr):.3f}  val loss {loss:.3f}  "
              f"val acc {acc:.3f}  top 3 {top3:.3f}  ({time.perf_counter() - start:.0f} s)", flush=True)
        if loss < best["loss"]:
            best = {"loss": loss, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
    model.load_state_dict(best["state"])
    print("best epoch:", best["epoch"], f"val loss {best['loss']:.3f}")
    if args.limit or args.tune:
        print("nothing saved, test images not used")
        return

    cnn.save(model, MODELS / "demo_cnn.pt")
    X_own, y_own, names = load_own_hands(LETTERS)
    X_mnist, y_mnist = load_test()
    sets = {"Surrey signer E (validation)": (Xva, yva),
            "danrasband (test)": (to_input(torch.from_numpy(data["X_test"])).numpy(), data["y_test"]),
            "own photos (test)": (X_own, y_own),
            "Sign Language MNIST test": (X_mnist, y_mnist)}
    results = {}
    print(f"\n{'':30s} {'n':>5s}  {'Stage 3 acc/top3':>17s}  {'demo acc/top3':>15s}")
    for name, (X, y) in sets.items():
        before, after = scores(start_model, X, y), scores(model, X, y)
        results[name] = {"n": len(y), "stage3": before[:2], "demo": after[:2]}
        print(f"{name:30s} {len(y):5d}  {before[0]:8.3f} / {before[1]:.3f}  {after[0]:7.3f} / {after[1]:.3f}")
    pred = cnn.predict(model, X_own)
    print("own photos:", ", ".join(f"{n}->{LETTERS[p]}" for n, p in zip(names, pred)))
    (MODELS / "demo_cnn.json").write_text(json.dumps(
        {"best_epoch": best["epoch"], "args": vars(args), "history": history, "results": results},
        indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
