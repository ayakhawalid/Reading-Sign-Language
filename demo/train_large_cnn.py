"""Train the larger demo CNN on the hand crops from `prepare_crops.py`.

Uses the graphics card if PyTorch can. The epoch is chosen on two people who are
not in the training data (Surrey signer E and grassknoted), each counting equally.
The test images are only used at the end, and only without `--tune`.

Progress is saved after every epoch; running the same command again continues from
there. While the file `data/demo/PAUSE` exists, training waits and frees the graphics
memory; delete the file to go on.

    python demo/train_large_cnn.py
    python demo/train_large_cnn.py --arch resnet18 --lr 5e-4 --input-size 112 --name demo_resnet18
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
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "demo")]

from network import INPUT_SIZE, DemoCNN, ResNet, resize, save
from signlang.data import LETTERS
from signlang.seed import set_seed

DATA = ROOT / "data" / "demo" / "crops.npz"
MODELS = ROOT / "models"
PAUSE = ROOT / "data" / "demo" / "PAUSE"
# Share of each epoch drawn from every source, so that the largest does not dominate.
SOURCE_WEIGHT = {"surrey": 0.36, "debashishsau": 0.26, "signn": 0.20, "kapillondhe": 0.08,
                 "ruslanbredun": 0.05, "ayuraj": 0.05}


def to_input(X, size=INPUT_SIZE):
    """(n, 96, 96) uint8 -> (n, 1, size, size) float in [0, 1]."""
    return resize(X[:, None].float() / 255, size)


def augment(X, size=INPUT_SIZE):
    """Random mirroring, rotation, zoom, shift, light, contrast, blur, noise and a
    covered patch, on the GPU."""
    n, device = len(X), X.device

    def u(low, high, *shape):
        return torch.rand(n, *shape, device=device) * (high - low) + low

    angle, zoom = u(-20, 20) * math.pi / 180, u(0.85, 1.25)
    flip = torch.where(u(0, 1) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle) * zoom, torch.sin(angle) * zoom
    theta = torch.stack([torch.stack([cos * flip, -sin, u(-0.15, 0.15)], 1),
                         torch.stack([sin * flip, cos, u(-0.15, 0.15)], 1)], 1)
    grid = F.affine_grid(theta, (n, 1, size, size), align_corners=False)
    out = F.grid_sample(X[:, None].float() / 255, grid, padding_mode="border", align_corners=False)

    blurred = F.avg_pool2d(F.pad(out, (1, 1, 1, 1), mode="replicate"), 3, 1)
    out = torch.lerp(out, blurred, (u(-1, 1, 1, 1, 1)).clamp(0, 1))
    ramp = torch.linspace(-1, 1, size, device=device)
    light = u(-0.15, 0.15, 1, 1, 1) * ramp + u(-0.15, 0.15, 1, 1, 1) * ramp[:, None]
    mean = out.mean((2, 3), keepdim=True)
    out = (out - mean) * u(0.6, 1.5, 1, 1, 1) + mean + u(-0.2, 0.2, 1, 1, 1) + light
    out = out + u(0, 0.04, 1, 1, 1) * torch.randn_like(out)

    pos = torch.arange(size, device=device)
    half = u(0, size / 8, 1)
    in_x = (pos - u(0, size, 1)).abs() < half
    in_y = (pos - u(0, size, 1)).abs() < half
    patch = (in_x[:, None, :] & in_y[:, :, None] & (u(0, 1, 1, 1) < 0.25))[:, None]
    return torch.where(patch, u(0, 1, 1, 1, 1), out).clamp(0, 1)


@torch.no_grad()
def predict_proba(model, X, batch=512):
    """Probabilities averaged over the image and its mirror image."""
    model.eval()
    out = []
    for part in X.split(batch):
        x = to_input(part, model.input_size)
        out.append((F.softmax(model(x), 1) + F.softmax(model(x.flip(3)), 1)) / 2)
    return torch.cat(out).cpu().numpy()


def scores(model, X, y, found):
    """Accuracy, top-3 accuracy and loss; an image without a detected hand is wrong."""
    P = predict_proba(model, X)
    top3 = (np.argsort(-P, 1)[:, :3] == y[:, None]).any(1) & found
    loss = -np.log(P[np.arange(len(y)), y] + 1e-9)[found].mean()
    return float(((P.argmax(1) == y) & found).mean()), float(top3.mean()), float(loss)


def move(model, opt, device):
    """Move the weights and the optimiser state in place."""
    model.to(device)
    for state in opt.state.values():
        for k, v in state.items():
            if torch.is_tensor(v) and v.dim() > 0:
                state[k] = v.to(device)


def wait_if_paused(model, opt, Xtr, device):
    """Wait while the PAUSE file exists, with everything large off the graphics card."""
    if not PAUSE.exists():
        return Xtr
    print("paused", flush=True)
    opt.zero_grad()
    Xtr = Xtr.cpu()
    move(model, opt, "cpu")
    if device == "cuda":
        torch.cuda.empty_cache()
    while PAUSE.exists():
        time.sleep(2)
    move(model, opt, device)
    print("continuing", flush=True)
    return Xtr.to(device)


def rng_state(device):
    return {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if device == "cuda" else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--epoch-size", type=int, default=80000, help="images drawn per epoch")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--arch", choices=("ours", "resnet18"), default="ours")
    parser.add_argument("--input-size", type=int, default=INPUT_SIZE)
    parser.add_argument("--name", default="demo_cnn_large", help="file name in models/")
    parser.add_argument("--pooling", choices=("single", "multi"), default="single")
    parser.add_argument("--tune", action="store_true", help="validation only: save no model, skip the test images")
    args = parser.parse_args()
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True

    data = dict(np.load(args.data))
    split, source, found = data["split"], data["source"], data["found"]
    train = split == "train"
    Xtr = torch.from_numpy(data["X"][train]).to(device)
    ytr = torch.from_numpy(data["y"][train]).long().to(device)
    # Equal chance for every letter within a source; sources mixed by SOURCE_WEIGHT.
    weight = np.zeros(train.sum())
    for s in np.unique(source[train]):
        for k in range(len(LETTERS)):
            m = (source[train] == s) & (data["y"][train] == k)
            if m.any():
                weight[m] = SOURCE_WEIGHT[s] / m.sum()
    weight = torch.from_numpy(weight)

    def subset(name):
        m = source == name
        return torch.from_numpy(data["X"][m]).to(device), data["y"][m], found[m]

    val = {name: subset(name) for name in ("surrey_E", "grassknoted")}
    if args.arch == "resnet18":
        model = ResNet(pretrained=True, input_size=args.input_size)
    else:
        model = DemoCNN(width=args.width, pooling=args.pooling, input_size=args.input_size)
    model = model.to(device)
    print(f"{device}; {len(Xtr)} training images; {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * math.ceil(args.epoch_size / args.batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.15)
    best, history, first = {"score": -1.0}, [], 1
    checkpoint = MODELS / f"{args.name}{'_tune' if args.tune else ''}_checkpoint.pt"
    settings = {k: str(v) for k, v in vars(args).items()}
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["settings"] != settings:
            sys.exit(f"{checkpoint} belongs to a run with other settings; use another --name or move it away")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        schedule.load_state_dict(saved["schedule"])
        best, history, first = saved["best"], saved["history"], len(saved["history"]) + 1
        torch.set_rng_state(saved["rng"]["cpu"])
        if device == "cuda" and saved["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state(saved["rng"]["cuda"])
        print(f"continuing after epoch {first - 1}", flush=True)
    for epoch in range(first, args.epochs + 1):
        model.train()
        start, total = time.perf_counter(), 0.0
        order = torch.multinomial(weight, args.epoch_size, replacement=True).to(device)
        for idx in order.split(args.batch_size):
            Xtr = wait_if_paused(model, opt, Xtr, device)
            opt.zero_grad()
            # Full precision on purpose: half precision gives NaN on GTX 16xx cards.
            loss = F.cross_entropy(model(augment(Xtr[idx], args.input_size)), ytr[idx], label_smoothing=0.05)
            loss.backward()
            opt.step()
            schedule.step()
            total += loss.detach() * len(idx)
        result = {name: scores(model, *v) for name, v in val.items()}
        score = float(np.mean([r[0] for r in result.values()]))
        history.append({"epoch": epoch, "train_loss": float(total) / args.epoch_size, "val": result})
        print(f"epoch {epoch:2d}  train loss {float(total) / args.epoch_size:.3f}  "
              + "  ".join(f"{n} {r[0]:.3f} (top 3 {r[1]:.3f})" for n, r in result.items())
              + f"  mean {score:.3f}  ({time.perf_counter() - start:.0f} s)", flush=True)
        if score > best["score"]:
            best = {"score": score, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        temporary = checkpoint.with_suffix(".tmp")
        torch.save({"settings": settings, "model": model.state_dict(), "opt": opt.state_dict(),
                    "schedule": schedule.state_dict(), "best": best, "history": history,
                    "rng": rng_state(device)}, temporary)
        temporary.replace(checkpoint)
    print(f"best epoch {best['epoch']}, mean validation accuracy {best['score']:.3f}")
    if args.tune:
        print("no model saved, test images not used")
        checkpoint.unlink()
        return

    model.load_state_dict(best["state"])
    save(model, MODELS / f"{args.name}.pt")
    results = {}
    for name in ("surrey_E", "grassknoted", "danrasband", "own"):
        X, y, f = subset(name)
        results[name] = scores(model, X, y, f)
        print(f"{name:12s} n={len(y):5d}  accuracy {results[name][0]:.3f}  top 3 {results[name][1]:.3f}  hand found {f.mean():.1%}")
    (MODELS / f"{args.name}.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(args).items()}, "best_epoch": best["epoch"],
         "history": history, "results": results}, indent=1), encoding="utf-8")
    checkpoint.unlink()


if __name__ == "__main__":
    main()
