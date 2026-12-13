"""Build the training data for the live-demo CNN from public ASL datasets.

The demo model is separate from the graded stages. Nothing here is used by the
stage notebooks. Our own photos in `data/own_hands/` are never read here.

Sources, all reduced to the 24 static letters and to 64x64 grayscale:
- train: Surrey fingerspelling signers A-D, ASL Alphabet (debashishsau),
  ASL (kapillondhe), and Sign Language MNIST (Stage 3 training split only)
- validation: Surrey signer E, a person who is not in the training data
- test: ASL Alphabet Test (danrasband)

Every source is capped per letter so that the largest one does not dominate.

    python demo/prepare_data.py --datasets C:/path/to/sign-language-datasets
"""

import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from signlang.data import LETTERS, load_train
from signlang.split import load_split

CACHE = ROOT / "data" / "demo" / "demo_data.npz"
SIZE = 64
SEED = 42

TRAIN_SIGNERS, VAL_SIGNER = "ABCD", "E"
CAPS = {"surrey_per_signer": 250, "debashishsau": 400, "debashishsau_rotated": 100,
        "kapillondhe": 200, "mnist": 300, "val": 150}


def to_square_gray(path):
    """Image file -> (64, 64) uint8. Non-square images are padded, not cropped,
    because the Surrey crops are tight and a crop would cut off fingers."""
    with Image.open(path) as image:
        a = np.asarray(ImageOps.exif_transpose(image).convert("L"))
    h, w = a.shape
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    a = np.pad(a, ((top, side - h - top), (left, side - w - left)), mode="edge")
    return np.asarray(Image.fromarray(a).resize((SIZE, SIZE), Image.Resampling.BOX))


def pick(paths, n, rng):
    """At most n paths, chosen at random."""
    paths = sorted(paths)
    if len(paths) <= n:
        return paths
    return [paths[i] for i in sorted(rng.choice(len(paths), n, replace=False))]


def list_files(root, rng):
    """{split: [(path, label, source)]} for the image-file datasets."""
    surrey = root / "surrey_fingerspelling_5signers" / "dataset5"
    debash = root / "asl_alphabet_debashishsau_extra" / "ASL_Alphabet_Dataset" / "asl_alphabet_train"
    kapil = root / "asl_kapillondhe" / "ASL_Dataset" / "Train"
    danras = root / "asl_alphabet_test_danrasband"
    out = {"train": [], "val": [], "test": []}
    for label, letter in enumerate(LETTERS):
        def add(split, source, paths, cap=None):
            chosen = sorted(paths) if cap is None else pick(paths, cap, rng)
            if not chosen:
                raise FileNotFoundError(f"no images for {source}, letter {letter}")
            out[split] += [(p, label, source) for p in chosen]

        for signer in TRAIN_SIGNERS:
            add("train", "surrey", (surrey / signer / letter.lower()).glob("color_*.png"),
                CAPS["surrey_per_signer"])
        files = [p for p in (debash / letter).iterdir() if p.is_file()]
        rotated = [p for p in files if re.search(r"_rotate_", p.name)]
        add("train", "debashishsau", set(files) - set(rotated), CAPS["debashishsau"])
        add("train", "debashishsau_rotated", rotated, CAPS["debashishsau_rotated"])
        add("train", "kapillondhe", (kapil / letter).glob("*.jpg"), CAPS["kapillondhe"])
        add("val", "surrey_E", (surrey / VAL_SIGNER / letter.lower()).glob("color_*.png"), CAPS["val"])
        add("test", "danrasband", (danras / letter).glob("*.jpg"))
    return out


def mnist_train_images(rng):
    """Sign Language MNIST, Stage 3 training split only, enlarged to 64x64."""
    X, y = load_train()
    idx = load_split()["train_idx"]
    X, y = X[idx], y[idx]
    keep = np.concatenate([rng.choice(np.flatnonzero(y == k), CAPS["mnist"], replace=False)
                           for k in range(len(LETTERS))])
    imgs = [np.asarray(Image.fromarray((X[i].reshape(28, 28) * 255).round().astype(np.uint8))
                       .resize((SIZE, SIZE), Image.Resampling.BILINEAR)) for i in keep]
    return np.stack(imgs), y[keep]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    arrays = {}
    for split, items in list_files(args.datasets, rng).items():
        with ThreadPoolExecutor(8) as pool:
            X = np.stack(list(pool.map(to_square_gray, [p for p, _, _ in items])))
        y = np.array([label for _, label, _ in items])
        source = np.array([s for _, _, s in items])
        if split == "train":
            Xm, ym = mnist_train_images(rng)
            X, y = np.concatenate([X, Xm]), np.concatenate([y, ym])
            source = np.concatenate([source, np.full(len(ym), "mnist")])
        arrays.update({f"X_{split}": X, f"y_{split}": y, f"source_{split}": source})
        names, counts = np.unique(source, return_counts=True)
        print(f"{split}: {len(y)} images", dict(zip(names.tolist(), counts.tolist())), flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **arrays)
    print("saved", CACHE)


if __name__ == "__main__":
    main()
