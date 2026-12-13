"""Cut the hands out of the public datasets for the larger demo CNN.

Every image goes through `hand_crop.py`, exactly as a webcam frame does, and is
saved as a 96x96 grayscale square. Images without a detected hand are left out of
training; in validation and test they are kept and counted as wrong.

- train: Surrey signers A-D, debashishsau, SigNN, kapillondhe, ruslanbredun, ayuraj
- validation, people who are not in training: Surrey signer E and grassknoted
- test: danrasband and our own photos (never used for training or for choices)

SigNN contains almost all danrasband images, so those copies are removed first.

    python demo/prepare_crops.py --datasets C:/path/to/sign-language-datasets
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "demo")]

from hand_crop import HandCropper, crop_square
from signlang.data import LETTERS
from tools.prepare_own_hands import OWN_HANDS_DIR, letter_of, photo_files

OUT = ROOT / "data" / "demo" / "crops.npz"
SIZE = 96
SEED = 42
MAX_SIDE = 960  # larger photos are shrunk before detection
CAPS = {"surrey": 500, "debashishsau": 900, "signn": None, "kapillondhe": 300, "ruslanbredun": 150,
        "ayuraj": None, "surrey_E": 150, "grassknoted": 100}
_cropper = None


def read(path):
    """BGR image, upright (OpenCV applies the EXIF rotation), or None."""
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is not None and max(image.shape[:2]) > MAX_SIDE:
        scale = MAX_SIDE / max(image.shape[:2])
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


def start_worker():
    global _cropper
    cv2.setNumThreads(1)
    _cropper = HandCropper()


def crop_file(path):
    image = read(path)
    box = None if image is None else _cropper.box(image)
    return None if box is None else crop_square(image, box, SIZE)


def thumbnail(path):
    """Normalised 28x28 version, for finding copies of the same photo."""
    a = cv2.resize(cv2.cvtColor(read(path), cv2.COLOR_BGR2GRAY), (28, 28), interpolation=cv2.INTER_AREA)
    a = a.astype(np.float32).ravel()
    a -= a.mean()
    return a / (np.linalg.norm(a) + 1e-9)


def list_files(root, rng):
    """[(path, label, source, split)] after the caps."""
    surrey = root / "surrey_fingerspelling_5signers" / "dataset5"
    items = []
    for label, letter in enumerate(LETTERS):
        low = letter.lower()
        ayuraj = root / "asl_digits_letters_ayuraj" / "asl_dataset"
        ayuraj = next(f for f in (ayuraj / low, ayuraj / "asl_dataset" / low) if f.is_dir())
        folders = [("surrey", "train", surrey / s / low, "color_*.png") for s in "ABCD"] + [
            ("debashishsau", "train", root / "asl_alphabet_debashishsau_extra" / "ASL_Alphabet_Dataset" / "asl_alphabet_train" / letter, "*"),
            ("signn", "train", root / "signn_pictures_no_jz" / "SigNN Character Database" / letter, "*"),
            ("kapillondhe", "train", root / "asl_kapillondhe" / "ASL_Dataset" / "Train" / letter, "*"),
            ("ruslanbredun", "train", root / "asl_ruslanbredun" / "Images" / letter, "*"),
            ("ayuraj", "train", ayuraj, "*"),
            ("surrey_E", "val", surrey / "E" / low, "color_*.png"),
            ("grassknoted", "val", root / "asl_alphabet_grassknoted" / "asl_alphabet_train" / "asl_alphabet_train" / letter, "*"),
            ("danrasband", "test", root / "asl_alphabet_test_danrasband" / letter, "*")]
        for source, split, folder, pattern in folders:
            paths = sorted(p for p in folder.glob(pattern) if p.is_file() and "_rotate_" not in p.name)
            if not paths:
                raise FileNotFoundError(f"no images in {folder}")
            cap = CAPS.get(source)
            if cap and len(paths) > cap:
                paths = [paths[i] for i in sorted(rng.choice(len(paths), cap, replace=False))]
            items += [(p, label, source, split) for p in paths]
    items += [(p, LETTERS.index(letter_of(p)), "own", "test") for p in photo_files(OWN_HANDS_DIR)
              if letter_of(p) in LETTERS]
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sample", type=int, default=None, help="try this many random images, save nothing")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    items = list_files(args.datasets, rng)

    if args.sample:
        items = [items[i] for i in sorted(rng.choice(len(items), args.sample, replace=False))]
    else:
        test = np.stack([thumbnail(p) for p, _, s, _ in items if s == "danrasband"])
        copies = {p for p, _, s, _ in items if s == "signn" and (test @ thumbnail(p)).max() > 0.95}
        items = [i for i in items if i[0] not in copies]
        print(f"removed {len(copies)} SigNN images that are also in danrasband", flush=True)

    start = time.perf_counter()
    crops = []
    with ProcessPoolExecutor(args.workers, initializer=start_worker) as pool:
        for i, crop in enumerate(pool.map(crop_file, [p for p, *_ in items], chunksize=32), 1):
            crops.append(crop)
            if i % 5000 == 0:
                rate = i / (time.perf_counter() - start)
                print(f"{i}/{len(items)}  {rate:.0f} images/s  {(len(items) - i) / rate / 60:.0f} min left", flush=True)
    found = np.array([c is not None for c in crops])
    label = np.array([i[1] for i in items])
    source, split = np.array([i[2] for i in items]), np.array([i[3] for i in items])
    for s in dict.fromkeys(source.tolist()):
        m = source == s
        print(f"{split[m][0]:5s} {s:14s} {m.sum():6d} images, hand found in {found[m].mean():.1%}", flush=True)
    print(f"{len(items)} images in {time.perf_counter() - start:.0f} s")

    X = np.stack([np.zeros((SIZE, SIZE), np.uint8) if c is None else c for c in crops])
    keep = found | (split != "train")
    if args.sample and args.out == OUT:
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, X=X[keep], y=label[keep], source=source[keep], split=split[keep], found=found[keep],
             name=np.array([i[0].name for i in items])[keep])
    print("saved", args.out)


if __name__ == "__main__":
    main()
