"""Turn our own hand photos into 28x28 images in the Sign Language MNIST format.

Photos live in `data/own_hands/` and are named `<letter>_<n>.<ext>`, for example
`A_1.jpg` or `Y_2.png`. The letter before the underscore is the true label.
J and Z need motion and are not in the dataset, so they are skipped.

Steps, identical for every photo (and for the Phase 5 live demo):
1. apply the EXIF rotation a phone stores, so the image is upright;
2. convert to grayscale;
3. crop the largest centred square;
4. resize to 28x28 with area averaging (PIL's BOX filter);
5. optionally invert (only if the background is darker than the hand);
6. scale by 1/255 (decision D-5).

Run from the repository root to check the photos before the notebook uses them:

    python tools/prepare_own_hands.py
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OWN_HANDS_DIR = ROOT / "data" / "own_hands"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
SIZE = 28


def to_28x28(image, invert=False):
    """One PIL image -> float array of shape (784,) with values in [0, 1]."""
    image = ImageOps.exif_transpose(image).convert("L")
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    image = image.crop((left, top, left + side, top + side))
    image = image.resize((SIZE, SIZE), Image.Resampling.BOX)
    if invert:
        image = ImageOps.invert(image)
    return np.asarray(image, dtype=np.float64).reshape(-1) / 255.0


def photo_files(folder=OWN_HANDS_DIR):
    """Image files in `folder`, sorted by name; empty if the folder is missing."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS)


def letter_of(path):
    """True letter from a file name like `A_1.jpg`."""
    return Path(path).stem.split("_")[0].upper()


def load_own_hands(letters, folder=OWN_HANDS_DIR, invert=False):
    """All usable photos as (X, y, names).

    X has shape (n, 784) in [0, 1]; y holds labels 0-23 in the order of
    `letters`; names are the file names. Files whose letter is not in
    `letters` (J, Z, or a typo) are skipped with a message.
    """
    X, y, names = [], [], []
    for path in photo_files(folder):
        letter = letter_of(path)
        if letter not in letters:
            print(f"skipped {path.name}: '{letter}' is not one of the 24 letters")
            continue
        with Image.open(path) as image:
            X.append(to_28x28(image, invert=invert))
        y.append(letters.index(letter))
        names.append(path.name)
    return np.array(X).reshape(-1, SIZE * SIZE), np.array(y, dtype=np.int64), names


def main():
    sys.path.insert(0, str(ROOT / "src"))
    from signlang.data import LETTERS

    X, y, names = load_own_hands(LETTERS)
    if len(X) == 0:
        print(f"no photos found in {OWN_HANDS_DIR}")
        return
    print(f"{len(X)} photos, {len(set(y.tolist()))} letters")
    for name, x in zip(names, X):
        print(f"{name:20s} mean brightness {x.mean():.2f}")


if __name__ == "__main__":
    main()
