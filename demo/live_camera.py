"""Live demo: read a static ASL letter from the webcam with our CNNs.

Four models can run:
- large:  our larger CNN. MediaPipe finds the hand anywhere in the picture
          and the CNN reads the letter from the cut-out (`hand_crop.py`).
- resnet: a pretrained ResNet-18 that we fine-tuned, on the same cut-out.
- demo:   the Stage 3 network design trained on more varied data (28x28).
- stage3: the Stage 3 CNN itself (28x28).
For the last two, put your hand inside the fixed square. Those frames go through the
same preprocessing as our own photos (`tools/prepare_own_hands.py`).

The window shows (1) the webcam with the square, (2) the image the CNN receives, (3) the three most likely letters, averaged over the last frames, and
(4) 16 feature maps of the first convolutional layer.

Keys:  q or Esc  quit
       s         save a snapshot (press the true letter next, any other key cancels)
       m         switch to the next model
       + / -     larger / smaller fixed square

    python demo/live_camera.py
    python demo/live_camera.py --camera 1 --model stage3
"""

import argparse
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo"))

import network

from hand_crop import HandCropper, crop_square
from signlang import cnn
from signlang.data import LETTERS
from tools.prepare_own_hands import to_28x28

MODEL_FILES = {"large": ROOT / "models" / "demo_cnn_large.pt", "resnet": ROOT / "models" / "demo_resnet18.pt",
               "demo": ROOT / "models" / "demo_cnn.pt", "stage3": ROOT / "models" / "stage3_cnn.pt"}
SNAPSHOT_DIR = ROOT / "data" / "webcam_test"
WINDOW = "Reading Sign Language"
VIEW_H, PANEL_W = 600, 420
FONT, WHITE, GREEN, GRAY = cv2.FONT_HERSHEY_SIMPLEX, (255, 255, 255), (80, 220, 80), (150, 150, 150)


def square_box(shape, fraction):
    """(x0, y0, side) of a centred square whose side is `fraction` of the height."""
    h, w = shape[:2]
    side = int(min(h, w) * fraction)
    return (w - side) // 2, (h - side) // 2, side


def preprocess(crop_bgr):
    """Webcam crop (BGR) -> (784,) array in [0, 1], same steps as our photos."""
    return to_28x28(Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)))


@torch.no_grad()
def run_cnn(model, x):
    """Probabilities (24,) and first-layer feature maps after ReLU (16, 28, 28)."""
    t = cnn.as_tensor_images(x[None])
    return F.softmax(model(t), dim=1)[0].numpy(), F.relu(model.conv1(t))[0].numpy()


class SmallReader:
    """28x28 CNN on a fixed square in the middle of the picture."""

    def __init__(self, path):
        self.model = cnn.load(path)

    def read(self, frame, fraction):
        x0, y0, side = box = square_box(frame.shape, fraction)
        x = preprocess(frame[y0:y0 + side, x0:x0 + side])
        return (box, x.reshape(28, 28), *run_cnn(self.model, x))


class LargeReader:
    """Larger CNN or ResNet-18 on the hand that MediaPipe finds."""

    def __init__(self, path):
        self.model = network.load(path)
        self.cropper = HandCropper(video=True)

    @torch.no_grad()
    def read(self, frame, fraction):
        found = self.cropper.box(frame)
        if found is None:
            return None
        cx, cy, side = found
        crop = torch.from_numpy(crop_square(frame, found, 96))[None, None].float() / 255
        x = network.resize(crop, self.model.input_size)
        probs = F.softmax(self.model(torch.cat([x, x.flip(3)])), 1).mean(0)  # image and mirror image
        box = (round(cx - side / 2), round(cy - side / 2), round(side))
        return box, x[0, 0].numpy(), probs.numpy(), self.model.first_maps(x)[0, :16].numpy()


def text(img, s, pos, scale=0.5, color=WHITE, thick=1):
    cv2.putText(img, s, pos, FONT, scale, color, thick, cv2.LINE_AA)


def side_panel(x, probs, maps, model_name):
    """Panels 2-4 as one image of size VIEW_H x PANEL_W."""
    p = np.full((VIEW_H, PANEL_W, 3), 30, np.uint8)
    text(p, f"What the CNN sees ({x.shape[0]}x{x.shape[1]})", (15, 22))
    small = cv2.resize((x * 255).astype(np.uint8), (196, 196), interpolation=cv2.INTER_NEAREST)
    p[32:228, 15:211] = small[:, :, None]
    text(p, f"model: {model_name}", (225, 50), color=GRAY)
    for i, line in enumerate(["q quit", "s snapshot", "m switch model", "+/- square size"]):
        text(p, line, (225, 80 + 22 * i), 0.45, GRAY)

    text(p, "Top 3 letters", (15, 258))
    for i, k in enumerate(np.argsort(-probs)[:3]):
        y, color = 272 + 36 * i, GREEN if i == 0 else GRAY
        text(p, LETTERS[k], (15, y + 22), 0.8, WHITE, 2)
        cv2.rectangle(p, (50, y), (50 + int(280 * probs[k]), y + 26), color, -1)
        text(p, f"{100 * probs[k]:.0f}%", (345, y + 20), 0.55)

    text(p, "First layer: 16 feature maps", (15, 402))
    scale = max(float(maps.max()), 1e-6)
    for i, fmap in enumerate(maps):
        r, c = divmod(i, 8)
        tile = cv2.resize((fmap / scale * 255).astype(np.uint8), (46, 46), interpolation=cv2.INTER_NEAREST)
        y0, x0 = 414 + 50 * r, 15 + 49 * c
        p[y0:y0 + 46, x0:x0 + 46] = cv2.applyColorMap(tile, cv2.COLORMAP_VIRIDIS)
    return p


def draw(frame, reading, probs, model_name, message=""):
    """The whole demo window for one frame; `reading` is None when no hand is found."""
    view = frame.copy()
    if reading is not None:
        bx, by, side = reading[0]
        cv2.rectangle(view, (bx, by), (bx + side, by + side), GREEN, 2)
    view = cv2.resize(view, (round(view.shape[1] * VIEW_H / view.shape[0]), VIEW_H))
    if reading is None:
        text(view, "no hand found", (15, 50), 1.2, GRAY, 2)
        x, maps = np.zeros((28, 28)), np.zeros((16, 28, 28))
    else:
        _, x, _, maps = reading
        best = int(probs.argmax())
        text(view, f"{LETTERS[best]}  {100 * probs[best]:.0f}%", (15, 50), 1.5, GREEN, 3)
    if message:
        text(view, message, (15, VIEW_H - 18), 0.6, WHITE, 2)
    return np.hstack([view, side_panel(x, probs, maps, model_name)])


def cut_out(frame, box):
    """The part of the frame inside the square."""
    x0, y0, side = box
    return frame[max(y0, 0):y0 + side, max(x0, 0):x0 + side].copy()


def save_snapshot(crop, letter, folder=SNAPSHOT_DIR):
    """Save the crop as <letter>_<n>.png, readable by tools/prepare_own_hands.py."""
    folder.mkdir(parents=True, exist_ok=True)
    n = 1
    while (folder / f"{letter}_{n}.png").exists():
        n += 1
    path = folder / f"{letter}_{n}.png"
    cv2.imwrite(str(path), crop)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", choices=MODEL_FILES, default=None, help="default: the best one available")
    parser.add_argument("--smooth", type=int, default=8, help="number of frames to average")
    args = parser.parse_args()

    available = [name for name, path in MODEL_FILES.items() if path.exists()]
    name = args.model or (available[0] if available else "large")
    if name not in available:
        sys.exit(f"{MODEL_FILES[name]} not found; train it or copy it from the other computer")
    readers = {n: (LargeReader if n in ("large", "resnet") else SmallReader)(MODEL_FILES[n]) for n in available}
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        sys.exit(f"could not open camera {args.camera}; try --camera 1 or close other camera apps")

    recent, fraction, waiting, message = deque(maxlen=args.smooth), 0.7, None, ""
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("the camera stopped sending frames")
                break
            frame = cv2.flip(frame, 1)  # mirror, so moving right looks like moving right
            reading = readers[name].read(frame, fraction)
            if reading is None:
                recent.clear()
            else:
                recent.append(reading[2])
            probs = np.mean(recent, axis=0) if recent else np.zeros(len(LETTERS))
            cv2.imshow(WINDOW, draw(frame, reading, probs, name, message))

            key = cv2.waitKey(1) & 0xFF
            if key == 255:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                continue
            if waiting is not None:
                letter = chr(key).upper()
                message = f"saved {save_snapshot(waiting, letter).name}" if letter in LETTERS else "snapshot cancelled"
                waiting = None
            elif key in (ord("q"), 27):
                break
            elif key == ord("s"):
                if reading is None:
                    message = "no hand to save"
                    continue
                waiting, message = cut_out(frame, reading[0]), "Which letter was it? Press its key"
            elif key == ord("m"):
                name = available[(available.index(name) + 1) % len(available)]
                recent.clear()
            elif key in (ord("+"), ord("=")):
                fraction = min(1.0, fraction + 0.05)
            elif key == ord("-"):
                fraction = max(0.3, fraction - 0.05)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
