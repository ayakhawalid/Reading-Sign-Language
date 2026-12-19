# Reading Sign Language

Classifying 28x28 grayscale images of American Sign Language letters (Sign Language MNIST, 24 static letters) with three kinds of features and one classifier:

1. Stage 1: softmax classifier (multinomial logistic regression) on raw pixels.
2. Stage 2: PCA features followed by the same softmax classifier.
3. Stage 3: a small convolutional neural network (two 3x3 convolutional layers with 16 and 32 filters, each followed by ReLU and 2x2 max pooling, then a softmax layer).

The classifier is the same in every stage, so differences in accuracy, training time and robustness come from the features alone.

## Data

Sign Language MNIST from Kaggle: <https://www.kaggle.com/datasets/datamunge/sign-language-mnist>. Download and unzip, then place `sign_mnist_train.csv` and `sign_mnist_test.csv` in `data/raw/`. The data files are not committed.

## Setup (Windows)

Double-click `setup.bat` (or run it from a terminal). It installs Python 3.14 with winget if it is missing, creates `.venv`, installs the pinned packages from `requirements.txt`, checks that they import, checks that the data files are in `data/raw/`, and installs what the reports need (MiKTeX, Strawberry Perl for `latexmk`, and the LaTeX Workshop extension for Cursor). Restart Cursor after the first run so it finds LaTeX. It is safe to run again after `requirements.txt` changes.

Manual setup in PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running

Run the notebooks in order; each one writes its figures to `reports/figures/` and its tables to `reports/tables/`, and saves fitted models to `models/`.

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/stage0_data_and_split.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/stage1_raw_pixels.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/stage2_pca.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/stage3_cnn.ipynb
```

All random seeds are fixed (42). The validation split used by every stage is built once by the first notebook and stored in `data/splits/split_v1.npz`. The official test set is evaluated once per stage.

## Live camera demo

An extension, separate from the three stages. `demo/live_camera.py` finds the hand in the webcam picture with MediaPipe, reads the static letter with a CNN, and shows the image the network receives, its three most likely letters and its first-layer feature maps. Press `m` to switch between the networks.

```powershell
python demo/prepare_crops.py --datasets C:\path\to\sign-language-datasets
python demo/train_large_cnn.py --pooling multi --width 48
python demo/train_large_cnn.py --arch resnet18 --lr 5e-4 --input-size 112 --name demo_resnet18
python demo/live_camera.py
```

Both networks were trained on 81,298 hand cut-outs from public ASL datasets (Surrey fingerspelling, ASL Alphabet by debashishsau, SigNN, and the sets by kapillondhe, ruslanbredun and ayuraj). "Ours" is trained from scratch: 8 convolutional layers, with 2x2, 3x3 and 5x5 max pooling side by side. ResNet-18 starts from weights pretrained on ImageNet. Accuracy on images outside the training data:

| Images | Stage 3 design (28x28) | Ours (64x64) | ResNet-18 (112x112) |
| --- | --- | --- | --- |
| Surrey signer E (3,600, used to choose the epoch) | 49.2% | 95.0% | 93.2% |
| grassknoted (2,400, used to choose the epoch) | not measured | 70.7% | 74.3% |
| danrasband (720, test) | 14.4% | 86.0% | 87.6% |
| Our own photos (27, test) | 48.1% | 81.5% | 85.2% |

Images in which no hand is found count as wrong for the two larger networks; this happens for 15% of grassknoted. Most mistakes are between similar hand shapes (Q and P, V and K, M and N). J and Z need motion and are not recognised. The Stage 3 network and its results are unchanged; `--model stage3` runs it in the demo for comparison.

## Reports

LaTeX sources are in `reports/stage1/`, `reports/stage2/`, `reports/stage3/` and `reports/final/`. Build any of them with `latexmk -pdf report.tex` from inside its directory, or open `report.tex` in Cursor and save it: LaTeX Workshop builds it and shows the PDF in a side panel. A stage report builds only after that stage's notebook has created its figures and tables. The final report combines the three stage reports.

## Layout

```
data/        raw CSVs (not committed) and the saved train/validation split
notebooks/   one notebook per stage
src/signlang/ shared code: data loading, split, metrics, plotting, perturbations, CNN
tools/       helpers for building LaTeX tables
models/      fitted models (not committed)
demo/        live camera demo and the training of its network
reports/     LaTeX reports, figures and tables
docs/        reference images of the ASL alphabet
```
