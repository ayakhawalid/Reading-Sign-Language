# TODO

Internal checklist. Not part of the submission. Each item is marked `(agent)` or `(you)`. Items marked `gate:` must not be executed before the named condition holds (see `AGENTS.md` Section 4). Tick items with `[x]` in the same session they are finished. When a new task or decision appears, add it here.

Legend for "you" items: the report section named is where your text goes in the corresponding `reports/stageN/report.tex`. Nothing in the report marks it; this list is the only reminder.

## Every week (you)

- [ ] Send the weekly update to Sharon in your own words: what was done, key results, predictions vs. outcomes, plan for next week, questions.

## Before every agent session (you)

- [ ] Tell the agent which phase to work on.
- [ ] If the phase runs an experiment, confirm your prediction for it is already written in the report's "Prediction vs. result" section.
- [ ] Mention any decision in `planning/PRD.md` Section 4 marked "Proposed" that you want changed.

## Phase P - Planning documents

- [x] (agent) `AGENTS.md`
- [x] (agent) `planning/PRD.md`
- [x] (agent) `planning/TODO.md`
- [x] (agent) `planning/TEXTBOOK.md` Parts A-D
- [x] (agent) `reports/preamble.tex`, `reports/stageN/report.tex` + `body.tex`, `reports/final/report.tex`
- [x] (agent) `.gitignore`, `README.md`
- [x] (you) Put your names in `\projectauthor` in `reports/preamble.tex` (Mohamed Shawki, Aia Khawaled).
- [ ] (you) Read `planning/PRD.md` Section 4 and say which "Proposed" decisions you accept; the agent flips them to "Confirmed by student". D-4, D-5, D-9 confirmed 2026-11-11; D-7 confirmed 2026-11-21 (Gaussian kept after checking the course PDF, which only says "random noise"); D-6, D-10, D-11, D-12 still open (needed before Stages 2 and 3).
- [ ] (you) Read `planning/TEXTBOOK.md` Part A once, start to finish.
- [x] (you) Decide about `docs/Dataset/` and real-time recognition: the three reference PNGs stay in `docs/Dataset/`; real-time recognition becomes Phase 5 (D-13).
- [x] (agent) Record decisions D-13 (live demo as Phase 5), D-14 (no AI-written report prose, no exception), D-15 (planning files visible, honest AI disclosure) in `planning/PRD.md`, `AGENTS.md`, `.gitignore`, and TEXTBOOK Part C (C-1).

## Phase 0 - Foundation

- [x] (agent) Create `.venv` with `py -3.14`; verify `import torch` works. Done 2026-11-04: Python 3.14.10, torch 2.15.0+cpu, numpy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1 installed by hand.
- [x] (agent) Write `requirements.txt` from the installed versions (pinned) and `setup.bat` for one-step setup on each computer; tested on Aia's computer.
- [ ] (you) Mohamed: run `setup.bat` on both computers and download the data into `data/raw/` on each.
- [x] (you) Put `sign_mnist_train.csv` (27,455 x 785) and `sign_mnist_test.csv` (7,172 x 785) in `data/raw/`; verified 24 letters, no J/Z, pixels 0-255, no missing values. The extracted Kaggle download is also kept in `data/raw/archive/` (ignored by git).
- [x] (agent) `src/signlang/__init__.py`, `seed.py`, `data.py`, `timing.py`, `metrics.py`, `plotting.py`, `perturb.py`, `split.py`. Done 2026-11-07.
- [x] (agent) `tools/build_tables.py`.
- [x] (agent) `notebooks/stage0_data_and_split.ipynb`: class histograms, example grid (5 per letter), duplicate-distance histogram, threshold choice, group statistics, split construction, save `data/splits/split_v1.npz` and `split_v1.json`. Done 2026-11-07: 1,281 groups, threshold 0.0178, split seed 43 (seed 42 left a letter under 100 val images), 22,003 train / 5,452 val. Method changed, see TEXTBOOK C-2.
- [x] (agent) Save `reports/figures/stage1/examples_grid.pdf`, `class_hist.pdf`, `dup_distance_hist.pdf`, `dup_group_example.pdf`; extra `dup_threshold_sweep.pdf` (C-2).
- [x] (agent) If duplicate groups are not recoverable, apply the D-4 fallback and write deviation C-1. Not needed: groups were recovered with a changed method, recorded as deviation C-2 (C-1 was already taken).
- [x] (agent) Run the notebook headlessly once; confirm it completes. Done 2026-11-07 (about 1 minute on CPU).
- [ ] (you) Read ISLP 4.3 (logistic regression, multinomial) and 5.1 (cross-validation).
- [x] (you) Write the three Stage 1 self-check answers in the "Self-check" section of `reports/stage1/report.tex`.
- [ ] (you) Look at `reports/figures/stage1/examples_grid.pdf` and write in the "Data exploration" section which letters you expect to be confused and why. Do this before Phase 1 runs.
- [x] (you) Decide whether to show `reports/figures/stage1/dup_threshold_sweep.pdf` in the Stage 1 Data exploration section (agent wires it in if you want it). Yes (2026-11-11); added to `body.tex`.
- [ ] (you) Write your predictions for Stage 1 questions 1, 2, 3 in the "Prediction vs. result" section of `reports/stage1/report.tex` (what accuracy range you expect, what the weight images will look like, which pairs will be confused).

## Phase 1 - Stage 1, raw pixels

- [x] (agent) gate: Stage 1 predictions written. `notebooks/stage1_raw_pixels.ipynb` C sweep on the group split and on the random split; `reports/tables/s1_C_sweep.tex`; `reports/figures/stage1/c_sweep.pdf`. Predictions committed 2026-11-11 (49ad965); notebook run 2026-11-12; all fits converged. Shared fit and sweep code in `src/signlang/softmax.py`.
- [x] (agent) Choose C by group-validation accuracy; refit; single test evaluation; `reports/tables/s1_test.tex`; save `models/stage1_softmax.joblib`. Chosen C = 0.1.
- [x] (agent) Weight images for 5 letters; `reports/figures/stage1/weights.pdf`. Default letters A, B, C, L, Y unless you name others.
- [x] (agent) Confusion matrix and top-5 confused pairs with example images; `reports/figures/stage1/confusion.pdf`, `confused_pairs.pdf`; `reports/tables/s1_confused_pairs.tex`.
- [x] (agent) Headless run; report compiles with empty prose sections.
- [x] (you) Name the 5 letters for the weight images, or accept the default. Default A, B, C, L, Y used.
- [x] (you) "Results": discuss validation and test accuracy, the choice of C, and explain the gap.
- [x] (you) "Weight images": interpret the 5 images.
- [x] (you) "Confusions": explain why the top pairs are hard for a linear classifier on raw pixels.
- [x] (you) "Prediction vs. result": state whether each of your three predictions was right.
- [x] (you) "AI-use note".
- [ ] (you) Read ISLP 12.2 (PCA). Optional: Turk and Pentland 1991.
- [x] (you) Write the three Stage 2 self-check answers in `reports/stage2/report.tex`. Done 2026-11-19.
- [x] (you) Write your Stage 2 predictions for questions 1, 2, 3 (what the first eigen-hand looks like, how many components you expect to need, whether PCA will help under noise). Done 2026-11-21.

## Phase 2 - Stage 2, PCA

- [x] (agent) Stage 2 code written 2026-11-20: `src/signlang/pca.py`, `explained_variance` and `component_images` in `src/signlang/plotting.py`, `notebooks/stage2_pca.ipynb` (all 12 steps of B.2.2, no outputs). Smoke-tested only on a copy with 600/500/500 train/val/test rows, outputs kept outside the repo. The official notebook has not been run: the students run it themselves (decided 2026-11-20). See TEXTBOOK C-3.
- [x] (agent) 2026-11-22: first Stage 2 attempt ran under a non-project kernel (scikit-learn 1.8.0) and saved a refit as `models/stage1_softmax.joblib`; file deleted. Original Stage 1 model is lost (no access to that computer); student chose to use a refit from this computer for Stages 2-3 and keep Stage 1 as reported. See TEXTBOOK C-4.
- [x] (you) 2026-11-22: add 0.4 to `SIGMAS` in the Stage 2 setup cell and rerun the noise cells (TEXTBOOK C-5, D-7 updated).
- [x] (you) In VS Code select the `.venv` kernel (`.venv\Scripts\python.exe`, Python 3.14) before running any notebook; restart it and run from the top. (2026-11-24: final run done headlessly from the terminal with the `.venv` instead.)
- [x] (you) Run `notebooks/stage2_pca.ipynb` after the predictions are written: run up to "Proposed k", decide k, set `K_STAR` in the "Chosen k" cell (must be one of the grid values), then run the rest. Then build the report. k = 150 (the D-10 proposal).
- [x] (agent) gate: Stage 2 predictions written. `notebooks/stage2_pca.ipynb` PCA fit on train split; explained variance; eigen-hands; reconstructions; figures `explained_variance.pdf`, `eigenhands.pdf`, `reconstructions.pdf`.
- [x] (agent) k sweep with the Stage 1 C; `reports/tables/s2_k_sweep.tex`; figures `k_sweep_acc.pdf`, `k_sweep_time.pdf`.
- [x] (agent) Propose k by the D-10 rule and tell you the proposal with the numbers. Proposed 150.
- [x] (you) Decide k (accept or override) and tell the agent. Accepted 150.
- [x] (agent) Refit at chosen k; single test evaluation; save `models/stage2_pca.joblib`, `models/stage2_softmax.joblib`.
- [x] (agent) Noise test at sigma 0.1, 0.2, 0.3, 0.4 for raw-pixel and PCA-k models; `reports/tables/s2_noise.tex`; figures `noise_examples.pdf`, `noise_acc.pdf`.
- [x] (agent) Headless run; report compiles. 2026-11-24: full headless rerun on Aia's computer, which still holds the original Stage 1 model; the refit matched it exactly (429 iterations, validation agreement 1.0), so the Stage 2 raw-pixel row now equals Stage 1 (val 0.658, test 0.660). See TEXTBOOK C-4 correction.


- [x] (you) "Components": interpret explained variance, eigen-hands, reconstructions.
- [x] (you) "Number of components": justify k, compare with Stage 1 on accuracy and time.
- [x] (you) "Noise": explain the results.
- [x] (you) "Prediction vs. result".
- [x] (you) "AI-use note".
- [ ] (you) Read ISLP 10.3, 10.7, 10.9 (CNN parts).
- [ ] (you) Write the three Stage 3 self-check answers in `reports/stage3/report.tex`. Self-check 1 is a calculation; do it by hand first, the notebook will print the parameter counts later so you can check.
- [ ] (you) Write your Stage 3 predictions for questions 1, 2, 3 (CNN test accuracy vs Stages 1-2, whether the 2D feature plot will be more separated, how accuracy will fall with shift for each model).

## Phase 3 - Stage 3, CNN

- [x] (agent) gate: Stage 3 predictions written; `torch` importable. `src/signlang/cnn.py`. 2026-12-04: `cnn.py` and `notebooks/stage3_cnn.ipynb` written; smoke test (500 rows, 2 epochs, outputs outside the repo) ran end to end; self-check answers and predictions written by the student before the full run.
- [x] (agent) `notebooks/stage3_cnn.ipynb` training with early stopping; `reports/figures/stage3/curves.pdf`; `reports/tables/s3_training.tex`; parameter counts printed; save `models/stage3_cnn.pt`.
- [x] (agent) Single test evaluation; three-model comparison `reports/tables/s3_comparison.tex`.
- [x] (agent) Feature-space plots `feature_space_raw.pdf`, `feature_space_cnn.pdf`; `reports/tables/s3_silhouette.tex`.
- [x] (agent) Shift test; `reports/tables/s3_shift.tex`, `s3_shift_directions.tex`; figures `shift_examples.pdf`, `shift_acc.pdf`.
- [x] (agent) Headless run; report compiles. 2026-12-04: full run by the student (nbconvert, project `.venv`): early stopping after 9 epochs, best epoch 4; parameter counts 160 / 4,640 / 37,656 = 42,456 match; shift-0 column equals `s3_comparison.tex`; raw and PCA test accuracies equal the Stage 2 tables (0.660, 0.649); `report.pdf` builds without warnings.
- [x] (you) "Training": epochs, how overfitting was avoided.
- [x] (you) "Comparison": discuss the three test accuracies.
- [x] (you) "Learned feature space": interpret the two plots and the silhouette numbers.
- [x] (you) "Robustness": explain accuracy vs shift for the three models.
- [x] (you) "Prediction vs. result".
- [x] (you) "AI-use note". (Stage 3 report finished 2026-12-05, commit d45d35b.)

## Phase 4 - Final report and defense

Timing: week of 2026-12-07 (Stage 3 finished first, on 2026-12-05).

Stage 3 bonus (own-hand photos), moved here from Phase 3 on 2026-12-05; do it before the reproducibility run so the rerun includes it. It is also the Phase 5 gate.
- [x] (you) Photograph your hand signing several letters against a plain background, crop to the hand, put the files in `data/own_hands/` named like `A_1.jpg`, `B_1.jpg`.
- [x] (agent) `tools/prepare_own_hands.py` (EXIF rotation, grayscale, centred square crop, 28x28 with area averaging, x/255; `python tools/prepare_own_hands.py` checks the photos); last cell of `notebooks/stage3_cnn.ipynb` predicts them only if `data/own_hands/` is non-empty and saves `reports/figures/stage3/own_hands.pdf`; `pillow` pinned and logged below. 2026-12-11: tested on fake photos in the scratchpad (see TEXTBOOK C-7).
- [x] (agent) After the photos exist and the notebook has run: add the `own_hands.pdf` figure to the Stage 3 report. 2026-12-11: section "Own hand photos" with the figure, before the AI-use note; the paragraph is yours. See TEXTBOOK C-8 for how the figure was made.
- [x] (you) Optional: write a prediction for the own-photo accuracy in the Stage 3 report before the run.
  - 2026-12-11, before the run (said in chat): "A and S won't be right, the rest will be fine." Photos: A_1, B_1, S_1, V_1, W_1 in `data/own_hands/` (copied from the WhatsApp files in `docs/`). Student will elaborate in the report.
- [x] (you) Short paragraph in the Stage 3 report on how the CNN does on your own photos and why. 2026-12-12, with the three-model table `s3_own_hands_models.tex` (TEXTBOOK C-8).

- [x] (agent) Verify `reports/final/report.tex` compiles with the three stage bodies. 2026-12-12 on Aia's computer: 26 pages, no warnings (one Stage 1 heading got `\texorpdfstring` for the PDF bookmark). Rebuild again after the final narrative is written. 2026-12-11: not possible on the computer with user folder `lovel` (no MiKTeX); run `setup.bat` there or do it on another computer.
- Note 2026-12-11: `models/stage3_cnn.pt` exists only on the computer that ran Stage 3 (`models/` is gitignored). The reproducibility run recreates it; Phase 5 needs it on the presentation laptop.
- [x] (agent) `planning/DEFENSE_PREP.md` with likely oral questions mapped to textbook and report sections. Questions only. 2026-12-11: 34 questions.
- [x] (agent) Reproducibility run: execute all notebooks headlessly. Check that the Stage 3 rerun regenerates `s3_shift_relative.tex` with the same values (deviation C-6). 2026-12-12, on Aia's computer, on a copy of the repository outside the project folder (student's choice: committed notebooks, tables and reports left untouched), project `.venv` (not a fresh venv), no saved models: all four notebooks ran without errors (35 s, 279 s, 87 s, 158 s). Split arrays identical; every accuracy, F1, silhouette and shift number identical to the committed tables, including `s3_shift_relative.tex`; CNN again 9 epochs, best epoch 4; own-hands bonus cell ran (2/27). Only training times differ (machine load). PDFs not rebuilt from the copy.
- [x] (agent) Sweep submission-facing files for leftover markers (see deviation C-1). 2026-12-11: clean (matches only inside saved notebook image outputs); 2026-12-13: repeated after the final prose was added, clean.
- [x] (you) Write the final narrative section in `reports/final/report.tex`: what you learned at each stage and how each answer led to the next question. Done 2026-12-13 (students' text, copied in from their document). The PDF still has to be rebuilt.
- [x] (you) Write the final AI-use note. 2026-12-12: the three stage notes combined, at the student's request.
- [ ] (you) In the final AI-use note, mention that AI helped build the plan in `planning/` (D-15).
- [ ] (you) Rehearse with `planning/DEFENSE_PREP.md`.

## Phase 5 - Extension: live camera demo (D-13)

Timing: week of 2026-12-07, after Phase 4. Design in PRD D-17.

- [x] (agent) Larger demo CNN and ResNet-18: `demo/prepare_crops.py`, `demo/train_large_cnn.py` in `.venv_gpu`. 2026-12-13, results in TEXTBOOK C-11 and the README. Copy `demo_cnn_large.pt`, `demo_resnet18.pt` and `hand_landmarker.task` from `models/` to the presentation laptop (not in git).
- [x] (you) No longer needed, student decision 2026-12-13 (PRD Phase 5). Ask Sharon in a weekly update: may we use a hand detector (MediaPipe) only for drawing the hand skeleton and cropping, with the CNN still classifying? May we fine-tune the CNN on our own photos for the demo only? Record the answers in `planning/PRD.md` Phase 5.
- [x] (agent) gate: Phase 3 done and Stage 3 bonus run. `demo/live_camera.py` with the preprocessing shared with `tools/prepare_own_hands.py`; add `opencv-python` to `requirements.txt` and log it below.
- [x] (agent) Demo model: `demo/prepare_data.py`, `demo/train_demo_cnn.py`, `models/demo_cnn.pt` (not in git; copy it to the presentation laptop). Results in TEXTBOOK C-9.
- [ ] (you) Run `demo/live_camera.py` on a laptop with a webcam. 2026-12-12: tested only with a simulated camera, the training computer has none.
- [ ] (you) Collect webcam test frames with the `s` key (about 10 per letter, both of you, two rooms; saved in `data/webcam_test/`). Never train on them.
- [x] (agent) Demo panels (D-17): webcam with fixed square; 28x28 "what the CNN sees"; top-3 letters with probability bars; 16 live conv1 feature maps; snapshot key.
- [ ] (agent) Optional, only if Sharon approves and it installs: MediaPipe hand skeleton overlay and hand-box cropping.
- [ ] (agent) README section with a demo GIF or video and its limitations.
- [ ] (you) Go through `demo/live_camera.py` together until you can explain every step.
- [ ] (you) Test in different lighting and backgrounds (plain wall, light from the front, hand filling the square); note which letters fail and why.
- [ ] (you) Record a short backup video of the demo working (also for the README / LinkedIn).

## Reruns and changes log

Record here any time final cells were rerun after prose was written, any change to `requirements.txt`, and any change of the split. Point to the TEXTBOOK Part C entry.

- 2026-11-04: `requirements.txt` created with pinned versions (numpy 2.5.4, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2, seaborn 0.13.2, joblib 1.6.0, torch 2.15.0, jupyter 1.1.1, nbconvert 7.17.2, ipykernel 7.4.0).
- 2026-11-11: `setup.bat` now also installs MiKTeX 25.12 (package auto-install on), Strawberry Perl and the LaTeX Workshop extension; `latexmk -pdf` tested with `reports/preamble.tex` on Aia's computer. Mohamed: rerun `setup.bat` on both computers.
- 2026-12-11: `pillow==13.0.0` added to `requirements.txt` for `tools/prepare_own_hands.py` (it was already installed as a matplotlib dependency). Rerun `setup.bat` on every computer.
- 2026-12-11: Stage 3 notebook rerun in full on the computer with user folder `lovel` to produce `own_hands.pdf` (no `stage3_cnn.pt` there). Tables and figures differed slightly from the committed run (CNN test 0.845 vs 0.846, raw 0.659 vs 0.660, CNN time 115.9 s vs 86.37 s, shift cells up to 0.002). Student chose to restore the committed results; only `own_hands.pdf` and the two new bonus cells (without outputs) were kept. See TEXTBOOK C-8.
- 2026-12-11: own-hand photos replaced by the student with closer shots (A, B, S, V, W); `own_hands.pdf` regenerated with the saved CNN from the rerun above: 1/5 correct (first set 0/5). See TEXTBOOK C-8.
- 2026-12-12: `opencv-python==5.1.0.95` added to `requirements.txt` for the live demo. Rerun `setup.bat` on every computer.
- 2026-12-13: `mediapipe==1.4.0` added to `requirements.txt` (hand detector of the demo). Rerun `setup.bat` on every computer. Separate `.venv_gpu` on the GTX 1660 computer for demo training only (torch 2.14.1+cu126, same other pins); the graded stages keep `.venv`.
- 2026-12-13: `torchvision==0.29.2` added to `requirements.txt` (ResNet-18 in the demo). Rerun `setup.bat` on every computer.
