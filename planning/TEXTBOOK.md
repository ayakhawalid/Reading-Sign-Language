# Textbook: Reading Sign Language with Three Kinds of Features

Internal document. Not part of the submission.

How to use this file:

- Part A explains the whole plan the way you would explain it to a curious 7th grader, but keeps every formula that the project actually uses. Read it once before Phase 0 and again before the defense.
- Part B describes each phase in boring, exact detail: inputs, steps, parameters, output file names, and what each figure and table is for. Agents implement from Part B. You read Part B for the phase you are about to run so nothing surprises you.
- Part C is the deviations log. Whenever something is implemented differently from Part B, the agent appends an entry here in the same session. Part C is the truth about what was actually done; Part B is the original plan.
- Part D is a glossary of every symbol used.

Rule for agents: read Part C before Part B. Append to Part C whenever you deviate. Never edit Part B retroactively to hide a deviation; add a pointer "See deviation C-n" instead.

---

# Part A - The whole plan, explained simply (with the real math)

## A.1 What we are trying to do

Someone makes a letter of the American Sign Language alphabet with one hand, and a camera takes a tiny black-and-white photo of it, 28 pixels wide and 28 pixels tall. We want the computer to look at that photo and say which letter it is. There are 24 letters to choose from, because J and Z need the hand to move and a single photo cannot show motion.

We have 27,455 photos to learn from (the training set) and 7,172 photos kept in a sealed envelope for the final exam (the test set). We are only allowed to open the envelope once per stage.

The project is not really about sign language. It is about **features**: what the computer looks at when it decides. We will try three kinds of features and keep the decision-maker the same, so that any change in the score is caused by the features alone.

1. Stage 1: raw pixels. The computer looks at all 784 brightness numbers directly.
2. Stage 2: PCA features. We first squeeze the 784 numbers into a smaller set of numbers that capture the big patterns, then the computer looks at those.
3. Stage 3: CNN features. The computer learns its own little pattern detectors from the labels, then looks at what the detectors say.

The decision-maker in all three stages is the same thing: a **softmax classifier**. So let us understand that first.

## A.2 An image is a list of numbers

A 28 x 28 grayscale image has 784 pixels. Each pixel is a brightness from 0 (black) to 255 (white). We divide every number by 255 so they are between 0 and 1. Then we unroll the grid, row by row, into one long list:

$$
\mathbf{x} = (x_1, x_2, \dots, x_{784}), \qquad 0 \le x_j \le 1.
$$

That list is the "input vector". When we say "the image is a point in 784-dimensional space", we just mean it is a list of 784 numbers. You cannot picture 784 dimensions, and you do not need to; every formula below treats the list the same way it would treat a list of 2 or 3 numbers.

**What this means for our hands:** pixel number 300 is always the pixel at row 10, column 20 (300 = 10 x 28 + 20, counting from 0). If the hand in one photo is 2 pixels to the right of the hand in another photo, the brightness values have moved to different positions in the list. To a method that looks at positions, those two photos look quite different, even though a person would say "same hand, slightly moved". Remember this; it is the whole reason Stage 3 exists.

## A.3 The softmax classifier: 24 scorecards

Imagine 24 judges, one per letter. Each judge has a scorecard with 784 slots, one per pixel, and in each slot a number called a **weight** (positive, negative, or zero). To score an image, the judge multiplies each pixel brightness by the weight in that slot, adds everything up, and adds a personal bonus called the **bias**. For judge $c$:

$$
z_c = \mathbf{w}_c \cdot \mathbf{x} + b_c = \sum_{j=1}^{784} w_{cj}\, x_j + b_c .
$$

A big positive weight at slot $j$ means "if this pixel is bright, I like this image more". A big negative weight means "if this pixel is bright, this is probably not my letter". A weight near zero means the judge ignores that pixel.

Now we have 24 scores $z_1, \dots, z_{24}$. To turn them into probabilities that add up to 1, we use the **softmax** function:

$$
p_c = \frac{e^{z_c}}{\sum_{k=1}^{24} e^{z_k}} .
$$

Why $e^{z}$ instead of just $z$? Three reasons. First, $e^{z}$ is always positive, so probabilities are never negative even if a score is negative. Second, dividing by the sum makes them add to 1. Third, the exponential exaggerates differences: a judge whose score is 3 points higher than another gets about $e^3 \approx 20$ times the probability, so the classifier becomes confident when one judge clearly wins. The predicted letter is the one with the largest $p_c$ (equivalently the largest $z_c$).

This is also called **multinomial logistic regression**. It is a **linear** classifier: each score is a weighted sum of the inputs, nothing more.

**What this means for our hands:** the weight vector $\mathbf{w}_c$ has 784 numbers, so we can reshape it back into a 28 x 28 picture and look at it. That picture shows which pixels judge $c$ wants bright (positive) and which it wants dark (negative). Stage 1 question 2 is exactly this.

## A.4 How the judges learn: cross-entropy loss

At the start, all weights are random and the judges are terrible. Learning means adjusting the weights so that, for training images, the correct judge gets a high probability.

We need a number that says how bad the current weights are. For one training image with true letter $y$, we use the **cross-entropy**:

$$
\ell = -\log p_y .
$$

If the model gives the correct letter probability 1, the loss is $-\log 1 = 0$: perfect. If it gives the correct letter probability 0.01, the loss is $-\log 0.01 \approx 4.6$: very bad. You can think of the loss as "how surprised the model is when told the right answer". The total loss is the average over all $n$ training images:

$$
L(\mathbf{W}, \mathbf{b}) = \frac{1}{n} \sum_{i=1}^{n} -\log p_{y_i}(\mathbf{x}_i) .
$$

We then find the weights that make $L$ as small as possible. The loss is smooth and bowl-shaped (convex) for this model, so an optimiser such as L-BFGS (what scikit-learn uses) finds the bottom of the bowl reliably. You do not need to know how L-BFGS works; it repeatedly computes which direction makes $L$ decrease fastest (the gradient) and steps that way.

## A.5 Regularisation: the knob called C

If the judges are allowed any weights at all, they will memorise the training set, including its quirks, and do worse on new photos. We discourage huge weights by adding a penalty on their size (**L2 regularisation**):

$$
\text{minimise} \quad C \cdot \sum_{i=1}^{n} -\log p_{y_i}(\mathbf{x}_i) \;+\; \frac{1}{2} \sum_{c}\lVert \mathbf{w}_c \rVert_2^2 .
$$

This is the form scikit-learn uses. $C$ multiplies the data-fit term, so:

- Small $C$ (like 0.001): the penalty dominates. Weights stay small and smooth, the model is simple, it may **underfit**.
- Large $C$ (like 100): the data term dominates. Weights can grow, the model fits the training set tightly, it may **overfit**.

We cannot pick $C$ by looking at the test set (that would be cheating on the exam). We pick it by looking at a **validation set** carved out of the training set.

**What this means for our hands:** with small $C$ the weight images in A.3 will look like smooth, blurry hand shapes; with large $C$ they will look speckled, with individual pixels having large weights. Stage 1 question 1 is choosing $C$, and the choice will be visible in the pictures.

## A.6 Validation, and why near-copies are a trap

The honest way to choose $C$ is: split the training images into a **train part** (say 80 percent) that the judges learn from, and a **validation part** (20 percent) that we only score on. The validation accuracy tells us how well the model generalises, and we pick the $C$ with the best validation accuracy. Only afterwards, once, we open the envelope and compute test accuracy.

Here is the trap. The dataset was made from only about 1,700 original photos. Each original was copied about 16 times with small changes (brightness, contrast, a little rotation, a little pixelation). If we split randomly, almost every validation image has a near-twin in the train part. The model has effectively seen it already. Validation accuracy will look wonderful and the test set, which was made from different original photos, will look worse.

The fix is a **group-aware split**: figure out which images are copies of the same original (a "group"), and put the whole group on one side. We do not have the original photo IDs, so we must recover the groups from the pixels themselves. We will do it by measuring distances between images: copies of one photo are much closer to each other than to anything else. Images closer than a threshold are linked; connected clumps are groups.

**What this means for our hands:** Stage 1 self-check 3 asks exactly why a random split gives a higher number than the test set. Our evidence will be two validation curves (random split vs group split) next to one test number.

## A.7 Measuring: accuracy, confusion matrix, confused pairs

**Accuracy** is the fraction of images where the predicted letter equals the true letter.

The **confusion matrix** is a 24 x 24 table. Row = true letter, column = predicted letter, cell = how many images. The diagonal is correct answers. A big off-diagonal number in row M, column N means "many real M's were called N". The most confused pairs are the largest off-diagonal entries (we add cell (M, N) and cell (N, M) to get a symmetric count).

**Macro-F1** is a second score that treats every letter equally even if some letters have more images; we report it as a sanity check.

## A.8 Why a shifted hand confuses a scorecard

Take judge $c$'s scorecard. Its score is $\sum_j w_{cj} x_j$: pixel $j$ is matched with weight $j$. Shift the image 2 pixels right. Now the brightness that used to be at slot $j$ is at slot $j+2$, so it gets multiplied by $w_{c,j+2}$ instead of $w_{cj}$. Unless the scorecard happens to be almost the same at neighbouring slots (smooth), the score changes a lot. A sharp edge in the hand that used to land on a positive weight may now land on a negative one.

Mathematically: the classifier is linear in pixel **positions**, and shifting permutes the positions. There is nothing in the model that says "position $j$ and position $j+2$ are related". It must learn the relation from data, and the training data (hands roughly centred) never showed it.

**What this means for our hands:** Stage 3 question 3 shifts the test images by 1, 2 and 3 pixels. We expect the raw-pixel judge to suffer, PCA to suffer similarly (it is still linear in positions), and the CNN to suffer much less, for reasons in A.12.

## A.9 PCA: finding the directions the data wiggles most

Stage 2 asks whether we can replace the 784 raw pixels by a smaller number $k$ of better features, found without using the labels at all.

Think of all 27,455 training images as 27,455 dots in 784-dimensional space. They do not fill the space evenly. Hands are mostly in the middle, mostly similar; the dots form a flattened cloud. **Principal Component Analysis** finds the directions along which the cloud is longest. The first direction (first principal component) is where the dots spread out the most; the second is the next most, at right angles to the first; and so on.

The steps:

1. **Centre.** Compute the mean image $\boldsymbol{\mu} = \frac{1}{n}\sum_i \mathbf{x}_i$ (the "average hand") and subtract it from every image: $\tilde{\mathbf{x}}_i = \mathbf{x}_i - \boldsymbol{\mu}$.
2. **Covariance.** Build the 784 x 784 matrix that measures how each pair of pixels varies together:
   $$
   \boldsymbol{\Sigma} = \frac{1}{n-1} \sum_{i=1}^{n} \tilde{\mathbf{x}}_i \tilde{\mathbf{x}}_i^{\top}.
   $$
   Entry $(j, l)$ is positive if pixels $j$ and $l$ tend to be bright together, negative if one tends to be bright when the other is dark.
3. **Eigenvectors.** Find vectors $\mathbf{v}_1, \mathbf{v}_2, \dots$ and numbers $\lambda_1 \ge \lambda_2 \ge \dots \ge 0$ such that $\boldsymbol{\Sigma}\mathbf{v}_m = \lambda_m \mathbf{v}_m$. Each $\mathbf{v}_m$ is a direction (a unit-length list of 784 numbers, so it is also an image: an **eigen-hand**). $\lambda_m$ is the variance of the data along that direction: how much the dots spread out that way.
4. **Explained variance ratio.** The fraction of all the spread captured by the first $k$ directions is
   $$
   \text{EVR}(k) = \frac{\sum_{m=1}^{k} \lambda_m}{\sum_{m=1}^{784} \lambda_m}.
   $$
   If EVR(50) = 0.9, then 50 numbers capture 90 percent of how images differ from each other.
5. **Project.** The new features of an image are its coordinates along the first $k$ directions:
   $$
   z_m = \mathbf{v}_m \cdot (\mathbf{x} - \boldsymbol{\mu}), \qquad m = 1, \dots, k.
   $$
   So the image becomes a list of $k$ numbers instead of 784.
6. **Reconstruct.** Going back is
   $$
   \hat{\mathbf{x}} = \boldsymbol{\mu} + \sum_{m=1}^{k} z_m \mathbf{v}_m .
   $$
   With $k = 784$ you get the image back exactly. With small $k$ you get a smoothed version that keeps the big shapes and drops the fine detail. The dropped part is, among other things, noise.

Important facts the course asks about:

- **PCA must be fitted on the training part only.** The mean and the directions are learned quantities. If we computed them with validation or test images included, information from the exam would leak into the features.
- **PCA cannot make classes more linearly separable.** Projection is a linear map $\mathbf{z} = \mathbf{V}^{\top}(\mathbf{x} - \boldsymbol{\mu})$. Any linear classifier on $\mathbf{z}$ is $\mathbf{u} \cdot \mathbf{z} + b = (\mathbf{V}\mathbf{u}) \cdot (\mathbf{x} - \boldsymbol{\mu}) + b$, which is a linear classifier on $\mathbf{x}$. So every boundary you can draw in PCA space you could already draw in pixel space; the best possible training accuracy cannot go up. It **can** still improve test accuracy, because throwing away the low-variance directions removes dimensions in which the classifier could overfit to noise, and because fewer features means fewer weights to estimate from the same data.
- **PCA as noise removal.** Random pixel noise spreads its energy evenly across all 784 directions, while the signal (the hand) lives mostly in the first few dozen. Keeping only the top $k$ directions keeps most of the signal and only $k/784$ of the noise.

**What this means for our hands:** the first eigen-hand will probably look like a blurry hand-versus-background contrast or a brightness gradient; later ones will look like edges and finger positions. Training the softmax on 50 numbers instead of 784 should be much faster. The noise test will show whether the raw-pixel judge or the PCA judge falls apart first when we sprinkle noise on the test images.

## A.10 Convolution: a tiny scorecard that slides

Stage 3 lets the computer learn features from the labels. The tool is a **convolutional layer**.

Instead of a scorecard with 784 slots covering the whole image, take a tiny 3 x 3 scorecard with 9 weights (a **filter** or **kernel**). Slide it over the image. At each position, multiply the 9 weights by the 9 pixels under them, add up, add a bias, write the result into an output grid at that position. The output grid is a **feature map**: a picture of "how strongly does this 3 x 3 pattern appear here".

For a filter $\mathbf{K}$ (3 x 3) with bias $b$, the feature map at position $(r, s)$ is

$$
h_{r,s} = b + \sum_{a=-1}^{1} \sum_{d=-1}^{1} K_{a,d}\; x_{r+a,\, s+d} .
$$

We pad the image border with zeros so the output stays 28 x 28.

The same 9 weights are used at every position. This is **weight sharing**. Two consequences:

- Very few parameters. The first layer has 16 filters, each 3 x 3 x 1 (one input channel, grayscale) plus a bias: $16 \times (3 \times 3 \times 1) + 16 = 160$ parameters. A fully connected layer from 784 pixels to 16 units would have $784 \times 16 + 16 = 12{,}560$. That is Stage 3 self-check 1. (The second layer has 32 filters, each 3 x 3 x 16, plus 32 biases: $32 \times 144 + 32 = 4{,}640$.)
- **Equivariance to shifts.** If the input moves 2 pixels right, the feature map moves 2 pixels right too, because the same filter is applied everywhere. The detector does not care where the pattern is; it just reports where it found it.

After each convolution we apply **ReLU**, $\text{ReLU}(h) = \max(0, h)$, which sets negative responses to zero. This is what makes the features **nonlinear**: a stack of linear operations would collapse into one linear operation (like PCA + softmax did), but a $\max$ in between breaks that and lets later layers combine "pattern present / not present" signals in ways a single scorecard cannot.

## A.11 Pooling: shrinking and forgiving

**Max pooling 2 x 2** cuts the feature map into 2 x 2 blocks and keeps only the largest value in each block. A 28 x 28 map becomes 14 x 14. Two effects:

- Fewer numbers to process downstream.
- **Tolerance to small shifts.** If a strong response moves by one pixel but stays inside the same 2 x 2 block, the pooled output does not change at all. Two pooling layers in a row give tolerance to shifts of a few pixels in total.

This is the answer to Stage 3 self-check 2: convolution makes the response move with the pattern instead of changing, and pooling makes the downstream numbers insensitive to small moves.

## A.12 The whole CNN, and why its last layer is Stage 1 again

Our fixed network:

```
input 1 x 28 x 28
Conv 3x3, 16 filters, pad 1   -> 16 x 28 x 28     (160 parameters)
ReLU
MaxPool 2x2                   -> 16 x 14 x 14
Conv 3x3, 32 filters, pad 1   -> 32 x 14 x 14     (4,640 parameters)
ReLU
MaxPool 2x2                   -> 32 x 7 x 7
Flatten                       -> 1568
Linear 1568 -> 24             -> 24 scores        (1568 x 24 + 24 = 37,656 parameters)
softmax
```

Total about 42,456 parameters. Look at the last two lines: a list of 1,568 numbers goes into a linear layer that produces 24 scores and a softmax turns them into probabilities. That is exactly the Stage 1 classifier, only now its input is the 1,568 learned features instead of 784 raw pixels. In Stage 2 the input was $k$ PCA features. Same judge, three different sets of eyes.

The 1,568 numbers just before the last layer are "what the CNN sees". Stage 3 question 2 takes those numbers for many images, squeezes them to 2D with PCA (A.9 again, used only for drawing), and colours the dots by letter. If the colours form tighter, more separate clumps than the same picture made from raw pixels, the learned features are better organised for telling letters apart. We also compute a **silhouette score**, a number between -1 and 1 that is higher when points sit close to their own letter's clump and far from other clumps, so the comparison is not just visual.

## A.13 Training a network: mini-batches, epochs, learning rate, early stopping

The CNN has about 42,000 weights, and the loss is no longer a simple bowl, so we use **stochastic gradient descent** with the **Adam** variant. The loop:

1. Shuffle the training images. Take a **mini-batch** of 128.
2. Run them through the network, compute the cross-entropy loss (A.4) averaged over the batch.
3. Compute the gradient of the loss with respect to every weight (backpropagation; PyTorch does this automatically).
4. Move every weight a small step against its gradient. The step size is the **learning rate** (we use 0.001; Adam adapts it per weight).
5. Next batch. After all batches have been used once, one **epoch** is done.
6. At the end of each epoch, compute loss and accuracy on the validation set without updating weights. Record both.

Plotting training and validation loss per epoch gives the **training curves**. Normal: both go down. **Overfitting**: training loss keeps going down but validation loss turns around and goes up; the network is memorising. That is Stage 3 self-check 3.

**Early stopping**: watch the validation loss; if it has not improved for 5 epochs in a row, stop, and go back to the weights from the best epoch. Simple and honest; it is the only anti-overfitting device we use, because the course fixes the architecture.

## A.14 The three robustness tests and what we expect

| Perturbation | Stage | Raw pixels | PCA + softmax | CNN |
| --- | --- | --- | --- | --- |
| Gaussian noise on test images | 2 | Hurt: every noisy pixel multiplies a weight | Less hurt: most noise lies in discarded directions | not tested in Stage 2 |
| Shift by 1-3 pixels | 3 | Hurt: positions no longer match weights (A.8) | Hurt similarly: still linear in positions | Least hurt: equivariance + pooling (A.10-A.11) |

These are expectations, not results. The course requires you to write your own predictions before running, and to report whether they were right. The table above is the textbook's reasoning; your prediction in the report must be in your words and may differ.

## A.15 The story in one paragraph

We start with the simplest thing: a linear judge looking at raw pixels. It works surprisingly well on this dataset, but the weight images and the confusion pairs show it is matching pixel positions, not hand shapes. We ask whether unsupervised compression (PCA) can keep the accuracy with fewer, less noisy numbers and faster training; the explained-variance curve and the noise test answer that. Then we ask whether letting the model learn its own nonlinear, position-tolerant features (a CNN) beats both; the feature-space plots and the shift test answer that. Each experiment's answer motivates the next question, and that chain is the final report.

---

# Part B - Each phase in exact detail

Conventions used in Part B:

- All paths are relative to the repository root.
- "Train split" and "val split" mean the indices in `data/splits/split_v1.npz`. "Test set" means `sign_mnist_test.csv`.
- Seed is 42 unless stated.
- Figures are PDF, saved with `bbox_inches="tight"`, default size 6 x 4 inches unless stated. Tables are LaTeX fragments (a `tabular` environment only, no `table` wrapper) produced by `tools/build_tables.py`, so the report controls captions.
- Letters: the 24 classes are A-I and K-Y. Labels in the CSV are 0-25 with 9 and 25 absent. We remap to 0-23 for scikit-learn and PyTorch, and keep a `LETTERS` list for display.

## B.0 Phase 0 - Foundation

### B.0.1 Environment

1. `py -3.14 -m venv .venv`; activate; `pip install --upgrade pip`.
2. `requirements.txt` contents (unpinned at first, pinned to the installed versions after the first successful install): `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `torch`, `jupyter`, `nbconvert`, `ipykernel`, `joblib`.
3. Check `python -c "import torch; print(torch.__version__)"`. If it fails, install the newest Python that PyTorch supports, recreate the venv with it, update `AGENTS.md` Section 9 and the README, log deviation.

### B.0.2 Data placement

1. Move `docs/Dataset/sign_mnist_train.csv`, `docs/Dataset/sign_mnist_test.csv`, `docs/Dataset/archive.zip` to `data/raw/`.
2. Delete `docs/Dataset/sign_mnist_train/` and `docs/Dataset/sign_mnist_test/` (duplicate copies of the CSVs).
3. Keep `docs/Dataset/*.png` (the ASL alphabet reference pictures; useful in the defense).
4. `.gitignore` covers `data/raw/`.

### B.0.3 `src/signlang/` modules

See deviation C-2 (`split.duplicate_groups` uses a different distance, neighbour count and threshold rule).

- `seed.py`: `set_seed(seed=42)` sets `random`, `numpy`, and `torch` (if importable) seeds and `PYTHONHASHSEED`.
- `data.py`:
  - `LETTERS = ["A","B","C","D","E","F","G","H","I","K","L","M","N","O","P","Q","R","S","T","U","V","W","X","Y"]`.
  - `load_csv(path) -> (X, y_raw)`: `X` float32 of shape (n, 784) scaled by 1/255; `y_raw` int labels 0-25.
  - `remap_labels(y_raw) -> y`: maps the 24 present labels to 0-23 in letter order. `label_to_letter(y)`.
  - `load_train()`, `load_test()` using `data/raw/`.
  - `to_images(X) -> (n, 28, 28)`.
- `timing.py`: `class Timer` context manager; `.seconds` attribute after exit.
- `metrics.py`: `accuracy`, `macro_f1`, `confusion(y_true, y_pred) -> 24x24`, `top_confused_pairs(cm, n=5) -> list of (letter_a, letter_b, count_ab, count_ba)`, `summary(y_true, y_pred) -> dict`.
- `plotting.py`: `image_grid(images, titles, ncols, cmap="gray")`, `weight_images(W, letters, ...)` with `cmap="RdBu_r"` and symmetric `vmin/vmax = ±max|W|` per panel, `confusion_heatmap`, `curve(x, ys, labels, ...)`, `scatter_2d(Z, y, ...)` using a 24-colour `tab20`+`tab20b` palette and a shared legend, `savefig(fig, path)` that creates parent directories.
- `perturb.py`: `shift(images, dx, dy)` by integer pixels with edge replication (`np.pad(mode="edge")` then crop); `add_gaussian_noise(X, sigma, rng)` clipped to [0, 1]. Both operate on arrays shaped (n, 28, 28) or (n, 784) and return the same shape.
- `split.py`:
  - `duplicate_groups(X, y, n_components=50, n_neighbors=10, threshold=None, random_state=42) -> (group_id, distances, threshold)`: PCA to 50 dims (fit on all training X; labels not used for the projection), per-label `NearestNeighbors(metric="cosine")`, histogram of 1st-neighbour distances, threshold = valley between the two modes if `threshold is None` (found as the minimum of a smoothed histogram between the two highest peaks), edges below threshold, connected components via `scipy.sparse.csgraph.connected_components` (scipy comes with scikit-learn).
  - `make_split(group_id, y, val_frac=0.2, random_state=42) -> (train_idx, val_idx)`: `GroupShuffleSplit`; assert each class has at least 100 val images; otherwise retry with `random_state+1` up to 10 times and record the seed used.
  - `make_random_split(y, val_frac=0.2, random_state=42)`: `StratifiedShuffleSplit`, the diagnostic split.
  - `save_split(path, **arrays)` and `load_split(path) -> dict`. Also writes `split_v1.json` with: number of groups, group-size quantiles, threshold, seed used, class counts per side, and the random split indices under separate keys `rand_train_idx`, `rand_val_idx`.

### B.0.4 `tools/build_tables.py`

`df_to_tex(df, path, float_fmt="%.3f", column_format=None)` writes a `tabular` using `DataFrame.to_latex(index=False, escape=True)`. Column headers are given in the DataFrame so the agent controls wording. Nothing else.

### B.0.5 `notebooks/stage0_data_and_split.ipynb`

See deviation C-2 (cells 4-6: duplicate method, extra threshold-sweep figure, leakage check; split seed 43).

Cells, in order:

1. Imports, `set_seed(42)`, load train and test.
2. Print shapes, label sets, confirm 9 and 25 absent, remap. Class count bar chart for train and test side by side -> `reports/figures/stage1/class_hist.pdf`.
3. Example grid: 5 random training images per letter, 24 rows x 5 columns, letter label on the left -> `reports/figures/stage1/examples_grid.pdf` (size 6 x 20 inches).
4. Duplicate analysis: call `duplicate_groups` with `threshold=None`; plot the histogram of nearest-neighbour distances with the chosen threshold as a vertical line -> `reports/figures/stage1/dup_distance_hist.pdf`. Print: number of groups, min/median/mean/max group size, fraction of images in groups of size 1.
   - Pass criterion: histogram visibly bimodal and number of groups between 800 and 4,000. If not, apply the fallback (Section 7 of PRD) and log deviation C-1.
5. Show one group: a row with up to 10 images from one randomly chosen group of size >= 8, to make "altered copies" visible -> `reports/figures/stage1/dup_group_example.pdf`.
6. `make_split`; print class counts on each side; `make_random_split`; `save_split("data/splits/split_v1.npz", ...)`.
7. Sanity: load the split back, assert no index overlap, assert `len(train)+len(val) == 27455`.

### B.0.6 Your steps in Phase 0

After cell 3's figure exists and before Phase 1 runs: look at `examples_grid.pdf`, write in `reports/stage1/report.tex` Data exploration which letters you expect to be confused. Write the Stage 1 self-check answers. Write the Stage 1 predictions.

## B.1 Phase 1 - Stage 1, raw pixels

### B.1.1 Inputs

`data/raw/*.csv`, `data/splits/split_v1.npz`, your predictions in `reports/stage1/report.tex`.

### B.1.2 `notebooks/stage1_raw_pixels.ipynb`

1. Imports, seed, load data and split. `Xtr, ytr, Xva, yva` from the group split; `Xrtr, yrtr, Xrva, yrva` from the random split; `Xte, yte` test.
2. C sweep on group split: for `C in [0.001, 0.01, 0.1, 1, 10, 100]`, `LogisticRegression(C=C, solver="lbfgs", max_iter=2000, random_state=42)` (multinomial is the default for lbfgs in current scikit-learn), fit inside `Timer`, record val accuracy, macro-F1, seconds, `n_iter_`, and whether it converged (no `ConvergenceWarning`). Store in a DataFrame.
3. Same sweep on the random split (val accuracy only is needed, but record the same fields).
4. Plot both validation-accuracy curves vs `C` on a log-x axis -> `reports/figures/stage1/c_sweep.pdf`. Table -> `reports/tables/s1_C_sweep.tex` with columns: C, Val acc (group split), Val acc (random split), Fit time (s), Converged.
5. Choose `C*` = argmax of group-split val accuracy (ties -> smaller `C`). Print it.
6. Refit at `C*` on the group train split (this is the model used everywhere later). Save `models/stage1_softmax.joblib`.
7. **Test, once:** predict on `Xte`; accuracy and macro-F1. Table `reports/tables/s1_test.tex`: rows "Validation (group split)", "Validation (random split)", "Test", columns Accuracy, Macro-F1. The gap is visible by reading the rows.
8. Weight images: for the 5 chosen letters, reshape `coef_[c]` to 28 x 28; `RdBu_r`, symmetric limits per panel; below each, the mean training image of that letter in gray for comparison -> `reports/figures/stage1/weights.pdf` (2 rows x 5 columns, 10 x 4.5 inches).
9. Confusion matrix on test: counts heatmap, and row-normalised heatmap, side by side -> `reports/figures/stage1/confusion.pdf` (12 x 5.5 inches).
10. Top-5 confused pairs: `top_confused_pairs(cm, 5)`. Table `reports/tables/s1_confused_pairs.tex`: columns True, Predicted, Count, Reverse count, Total. Figure: for each pair, one row of 8 images: 4 test images whose true letter is A and were predicted B, and 4 training images of letter B (so you can see what the model confused them with) -> `reports/figures/stage1/confused_pairs.pdf`.
11. Also print the ASL reference image path `docs/Dataset/american_sign_language.PNG` so you can compare the confused pairs with the real alphabet when writing.

### B.1.3 Outputs checklist

Figures: `class_hist.pdf`, `examples_grid.pdf`, `dup_distance_hist.pdf`, `dup_group_example.pdf` (from Phase 0), `c_sweep.pdf`, `weights.pdf`, `confusion.pdf`, `confused_pairs.pdf`. Tables: `s1_C_sweep.tex`, `s1_test.tex`, `s1_confused_pairs.tex`. Model: `models/stage1_softmax.joblib`.

### B.1.4 Checks

- Val accuracy differs between random and group split; if not, that is a result, not a bug, as long as the split sanity checks passed.
- lbfgs converged for all `C`, or the Converged column says no and the report will explain it.
- Weight images are not all-zero (a sign of over-regularisation) and not pure speckle (a sign the `C*` chosen is at the large end; still valid, just note it).

### B.1.5 Your steps in Phase 1

After the notebook has run: Results, Weight images, Confusions, Prediction vs. result, AI-use note. Then read ISLP 12.2 and write Stage 2 self-check answers and predictions before Phase 2 runs.

## B.2 Phase 2 - Stage 2, PCA

### B.2.1 Inputs

See deviation C-4 (Stage 1 model file lost; the raw-pixel model is a refit on the Stage 2 computer).

See deviation C-3.

Same data and split; `models/stage1_softmax.joblib` and `C*`; your Stage 2 predictions.

### B.2.2 `notebooks/stage2_pca.ipynb`

See deviation C-3 (raw-pixel reference refit in this notebook; log-axis cumulative plot; MSE check).

1. Imports, seed, load data and split, load Stage 1 model and `C*`.
2. `pca = PCA(n_components=500, svd_solver="randomized", random_state=42).fit(Xtr)`; record fit time. Save `models/stage2_pca.joblib` (includes mean and components). Note: fitted on the **group train split**, not the val or test.
3. Explained variance: left panel `explained_variance_ratio_[:50]` as bars; right panel cumulative sum to 500 with vertical markers at 10, 50, 150 and horizontal markers at 0.90, 0.95 -> `reports/figures/stage2/explained_variance.pdf` (12 x 4.5 inches). Print EVR at 10, 50, 150 and the smallest `k` reaching 0.90 and 0.95.
4. Eigen-hands: mean image plus first 10 components, each reshaped 28 x 28, `RdBu_r` symmetric limits -> `reports/figures/stage2/eigenhands.pdf` (11 panels in one row or 2 rows).
5. Reconstructions: fix 4 validation images (first occurrence of letters A, F, R, Y in the val split), show original and reconstructions at k = 10, 50, 150 in a 4 x 4 grid with per-image MSE in the title -> `reports/figures/stage2/reconstructions.pdf`.
6. k sweep: for `k in [10, 20, 50, 100, 150, 200, 300, 500]`: `Ztr = pca.transform(Xtr)[:, :k]`, `Zva = pca.transform(Xva)[:, :k]` (transform once at 500 and slice), fit `LogisticRegression(C=C*, solver="lbfgs", max_iter=2000, random_state=42)` inside `Timer`, record val accuracy, macro-F1, fit seconds. Also record the Stage 1 raw-pixel fit time and val accuracy as a reference row `k = 784 (raw)`.
7. Plot val accuracy vs `k` (log-x) with a horizontal dashed line at the raw-pixel val accuracy -> `k_sweep_acc.pdf`; plot fit time vs `k` with the raw-pixel time as a dashed line -> `k_sweep_time.pdf`.
8. Propose `k*`: smallest `k` in the grid whose val accuracy is within 0.5 percentage points of the best val accuracy in the grid. Print the proposal and the full table. **Stop and tell the student.** The student decides `k*` (may differ). Set `K_STAR` in the next cell to the decided value.
9. Refit at `K_STAR`; save `models/stage2_softmax.joblib`. **Test, once:** accuracy and macro-F1 on `pca.transform(Xte)[:, :K_STAR]`. Also compute test accuracy at k = 10, 50, 150 for the required table (these are additional test evaluations of fixed, non-tuned models; the PDF's required table asks for them explicitly).
10. Table `reports/tables/s2_k_sweep.tex`: rows raw (784), 10, 50, 150, `K_STAR` and the other grid values; columns k, EVR, Val acc, Test acc (only where evaluated, else blank), Fit time (s).
11. (See deviation C-5: sigma 0.4 added.) Noise test: `rng = np.random.default_rng(42)`; for `sigma in [0.1, 0.2, 0.3]`: `Xte_noisy = add_gaussian_noise(Xte, sigma, rng)`; accuracy of the Stage 1 model on `Xte_noisy`; accuracy of the Stage 2 model on `pca.transform(Xte_noisy)[:, :K_STAR]`. Table `reports/tables/s2_noise.tex`: columns sigma, Raw-pixel acc, PCA-k acc, Drop (raw), Drop (PCA), with a sigma = 0 row for the clean numbers.
12. Figure `noise_examples.pdf`: one test image, 2 rows x 4 columns: top row the image at sigma 0, 0.1, 0.2, 0.3; bottom row the PCA-`K_STAR` reconstruction of each, to show the smoothing. Figure `noise_acc.pdf`: accuracy vs sigma for the two models.

### B.2.3 Outputs checklist

Figures: `explained_variance.pdf`, `eigenhands.pdf`, `reconstructions.pdf`, `k_sweep_acc.pdf`, `k_sweep_time.pdf`, `noise_examples.pdf`, `noise_acc.pdf`. Tables: `s2_k_sweep.tex`, `s2_noise.tex`. Models: `stage2_pca.joblib`, `stage2_softmax.joblib`.

### B.2.4 Checks

- EVR is monotone, reaches about 1.0 at 500 or less.
- Reconstruction MSE decreases with `k`.
- Fit time at small `k` is much smaller than raw; if not, record the machine state (other load) and rerun once.
- The k=784 raw row matches the Stage 1 numbers exactly (same model file).

### B.2.5 Your steps in Phase 2

Decide `k*` when asked. After the run: Components, Number of components, Noise, Prediction vs. result, AI-use note. Then read ISLP 10.3, 10.7, 10.9 and write Stage 3 self-check answers and predictions.

## B.3 Phase 3 - Stage 3, CNN

### B.3.1 Inputs

Same data and split; Stage 1 and Stage 2 model files; your Stage 3 predictions; `torch` importable.

### B.3.2 `src/signlang/cnn.py`

```python
class SmallCNN(nn.Module):
    conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
    conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
    pool  = nn.MaxPool2d(2)
    fc    = nn.Linear(32 * 7 * 7, 24)

    def features(self, x):  # x: (n, 1, 28, 28)
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        return x.flatten(1)   # (n, 1568)

    def forward(self, x):
        return self.fc(self.features(x))   # logits; softmax lives in the loss
```

- `count_parameters(model) -> list of (name, count)` and total.
- `train(model, Xtr, ytr, Xva, yva, max_epochs=30, batch_size=128, lr=1e-3, patience=5, seed=42, device="cpu") -> history` where history is a DataFrame with columns epoch, train_loss, train_acc, val_loss, val_acc, seconds. Uses `torch.optim.Adam`, `nn.CrossEntropyLoss`, shuffles with a seeded generator, `num_workers=0`. Early stopping on val_loss with the given patience; restores the best state dict; records `best_epoch`.
- `predict(model, X, batch_size=1024) -> y_pred` and `predict_proba`.
- `extract_features(model, X) -> (n, 1568)` numpy.
- `save(model, path)` / `load(path)`.

### B.3.3 `notebooks/stage3_cnn.ipynb`

1. Imports, seed, `torch.manual_seed(42)`, `torch.use_deterministic_algorithms(True, warn_only=True)`, load data and split, reshape to (n, 1, 28, 28).
2. Build model; print `count_parameters` per layer and total. (Compare with your self-check 1 answer: conv1 = 160, conv2 = 4,640, fc = 37,656.)
3. Train with the B.3.2 defaults inside `Timer`. Print best epoch and total epochs. Save `models/stage3_cnn.pt`.
4. Curves: loss (train, val) and accuracy (train, val) vs epoch, two panels, best epoch marked with a vertical line -> `reports/figures/stage3/curves.pdf`. Table `reports/tables/s3_training.tex`: epochs run, best epoch, train/val loss and acc at best epoch, training seconds, parameter count.
5. **Test, once:** CNN test accuracy and macro-F1.
6. Load Stage 1 and Stage 2 models; compute (or reload from the Stage 1/2 tables) their test accuracy; table `reports/tables/s3_comparison.tex`: Model, Features, Number of features, Test acc, Macro-F1, Training time (s).
7. Feature space on the **validation split** (not test, to keep the test set for numbers only): `F_cnn = extract_features(model, Xva)`; `PCA(2).fit_transform` on `F_cnn` and separately on `Xva`. Scatter each with the 24-colour palette, one shared legend, same figure size -> `feature_space_raw.pdf`, `feature_space_cnn.pdf`. Silhouette score (`sklearn.metrics.silhouette_score`, labels = letters) on the 2D projections and on the full-dimensional features, computed on a fixed random subsample of 5,000 val images for speed -> `reports/tables/s3_silhouette.tex`: rows Raw pixels, CNN features; columns Silhouette (2D), Silhouette (full).
8. Shift test: for `s in [1, 2, 3]` and direction in `[(s,0), (-s,0), (0,s), (0,-s)]`: `Xs = shift(Xte_images, dx, dy)`; accuracy of Stage 1 model on `Xs.reshape(-1, 784)`, Stage 2 model on `pca.transform(...)[:, :K_STAR]`, CNN on `Xs[:, None]`. Table `reports/tables/s3_shift.tex`: rows Raw pixels, PCA + softmax, CNN; columns Shift 0, 1, 2, 3 (averaged over the four directions). Appendix table `s3_shift_directions.tex` with every direction. Figure `shift_acc.pdf`: accuracy vs shift for the three models. Figure `shift_examples.pdf`: one test image at shift 0, 1, 2, 3 to the right.
9. Optional bonus: if `data/own_hands/` contains images, run `tools/prepare_own_hands.py` logic (convert to grayscale, crop to square, resize to 28 x 28 with `PIL`, scale to [0,1]; optionally invert if the background is dark) and predict with the CNN; grid of your images with predicted and true letter in titles -> `own_hands.pdf`. Add `pillow` to `requirements.txt` only if this is used (log in TODO). See deviations C-7 and C-8.

### B.3.4 Outputs checklist

Figures: `curves.pdf`, `feature_space_raw.pdf`, `feature_space_cnn.pdf`, `shift_examples.pdf`, `shift_acc.pdf`, optionally `own_hands.pdf`. Tables: `s3_training.tex`, `s3_comparison.tex`, `s3_silhouette.tex`, `s3_shift.tex`, `s3_shift_directions.tex`. Model: `models/stage3_cnn.pt`. See deviation C-6.

### B.3.5 Checks

- Parameter counts match the hand calculation.
- Early stopping triggered before 30 epochs, or the curves show no overfitting by epoch 30 (then say so).
- Shift 0 column equals the clean test accuracies in `s3_comparison.tex`.
- Shifts are implemented with edge replication (no black bars) — inspect `shift_examples.pdf`.

### B.3.6 Your steps in Phase 3

Optional photos. After the run: Training, Comparison, Learned feature space, Robustness, Prediction vs. result, AI-use note.

## B.4 Phase 4 - Final report and defense

1. `reports/final/report.tex` `\input`s `../stage1/body.tex`, `../stage2/body.tex`, `../stage3/body.tex` (each stage report is split into `report.tex` = wrapper with preamble and `body.tex` = sections, so the same body compiles alone and inside the final report), then the narrative section and the final AI-use note, which you write.
2. `planning/DEFENSE_PREP.md`: around 30 questions an examiner could ask, each with a pointer to the Part A section and the report section where the answer lives. No answers.
3. Clean-venv reproducibility: `py -3.14 -m venv .venv_check`, install, `jupyter nbconvert --execute` on all four notebooks in order, `latexmk -pdf` on all four reports. Compare the regenerated tables with the committed ones; small floating-point differences in times are expected, accuracies should match exactly for Stages 1-2 and to within 0.5 pp for Stage 3 (CPU determinism caveats).
4. Grep submission-facing files for `planning`, `AGENTS`, `TODO`, `FIXME`, `fill`, `write here`. Must be empty. See deviation C-1.

---

# Part C - Deviations from the plan

Rule: whenever an agent (or the student) implements something differently from Part B, append an entry here **in the same session**. Use the template. Number entries C-1, C-2, ... in order. Add a one-line pointer "See deviation C-n" to the affected Part B section. Never rewrite Part B to match; Part B stays the original plan so the difference is visible.

Future agents: read this part before Part B. Entries here override Part B.

## Template

```
### C-n: <short title>
- Date: YYYY-MM-DD
- Phase: 0 / 1 / 2 / 3 / 4
- Part B section affected: B.x.y
- Planned: <what Part B says>
- Done instead: <what was actually implemented>
- Why: <reason: bug, library limitation, result-driven, student decision, time>
- Effect on results: <none / which tables and figures changed and how>
- Decided by: agent / student / both
- Follow-up: <none / items added to TODO.md>
```

## Entries

### C-1: Planning files stay visible; marker sweep no longer looks for `planning` or `AGENTS`
- Date: 2026-11-04
- Phase: 4 (decided before Phase 0)
- Part B section affected: B.4, step 4
- Planned: grep submission-facing files for `planning`, `AGENTS`, `TODO`, `FIXME`, `fill`, `write here`; all must be absent.
- Done instead: grep only for leftover markers (`TODO`, `FIXME`, `fill in`, `write here`). Mentioning `planning/` or `AGENTS.md` is allowed, and both stay committed.
- Why: decision D-15. The course PDF asks for honest AI-use disclosure, so nothing about AI use is hidden.
- Effect on results: none.
- Decided by: student (both team members)
- Follow-up: the `.gitignore` lines for hiding `planning/` and `AGENTS.md` were removed; the related TODO item was replaced.

### C-2: Duplicate groups found with correlation distance, 30 neighbours and a stability-based threshold
- Date: 2026-11-07
- Phase: 0
- Part B section affected: B.0.3 (`split.duplicate_groups`), B.0.5 cells 4-6; PRD Section 7 steps 1-4
- Planned: PCA to 50 dimensions on `x/255` pixels; per-label 10-nearest-neighbour graph with cosine distance; histogram of 1st-neighbour distances; threshold at the valley between its two modes; pass if bimodal and 800-4,000 groups, otherwise fall back to a stratified random split.
- Done instead:
  1. Distance = 1 - Pearson correlation between two images (cosine distance after standardising each image to mean 0, std 1), on all 784 pixels, no PCA.
  2. 30 same-label neighbours per image instead of 10.
  3. Histogram over all 30-neighbour distances on a log axis (`dup_distance_hist.pdf`), instead of 1st-neighbour distances on a linear axis.
  4. Threshold chosen where the number of groups is most stable: on a log grid of 21 thresholds from 0.001 to 0.1, the step with the smallest relative change in group count; threshold = geometric midpoint of that step. Extra figure `reports/figures/stage1/dup_threshold_sweep.pdf` (group count vs threshold).
  5. `duplicate_groups` returns a dict (group ids, all edge distances, threshold, grid, group counts) instead of a 3-tuple.
  6. Extra diagnostic in the notebook and in `split_v1.json`: for each validation image, the distance to the closest same-letter training image, under both splits.
- Why: the planned method was tried first and failed its own pass criterion. The 1st-neighbour histogram was unimodal on a linear axis; at its log-scale valley there were ~23,000 groups, and thresholds large enough to give ~1,700 groups chained images into blobs of up to 100. Two reasons, both checked by looking at image pairs: (a) Kaggle's augmentation changes brightness and contrast, and cosine distance on dataset-centred PCA scores is not invariant to that, while correlation is; (b) each photo has ~21 copies, so an image's 1st neighbour (and its first 10) is almost always another copy, and the "different photo" distances never appear in a 1st-neighbour or 10-neighbour histogram. With 30 neighbours both modes appear. The group count is flat (1,394 -> 1,198) for every threshold between 0.008 and 0.04, which is the sign of real structure, so the threshold is taken from that plateau rather than from a histogram valley (the histogram has three modes: exact copies ~1e-4, filtered/rotated copies ~3e-3, different photos ~0.2).
- Effect on results: the split is group-aware as D-4 intended, so no fallback was needed. Threshold 0.0178; 1,281 groups; median group size 21 (825 groups have exactly 21 images; 8 singletons; largest group 84 = 4 x 21). `GroupShuffleSplit` with seed 42 left one letter with fewer than 100 validation images, so seed 43 was used as B.0.3 prescribes (recorded in `split_v1.json`); 22,003 train / 5,452 val. Validation share per letter ranges from 0.10 (R) to 0.32 (P), so the group split is less balanced per letter than the random split. Leakage check: 99.9% of random-split validation images have a copy of the same photo in the training part; 0% for the group split. The PRD's "~1,700 photos x ~16 copies" estimate is superseded by ~1,280 photos x ~21 copies.
- Decided by: agent (the student may ask for a different threshold rule; any change means rebuilding the split before Phase 1)
- Follow-up: TODO item "If duplicate groups are not recoverable..." closed as not needed. Optional: show `dup_threshold_sweep.pdf` in the Stage 1 report next to `dup_distance_hist.pdf` if the student wants it. Student chose to show it (2026-11-11, D-16); it is a separate figure after the duplicates figure in `reports/stage1/body.tex`.

### C-3: Stage 2 refits the raw-pixel reference model instead of only loading it
- Date: 2026-11-20
- Phase: 2
- Part B section affected: B.2.1, B.2.2 steps 1, 6 and 11; B.2.4 last check
- Planned: load `models/stage1_softmax.joblib` and `C*`, and take the raw-pixel fit time and validation accuracy from Stage 1 as the `k = 784 (raw)` reference row.
- Done instead: the Stage 2 notebook refits the softmax on raw pixels at `C* = 0.1` (written as a constant, from `s1_C_sweep.tex`) and times that fit. If `models/stage1_softmax.joblib` exists, the notebook asserts that the refit gives identical validation predictions; if it does not exist, the refit is saved under that name. The refit is the raw-pixel model used for the reference row, the raw test accuracy and the noise test. Smaller additions: the cumulative explained-variance panel uses a log k axis; the notebook prints and asserts the mean validation reconstruction MSE at k = 10, 50, 150 (B.2.4 check); the k-sweep table marks the chosen k with "(chosen)"; both models in the noise test receive the same noisy copies of the test set.
- Why: `models/` is not in git, so the Stage 1 model file is missing on any computer that did not run Stage 1. The training-time comparison is a required deliverable, and a time measured on another computer or under other load is not comparable with the PCA fit times.
- Effect on results: none on accuracy (lbfgs on the same data and C gives the same model; the assert checks this when the file exists). The raw-pixel fit time in `s2_k_sweep.tex` and `k_sweep_time.pdf` comes from the Stage 2 run, so it can differ from the time in `s1_C_sweep.tex`.
- Decided by: agent
- Follow-up: none. Correction 2026-11-22: the "none on accuracy" claim does not hold across computers; see C-4.

### C-4: Stage 1 model file unavailable; Stage 2 and 3 use a refit from another computer
- Date: 2026-11-22
- Phase: 2
- Part B section affected: B.2.1 (inputs: `models/stage1_softmax.joblib`); also B.3.1 for Stage 3
- Planned: Stage 2 (and later Stage 3) use the Stage 1 model file, or, per C-3, a refit that is identical to it.
- Done instead: Stage 1 ran on a computer the team no longer has access to, so its `models/stage1_softmax.joblib` is lost. The Stage 2 notebook's existing "no saved model" branch is used: the raw-pixel model is refit at `C* = 0.1` on this computer and saved as `models/stage1_softmax.joblib`, and that refit is the raw-pixel model for Stage 2's reference row, raw test accuracy and noise test, and for Stage 3's comparisons. Stage 1 tables, figures and prose are not rerun and stay as reported.
- Why: lbfgs stops at a tolerance, and floating-point differences between machines and library builds change where it stops. Checked 2026-11-22: Stage 1 (other computer) 429 iterations, val acc 0.658, test acc 0.660; refit in this computer's `.venv` (scikit-learn 1.9.1) 393 iterations, val acc 0.659, test acc 0.659. A first refit was accidentally made with a non-project kernel (scikit-learn 1.8.0, 433 iterations); that file was deleted and must not be used.
- Effect on results: the raw-pixel numbers in Stage 2 (and Stage 3) can differ from the Stage 1 tables by about 0.1 percentage points (a handful of test images). Fit times also differ because they are measured on another machine. Conclusions are unaffected at that scale, but the reports should not mix the Stage 1 numbers and the refit numbers in one comparison without saying so.
- Decided by: student (2026-11-22: refit in Stage 2 only; Stage 1 not rerun)
- Follow-up: run notebooks only with the project `.venv` kernel (added to TODO). The student may mention the difference in the Stage 2 report.
- Correction 2026-11-24: the original Stage 1 model was not lost. `models/stage1_softmax.joblib` on Aia's computer (dated 2026-11-12, 429 iterations) is the Stage 1 model. Stage 2 was rerun headlessly on that computer; its refit at C = 0.1 took 429 iterations and agreed with the saved model on every validation prediction (the notebook's assert passed). The Stage 2 raw-pixel row and noise-test raw column now use the Stage 1 model itself (val 0.658, test 0.660), so Stage 1 and Stage 2 numbers can be compared directly and the difference described above no longer applies. Fit times in `s2_k_sweep.tex` come from this run and differ from the Stage 1 table (machine load). The PCA rows changed by at most 0.001.

### C-5: Noise test extended to sigma = 0.4
- Date: 2026-11-22
- Phase: 2
- Part B section affected: B.2.2 steps 11 and 12
- Planned: noise levels sigma in {0.1, 0.2, 0.3} (D-7); `noise_examples.pdf` with 2 x 4 panels.
- Done instead: `SIGMAS = [0.1, 0.2, 0.3, 0.4]`. The table `s2_noise.tex` gets a sigma = 0.4 row, `noise_acc.pdf` a fourth point, `noise_examples.pdf` becomes 2 x 5 panels.
- Why: student's choice, to see the trend beyond 0.3. Added after the 0.1-0.3 results had been seen; it is exploration of the trend, not a choice made from the test set (both models were already fixed).
- Effect on results: none on the existing rows. The 0.4 noise is drawn after the other three levels from the same `default_rng(42)`, so the 0.1, 0.2 and 0.3 numbers are unchanged.
- Decided by: student
- Follow-up: none.

### C-6: Extra Stage 3 table with the share of unshifted accuracy kept under shifts
- Date: 2026-12-05
- Phase: 3
- Part B section affected: B.3 (shift test outputs, line 436 file list)
- Planned: shift results as `s3_shift.tex` (mean accuracy per shift) and `s3_shift_directions.tex` only.
- Done instead: an extra notebook cell after the shift table divides each model's mean accuracy at shifts 1-3 by its accuracy at shift 0 and writes `reports/tables/s3_shift_relative.tex` (percentages). The table is in the Stage 3 report's Robustness section. For this session the table was generated from the 6-decimal shift means printed by the student's 2026-12-04 run, using the same cell code, without rerunning the notebook; the next full run regenerates it.
- Why: the three models start at different accuracies (0.660, 0.649, 0.846), so the absolute drop alone makes the CNN look least robust; the relative share is the fairer comparison. Student decision after discussing both measures.
- Effect on results: none on existing tables. New values: raw 91.7 / 70.3 / 50.5 %, PCA 92.3 / 69.9 / 50.0 %, CNN 92.2 / 75.3 / 55.1 % at shifts 1 / 2 / 3.
- Decided by: student
- Follow-up: the Phase 4 reproducibility run must regenerate `s3_shift_relative.tex` and confirm it matches.

### C-7: Own-hands bonus: EXIF rotation, area resizing, and a per-photo table
- Date: 2026-12-11
- Phase: 4 (Stage 3 bonus, moved from Phase 3)
- Part B section affected: B.3.3 item 9
- Planned: grayscale, square crop, resize to 28 x 28 with PIL, scale to [0,1], optional invert; a grid of photos with true and predicted letter -> `own_hands.pdf`.
- Done instead: the same steps, plus (a) the phone's EXIF rotation is applied first so photos are upright, (b) the crop is the largest centred square and the resize uses PIL's BOX (area-averaging) filter, the same as the planned OpenCV area interpolation in the Phase 5 demo, (c) inversion is off by default, (d) the notebook also shows a per-photo table (probability of the predicted letter, probability of the true letter, rank of the true letter) and prints accuracy and top-3 accuracy. The table is only displayed, not exported. Files whose letter is not one of the 24 (J, Z, typos) are skipped with a message.
- Why: phone photos are often stored sideways with an EXIF flag; area averaging is the standard way to shrink a large photo without aliasing; the rank of the true letter shows near misses that plain accuracy hides on a handful of photos.
- Effect on results: none on any stage table or figure; the cell does nothing while `data/own_hands/` is empty.
- Decided by: agent (default; the student may change it before the photos are run)

### C-8: `own_hands.pdf` made by a separate Stage 3 run; committed Stage 3 results kept
- Date: 2026-12-11
- Phase: 4
- Part B section affected: B.3.3 item 9, B.4 item 3
- Planned: the bonus cell runs as part of the Stage 3 run whose numbers are in the report.
- Done instead: `models/stage3_cnn.pt` was not on the computer with the photos (user folder `lovel`), so the whole notebook was rerun there. That run gave CNN test 0.845 (committed 0.846), raw-pixel test 0.659 (committed 0.660, because this computer holds the Stage 2 refit of the raw model, see C-4), CNN training time 115.9 s (committed 86.37 s), and shift cells within 0.002 of the committed tables; early stopping again after 9 epochs, best epoch 4. The committed tables, figures and notebook outputs were restored; only `reports/figures/stage3/own_hands.pdf` from this run was kept, and the two bonus cells were added without outputs. Own-photo result of this run: 0/5 correct, true letter in the top 3 for 1/5 (first photo set: hand small in the frame, everything predicted as G or P). The student then replaced the photos with closer shots (same letters, same file names); predicted with the same saved `stage3_cnn.pt`, without retraining: 1/5 correct (V), true letter in the top 3 for 1/5. `own_hands.pdf` now shows the second set. The first set is kept outside the repository. A copy of the executed notebook was kept outside the repository. Update 2026-12-12: 10 more photos (A_2, B_2, C_1, D_1, F_1, S_2, U_1, V_2, W_2, Y_1; phone camera, hand filling the frame, dark knitted background; originals in `docs/IMG_20261212_*.jpg`) added next to the 5 earlier ones, labels confirmed by the student. All 15 predicted on Aia's computer with the committed Dec 4 `models/stage3_cnn.pt` (the model behind the Stage 3 tables), with the bonus cell's code run as a script, without rerunning the notebook: 2/15 correct (V_1, W_2), true letter in the top 3 for 3/15; 8 of the 10 new photos predicted as W. Diagnostic (not in the report): mean brightness of the top, left and right edge pixels is 0.27-0.39 for the new photos, against 0.65 on average for the training images (5th percentile 0.46), so their backgrounds are darker than almost all training images. Same day, 7 more photos on a plain light-grey wall (B_3, C_2, S_3, U_2, V_3, W_3, Y_2; originals `docs/IMG_20261212_1216*.jpg` and `_1219*.jpg`) to test the background explanation: edge brightness 0.55-0.67 and hand darker than the background, both typical of the training images (training: edge 0.65, centre minus edge -0.08, hand darker than the edge in 79% of images). Result 0/7 (mostly T and P; C predicted as O). Their contrast is at the low end of the training images (pixel std 0.09-0.14 against a training mean of 0.158, 5th percentile 0.102), and side-by-side plots show softer, less sharply lit hands than the dataset's. All 22 together: 2/22 correct, true letter in the top 3 for 3/22. `own_hands.pdf` now shows all 22. Exploration, not in the pipeline or the figure: two automatic contrast fixes applied to all 22 photos after the 28x28 step (1-99 percentile stretch; matching each photo's mean and std to the training averages 0.57 and 0.158) gave 3/22 and 2/22 correct, so low contrast is not the main cause. The preprocessing in `tools/prepare_own_hands.py` is unchanged. Same day, 5 photos by the second team member (Mohamed; A, B, S, V, W, the letters of the first set; files `*_m1.jpeg`, originals `docs/IMG_3630-3634.jpeg`; portrait phone photos, plain light wall, hand centred; edge brightness 0.73-0.76, pixel std 0.14-0.17, both within the training range): 0/5 correct (predicted T three times, O, F). All 27 together: 2/27 correct. Conclusion recorded for the student: the CNN does not generalise to new people and photo setups; its test accuracy holds for images from the same dataset. `own_hands.pdf` now shows all 27. All three models on the 27 photos (student's request; course PDF asks only for the best model; student's prediction before the run: "they will be worse" than the CNN): raw pixels 1/27, top 3 2/27, mean rank of true letter 13.9; PCA + softmax 1/27, 2/27, 13.7; CNN 2/27, 3/27, 11.0. Chance level is 1/24 per photo (about 1.1 of 27; mean rank 12.5). Raw and PCA predict the same letter for 25 of 27 photos. Run as a script with the saved models. Added the same day as an extra table `reports/tables/s3_own_hands_models.tex` (Model, Correct, True letter in top 3, Mean rank of true letter), written by a new notebook cell right after the bonus cell (added without outputs; the table was generated with the same cell code as a script, without rerunning the notebook), and shown in the report's "Own hand photos" section.
- Why: the student's Stage 3 prose quotes the committed numbers; the differences are within the 0.5 pp CPU tolerance of B.4.
- Effect on results: none on any table. `own_hands.pdf` comes from a CNN trained in a different run from the one behind the Stage 3 tables. The Phase 4 reproducibility run regenerates everything, including the figure, from one run.
- Decided by: student

### C-9: Live demo uses its own CNN, trained on public datasets with augmentation
- Date: 2026-12-12
- Phase: 5
- Part B section affected: none (Phase 5 has no Part B section); PRD D-13 and D-17, AGENTS.md Section 5
- Planned: the demo uses only the trained Stage 3 CNN.
- Done instead: a separate model, `models/demo_cnn.pt`, with the same architecture. Training data (`demo/prepare_data.py`, seed 42, 48,000 images): Surrey signers A-D (24,000), debashishsau (9,600 plus 2,400 rotated cutouts), kapillondhe (4,800), Sign Language MNIST Stage 3 training split (7,200). Validation: Surrey signer E. Augmentation: mirroring, rotation, zoom, shift, light, contrast, noise. SigNN was left out because its hands need cropping, which needs a hand detector; 711 of its images are also in danrasband. The other datasets were too repetitive.
- Settings chosen on signer E only, 25 epochs each (best-epoch accuracy): scratch with strength 0.5 49%, scratch 1.0 48%, Stage 3 weights 0.5 44%, Stage 3 weights 1.0 40%. Final: scratch, 0.5, best epoch 15.
- Why: the Stage 3 CNN gets 2/27 own photos and 4-16% on other datasets.
- Results, Stage 3 CNN -> demo CNN: signer E 6.4% -> 49.2%; danrasband 5.7% -> 14.4%; own photos 2/27 -> 13/27 (top 3: 3 -> 20); Kaggle test 84.5% -> 53.6%. Own photos on the dark knitted background 3/10, all others 10/17. Weakest letters on signer E: Q, O, P, K, T. An earlier 40-epoch run from the Stage 3 weights with strength 1.0 (own photos 12/27, signer E 44.4%) is kept as `models/demo_cnn_finetuned.pt`. The own photos and danrasband were looked at after both runs but not used to choose settings.
- Effect on results: none on Stages 1-3; `models/stage3_cnn.pt` is unchanged.
- Decided by: student (datasets, training); agent (from scratch, augmentation, caps), to be confirmed by the student
- Follow-up: test with a real webcam.

### C-10: Larger demo CNN on hand crops, trained on the graphics card
- Date: 2026-12-13
- Phase: 5
- Part B section affected: none; PRD D-13 and D-17, AGENTS.md Sections 5 and 7
- Planned: fixed square, Stage 3 architecture, mentor approval before any hand detector, packages only in the project venv.
- Done instead: MediaPipe finds the hand and `demo/hand_crop.py` cuts out a square; a larger CNN (`demo/network.py`: 8 convolutional layers with batch norm, 1.18 million parameters, 64x64 grayscale input) reads the letter. Data in `demo/prepare_crops.py`: Surrey A-D, debashishsau, SigNN without the danrasband copies, kapillondhe, ruslanbredun, ayuraj. Validation on two people outside training: Surrey signer E and grassknoted. Test: danrasband and own photos. Images without a detected hand count as wrong in validation and test. Training (`demo/train_large_cnn.py`) uses a second environment, `.venv_gpu`.
- Why: the Stage 3 architecture underfits the varied data (C-9); the student wants the demo to work as well as possible.
- Effect on results: none on Stages 1-3.
- Decided by: student (detector, larger CNN, no approval needed); agent (architecture, data mix)
- Results (2026-12-13, GTX 1660): see C-11.

### C-11: Pooling comparison and pretrained ResNet-18 for the demo
- Date: 2026-12-13
- Phase: 5
- Part B section affected: none; PRD D-13, D-17, D-18, AGENTS.md Section 5
- Planned: one larger CNN with 2x2 pooling (C-10), no pretrained weights.
- Done instead: added `--pooling multi` (2x2, 3x3 and 5x5 max pooling side by side in every block; final maps pooled over the whole image and its quarters) and a fine-tuned ImageNet ResNet-18 (grayscale, 112x112). Short runs, 12 epochs of 40,000 images, best mean validation accuracy: single width 32 75.7%; multi width 32 79.4%; multi width 48 80.8%; multi width 32 at 96x96 80.6%; ResNet-18 84.0%. The run single width 32 at 96x96 was stopped after 5 epochs and not repeated. Multi also has more parameters and a different last layer, so the gain is not from window size alone. Width 48 at 96x96 needs about 14 GB of graphics memory and was not trained. Final runs: 40 epochs of 80,000 images. Ours (multi, width 48, 64x64, best epoch 36): surrey_E 95.0%, grassknoted 70.7%, danrasband 86.0%, own photos 22/27. ResNet-18 (best epoch 14): 93.2%, 74.3%, 87.6%, 23/27. Surrey_E and grassknoted chose the epoch; danrasband and own photos were used once, at the end. The live program follows the hand from frame to frame (MediaPipe video mode) for speed. `torchvision` added. Training saves a checkpoint every epoch and waits while `data/demo/PAUSE` exists.
- Why: the student asked for different pooling windows and for a comparison with a pretrained network.
- Effect on results: none on Stages 1-3.
- Decided by: student (pooling idea, ResNet, D-18); agent (details)

---

# Part D - Glossary

| Symbol or term | Meaning |
| --- | --- |
| $\mathbf{x}$, $x_j$ | one image as a list of 784 numbers in [0,1]; the $j$-th pixel |
| $n$ | number of training images in the split being used |
| $y$ | true letter of an image, as an integer 0-23 |
| $\mathbf{w}_c$, $w_{cj}$, $b_c$ | weights and bias of the softmax judge for letter $c$ |
| $z_c$ | score (logit) of letter $c$: $\mathbf{w}_c \cdot \mathbf{x} + b_c$ |
| $p_c$ | softmax probability of letter $c$ |
| $\ell$, $L$ | cross-entropy loss for one image; average over the training set |
| $C$ | inverse regularisation strength in scikit-learn; larger $C$ = weaker penalty |
| $\lVert \mathbf{w} \rVert_2^2$ | sum of squared weights (L2 norm squared) |
| validation set | part of the training data held out for choosing hyperparameters |
| group split | a validation split where near-duplicate images stay on one side |
| accuracy | fraction of correct predictions |
| macro-F1 | mean over letters of the per-letter F1 score |
| confusion matrix | 24 x 24 table of true letter (row) vs predicted letter (column) |
| $\boldsymbol{\mu}$ | mean training image |
| $\boldsymbol{\Sigma}$ | 784 x 784 covariance matrix of the centred training images |
| $\mathbf{v}_m$, $\lambda_m$ | $m$-th principal component (eigen-hand) and its variance (eigenvalue) |
| EVR($k$) | fraction of total variance explained by the first $k$ components |
| $k$ | number of principal components kept |
| $z_m$ | coordinate of an image along component $m$ |
| $\hat{\mathbf{x}}$ | reconstruction of an image from $k$ components |
| $\sigma$ | standard deviation of the Gaussian noise added in the noise test |
| filter / kernel $\mathbf{K}$ | 3 x 3 grid of weights slid over the image |
| feature map $h_{r,s}$ | output of a filter at position $(r,s)$ |
| padding | zeros added around the border so the output keeps the input size |
| weight sharing | using the same filter weights at every position |
| ReLU | $\max(0, h)$ |
| max pooling | keeping the largest value in each 2 x 2 block |
| equivariance | the output moves when the input moves |
| logits | the 24 scores before softmax |
| epoch | one pass over all training images |
| mini-batch | the 128 images processed per gradient step |
| learning rate | step size of the optimiser (0.001) |
| Adam | an adaptive variant of stochastic gradient descent |
| early stopping | stop training when validation loss stops improving; keep the best weights |
| overfitting | training loss falls while validation loss rises |
| silhouette score | number in [-1, 1] measuring how tightly points cluster by label |
| shift test | evaluating on test images moved by 1-3 pixels, edge replicated |
| seed | the fixed random-number starting point (42) |
