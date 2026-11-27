# Generative vs. Discriminative Linear Models for Text Classification

**A Pattern Recognition project using five categories from the UCI Twenty Newsgroups dataset.**

This project compares a **generative classifier**, Multinomial Naive Bayes (MNB), with a **discriminative classifier**, multiclass logistic regression (softmax), implemented with **matrix-free Newton–Conjugate Gradient (Newton-CG)** optimization. The comparison covers classification quality, ranking, probability calibration, and performance with small training samples.

## Dataset

- **Source:** [Twenty Newsgroups — UCI Machine Learning Repository, Dataset 113](https://archive.ics.uci.edu/dataset/113/twenty+newsgroups)
- **Official archive used by the notebook:** `https://archive.ics.uci.edu/static/public/113/twenty%2Bnewsgroups.zip`
- **Selected original newsgroups (five classes):**
  1. `comp.graphics`
  2. `rec.autos`
  3. `rec.sport.baseball`
  4. `sci.med`
  5. `sci.space`

The notebook reads the `20_newsgroups.tar.gz` file inside the UCI ZIP archive. It does **not** use synthetic news examples. The selected labels are five *original categories*, not newly merged super-classes.

### Data preparation

The processing pipeline:

1. Removes the email/news header at the first blank line.
2. Filters some quoted replies, simple signature markers, and selected transport artifacts.
3. Normalizes whitespace and excludes very short messages (fewer than 80 characters or 12 words).
4. Removes exact duplicates based on a normalized, case-insensitive document fingerprint.
5. Randomly samples up to **700 documents per class** (`SEED = 42`).
6. Performs a **stratified 64% / 16% / 20%** train/validation/test split.
7. Fits the vocabulary and IDF **only on training data** to reduce feature-extraction leakage.

This is partial cleaning, **not a guarantee of noise-free text**: spelling mistakes, remaining quoted material, and topic overlap may still exist. This notebook uses a newly sampled split rather than the canonical pre-defined benchmark split.

### Dataset statistics from the executed notebook

| Item | Value |
|---|---:|
| Documents after initial cleaning (selected categories) | 4,757 |
| Documents sampled for the experiment | 3,500 |
| Training samples | 2,240 |
| Validation samples | 560 |
| Test samples | 700 |
| Samples per class (train / val / test) | 448 / 112 / 140 |
| Vocabulary features | 450 |
| Training count-matrix density | 4.099% |
| Training count-matrix sparsity | 95.901% |

The fitted training count matrix has shape **`(2240, 450)`**. The low density is characteristic of text: a typical document contains only a fraction of the complete vocabulary.

## Methods

### 1. Feature representations

- **Multinomial Naive Bayes:** raw nonnegative word counts from `CountVectorizer(max_features=450, min_df=2, stop_words='english')`.
- **Softmax regression:** L2-normalized TF-IDF using `TfidfTransformer(smooth_idf=True, norm='l2')` applied to the count matrix.

Both feature transformations are fitted using the **training split only**. Because the two classifiers use different feature representations, this experiment compares the two complete pipelines rather than isolating the model family as the *only* difference.

### 2. Generative classifier — Multinomial Naive Bayes

MNB estimates class priors and class-specific token probabilities, assuming conditional independence of tokens given the class:

\[
P(y=c\mid x) \propto P(y=c)\prod_{j=1}^{V} P(w_j\mid c)^{x_j}.
\]

Its additive smoothing parameter is tested over `alpha = [0.1, 1.0, 10.0]`, with both `fit_prior=False` and `fit_prior=True`. The notebook selects a candidate using a **BIC-style score** based on the training joint log-likelihood, up to a common document-specific multinomial constant:

\[
\mathrm{BIC} = -2\log\hat L + q\log n.
\]

**Selected:** `alpha = 0.1`, `fit_prior = False`.

> **Methodological caveat:** Standard BIC is an asymptotic criterion for maximized likelihoods under regularity assumptions. Applying this form to smoothed MNB is approximate. In particular, changing smoothing strength does not change the nominal parameter count.

### 3. Discriminative classifier — Softmax regression

The notebook implements a custom `SoftmaxIRLS` classifier. It learns class probabilities directly:

\[
P(y=k\mid x)=\frac{\exp(w_k^Tx+b_k)}{\sum_j\exp(w_j^Tx+b_j)}.
\]

- Objective: multinomial negative log-likelihood (cross-entropy) plus L2 regularization.
- Optimization: SciPy `minimize(method='Newton-CG')`, with an analytical gradient and **Hessian–vector products** (`hessp`).
- Parameterization: one class used as the baseline (zero logit), removing redundant softmax parameters.
- Intercepts are **not** L2-penalized.
- Hyperparameter search: `l2 = [0.1, 1.0, 10.0]`, selected by **validation Macro-F1**.

**Selected:** `l2 = 1.0` (validation Macro-F1 = **0.7655**; **13** Newton iterations; optimizer reported successful termination).

The implementation uses Newton-CG as an **IRLS/Newton-style second-order method**; it does not explicitly form or invert a full Hessian or call scikit-learn's `LogisticRegression` to fit softmax.

## Evaluation metrics

The models are evaluated once on the **held-out 700-document test split** using:

- **Macro-F1 (higher better):** equal-weight average of per-class F1 scores.
- **Macro ROC-AUC, one-vs-rest (higher better):** how well class probabilities rank each class against the other four.
- **Macro Average Precision (higher better):** summary of one-vs-rest precision–recall ranking.
- **Multiclass Brier score (lower better):** mean sum of squared class-probability errors; the notebook uses the *unhalved* multiclass definition.
- **Top-label Expected Calibration Error, 10 bins (lower better):** weighted difference between average predicted confidence and empirical accuracy in confidence bins.

The notebook also displays **confusion matrices**, **reliability diagrams**, **per-class precision–recall curves**, and **small-data learning curves**.

## Experimental results

**Measured outputs from the executed notebook** (UCI Twenty Newsgroups; selected and cleaned 5-class sample; random seed 42):

| Metric | Multinomial Naive Bayes | Softmax (Newton-CG) | Preferred |
|---|---:|---:|---|
| Macro-F1 ↑ | 0.7550 | **0.7882** | Softmax |
| Macro ROC-AUC (OvR) ↑ | 0.9451 | **0.9502** | Softmax |
| Macro Average Precision ↑ | 0.8599 | **0.8786** | Softmax |
| Multiclass Brier ↓ | **0.3473** | 0.3719 | Naive Bayes |
| 10-bin top-label ECE ↓ | **0.1149** | 0.2179 | Naive Bayes |

**Interpretation:** Softmax yielded better **hard-label classification** and probability **ranking**, while MNB had better Brier and top-label ECE scores on this test split. Higher Macro-F1 does **not** necessarily imply better-calibrated probabilities. These are results for this configuration and split, not claims about every text dataset.

### Small-sample experiment

The notebook retrains both models on balanced subsets with **8, 25, 60, and 120 training examples per class**, using two repeated draws at each size. It keeps the vocabulary/IDF learned from the full training split fixed to focus on the effect of labeled sample size.

| Examples per class | MNB Macro-F1 (mean) | Softmax Macro-F1 (mean) |
|---|---:|---:|
| 8 | 0.4453 | **0.4887** |
| 25 | 0.6385 | **0.6459** |
| 60 | 0.6753 | **0.6972** |
| 120 | **0.7361** | 0.7336 |

This experiment does **not** show a universal small-data advantage for either method: softmax was ahead at three of four tested subset sizes, while MNB was marginally ahead at 120 examples/class. Two repetitions provide only limited uncertainty estimation.

## How to run

### Requirements

- Python 3.10+ recommended
- Jupyter Notebook or JupyterLab (or Google Colab)
- Python packages: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `ipython`

Install locally:

```bash
python -m pip install jupyter numpy pandas scipy scikit-learn matplotlib ipython
```

### Steps

1. Clone or download this project and open the notebook.
2. Use the existing executed notebook, or rerun to reproduce the analysis:

   ```bash
   jupyter notebook "Twenty_Newsgroups_UCI_Generative_vs_Discriminative (1).ipynb"
   ```

3. Run all cells, top to bottom. The notebook attempts to download the **official UCI ZIP archive** automatically when it is not already available.
4. If downloading is restricted, manually download the archive from the [UCI dataset page](https://archive.ics.uci.edu/dataset/113/twenty+newsgroups), rename it to **`twenty+newsgroups.zip`** if necessary, and place it in the notebook's working directory. The ZIP must contain `20_newsgroups.tar.gz`.
5. Inspect the output tables and embedded plots after execution.

No Kaggle account, API key, or separate manually created CSV is required.

### Suggested repository layout

```text
.
├── README.md
├── Twenty_Newsgroups_UCI_Generative_vs_Discriminative (1).ipynb
└── twenty+newsgroups.zip   # optional: download locally; usually do not commit
```

The dataset archive is not necessary to commit; the notebook can download it. If using a different working directory, adjust `ARCHIVE_PATH` in the first code cell.

## Limitations and possible extensions

- Comparison is between **MNB on counts** and **softmax on TF-IDF**, so effects of classifier choice and representation are intertwined.
- Text cleaning is partial and may leave residual noise; removing headers helps avoid obvious metadata leakage.
- The experiment uses five selected original categories and a custom sampled split; its scores are **not directly comparable** to published full-20-class benchmarks.
- MNB's BIC-style criterion is approximate for smoothed estimates. Validation-based selection is a possible alternative.
- Only **two repetitions** are used in the small-data experiment, with no confidence intervals.
- Probability calibration could be improved using a separate calibration set or calibrated methods; calibration metrics should be interpreted alongside classification metrics.
- Future work: controlled feature comparisons, additional categories, repeated stratified runs, hyperparameter tuning, confidence intervals, Gaussian LDA/QDA on reduced-dimensional continuous features, and a Laplace evidence approximation for softmax if desired.

## Dataset attribution

**Twenty Newsgroups**, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/113/twenty+newsgroups

Please consult the repository entry for the dataset's original description, attribution, and redistribution guidance.

## Summary

This project illustrates that **discriminative softmax regression can produce better classification and ranking**, while a **generative Naive Bayes classifier can produce better probability scores** on the same held-out dataset. Evaluating both prediction labels and predicted probabilities provides a more complete comparison than relying on accuracy alone.
