# In-Context Learning Below One Percent

**Tabular foundation models vs gradient-boosted trees for card fraud detection**

Prakash Bhabad · IIIT Hyderabad · 2026

> **Status (25 Nov 2026):** XGBoost and uniform-context foundation models done (5 seeds); first context-policy comparison done (TabICLv2); leakage, duplicate, memorisation and significance checks passed; mid-evaluation done ([slides](docs/mid_evaluation_slides.pdf)). Proposal: [`docs/proposal.pdf`](docs/proposal.pdf). Step-by-step record: [`docs/PROJECT_LOG.md`](docs/PROJECT_LOG.md). Final submission: 30 Nov 2026.

Where each piece of code lives, with clickable links: [`CODE_MAP.md`](CODE_MAP.md).

## Extension: access request triage (notebook 11)

The same pipeline applied to a different rare decision: which requests for new access will a manager deny? Data: the public Amazon Employee Access requests (OpenML 4135, 32,769 real requests, 5.8% denied), stratified 60/20/20 splits, 5 seeds, every choice made on validation.

| Result (test split, mean of 5 seeds) | Value |
|---|---|
| Tuned XGBoost PR-AUC (random order scores 0.058) | 0.456 |
| Calibration error before and after isotonic calibration | 0.032 to 0.006 |
| Queue read to catch about half of denials / 87% of denials | 6% / 48% |
| TabICLv2 vs XGBoost with 5,000 labelled requests (TabICLv2 3 seeds, XGBoost 5) | 0.230 vs 0.264 |

The few-labels advantage seen on fraud did not carry over to this data. A past denial is a manager's decision, not measured risk. Notebook: [`notebooks/11_access_request_triage.ipynb`](notebooks/11_access_request_triage.ipynb) · one-page PRD: [`docs/access_request_triage_prd.md`](docs/access_request_triage_prd.md) · prototype review screen (download and open): [`docs/access_triage_prototype_standalone.html`](docs/access_triage_prototype_standalone.html).

---

## The question

Tabular foundation models (TabPFN v2, TabICLv2) are pretrained once and then make predictions from a labelled table passed in as context, with no training on the new dataset. Published results show them matching or beating tuned gradient-boosted trees, but those benchmarks either exclude heavily imbalanced data or score on accuracy and ROC-AUC, which stay high even when a model catches very little of the minority class.

Card fraud sits exactly in that gap: in the ULB dataset only 0.17% of transactions are fraud. This project asks:

1. **Does the in-context learning advantage survive as the fraud rate drops from 20% to 0.17%, measured in PR-AUC?**
2. **Does the way the context is built matter more than the choice of model family?**
3. **Does the known prevalence-threshold correction, tested only down to 5%, still hold two orders of magnitude lower?**

## Why context construction is the core problem

The foundation models are used with frozen weights, so the only thing that can be changed is which rows go into the context. TabPFN v2 takes roughly 10K context rows; at a 0.17% fraud rate a random 10K-row sample holds about 17 frauds. The project compares several ways of building that context (uniform, stratified, class-balanced, nearest-neighbour retrieval, hard-negative mining, PCA- and clustering-based selection) across context sizes of 1K to 10K rows.

## How the foundation models work

Both are transformers pretrained only on synthetic tables: tables generated from random
cause-and-effect graphs, with some labels hidden for the network to predict. After about
100 million such tables the weights are frozen. At use time `fit` only stores the context
(labelled rows) and each test row attends to those rows to get its fraud probability; test
rows never attend to each other. TabPFN v2 keeps a vector per cell and alternates attention
over features and rows (built for up to 10K rows); TabICLv2 compresses each row into one
vector first, which makes it about 8 times faster here. Papers: Hollmann et al., Nature 2025
(TabPFN v2); Qu et al., arXiv:2602.11139 (TabICLv2).

## Setup

| | Classical arm | Modern arm |
|---|---|---|
| Model | XGBoost, tuned with a 50-trial Optuna search | TabPFN v2 and TabICLv2, inference only |
| Imbalance handling | `scale_pos_weight`, SMOTE, threshold tuning | Context construction policy, ensembling over disjoint contexts |
| Fairness control | Also trained on the same k-row subsets the foundation models see | — |

Both arms share the same splits and the same scoring code. Training XGBoost on the same row budget separates the effect of the model family from the effect of how much data each model sees.

**Data:** ULB Credit Card Fraud (284,807 transactions, 0.17% fraud), with the fraud rate varied by downsampling negatives to 20%, 5%, 1%, 0.5% and 0.17%. IEEE-CIS Fraud Detection (590K transactions, ~3.5% fraud, 433 features) is used as a realism check.

## Evaluation

Accuracy is not used: predicting "no fraud" for every transaction already scores 99.83%.

- **Primary:** PR-AUC, with ROC-AUC alongside for comparison with published work, and recall when flagging only the top 1% of transactions
- **Operational:** precision at a 0.1% alert budget, recall at 0.1% false-positive rate, and F1 at the threshold picked on the validation set
- **Calibration:** expected calibration error and reliability diagrams
- **Cost:** per-record inference latency and memory, against tree inference
- **Statistics:** five stratified repeats with paired bootstrap tests, since the dataset has only 492 frauds

A negative result with a supported explanation, for example that the advantage disappears below 1% and why, counts as a result.

## Planned outputs

- PR-AUC against fraud rate for both model families, showing where they change order
- A ranked comparison of context-construction policies with effect sizes
- A verdict on where a tabular foundation model can sit in a fraud system: inline at authorisation, or in the offline review queue

## Results so far

**1. Uniform (random) context, mean ± std over 5 seeds, largest k that fits.**

| Fraud rate | k | TabICLv2 | TabPFN v2 | XGBoost, same k rows | XGBoost, all rows |
| --- | --- | --- | --- | --- | --- |
| 20% | 1K | 0.970 ± 0.007 | 0.969 ± 0.011 | 0.961 ± 0.016 | 0.966 ± 0.009 |
| 5% | 5K | 0.944 ± 0.012 | 0.932 ± 0.015 | 0.932 ± 0.009 | 0.930 ± 0.014 |
| 1% | 10K | 0.870 ± 0.034 | 0.865 ± 0.009 | 0.869 ± 0.023 | 0.894 ± 0.016 |
| 0.5% | 10K | 0.820 ± 0.046 | 0.831 ± 0.025 | 0.826 ± 0.019 | 0.881 ± 0.020 |
| 0.172% | 10K | 0.762 ± 0.020 | 0.741 ± 0.023 | 0.780 ± 0.043 | 0.865 ± 0.022 |

- Foundation models tie with full-data XGBoost at 20% and 5% and fall about 0.10 behind at 0.172%.
- On the same k rows the two families are level at large k. A random 10K context at 0.172% holds only about 16 of the 295 training frauds; that, not the model family, explains the gap.
- With small contexts (1-2K rows) the foundation models are ahead of XGBoost trained on the same rows in all 18 such cells (+0.003 to +0.065, largest at 0.172%); 3 are significant after Holm correction. From 5K rows on the two are level. Found after looking at the results, so it was tested again on fresh contexts with the rule fixed beforehand (notebook 08): confirmed narrowly (13 of 18 cells, sign test p = 0.048), but the advantage is clear only at 0.172%, where XGBoost on 1-2K rows with 2-3 frauds scores at chance and the foundation models still reach 0.46-0.75. At 20% and 5% the lead is about +0.01; at 1% and 0.5% there is no difference. See `results/confirmatory_*` and the 26 Nov log entry.

**1b. The same runs in F1 and in recall at 0.1% false-positive rate.** F1 uses the threshold that gave the best F1 on the validation set, applied unchanged to test.

| Fraud rate | k | TabICLv2 | TabPFN v2 | XGBoost, same k rows | XGBoost, all rows |
| --- | --- | --- | --- | --- | --- |
| 20% | 1K | 0.933 | 0.932 | 0.920 | 0.917 |
| 5% | 5K | 0.912 | 0.925 | 0.915 | 0.908 |
| 1% | 10K | 0.878 | 0.886 | 0.875 | 0.892 |
| 0.5% | 10K | 0.862 | 0.860 | 0.863 | 0.881 |
| 0.172% | 10K | 0.826 | 0.816 | 0.796 | 0.865 |

| Recall at 0.1% false-positive rate | 20% | 5% | 1% | 0.5% | 0.172% |
| --- | --- | --- | --- | --- | --- |
| TabICLv2 | 0.880 | 0.880 | 0.859 | 0.843 | 0.829 |
| TabPFN v2 | 0.880 | 0.871 | 0.855 | 0.847 | 0.835 |
| XGBoost, all rows | 0.882 | 0.855 | 0.863 | 0.863 | 0.873 |

- F1 tells the same story as PR-AUC: the families are level at 20% and 5%, and full-data XGBoost is ahead at 0.172%.
- **Why the scores fall when fraud gets rarer, even though the context grows.** The context grows 10 times (1K to 10K rows) while the fraud rate falls 116 times, so a random context holds about 200 frauds at 20% but only about 16 at 0.172%. On top of that every test set holds the same 98 frauds, next to 392 legitimate rows at 20% and about 56,900 at 0.172%; more legitimate rows means more false alarms for the same model. Recall at 0.1% false-positive rate ignores how many legitimate rows there are, and for full-data XGBoost it stays at 0.86-0.88 at every rate while its PR-AUC falls from 0.966 to 0.865: the ranking skill is the same, the test set is harder.
- **Test-mix control (notebook 07, figure 6).** Scoring the models built at 0.172% again on the 20% test set, without changing them, gives back most of the drop: TabICLv2 0.959 (vs 0.970 for the model built at 20% and 0.762 on the natural test set), TabPFN v2 0.946, full-data XGBoost 0.969. So about 90-95% of the fall in PR-AUC comes from the test mix and only the rest from the context holding fewer frauds. At a fixed threshold recall does not move (TabICLv2 0.802) while precision falls from 1.000 to 0.853. The same mechanism stretches the gap between models: 0.010 between TabICLv2 and XGBoost on the 20% test set, 0.103 on the natural one.

**2. Choosing the context (TabICLv2, PR-AUC at 0.172%).**

| Policy | k = 1K | k = 10K |
| --- | --- | --- |
| uniform | 0.686 | 0.762 |
| balanced (all 295 training frauds) | 0.786 | 0.812 |
| ensemble of 5 balanced contexts | 0.787 | 0.861 |
| kNN retrieval | 0.311 | 0.697 |
| full-data XGBoost | | 0.865 |

- Showing the model all the frauds closes most of the gap: a balanced 1K context beats a random 10K one.
- XGBoost trained on the same balanced rows (random undersampling) gains almost as much, so the improvement comes from the rows shown, not from in-context learning as such.
- kNN retrieval contexts fail at this fraud rate; the cause is being checked.

**3. Probabilities and thresholds (research question 3).** A balanced context makes the probabilities about 20 times too high at 0.172%; Bayes prior correction brings them back (ECE 0.038 → 0.0004 at k = 1K) without changing the ranking. The τ = π₁ threshold rule, tested elsewhere down to 5%, does not carry over: at 0.172% it catches about 90% of frauds but 8-9 of every 10 alerts are false.

Figures: [`results/figures/`](results/figures/) (fig 1 headline, fig 2 PR-AUC by k, fig 3 score against frauds seen, fig 4 context policies, fig 5 reliability, fig 6 test-mix control).

**4. Sanity checks (notebook 06), all passed.** No context ever contains a validation or test row. Removing the 4 test frauds that have an exact duplicate in training lowers every model by 0.002-0.015, foundation models no more than XGBoost. With the context labels shuffled, PR-AUC falls from about 0.76 to 0.07-0.09 at 0.172% and to chance at 1%, so the models use the labels they are shown and are not recalling the dataset.

- ROC-AUC stays near 0.98 at every fraud rate while PR-AUC falls, which is why PR-AUC is the headline metric.
- `scale_pos_weight` and SMOTE do not beat plain XGBoost with a tuned threshold, and SMOTE gives worse-calibrated probabilities.

## Progress against the proposal

| Proposal item | Tier | Status |
| --- | --- | --- |
| Data pipeline, fixed splits, prevalence sweep (5 rates × 5 seeds) | core | done |
| Tuned XGBoost: plain + threshold, `scale_pos_weight`, SMOTE; 50 Optuna trials | core | done |
| TabPFN v2 and TabICLv2 inference, context budgets 1K-10K | core | done |
| Matched-budget XGBoost (same k rows) | core | done |
| W1: uniform, stratified, balanced, kNN, ensembles of disjoint contexts | core | done for TabICLv2 (kNN and ensembles on 2-3 seeds) |
| W1: hard-negative, PCA-based, clustering-based contexts | core / stretch | code done (26 Nov), runs in notebook 09 |
| PR-AUC vs fraud-rate curve (success criterion ii) | core | done (fig 1) |
| Ranked policy comparison with effect sizes (success criterion iii) | core | done (fig 4, `results/policy_table_tabiclv2.csv`) |
| W2: ECE, reliability, τ = π₁ vs F1-best vs alert budget | extended | done |
| W4: dataset-scale sweep, shot count, latency | extended | shot count done (k sweep); scale sweep and latency code done (26 Nov), runs in notebook 10 |
| IEEE-CIS realism check | extended | after mid-eval |
| W3: TFM embeddings into XGBoost | stretch | after mid-eval, if time allows |
| Paired bootstrap over 5 seeds | core | done, plus Holm correction and sanity checks (notebook 06) |

Details, reasons and corrections: [`docs/PROJECT_LOG.md`](docs/PROJECT_LOG.md). Expected evaluation questions: [`docs/EVAL_QA.md`](docs/EVAL_QA.md).

## Repository layout

```
docs/          proposal, project log, evaluation Q&A
src/fraudicl/  project code
  config.py      seeds, split fractions, fraud rates, context sizes
  data.py        loading ULB, building and fingerprinting the splits
  metrics.py     every metric and the paired bootstrap
  models.py      model factories with pinned checkpoints
  xgb.py         XGBoost variants and Optuna tuning
  tfm.py         context policies for the foundation models (uniform, stratified,
                 balanced, kNN, ensembles)
  experiments.py resumable experiment loops (results saved per run)
  report.py      tables, figures and significance tests
  calibration.py W2: prior correction, ECE/Brier, threshold rules, reliability plot
  checks.py      sanity checks: context leakage, duplicated rows, shuffled labels,
                 TFM vs same-rows XGBoost significance (Holm-corrected), the
                 confirmatory decision rule, kNN diagnosis
  scale.py       W4: XGBoost on growing training sets, latency per transaction
tests/         unit tests (python -m pytest tests -q)
notebooks/     00 walkthrough (the whole project in one short run), 01 splits, 02 XGBoost, 03 foundation models (uniform context),
               04 results, 05 context policies (W1), 06 sanity checks,
               07 test-mix control (why PR-AUC falls as fraud gets rarer),
               08 confirmatory small-context run and seeds 2-4 for the W1 policies,
               09 cluster, PCA and hard-negative contexts, and why kNN contexts fail,
               10 scale (XGBoost on 1K-171K rows, TabICLv2 up to 50K context) and latency
results/       summary tables (see results/README.md) and figures/ (figures 1-5);
               raw per-run outputs stay on Google Drive; archive_* files are
               superseded runs kept for the record
```

Data is not stored in the repo. ULB is downloaded with `kagglehub` inside each notebook.

## Running

Run the notebooks in order on Colab (File → Open notebook → GitHub). 00, 02, 03, 05 and 06 need a T4 GPU; 01 and 04 run on CPU. Every experiment notebook saves each finished run to Google Drive and skips it on a rerun, so a disconnected session can simply be run again.

Model versions are pinned on purpose: TabPFN v2 uses the original checkpoint from Hollmann et al. (2025), not the package's current default (v3.5), and TabICL uses the TabICLv2 checkpoint `tabicl-classifier-v2-20260212.ckpt`.
