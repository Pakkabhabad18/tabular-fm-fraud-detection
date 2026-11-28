# Project log

Running record of the project: what I did at each step, why, what came out, what it
means, and what I would change or what could have gone differently. Newest entries
are at the bottom. Numbers are test-set PR-AUC unless stated otherwise.

Short glossary used throughout:

- **TFM**: tabular foundation model (TabPFN v2, TabICLv2). Pretrained once, never trained on our data.
- **Context**: the labelled rows handed to a TFM at prediction time. It plays the role a training set plays for XGBoost.
- **k**: number of rows in the context (1K, 2K, 5K or 10K).
- **π₁ (fraud rate)**: share of fraud in train, validation and test. Natural ULB rate is 492 / 284,807 = 0.172%.
- **Matched-budget XGBoost**: XGBoost trained on exactly the k context rows the TFM saw.

---

## Aug 2026: proposal

**What.** Proposed comparing TabPFN v2 and TabICLv2 (inference only) against tuned
XGBoost for card fraud, measured in PR-AUC, as the fraud rate falls from 20% to the
natural 0.172% of the ULB dataset. Core idea: since the TFM weights are frozen, the
only lever is which rows go into the context ("context construction").

**Why.** Published results where TFMs beat gradient-boosted trees come from
benchmarks that either drop heavily imbalanced datasets or score with accuracy and
ROC-AUC. Both stay high under imbalance even when most alerts are false. Fraud is
exactly the case those benchmarks skip.

**Key design choices and the reason for each.**

| Choice | Reason |
| --- | --- |
| PR-AUC as the headline metric | Accuracy is 99.83% for a model that never flags fraud. ROC-AUC barely moves with the fraud rate. PR-AUC drops when false alarms pile up, which is what a fraud team feels. |
| Prevalence sweep made inside ULB (downsampling negatives) | Keeps features, frauds and preprocessing fixed, so the fraud rate is the only thing that changes. Using different datasets for different rates would mix in dataset differences. |
| Matched-budget XGBoost | A TFM sees only k rows, XGBoost sees all ~170K. Training XGBoost on the same k rows separates "which model family" from "how much data". Earlier work (García et al.) gave the TFMs balanced contexts and the trees raw data, so the two effects were mixed. |
| 70% modern / 30% classical | Course requirement. The modern side is the context-construction study; the classical side is a properly tuned XGBoost. |

---

## 4 Oct: proposal accepted, related work checked

Accepted as a solo project. Before starting I checked what had appeared since the
proposal:

- **Tanna et al. (May 2026)** test 7 context-sampling strategies for TFMs on credit
  default data at 8-22% default rates and find the sampling strategy matters more
  than the model choice. Close to my W1, but at much higher minority rates and with
  ROC-AUC.
- **McDowell et al. (May 2026)** show TabPFN is biased toward the majority class and
  that thresholding at τ = π₁ fixes it, tested down to 5%. My RQ3 extends this.
- **Prior Labs' own fraud notebook** reports TabPFN 3.5 at 0.901 AUPRC vs 0.838 for
  XGBoost on ULB, using a random 80/20 split and the hosted API.

**What it means for my project.** The gap I fill is below 1% fraud, with PR-AUC,
matched budgets and open models. These three works go in the related-work section
of the report.

---

## 17 Oct: setup and smoke test (task T1)

**What.** Set up the repo, pinned library versions, and wrote `models.py` so every
notebook builds the models the same way. Ran a smoke test on a Colab T4.

**Problem I found while setting up.** The current `tabpfn` package (9.2.0) loads
**TabPFN v3.5** by default, a different and gated model. Its default "v2" checkpoint
is also one that was fine-tuned on real datasets. My proposal describes TabPFN v2 as
pretrained on synthetic data only (Hollmann et al., Nature 2025), so I pinned the
original checkpoint `tabpfn-v2-classifier.ckpt`. TabICL is pinned to
`tabicl-classifier-v2-20260212.ckpt`.

**What I got** (`results/smoke_test.json`, 10K rows, 4.9% fraud):

| Model | PR-AUC | Seconds per 1K predictions at k = 10K | Peak GPU memory |
| --- | --- | --- | --- |
| TabPFN v2 | 0.938 | 5.1 | 4.9 GB |
| TabICLv2 | 0.951 | 0.61 | 9.5 GB |
| XGBoost (defaults) | 0.940 | ~0 | none |

**What it means.** The scores only show the pipeline works (small sample, inflated
fraud rate). The timing matters: TabICLv2 is about 8× faster than TabPFN v2, and
both are thousands of times slower than tree inference. That is a deployment point
for the report: a TFM at 5 s per 1,000 transactions cannot sit inline at card
authorisation without batching.

---

## 19 Oct: data and splits (task T2)

**What.** Stratified 60/20/20 train/validation/test split of all 284,807 rows, for
5 seeds. For each fraud rate I keep every fraud and drop legitimate rows until the
rate is reached. Split indices are saved and fingerprinted (`431e76c7a7e44ec0`), and
every later notebook checks the fingerprint before running.

**Design choice: nested levels.** Per seed the legitimate rows are shuffled once,
and each fraud rate takes a prefix of that order. So the rows at 20% are a subset of
the rows at 5%, and so on. A change in PR-AUC between two levels then comes from the
fraud rate, not from a different random sample.

**What I got** (`results/ulb_split_counts.csv`, same counts for every seed):

| Fraud rate | Train rows (frauds) | Test rows (frauds) |
| --- | --- | --- |
| 20% | 1,475 (295) | 490 (98) |
| 5% | 5,900 (295) | 1,960 (98) |
| 1% | 29,500 (295) | 9,800 (98) |
| 0.5% | 59,000 (295) | 19,600 (98) |
| 0.172% | 170,883 (295) | 56,962 (98) |

**What it means.**
- Only ~98 test frauds per split, so PR-AUC is noisy. That is why there are 5 seeds and paired bootstrap tests.
- At 20% the training pool is 1,475 rows, so context sizes 2K and up are impossible there. The grid is ragged by construction, not by mistake.

**What could differ.** I used stratified random splits as in the proposal. Real fraud
data drifts over time, so a time-ordered split (train on early transactions, test on
later ones) would be more realistic and probably lower every score. I plan this as a
robustness check after the course deadline.

---

## 19 Oct: scoring code (task T3)

**What.** One function (`metrics.all_metrics`) computes every metric for every
model, so the two families can't end up scored differently. 21 unit tests on cases
with known answers (a perfect model scores 1, a random one scores the fraud rate, and so on).

**Choices and reasons.**
- **F1 threshold picked on validation, applied to test.** Picking it on test would overstate F1.
- **ECE with equal-count bins.** At 0.17% fraud almost every predicted probability is near 0, so equal-width bins would put nearly all rows in the first bin and hide the errors.
- **Paired bootstrap resamples frauds and legitimate rows separately.** This keeps the fraud count fixed in every resample. PR-AUC depends on the fraud rate, so a plain bootstrap would add noise unrelated to the models.

---

## 19-20 Oct: tuned XGBoost (task T4)

**What.** Three variants (plain with a tuned threshold, `scale_pos_weight`, SMOTE on
training rows only), each tuned with 50 Optuna trials per fraud rate on seed 0
(validation PR-AUC, early stopping), then refit on all 5 seeds.

**What I got** (`results/xgb_summary.csv`, plain variant, mean ± std over 5 seeds):

| Fraud rate | PR-AUC | ROC-AUC |
| --- | --- | --- |
| 20% | 0.966 ± 0.009 | 0.983 |
| 5% | 0.930 ± 0.014 | 0.981 |
| 1% | 0.894 ± 0.016 | 0.985 |
| 0.5% | 0.881 ± 0.020 | 0.987 |
| 0.172% | **0.865 ± 0.022** | 0.985 |

**What it means.**
1. **ROC-AUC hides the difficulty.** It stays at ~0.98 across a 116× drop in fraud rate, while PR-AUC falls from 0.97 to 0.87. This is the proposal's argument, shown on real data.
2. **XGBoost is strong.** At 0.172% a random model scores 0.0017 and XGBoost 0.865, about 500× better.
3. **Reweighting and SMOTE add nothing to PR-AUC.** All three variants are within one std at every fraud rate. Once the threshold is tuned, the trees handle imbalance on their own. The tuned `scale_pos_weight` jumps between 1.5 and 14 across fraud rates, a sign it barely matters.
4. **SMOTE hurts calibration.** At 1% and 0.5%, SMOTE's ECE is about 0.02-0.03 against about 0.001 for plain. It trains on many more frauds than really exist, so its probabilities are too high. Ranking is unaffected, so PR-AUC doesn't show it.
5. **Alert metrics are meaningless at high fraud rates.** At 20%, the top 1% of 490 test rows is 5 rows, so recall can't exceed 5/98 = 0.051. I report these metrics only at 1% and below.

**What could differ.** Tuning on each seed separately would cost 5× more. Because the
variants and settings barely change PR-AUC, I don't expect it to matter, but it is a
stated simplification.

---

## 20 Oct: foundation models with a uniform context, seed 0 (task T5)

**What.** Each TFM gets k training rows drawn at random ("uniform"), for every k
that fits. XGBoost is also trained on exactly those k rows (task T6).

### Correction 1: contexts must be nested across k

In the first run each k was drawn independently. At 0.5% fraud the 2K context ended
up with fewer frauds (7) than the 1K context (8), so the curve over k jumped around
from sampling alone. I changed it so each seed shuffles the training pool once and k
takes the first k rows, the same logic as the nested fraud rates. The first run is
kept in `results/archive_t5_seed0_independent_contexts.csv`.

**What I got** (seed 0, nested contexts, `results/archive_t5_seed0_nested_xgb_search_v1.csv`):

| Fraud rate | Frauds in context at k = 1K / 2K / 5K / 10K | Best TFM | Full-data XGBoost |
| --- | --- | --- | --- |
| 20% | 192 (1K only) | 0.963 | 0.966 |
| 5% | 46 / 91 / 244 | 0.931 | 0.930 |
| 1% | 9 / 20 / 46 / 104 | 0.855 | 0.894 |
| 0.5% | 2 / 5 / 23 / 49 | 0.794 | 0.881 |
| 0.172% | 1 / 2 / 9 / 19 | 0.767 | 0.865 |

**What it means (one seed, so preliminary).**
1. **At 20% and 5% the TFMs keep up** with full-data XGBoost while seeing only k rows.
2. **Below 1% a uniform context falls behind.** At 0.172%, 10K random rows contain only 19 of the 295 training frauds. The gap to XGBoost (~0.10) is the cost of that. A class-balanced context could include all 295 frauds within the same 10K, which is what W1 tests.
3. **TFMs learn from almost nothing.** With **one** fraud among 1,000 context rows, TabICLv2 still reached PR-AUC 0.63 (chance is 0.0017).

### Correction 2: the XGBoost search space was unfair at tiny fraud counts

Matched XGBoost scored exactly the fraud rate (no skill) whenever its k rows held
only 1-2 frauds. Before calling this a finding, I tested the cause on synthetic data
(2,000 rows, frauds shifted in feature space):

| Frauds in training rows | `min_child_weight` = 1 | `min_child_weight` = 0.1 |
| --- | --- | --- |
| 1 | 0.002 | 0.979 |
| 2 | 0.002 | 0.343 |
| 20 | 0.972 | 0.954 |

**Cause.** `min_child_weight` is the minimum total hessian a tree leaf may hold. At
the start of boosting each row's hessian is p(1-p) ≈ 0.001 when frauds are ~0.1% of
rows, so a floor of 1 forces every leaf to hold ~1,000 rows. With 1-2 frauds no split
can separate them and the model predicts a constant. My search started at 1
(XGBoost's default), so it could never try smaller values.

**Fix.** Search range lowered to [0.001, 20] for both full-data and matched XGBoost,
both retuned. Old results kept as `results/archive_*search_v1*`.

**Check that the fix didn't change the main baseline.** Full-data XGBoost moved by at
most 0.009 in any cell, smaller than the seed-to-seed spread every time (natural:
0.864 → 0.865). With 295 training frauds the floor never mattered. It only matters
when the training rows hold a handful of frauds, which is exactly the matched-budget
setting.

**Why this matters for the conclusions.** Without the fix, "TFMs win when fraud
examples are scarce" would have rested on a baseline that was handicapped by my own
search space. If the gap survives the retuned matched XGBoost, the finding is real.

---

## 25 Oct: results code (task T7)

**What.** `report.py` and notebook 04 collect every saved run and produce the
headline table, the per-k table, paired bootstrap tests and three figures.

**Choice: which k represents a TFM in the headline.** The largest k that fits at each
fraud rate (1K at 20%, 5K at 5%, 10K below). This rule is fixed in advance. Picking
the best k per fraud rate after seeing test scores would flatter the TFMs.

**Status.** Full-data XGBoost has all 5 seeds. TFMs have seed 0. Next: seeds 1-4 of
notebook 03 (with matched XGBoost on the new search space), then notebook 04, then
the first W1 comparison (stratified, class-balanced, kNN, ensemble of contexts).

---

## 25 Oct: context policies (task T8, workstream W1)

### How the context is given, and why the answer depends on it

A TFM has no training step. `model.fit(X[ctx], y[ctx])` only stores the context rows
and their labels. At `predict_proba(X_test)` each test row is passed through the
network together with all context rows, and attention lets it compare itself with
every labelled example. So the context is the model's entire knowledge of the task:
**change the context and the predictions change.** This is not a flaw to hide; it is
the variable the project studies.

How I control it:

1. **Reproducible contexts.** Every context is built by a fixed rule from a seed, and
   its row indices are saved to Drive. Rerunning gives exactly the same rows, and the
   code refuses to reuse a saved context that the current rule would not produce.
2. **Same rows for the classical arm.** Matched XGBoost is trained on the saved
   context rows, so both families see identical data.
3. **Noise measured, not ignored.** Each split seed also draws a different context,
   so the ± std over 5 seeds includes context noise. A separate run holds the split
   fixed and redraws only the context 5 times, which measures context noise on its
   own.
4. **Choosing the context deliberately is the experiment.** W1 compares rules for
   choosing it. The ensemble policies average 5 different contexts, which both uses
   more of the training data and reduces the dependence on any single draw.

### Policies implemented

| Policy | Rule | Why test it |
| --- | --- | --- |
| uniform | k random training rows | baseline from T5 |
| stratified | fraud rate of the pool kept exactly, at least 1 fraud | removes the luck of a uniform draw (e.g. 0 frauds at k = 1K) |
| balanced | all training frauds up to k/2, rest random legitimate | below 1% fraud this shows the model all 295 frauds instead of ~19 |
| knn | per cluster of rows to predict, the k nearest training rows (standardised features) | the proposal's query-conditional retrieval |
| knn_balanced | all frauds up to k/2 plus the nearest legitimate rows | plain kNN can return no fraud at all near legitimate clusters |
| ensemble_uniform | 5 non-overlapping uniform contexts, log-odds averaged | uses 5× more training rows than one context holds |
| ensemble_balanced | 5 contexts sharing all frauds, each with its own legitimate rows | EasyEnsemble from classical imbalanced learning, applied to contexts |

All single-context policies are nested across k, like the uniform one.

**Choices and reasons.**
- **kNN per cluster, not per row.** A separate context per test row would mean ~57,000 model fits at 0.172%. Rows to predict are clustered (about 1,000 per cluster) and each cluster gets the training rows nearest its centre. Validation and test are clustered separately.
- **Standardised distances.** Amount and Time have far larger ranges than V1-V28 and would decide the neighbours on their own otherwise.
- **Ensembles only at k = 1K and 10K.** Each costs 5 single runs.
- **TabICLv2 for the full W1 sweep.** It is about 8× faster than TabPFN v2 and scored about the same in T5. TabPFN v2 runs the stratified and balanced policies on seed 0 if GPU time allows.
- **Effect sizes are paired by seed.** A policy is compared with uniform on the same split and the same test rows, which removes the noise both share.

**Expected result, to be checked.** Balanced and ensemble policies should close part
of the ~0.10 gap at 0.172% because they show the model many more frauds. kNN alone
may do worse there, because the nearest rows to most test clusters are legitimate.

---

## 28 Oct: calibration and thresholds (workstream W2, research question 3)

**What.** `calibration.py` takes every saved run and checks two things: whether the
predicted probabilities can be trusted (calibration), and where the alarm threshold
should go. It works on saved scores only, so it runs on a CPU and needs no new
GPU time.

**Why prior correction is needed.** A foundation model's probabilities follow the
fraud rate of its *context*. A balanced context at the natural rate is ~3% fraud
(295 of 10K rows) while real traffic is 0.172%, so the model's probabilities come
out roughly 17 times too high. Bayes' rule fixes this exactly when only the class
balance differs:

    p' = p·r1 / (p·r1 + (1 − p)·r0),   r1 = π_true / π_context,   r0 = (1 − π_true) / (1 − π_context)

The correction is monotone, so it never changes the order of the scores: PR-AUC,
ROC-AUC and the top-k metrics are identical before and after. Only calibration (ECE,
Brier score) and fixed thresholds change. A unit test checks this.

**Threshold rules compared on the same test rows.**

| Rule | Meaning |
| --- | --- |
| τ = 0.5 | what `predict()` does by default |
| τ = π₁ | McDowell et al. (2026): flag a row when its fraud probability exceeds the base rate; they tested it down to 5% |
| τ = F1-best on validation | tuned on validation, then frozen for test |
| top 0.1% budget | flag exactly the 0.1% highest-scoring rows (≈57 alerts on the natural test set), roughly a review team's daily capacity |

**Choices.**
- kNN policies are left out of W2: their context changes per group of rows, so no single context fraud rate describes them.
- Only plain XGBoost: SMOTE and `scale_pos_weight` change the training prior in ways a single rate doesn't capture. Plain XGBoost is trained on the true rate and needs no correction, so it is the calibration reference.
- The alert budget is applied by rank, not by score, so tied scores can't push the number of alerts over budget.

**Expected result, to be checked on the real runs.**
- Uniform contexts and XGBoost should already be close to calibrated (context rate ≈ real rate).
- Balanced contexts should over-predict before correction and be close to calibrated after.
- τ = π₁ at 0.172% means flagging anything above 0.0017. That will likely flag far more rows than there are frauds, which would mean the rule does not carry over two orders of magnitude below where it was tested. That outcome would answer RQ3.

---

## 28 Oct: uniform contexts finished over 5 seeds (T5, T6)

**What.** Notebook 03 for seeds 1-4. Every cell now has 5 seeds and no context
without a fraud. Table: `results/t5_t6_uniform_by_k_5seeds.csv`.

**Headline (largest k that fits, PR-AUC mean ± std over 5 seeds).**

| Fraud rate | k | TabICLv2 | TabPFN v2 | XGBoost, same k rows | XGBoost, all rows |
| --- | --- | --- | --- | --- | --- |
| 20% | 1K | 0.970 ± 0.007 | 0.969 ± 0.011 | 0.961 ± 0.016 | 0.966 |
| 5% | 5K | 0.944 ± 0.012 | 0.932 ± 0.015 | 0.932 ± 0.009 | 0.930 |
| 1% | 10K | 0.870 ± 0.034 | 0.865 ± 0.009 | 0.869 ± 0.023 | 0.894 |
| 0.5% | 10K | 0.820 ± 0.046 | 0.831 ± 0.025 | 0.826 ± 0.019 | 0.881 |
| 0.172% | 10K | 0.763 ± 0.020 | 0.741 ± 0.023 | 0.780 ± 0.043 | 0.865 |

**What it means.**
- TFMs tie with full-data XGBoost at 20% and 5% and fall behind below 1%, by about 0.10 at 0.172%.
- On the same k rows the families are level at large k. The gap to full-data XGBoost comes from what the context holds (16 of 295 training frauds at 0.172%), not from the model family.
- With 3 seeds, matched XGBoost looked ahead at 0.172% (0.803). With 5 it is 0.780 ± 0.043 and within noise of TabICLv2. One lucky seed was enough to create a difference that wasn't there.

**Something I noticed after looking at the numbers.** In every cell where the
context holds fewer than about 10 frauds (0.172% at 1K and 2K, 0.5% at 1K and 2K,
1% at 1K), both TFMs are ahead of XGBoost on the same rows, by 0.02-0.06. Once the
context holds 25+ frauds they are level. Each cell alone is within noise, and I
found the pattern by looking at test results, so for now this is a hypothesis, not
a finding. It needs a significance test and then a confirmatory run on contexts
that haven't been looked at.
(Corrected on 3 Nov: the pattern follows context size, not the number of frauds. See "3 Nov: correcting the small-k claim".)

---

## 28 Oct: are the scores real? (notebook 06, `checks.py`)

**Why.** A TFM never trains on our data, so it can't overfit in the usual sense.
But a score can still be inflated, and a paper claim needs these ruled out:

1. **Index leakage.** A validation or test row inside a context would show the model the answer. Check: every saved context must be a subset of the training rows.
2. **Duplicated transactions.** ULB has 1,081 exact duplicate rows. A test row with an identical copy in training can be recognised rather than predicted, and a TFM compares test rows with its context rows directly. Check: recompute PR-AUC without the test rows that have a copy in training.
3. **Memorisation from pretraining.** Both checkpoints were pretrained only on synthetic tables (TabPFN v2 original, which is why `models.py` pins it; the TabICLv2 paper says the same). Check: shuffle the context labels. A model that learns from its context must fall to chance; a model that memorised ULB wouldn't.
4. **Chance.** Per-cell TFM vs matched-XGBoost tests: a 95% interval pooled over all 5 seeds' test sets, and Holm's correction because ~32 cells are tested at once.

**Not covered by check 4.** The pooled interval accounts for which test rows were
drawn, not for which contexts were drawn. That is why the small-k pattern needs a
separate confirmatory run with fresh contexts, with the hypothesis written down
first.

---

## 2 Nov: crash in the context-variance test

**What happened.** Notebook 05 cell 6 stopped with `IndexError: index 1 is out of
bounds`. It redraws a random 1K context five times at 0.172%, and one draw held no
fraud at all (expected about 1 time in 6 with ~1.2 frauds on average). Fitted on
legitimate rows only, the model returns one probability column, and the code asked
for column 1.

**Fix.** Same rule as the main sweep: a context with no fraud gives every row the
same score, so PR-AUC equals the fraud rate. That draw stays in the results, because
it is exactly the kind of context noise this test measures. `predict_in_batches` now
also picks the fraud column by class label instead of by position. Two tests added.

---

## 2 Nov: first context-policy results (W1, TabICLv2)

**What.** Notebook 05. Uniform, stratified and balanced have 5 seeds; kNN and the
ensembles have 2-3 seeds so far (the first session stopped partway). Tables:
`results/policy_table_tabiclv2.csv`, `results/context_variance.csv` (from notebook 04).

**PR-AUC at 0.172% fraud (mean over seeds).**

| Policy | k = 1K | k = 10K | Seeds better than uniform |
| --- | --- | --- | --- |
| uniform (baseline) | 0.686 | 0.763 | - |
| stratified | 0.625 | 0.757 | 2/5, 3/5 |
| balanced | 0.786 | 0.812 | 5/5, 4/5 |
| ensemble of 5 balanced | 0.794 | 0.858 | 2/2, 2/2 |
| kNN | 0.311 | 0.697 | 0/3, 0/2 |
| kNN + all frauds | 0.106 | 0.476 | 0/2, 0/2 |
| full-data XGBoost | | 0.865 | |

**What it means.**
- **Showing the model all the frauds is what helps.** A balanced 1K context (all 295 training frauds + 705 legitimate rows) beats a random 10K context (about 16 frauds): 0.786 vs 0.763. The number of frauds matters more than the size of the context.
- **The gap to full-data XGBoost shrinks** from 0.10 (uniform) to 0.05 (balanced, 5 seeds) and to 0.007 (ensemble of 5 balanced contexts, 2 seeds only). At 1% the ensemble ties with XGBoost (0.894 vs 0.894). The ensemble result needs seeds 2-4 before I rely on it.
- **Stratified is no better than uniform.** It only removes the luck of the draw, not the shortage of frauds, as expected for a control.
- **kNN contexts fail badly**, and adding all the frauds makes them worse. My best explanation: (1) each cluster of test rows gets its own context, so scores from different clusters aren't on the same scale, but PR-AUC ranks all test rows together; (2) with all frauds plus only the legitimate rows nearest the cluster centre, legitimate test rows far from that centre look unlike any legitimate row in the context and get flagged. I need to check the code before calling this a finding.
- **A random context is a lottery at small k.** On one fixed split, 5 random 1K contexts at 0.172% gave PR-AUC from chance (no fraud in the draw) to about 0.7: std 0.33. At 10K the context-only std (0.040) is twice the split-to-split std (0.020). Most of the run-to-run noise comes from which rows land in the context.

**Checked (see the notebook 04 entry below).** XGBoost trained on the same balanced
rows gains almost as much, so the gain comes from the rows themselves.

---

## 2 Nov: sanity checks (notebook 06)

Tables: `results/check_duplicates.csv`, `results/check_shuffled_labels.csv`,
`results/check_tfm_vs_matched_xgb.csv`.

**Check 1, index leakage: passed.** Every saved context (all seeds, fraud rates, k
and single-context policies) is made of training rows only. 0 rows outside training,
0 validation rows, 0 test rows.

**Check 2, duplicated transactions: passed.**
- 4 of the 98 test frauds have an exact copy among the training frauds, in every split (the frauds are the same at every fraud rate). At 0.172%, about 260 of the 56,962 test rows have a copy in training.
- Removing those test rows lowers PR-AUC by 0.002-0.011 for the foundation models, 0.002-0.007 for full-data XGBoost and 0.002-0.015 for XGBoost on k rows.
- Every model loses a little, because the 4 removed frauds were easy ones. The foundation models don't lose more than XGBoost, so they are not recognising copies, and no comparison changes order. I'll report the de-duplicated numbers as a robustness row in the final report.

**Check 3, memorisation: passed.** Same context rows as the seed-0 uniform 10K run, labels permuted:

| Fraud rate | Model | Real labels | Shuffled labels | No skill |
| --- | --- | --- | --- | --- |
| 0.172% | TabICLv2 | 0.767 | 0.068 | 0.0017 |
| 0.172% | TabPFN v2 | 0.749 | 0.085 | 0.0017 |
| 1% | TabICLv2 | 0.815 | 0.019 | 0.010 |
| 1% | TabPFN v2 | 0.855 | 0.006 | 0.010 |

A model that had memorised ULB would keep scoring well with wrong labels. Both lose
about 90% of their PR-AUC at 0.172% and fall to chance at 1%. The small score left at
0.172% (0.07-0.09, above the 0.0017 chance level) is most likely because frauds are
unusual transactions: a row unlike anything in the context gets a less confident
"legitimate", which pushes rare outliers up the ranking even without correct labels.
That is an outlier effect, not memory, and it's worth one sentence in the report.

**Check 4, TFM vs XGBoost on the same k rows (pooled over 5 seeds, Holm-corrected over 32 cells).**
- Significant after correction (p_holm < 0.05; a reported p of 0 means below 0.001 with 1,000 bootstrap rounds, so p_holm is at most 0.032):
  - TabPFN v2 at 0.172%, k = 1K: +0.053 [0.020, 0.083]
  - TabPFN v2 at 0.172%, k = 2K: +0.065 [0.038, 0.096]
  - TabICLv2 at 20%, k = 1K: +0.009 [0.003, 0.016]
  - TabICLv2 at 5%, k = 5K: +0.012 [0.006, 0.020]
- Just above the cut-off (p_holm 0.056): TabICLv2 at 0.172% with k = 2K (+0.048), TabICLv2 at 5% with k = 2K, TabPFN v2 at 20%.
- No cell where XGBoost is significantly better after correction. The closest is TabPFN v2 at 0.172% with k = 10K (-0.039, raw p 0.008, p_holm 0.2).

**What it means for the small-k pattern.** Corrected on 3 Nov; see the next entry.

---

## 2 Nov: results export (notebook 04): figures, calibration, thresholds

**What.** Notebook 04 read every saved run and wrote `results_export.zip`, unzipped
into `results/` (tables) and `results/figures/` (figures 1-5).

**Figures.**
- Fig 1 `fig1_headline.png`: PR-AUC against fraud rate. All lines together at 20% and 5%; full-data XGBoost pulls away below 1%.
- Fig 2 `fig2_by_k.png`: PR-AUC against k per fraud rate. Bigger random contexts help, but at 0.172% even 10K stays well below full-data XGBoost.
- Fig 3 `fig3_context_frauds.png`: every 0.172% run against the number of frauds in its context. Scores rise with frauds seen, whatever the model.
- Fig 4 `fig4_policies.png`: the context policies. Balanced and the balanced ensemble sit near the XGBoost line; kNN far below.
- Fig 5 `fig5_reliability.png`: calibration at 0.172%. The balanced context's raw probabilities sit far to the right of the diagonal (too high); after prior correction they lie on it.

**Does XGBoost gain just as much from the balanced rows?** Yes, mostly. Training
XGBoost on the same balanced rows is random undersampling. Seeds 0-1 (the matched
balanced runs have 2 seeds), PR-AUC at 0.172%:

| k | TabICLv2, balanced | XGBoost, same balanced rows | TabICLv2, uniform | XGBoost, same uniform rows |
| --- | --- | --- | --- | --- |
| 1K | 0.785 | 0.769 | 0.667 | 0.669 |
| 2K | 0.776 | 0.774 | 0.696 | 0.661 |
| 5K | 0.817 | 0.807 | 0.724 | 0.763 |
| 10K | 0.830 | 0.835 | 0.768 | 0.809 |

So the gain from the balanced policy is about which rows are shown, not something
special to in-context learning. Both families gain about 0.07-0.11 at small k. The
TFM stays a little ahead at 1K-5K (+0.002 to +0.016) and level at 10K. That changes
how I describe W1: the finding is "show the model every fraud", which applies to both
families. It isn't "foundation models need clever contexts and trees don't". With
only 2 seeds these differences are within noise.

**Calibration (W2).**
- Uniform and stratified contexts are already close to calibrated (mean prediction ≈ real fraud rate; ECE 0.0002-0.002 at 0.172%), like full-data XGBoost (ECE 0.0002).
- Balanced contexts over-predict exactly as Bayes says they should. At 0.172% with k = 1K the context is 29.5% fraud: mean prediction 0.040 against a real rate of 0.0017, ECE 0.038. Prior correction brings the mean to 0.0018 and ECE to 0.0004. At 10K: 0.0049 → 0.0018, ECE 0.0031 → 0.0002.
- The same correction works for XGBoost trained on balanced rows (ECE 0.075 → 0.0015 at 1K).
- Conclusion: a balanced context improves the ranking but breaks the probabilities, and a one-line Bayes correction repairs them without changing the ranking.

**Thresholds at 0.172% (prior-corrected probabilities, mean over seeds, 98 test frauds, 56,962 test rows).**

| Rule | Full-data XGBoost | TabICLv2 balanced 10K | TabICLv2 uniform 10K |
| --- | --- | --- | --- |
| τ = 0.5 | 84 alerts, 78 frauds, F1 0.86 | 92 alerts, 80 frauds, F1 0.84 | 93 alerts, 78 frauds, F1 0.81 |
| τ = F1-best on validation | 89 alerts, 81 frauds, F1 0.86 | 91 alerts, 80 frauds, F1 0.84 | 92 alerts, 79 frauds, F1 0.83 |
| τ = π₁ = 0.0017 | 1,046 alerts, 89 frauds, F1 0.17 | 845 alerts, 90 frauds, F1 0.20 | 618 alerts, 86 frauds, F1 0.27 |
| top 0.1% budget (57 alerts) | 56.6 real frauds | 52.6 | 49.8 |

**RQ3 answered.** The τ = π₁ rule doesn't carry over to 0.172%. It catches about 90%
of frauds, but 8-9 of every 10 alerts are false for every model. McDowell et al.
tested it down to 5%, where flagging above the base rate costs far fewer false
alarms. Once probabilities are calibrated (prior-corrected), plain τ = 0.5 is about
as good as the F1-tuned threshold. On a fixed alert budget, full-data XGBoost is
still the most precise (56.6 of 57 alerts real); the balanced TFM ensemble gets 56
of 57 on its 2 seeds.

---

## 3 Nov: correcting the small-k claim

**What was wrong.** I first described the pattern as "the TFM wins when the context
holds fewer than 10 frauds". Rechecking the check-4 table while preparing the
mid-eval slides, the 0.172% cell with k = 5K holds 8.8 frauds on average, and there
XGBoost on the same rows is level or slightly ahead (TabICLv2 -0.001, TabPFN v2
-0.014). So the fraud count is not what separates the cells.

**What the table actually shows.** The split is by context size:

| Cells | Count | TFM ahead | Raw p < 0.05 | Holm p < 0.05 | Difference range |
| --- | --- | --- | --- | --- | --- |
| k ≤ 2K (every fraud rate, both models) | 18 | 18 | 13 | 3 | +0.003 to +0.065 |
| k ≥ 5K | 14 | 4 | 2 | 1 | -0.039 to +0.012 |

The 3 Holm-significant small-k cells: TabPFN v2 at 0.172% with 1K (+0.053) and 2K
(+0.065), TabICLv2 at 20% with 1K (+0.009). The gain is largest where frauds are
rarest (+0.04 to +0.065 at 0.172%, about +0.01 at 20%).

**Corrected reading.** With 1-2K training rows, in-context learning beats a tuned
tree trained on the same rows, at every fraud rate, and most clearly at 0.172%. From
5K rows on, trees catch up and at 0.172% with 10K rows tend to be ahead. This fits what
TFMs were built for (small tables). It is still exploratory: I found it after seeing
the results and the cells share seeds and nested contexts.

**Hypothesis for the confirmatory run, fixed now:** "With a context of at most 2,000
rows, TabPFN v2 and TabICLv2 reach higher PR-AUC than XGBoost trained on the same rows,
and the gap is largest at the natural fraud rate." Tested on fresh context draws that
haven't been looked at.

---

## 25 Nov: mid-evaluation feedback, F1 in the tables, test-mix control

**Feedback at the mid-evaluation.**
1. Why does PR-AUC fall when the fraud rate goes down, if the context gets bigger at the same time?
2. Report F1 as well, not one score only.
3. How exactly is the context built, and how are the test rows given to the model?
4. Explain how the tabular foundation models work inside.

**F1 was already computed, it just wasn't in the tables.** Every run saves F1 at the
threshold that gave the best F1 on the validation set (`f1_at_val_threshold` in
`runs_all.csv`). `headline_table.csv` and `by_k_table.csv` now carry F1 (mean and std),
and the headline table also carries recall at 0.1% false-positive rate. Rebuilt from
`runs_all.csv`; the existing columns did not change. Headline F1 at 0.172%: TabICLv2
0.826, TabPFN v2 0.816, XGBoost on the same 10K rows 0.796, XGBoost on all rows 0.865.
Same ordering as PR-AUC. One difference: at 0.172% with 10K rows the foundation models
are ahead of same-rows XGBoost in F1 (0.826 vs 0.796) while slightly behind in PR-AUC
(0.763 vs 0.780). Not tested for significance, so I only note it.

**Why the score falls (question 1).** Two separate things happen as the fraud rate goes
from 20% to 0.172%:
- the context grows 10 times (1K to 10K rows) but the fraud rate falls 116 times, so a
  random context holds about 200 frauds at 20% and about 16 at 0.172%;
- every test set has the same 98 frauds, but 392 legitimate rows at 20% and about 56,900
  at 0.172%. With more legitimate rows the same model makes more false alarms, so
  precision, F1 and PR-AUC drop even if the model ranks just as well.

Evidence already in the runs: recall at 0.1% false-positive rate does not depend on how
many legitimate rows there are, and for full-data XGBoost it stays at 0.86-0.88 at every
rate while its PR-AUC falls from 0.966 to 0.865.

**Notebook 07 (test-mix control)** separates the two directly. The fraud-rate levels are
nested, so the 20% test set is the natural test set with legitimate rows removed. It
takes the models built at 0.172% and scores them again on the 20%, 5%, 1% and 0.5% test
sets, with the same scores and the same F1 threshold. Whatever PR-AUC gains there comes
from the test mix alone; the rest of the gap to the model built at 20% is what that model
learned from seeing more frauds. New code: `report.rescore_by_test_mix`,
`report.rescore_summary`, `report.plot_rescore_by_test_mix` (figure 6), with two new tests
(70 tests pass).

**Notebook 07 results (run in Colab 25 Nov, 5 seeds, CPU).** The control first checked
that on the natural test set it gives back the saved PR-AUC of every run. Mean PR-AUC:

| Model | Built at 20%, 20% test (headline) | Built at 0.172%, 20% test | Built at 0.172%, 0.172% test (headline) |
| --- | --- | --- | --- |
| XGBoost, all rows | 0.966 | 0.969 | 0.865 |
| TabICLv2 | 0.970 | 0.959 | 0.762 |
| TabPFN v2 | 0.969 | 0.946 | 0.741 |
| XGBoost, same 10K rows | 0.961 | 0.951 | 0.780 |

What it shows:
- **Most of the fall is the test set, not the model.** TabICLv2 drops 0.208 from the
  20% headline to the 0.172% headline. The same natural-rate model, with its 16-fraud
  context, already scores 0.959 on the 20% test set, so 0.197 of the 0.208 (95%) comes
  from the test mix and only 0.011 from what the 20% model learned from its ~200 frauds.
  TabPFN v2: 0.205 of 0.228 (90%). Full-data XGBoost: all of it; its natural-rate model
  is even slightly higher on the 20% test set (0.969) than the model built at 20% (0.966).
- **The mechanism shows in the threshold numbers.** With the threshold fixed, recall stays
  exactly the same on every test mix (TabICLv2 0.802: same frauds, same scores), and
  precision falls from 1.000 on the 20% test set to 0.853 on the natural one, because the
  same model now meets about 56,900 legitimate rows instead of 392.
- **The test mix also blows up the gap between models.** On the 20% test set the
  natural-rate TabICLv2 and XGBoost differ by 0.010 (0.959 vs 0.969); on the natural test
  set the same two models differ by 0.103 (0.762 vs 0.865). A small difference in
  ranking becomes a large PR-AUC gap when legitimate rows outnumber frauds 580 to 1.
  That is the realistic setting, so the 0.10 gap is real for deployment, but it is not
  evidence that the foundation models "understand" fraud much worse.
- Recall at 0.1% false-positive rate moves little (TabICLv2 0.863 on the 20% test set,
  0.829 on the natural one), as expected for a measure that ignores how many legitimate
  rows there are. On the 20% test set 0.1% of 392 rows is less than one row, so that
  value is coarse.

**Rounding fix.** TabICLv2's PR-AUC at 0.172% with 10K rows is 0.76248, which rounds to
0.762. Earlier text said 0.763 because it rounded the already-rounded 0.7625. Corrected
in the README and the Q&A; older entries in this log keep the number they were written with.

**How the files were produced.** I ran cells 1-5 of notebook 07 in Colab and printed the
per-run table instead of downloading the zip. `results/rescore_by_test_mix_runs.csv` is
that printout (rounded to 6 decimals); `rescore_by_test_mix_summary.csv` and figure 6
were rebuilt from it with the same functions. Both checked against the full-precision
Colab output (largest difference 3e-7) and against the saved natural-rate runs.

**Context and test rows (question 3).** Context: k training rows; the default (uniform)
shuffles the training pool with the seed and takes the first k, so contexts are nested
across k. Test: every test row of the split (490 to 56,962 rows, always 98 frauds),
passed in chunks of 10,000 only to fit in GPU memory. Test rows attend to the context
rows and never to each other, so each row gets the same score it would get alone.

---

## 25 Nov: confirmatory run, protocol fixed before running

The small-context finding (3 Nov entry) was found after looking at the uniform runs, so
it is tested again on contexts that no run has used yet. Everything below is written
down before notebook 08 is run.

**Hypothesis.** With a context of at most 2,000 rows, TabPFN v2 and TabICLv2 reach higher
PR-AUC than XGBoost trained on the same rows, and the gap is largest at the natural
fraud rate.

**Data.** The same 5 splits. New contexts from the policy `uniform_fresh`: the same rule
as uniform (k random training rows, nested across k) but drawn from a new random order
seeded with (seed, 2026). k = 1K and 2K at every fraud rate where they fit: 9 cells per
model, 18 in all. At 20% the training pool has only 1,475 rows, so a fresh 1K context
there still shares about two thirds of its rows with the old one; that cell is the
least "fresh".

**Models.** TabICLv2 and TabPFN v2 with frozen weights; XGBoost (plain) trained on exactly
the same fresh rows, tuned with 50 Optuna trials on seed 0's fresh context for each
(fraud rate, k), as in the original matched runs.

**Test and decision rule.**
1. Per cell: mean PR-AUC difference (TFM minus XGBoost) over the 5 seeds, pooled paired
   bootstrap (1,000 resamples) and Holm correction over the 18 cells.
2. Direction: confirmed if the TFM is ahead in at least 13 of the 18 cells (one-sided
   sign test at 5%; 13 of 18 gives p = 0.048).
3. Where: confirmed if the mean difference over the 0.172% cells is larger than the
   mean over the other cells.
The Holm-significant count is reported but is not the decision, because the cells share
seeds and nested contexts. Whatever the rule says is the result: if it fails, the
small-context advantage is reported as not replicated.

Code: `uniform_fresh` in `tfm.build_context`, `checks.confirmatory_verdict`; three new
tests (73 pass). The same notebook also runs seeds 2-4 for the TabICLv2 ensembles and kNN
policies and for XGBoost on the stratified and balanced rows, so every W1 policy ends up
with 5 seeds.

---

## 26 Nov: the last three W1 policies, and a check on why kNN fails

**Three more policies (proposal W1: clustering-based, PCA-based, hard-negative).** The
balanced results showed that putting every fraud in the context is what matters most, so
all three keep exactly the frauds of the balanced policy and change only which
legitimate rows fill the rest. Compared with balanced, the difference comes from that
choice alone.
- `cluster`: legitimate rows spread over 50 k-means clusters of the legitimate pool, one
  from each cluster in turn, so rare kinds of legitimate transaction are represented.
- `pca`: legitimate rows spread over the 3 leading principal components of the fraud rows
  (5 quantile bins each, 125 cells, taken in turn).
- `hard_negative`: half the slots go to the legitimate rows closest to a fraud, half to
  random legitimate rows, alternating. Pure hard negatives would show the model only
  fraud-like legitimate rows.
Each policy produces an ordering of the legitimate rows and a context takes a prefix, so
contexts stay nested across k. Distances use standardised features from training rows
only. Building a 10K context takes under 2 seconds. The proposal listed hard-negative
mining as a stretch goal; it costs almost nothing in this form, so it is included.

**kNN diagnosis.** The saved kNN runs already point at two different causes:
- `knn` at 0.172%: 49-92% of test rows were scored by a context with no fraud at all
  (column `test_share_scored_without_fraud`), so they all get score 0.
- `knn_balanced` has every fraud in every context, yet PR-AUC is 0.04-0.53 while ROC-AUC
  stays 0.93-0.985. That pattern suggests each group is ranked well on its own but the
  groups' scores are on different scales, so legitimate rows of one group outrank frauds
  of another once all groups are pooled.
`checks.knn_diagnosis` rebuilds the exact groups of each saved run and measures both
(share of frauds scored 0, ranking inside groups vs pooled, spread of score scales).

Notebook 09 runs the three policies for TabICLv2 (1% and 0.172%, k = 1K-10K, 5 seeds),
XGBoost on the same rows, and the kNN diagnosis. 79 tests pass.

---

## 26 Nov: scale and speed (W4)

New module `scale.py` and notebook 10.
- **More data.** At 0.172%, XGBoost (plain, with the settings tuned on the full training
  set) is trained on N = 1K, 2K, 5K, 10K, 20K, 50K, 100K and all 170,883 rows. The rows
  for each N are the first N of the same per-seed order as the uniform contexts, so the
  10K subset is exactly the uniform 10K context and the curve lines up with the
  foundation models' 1K-10K points. TabICLv2 is also run with 20K and 50K context rows
  (policy `uniform_large`, same rows and order as uniform; TabPFN v2 stops at 10K). This
  answers whether the 0.172% gap is the context cap.
- **Speed.** Median time to score 1, 100 and 1,000 test transactions, for XGBoost on GPU
  and CPU and for both foundation models with 1K and 10K contexts. The foundation models
  process the whole context on every call, so single-transaction latency is the number
  that decides whether they can sit inline at authorisation.
Three new tests (82 pass).

---

## 26 Nov: confirmatory run result (notebook 08)

**By the rule fixed beforehand, the hypothesis is confirmed, narrowly.** The TFM is ahead
of XGBoost on the same fresh rows in 13 of 18 cells, exactly the threshold (sign test
p = 0.048). The mean gap is +0.239 at 0.172% against +0.002 at the other rates, so it is
largest at the natural rate. 5 cells are significant after Holm. All 45 fresh contexts
were checked: none holds a validation or test row. Files:
`results/confirmatory_small_context.csv`, `confirmatory_verdict.json`,
`confirmatory_absolute.csv`, `confirmatory_natural_per_seed.csv`.

**What it actually shows, cell by cell:**
- 20% and 5%: the TFM is slightly ahead in all 6 cells (+0.004 to +0.011); 1 is
  Holm-significant (TabICLv2 at 20%).
- 1% and 0.5%: no difference. 3 of 8 cells are slightly positive, 5 slightly negative,
  none significant. The exploratory "ahead in all 18 cells" did not replicate here.
- 0.172%: large gaps (+0.11 to +0.38), all Holm-significant. The per-seed numbers explain
  why: with 1K rows the context holds 0, 2, 3, 5 and 2 frauds. XGBoost scores at chance
  (0.0017) whenever it has 2 or 3 frauds and only learns with 5 (0.69), while the
  foundation models reach 0.46-0.75 with 2-3 frauds. At 2K, XGBoost fails on the one seed
  with 3 frauds (0.003) and is level with or slightly ahead of TabICLv2 on the others.
- Protocol issue found: at 0.172% with 1K, seed 0's fresh context had no fraud, so the
  XGBoost tuning step fell back to default settings for all seeds. I checked whether that
  explains the gap by refitting XGBoost on the five 1K contexts with the settings tuned on
  the 2K fresh context: same result (chance on the seeds with 2-3 frauds, 0.66 with 5).
  So the failure comes from having 2-3 frauds, not from the settings. This check was made
  after seeing the result and is reported as such.

**Corrected reading of the small-context claim.** With a handful of frauds (about 5 or
fewer) in the training rows, XGBoost often cannot learn at all and the foundation models
still rank frauds well above chance. With 10 or more frauds the two are level. The
"small context" pattern is really a "very few positives" pattern, which matches the first
description I gave on 2 Nov better than the 3 Nov correction. Both readings were made
after the fact; this run is the first test, and it supports the few-positives version.

**Seeds 2-4 for the W1 policies (Part B, trimmed).** XGBoost on the same stratified and
balanced rows now has 5 seeds. The ensemble of 5 balanced contexts at 0.172% with 10K rows
is 0.861 ± 0.031 over 5 seeds (was 0.858 on 2), better than uniform on 5 of 5 seeds
(+0.098), against 0.865 ± 0.022 for full-data XGBoost: level within the noise. At 1% it is
0.906 ± 0.018 against 0.894 for full-data XGBoost. Ensemble of uniform contexts and kNN
keep 2-3 seeds (kNN is explained in notebook 09 instead).

---

## 27 Nov: the last three W1 policies and the kNN diagnosis, results (notebook 09)

**Three policies, TabICLv2, 5 seeds.** Test PR-AUC, mean over seeds. All three keep the
same 295 frauds as balanced, so any difference from balanced comes from which legitimate
rows fill the rest of the context.

| fraud rate | k | uniform | balanced | cluster | pca | hard_negative |
| --- | --- | --- | --- | --- | --- | --- |
| 1% | 1K | 0.838 | 0.878 | 0.874 | 0.871 | 0.881 |
| 1% | 10K | 0.870 | 0.890 | 0.897 | 0.905 | 0.902 |
| 0.172% | 1K | 0.685 | 0.786 | 0.762 | 0.787 | 0.823 |
| 0.172% | 2K | 0.698 | 0.799 | 0.762 | 0.812 | 0.837 |
| 0.172% | 5K | 0.745 | 0.808 | 0.790 | 0.834 | 0.845 |
| 0.172% | 10K | 0.762 | 0.812 | 0.804 | 0.861 | 0.841 |

- At 1% the three are level with balanced (0.87-0.90). Every one beats uniform on 5 of 5
  seeds at every k.
- At 0.172% the choice of legitimate rows matters. `hard_negative` is best with small
  contexts (+0.04 over balanced at 1K and 2K); `pca` is best at 10K (0.861 ± 0.030), the
  same as the ensemble of 5 balanced contexts (0.861) and close to full-data XGBoost
  (0.865 ± 0.022), with one model call instead of five. `cluster` is below balanced.
- Caveat: these are 3 policies × 8 cells, and I am pointing at the best of them. The
  differences between the three (0.02-0.06) are about the size of the seed-to-seed std
  (0.03-0.06), so "pca is best at 10K" is a lead, not a finding.

**XGBoost on the same rows.** TabICLv2 is higher in 27 of 32 cells, but by little: mean
+0.010 to +0.011 for balanced, pca and hard_negative, +0.002 for cluster. The bigger
effect is that XGBoost gains from the same row choice: at 0.172% with 10K rows XGBoost
scores 0.837 on the hard_negative rows and 0.846 on the pca rows, against 0.780 on
uniform rows. So choosing the rows is a data-selection gain that helps both families;
it is not specific to in-context learning.

**kNN diagnosis (TabICLv2, 2-3 seeds as saved).** Both causes are confirmed:
- `knn` at 0.172%: 50-90% of test rows were scored by a context with no fraud in it, and
  6-30% of all frauds got score 0 for that reason. At 1% the same problem shrinks as k
  grows and is gone at 10K (no test row without a fraud in its context), but PR-AUC is
  still only 0.69, so it is not the only problem.
- `knn_balanced`: no group lacks a fraud and no fraud is scored 0. Ranking inside each
  group is good (mean within-group ROC-AUC 0.96-0.97 at 0.172%) and pooled ROC-AUC is
  0.93-0.98, yet pooled PR-AUC is only 0.11-0.48. The 99th percentile of legitimate
  scores differs between groups by a factor of 115 to 1,900. My reading (not tested
  separately): each group's context holds all 295 frauds next to a different set of
  nearby legitimate rows, so each group sees a different fraud share and its scores sit
  on a different scale. Pooled, the top of the
  ranking is filled with legitimate rows from groups with high scores.
- Fix, not run: put each group on the same scale before pooling (prior correction with
  that group's fraud share, or ranks within the group). Left as future work; the kNN
  policies are reported as a negative result with this explanation.

Files: `results/policy_table_tabiclv2.csv` (all ten policies; the ensemble rows now have
5 seeds from notebook 08), `results/policy_same_rows_xgb.csv`,
`results/knn_diagnosis_summary.csv`. Copied from the notebook printout at full precision.

---

## 28 Nov: scale and speed, results (notebook 10)

The first try on 27 Nov stopped when the free Colab GPU quota ran out after 7 of the 10
large-context runs; the rerun on 28 Nov skipped the saved runs and finished the rest.

**More rows.** Test PR-AUC at 0.172%, mean ± std over 5 seeds. XGBoost uses the settings
tuned on all training rows for every N; the foundation models use a uniform context of N
rows (the same rows XGBoost gets).

| Rows | XGBoost on N rows | TabICLv2 | TabPFN v2 | Frauds in the rows (mean) |
| --- | --- | --- | --- | --- |
| 1K | 0.002 (chance) | 0.685 ± 0.030 | 0.699 ± 0.076 | 1.2 |
| 2K | 0.002 (chance) | 0.698 ± 0.043 | 0.715 ± 0.033 | 3.4 |
| 5K | 0.521 ± 0.293 | 0.745 ± 0.029 | 0.731 ± 0.051 | 8.8 |
| 10K | 0.733 ± 0.033 | 0.762 ± 0.020 | 0.741 ± 0.023 | 16 |
| 20K | 0.790 ± 0.039 | 0.798 ± 0.027 | - | 33 |
| 50K | 0.834 ± 0.034 | 0.849 ± 0.028 | - | 85 |
| 100K | 0.849 ± 0.028 | - | - | 170 |
| 170,883 (all) | 0.865 ± 0.022 | - | - | 295 |

- More context helps TabICLv2 steadily: 0.762 at 10K, 0.798 at 20K, 0.849 at 50K. At 50K
  it is 0.016 below XGBoost on all rows and level with XGBoost on 100K rows. Of the 0.103
  gap at 10K, about 85% closes with 50K context rows. So most of the 0.172% gap is the
  context cap, not the model.
- With the same rows, TabICLv2 and XGBoost are close from 10K up (+0.03, +0.008, +0.015
  for TabICLv2 at 10K, 20K, 50K, within one std). This XGBoost keeps the settings tuned
  on all rows; XGBoost tuned on the 10K rows themselves (notebook 03) scores 0.780, above
  TabICLv2's 0.762. The fair reading is "level at equal rows", not "better".
- Below 5K rows (1-6 frauds) XGBoost learns nothing: every row gets the same score and
  PR-AUC equals the test fraud share. At 5K one seed with 6 frauds is still at chance,
  hence the 0.29 std. The foundation models are at 0.69-0.75 there.
- F1 at 50K: TabICLv2 0.844, XGBoost on 50K rows 0.836, XGBoost on all rows 0.865.
- The printout I read on 27 Nov had the 50K mean at 0.861 on 3 seeds; with all 5 seeds
  it is 0.849. Recorded here so the change is visible.
- Cost: one 50K TabICLv2 run took about 6.5 minutes on a T4, against about 1.7 minutes
  for 20K.

**Speed.** Median of 3 timed calls on a T4 (XGBoost also on CPU), seed 0, natural rate.

| Model | 1 transaction | 1,000 transactions, per transaction |
| --- | --- | --- |
| XGBoost, all rows, CPU | 0.59 ms | 0.010 ms |
| XGBoost, all rows, GPU | 2.9 ms | 0.004 ms |
| TabICLv2, 1K context | 0.75 s | 1.3 ms |
| TabICLv2, 10K context | 4.8 s | 5.0 ms |
| TabPFN v2, 1K context | 1.1 s | 2.1 ms |
| TabPFN v2, 10K context | 36 s | 40 ms |

- Almost all the cost is the context: TabICLv2 with 10K rows takes 4.8 s for one
  transaction and 5.0 s for 1,000. Every call processes the whole context again.
- For one card payment at a time, the foundation models are 1,000 to 60,000 times slower
  than XGBoost on CPU and far outside a few-millisecond authorisation budget. In batches
  (a review queue scored every few minutes) TabICLv2 with 10K context handles about 200
  transactions per second, which is workable for second-line review.
- This matches the earlier per-1,000-row figures (0.61 s and 5.1 s): those came from
  scoring 56,962 test rows in chunks of 10,000, where one context pass is shared by
  10,000 rows.
- Not tested: reusing the context's computation across calls, which would remove most of
  the per-call cost if a library supports it. Future work.

Files: `results/scale_natural.csv`, `results/latency.csv`, `results/figures/fig7_scale.png`
(redrawn on the laptop from the CSV with `scale.plot_scale`, since the Colab copy is not
on Drive). Copied from the notebook printout at full precision.

---

## 28 Nov: tables and figures rebuilt (notebook 04)

Notebook 04 rerun on every saved run (964 runs: 524 foundation-model, 325 same-rows
XGBoost, 75 full-data XGBoost, 40 XGBoost scale-curve). The zip from Colab was unpacked
into `results/`.
- `headline_table.csv`, `by_k_table.csv`, `paired_tests.csv`: unchanged apart from
  floating-point noise (largest difference 3e-16). The new runs do not touch them: they
  only use uniform contexts and full-data XGBoost.
- `policy_table_tabiclv2.csv`: identical to the notebook 09 printout.
- `fig4_policies.png`: now shows all ten policies.
- W2 files now cover every policy. The new policies behave like balanced: at 0.172% with
  1K rows they over-predict (mean predicted 0.040-0.050 against a true 0.0017) and prior
  correction brings ECE to 0.0002-0.0007. The threshold tau = pi_1 fails the same way
  (840-1,090 alerts for about 90 frauds at 10K rows).
- `runs_all.csv` grew from 478 to 964 rows.

---

## Open questions I am tracking

- Does the small-context advantage (k ≤ 2K) hold on fresh contexts (confirmatory run) and on IEEE-CIS? Fresh contexts answered 26 Nov: yes by the fixed rule (13 of 18), but only with very few frauds. IEEE-CIS not run (future work).
- Why do kNN contexts fail at 0.172%? Answered 27 Nov: groups without fraud (knn) and scores on different scales per group (knn_balanced). Per-group prior correction not run yet.
- Does the ensemble of balanced contexts hold up with seeds 2-4? Answered 26 Nov: 0.861 ± 0.031 on 5 seeds vs 0.865 for full-data XGBoost.
- How much of the 0.10 gap at 0.172% does a class-balanced context close? Answered 26-27 Nov: balanced 10K 0.812, PCA 10K 0.861, ensemble 0.861 vs 0.865; a 50K uniform context gives 0.849 (28 Nov).
- Is the TFM gain from more context rows, or from more frauds in the context? (Planned follow-up: hold the number of frauds fixed and vary their share.)
- How large is context-only noise compared with split-to-split noise? (Measured in notebook 05, cell 6.)
