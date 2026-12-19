# Evaluation questions and answers

Questions I expect at the mid and final evaluations, with the answer and where the
evidence is. Numbers marked *(seed 0)* are preliminary until all 5 seeds are in.

---

## The problem

**Q. What is the project in one sentence?**
Whether tabular foundation models, which predict from a table of labelled examples
without any training, can match a tuned XGBoost on card fraud when fraud is rarer
than 1%, and how much that depends on which rows they are shown.

**Q. Why is this not already answered?**
The benchmarks where TFMs beat gradient-boosted trees (OpenML-CC18, TALENT,
TabArena) either exclude datasets with a minority class below 5% or report accuracy
and ROC-AUC. The one imbalance benchmark that goes down to 0.17% (CLIMB) does not
include TFMs. So the fraud regime is exactly where neither side has measured.

**Q. What is "in-context learning" for tables?**
The model gets a set of labelled rows (the context) together with the rows to
predict, and outputs predictions in one forward pass. No weights are updated. It is
the tabular version of giving an LLM examples in the prompt. TabPFN was pretrained
on millions of synthetic tables so that this forward pass approximates Bayesian
prediction.

**Q. Why is context construction the core of the project?**
The weights are frozen, so the only thing I can change is which rows the model sees.
TabPFN v2 handles about 10K context rows. At 0.172% fraud, 10K random rows contain
about 17 frauds, so most of the fraud information is simply never shown to the model.

---

**Q. If the prediction depends on the context, how do you give the context, and isn't the answer just random?**
The model has no training step: `fit` only stores the context rows and labels, and
at prediction time each test row attends to all of them. So yes, a different context
gives different predictions. That dependence is what the project studies, and it is
controlled in four ways:
1. Every context is built from a seed by a fixed rule and its row indices are saved, so a run can be repeated exactly.
2. XGBoost is trained on the same saved rows, so both families see identical data.
3. Five seeds give five different contexts, so the reported ± std includes context noise. A separate test redraws only the context on a fixed split to measure that noise on its own.
4. The W1 policies replace a random choice with a deliberate one (balanced, kNN), and the ensemble policies average 5 contexts so no single draw decides the answer.

**Q. Isn't that the same as XGBoost giving a different model on different training data?**
Yes, it's the same idea. The difference is cost and size: XGBoost can use all 170K
training rows, while a TFM's context is limited to about 10K. Which 10K is chosen
therefore matters much more for a TFM.

---

## Data and splits

**Q. Why ULB, and how do you get different fraud rates?**
ULB is real card data with 0.172% fraud (492 of 284,807). I make higher rates by
dropping legitimate rows inside each split, keeping every fraud. That way the
features, frauds and preprocessing stay fixed and only the fraud rate changes.

**Q. Why are the levels "nested"?**
For each seed the legitimate rows are shuffled once and each fraud rate takes a
prefix of that order, so the 20% rows are a subset of the 5% rows, and so on. A drop
in PR-AUC from one level to the next is then caused by the fraud rate, not by a
different random sample of legitimate rows.

**Q. Why 5 seeds?**
Each test split has only ~98 frauds, so PR-AUC moves by about ±0.02 just from which
rows are drawn. Five repeats give a mean and a spread, and any difference smaller
than the spread is not treated as real.

**Q. Isn't a random stratified split unrealistic for fraud?**
Yes, fraud patterns drift over time, and a time-ordered split would be harder. I
followed the proposal's stratified protocol for the course and plan a time-ordered
check on ULB's `Time` column as a robustness test.

**Q. How do you know every model was tested on the same rows?**
The split indices are saved once and fingerprinted (`431e76c7a7e44ec0`). Every
notebook checks the fingerprint before running, and the paired tests assert that the
test rows are identical for the two models being compared.

---

## Metrics

**Q. Why not accuracy?**
Predicting "not fraud" for every transaction scores 99.83% accuracy and catches
nothing.

**Q. Why PR-AUC and not ROC-AUC?**
ROC-AUC uses the false-positive *rate*, which stays tiny when legitimate rows vastly
outnumber frauds, even if most alerts are false. In my XGBoost results ROC-AUC stays
at about 0.98 from 20% down to 0.172%, while PR-AUC falls from 0.97 to 0.87.
PR-AUC is built on precision, which is what an analyst feels: how many alerts are wasted.

**Q. What does a PR-AUC of 0.865 mean?**
Averaged over all thresholds, precision is about 0.87 at the points where each fraud
is caught. A model with no skill scores the fraud rate (0.0017 at 0.172%), so 0.865
is about 500 times better than chance.

**Q. Why do recall at top 1% and precision at the 0.1% budget look odd at 20%?**
At 20% the test set has 490 rows, so the top 1% is 5 rows. Recall can't exceed
5 / 98 = 0.051, and precision at a 0.1% budget is judged on a single row. These
metrics only mean something at 1% and below, so I only report them there.

**Q. How is the F1 threshold chosen?**
On validation, then applied unchanged to test. Choosing it on test would overstate F1.

**Q. How do you test whether a difference is real?**
Paired bootstrap per seed: both models are scored on the same resampled test rows
1,000 times, and I look at the 95% interval of the difference. Frauds and legitimate
rows are resampled separately so every resample has exactly 98 frauds.

---

## Models and fairness of the comparison

**Q. Which exact models do you use?**
TabPFN v2 (original checkpoint from the Nature paper, `tabpfn-v2-classifier.ckpt`)
and TabICLv2 (`tabicl-classifier-v2-20260212.ckpt`), with frozen weights. The
current `tabpfn` package defaults to v3.5, a different model, and its default v2
file was fine-tuned on real data, so I pin the original explicitly in `models.py`.

**Q. How strong is the XGBoost baseline?**
Three ways of handling imbalance (plain + tuned threshold, `scale_pos_weight`,
SMOTE), each tuned with 50 Optuna trials per fraud rate on validation PR-AUC with
early stopping. The test set is never used in tuning.

**Q. Why does SMOTE not help?**
Once the decision threshold is tuned, the trees already handle the imbalance, so all
three variants land within one standard deviation of each other. SMOTE also gives
worse probabilities (ECE about 0.02-0.03 vs 0.001 for plain at 1% and 0.5%), because
it trains on more frauds than really exist.

**Q. Isn't it unfair that XGBoost sees 170K rows and the TFM only 10K?**
That is why there is a matched-budget XGBoost: the same k rows the TFM saw. Comparing
TFM to matched XGBoost isolates the model family. Comparing TFM to full-data XGBoost
answers the practical question: is a TFM worth using at all on this data?

**Q. Why was XGBoost retuned?**
At first matched XGBoost scored exactly chance whenever its rows held only 1-2
frauds. I checked the cause on synthetic data. The search space started
`min_child_weight` at 1, which with ~0.1% frauds forces every leaf to hold ~1,000
rows, so no split could isolate the frauds. I widened the range to [0.001, 20] and
retuned both XGBoost arms. Full-data XGBoost moved by at most 0.009 (less than the
seed spread), so the fix only matters for tiny training sets.

**Q. Why use the largest k in the headline instead of the best k?**
Picking the best k after seeing test scores would flatter the TFMs. The largest k
that fits is a rule fixed in advance.

---

**Q. Which context policies did you compare, and why those?**
Uniform (baseline), stratified (keeps the fraud rate, removes draw luck), balanced
(all training frauds up to half the context), kNN and kNN with all frauds
(query-conditional retrieval, as in LoCalPFN), and ensembles of 5 uniform or 5
balanced contexts averaged in log-odds (the EasyEnsemble idea applied to contexts).
Each one targets a specific reason the uniform context fails below 1%: too few
frauds, frauds that aren't relevant to the row being scored, or too little of the
training data used.

**Q. Why is kNN done per cluster and not per test row?**
One context per test row would be ~57,000 model fits at 0.172%. I cluster the rows
to predict (about 1,000 per cluster) and retrieve the nearest training rows to each
cluster centre, in standardised features so Amount and Time don't dominate the
distance.

---

**Q. Are the predicted probabilities meaningful, or only the ranking?**
PR-AUC only uses the ranking. For probabilities I measure ECE and Brier score. Full-data
XGBoost is trained on the real fraud rate and should be close to calibrated. A TFM's
probabilities follow its context's fraud rate, so a balanced context (~3% fraud)
over-predicts at a 0.172% real rate. I correct this with Bayes' rule (prior
correction), which rescales the probabilities without changing their order, so PR-AUC
is unaffected.

**Q. What threshold would you use in practice?**
I compare four on the same test rows: 0.5 (library default), π₁ (McDowell et al.'s
rule, tested only down to 5%), the F1-best threshold from validation, and a fixed
alert budget of the top 0.1% of transactions. A fraud team usually works to a budget
(how many cases they can review per day), so the budget rule answers the practical
question: of the ~57 alerts a day, how many are real fraud?

**Q. Why does the prior correction not change PR-AUC?**
It is a monotone function of the probability: if p_a > p_b before, then p'_a > p'_b
after. PR-AUC depends only on the order of the scores.

---

## Questions raised at the mid-evaluation (24 Nov)

**Q. The context gets bigger as the fraud rate goes down. Why does PR-AUC still fall?**
Two reasons, and notebook 07 measures how much each one contributes.
1. The context does not grow nearly as fast as fraud gets rarer. From 20% to 0.172% the
   fraud rate falls 116 times, the context grows only 10 times (1K to 10K rows, the most
   TabPFN v2 was pretrained for), so a random context holds about 200 frauds at 20% but
   about 16 at 0.172%.
2. The test set itself gets harder. Every test set has the same 98 frauds, but 392
   legitimate rows at 20% and about 56,900 at 0.172%. With more legitimate rows the same
   model makes more false alarms, so precision and PR-AUC fall.

Notebook 07 takes the models built at 0.172% and scores them again on the 20% test set
(the levels are nested, so every row already has a score). TabICLv2 gets 0.959 there,
almost the 0.970 of the model built at 20%, against 0.762 on the natural test set. So
about 95% of the fall is reason 2 and about 5% is reason 1 (TabPFN v2: 90% / 10%; for
full-data XGBoost all of it is reason 2). At a fixed threshold TabICLv2 catches exactly
the same frauds on every test set (recall 0.802) and only precision changes (1.000 on
the 20% test set, 0.853 on the natural one). Evidence: `results/rescore_by_test_mix_summary.csv`, figure 6.

**Q. Then is the 0.10 gap to XGBoost at 0.172% not real?**
It is real for deployment, because the real test set is the natural one. But it is a
small difference in ranking made large by the test mix: the same TabICLv2 and XGBoost
models differ by 0.010 on the 20% test set and by 0.103 on the natural one.

**Q. Did you compute F1, or only PR-AUC?**
Every run has F1 at the threshold that gave the best F1 on validation, applied
unchanged to test (`headline_table.csv`, `by_k_table.csv`). At 0.172%: TabICLv2 0.826,
TabPFN v2 0.816, XGBoost on the same 10K rows 0.796, XGBoost on all rows 0.865. F1
gives the same ordering as PR-AUC. I keep PR-AUC as the headline because F1 depends on
one threshold, while PR-AUC summarises all of them.

**Q. How exactly is the context given? Random?**
By default yes: for each seed the training pool is shuffled once and the first k rows
are taken (k = 1K, 2K, 5K or 10K, as far as the pool allows; at 20% the pool has only
1,475 rows). The contexts are nested, so the 2K context is the 1K context plus 1,000
more rows. The context is the full rows: 30 features plus the 0/1 label. The other
policies (stratified, balanced, kNN, ensembles) change only which rows are picked.

**Q. How are the test rows given, one at a time or all together? How many?**
All the test rows of the split, 490 at 20% up to 56,962 at 0.172%, always 98 frauds.
They go to the model in chunks of 10,000 only so they fit in GPU memory. Inside the
model each test row attends to the context rows and never to the other test rows, so
every row gets the same score it would get on its own and the chunk size changes
nothing. Each of the 5 seeds has its own split and its own context.

**Q. How do TabPFN v2 and TabICLv2 work inside?**
Both are transformers trained once, before I use them, on synthetic tables only. The
makers generate tables from random cause-and-effect graphs (structural causal models),
hide some labels, and train the network to predict them from the rest. Done over about
100 million tables, the network learns a general way of predicting from a labelled
table. At use time the weights are frozen and my context plays the role of the
training data.
- TabPFN v2 (Hollmann et al., Nature 2025) gives every cell of the table its own
  vector and alternates attention across the features of a row and across the rows of
  a feature. Test rows read the training rows but never influence each other. Built for
  up to 10,000 rows and 500 features; the cost grows with rows² × features, which is
  why it is slow (about 40 s per 1,000 test rows at k = 10K on a T4).
- TabICLv2 (Qu et al., 2026) first summarises each column, then compresses each row
  into one vector, and only then runs attention across rows, with the labels added to
  the context rows. Comparing rows as single vectors makes it about 8 times faster for
  me (about 5 s per 1,000 rows at k = 10K). It was pretrained on tables up to 60K rows and uses a
  rescaled attention so it can still pick out a few useful rows among thousands, which
  is the situation of 16 frauds in a 10K context.
Papers: `SMAI Project/03_papers/`.

---

## Results so far

**Q. What is the main result so far?**
Full-data XGBoost: 0.966 at 20% down to 0.865 ± 0.022 at 0.172%. TFMs with a uniform
context keep up at 20% and 5% (0.970 and 0.944) but fall about 0.10 behind at 0.172%
(0.762 ± 0.020 for TabICLv2), all over 5 seeds. A balanced context cuts that gap to 0.05.

**Q. Why do the TFMs fall behind below 1%?**
A 10K uniform context at 0.172% contains only about 16 of the 295 training frauds
(mean over 5 seeds). The model is shown very little of the class it has to find. On
the same rows XGBoost does no better, and a balanced context with all the frauds
recovers half the gap, so the problem is the context, not the model. Notebook 07 adds
that most of the size of the gap comes from the natural test set: scored on the 20%
test set, the same models differ by only 0.010.

**Q. What is the most surprising observation?**
Two things. First, with only about 1 fraud among 1,000 context rows, both TFMs reach
PR-AUC near 0.69 at 0.172% (chance is 0.0017), ahead of XGBoost on the same rows
(0.645). Second, kNN retrieval, which recent papers recommend for large tables, does
much worse than a random context here.

**Q. Which TFM is better?**
So far they are close in PR-AUC, with no consistent winner across fraud rates.
TabICLv2 is about 8× faster (5.0 vs 40 seconds per 1,000 predictions at k = 10K on a
T4 GPU, `results/latency.csv`), so it is the more practical one.

**Q. Can a TFM be used in a real fraud system?**
Not inline at card authorisation. One transaction takes 4.8 s with TabICLv2 and a 10K
context (36 s with TabPFN v2), against 0.59 ms for XGBoost on a CPU. In batches of
1,000, TabICLv2 scores about 200 transactions a second, which is enough for an
offline review queue. It could also serve as a cold-start model for a new market with
only a handful of labelled frauds, where it needs no training (`results/latency.csv`).

---

**Q. The TFMs score well. Are they overfitting or memorising the data?**
They can't overfit in the usual sense: the weights are frozen and never trained on
our rows. I checked the other ways a score could be inflated (notebook 06):
1. **Leakage:** no context ever contains a validation or test row (every saved context checked).
2. **Duplicates:** 4 of the 98 test frauds have an exact copy in training. Removing them lowers every model by 0.002-0.015, the TFMs no more than XGBoost, so they aren't recognising copies.
3. **Memorisation:** with the context labels shuffled, PR-AUC drops from 0.77 to 0.07 at 0.172% and to chance at 1%. A model that remembered ULB would still score well.
4. **Chance:** paired bootstrap pooled over 5 seeds, with Holm's correction over 32 cells.

**Q. Why isn't the shuffled-label score exactly chance at 0.172%?**
It's 0.07-0.09 against a chance level of 0.0017. Frauds are unusual transactions, and
a row unlike anything in the context gets a less confident "legitimate", so outliers
drift up the ranking even with wrong labels. That's an outlier effect. It's still
about 90% below the real-label score, which memorisation wouldn't give.

**Q. Do the TFMs really beat XGBoost when frauds are scarce?**
Not full-data XGBoost: it's 0.10 ahead at 0.172% with a random context, and 0.05 ahead
with a balanced one. Against XGBoost trained on the same rows, what matters is the
size of the context: with 1-2K rows the TFM is ahead in all 18 cells (every fraud
rate, both models), 13 with p < 0.05 and 3 still significant after Holm correction.
The gain is biggest at 0.172% (+0.04 to +0.065). From 5K rows on, trees catch up. I
first described it as "fewer than 10 frauds", but the 0.172% / 5K cell (8.8 frauds,
XGBoost level) rules that out, so I corrected it. It's exploratory until the
confirmatory run on fresh contexts.

**Q. What is Holm's correction and why use it?**
I test 32 cells. At p < 0.05, about 1-2 would look significant by luck alone. Holm
sorts the p-values and multiplies the smallest by 32, the next by 31, and so on, so
the chance of even one false positive across all 32 stays at 5%.

**Q. Which context policy works best?**
Balanced: all 295 training frauds plus legitimate rows. At 0.172% it beats uniform on
5 of 5 seeds at k = 1K (0.786 vs 0.686), and a balanced 1K context beats a random 10K
one. An ensemble of 5 balanced contexts reaches 0.858 at 10K, against 0.865 for
full-data XGBoost (2 seeds so far). kNN retrieval fails at this fraud rate.

**Q. Isn't the balanced context just undersampling? Does XGBoost gain the same?**
Yes, it's the same idea, and I tested it: XGBoost trained on exactly the same balanced
rows gains almost as much (0.835 vs 0.830 for TabICLv2 at 10K, seeds 0-1). So the
lesson is "show the model every fraud", for both families. The TFM keeps a small edge
at 1K-5K rows, within noise on 2 seeds.

**Q. What did you find on calibration and thresholds (RQ3)?**
A balanced context at 0.172% is 3-30% fraud, so the model thinks fraud is that common:
mean predicted probability 0.040 against a real rate of 0.0017 at k = 1K. Prior
correction fixes it (ECE 0.038 → 0.0004) and leaves PR-AUC unchanged. The τ = π₁ rule
fails at 0.172%: it flags 600-1,800 transactions to catch about 90 of 98 frauds, so 8-9
of every 10 alerts are false. With corrected probabilities, plain τ = 0.5 works about
as well as the tuned threshold.

**Q. Why does kNN fail?**
Still being checked. My best explanation: each cluster of test rows gets its own
context, so scores from different clusters aren't on one scale, but PR-AUC ranks all
test rows together. And with all frauds plus only the nearest legitimate rows, a normal
transaction far from the cluster centre looks unlike any legitimate row it was shown.

**Q. How noisy is a random context?**
On one fixed split, 5 random 1K contexts at 0.172% scored from chance (a draw with no
fraud) to about 0.7. At 10K the context-only std (0.040) is twice the std across splits
(0.020). That's the case for choosing the context deliberately.

---

## Mistakes and limitations

**Q. Did anything go wrong?**
Two things, both caught and fixed before drawing conclusions:
1. Context sizes were first drawn independently, so a 2K context could hold fewer frauds than a 1K one. I made them nested.
2. XGBoost's search space made it unable to learn from 1-2 frauds. I widened it and retuned.

Both are in `docs/PROJECT_LOG.md`, with the old results kept as `results/archive_*`.

**Q. What are the main limitations?**
- One real dataset for the main sweep (the IEEE-CIS realism check was not run).
- Stratified rather than time-ordered splits.
- XGBoost tuned on seed 0 and reused for seeds 1-4.
- Only ~98 test frauds per split, so small differences can't be resolved.

---

## After the mid-evaluation

**Q. What was added after the mid-evaluation?**
- The remaining W1 policies: hard-negative, PCA-based and clustering-based contexts (notebook 09).
- A confirmatory run for the small-k advantage on fresh contexts, with the rule fixed in advance (notebook 08): 13 of 18 cells favour the foundation models, sign test p = 0.048, clear only at 0.172%.
- Why kNN contexts fail (notebook 09). Per-group prior correction for them was not tried.
- W4: score and prediction time as the training pool grows, against XGBoost (notebook 10).
- Not done: the IEEE-CIS realism check and W3 (frozen TabPFN embeddings into XGBoost).

**Q. What changed from the proposal?**
- Compute: everything ran on a Colab T4, not the ADA cluster. Runs are saved one at a time to Drive so a disconnect only loses the current run.
- The mid-evaluation moved from the planned week 6 to 2-4 Nov, so W2 (calibration and thresholds) is already done, earlier than planned.
- XGBoost's search range for `min_child_weight` was widened after I found it blocked learning from 1-2 frauds; both XGBoost arms were retuned.
- Added beyond the proposal: leakage, duplicate and shuffled-label checks, Holm correction, and a test of how much the result depends on the context draw alone.
- Target encoding and imputation from the proposal are only needed for IEEE-CIS; ULB has no categorical or missing values.
