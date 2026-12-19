# Code map

Where each step of the project lives. Every link opens the file at the right line:
**Cmd + click** in VS Code, or click on GitHub once the repo is pushed.

## Quickest way to show the code

1. Open [`notebooks/00_walkthrough.ipynb`](notebooks/00_walkthrough.ipynb). It runs the whole pipeline on a small sample, from loading the data to scoring the models, with a note after every cell.
2. If sir asks "where is that done?", use the table below and jump to the function.
3. The full runs (5 seeds, all fraud rates) are the numbered notebooks. They call the same functions.

## If a link does not jump to the line (VS Code)

Links with a line number only work in the **Markdown preview** (Cmd+Shift+V), and some VS Code versions ignore the line. The reliable way:

1. Press **Cmd+P**.
2. Type the text in brackets next to the function, for example `tfm.py:35`, and press Enter. VS Code opens that file at that line.

Other ways to jump straight to a function:

- **Cmd+T**, then type the function name (`build_context`). Needs the Python extension.
- **Cmd+Shift+O** inside a file lists every function in it; pick one.
- In the **terminal** inside VS Code, a path like `src/fraudicl/tfm.py:35` is clickable and opens at that line.

## The story, step by step

| Step | What it does | Code | Notebook |
|---|---|---|---|
| 1. Data | Load the ULB file, check it has 284,807 rows and 492 frauds, split inputs from the label | [load_ulb](src/fraudicl/data.py#L36) (`data.py:36`), [check_ulb](src/fraudicl/data.py#L46) (`data.py:46`), [features_and_target](src/fraudicl/data.py#L54) (`data.py:54`) | [01 splits](notebooks/01_data_splits.ipynb) |
| 2. Split | Stratified 60/20/20 train, validation, test for 5 seeds | [base_split](src/fraudicl/data.py#L91) (`data.py:91`), [SEEDS, fractions, fraud rates](src/fraudicl/config.py#L10) (`config.py:10`) | [01 splits](notebooks/01_data_splits.ipynb) |
| 3. Fraud rates | Make 20%, 5%, 1%, 0.5% and natural by dropping only legitimate rows (nothing synthetic) | [make_splits](src/fraudicl/data.py#L123) (`data.py:123`), [_downsample](src/fraudicl/data.py#L108) (`data.py:108`), [fingerprint](src/fraudicl/data.py#L167) (`data.py:167`) | [01 splits](notebooks/01_data_splits.ipynb) |
| 4. XGBoost | Three versions (plain, scale_pos_weight, SMOTE), tuned with 50 Optuna trials on seed 0, settings reused for seeds 1-4 | [suggest_params](src/fraudicl/xgb.py#L44) (`xgb.py:44`), [fit_xgb](src/fraudicl/xgb.py#L85) (`xgb.py:85`), [tune](src/fraudicl/xgb.py#L103) (`xgb.py:103`), [SMOTE step](src/fraudicl/xgb.py#L75) (`xgb.py:75`), [run_xgb_sweep](src/fraudicl/experiments.py#L39) (`experiments.py:39`) | [02 XGBoost](notebooks/02_xgboost.ipynb) |
| 5. Foundation models | Load TabPFN v2 and TabICLv2 with frozen weights | [make_tabpfn_v2](src/fraudicl/models.py#L28) (`models.py:28`), [make_tabicl_v2](src/fraudicl/models.py#L44) (`models.py:44`) | [03 foundation models](notebooks/03_tfm_uniform.ipynb) |
| 6. Context | Pick k random training rows (never validation or test rows) and give them to the model | [build_context](src/fraudicl/tfm.py#L35) (`tfm.py:35`) | [03 foundation models](notebooks/03_tfm_uniform.ipynb) |
| 7. Predict | `fit` stores the context; test rows go in without labels, up to 10,000 per pass | [run_tfm_sweep](src/fraudicl/experiments.py#L152) (`experiments.py:152`), [predict_in_batches](src/fraudicl/tfm.py#L278) (`tfm.py:278`) | [03 foundation models](notebooks/03_tfm_uniform.ipynb) |
| 8. Same-rows XGBoost | XGBoost trained on exactly the rows the foundation model got as context | [run_matched_xgb](src/fraudicl/experiments.py#L208) (`experiments.py:208`) | [03 foundation models](notebooks/03_tfm_uniform.ipynb) |
| 9. Scoring | PR-AUC, ROC-AUC, F1 at the threshold picked on validation | [pr_auc](src/fraudicl/metrics.py#L20) (`metrics.py:20`), [best_f1_threshold](src/fraudicl/metrics.py#L86) (`metrics.py:86`), [all_metrics](src/fraudicl/metrics.py#L127) (`metrics.py:127`) | [04 results](notebooks/04_results.ipynb) |
| 10. Headline table | Mean and std over 5 seeds at the largest k that fits, and the figure | [headline_table](src/fraudicl/report.py#L76) (`report.py:76`), [plot_headline](src/fraudicl/report.py#L281) (`report.py:281`) | [04 results](notebooks/04_results.ipynb) |
| 11. Why the score falls | Score the 0.172% models on the 20%, 5%, 1% and 0.5% test sets | [rescore_by_test_mix](src/fraudicl/report.py#L185) (`report.py:185`) | [07 test-mix control](notebooks/07_test_mix_control.ipynb) |
| 12. Few frauds | Fresh random 1K and 2K contexts at 0.172% | [the uniform_fresh draw](src/fraudicl/tfm.py#L35) (`tfm.py:35`) | [08 small-context run](notebooks/08_confirmatory_and_seeds.ipynb) |
| 13. More rows and speed | XGBoost on N rows, TabICLv2 with 20K and 50K contexts, time per transaction | [run_xgb_scale](src/fraudicl/scale.py#L39) (`scale.py:39`), [latency_table](src/fraudicl/scale.py#L129) (`scale.py:129`) | [10 scale and latency](notebooks/10_scale_and_latency.ipynb) |

## How a single run fits together

```
data.py            load rows, build the splits
   |
   +--> xgb.py            tune and train XGBoost on the training rows
   |
   +--> tfm.py            build_context: pick k training rows
          |
          +--> models.py        load the frozen foundation model
          +--> experiments.py   fit (store context) -> score validation -> pick threshold -> score test
                 |
                 +--> metrics.py   PR-AUC, F1, ROC-AUC
                 +--> report.py    tables and figures
```

## Other files

| File | What it holds |
|---|---|
| [`src/fraudicl/config.py`](src/fraudicl/config.py) | seeds, split fractions, fraud rates, context sizes |
| [`tests/`](tests) | unit tests for the data, metrics, XGBoost, foundation-model and scale code (`python -m pytest tests -q`) |
| [`results/`](results) | every saved table and figure ([what each file is](results/README.md)) |
| [`docs/PROJECT_LOG.md`](docs/PROJECT_LOG.md) | dated record of each step and decision |
| [`requirements.txt`](requirements.txt) | pinned libraries |

## Extra studies, not part of the final story

These were run along the way and are kept in the repo, but the report and slides do not use them:
notebooks [05](notebooks/05_context_policies.ipynb), [06](notebooks/06_sanity_checks.ipynb) and [09](notebooks/09_more_policies_and_knn.ipynb), with
[`calibration.py`](src/fraudicl/calibration.py) and [`checks.py`](src/fraudicl/checks.py).
