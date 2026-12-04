# Chapter 4: Pipeline (draft)

*Draft by task M2. Everything here describes code in the repository as of 4 Dec. Re-check the
CTGAN settings after Ali's real-data run (task A1): if seed 0 took more than 30 minutes, the plan
cuts to 3 seeds or 150 epochs, and this chapter must say so.*

## 4.1 Overview

One command runs the whole experiment: `make all` = prepare → generate → evaluate → report →
write-up → demo page.
Each stage is one Python script that reads the previous stage's CSV files and writes its own, so
any stage can be rerun alone and every number in the report can be traced to a file.

| Stage | Script | Input | Output |
|---|---|---|---|
| Prepare | `src/prepare.py` | raw CSV (never in git) | real_train, real_holdout, real_small |
| Generate | `src/generate.py` | real_train | 4 generators x 5 seeds = 20 synthetic tables |
| Fidelity | `src/fidelity.py` | real_train, every synthetic table, real_holdout | `fidelity.csv` |
| Utility | `src/utility.py` | real_train, real_small, synthetic tables, real_holdout | `utility.csv` |
| Privacy | `src/privacy.py` | real_train, synthetic tables, real_holdout | `privacy.csv` |
| Statistics | `src/stats.py` | the three result CSVs | means, CIs, Cliff's delta |
| Report | `src/report.py` | all of the above | results table, verdict, figures |
| Demo page | `src/site.py` | result CSVs + the 50-row fake table | `site/index.html` |
| Write-up | `src/writeup.py` | result CSVs, figures | Ch 5, Ch 8, Word file, slides |

*[Pipeline diagram: the table above as boxes and arrows, for the slide and the report.]*

## 4.2 Generators and their roles

Every generator gets only real_train and returns a table with the same number of rows (1,750),
the same 13 columns and the same data types. Each runs with seeds 0 to 4.

| Generator | Role | How it works | Settings |
|---|---|---|---|
| Independent sampling | Lower bound | Draws every column separately from its values in real_train, so all links between columns, including the stockout rule, are lost | none |
| GaussianCopula (SDV 2.2) | Candidate 1 | Models each column's distribution and joins them with a Gaussian correlation structure | SDV defaults; column types set explicitly so product IDs are not treated as identifiers |
| CTGAN (SDV 2.2) | Candidate 2 | A conditional generative adversarial network for mixed tables | 300 epochs; raised only if the quality score improves on seed 0 |
| SMOTE (SMOTENC, imbalanced-learn 0.14) | Leaky reference | Each new row lies between a real row and one of its 5 nearest real neighbours of the same class; categories are copied from a neighbour | Each class is doubled and only the new rows are kept, so the class balance matches real_train |
| Real holdout | Upper reference | Real rows the generators never saw, scored as if they were synthetic | none |

Two implementation details matter for reproducibility. First, SDV fixes its own random state, so
without an explicit seed every run returns the same table; the seed is set after training.
Second, CTGAN's training itself is random, so the PyTorch and NumPy seeds are also set before
training. With both in place, the same seed gives the same table, and a test checks this for all
four generators.

With 1,750 training rows the data is small for CTGAN. The plan expects it to score below
GaussianCopula and reports that as a finding, not a failure.

## 4.3 Evaluation code

**Fidelity** (`fidelity.py`): the SDMetrics quality report (column shapes, column pair trends,
overall score) and diagnostic report, plus four business rules written as Python functions: the
stockout rule, stock above capacity, temperature and humidity inside the real ranges, and no
unseen Section, Warehouse or Product values. The output is the share of rows breaking each rule.

**Utility** (`utility.py`): one model family, XGBoost. Its settings are tuned once with 5-fold
cross-validation on real_train (max depth 3 or 5, 100 or 300 trees, learning rate 0.05 or 0.1)
and then reused for every training set. Categorical columns are one-hot encoded inside a
scikit-learn pipeline, so the encoder only ever sees the training set. Four models are compared on
real_holdout with macro F1: dummy, full real (TRTR), small real, and one per synthetic table (TSTR).

**Privacy** (`privacy.py`):

* Exact copies: synthetic rows identical to a real_train row on all 13 columns.
* Distance to closest record (DCR): numeric columns are standardised and categories one-hot
  encoded, both fitted on real_train only. For every synthetic row the Euclidean distance to its
  nearest real_train row is computed exactly (ball tree). The 5th percentile is compared with the
  same value for real_holdout rows. DCR is a sanity check only, because similarity metrics alone do
  not prove privacy (Ganev & De Cristofaro 2023).
* Anonymeter: three attacks with real_holdout as the control set, 500 attacks each (capped at the
  control size), seeded so reruns give the same risks.
    * Singling out: multivariate queries over 3 columns.
    * Linkability: the attacker joins the columns they know from their own orders (Warehouse_ID,
      Product_ID, Order_Quantity) with the other non-protected columns.
    * Inference: one run per protected column (stock level, demand, stockout flag); the rule
      uses the column with the highest risk.

  Anonymeter requires numpy older than 1.27, which clashes with the generator libraries, so the
  privacy step runs in its own Python environment (`make venv-privacy`).

**Statistics** (`stats.py`): mean ± SD over the 5 seeds with a 95% t-interval, a bootstrap 95% CI
of each holdout metric (1,000 resamples), and Cliff's delta between GaussianCopula and CTGAN. A
Wilcoxon test is not used: with 5 paired seeds its smallest possible two-sided p-value is 0.0625.

**Decision rules** (`report.py`): each rule returns pass, fail or pending. The thresholds live
only in `config.py`, so the verdict can be rerun across every sensitivity range.

## 4.4 Tool stack

| Task | Tool |
|---|---|
| Data handling, independent sampling | pandas |
| Configuration (paths, seeds, column roles, thresholds) | Pydantic |
| Generators | SDV 2.2 (GaussianCopula, CTGAN), imbalanced-learn 0.14 (SMOTENC) |
| Fidelity | SDMetrics 0.33 |
| Utility model | XGBoost 3.1, scikit-learn 1.8 |
| Privacy attacks | Anonymeter 1.1, in a separate environment (numpy < 1.27) |
| Statistics | NumPy, SciPy |
| Figures and demo page | Plotly, Jinja2 |
| Tests | pytest |
| Reproducible runs | Docker (python:3.12-slim), Make |
| Continuous integration | GitHub Actions, on the 50-row fake table only |

## 4.5 Reproducibility and data protection

* **Configuration in one place.** Seeds, split sizes, column roles and every threshold are in
  `config.py`; no script hard-codes them.
* **Docker.** The image pins Python 3.12 and installs the CPU build of PyTorch, so the pipeline
  runs the same way on every laptop.
* **Tests.** Over 100 pytest tests run on every push. They include the plan's leakage controls: no
  holdout row in the training set, encoders and scalers fitted on the training set only,
  hyperparameters never tuned on the holdout, no feature derived from the target, every synthetic
  table with the same columns and types as real_train, business rules checked on a hand-made table
  with known violations, and the same seed giving the same table.
* **Continuous integration.** GitHub Actions runs the data guard, the tests and the full pipeline
  on a 50-row fake table, runs the Anonymeter tests in their own environment, and builds the
  Docker image.
* **Real data never enters git.** The real CSV stays in the team's Teams folder. A pre-commit hook
  and `make guard` reject any data file, any fake table over 200 rows and any notebook with saved
  outputs. Only aggregate results (scores, rates, counts) leave a team member's laptop.
