# Chapter 5: Validation and utility results (draft)

*Draft by task A6. Structure and wording are final; every `[[...]]` slot is filled from the
real-data run. Sources: `results/results_table.md` (paste it as Table 5.1), `stats_seeds.csv`,
`stats_bootstrap.csv`, `stats_candidates.csv`, `verdict.csv`, `sensitivity.csv` and the
figures in `results/figures/`. Never copy numbers from the fake-data (fixture) run.*

## 5.1 Overview

All 20 synthetic tables (4 generators x 5 seeds) and the real holdout were scored with the same
code. Table 5.1 is the main result; every value is a mean ± SD over the 5 seeds.

**Table 5.1** *[[paste `results/results_table.md`]]*

## 5.2 Fidelity (RQ1)

[[Best candidate]] reached an SDMetrics quality score of [[mean ± SD]] (95% CI [[low]] to
[[high]]). This is [[above / below]] the 0.80 pass mark and [[above / not above]] independent
sampling, whose CI ends at [[value]]. Unseen real rows score [[value]], the best a generator can
reasonably reach.

The stockout rule held in [[x]]% of [[best candidate]]'s rows, against 100% in real data and
[[x]]% for independent sampling, which breaks every link between columns. [[One sentence on the
other rules: stock above capacity (real rate 3.6%), ranges, unseen categories.]]

Figures 5.1 to 5.3 (`results/figures/`) compare the real training data with [[best candidate]]:
the stock-level distribution, the warehouse shares and the correlation matrix. [[One sentence each
on what they show: matching shapes, and whether the stock–target link (r = −0.72 in real data)
survives.]]

GaussianCopula against CTGAN: Cliff's delta on the quality score is [[d]] ([[size]]) and the two
CIs [[overlap / do not overlap]] (`stats_candidates.csv`). [[If CTGAN is lower: as expected with
1,750 training rows, CTGAN underperforms; we report this as a finding.]]

## 5.3 Utility (RQ2)

**Figure 5.4** *[[bar chart: dummy, small real, TRTR, TSTR per generator, with CIs — the demo page
step 6 chart or a Plotly export]]*

| Training data | Macro F1 on real_holdout | 95% CI |
|---|---|---|
| Dummy (majority class) | [[value]] | [[bootstrap CI]] |
| Small real sample (175 rows) | [[value]] | [[bootstrap CI]] |
| Full real train (TRTR) | [[value]] | [[bootstrap CI]] |
| [[best candidate]] (TSTR, 5 seeds) | [[mean ± SD]] | [[t-interval over seeds]] |

Single models (dummy, small real, TRTR) get a bootstrap CI from 1,000 resamples of the holdout;
synthetic models get a t-interval over the 5 seeds. A model trained on [[best candidate]]'s data
reached [[x]]% of the real-data score (pass mark 90%). It [[beat / did not beat]] the model trained
on the small real sample, so [[one sentence on what that means for a partner]].

SMOTE reached [[value]], close to real data, as expected: its rows are interpolated between real
rows. Section 5.4 shows the price of that.

## 5.4 Privacy (RQ3)

No generator except [[none / SMOTE]] produced exact copies of training rows. For the distance
check, the 5th-percentile distance to the closest training row was [[value]] for [[best
candidate]] against [[value]] for unseen real rows, so its rows are [[not closer / closer]] to the
training data than new real data would be. SMOTE's value of [[value]] fails this check, which
confirms that the check can detect leakage.

**Figure 5.5** *[[Anonymeter risk per attack and generator with CIs — demo page step 7]]*

Anonymeter's upper risk bounds for [[best candidate]] were [[x]] (singling out), [[x]]
(linkability) and [[x]] (inference, worst protected column: [[column]]), against a pass mark of
0.10. [[One sentence comparing with independent sampling (lower bound) and SMOTE (leaky).]]

The distance check is a sanity check only; similarity metrics alone do not prove privacy (Ganev &
De Cristofaro 2023). The attack results are the main evidence.

## 5.5 Sensitivity analysis

`sensitivity.csv` reruns the verdict at both ends of every threshold range, one threshold at a
time, and with all thresholds strict or all lenient.

[[Either: "The verdict for both candidates is the same in all 11 scenarios." Or: a short table of
the scenarios where it changes, from the rows with `changes_verdict = True`.]]

## 5.6 Summary

| Question | Answer for [[best candidate]] |
|---|---|
| RQ1 Fidelity | [[pass / fail, with the key number]] |
| RQ2 Utility | [[pass / fail, with the key number]] |
| RQ3 Privacy | [[pass / fail, with the key number]] |

Chapter 8 turns these results into the LOBRA recommendation.

---

### Ali's slides (2 to 3)

| # | Title (the message) | Exhibit |
|---|---|---|
| 1 | [[e.g. "A model trained on synthetic data reaches 93% of the real-data score"]] | Utility bar chart with CIs (Figure 5.4) |
| 2 | [[e.g. "Synthetic data beats a small real sample"]] | TSTR vs small real, with CIs |
| 3 | The results table (shared core slide) | Table 5.1 |
