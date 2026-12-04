# Chapter 8: Conclusion and LOBRA recommendation (draft)

*Draft by task M5. The structure, the limits and the wording are final; every `[[...]]` slot is
filled on Sunday from `make report` (Ali, task A4) and `make figures`. Copy numbers from
`results/results_table.csv` only, never from memory or from the fake-data run.*

## 8.1 Answers to the research questions

**RQ1 Fidelity.** [[Best candidate]] reached an SDMetrics quality score of [[mean ± SD]]
(95% CI [[low, high]]) against [[value]] for independent sampling and [[value]] for unseen real
rows. It kept the stockout rule in [[x]]% of rows (threshold 95%). [[One sentence: which business
rule, if any, it broke more often than the real data.]] CTGAN scored [[value]]; Cliff's delta
between the two candidates is [[d]] ([[small / medium / large]]).

**RQ2 Utility.** A model trained only on [[best candidate]]'s synthetic data reached macro F1
[[value]] on real holdout data, [[x]]% of the [[TRTR]] reached with real training data (threshold
90%). The model trained on the small real sample of 175 rows reached [[value]], so synthetic data
[[is / is not]] the better option for a partner who could get only a small real sample.

**RQ3 Privacy.** [[Best candidate]] produced [[0 / n]] exact copies of training rows. The 5th
percentile of its distance to the closest training row was [[value]], against [[value]] for real
rows the generator never saw, so its rows [[are not / are]] closer to the training data than
unseen real data. Anonymeter's upper risk bounds were [[x]] for singling out, [[x]] for linkability
and [[x]] for inference (threshold 0.10). As expected, SMOTE, the leaky reference, [[result]].

## 8.2 Verdict for LOBRA

[[One line per candidate from `make report`: outcome and the rules it passed or failed.]]

| Rule | GaussianCopula | CTGAN |
|---|---|---|
| Quality score high enough and above the weak baseline | [[pass/fail]] | [[pass/fail]] |
| Stockout rule kept in almost every row | | |
| Other business rules broken no more than in real data | | |
| Model on synthetic data close to model on real data | | |
| Better than a model on a small real sample | | |
| No exact copies of real rows | | |
| Synthetic rows not closer to real rows than unseen real rows | | |
| Singling-out attack risk low | | |
| Linkability attack risk low | | |
| Inference attack risk low | | |
| **Outcome** | [[outcome]] | [[outcome]] |

The rules were written down before any generator ran on the real data (Chapter 3), so this
verdict follows from them rather than from the results. [[Sensitivity: "The outcome stays the same
across every threshold range" OR "The outcome changes when <threshold> moves to <value>", from
`sensitivity.csv`.]]

**Recommendation.** [[Share openly: "A LOBRA member can share a GaussianCopula copy of this kind of
table without a data agreement." / Share under agreement: "...only under a data-sharing agreement
that forbids <the attack that failed>." / Do not share: "The generators tested are not safe enough
to replace the real data; the main reason is <rule>."]]

## 8.3 Limits

* **One company, one table.** The study uses one warehouse table of 2,500 rows. Larger or
  multi-table data (orders, shipments, products) could behave differently, especially for CTGAN,
  which usually needs more rows than the 1,750 used for training here.
* **The data is probably synthetic already.** Its columns are uniform and almost independent,
  so the only structure to keep is the stockout rule. The privacy results show how the method
  works, not the risk of a real company's data.
* **No formal privacy guarantee.** None of the generators gives differential privacy. The privacy
  evidence comes from three attacks and a distance check, under the attacker model of Chapter 3.
  A stronger attacker, for example an insider with partial real data, is out of scope.
* **Thresholds are a choice.** No accepted standard exists for the pass marks. The sensitivity
  analysis shows how much the verdict depends on them.
* **Few seeds.** Five runs per generator give wide confidence intervals; differences that fall
  inside them are reported as not shown, not as no difference.

## 8.4 Next steps for LOBRA

[[Two or three bullets, only those the results support, for example: test on a real member's
multi-table data; add a differentially private generator; agree the thresholds with LOBRA members.]]
