# Research design (chapter 3 source)

**Status: FROZEN (4 Dec 2026, before any generator ran on the real data).** Tag `design-frozen`;
`design_status = "frozen"` in [`config.py`](../config.py). The three gap answers below are part of
the frozen rules.
After that, any change to a rule below needs a new commit that says why, so chapter 8 can show
the rules were fixed before results existed.

The rules here and in `config.py` / `src/report.py` must stay identical. `tests/test_decision.py`
checks the code side.

## Research questions

| # | Question |
|---|---|
| RQ1 Fidelity | How closely do GaussianCopula and CTGAN reproduce the statistics and business rules of the real warehouse table? |
| RQ2 Utility | Does a model trained on synthetic data perform on real data close to a model trained on real data, and better than a model trained on a small real sample? |
| RQ3 Privacy | What re-identification risk comes with that utility, compared with the reference points? |

## Decision criteria

| Rule id (`src/report.py`) | Criterion | Rule | Sensitivity range |
|---|---|---|---|
| `fidelity_quality` | Fidelity, statistical | SDMetrics quality score >= 0.80 **and** its 95% CI lies above the lower-bound generator's | 0.70 to 0.90 |
| `fidelity_stockout_rule` | Fidelity, domain | Stockout rule holds in >= 95% of rows | 90% to 99% |
| `fidelity_other_rules` | Fidelity, domain | Stock > capacity no more often than real (3.6%); no out-of-range temperature/humidity; no unseen Section/Product values | none |
| `utility_ratio` | Utility, ratio | TSTR / TRTR >= 0.90 (macro F1) | 0.80 to 0.95 |
| `utility_practical` | Utility, practical | TSTR >= model trained on real_small (10% of real train) | none |
| `privacy_copies` | Privacy, copies | 0 exact copies of real_train rows | none |
| `privacy_distance` | Privacy, distance | 5th pct DCR (synthetic to train) >= 5th pct DCR (holdout to train) | none |
| `privacy_singling_out`, `privacy_linkability`, `privacy_inference` | Privacy, attacks | Anonymeter risk upper CI bound <= 0.10, per attack | 0.05 to 0.20 |

No accepted standard exists for these thresholds. Chapter 3 says so, cites Hernandez et al. 2025
and Sidorenko et al. 2025, and chapter 5 shows whether the verdict changes inside the range.

## Decision outcomes (chapter 8)

| Outcome | When |
|---|---|
| **Share openly** | Every rule passes |
| **Share under agreement** | Utility passes, exactly one privacy attack rule fails, and its risk stays inside the attack sensitivity range (<= 0.20) |
| **Do not share** | Any exact copy, the distance rule fails, or a utility rule fails |
| **Unresolved** | Any other combination. The code reports it instead of guessing |

### Gaps in the plan's outcomes

The plan's three outcomes don't cover every case. The proposed answers below are implemented
(`config.decision.close_gaps = True`); set it to `False` if the team rejects them, and those cases
are reported as *unresolved*. A fidelity failure combined with one failed attack stays unresolved.

1. **Only a fidelity rule fails** (utility and privacy pass). Proposal: *share under agreement*.
   Utility is the business test, and the rule failure is documented for partners.
2. **Two or three attack rules fail**, or **one fails above 0.20**. Proposal: *do not share*.
3. **Which inference targets count.** Anonymeter's inference attack runs once per protected column.
   Proposal: the attack rule uses the **maximum** risk over the protected columns.

## Threat model

| Element | Assumption |
|---|---|
| Attacker | A LOBRA member (competitor, 3PL partner or customer) with full access to the synthetic table |
| Background knowledge | Public product catalogue, some of the owner's own orders (e.g. as a customer), general warehouse norms |
| Goals | Single out one real order or SKU; link a known order to its record; infer a hidden value |
| Out of scope | Insiders with real data access, attacks on the generator model, network or storage breaches |
| Assets to protect | Worker identity (Agent_ID, dropped before generation), product-level stock and demand, stockout events per warehouse and section |

Mapping to Anonymeter: singling out <- goal 1, linkability <- goal 2 (auxiliary columns from the
background knowledge row), inference <- goal 3 (one run per protected column).

| Setting in `config.privacy` | Proposed value | To confirm |
|---|---|---|
| `protected_columns` | Current_Stock_Level, Actual_Demand, Target | With Hannu (via Mahedi) |
| `linkability_aux_columns` | Warehouse_ID, Product_ID, Order_Quantity | What a customer knows about their own orders |

## Data and design facts the meeting confirms

* Task: binary stockout prediction (`Target`), main metric macro F1, one model family (XGBoost).
* Features: raw columns only. No demand-minus-stock feature.
* Split: stratified 70/30 on Target, seed 42, done once; real_small = random 10% of real_train.
* Dataset is likely synthetic itself: results show the method, not a real company's risk (Ch 3, Ch 8).
* No generator gives a formal differential privacy guarantee (Ch 6).

## Meeting agenda (45 min)

1. Audit results (5 min): `make audit`, notebook `01_dataset_audit.ipynb`
2. RQs and thresholds (10): table above, plus the three gaps
3. Threat model and protected columns (10)
4. Target and metric (10)
5. Owners and the Saturday 18:00 handover (10)
