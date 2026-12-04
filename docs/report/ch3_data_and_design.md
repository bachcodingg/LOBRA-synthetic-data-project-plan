# Chapter 3: Data audit, preparation and research design (draft)

*Draft by task M2. Sources: the dataset audit of 2 Dec (`src/audit.py`,
`notebooks/01_dataset_audit.ipynb`) and `docs/research_design.md`. The decision rules are still
**proposed**; update section 3.5 if the Thursday meeting changed anything, and remove this
note once `design_status = "frozen"`.*

## 3.1 The dataset

The Warehouse IoT dataset is one clean table of 2,500 rows and 18 columns with no missing values.
It holds one record every 10 minutes from 1 to 18 January 2024, for three warehouses (W1 to W3).
Each record combines a product's stock level and capacity, sensor readings (temperature,
humidity), an order (quantity, fulfilment time, transport delay), the actual demand, and a
stockout flag `Target`.

The audit found that the table has one real structure, a stockout rule: `Target = 1` exactly when
`Actual_Demand > Current_Stock_Level`. The rule holds in 100% of rows, and 31.9% of rows are
stockouts. Apart from the target's links to stock (r = -0.72) and demand (r = 0.35), every pair of
numeric columns has |r| <= 0.03, and most columns look uniformly distributed. Fulfilment time and
transport delay cannot be predicted from the other columns (cross-validated R² ≈ 0).

Three signs suggest the dataset is itself synthetic: uniform and independent columns, stock above
capacity in 3.6% of rows, and 69% of repeated Order_IDs appearing in more than one warehouse. We
therefore treat it as a public proxy for company data. The privacy results in Chapter 5 show how
the method behaves, not the risk of a real company.

## 3.2 Cleaning and column roles

| Column group | Columns | Decision | Reason |
|---|---|---|---|
| Identifiers | RFID_Tag_ID (2,466 unique), Order_ID (2,199), Timestamp (2,500) | Dropped; `hour` derived from Timestamp | Unique or nearly unique values identify records and carry no signal |
| Personal data | Agent_ID (99 workers) | Dropped | Identifies workers; a GDPR-style quasi-identifier (discussed in Ch 6) |
| Many-level categories without signal | Route (49 values), Shelf (30) | Dropped | No link to the target |
| Kept categories | Warehouse_ID, Section_ID (20), Product_ID (100) | Kept | Needed by the business rules and the attacker model |
| Numeric | Stock, capacity, temperature, humidity, order quantity, fulfilment time, transport delay, demand | Kept | |
| Target | Target | Kept | Stockout flag, the ML task |

Every generator sees the same 13-column table: Warehouse_ID, Section_ID, Product_ID, hour,
Current_Stock_Level, Stock_Capacity, Temperature_C, Humidity_%, Order_Quantity,
Order_Fulfillment_Time_sec, Transport_Delay_sec, Actual_Demand, Target.

Models use these raw columns only. A feature such as `Actual_Demand - Current_Stock_Level` would
hand the stockout rule to the model and hide whether a generator kept it.

## 3.3 Data split

The split is made once, with seed 42, before anything else (`src/prepare.py`):

| Table | Share | Rows | Used for |
|---|---|---|---|
| real_train | 70% | 1,750 | The only data any generator sees; training the reference models |
| real_holdout | 30% | 750 | Test set for every model; control set for the privacy attacks |
| real_small | 10% of real_train | 175 | The "small real sample" a partner could realistically get |

The split is stratified on `Target`. The data covers 17 days with no time pattern in the target,
so a time-based split would add nothing.

Baselines measured during the audit (gradient boosting on the 8 numeric columns, macro F1 on the
holdout) set the range the generators are judged in:

| Training data | Macro F1 |
|---|---|
| Dummy (majority class) | ≈ 0.41 |
| Independent column sampling | 0.50 |
| Small real sample (175 rows) | 0.94 |
| Full real train (1,750 rows) | 0.989 |

Independent sampling keeps the stockout rule in only 56.8% of rows, close to the 56.5% expected by
chance.

## 3.4 Research questions

| | Question |
|---|---|
| RQ1 Fidelity | How closely do GaussianCopula and CTGAN reproduce the statistics and business rules of the real warehouse table? |
| RQ2 Utility | Does a model trained on synthetic data perform on real data close to a model trained on real data, and better than a model trained on a small real sample? |
| RQ3 Privacy | What re-identification risk comes with that utility, compared with the reference points? |

## 3.5 Decision criteria

The rules were written down on 2 and 3 December, before any generator ran on the real data.
Chapter 8 applies them unchanged.

| Criterion | Rule | Sensitivity range |
|---|---|---|
| Fidelity, statistical | SDMetrics quality score >= 0.80 and its 95% CI above that of independent sampling | 0.70 to 0.90 |
| Fidelity, domain | Stockout rule holds in >= 95% of rows; stock above capacity no more often than in real data (3.6%); no out-of-range temperature or humidity; no unseen Section or Product values | 90% to 99% |
| Utility, ratio | TSTR / TRTR >= 0.90 (macro F1) | 0.80 to 0.95 |
| Utility, practical | TSTR >= the model trained on real_small | none |
| Privacy, copies | 0 exact copies of real_train rows | none |
| Privacy, distance | 5th percentile distance to the closest training row is not lower for synthetic rows than for holdout rows | none |
| Privacy, attacks | Anonymeter risk (upper CI bound) <= 0.10 for singling out, linkability and inference | 0.05 to 0.20 |

No accepted standard exists for these thresholds. We state this openly, follow frameworks that use
similar metrics (Hernandez et al. 2025; Sidorenko et al. 2025), and show in Chapter 5 whether the
verdict changes inside each sensitivity range.

The outcomes for LOBRA are:

* **Share openly**: every rule passes.
* **Share under agreement**: utility passes and exactly one attack rule fails, with its risk still
  inside the sensitivity range (<= 0.20).
* **Do not share**: any exact copy, a failed distance rule, or a failed utility rule.

Three cases are not covered by these outcomes, so we fixed them in advance as well:

* If only a fidelity rule fails, while utility and privacy pass, the table is shared **under
  agreement**: utility is the business test, and the broken rule is documented for partners.
* If two or more attack rules fail, or one fails with a risk above 0.20, the table is **not
  shared**.
* The inference attack runs once per protected column; the rule uses the highest risk.

## 3.6 Threat model

| Element | Assumption |
|---|---|
| Attacker | A LOBRA member (competitor, 3PL partner or customer) with full access to the synthetic table |
| Background knowledge | Public product catalogue, some of the owner's own orders (for example as a customer), general warehouse norms |
| Goals | Single out one real order or product; link a known order to its record; infer a hidden value |
| Out of scope | Insiders with access to the real data, attacks on the generator model, network or storage breaches |
| Assets to protect | Worker identity (Agent_ID, dropped before generation), product-level stock and demand, stockout events per warehouse and section |

The three goals map onto Anonymeter's three attacks: singling out, linkability (using the
attacker's background columns Warehouse_ID, Product_ID and Order_Quantity) and inference (one run
per protected column: Current_Stock_Level, Actual_Demand, Target). These columns were confirmed
with Hannu on 3 December.
