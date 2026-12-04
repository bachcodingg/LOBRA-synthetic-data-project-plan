# Work assignment: Fri 4 Dec to Mon 7 Dec

Written Thu 3 Dec, after step 5 (all four generators over 5 seeds) was merged. From here on
**Ali and Mahedi own all remaining work**. Gia reviews and merges their pull requests and
answers questions about the pipeline, but does not write their scripts (plan: "Schedule and
ownership").

The split follows the plan, with one change: Gia's remaining tasks move to Ali and Mahedi.
Ali takes the technically harder parts: the Anonymeter attacks in Docker, statistics, the results
table and the sensitivity rerun. Mahedi takes the well-specified code (copies, DCR, figures) and
most of the writing, the hand-over to the Ch 6/7 writers and the Word merge.

## What already works (do not rebuild)

| Piece | Where | Status |
|---|---|---|
| Split: real_train / real_holdout / real_small | `src/prepare.py` | done |
| 4 generators x 5 seeds | `src/generate.py` | done (step 5) |
| Fidelity: SDMetrics + 4 business rules | `src/fidelity.py` -> `fidelity.csv` | done |
| Utility: dummy, TRTR, small real, TSTR (XGBoost) | `src/utility.py` -> `utility.csv` | done |
| Decision rules + verdict (pass / fail / pending) | `src/report.py` | done; `main()` still to do |
| `mean_ci` (t-interval over seeds) | `src/stats.py` | done |
| Demo site, steps 1-6 + verdict panel | `src/site.py`, `src/templates/site.html.j2` | done; step 7 waits for `privacy.csv` |

Try it on fake data first: `make install-gen && make e2e-fixture && make site-fixture && make serve`.

## Ali: privacy attacks, statistics, results table

**Status (Fri 4 Dec):** A2-A5 done in code with tests (`make stats`, `make privacy` with
`.venv-privacy`, `make report`, demo step 7). A6 drafted: `docs/report/ch5_results.md` (slots for
the real numbers + slides outline). Still open: A1 (real-data run: needs the CSV), filling Ch 5,
the slides, A7.

| # | Day | Task | Files | Done when |
|---|---|---|---|---|
| A1 | Fri am | Run `make e2e` on the **real** CSV (Teams folder -> `data/raw/warehouse_iot.csv`, never committed). Check CTGAN seed 0 time (plan risk: > 30 min -> 3 seeds or 150 epochs) and post the aggregate `fidelity.csv` / `utility.csv` to the Teams folder for Mahedi | `config.py` only if column names differ | Real-data CSVs in Teams; CTGAN timing noted in the PR |
| A2 | Fri | `stats.py`: per generator mean +- SD over seeds; bootstrap 95% CI of the holdout metric (1,000 resamples of real_holdout, `config.statistics`); Cliff's delta GaussianCopula vs CTGAN with CI overlap. **No Wilcoxon** (5 seeds cannot reach p < 0.05). Writes `results/stats.csv` | `src/stats.py`, `tests/test_stats.py` | `make stats` works on the fixture; tests for Cliff's delta (known values, all ties = 0) and for bootstrap determinism with seed 42 |
| A3 | Sat am | Anonymeter part of `privacy.py`: singling out, linkability (`config.privacy.linkability_aux_columns`), inference per protected column, `control = real_holdout`, `n_attacks` from config (lower it below the control size if needed). Store the risk and CI per attack, plus the **maximum** over protected columns for inference. Anonymeter has no Python 3.13 wheels: add a `WITH_PRIVACY` build arg to the Dockerfile (same pattern as `WITH_GEN`) or use a 3.12 venv with `requirements-privacy.txt` | `src/privacy.py` (new function), `Dockerfile` (privacy build arg), `tests/test_privacy.py` | Rows for every generator x seed in `privacy.csv`; fixture run passes in Docker |
| A4 | Sat | `report.py main()`: one results table (rows: 4 generators + real holdout; columns: fidelity, utility, privacy with mean +- SD and CI), the verdict per candidate, and the **sensitivity rerun**: verdict at the low and high end of every threshold range in `config.thresholds` | `src/report.py`, `tests/test_decision.py` | `make report` prints the table and verdicts and writes `results/results_table.csv` and `results/sensitivity.csv` |
| A5 | Sat pm | Demo site step 7: risk bar per generator for the 3 attacks (same `bars()` helper as step 6), and an orange cell in step 4 where a SMOTE row is almost identical to a real one | `src/site.py`, `src/templates/site.html.j2`, `tests/test_site.py` | `make site-fixture` shows step 7 with no "pending" box |
| A6 | Sun | Ch 5 results text (fidelity, utility, privacy with CIs; sensitivity analysis). 2-3 slides: utility results (TSTR vs TRTR vs small real) | report / slides | Every number matches `results_table.csv` |
| A7 | Mon | Cross-review: check Mahedi's numbers (Ch 3, 4, 8, privacy slides) against the CSVs | none | Comments on the draft |

## Mahedi: copies and DCR, figures, writing, hand-over

**Status (Fri 4 Dec):** M1 and M3 done (code + tests, `make privacy`, `make figures`). M2 drafted:
`docs/report/ch3_data_and_design.md`, `docs/report/ch4_pipeline.md`. M4 and M5 prepared:
`make prelim` prints the hand-over summary; `docs/report/ch8_conclusion.md` and
`docs/report/mahedi_slides_and_handover.md` hold the Ch 8 draft (slots for Sunday's numbers), the
slides outline and the message. Still open: sending M4 on Sat 18:00, filling M5 from `make report`,
M6 and M7.

| # | Day | Task | Files | Done when |
|---|---|---|---|---|
| M1 | Fri | `privacy.py` exact copies + DCR (recipe below). Writes `results/privacy.csv` with one row per generator x seed, plus `real_holdout` as the reference row (seed -1), the same layout as `fidelity.csv` | `src/privacy.py`, `tests/test_privacy.py` | `make privacy` works on the fixture; tests below pass |
| M2 | Fri | Ch 3 (data audit, cleaning, split, RQs, decision criteria, threat model) from `docs/research_design.md` and the audit notebook; Ch 4 draft (generators and their roles, settings, tool stack, reproducibility: Docker, tests, CI) | report | Draft in the shared Word file |
| M3 | Sat am | 3 fidelity figures for the report, real vs best candidate: one numeric column (Stock), one categorical column (Warehouse_ID), one correlation heatmap. Plotly static export with kaleido, into `results/figures/` | `src/report.py` (a `figures()` function only; Ali owns `main()`) | 3 PNGs from `make report` on the fixture |
| M4 | **Sat 18:00** | Send preliminary numbers to Hanh, Anish and Sadaf for Ch 6 and 7. If the 5-seed run isn't finished, send the seed-0 numbers marked "preliminary" | none | Message sent |
| M5 | Sun | Ch 8: answers to RQ1-RQ3, the verdict from `make report` with the rules it passed or failed, limits (one company, one table, no differential privacy). Ch 4 implementation details. 2-3 slides: privacy results and the LOBRA verdict, plus the problem / RQs / pipeline slides | report / slides | Verdict text matches `make report` |
| M6 | Sun | Merge all chapters into Word | report | One file |
| M7 | Mon | Cross-review: check Ali's numbers (Ch 5, utility slides) against the CSVs | none | Comments on the draft |

### M1 recipe: exact copies and DCR

```python
# inputs: real_train, real_holdout (src.prepare.load_split), each synthetic table
# (src.fidelity.synthetic_tables / read_synthetic), columns = config.columns.generation_columns
exact_copies = synth.merge(real_train.drop_duplicates(), how="inner").shape[0]

# DCR: scale numeric (StandardScaler) + one-hot categoricals, both FITTED ON real_train ONLY,
# then sklearn NearestNeighbors(n_neighbors=1) on real_train.
dcr_synth   = distance of each synthetic row to its nearest real_train row
dcr_holdout = distance of each real_holdout row to its nearest real_train row
row = {"generator": g, "seed": k, "exact_copies": ...,
       "dcr_p5_synthetic": np.percentile(dcr_synth, 5),
       "dcr_p5_holdout": np.percentile(dcr_holdout, 5)}
```

Tests to write: a table that contains 3 real rows gives `exact_copies == 3`; real_train scored against
itself gives a DCR of 0; the scaler and encoder are fitted on real_train only (leakage control #2).
What to expect: SMOTE should have the smallest DCR (it interpolates between real rows). If it doesn't, check the scaling.
`report.evidence_from_results` then needs the three privacy fields. Add them in the same PR so the
verdict's privacy rules stop showing "pending".

## Rules for everyone

* **Real data never enters git.** The pre-commit hook (`make hooks`) and `make guard` block it.
  Only aggregate result CSVs go to the Teams folder; nothing row-level leaves your laptop.
* One branch per task, for example `ali/stats`, `ali/anonymeter`, `mahedi/privacy-dcr`.
  Open a pull request into `main`; Gia reviews it. CI (`make test`, `make e2e-fixture`) must be green.
* Every new function gets a pytest test that runs on the 50-row fixture (`tests/fixtures/`).
* Thresholds and column lists live in `config.py` only. Don't hard-code them in scripts.
* If a rule in `docs/research_design.md` looks wrong after you see results, don't change it
  quietly. Raise it with the team; any change after `design-frozen` needs a commit that says why.

## Dependencies and order

```
A1 real-data run ──► M4 preliminary numbers (Sat 18:00)
M1 copies/DCR ──┐
A3 Anonymeter ──┴─► privacy.csv ──► A4 results table + sensitivity ──► A6 Ch 5, M5 Ch 8
A2 stats.py ────────────────────────┘                └──► A5 site step 7
M3 figures ──► M2/M5 chapters
```

If Ali is blocked on Anonymeter by Saturday noon, use the plan's fallback: lower `n_attacks`, drop
high-cardinality IDs from the attack columns, and report the wider CIs as a finding.
