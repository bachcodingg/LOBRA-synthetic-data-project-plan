# lobra-synth

Synthetic data pipeline for the LOBRA project: can a warehouse share a synthetic
version of its operational data with other LOBRA members while keeping utility
and controlling re-identification risk?

Design document: *LOBRA Technical Plan v2: Research Design and Execution* (Teams folder).
Research questions, thresholds and the threat model are fixed there and encoded in
[`config.py`](config.py).

> **Real data never goes into this repository.** It lives in the Teams folder and is
> copied locally to `data/raw/` (gitignored). CI and the demo site only use the
> 50-row fake fixture in `tests/fixtures/`. A pre-commit hook and a CI check enforce this.

## Setup

```bash
python -m pip install -r requirements.txt       # core: audit, models, tests
python -m pip install -r requirements-gen.txt   # + SDV, imbalanced-learn (generators)
python -m pip install -r requirements-privacy.txt  # + Anonymeter (Python <= 3.12 only; or use Docker)
make hooks                                      # install the data guard pre-commit hook (do this once)
```

Copy the Warehouse IoT CSV from Teams to `data/raw/warehouse_iot.csv`, or point to it with
`LOBRA_RAW_DATA=/path/to/file.csv`.

## Common commands

| Command | What it does |
|---|---|
| `make test` | pytest: config, fixture, audit rules, data guard |
| `make audit` | dataset audit on the real data (aggregates only) |
| `make audit-fixture` | the same audit on the fake fixture (what CI runs) |
| `make guard` | fail if real data or notebook outputs are tracked |
| `make e2e` | Thursday milestone on real data: prepare -> generate -> fidelity -> utility |
| `make e2e-fixture` | the same on the fake fixture (outputs in `data/fixture/`, `results/fixture/`; CI runs this) |
| `make all` | full pipeline incl. privacy, stats, report (privacy, stats, report are stubs until Fri-Sat) |
| `make figures` / `make prelim` | 3 report figures; preliminary numbers for the Sat 18:00 hand-over |
| `make site-fixture` then `make serve` | build the 8-step demo site on fake data and open http://127.0.0.1:8765 |
| `make site` | demo site from real-data results (aggregates only; example rows always fake) |
| `make docker-build` / `make docker-test` | reproducible runs in Docker |

Ch 3 audit notebook: [`notebooks/01_dataset_audit.ipynb`](notebooks/01_dataset_audit.ipynb).
Clear all outputs before committing it (the guard rejects notebooks with outputs).

## Layout

```
config.py            Pydantic settings: paths, seeds, split, column roles, thresholds
data/                gitignored; raw/ processed/ synthetic/
notebooks/           01_dataset_audit.ipynb (Ch 3)
scripts/             make_fixture.py, check_no_real_data.py, install_hooks.py
src/
  audit.py           2 Dec audit: profile, rules, correlations, baselines      [done]
  prepare.py         clean, flatten, split -> real_train / real_holdout / small [done]
  generate.py        independent, GaussianCopula, CTGAN, SMOTE x 5 seeds       [done]
  fidelity.py        SDMetrics + business rules                                [done, Mahedi reviews]
  utility.py         dummy, TRTR, small-real, TSTR (XGBoost)                    [done, Ali reviews]
  privacy.py         copies + DCR [done, M1]; Anonymeter [Sat, Ali A3]
  stats.py           bootstrap CIs, Cliff's delta                               [Fri, Ali A2]
  report.py          rules + figures done (M3); table + sensitivity [Ali A4]
  site.py            8-step demo page -> site/index.html (steps 1-6 + verdict)  [step 7: Ali A5]
tests/               pytest; fixtures/warehouse_fake.csv
Dockerfile, .github/workflows/ci.yml, Makefile
```

## Who does what

From Fri 4 Dec, Ali and Mahedi own all remaining tasks; Gia reviews and merges their PRs.
Task list, recipes and dependencies: [`docs/work_assignment.md`](docs/work_assignment.md).

## Git workflow

* `main` is always green (CI: data guard, tests, fixture audit, Docker build).
* One branch per script and owner, for example `gia/prepare`, `ali/utility`, `mahedi/fidelity`.
* Open a pull request into `main`; Gia reviews Ali's and Mahedi's PRs (plan: Schedule and ownership).
* Small commits with a prefix: `feat:`, `fix:`, `test:`, `docs:`, `chore:`, `ci:`.
* Tag each milestone of the schedule, for example `step-1-skeleton`, `step-2-e2e-thursday`.

## Progress against the plan

- [x] **Wed 2 Dec**: audit as code + notebook, private repo, Docker, CI skeleton, data guard
- [x] Thu 3 Dec am (prep): research design written up in [`docs/research_design.md`](docs/research_design.md); decision rules coded in `src/report.py`
- [ ] Thu 3 Dec am (meeting): confirm the design, close the 3 gaps, set `design_status = "frozen"`, tag `design-frozen`
- [x] Thu 3 Dec pm: `prepare.py` + independent sampling + GaussianCopula end to end; dummy/TRTR (+ TSTR, small real); fidelity rules. `make e2e-fixture` green; real-data run pending the CSV
- [x] Fri 4 Dec (pipeline): CTGAN + SMOTE, all four generators x 5 seeds (step 5, done Thu)
- [x] Fri 4 Dec (Mahedi): copies + DCR (M1); Ch 3/4 drafts (M2); also figures (M3), `make prelim` and the Ch 8 draft ahead of schedule
- [ ] Fri 4 Dec (Ali): real-data run (A1); stats.py (A2)
- [x] Demo site started early (Thu): steps 1-6 and verdict panel live on fixture; CI uploads it as an artifact
- [ ] Sat 5 Dec: Anonymeter (Ali A3); results table + sensitivity (Ali A4); site step 7 (Ali A5); 18:00 numbers to Ch 6/7 writers via `make prelim` (Mahedi M4)
- [ ] Sun 6 Dec: Ch 5 + utility slides (Ali A6); Ch 4/8 + privacy/verdict slides + Word merge (Mahedi M5, M6)
- [ ] Mon 7 Dec: cross-review of numbers against the CSVs (Ali A7, Mahedi M7)

## Open items to confirm

* SDV fixes its own random state: an unseeded synthesizer returns the same table every run.
  `generate.py` sets the seed after `fit()` (and seeds torch/numpy before CTGAN's `fit()`).
* Anonymeter pins numpy<1.27 (no Python 3.13 wheels). Run `privacy.py` in Docker or a 3.12 env.

* Route and Shelf column names in `config.py` (`Route_ID`, `Shelf_ID`) are placeholders until
  checked against the raw file header. `make audit` lists any mismatch under `unmapped_columns`.
* `config.privacy.protected_columns` and `linkability_aux_columns` are candidates until the
  Thursday meeting confirms them with Hannu.
