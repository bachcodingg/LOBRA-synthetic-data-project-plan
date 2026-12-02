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
python -m pip install -r requirements-gen.txt   # + SDV, Anonymeter, imbalanced-learn (from Thu 3 Dec)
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
| `make all` | prepare -> generate -> evaluate -> report (stubs until Thu-Sat) |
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
  prepare.py         clean, flatten, split -> real_train / real_holdout / small [Thu, Gia]
  generate.py        4 generators x 5 seeds (independent sampler done)          [Thu-Fri, Gia]
  fidelity.py        SDMetrics + business rules                                [Thu, Mahedi]
  utility.py         dummy, TRTR, small-real, TSTR (XGBoost)                    [Thu-Fri, Ali]
  privacy.py         copies, DCR, Anonymeter                                    [Fri-Sat]
  stats.py           bootstrap CIs, Cliff's delta                               [Fri-Sat, Ali]
  report.py          results table, figures, Ch 8 verdict                       [Sat, Gia]
  site.py            8-step demo page -> site/index.html                        [Sat-Sun, Gia]
tests/               pytest; fixtures/warehouse_fake.csv
Dockerfile, .github/workflows/ci.yml, Makefile
```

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
- [ ] Thu 3 Dec pm: `prepare.py` + independent sampling + GaussianCopula end to end; dummy/TRTR; fidelity rules
- [ ] Fri 4 Dec: CTGAN + SMOTE, 5-seed loop; TSTR + small real; copies + DCR
- [ ] Sat 5 Dec: Anonymeter; report table and figures; bootstrap + sensitivity; demo site steps 1-4
- [ ] Sun 6 Dec: Ch 4/5/8 text from `report.py`; demo site steps 5-8

## Open items to confirm

* Route and Shelf column names in `config.py` (`Route_ID`, `Shelf_ID`) are placeholders until
  checked against the raw file header. `make audit` lists any mismatch under `unmapped_columns`.
* `config.privacy.protected_columns` and `linkability_aux_columns` are candidates until the
  Thursday meeting confirms them with Hannu.
