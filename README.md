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
make hooks                                      # install the data guard pre-commit hook (do this once)
make venv-privacy PRIVACY_BASE="py -3.11"       # separate env for Anonymeter (Linux/macOS: python3.12)
```

Anonymeter needs numpy < 1.27, which clashes with SDV on new Python versions, so the privacy step
has its own environment in `.venv-privacy/`. `make privacy` uses it automatically when it exists;
without it, privacy runs copies + distance only and the three attack rules stay "pending".

Copy the Warehouse IoT CSV from Teams to `data/raw/warehouse_iot_dataset.csv`, or point to it with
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
| `make all` | the whole experiment on real data: prepare, generate, evaluate (fidelity, utility, privacy, stats), report, figures, demo page |
| `make all-fixture` | the same on the fake fixture |
| `make stats` / `make report` | CIs + Cliff's delta / results table, verdict per candidate, sensitivity rerun |
| `make writeup` | Ch 5 + Ch 8 from the results, chapters as .docx, slides as .pptx (`results/report/`) |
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
scripts/             make_fixture.py, check_no_real_data.py, install_hooks.py, preliminary_numbers.py
src/
  audit.py           2 Dec audit: profile, rules, correlations, baselines      [done]
  prepare.py         clean, flatten, split -> real_train / real_holdout / small [done]
  generate.py        independent, GaussianCopula, CTGAN, SMOTE x 5 seeds       [done]
  fidelity.py        SDMetrics + business rules                                [done, Mahedi reviews]
  utility.py         dummy, TRTR, small-real, TSTR (XGBoost)                    [done, Ali reviews]
  privacy.py         exact copies, DCR, Anonymeter attacks                     [done]
  stats.py           seed CIs, holdout bootstrap, Cliff's delta                [done]
  report.py          decision rules, results table, verdict, sensitivity, figures [done]
  site.py            8-step demo page -> site/index.html                        [done]
docs/report/         Ch 3, 4 (hand-written), report pack guide, hand-over
src/writeup.py       Ch 5 + Ch 8 (templates in src/templates/), Word file, slides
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
- [x] Design frozen (4 Dec, tag `design-frozen`) before any generator ran on the real data
- [x] Thu 3 Dec pm: `prepare.py` + independent sampling + GaussianCopula end to end; dummy/TRTR (+ TSTR, small real); fidelity rules. `make e2e-fixture` green; real-data run pending the CSV
- [x] Fri 4 Dec (pipeline): CTGAN + SMOTE, all four generators x 5 seeds (step 5, done Thu)
- [x] Fri 4 Dec (Mahedi): copies + DCR (M1); Ch 3/4 drafts (M2); also figures (M3), `make prelim` and the Ch 8 draft ahead of schedule
- [x] Fri 4 Dec (code): stats.py (A2), Anonymeter (A3), results table + sensitivity (A4), demo step 7 (A5), Ch 5 draft (A6); `make all-fixture` green
- [x] Real-data run (4 Dec): `make all` on `data/raw/warehouse_iot_dataset.csv`; CTGAN 45-140 s per seed, so all 5 seeds at 300 epochs
- [x] Demo page finished on the real results: steps 5-8 filled, plain-language privacy and verdict sentences
- [x] Demo site started early (Thu): steps 1-6 and verdict panel live on fixture; CI uploads it as an artifact
- [x] Sat 5 Dec 18:00: preliminary numbers to the Ch 6/7 writers via `make prelim` (Mahedi M4)
- [x] Report pack: Ch 5 and Ch 8 generated from the results, chapters as Word, 10 slides (`make writeup`); decision-rule gaps closed
- [x] Sun 6 Dec: run on the real data, read the generated chapters, paste them into the shared Word file
- [x] Mon 7 Dec: cross-review of numbers against the CSVs (Ali A7, Mahedi M7)

## Open items to confirm

* SDV fixes its own random state: an unseeded synthesizer returns the same table every run.
  `generate.py` sets the seed after `fit()` (and seeds torch/numpy before CTGAN's `fit()`).
* Anonymeter pins numpy<1.27: it runs in `.venv-privacy` (local) and its own CI job.
* Anonymeter's random baseline for linkability is unseeded inside the library; the reported
  risks are seeded and reproducible.

* Column names were checked against the real file on 4 Dec (`Picking_Route_ID`, `Shelf_ID`).
* `design_status` is still "proposed": the team must confirm the three rule gaps in
  `docs/research_design.md`, set it to "frozen" and tag `design-frozen` before the real run.

## Finishing on the real data

Everything below needs a person: the real CSV never leaves the Teams folder, and decisions and
messages belong to the team.

1. Gia: confirm the design (three gaps), set `design_status = "frozen"` in `config.py`, tag
   `design-frozen`.
2. Ali: copy the CSV to `data/raw/warehouse_iot_dataset.csv`, run `make audit` (check `unmapped_columns`),
   then `make all`. CTGAN takes the longest; if seed 0 takes over 30 minutes, set
   `ctgan_epochs = 150` or 3 seeds in `config.py` and say so in Ch 4.
3. Mahedi: `make prelim`, then send the output to Hanh, Anish and Sadaf (Sat 18:00); text in
   `docs/report/mahedi_slides_and_handover.md`.
4. Ali and Mahedi: `make all` already wrote `results/report/` (Ch 5 and Ch 8 with the real
   numbers, `LOBRA_report_chapters.docx` with Ch 3, 4, 5, 8, and `LOBRA_slides.pptx`). Read them,
   add your own interpretation where you want, and paste the chapters into the shared Word file.
5. Monday: cross-check each other's numbers against the CSVs.
