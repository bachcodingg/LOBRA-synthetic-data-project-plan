# make all = prepare -> generate -> evaluate -> report   (Technical Plan v2)
PY ?= python
# The privacy step runs in its own environment (Anonymeter needs numpy<1.27). If
# .venv-privacy exists it is used automatically; otherwise privacy runs without attacks.
PRIVACY_BASE ?= python3.12
PRIVACY_PY ?= $(firstword $(wildcard .venv-privacy/Scripts/python.exe .venv-privacy/bin/python) $(PY))

.PHONY: help install install-gen hooks fixture audit audit-fixture test guard \
        prepare generate evaluate report site all docker-build docker-test clean

help:            ## list targets
	@grep -E '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

install:         ## core deps (audit, models, tests)
	$(PY) -m pip install -r requirements.txt

install-gen:     ## + SDV, imbalanced-learn (generators)
	$(PY) -m pip install -r requirements-gen.txt

venv-privacy:    ## separate env for Anonymeter: make venv-privacy PRIVACY_BASE="py -3.11"
	$(PRIVACY_BASE) -m venv .venv-privacy
	P=.venv-privacy/bin/python; [ -x .venv-privacy/Scripts/python.exe ] && P=.venv-privacy/Scripts/python.exe; 	  $$P -m pip install -r requirements-privacy.txt

hooks:           ## install the git pre-commit data guard
	$(PY) scripts/install_hooks.py

fixture:         ## regenerate the 50-row fake fixture
	$(PY) scripts/make_fixture.py

audit:           ## dataset audit on the real data in data/raw/
	$(PY) -m src.audit

audit-fixture:   ## dataset audit on the fake fixture
	$(PY) -m src.audit --fixture

test:            ## pytest (leakage, rule and config tests)
	$(PY) -m pytest

guard:           ## fail if real data or notebook outputs are tracked
	$(PY) scripts/check_no_real_data.py --all

prepare:         ## clean + split -> real_train / real_holdout / real_small
	$(PY) -m src.prepare

generate:        ## generators x 5 seeds (needs prepare)
	$(PY) -m src.generate

fidelity:        ## SDMetrics + business rules (needs generate)
	$(PY) -m src.fidelity

utility:         ## dummy, TRTR, small-real, TSTR (needs generate)
	$(PY) -m src.utility

privacy:         ## copies, DCR, Anonymeter (needs generate; attacks need venv-privacy)
	$(PRIVACY_PY) -m src.privacy

stats:           ## bootstrap CIs, Cliff's delta
	$(PY) -m src.stats

evaluate: fidelity utility privacy stats  ## all evaluation steps

report:          ## results table, verdict per candidate, sensitivity rerun
	$(PY) -m src.report

figures:         ## 3 fidelity figures for the report -> results/figures/ (needs fidelity)
	$(PY) -m src.report --figures

writeup:         ## Ch 5 + Ch 8 from the results, chapters as .docx, slides as .pptx -> results/report/
	$(PY) -m src.writeup

prelim:          ## preliminary numbers for the Ch 6/7 writers (Sat 18:00 hand-over)
	$(PY) scripts/preliminary_numbers.py

e2e:             ## prepare -> generate -> fidelity -> utility -> privacy (copies, DCR)
	$(MAKE) prepare
	$(MAKE) generate
	$(MAKE) fidelity
	$(MAKE) utility
	$(MAKE) privacy

e2e-fixture:     ## the same on the fake fixture (what CI runs)
	$(MAKE) e2e LOBRA_FIXTURE=1

site:            ## demo website -> site/index.html (results from results/)
	$(PY) -m src.site

site-fixture:    ## demo website from the fake-fixture pipeline
	$(MAKE) e2e-fixture
	$(MAKE) site LOBRA_FIXTURE=1

serve:           ## open the demo site at http://127.0.0.1:8765
	$(PY) -m http.server 8765 --bind 127.0.0.1 --directory site

all:             ## full pipeline: data -> results table, verdict, figures, demo page
	$(MAKE) prepare
	$(MAKE) generate
	$(MAKE) evaluate
	$(MAKE) report
	$(MAKE) figures
	$(MAKE) writeup
	$(MAKE) site

all-fixture:     ## the full pipeline on the fake fixture
	$(MAKE) all LOBRA_FIXTURE=1

docker-build:    ## build the reproducible image
	docker build -t lobra-synth .

docker-test:     ## run tests + fixture e2e inside the image
	docker run --rm lobra-synth make test e2e-fixture

clean:           ## remove generated outputs (keeps data/raw)
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['data/processed','data/synthetic','data/fixture','results','site']]"
