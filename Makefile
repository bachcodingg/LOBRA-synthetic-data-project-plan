# make all = prepare -> generate -> evaluate -> report   (Technical Plan v2)
PY ?= python

.PHONY: help install install-gen hooks fixture audit audit-fixture test guard \
        prepare generate evaluate report site all docker-build docker-test clean

help:            ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

install:         ## core deps (audit, models, tests)
	$(PY) -m pip install -r requirements.txt

install-gen:     ## + SDV, Anonymeter, imbalanced-learn
	$(PY) -m pip install -r requirements-gen.txt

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

generate: prepare  ## 4 generators x 5 seeds
	$(PY) -m src.generate

evaluate: generate ## fidelity, utility, privacy, stats
	$(PY) -m src.fidelity
	$(PY) -m src.utility
	$(PY) -m src.privacy
	$(PY) -m src.stats

report: evaluate ## results table, figures, chapter 8 verdict
	$(PY) -m src.report

site:            ## demo website -> site/index.html
	$(PY) -m src.site

all: report      ## full pipeline

docker-build:    ## build the reproducible image
	docker build -t lobra-synth .

docker-test:     ## run tests + fixture audit inside the image
	docker run --rm lobra-synth make test audit-fixture

clean:           ## remove generated outputs (keeps data/raw)
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['data/processed','data/synthetic','results','site']]"
