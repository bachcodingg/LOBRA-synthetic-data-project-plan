"""Leakage control: real data and notebook outputs can't be committed."""

import json

from scripts.check_no_real_data import MAX_FIXTURE_ROWS, find_problems

CLEAN_NB = json.dumps({"cells": [{"cell_type": "code", "outputs": [], "execution_count": None}]})
DIRTY_NB = json.dumps({"cells": [{"cell_type": "code", "outputs": [{"text": "row"}],
                                  "execution_count": 3}]})


def check(files: dict[str, str]) -> list[str]:
    return find_problems(files, files.__getitem__)


def test_clean_repo_passes():
    assert check({"src/audit.py": "", "tests/fixtures/warehouse_fake.csv": "a\n1\n",
                  "notebooks/01.ipynb": CLEAN_NB}) == []


def test_anything_under_data_is_blocked():
    assert check({"data/raw/warehouse_iot.csv": ""})
    assert check({"data/notes.txt": ""})


def test_data_file_outside_fixtures_is_blocked():
    assert check({"results/utility.csv": ""})
    assert check({"warehouse.xlsx": ""})


def test_large_fixture_is_blocked():
    big = "a\n" + "1\n" * (MAX_FIXTURE_ROWS + 1)
    assert check({"tests/fixtures/real_dump.csv": big})


def test_notebook_with_outputs_is_blocked():
    assert check({"notebooks/01.ipynb": DIRTY_NB})
