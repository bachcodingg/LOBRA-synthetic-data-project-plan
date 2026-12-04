"""Privacy A3: Anonymeter attacks. Runs where Anonymeter is installed (the CI privacy job,
`make venv-privacy`); elsewhere only the column-set rule is checked."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from config import settings
from src.prepare import clean, split
from src.privacy import ATTACKS, linkability_columns

C = settings.columns
needs_anonymeter = pytest.mark.skipif(importlib.util.find_spec("anonymeter") is None,
                                      reason="Anonymeter runs in its own environment")


def test_linkability_sets_are_disjoint_and_hide_protected_columns():
    known, other = linkability_columns()
    assert known == settings.privacy.linkability_aux_columns
    assert not set(known) & set(other)
    assert not (set(known) | set(other)) & set(settings.privacy.protected_columns)


@pytest.fixture(scope="module")
def splits():
    return split(clean(pd.read_csv(settings.paths.fixture)))


@needs_anonymeter
def test_attacks_return_risk_and_ci_for_every_attack(splits):
    from src.generate import independent_sample
    from src.privacy import anonymeter_attacks

    synth = independent_sample(splits.real_train, 0)
    out = anonymeter_attacks(synth, splits.real_train, splits.real_holdout, seed=1)
    assert out["n_attacks"] == len(splits.real_holdout)  # capped at the control size
    for attack in ATTACKS:
        low, risk, high = (out[f"{attack}_risk_ci_low"], out[f"{attack}_risk"],
                           out[f"{attack}_risk_ci_high"])
        assert 0 <= low <= risk <= high <= 1
    assert out["inference_worst_column"] in settings.privacy.protected_columns
    worst = out["inference_worst_column"]
    assert out["inference_risk_ci_high"] == out[f"inference_{worst}_risk_ci_high"]


@needs_anonymeter
def test_attacks_are_reproducible_with_a_seed(splits):
    from src.generate import independent_sample
    from src.privacy import anonymeter_attacks

    synth = independent_sample(splits.real_train, 0)
    a = anonymeter_attacks(synth, splits.real_train, splits.real_holdout, seed=3)
    b = anonymeter_attacks(synth, splits.real_train, splits.real_holdout, seed=3)
    assert {k: v for k, v in a.items() if "linkability" not in k} == \
           {k: v for k, v in b.items() if "linkability" not in k}
    assert np.isclose(a["linkability_risk"], b["linkability_risk"])


@needs_anonymeter
def test_copying_the_training_data_is_riskier_than_independent_sampling(splits):
    from src.generate import independent_sample
    from src.privacy import anonymeter_attacks

    train, holdout = splits.real_train, splits.real_holdout
    leaky = anonymeter_attacks(train.copy(), train, holdout, seed=0)
    safe = anonymeter_attacks(independent_sample(train, 0), train, holdout, seed=0)
    assert leaky["inference_risk"] >= safe["inference_risk"]
