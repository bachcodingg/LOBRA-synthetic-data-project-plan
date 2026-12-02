"""Leakage controls #2 (encoders fit on training only) and #4 (tuning never sees holdout)."""

import inspect

import pandas as pd
import pytest

from config import settings
from src import utility
from src.prepare import clean, split

C = settings.columns


@pytest.fixture(scope="module")
def parts():
    return split(clean(pd.read_csv(settings.paths.fixture)))


def test_encoder_learns_categories_from_training_set_only(parts):
    pipe = utility.build_pipeline()
    pipe.fit(parts.real_train[C.model_features], parts.real_train[C.target])
    enc = pipe.named_steps["encode"].named_transformers_["cat"]
    for col, cats in zip(enc.feature_names_in_, enc.categories_):
        assert set(cats) == set(parts.real_train[col])


def test_unseen_holdout_category_does_not_crash(parts):
    hold = parts.real_holdout.copy()
    hold["Product_ID"] = "P_NEW"
    pipe = utility.build_pipeline()
    assert 0 <= utility.fit_and_score(pipe, parts.real_train, hold) <= 1


def test_tune_only_receives_training_data():
    assert list(inspect.signature(utility.tune).parameters) == ["real_train", "seed"]


def test_model_features_exclude_target():
    assert C.target not in C.model_features


def test_single_class_training_set_gives_nan(parts):
    one_class = parts.real_train[parts.real_train[C.target] == 0]
    score = utility.fit_and_score(utility.build_pipeline(), one_class, parts.real_holdout)
    assert pd.isna(score)


def test_evaluate_returns_floor_ceiling_practical(parts):
    params = {"model__n_estimators": 50}
    res = utility.evaluate(parts.real_train, parts.real_holdout, parts.real_small, [], params)
    assert res["train_set"].tolist() == ["dummy", "TRTR", "small_real"]
    trtr, dummy = res.set_index("train_set").loc[["TRTR", "dummy"], "macro_f1"]
    assert trtr > dummy
