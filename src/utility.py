"""Utility (RQ2): dummy, TRTR, small-real and TSTR models, all tested on real_holdout.

Owner: Ali (first version written for the Thu 3 Dec end-to-end run; Ali owns review,
stats.py and the CIs). Schedule: dummy + TRTR Thu 3 Dec; TSTR + small real Fri 4 Dec
(already wired here because they use the same code path).

- One model family: XGBoost, tuned ONCE with 5-fold stratified CV on real_train only;
  the same settings are reused for every training set.
- Target: Target (binary stockout). Metric: macro F1.
- Features: config.columns.model_features (raw columns, no demand-minus-stock feature).
- Encoding happens inside a scikit-learn Pipeline, so the encoder only ever sees the
  training set of each model.
Output: <results_dir>/utility.csv (one row per training set) and xgb_params.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from config import settings
from src.fidelity import read_synthetic, synthetic_tables
from src.prepare import load_split

C = settings.columns
PARAM_GRID = {
    "model__max_depth": [3, 5],
    "model__n_estimators": [100, 300],
    "model__learning_rate": [0.05, 0.1],
}


def build_pipeline(params: dict | None = None, seed: int = 0) -> Pipeline:
    categorical = [c for c in C.model_features if c in C.categorical]
    numeric = [c for c in C.model_features if c not in C.categorical]
    encode = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", "passthrough", numeric),
        ]
    )
    model = XGBClassifier(random_state=seed, n_jobs=1, eval_metric="logloss")
    pipe = Pipeline([("encode", encode), ("model", model)])
    if params:
        pipe.set_params(**params)
    return pipe


def tune(real_train: pd.DataFrame, seed: int | None = None) -> dict:
    """Pick hyperparameters by 5-fold CV on real_train. Never sees real_holdout."""
    seed = settings.split.seed if seed is None else seed
    n_minority = int(real_train[C.target].value_counts().min())
    cv = StratifiedKFold(n_splits=min(5, n_minority), shuffle=True, random_state=seed)
    search = GridSearchCV(build_pipeline(seed=seed), PARAM_GRID, cv=cv, scoring="f1_macro")
    search.fit(real_train[C.model_features], real_train[C.target])
    return search.best_params_


def fit_predict(model, train: pd.DataFrame, holdout: pd.DataFrame):
    """Predictions on real_holdout; None if the training set lacks a class."""
    if train[C.target].nunique() < 2:
        return None
    model.fit(train[C.model_features], train[C.target])
    return model.predict(holdout[C.model_features])


def fit_and_score(model, train: pd.DataFrame, holdout: pd.DataFrame,
                  predictions: dict | None = None, key: str | None = None) -> float:
    """Macro F1 on real_holdout; NaN if the training set lacks a class. If a dict is
    given, the predictions are stored under `key` for the bootstrap CIs in stats.py."""
    pred = fit_predict(model, train, holdout)
    if predictions is not None and key is not None:
        predictions[key] = pred
    if pred is None:
        return float("nan")
    return float(f1_score(holdout[C.target], pred, average="macro"))


def model_key(train_set: str, seed: int) -> str:
    return train_set if seed < 0 else f"{train_set}_seed{seed}"


def evaluate(
    real_train: pd.DataFrame,
    real_holdout: pd.DataFrame,
    real_small: pd.DataFrame,
    tables: list[tuple[str, int, Path]],
    params: dict,
    predictions: dict | None = None,
) -> pd.DataFrame:
    seed = settings.split.seed
    keep = {"predictions": predictions}
    rows = [
        {"role": "floor", "train_set": "dummy", "seed": -1, "n_train": len(real_train),
         "macro_f1": fit_and_score(DummyClassifier(strategy="most_frequent"),
                                   real_train, real_holdout, key="dummy", **keep)},
        {"role": "ceiling", "train_set": "TRTR", "seed": -1, "n_train": len(real_train),
         "macro_f1": fit_and_score(build_pipeline(params, seed), real_train, real_holdout,
                                   key="TRTR", **keep)},
        {"role": "practical", "train_set": "small_real", "seed": -1, "n_train": len(real_small),
         "macro_f1": fit_and_score(build_pipeline(params, seed), real_small, real_holdout,
                                   key="small_real", **keep)},
    ]
    for generator, gen_seed, path in tables:
        synth = read_synthetic(path)
        rows.append({
            "role": "TSTR", "train_set": generator, "seed": gen_seed, "n_train": len(synth),
            "macro_f1": fit_and_score(build_pipeline(params, seed), synth, real_holdout,
                                      key=model_key(generator, gen_seed), **keep),
        })
    return pd.DataFrame(rows)


def predictions_path() -> Path:
    # Row-level (true label per real holdout row), so it lives next to the data, not in
    # results/: only aggregates may leave a laptop.
    return settings.paths.processed_dir / "holdout_predictions.csv"


def save_predictions(real_holdout: pd.DataFrame, predictions: dict) -> Path:
    cols = {"y_true": real_holdout[C.target].to_numpy()}
    cols |= {k: v for k, v in predictions.items() if v is not None}
    path = predictions_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cols).to_csv(path, index=False)
    return path


def main() -> None:
    real_train, real_holdout = load_split("real_train"), load_split("real_holdout")
    params = tune(real_train)
    predictions: dict = {}
    results = evaluate(real_train, real_holdout, load_split("real_small"),
                       synthetic_tables(), params, predictions)
    save_predictions(real_holdout, predictions)

    out_dir = settings.paths.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "xgb_params.json").write_text(json.dumps(params, indent=2))
    results.to_csv(out_dir / "utility.csv", index=False)

    summary = results.groupby(["role", "train_set"], sort=False)["macro_f1"].agg(["mean", "std"])
    print(f"XGBoost params (5-fold CV on real_train): {params}\n")
    print(summary.round(3).to_string())
    trtr = results.loc[results.train_set == "TRTR", "macro_f1"].iloc[0]
    dummy = results.loc[results.train_set == "dummy", "macro_f1"].iloc[0]
    print(f"\ngo/no-go: TRTR {trtr:.3f} vs dummy {dummy:.3f} -> "
          f"{'GO' if trtr > dummy + 0.1 else 'CHECK TARGET'}")
    print(f"wrote {out_dir / 'utility.csv'}")


if __name__ == "__main__":
    main()
