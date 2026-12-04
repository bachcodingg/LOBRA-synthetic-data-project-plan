"""Demo website: one static page, site/index.html, that walks a non-technical reader
through the project in 8 steps.

Owner: Gia. Schedule: started early on Thu 3 Dec with what exists (steps 1-6);
steps 7-8 fill in automatically once privacy.py and stats.py write results.

Data rule (Technical Plan v2, "Demo website"):
  * Example rows come ONLY from the 50-row fake fixture; synthetic examples are
    generated from that fixture here. This module never reads config.paths.raw_data.
  * Real-data results appear only as aggregates (scores, rates, counts).
  * Histograms of real columns only with approval (config.site.show_real_histograms);
    in fixture mode the "real" data is the fixture, so they are shown.

Plotly.js is embedded, so the page opens offline from a laptop or USB stick.

    python -m src.site                    # results from results/
    LOBRA_FIXTURE=1 python -m src.site    # results from results/fixture/
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from config import FIXTURE_MODE, ROOT, settings
from src.generate import GENERATORS, REQUIRES
from src.prepare import clean, split
from src.report import RULE_LABELS, evaluate_rules, evidence_from_results, verdict

C = settings.columns
TEMPLATES = Path(__file__).parent / "templates"

# Generators shown on the page, in plan order. Colour slots follow the entity, never rank.
GENERATOR_INFO = {
    "independent": {"label": "Independent sampling", "role": "Weak baseline", "slot": 4,
                    "day": "Thu"},
    "gaussian_copula": {"label": "GaussianCopula", "role": "Candidate 1", "slot": 1,
                        "day": "Thu"},
    "ctgan": {"label": "CTGAN", "role": "Candidate 2", "slot": 2, "day": "Fri 4 Dec"},
    "smote": {"label": "SMOTE", "role": "Leaky reference", "slot": 3, "day": "Fri 4 Dec"},
}
CANDIDATES = ("gaussian_copula", "ctgan")
EXAMPLE_COLUMNS = [C.categorical[0], "Product_ID", "hour", C.stock, C.demand, C.target]
COLUMN_LABELS = {
    "Warehouse_ID": "Warehouse", "Product_ID": "Product", "hour": "Hour",
    C.stock: "Stock", C.demand: "Demand", C.target: "Stockout",
}


# --------------------------------------------------------------------------- helpers
def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _read_csv(name: str) -> pd.DataFrame | None:
    path = settings.paths.results_dir / name
    return pd.read_csv(path) if path.exists() else None


def _rows(df: pd.DataFrame, n: int, near: np.ndarray | None = None) -> list[dict]:
    """Example rows for a table, flagging cells that break the stockout rule and rows
    that sit almost on top of a real training row (`near`, one flag per row)."""
    out = []
    for i, (_, r) in enumerate(df.head(n).iterrows()):
        broken = int(r[C.target]) != int(r[C.demand] > r[C.stock])
        out.append({
            "cells": [{"value": r[c], "broken": broken and c == C.target} for c in EXAMPLE_COLUMNS],
            "broken": broken,
            "near": bool(near[i]) if near is not None else False,
        })
    return out


def _rule_rate(df: pd.DataFrame) -> float:
    return float(((df[C.demand] > df[C.stock]).astype(int) == df[C.target]).mean())


# --------------------------------------------------------------------------- steps
def fixture_examples() -> dict:
    """Steps 1, 2 and 4: everything row-level comes from the fake fixture."""
    raw = pd.read_csv(settings.paths.fixture)
    record = raw.iloc[0]
    secret = {"Agent_ID": "worker", "Product_ID": "product", C.stock: "stock level",
              C.demand: "demand"}
    step1 = [{"name": col, "value": record[col], "secret": secret.get(col)}
             for col in ["Timestamp", "Warehouse_ID", "Agent_ID", "Product_ID", C.stock,
                         C.demand, C.target]]

    parts = split(clean(raw))
    train = parts.real_train
    # "Almost a copy": closer to a real training row than 95% of unseen real rows are.
    from src.privacy import DistanceToTrain

    distance = DistanceToTrain(train)
    near_cut = float(np.percentile(distance(parts.real_holdout), 5))
    tables = [{"key": "real", "label": "Real (training rows)", "slot": 0, "available": True,
               "rows": _rows(train, 6), "rule_rate": _rule_rate(train), "n": len(train)}]
    for key, info in GENERATOR_INFO.items():
        available = key in GENERATORS and (
            key not in REQUIRES or importlib.util.find_spec(REQUIRES[key]) is not None
        )
        entry = {"key": key, **info, "available": available}
        if available:
            # Examples are from the 50-row fixture, so CTGAN always uses the short run.
            extra = {"epochs": settings.generation.ctgan_epochs_fixture} if key == "ctgan" else {}
            synth = GENERATORS[key](train, 0, **extra)
            near = distance(synth.head(6)) < near_cut
            entry |= {"rows": _rows(synth, 6, near), "rule_rate": _rule_rate(synth),
                      "n": len(synth), "near_count": int(near.sum())}
        tables.append(entry)

    return {
        "record": step1,
        "sample": _rows(clean(raw), 5),
        "tables": tables,
    }


def split_counts() -> dict:
    """Step 3: row counts only (aggregates), from the prepared split if it exists."""
    d = settings.paths.processed_dir
    if (d / "real_train.csv").exists() and (d / "real_holdout.csv").exists():
        n_train = sum(1 for _ in open(d / "real_train.csv")) - 1
        n_hold = sum(1 for _ in open(d / "real_holdout.csv")) - 1
    else:
        n = len(pd.read_csv(settings.paths.fixture))
        n_hold = round(n * settings.split.holdout_frac)
        n_train = n - n_hold
    return {"train": n_train, "holdout": n_hold,
            "train_pct": round(100 * n_train / (n_train + n_hold))}


def fidelity_view(fid: pd.DataFrame | None) -> dict | None:
    if fid is None:
        return None
    order = ["real_holdout"] + [g for g in GENERATOR_INFO if g in set(fid["generator"])]
    agg = fid.groupby("generator").agg(
        quality=("quality_score", "mean"), quality_sd=("quality_score", "std"),
        rule=("stockout_rule_consistency", "mean"), rule_sd=("stockout_rule_consistency", "std"),
    ).reindex(order).fillna({"quality_sd": 0, "rule_sd": 0})
    bars = [{
        "key": g,
        "label": "Unseen real rows" if g == "real_holdout" else GENERATOR_INFO[g]["label"],
        "slot": 0 if g == "real_holdout" else GENERATOR_INFO[g]["slot"],
        "quality": round(float(r.quality), 3), "quality_sd": round(float(r.quality_sd), 3),
        "rule": round(float(r.rule), 3), "rule_sd": round(float(r.rule_sd), 3),
    } for g, r in agg.iterrows()]
    gens = [b for b in bars if b["key"] in CANDIDATES]
    best = max(gens, key=lambda b: b["quality"]) if gens else None
    lower = next((b for b in bars if b["key"] == "independent"), None)
    return {
        "bars": bars, "best": best, "lower": lower,
        "quality_threshold": settings.thresholds.quality_score.value,
        "rule_threshold": settings.thresholds.stockout_rule_consistency.value,
    }


def histogram_view(best_key: str | None) -> dict | None:
    """Binned stock-level counts, real vs best generator. Only counts reach the page."""
    if best_key is None or not (FIXTURE_MODE or settings.site.show_real_histograms):
        return None
    real_path = settings.paths.processed_dir / "real_train.csv"
    synth_path = settings.paths.synthetic_dir / best_key / "seed0.csv"
    if not (real_path.exists() and synth_path.exists()):
        return None
    real = pd.read_csv(real_path)[C.stock]
    synth = pd.read_csv(synth_path)[C.stock]
    edges = np.histogram_bin_edges(pd.concat([real, synth]), bins=10)
    centers = ((edges[:-1] + edges[1:]) / 2).round(0).tolist()
    return {
        "column": "Stock level",
        "centers": centers,
        "real": np.histogram(real, edges)[0].tolist(),
        "synth": np.histogram(synth, edges)[0].tolist(),
        "synth_label": GENERATOR_INFO[best_key]["label"],
        "synth_slot": GENERATOR_INFO[best_key]["slot"],
    }


def utility_view(utl: pd.DataFrame | None) -> dict | None:
    if utl is None:
        return None
    labels = {"dummy": "Guessing (dummy)", "small_real": "Small real sample",
              "TRTR": "Full real data"}
    bars = []
    for key in ["dummy", "small_real"]:
        row = utl[utl["train_set"] == key]
        if len(row):
            bars.append({"label": labels[key], "slot": 0, "value": float(row["macro_f1"].iloc[0]),
                         "sd": 0.0, "kind": "reference"})
    for key, info in GENERATOR_INFO.items():
        rows = utl[(utl["role"] == "TSTR") & (utl["train_set"] == key)]["macro_f1"]
        if len(rows):
            bars.append({"label": info["label"], "slot": info["slot"],
                         "value": float(rows.mean()), "sd": float(rows.std(ddof=1) or 0),
                         "kind": "synthetic"})
    trtr = utl[utl["train_set"] == "TRTR"]["macro_f1"]
    trtr_value = float(trtr.iloc[0]) if len(trtr) else None
    if trtr_value is not None:
        bars.append({"label": labels["TRTR"], "slot": 0, "value": trtr_value, "sd": 0.0,
                     "kind": "reference"})
    for b in bars:
        b["value"], b["sd"] = round(b["value"], 3), round(b["sd"], 3)
    cands = [b for b in bars if b["kind"] == "synthetic"
             and b["label"] in {GENERATOR_INFO[c]["label"] for c in CANDIDATES}]
    best = max(cands, key=lambda b: b["value"]) if cands else None
    ratio = round(100 * best["value"] / trtr_value) if best and trtr_value else None
    return {"bars": bars, "best": best, "ratio_pct": ratio}


def privacy_view(prv: pd.DataFrame | None) -> dict | None:
    """Step 7: Anonymeter risk per generator and attack (mean over seeds of the risk and
    its CI), plus exact copies and the distance check. Aggregates only."""
    if prv is None:
        return None
    th = settings.thresholds.anonymeter_max_risk.value
    attacks = []
    for attack, label in [("singling_out", "Singling out"), ("linkability", "Linkability"),
                          ("inference", "Inference")]:
        if f"{attack}_risk_ci_high" not in prv.columns:
            continue
        bars = []
        for key, info in GENERATOR_INFO.items():
            rows = prv[(prv["generator"] == key) & (prv["seed"] >= 0)]
            if rows.empty:
                continue
            risk = float(rows[f"{attack}_risk"].mean())
            bars.append({"key": key, "label": info["label"], "slot": info["slot"],
                         "risk": round(risk, 3),
                         "low": round(float(rows[f"{attack}_risk_ci_low"].mean()), 3),
                         "high": round(float(rows[f"{attack}_risk_ci_high"].mean()), 3)})
        attacks.append({"key": attack, "label": label, "bars": bars})
    basic = []
    holdout_p5 = float(prv["dcr_p5_holdout"].iloc[0])
    for key, info in GENERATOR_INFO.items():
        rows = prv[(prv["generator"] == key) & (prv["seed"] >= 0)]
        if rows.empty:
            continue
        dcr = float(rows["dcr_p5_synthetic"].mean())
        copies = int(rows["exact_copies"].max())
        basic.append({"label": info["label"], "copies": copies, "dcr": round(dcr, 2),
                      "copies_ok": copies <= settings.thresholds.max_exact_copies,
                      "dcr_ok": dcr >= holdout_p5})
    return {"attacks": attacks, "threshold": th, "basic": basic,
            "holdout_dcr": round(holdout_p5, 2), "headline": privacy_headline(attacks, th)}


ATTACK_PLAIN = {"singling_out": "single out a real record",
                "linkability": "link a known order to its record",
                "inference": "guess a hidden value"}


def privacy_headline(attacks: list[dict], threshold: float) -> str | None:
    """One plain sentence on the candidates' attack results (aggregates only)."""
    parts, above = [], []
    for a in attacks:
        cands = [b for b in a["bars"] if b["key"] in CANDIDATES]
        if not cands:
            continue
        worst = max(cands, key=lambda b: b["high"])
        parts.append((a["key"], worst))
        if worst["high"] > threshold:
            above.append(ATTACK_PLAIN[a["key"]])
    if not parts:
        return None
    if not above:
        return (f"Both candidates keep every attack below the {threshold} pass mark: an attacker "
                f"cannot reliably single out, link or guess real records.")
    worst_key, worst = max(parts, key=lambda kv: kv[1]["high"])
    count = {1: "One attack goes", 2: "Two attacks go", 3: "All three attacks go"}[len(above)]
    return (f"{count} above the {threshold} risk pass mark: an attacker could "
            f"{' or '.join(above)}. The highest is {worst['label']}'s "
            f"{worst_key.replace('_', '-')} risk, up to {worst['high']:.2f}.")


def verdict_view(fid: pd.DataFrame | None, utl: pd.DataFrame | None,
                 prv: pd.DataFrame | None = None) -> list[dict]:
    out = []
    present = set(fid["generator"]) if fid is not None else set()
    for key in CANDIDATES:
        if key not in present:
            continue
        ev = evidence_from_results(key, fid, utl, privacy=prv)
        rules = evaluate_rules(ev)
        outcome, failed = verdict(ev)
        out.append({
            "summary": (f"Passes all {len(rules)} rules." if not failed else
                        f"Passes {len(rules) - len(failed)} of {len(rules)} rules. "
                        f"{'The rule not met' if len(failed) == 1 else 'Rules not met'}: "
                        + "; ".join(RULE_LABELS[k].lower() for k in failed) + "."),
            "label": GENERATOR_INFO[key]["label"],
            "outcome": outcome.value,
            "outcome_kind": {"Share openly": "good", "Share under agreement": "warning",
                             "Do not share": "critical"}.get(outcome.value, "pending"),
            "rules": [{"text": RULE_LABELS[k], "id": k,
                       "state": {True: "pass", False: "fail", None: "pending"}[v]}
                      for k, v in rules.items()],
        })
    return out


# --------------------------------------------------------------------------- build
def build_context() -> dict:
    fid, utl, prv = _read_csv("fidelity.csv"), _read_csv("utility.csv"), _read_csv("privacy.csv")
    fidelity = fidelity_view(fid)
    return {
        "fixture_mode": FIXTURE_MODE,
        "design_status": settings.design_status,
        "generated": dt.datetime.now().strftime("%d %b %Y, %H:%M"),
        "commit": _git_commit(),
        "column_labels": [COLUMN_LABELS[c] for c in EXAMPLE_COLUMNS],
        "examples": fixture_examples(),
        "split": split_counts(),
        "fidelity": fidelity,
        "histogram": histogram_view(fidelity["best"]["key"] if fidelity and fidelity["best"]
                                    else None),
        "utility": utility_view(utl),
        # Step 7's chart needs the Anonymeter columns (Ali, A5); copies and DCR
        # already feed the verdict in step 8.
        "privacy": prv is not None and any(c.endswith("_risk_ci_high") for c in prv.columns),
        "privacy_basic": prv is not None,
        "privacy_view": privacy_view(prv),
        "verdicts": verdict_view(fid, utl, prv),
    }


def render(context: dict) -> str:
    import plotly.offline

    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape())
    charts = {k: context[k] for k in ("fidelity", "histogram", "utility")}
    charts["privacy"] = context["privacy_view"]
    return env.get_template("site.html.j2").render(
        **context,
        charts_json=json.dumps(charts),
        plotly_js=plotly.offline.get_plotlyjs(),
    )


def main() -> None:
    out = settings.paths.site_dir / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(build_context()), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, results from "
          f"{settings.paths.results_dir})")


if __name__ == "__main__":
    main()
