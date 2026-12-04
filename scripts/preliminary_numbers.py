"""Preliminary numbers for the Ch 6 and Ch 7 writers (task M4, Sat 5 Dec 18:00).

Reads whatever result CSVs exist and prints a short Markdown summary, aggregates only,
marked PRELIMINARY, ready to paste into a message. Missing results are named, not guessed.

    python scripts/preliminary_numbers.py               # real-data results in results/
    LOBRA_FIXTURE=1 python scripts/preliminary_numbers.py
    make prelim
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import FIXTURE_MODE, settings  # noqa: E402
from src.report import (  # noqa: E402
    GENERATOR_LABELS, RULE_LABELS, evidence_from_results, verdict)

ORDER = ["independent", "gaussian_copula", "ctgan", "smote"]


def _read(name: str) -> pd.DataFrame | None:
    path = settings.paths.results_dir / name
    return pd.read_csv(path) if path.exists() else None


def _pm(values: pd.Series, fmt: str = ".2f") -> str:
    values = values.dropna()
    if values.empty:
        return "n/a"
    if len(values) == 1:
        return format(values.iloc[0], fmt)
    return f"{format(values.mean(), fmt)} ± {format(values.std(ddof=1), fmt)}"


def summary(fid: pd.DataFrame | None, utl: pd.DataFrame | None,
            prv: pd.DataFrame | None, fixture: bool = False) -> str:
    seeds = sorted(set(fid["seed"]) - {-1}) if fid is not None else []
    head = "PRELIMINARY" + (" (FAKE 50-ROW DATA, NOT REAL RESULTS)" if fixture else "")
    lines = [f"**{head}: LOBRA synthetic data, numbers as of today**", ""]
    lines.append(f"Seeds included: {', '.join(map(str, seeds)) or 'none'} "
                 f"(final run uses {len(settings.generation.seeds)}). Mean ± SD over seeds.")
    lines.append("")
    trtr = None
    if utl is not None and (utl["train_set"] == "TRTR").any():
        trtr = float(utl.loc[utl["train_set"] == "TRTR", "macro_f1"].iloc[0])
        small = utl.loc[utl["train_set"] == "small_real", "macro_f1"]
        lines.append(f"Model trained on real data (TRTR): macro F1 {trtr:.3f}; on the small "
                     f"real sample: {float(small.iloc[0]):.3f}." if len(small) else
                     f"Model trained on real data (TRTR): macro F1 {trtr:.3f}.")
        lines.append("")

    lines += ["| Generator | Quality score | Stockout rule kept | Model F1 (TSTR) | "
              "% of real-data F1 | Exact copies | Closer to real than unseen rows? |",
              "|---|---|---|---|---|---|---|"]
    for g in ORDER:
        f = fid[fid["generator"] == g] if fid is not None else pd.DataFrame()
        if f.empty:
            continue
        u = (utl[(utl["role"] == "TSTR") & (utl["train_set"] == g)]["macro_f1"]
             if utl is not None else pd.Series(dtype=float))
        ratio = f"{100 * u.mean() / trtr:.0f}%" if trtr and len(u) else "n/a"
        p = prv[prv["generator"] == g] if prv is not None else pd.DataFrame()
        copies = str(int(p["exact_copies"].max())) if len(p) else "n/a"
        closer = ("n/a" if p.empty else
                  "yes" if p["dcr_p5_synthetic"].mean() < p["dcr_p5_holdout"].iloc[0] else "no")
        lines.append(f"| {GENERATOR_LABELS[g]} | {_pm(f['quality_score'])} | "
                     f"{_pm(100 * f['stockout_rule_consistency'], '.0f')}% | {_pm(u, '.3f')} | "
                     f"{ratio} | {copies} | {closer} |")
    lines.append("")

    for g in ("gaussian_copula", "ctgan"):
        if fid is not None and g in set(fid["generator"]):
            outcome, failed = verdict(evidence_from_results(g, fid, utl, privacy=prv))
            extra = (" (failed: " + "; ".join(RULE_LABELS[r].lower() for r in failed) + ")"
                     if failed else "")
            lines.append(f"- Verdict so far for {GENERATOR_LABELS[g]}: **{outcome.value}**{extra}")
    missing = [name for name, df in [("fidelity", fid), ("utility", utl), ("privacy", prv)]
               if df is None]
    attacks = prv is not None and any(c.endswith("_risk_ci_high") for c in prv.columns)
    if not attacks:
        missing.append("Anonymeter attacks")
    lines += ["", f"Still missing: {', '.join(missing)}. Decision rules are "
              f"'{settings.design_status}'. Final numbers follow on Sunday."]
    return "\n".join(lines)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252
        sys.stdout.reconfigure(encoding="utf-8")
    print(summary(_read("fidelity.csv"), _read("utility.csv"), _read("privacy.csv"),
                  fixture=FIXTURE_MODE))


if __name__ == "__main__":
    main()
