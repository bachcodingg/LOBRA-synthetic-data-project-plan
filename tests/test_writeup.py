"""Report pack: chapters, Word file and slides are built from result tables only."""

import pandas as pd
import pytest

from src.writeup import (build_context, build_docx, build_slides, privacy_figure,
                         render_chapters, utility_figure)

ATT = ("singling_out", "linkability", "inference")


@pytest.fixture()
def results():
    gens = {"independent": (0.70, 0.56, 0.50, 0.30), "gaussian_copula": (0.86, 0.97, 0.95, 0.06),
            "ctgan": (0.78, 0.80, 0.70, 0.07), "smote": (0.90, 1.0, 0.98, 0.60)}
    fid = [{"generator": "real_holdout", "seed": -1, "quality_score": 0.92,
            "stockout_rule_consistency": 1.0, "capacity_violation_rate": 0.03,
            "range_violation_rate": 0.0, "unseen_category_rate": 0.0}]
    prv = [{"generator": "real_holdout", "seed": -1, "exact_copies": 0,
            "dcr_p5_synthetic": 1.0, "dcr_p5_holdout": 1.0}]
    utl = [{"role": "floor", "train_set": "dummy", "seed": -1, "n_train": 1750, "macro_f1": 0.41},
           {"role": "ceiling", "train_set": "TRTR", "seed": -1, "n_train": 1750, "macro_f1": 0.99},
           {"role": "practical", "train_set": "small_real", "seed": -1, "n_train": 175,
            "macro_f1": 0.90}]
    seeds = []
    for g, (q, rule, f1, risk) in gens.items():
        for seed, j in enumerate([-0.01, 0.0, 0.01]):
            fid.append({"generator": g, "seed": seed, "quality_score": q + j,
                        "stockout_rule_consistency": rule, "capacity_violation_rate": 0.02,
                        "range_violation_rate": 0.0, "unseen_category_rate": 0.0})
            utl.append({"role": "TSTR", "train_set": g, "seed": seed, "n_train": 1750,
                        "macro_f1": f1 + j})
            prv.append({"generator": g, "seed": seed, "exact_copies": 0,
                        "dcr_p5_synthetic": 0.4 if g == "smote" else 1.2, "dcr_p5_holdout": 1.0,
                        "inference_worst_column": "Target"}
                       | {f"{a}_risk": risk for a in ATT}
                       | {f"{a}_risk_ci_low": max(risk - 0.03, 0) for a in ATT}
                       | {f"{a}_risk_ci_high": risk + 0.03 for a in ATT})
        for metric, value in [("quality_score", q), ("macro_f1", f1)]:
            seeds.append({"generator": g, "metric": metric, "n_seeds": 3, "mean": value,
                          "sd": 0.01, "ci_low": value - 0.025, "ci_high": value + 0.025})
    boot = pd.DataFrame([{"model": m, "train_set": m, "seed": -1, "macro_f1": v,
                          "boot_low": v - 0.02, "boot_high": min(v + 0.02, 1)}
                         for m, v in [("dummy", 0.41), ("TRTR", 0.99), ("small_real", 0.90)]])
    cand = pd.DataFrame([{"metric": "quality_score", "cliffs_delta": 1.0, "magnitude": "large",
                          "ci_overlap": False}])
    return {"fidelity": pd.DataFrame(fid), "utility": pd.DataFrame(utl),
            "privacy": pd.DataFrame(prv), "stats_seeds": pd.DataFrame(seeds),
            "stats_bootstrap": boot, "stats_candidates": cand}


def test_context_picks_best_candidate_and_verdict(results):
    ctx = build_context(results)
    assert ctx["best"]["label"] == "GaussianCopula"
    outcomes = {c["key"]: c["outcome"] for c in ctx["candidates"]}
    assert outcomes["gaussian_copula"] == "Share openly"
    assert outcomes["ctgan"] == "Do not share"
    assert ctx["summary"] == {"rq1": "pass", "rq2": "pass", "rq3": "pass"}
    assert "without a data agreement" in ctx["recommendation"]


def test_chapters_contain_the_numbers_and_no_slots(results):
    ch = render_chapters(build_context(results))
    ch5, ch8 = ch["ch5_results"], ch["ch8_conclusion"]
    assert "quality score of 0.86" in ch5 and "96% of the score" in ch5
    assert "0.090 for singling out" in ch5  # upper CI bound 0.06 + 0.03
    assert "| **Outcome** | **Share openly** | **Do not share** |" in ch8
    assert "[[" not in ch5 + ch8 and "n/a" not in ch8
    assert "FAKE DATA" not in ch5  # tests run outside fixture mode


def test_word_file_and_slides_are_written(results, tmp_path):
    ctx = build_context(results)
    ch = render_chapters(ctx)
    docx = build_docx(ch, ctx, tmp_path / "report.docx", tmp_path)
    pptx = build_slides(ctx, tmp_path / "slides.pptx", tmp_path)
    from docx import Document
    from pptx import Presentation

    text = "\n".join(p.text for p in Document(docx).paragraphs)
    assert "Chapter 3: Data audit, preparation and research design" in text
    assert "(draft)" not in text and "Draft by task" not in text
    assert "Chapter 8: Conclusion and LOBRA recommendation" in text
    slides = Presentation(pptx).slides
    assert len(slides) == 10
    titles = [next(sh.text_frame.text for sh in s.shapes if sh.has_text_frame) for s in slides]
    assert titles[8].startswith("LOBRA verdict: GaussianCopula: Share openly")


def test_charts_use_aggregates(results):
    fig = utility_figure(results["utility"], results["stats_bootstrap"], results["stats_seeds"])
    assert len(fig.data[0].x) == 7  # dummy, small real, 4 generators, TRTR
    assert len(privacy_figure(results["privacy"]).data) == 3
