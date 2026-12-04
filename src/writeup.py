"""Report pack: Ch 5 and Ch 8 written from the results, the chapters in one Word file, and
the slide deck for 8 Dec. Every number comes from the result CSVs, so text, tables,
slides and the demo page always agree (plan: "the writing on Sunday is filling slots").

    make writeup                 # after `make all` on the real data
    make writeup LOBRA_FIXTURE=1 # fake data: every page and slide is stamped FAKE DATA

Outputs in <results_dir>/report/ (gitignored, aggregates only):
    ch5_results.md, ch8_conclusion.md     generated chapters
    LOBRA_report_chapters.docx           Ch 3, 4, 5, 8 with tables and figures
    LOBRA_slides.pptx                    10 slides, presenter per slide
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from jinja2 import Environment, FileSystemLoader

from config import FIXTURE_MODE, ROOT, settings
from src.report import (ATTACKS, CANDIDATES, GENERATOR_COLORS, GENERATOR_LABELS,
                        REAL_COLOR, RULE_LABELS, best_candidate, evaluate_rules,
                        evidence_from_results, results_markdown, results_table,
                        sensitivity, verdict)

TEMPLATES = Path(__file__).parent / "templates"
DOCS = ROOT / "docs" / "report"
FAKE_BANNER = "FAKE DATA (50-row fixture): these are NOT project results"
OUTCOME_KIND = {"Share openly": "good", "Share under agreement": "warning",
                "Do not share": "critical"}


# --------------------------------------------------------------------------- results
def load_results(results_dir: Path | None = None) -> dict[str, pd.DataFrame | None]:
    d = results_dir or settings.paths.results_dir
    names = ["fidelity", "utility", "privacy", "stats_seeds", "stats_bootstrap",
             "stats_candidates"]
    return {n: pd.read_csv(d / f"{n}.csv") if (d / f"{n}.csv").exists() else None
            for n in names}


def _seed_stat(seeds: pd.DataFrame | None, generator: str, metric: str) -> dict:
    nan = float("nan")
    if seeds is None:
        return {"mean": nan, "sd": nan, "low": nan, "high": nan}
    row = seeds[(seeds["generator"] == generator) & (seeds["metric"] == metric)]
    if row.empty:
        return {"mean": nan, "sd": nan, "low": nan, "high": nan}
    r = row.iloc[0]
    return {"mean": r["mean"], "sd": r["sd"], "low": r["ci_low"], "high": r["ci_high"]}


def _generator_view(g: str, res: dict, table: pd.DataFrame) -> dict:
    fid, prv, seeds = res["fidelity"], res["privacy"], res["stats_seeds"]
    f = fid[fid["generator"] == g]
    q = _seed_stat(seeds, g, "quality_score")
    row = table.loc[g] if g in table.index else pd.Series(dtype=float)
    view = {
        "key": g, "label": GENERATOR_LABELS.get(g, g),
        "quality": f["quality_score"].mean(), "quality_sd": f["quality_score"].std(ddof=1),
        "quality_low": q["low"], "quality_high": q["high"],
        "rule": f["stockout_rule_consistency"].mean(),
        "capacity": f["capacity_violation_rate"].mean(),
        "range": f["range_violation_rate"].mean(), "unseen": f["unseen_category_rate"].mean(),
        "f1": row.get("macro_f1_mean", float("nan")),
        "ratio": row.get("ratio_to_trtr", float("nan")),
    }
    if prv is not None and g in set(prv["generator"]):
        p = prv[prv["generator"] == g]
        view |= {"copies": int(p["exact_copies"].max()), "dcr": p["dcr_p5_synthetic"].mean()}
        for a in ATTACKS:
            if f"{a}_risk_ci_high" in p:
                view[a] = p[f"{a}_risk_ci_high"].mean()
        if "inference_worst_column" in p:
            view["inference_column"] = p["inference_worst_column"].mode().iat[0]
    return view


def build_context(res: dict) -> dict:
    fid, utl, prv = res["fidelity"], res["utility"], res["privacy"]
    if fid is None or utl is None:
        raise FileNotFoundError("fidelity.csv and utility.csv are needed; run `make all` first.")
    th = settings.thresholds
    table = results_table(fid, utl, prv)
    indexed = table.set_index("generator")
    best = best_candidate(fid)
    present = [g for g in GENERATOR_LABELS if g in set(fid["generator"])]
    gens = {g: _generator_view(g, res, indexed) for g in present}
    holdout = fid[fid["generator"] == "real_holdout"].iloc[0]

    ev = evidence_from_results(best, fid, utl, privacy=prv)
    rules = evaluate_rules(ev)
    gens[best]["fidelity_failed"] = [RULE_LABELS[k].lower() for k, v in rules.items()
                                     if k.startswith("fidelity") and v is False]
    gens[best]["fidelity_pass"] = not gens[best]["fidelity_failed"]

    # Utility table with bootstrap CIs (single models) and t-intervals (synthetic).
    boot = res["stats_bootstrap"]
    utility_rows = []
    for key, label in [("dummy", "Dummy (majority class)"),
                       ("small_real", "Small real sample"), ("TRTR", "Full real train (TRTR)")]:
        value = float(utl.loc[utl["train_set"] == key, "macro_f1"].iloc[0])
        ci = "n/a"
        if boot is not None and (boot["model"] == key).any():
            b = boot[boot["model"] == key].iloc[0]
            ci = f"{b['boot_low']:.3f} to {b['boot_high']:.3f}"
        utility_rows.append({"label": label, "value": f"{value:.3f}", "ci": ci})
    for g in present:
        s = _seed_stat(res["stats_seeds"], g, "macro_f1")
        if s["mean"] == s["mean"]:
            utility_rows.append({"label": f"{GENERATOR_LABELS[g]} (TSTR)",
                                 "value": f"{s['mean']:.3f} ± {s['sd']:.3f}",
                                 "ci": f"{s['low']:.3f} to {s['high']:.3f}"})

    # Verdict per candidate and the sensitivity rerun.
    candidates, rule_rows = [], []
    states = {True: "pass", False: "fail", None: "pending"}
    per_candidate_rules = {}
    for g in CANDIDATES:
        if g not in gens:
            continue
        e = evidence_from_results(g, fid, utl, privacy=prv)
        outcome, _ = verdict(e)
        candidates.append({"key": g, "label": GENERATOR_LABELS[g], "outcome": outcome.value,
                           "kind": OUTCOME_KIND.get(outcome.value, "pending")})
        per_candidate_rules[g] = evaluate_rules(e)
    for rule_id, label in RULE_LABELS.items():
        rule_rows.append({"label": label, "states": [states[per_candidate_rules[c["key"]][rule_id]]
                                                     for c in candidates]})
    sens = sensitivity(fid, utl, prv)
    changes = [{"scenario": r["scenario"], "outcomes": [r[c["key"]] for c in candidates]}
               for _, r in sens.iterrows() if r["changes_verdict"]]

    best_outcome = next(c for c in candidates if c["key"] == best)
    trtr = float(utl.loc[utl["train_set"] == "TRTR", "macro_f1"].iloc[0])
    small_real = float(utl.loc[utl["train_set"] == "small_real", "macro_f1"].iloc[0])
    cand = res["stats_candidates"]
    cliffs_quality = None
    if cand is not None and (cand["metric"] == "quality_score").any():
        c = cand[cand["metric"] == "quality_score"].iloc[0]
        cliffs_quality = {"delta": c["cliffs_delta"], "magnitude": c["magnitude"],
                          "overlap": bool(c["ci_overlap"])}
    attacks_available = prv is not None and all(f"{a}_risk_ci_high" in prv for a in ATTACKS)

    def rq(prefix):
        r = {k: v for k, v in rules.items() if k.startswith(prefix)}
        if any(v is None for v in r.values()):
            return "pending"
        failed = [RULE_LABELS[k].lower() for k, v in r.items() if v is False]
        return "pass" if not failed else "fail; rules not met: " + "; ".join(failed)

    n_small = int(utl.loc[utl["train_set"] == "small_real", "n_train"].iloc[0])
    n_train = int(utl.loc[utl["train_set"] == "TRTR", "n_train"].iloc[0])
    n_holdout = round(n_train * settings.split.holdout_frac / (1 - settings.split.holdout_frac))
    return {
        "fixture": FIXTURE_MODE, "design_status": settings.design_status,
        "th": {"quality": th.quality_score.value, "rule": th.stockout_rule_consistency.value,
               "ratio": th.tstr_trtr_ratio.value, "attack": th.anonymeter_max_risk.value},
        "real_capacity": settings.domain.real_capacity_violation_rate,
        "n_seeds": int((fid["seed"] >= 0).groupby(fid["generator"]).sum().max()),
        "n_generators": len([g for g in present if g != "real_holdout"]),
        "n_tables": int((fid["seed"] >= 0).sum()),
        "n_train": n_train, "n_small": n_small, "n_rows": n_train + n_holdout,
        "resamples": settings.statistics.bootstrap_resamples,
        "results_markdown": results_markdown(table),
        "best": gens[best], "lower": gens.get("independent"), "smote": gens.get("smote"),
        "gaussian_copula": gens.get("gaussian_copula"), "ctgan": gens.get("ctgan"),
        "generators": gens,
        "holdout": {"quality": holdout["quality_score"]},
        "holdout_dcr": float(prv["dcr_p5_holdout"].iloc[0]) if prv is not None else float("nan"),
        "generators_with_copies": [v["label"] for v in gens.values() if v.get("copies", 0) > 0],
        "privacy_available": prv is not None, "attacks_available": attacks_available,
        "utility_rows": utility_rows, "trtr": trtr, "small_real": small_real,
        "cliffs_quality": cliffs_quality,
        "candidates": candidates, "rule_rows": rule_rows,
        "sensitivity_changes": changes, "n_scenarios": len(sens),
        "best_outcome_kind": best_outcome["kind"],
        "recommendation": recommendation(best_outcome, gens[best], per_candidate_rules[best]),
        "summary": {"rq1": rq("fidelity"), "rq2": rq("utility"), "rq3": rq("privacy")},
    }


def recommendation(outcome: dict, gen: dict, rules: dict) -> str:
    failed = [RULE_LABELS[k].lower() for k, v in rules.items() if v is False]
    label = gen["label"]
    if outcome["kind"] == "good":
        return (f"A LOBRA member can share a {label} copy of a table like this one without a "
                f"data agreement: every rule passes.")
    if outcome["kind"] == "warning":
        return (f"A LOBRA member can share a {label} copy only under a data-sharing agreement "
                f"that names the open issue ({'; '.join(failed)}) and forbids trying to "
                f"re-identify records.")
    if outcome["kind"] == "critical":
        return (f"The synthetic tables tested are not safe or useful enough to replace the real "
                f"data. {label}, the best candidate, does not meet these rules: "
                f"{'; '.join(failed)}.")
    return (f"No final recommendation yet: the verdict for {label} is "
            f"'{outcome['outcome']}'. Complete the missing evidence and rerun `make writeup`.")


# --------------------------------------------------------------------------- figures
def utility_figure(utility: pd.DataFrame, boot: pd.DataFrame | None, seeds: pd.DataFrame | None):
    import plotly.graph_objects as go

    labels, values, err_hi, err_lo, colors = [], [], [], [], []
    for key, label in [("dummy", "Dummy"), ("small_real", "Small real<br>sample")]:
        v = float(utility.loc[utility["train_set"] == key, "macro_f1"].iloc[0])
        b = boot[boot["model"] == key].iloc[0] if boot is not None and (
            boot["model"] == key).any() else None
        labels.append(label), values.append(v), colors.append(REAL_COLOR)
        err_hi.append(b["boot_high"] - v if b is not None else 0)
        err_lo.append(v - b["boot_low"] if b is not None else 0)
    short = {"independent": "Independent<br>sampling"}
    for g, label in GENERATOR_LABELS.items():
        label = short.get(g, label)
        s = _seed_stat(seeds, g, "macro_f1")
        if s["mean"] == s["mean"]:
            labels.append(label), values.append(s["mean"]), colors.append(GENERATOR_COLORS[g])
            err_hi.append(s["high"] - s["mean"]), err_lo.append(s["mean"] - s["low"])
    v = float(utility.loc[utility["train_set"] == "TRTR", "macro_f1"].iloc[0])
    b = boot[boot["model"] == "TRTR"].iloc[0] if boot is not None and (
        boot["model"] == "TRTR").any() else None
    labels.append("Full real<br>(TRTR)"), values.append(v), colors.append(REAL_COLOR)
    err_hi.append(b["boot_high"] - v if b is not None else 0)
    err_lo.append(v - b["boot_low"] if b is not None else 0)
    fig = go.Figure(go.Bar(
        x=labels, y=values, marker_color=colors, marker_line=dict(color="white", width=2),
        error_y=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo,
                     color="#555", thickness=1.5, width=5),
        text=[f"{x:.2f}" for x in values], textposition="outside", cliponaxis=False))
    fig.update_layout(template="plotly_white", font=dict(family="Arial", size=13),
                      title="Macro F1 on real holdout data, by training set (95% CI)",
                      yaxis=dict(range=[0, 1.1], title="Macro F1"), bargap=0.35,
                      margin=dict(l=70, r=30, t=70, b=60), showlegend=False)
    return fig


def privacy_figure(privacy: pd.DataFrame):
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    titles = {"singling_out": "Singling out", "linkability": "Linkability",
              "inference": "Inference"}
    fig = make_subplots(rows=1, cols=3, subplot_titles=list(titles.values()),
                        shared_yaxes=True, horizontal_spacing=0.04)
    gens = [g for g in GENERATOR_LABELS if g in set(privacy["generator"])]
    for i, a in enumerate(ATTACKS, start=1):
        rows = [privacy[(privacy["generator"] == g) & (privacy["seed"] >= 0)] for g in gens]
        risk = [r[f"{a}_risk"].mean() for r in rows]
        lo = [r[f"{a}_risk_ci_low"].mean() for r in rows]
        hi = [r[f"{a}_risk_ci_high"].mean() for r in rows]
        fig.add_trace(go.Bar(
            y=[GENERATOR_LABELS[g] for g in gens], x=risk, orientation="h",
            marker_color=[GENERATOR_COLORS[g] for g in gens],
            error_x=dict(type="data", symmetric=False, array=[h - r for h, r in zip(hi, risk)],
                         arrayminus=[r - lw for r, lw in zip(risk, lo)], color="#555",
                         thickness=1.5, width=4), showlegend=False), row=1, col=i)
        fig.add_vline(x=settings.thresholds.anonymeter_max_risk.value, line_dash="dot",
                      line_color="#555", row=1, col=i)
        fig.update_xaxes(range=[0, 1], tickformat=".1f", row=1, col=i)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(template="plotly_white", font=dict(family="Arial", size=13),
                      title=f"Anonymeter attack risk with 95% CI (dotted line = pass mark "
                            f"{settings.thresholds.anonymeter_max_risk.value})",
                      margin=dict(l=150, r=30, t=90, b=50), bargap=0.4)
    return fig


def write_extra_figures(res: dict, fig_dir: Path) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = []
    figs = {"utility": (utility_figure(res["utility"], res["stats_bootstrap"],
                                       res["stats_seeds"]), 900, 480)}
    if res["privacy"] is not None and all(f"{a}_risk_ci_high" in res["privacy"]
                                          for a in ATTACKS):
        figs["privacy"] = (privacy_figure(res["privacy"]), 1100, 420)
    for name, (fig, w, h) in figs.items():
        path = fig_dir / f"{name}.png"
        fig.write_image(path, width=w, height=h, scale=2)
        out.append(path)
    return out


# --------------------------------------------------------------------------- chapters
def _filters(env: Environment) -> None:
    def nan_safe(fmt):
        return lambda v: "n/a" if v is None or v != v else fmt(v)
    env.filters["f2"] = nan_safe(lambda v: f"{v:.2f}")
    env.filters["f3"] = nan_safe(lambda v: f"{v:.3f}")
    env.filters["pct"] = nan_safe(lambda v: f"{100 * v:.0f}%")
    env.filters["pct1"] = nan_safe(lambda v: f"{100 * v:.1f}%")


def render_chapters(context: dict) -> dict[str, str]:
    env = Environment(loader=FileSystemLoader(TEMPLATES), trim_blocks=False,
                      keep_trailing_newline=True)
    _filters(env)
    out = {}
    for name in ["ch5_results", "ch8_conclusion"]:
        text = env.get_template(f"{name}.md.j2").render(**context)
        text = re.sub(r"\n{3,}", "\n\n", text)
        if context["fixture"]:
            text = text.replace("\n", f"\n\n> **{FAKE_BANNER}**\n", 1)
        out[name] = text
    return out


# --------------------------------------------------------------------------- Word
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")


def _add_runs(paragraph, text: str) -> None:
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
        elif part.startswith("[") and "](" in part:
            paragraph.add_run(part[1:part.index("](")])
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            paragraph.add_run(part[1:-1]).italic = True
        else:
            paragraph.add_run(part)


def _strip_draft_notes(markdown: str) -> str:
    """Drop the italic working notes ("*Draft by task ...*", "*[...]*") from a chapter."""
    blocks = re.split(r"\n\s*\n", markdown)
    keep = [b for b in blocks if not re.match(r"^\*(Draft|\[)", b.strip())]
    return "\n\n".join(keep)


def markdown_to_docx(doc, markdown: str, base_dir: Path) -> None:
    from docx.shared import Inches

    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            table = doc.add_table(rows=len(rows), cols=max(len(r) for r in rows))
            table.style = "Light Grid Accent 1"
            for r, cells in enumerate(rows):
                for c, text in enumerate(cells):
                    cell = table.cell(r, c)
                    cell.paragraphs[0].text = ""
                    _add_runs(cell.paragraphs[0], text)
                    if r == 0:
                        for run in cell.paragraphs[0].runs:
                            run.bold = True
            doc.add_paragraph()
            continue
        image = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line)
        if image:
            path = base_dir / image.group(2)
            if path.exists():
                doc.add_picture(str(path), width=Inches(6.2))
                cap = doc.add_paragraph()
                cap.add_run(image.group(1)).italic = True
            i += 1
            continue
        heading = re.match(r"(#+)\s+(.*)", line)
        if heading:
            title = re.sub(r"\s*\(draft\)\s*$", "", heading.group(2))
            doc.add_heading(title, level=min(len(heading.group(1)), 3))
        elif re.match(r"^\s*[*-]\s+", line):
            indent = len(line) - len(line.lstrip())
            p = doc.add_paragraph(style="List Bullet 2" if indent >= 4 else "List Bullet")
            buf = [re.sub(r"^\s*[*-]\s+", "", line)]
            # Continuation lines of a wrapped bullet are indented and not bullets themselves.
            while i + 1 < len(lines) and re.match(r"^\s{2,}\S", lines[i + 1]) and not re.match(
                    r"^\s*([*-]|\d+\.)\s+", lines[i + 1]):
                i += 1
                buf.append(lines[i].strip())
            _add_runs(p, " ".join(buf))
        elif re.match(r"^\d+\.\s+", line):
            p = doc.add_paragraph(style="List Number")
            _add_runs(p, re.sub(r"^\d+\.\s+", "", line))
        elif line.startswith(">"):
            p = doc.add_paragraph(style="Intense Quote")
            _add_runs(p, line.lstrip("> "))
        else:
            # Join a paragraph's wrapped lines.
            buf = [line]
            while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(
                    r"^(#|\||!\[|\s*[*-]\s|\d+\.\s|>)", lines[i + 1]):
                i += 1
                buf.append(lines[i].strip())
            _add_runs(doc.add_paragraph(), " ".join(buf))
        i += 1


def build_docx(chapters: dict[str, str], context: dict, out: Path, base_dir: Path) -> Path:
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)
    doc.add_heading("LOBRA synthetic data: technical chapters", level=0)
    doc.add_paragraph("Chapters 3, 4, 5 and 8 · generated by the lobra-synth pipeline")
    if context["fixture"]:
        doc.add_paragraph(style="Intense Quote").add_run(FAKE_BANNER).bold = True
    if context["design_status"] != "frozen":
        doc.add_paragraph().add_run(
            "Note: the decision rules are still marked 'proposed' in config.py.").italic = True
    pipeline = base_dir / "figures" / "pipeline.png"
    for name in ["ch3_data_and_design", "ch4_pipeline"]:
        doc.add_page_break()
        text = _strip_draft_notes((DOCS / f"{name}.md").read_text(encoding="utf-8"))
        if name == "ch4_pipeline" and pipeline.exists():
            text = text.replace("## 4.2", f"![Figure 4.1: Pipeline]({pipeline.relative_to(base_dir).as_posix()})\n\n## 4.2", 1)
        markdown_to_docx(doc, text, base_dir)
    for name in ["ch5_results", "ch8_conclusion"]:
        doc.add_page_break()
        markdown_to_docx(doc, chapters[name], base_dir)
    doc.save(out)
    return out


# --------------------------------------------------------------------------- slides
def pipeline_figure():
    import plotly.graph_objects as go

    steps = [("Prepare", "split 70/30"), ("Generate", "4 generators\nx 5 seeds"),
             ("Evaluate", "fidelity · utility\n· privacy"), ("Statistics", "CIs, Cliff's d"),
             ("Verdict", "10 rules ->\n1 outcome")]
    fig = go.Figure()
    w, gap = 1.6, 0.5
    for i, (name, sub) in enumerate(steps):
        x0 = i * (w + gap)
        last = i == len(steps) - 1
        fig.add_shape(type="rect", x0=x0, x1=x0 + w, y0=0, y1=1, line=dict(
            color="#257de0" if last else "#8a8f98", width=2),
            fillcolor="rgba(37,125,224,0.12)" if last else "white")
        fig.add_annotation(x=x0 + w / 2, y=0.68, text=f"<b>{name}</b>", showarrow=False,
                           font=dict(size=16))
        fig.add_annotation(x=x0 + w / 2, y=0.3, text=sub.replace("\n", "<br>"),
                           showarrow=False, font=dict(size=12, color="#555"))
        if not last:
            fig.add_annotation(x=x0 + w + gap - 0.04, y=0.5, ax=x0 + w + 0.04, ay=0.5,
                               xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                               arrowhead=2, arrowwidth=1.5, arrowcolor="#8a8f98", text="")
    fig.update_xaxes(visible=False, range=[-0.2, len(steps) * (w + gap) - gap + 0.2])
    fig.update_yaxes(visible=False, range=[-0.2, 1.2])
    fig.update_layout(template="plotly_white", margin=dict(l=10, r=10, t=10, b=10),
                      font=dict(family="Arial"))
    return fig


def build_slides(context: dict, out: Path, fig_dir: Path) -> Path:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    ink, quiet, accent = RGBColor(0x1F, 0x23, 0x28), RGBColor(0x5F, 0x66, 0x6D), RGBColor(
        0x25, 0x7D, 0xE0)

    def text_box(slide, x, y, w, h, text, size=18, bold=False, color=ink):
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = box.text_frame
        tf.word_wrap = True
        lines = text if isinstance(text, list) else [text]
        for k, line in enumerate(lines):
            p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            p.text = line
            p.font.size, p.font.bold, p.font.color.rgb = Pt(size), bold, color
            p.space_after = Pt(8)
        return box

    def slide(title, presenter, n):
        s = prs.slides.add_slide(blank)
        text_box(s, 0.6, 0.35, 12.1, 1.1, title, size=24, bold=True)
        footer = f"{presenter} · {n}"
        red = RGBColor(0xDC, 0x3C, 0x3D)
        if context["fixture"]:
            footer = f"{FAKE_BANNER} · " + footer
        text_box(s, 0.6, 6.95, 12.1, 0.4, footer, size=11,
                 color=red if context["fixture"] else quiet)
        return s

    def picture(s, path, x=0.8, y=1.7, w=11.7):
        if path.exists():
            s.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))

    def table(s, rows, x=0.6, y=1.8, w=12.1, size=12):
        shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                                   Inches(0.4 * len(rows)))
        for r, cells in enumerate(rows):
            for c, value in enumerate(cells):
                cell = shape.table.cell(r, c)
                cell.text = str(value)
                for p in cell.text_frame.paragraphs:
                    p.font.size = Pt(size)
                    p.font.bold = r == 0 or value in ("pass", "fail")
                    if value == "pass":
                        p.font.color.rgb = RGBColor(0x00, 0x6C, 0x10)
                    elif value == "fail":
                        p.font.color.rgb = RGBColor(0xDC, 0x3C, 0x3D)
        return shape

    best, c = context["best"], context
    # 1 Title
    s = prs.slides.add_slide(blank)
    text_box(s, 0.8, 2.2, 11.5, 1.2, "Can a warehouse share synthetic data instead of the real "
             "data?", size=36, bold=True)
    text_box(s, 0.8, 3.7, 11.5, 0.8, "LOBRA synthetic data study · Gia, Ali, Mahedi · 8 Dec 2026",
             size=20, color=quiet)
    if c["fixture"]:
        text_box(s, 0.8, 4.6, 11.5, 0.6, FAKE_BANNER, size=18, bold=True,
                 color=RGBColor(0xDC, 0x3C, 0x3D))
    # 2 Problem
    s = slide("Warehouses can't share their data: it reveals workers, stock and demand",
              "Mahedi", 2)
    text_box(s, 0.8, 1.8, 11.5, 4.5, [
        "One record holds a worker ID, a product, its stock level and its demand.",
        "LOBRA members (competitors, 3PL partners, customers) could learn a member's operations.",
        "Idea: share a synthetic table with the same patterns but no real records.",
        "Question: is it useful enough, and private enough?"], size=22)
    # 3 RQs and rules
    s = slide("Three questions, ten rules fixed before the results", "Mahedi", 3)
    table(s, [["Question", "Rule (pass mark)"],
              ["RQ1 Fidelity", f"Quality score ≥ {c['th']['quality']}; stockout rule kept in "
                               f"≥ {100 * c['th']['rule']:.0f}% of rows; other business rules"],
              ["RQ2 Utility", f"Model on synthetic data ≥ {100 * c['th']['ratio']:.0f}% of real-"
                              f"data score, and better than a small real sample"],
              ["RQ3 Privacy", f"No exact copies; not closer to real rows than unseen data; "
                              f"attack risk ≤ {c['th']['attack']}"],
              ["Outcome", "Share openly · Share under agreement · Do not share"]], size=16)
    # 4 Pipeline
    s = slide("One pipeline scores 4 generators x 5 seeds the same way", "Mahedi", 4)
    picture(s, fig_dir / "pipeline.png", y=2.4)
    text_box(s, 0.8, 5.3, 11.5, 1.2, "Independent sampling (weak baseline) · GaussianCopula · "
             "CTGAN · SMOTE (leaky reference) · real holdout (upper reference)", size=16,
             color=quiet)
    # 5 Fidelity
    s = slide(f"Fidelity: {best['label']} scores {best['quality']:.2f} and keeps the stockout "
              f"rule in {100 * best['rule']:.0f}% of rows", "Ali", 5)
    picture(s, fig_dir / "fidelity_numeric_stock.png", x=0.6, y=1.8, w=6.0)
    picture(s, fig_dir / "fidelity_correlations.png", x=6.7, y=2.0, w=6.1)
    # 6 Utility
    ratio = best["ratio"]
    s = slide(f"Utility: a model trained on {best['label']} data reaches "
              f"{100 * ratio:.0f}% of the real-data score", "Ali", 6)
    picture(s, fig_dir / "utility.png", x=1.95, y=1.6, w=9.4)
    # 7 Privacy
    privacy_title = ("Privacy: attack results pending" if not c["attacks_available"] else
                     f"Privacy: {best['label']}'s attack risks are {best['singling_out']:.2f}, "
                     f"{best['linkability']:.2f} and {best['inference']:.2f}")
    s = slide(privacy_title, "Mahedi", 7)
    picture(s, fig_dir / "privacy.png", x=0.6, y=1.8, w=12.1)
    # 8 Results table
    s = slide("All results in one table", "Ali", 8)
    md_rows = [r for r in c["results_markdown"].splitlines() if r.startswith("|")]
    rows = [[x.strip() for x in r.strip("|").split("|")] for r in md_rows if "---" not in r]
    table(s, rows, size=11)
    # 9 Verdict
    outcomes = " · ".join(f"{x['label']}: {x['outcome']}" for x in c["candidates"])
    s = slide(f"LOBRA verdict: {outcomes}", "Mahedi", 9)
    rows = [["Rule"] + [x["label"] for x in c["candidates"]]] + [
        [r["label"]] + r["states"] for r in c["rule_rows"]]
    table(s, rows, size=12, y=1.7)
    # 10 Recommendation and limits
    s = slide("Recommendation and limits", "Gia", 10)
    text_box(s, 0.8, 1.8, 11.5, 4.8, [c["recommendation"], "",
             "Limits: one table, probably synthetic itself; no differential privacy; "
             f"thresholds are a choice (sensitivity: {'verdict unchanged' if not c['sensitivity_changes'] else 'verdict changes in ' + str(len(c['sensitivity_changes'])) + ' scenarios'}); "
             f"{c['n_seeds']} seeds.", "Live demo: site/index.html"], size=20)
    prs.save(out)
    return out


# --------------------------------------------------------------------------- main
def main() -> None:
    import sys

    res = load_results()
    context = build_context(res)
    out_dir = settings.paths.results_dir / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = settings.paths.results_dir / "figures"
    write_extra_figures(res, fig_dir)
    pipeline_figure().write_image(fig_dir / "pipeline.png", width=1100, height=260, scale=2)

    chapters = render_chapters(context)
    for name, text in chapters.items():
        (out_dir / f"{name}.md").write_text(text, encoding="utf-8")
    docx_path = build_docx(chapters, context, out_dir / "LOBRA_report_chapters.docx",
                           settings.paths.results_dir)
    pptx_path = build_slides(context, out_dir / "LOBRA_slides.pptx", fig_dir)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if context["fixture"]:
        print(f"*** {FAKE_BANNER} ***")
    print(f"best candidate: {context['best']['label']}; verdict: "
          + "; ".join(f"{x['label']} = {x['outcome']}" for x in context["candidates"]))
    for path in [out_dir / "ch5_results.md", out_dir / "ch8_conclusion.md", docx_path,
                 pptx_path]:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
