from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _markdown_table(frame):
    return (
        "Not available."
        if frame is None or frame.empty
        else frame.to_markdown(index=False, floatfmt=".4f")
    )


def _pdf_table(frame):
    if frame.empty:
        return Paragraph("Not available.", getSampleStyleSheet()["BodyText"])
    style = ParagraphStyle("cell", fontSize=7, leading=9, wordWrap="CJK")
    header = ParagraphStyle("head", parent=style, textColor=colors.white)

    def cell(value, fmt):
        if pd.isna(value):
            return ""
        text = f"{value:.6g}" if isinstance(value, float) else str(value)
        return Paragraph(escape(text), fmt)

    data = [[cell(k, header) for k in frame.columns]]
    data.extend(
        [cell(v, style) for v in row]
        for row in frame.itertuples(index=False, name=None)
    )
    table = Table(
        data,
        colWidths=[490 / len(frame.columns)] * len(frame.columns),
        repeatRows=1,
        hAlign="LEFT",
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243B53")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 6.5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def generate_report(series, audit, quality, results, diagnostics, figures, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics = results["metrics"]
    best = metrics.iloc[0]
    season = results["seasonality"]
    start, end = series.index.min(), series.index.max()
    audit = audit[
        [
            "month",
            "source_rows",
            "invalid",
            "outside",
            "duplicates",
            "recovered",
            "hourly_trip_total",
        ]
    ]
    flagged = int(diagnostics["Autocorrelation detected (p<0.05)"].sum())
    fit = results["model_fit_observations"]
    v = results["revision_validation"].set_index("Period")
    t = results["revision_test"].set_index("Period")
    selected = season["selected_period"]
    other = 24 if selected == 168 else 168

    def comparison(frame):
        display = frame[
            ["Model", "AIC", "RMSE", "MAE", "sMAPE (%)", "LB24", "LB168"]
        ].copy()
        for key in ("LB24", "LB168"):
            display[key] = display[key].map(lambda p: f"{p:.2e}" if p else "<1e-300")
        return display.round(3)

    revision_tables = [
        ("Period comparison on validation hours", comparison(v)),
        ("Period comparison on test hours", comparison(t)),
    ]
    change = (
        100 * (1 - t.loc[selected, "RMSE"] / t.loc[other, "RMSE"])
        if t.loc[other, "RMSE"]
        else None
    )
    interpretation = (
        f"Relative to the {other}-hour version, the chosen period changed test RMSE by {-change:+.1f}%. "
        if change is not None
        else ""
    )
    if selected == 168:
        interpretation += "A weekly lag matches both weekday and hour, whereas a daily lag can pair a weekday commute with weekend travel. "
    if min(t.loc[selected, "LB24"], t.loc[selected, "LB168"]) < 0.05:
        interpretation += "The selected control still shows serial dependence. A future study could add hour-by-weekday effects and evaluate them across multiple seasons."
    sections = [
        (
            "Abstract",
            f"This study analyses {len(series):,} hourly observations of Citi Bike ride starts from {start} to {end}. Random Walk with Drift, ARIMA, SARIMA and RBF-SVR are compared using chronological one-step rolling forecasts. The lowest test RMSE in this run belongs to {best['Model']}.",
        ),
        (
            "1. Introduction",
            "The objective is to understand hourly shared-bike ride-start patterns in New York City and compare traditional time-series methods with a machine-learning benchmark.",
        ),
        (
            "2. Data source and preparation",
            f"Source: Citi Bike official System Data (https://citibikenyc.com/system-data). Each source row represents a ride. Start timestamps are assigned to local clock hours. Missing start timestamps are excluded and zero-count hours are retained. The study contains {len(series):,} hourly observations and {int(series.sum()):,} valid trip starts over {quality['months_downloaded']} months, including {audit.recovered.sum():,} records recovered from subsequent archives. Monthly source rows reconcile with hourly totals: {quality['monthly_total_check']}.",
        ),
        (
            "3. Exploratory and seasonal analysis",
            f"First-difference ACF at lag 24={season['acf_lag_24']:.4f}; at lag 168={season['acf_lag_168']:.4f}. The training-selected SARIMA period is {season['selected_period']} hours. Hour-of-day, weekday, hour-of-week and calendar-month profiles are used to examine daily, weekly and annual patterns.",
        ),
        (
            "4. Models and evaluation",
            f"The first 80% of observations form the training period and the final 20% the test period. Training observations: {results['train_observations']:,}; test observations: {results['test_observations']:,}. All models use the same chronological one-step rolling test period. ARIMA and SARIMA orders are selected by AIC from documented candidate sets using training data only. Both are fitted on the most recent {fit} training hours. RBF-SVR uses lagged counts, rolling means and cyclical calendar features; {results['svr_fit_observations']:,} training examples are used after the computational cap.",
        ),
        (
            "4.1 Methodology",
            "The random walk predicts the previous count plus the mean training increment. ARIMA uses autoregression and lagged innovations after d differences. SARIMA multiplies the nonseasonal polynomials by seasonal factors at the selected lag. B denotes one hour of delay and e_t is the innovation. Orders minimize training AIC on up to 120 days for ARIMA and 60 for SARIMA. Only converged fits are eligible.",
        ),
        (
            "4.2 Machine learning",
            "RBF support vector regression balances function smoothness against errors outside an epsilon tube (C=10, epsilon=0.1 in standardized units). Features are lags 1, 24 and 168, trailing 24 and 168 hour means, then sine and cosine pairs for hour, weekday and month. Scales and weights are estimated on the fitting subset only. Forecasts are clipped at zero.",
        ),
        (
            "4.3 Fitted equations",
            "Full precision coefficients, standardized support vectors and weights are in coefficients.json. Training errors exclude initialization and use only fitting rows. SVR diagnostics use the continuous training sequence after warm-up, including unsampled hours.",
        ),
        *[(name, eq) for name, eq in results["equations"].items()],
        (
            "5. Results",
            f"The lowest test RMSE in this run is from {best['Model']}: RMSE={best['RMSE']:.3f}, MAE={best['MAE']:.3f}, sMAPE={best['sMAPE (%)']:.2f}%. Interpret this run-specific ranking alongside the complete metrics and residual diagnostics.",
        ),
        (
            "5.1 Controlled model revision",
            f"Hold the ARIMA(1,0,1) base fixed and add one seasonal AR term at 24 or 168 hours. The last {v.loc[0, 'N']} training hours ({v.loc[0, 'Start']} through {v.loc[0, 'End']}) form the validation window. Each version uses the same preceding {int(v.loc[0, 'LikelihoodN']) + 169} hours. Conditional Gaussian fitting excludes the first 169 errors for all three versions. AIC and Ljung-Box p-values (LB24, LB168) describe fitting residuals. Compare AIC only within a table.",
        ),
        (
            "5.2 Selecting and checking the period",
            f"Validation RMSE was {v.loc[0, 'RMSE']:.2f} without seasonal terms, {v.loc[24, 'RMSE']:.2f} at 24 hours and {v.loc[168, 'RMSE']:.2f} at 168 hours. We chose {selected} hours by validation RMSE among seasonal versions. After refitting on the last {fit} training hours, test RMSE was {t.loc[selected, 'RMSE']:.2f} versus {t.loc[other, 'RMSE']:.2f} for the other period. The original test interval was already examined in earlier work. These are retrospective comparisons. The four-model ranking uses separate state-space estimation and AIC order selection, so its estimates can differ from these fixed-order controls.",
        ),
        (
            "5.3 Interpreting the change",
            interpretation,
        ),
        (
            "5.4 Residual checks",
            f"Seasonal terms extend the ARIMA baseline. The training AIC tables show the candidate revisions. Ljung-Box screening at 24 and 168 hours flags {flagged} of four models at 5% (unadjusted degrees of freedom)."
            + (
                " Remaining serial dependence warrants testing additional calendar effects using training-only rolling validation before another holdout study."
                if flagged
                else " These tests alone do not warrant adding lags."
            ),
        ),
        (
            "6. Limitations",
            "One validation window may not represent all seasons. Weather, holidays, special events, station availability, disruptions and network changes are not modelled. Citi Bike timestamps are local wall-clock values without UTC offsets. The repeated autumn clock hour is combined, while the nonexistent spring clock hour is retained in a fixed 24-hour grid; transition hours should be interpreted cautiously. SARIMA represents one selected seasonal period at a time.",
        ),
        (
            "7. Conclusion",
            f"{best['Model']} achieved the lowest RMSE in this chronological test run. Model choice should also consider MAE, sMAPE and residual autocorrelation.",
        ),
        (
            "References",
            "Smola & Scholkopf (2004). A tutorial on support vector regression. Statistics and Computing 14, 199-222. Citi Bike. System Data. https://citibikenyc.com/system-data. Hyndman, R. J., & Athanasopoulos, G. (2021). Forecasting: Principles and Practice (3rd ed.). https://otexts.com/fpp3.",
        ),
    ]
    markdown = ["# Forecasting Shared Bicycle Demand in New York City", ""]
    for heading, body in sections:
        markdown.extend([f"## {heading}", body, ""])
    markdown.extend(
        [
            *[
                line
                for title, frame in revision_tables
                for line in ("## " + title, _markdown_table(frame), "")
            ],
            "## In-sample accuracy",
            _markdown_table(results["train_metrics"]),
            "",
            "## Test accuracy",
            _markdown_table(metrics),
            "",
            "## Selected model parameters",
            _markdown_table(results["parameters"]),
            "",
            "## ARIMA candidate search",
            _markdown_table(results["arima_search"]),
            "",
            "## SARIMA candidate search",
            _markdown_table(results["sarima_search"]),
            "",
            "## Residual diagnostics",
            _markdown_table(diagnostics),
            "",
            "## Monthly source audit",
            _markdown_table(audit),
            "",
            "## Data quality JSON",
            json.dumps(quality, indent=2),
            "",
            "## Figures",
        ]
    )
    for name, path in figures.items():
        markdown.extend(
            ["", f"### {name}", f"![{name}]({Path(path).relative_to(out).as_posix()})"]
        )
    md_path = out / "FINAL_REPORT.md"
    md_path.write_text("\n".join(markdown) + "\n", encoding="utf-8")

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="SmallReport",
            parent=styles["BodyText"],
            fontSize=8,
            leading=10,
            spaceAfter=3 * mm,
            wordWrap="CJK",
        )
    )
    story = [
        Paragraph(
            "Forecasting Shared Bicycle Demand in New York City", styles["Title"]
        ),
        Paragraph(
            f"Study period: {start} to {end} | Hourly observations: {len(series):,}",
            styles["SmallReport"],
        ),
    ]
    for heading, body in sections:
        story.extend(
            [
                Paragraph(heading, styles["Heading2"]),
                Paragraph(body.replace("&", "&amp;"), styles["SmallReport"]),
            ]
        )
    for heading, frame in [
        *revision_tables,
        ("In-sample accuracy", results["train_metrics"]),
        ("Test accuracy", metrics),
        ("Selected model parameters", results["parameters"]),
        ("ARIMA candidate search", results["arima_search"]),
        ("SARIMA candidate search", results["sarima_search"]),
        ("Residual diagnostics", diagnostics),
        ("Monthly source audit", audit),
    ]:
        story.extend(
            [
                Paragraph(heading, styles["Heading2"]),
                _pdf_table(frame),
                Spacer(1, 4 * mm),
            ]
        )
    for name, path in figures.items():
        path = Path(path)
        if path.exists():
            story.extend(
                [
                    PageBreak(),
                    Paragraph(name.replace("_", " ").title(), styles["Heading2"]),
                    Image(
                        str(path), width=175 * mm, height=115 * mm, kind="proportional"
                    ),
                ]
            )
    pdf_path = out / "FINAL_REPORT.pdf"
    SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
    ).build(story)
    return md_path, pdf_path
