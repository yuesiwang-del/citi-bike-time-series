from __future__ import annotations
from pathlib import Path
import json
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak

def _markdown_table(frame):
    return "Not available." if frame is None or frame.empty else frame.to_markdown(index=False,floatfmt=".4f")

def _pdf_table(frame,max_rows=40):
    if frame is None or frame.empty:
        return Paragraph("Not available.",getSampleStyleSheet()["BodyText"])
    shown=frame.head(max_rows).copy().where(pd.notna(frame.head(max_rows).copy()),"")
    data=[list(map(str,shown.columns))]+shown.astype(str).values.tolist()
    table=Table(data,repeatRows=1,hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#243B53")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("GRID",(0,0),(-1,-1),0.3,colors.grey),
        ("FONTSIZE",(0,0),(-1,-1),6.5),
        ("VALIGN",(0,0),(-1,-1),"TOP"),
        ("LEFTPADDING",(0,0),(-1,-1),4),
        ("RIGHTPADDING",(0,0),(-1,-1),4),
    ]))
    return table

def generate_report(series,audit,quality,results,diagnostics,figures,output_dir):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    metrics=results["metrics"]; best=metrics.iloc[0]; season=results["seasonality"]
    start,end=series.index.min(),series.index.max()
    sections=[
      ("Abstract",f"This study analyses {len(series):,} hourly Citi Bike ride starts from {start} to {end}. Random Walk with Drift, ARIMA, SARIMA and RBF-SVR are compared using chronological one-step rolling forecasts. The lowest test RMSE in this run belongs to {best['Model']}."),
      ("1. Introduction","The objective is to understand hourly shared-bike ride-start patterns in New York City and compare traditional time-series methods with a machine-learning benchmark."),
      ("2. Data source and preparation",f"Source: Citi Bike official System Data (https://citibikenyc.com/system-data). Each source row represents a ride. Start timestamps are assigned to local clock hours. Missing start timestamps are excluded and zero-count hours are retained. The study contains {len(series):,} hourly observations and {int(series.sum()):,} valid trip starts across {quality['months_downloaded']} monthly archives. Monthly source rows reconcile with hourly totals: {quality['monthly_total_check']}."),
      ("3. Exploratory and seasonal analysis",f"First-difference ACF at lag 24={season['acf_lag_24']:.4f}; at lag 168={season['acf_lag_168']:.4f}. The training-selected SARIMA period is {season['selected_period']} hours. Hour-of-day, weekday, hour-of-week and calendar-month profiles are used to examine daily, weekly and annual patterns."),
      ("4. Models and evaluation",f"The first 80% of observations form the training period and the final 20% the test period. Training observations: {results['train_observations']:,}; test observations: {results['test_observations']:,}. All models use the same chronological one-step rolling test period. ARIMA and SARIMA orders are selected by AIC from documented candidate sets using training data only. Both are fitted on the most recent {results['model_fit_days']} training days. RBF-SVR uses lagged counts, rolling means and cyclical calendar features; {results['svr_fit_observations']:,} training examples are used after the computational cap."),
      ("5. Results",f"The lowest test RMSE in this run is from {best['Model']}: RMSE={best['RMSE']:.3f}, MAE={best['MAE']:.3f}, sMAPE={best['sMAPE (%)']:.2f}%. Interpret this run-specific ranking alongside the complete metrics and residual diagnostics."),
      ("6. Limitations","Weather, holidays, special events, station availability, disruptions and network changes are not modelled. Citi Bike timestamps are local wall-clock values without UTC offsets. The repeated autumn clock hour is combined, while the nonexistent spring clock hour is retained in a fixed 24-hour grid; transition hours should be interpreted cautiously. SARIMA represents one selected seasonal period at a time."),
      ("7. Conclusion",f"{best['Model']} achieved the lowest RMSE in this chronological test run. Model choice should also consider MAE, sMAPE and residual autocorrelation."),
      ("References","Citi Bike. System Data. https://citibikenyc.com/system-data. Hyndman, R. J., & Athanasopoulos, G. (2021). Forecasting: Principles and Practice (3rd ed.). https://otexts.com/fpp3."),
    ]
    markdown=["# Forecasting Shared Bicycle Demand in New York City",""]
    for heading,body in sections: markdown.extend([f"## {heading}",body,""])
    markdown.extend(["## Forecast accuracy",_markdown_table(metrics),"",
      "## Selected model parameters",_markdown_table(results["parameters"]),"",
      "## ARIMA candidate search",_markdown_table(results["arima_search"]),"",
      "## SARIMA candidate search",_markdown_table(results["sarima_search"]),"",
      "## Residual diagnostics",_markdown_table(diagnostics),"",
      "## Monthly source audit",_markdown_table(audit),"",
      "## Data quality JSON",json.dumps(quality,indent=2),"","## Figures"])
    for name,path in figures.items():
        markdown.extend(["",f"### {name}",f"![{name}]({Path(path).as_posix()})"])
    md_path=out/"FINAL_REPORT.md"
    md_path.write_text("\n".join(markdown)+"\n",encoding="utf-8")

    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SmallReport",parent=styles["BodyText"],fontSize=8,leading=10,spaceAfter=3*mm,wordWrap="CJK"))
    story=[Paragraph("Forecasting Shared Bicycle Demand in New York City",styles["Title"]),
      Paragraph(f"Study period: {start} to {end} | Hourly observations: {len(series):,}",styles["SmallReport"])]
    for heading,body in sections:
        story.extend([Paragraph(heading,styles["Heading2"]),Paragraph(body.replace("&","&amp;"),styles["SmallReport"])])
    for heading,frame in [
      ("Forecast accuracy",metrics),("Selected model parameters",results["parameters"]),
      ("ARIMA candidate search",results["arima_search"]),("SARIMA candidate search",results["sarima_search"]),
      ("Residual diagnostics",diagnostics),("Monthly source audit",audit)]:
        story.extend([Paragraph(heading,styles["Heading2"]),_pdf_table(frame),Spacer(1,4*mm)])
    for name,path in figures.items():
        path=Path(path)
        if path.exists():
            story.extend([PageBreak(),Paragraph(name.replace("_"," ").title(),styles["Heading2"]),
              Image(str(path),width=175*mm,height=115*mm,kind="proportional")])
    pdf_path=out/"FINAL_REPORT.pdf"
    SimpleDocTemplate(str(pdf_path),pagesize=A4,rightMargin=15*mm,leftMargin=15*mm,
      topMargin=15*mm,bottomMargin=15*mm).build(story)
    return md_path,pdf_path
