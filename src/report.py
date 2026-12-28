from __future__ import annotations
from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak

def generate_report(series,audit,quality,results,diagnostics,figures,output_dir):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    m=results["metrics"]; best=m.iloc[0]; s=results["seasonality"]
    sections=[
      ("Abstract",f"This study analyses {len(series):,} hourly Citi Bike ride starts from {series.index.min()} to {series.index.max()}. Random Walk with Drift, ARIMA, SARIMA and RBF-SVR are compared using chronological one-step rolling forecasts. The lowest test RMSE in this run belongs to {best['Model']}."),
      ("1. Introduction","The objective is to understand hourly shared-bike ride-start patterns in New York City and compare traditional time-series methods with a machine-learning benchmark."),
      ("2. Data and preparation",f"Source: Citi Bike official System Data (https://citibikenyc.com/system-data). Each ride is assigned to the clock hour containing its start timestamp. Missing timestamps are excluded and zero-count hours retained. Study period: {series.index.min()} to {series.index.max()}. Hourly observations: {len(series):,}. Total ride starts: {int(series.sum()):,}. Monthly source records reconciled: {quality['valid_source_rows']:,}."),
      ("3. Seasonality",f"First-difference ACF lag 24={s['acf_lag_24']:.4f}; lag 168={s['acf_lag_168']:.4f}. Training-selected candidate SARIMA period: {s['selected_period']} hours. Daily, weekly and annual patterns are also explored through calendar profiles. A single seasonal period cannot represent all cycles."),
      ("4. Models and evaluation",f"Chronological split: first 80% training, final 20% test. Training: {results['train_observations']:,} observations; test: {results['test_observations']:,}. Models use one-step-ahead rolling evaluation on identical test timestamps. ARIMA/SARIMA orders are selected by AIC from documented candidate sets using training-only samples. RBF-SVR uses lagged counts, rolling means and calendar encodings; at most 6,000 regularly spaced training examples are used to control kernel cost."),
      ("5. Results",f"Best test RMSE: {best['Model']} (RMSE={best['RMSE']:.3f}, MAE={best['MAE']:.3f}, sMAPE={best['sMAPE (%)']:.2f}%). Interpret this run-specific ranking alongside residual diagnostics."),
      ("6. Limitations","Weather, holidays, special events, station availability, network changes and disruptions are not modelled. Daylight-saving changes in local wall-clock time require careful interpretation. The annual pattern is explored but not represented as a second seasonal state in SARIMA."),
      ("7. Conclusion",f"{best['Model']} achieved the lowest RMSE in this particular chronological test period. Compare all metrics and residual diagnostics before drawing conclusions."),
      ("References","Citi Bike. System Data. https://citibikenyc.com/system-data. Hyndman & Athanasopoulos (2021), Forecasting: Principles and Practice (3rd ed.), https://otexts.com/fpp3.")
    ]
    lines=["# Forecasting Shared Bicycle Demand in New York City",""]
    for h,b in sections: lines += [f"## {h}",b,""]
    lines += ["## Forecast accuracy",m.to_markdown(index=False,floatfmt=".4f"),"",
              "## Selected parameters",results["parameters"].to_markdown(index=False),"",
              "## ARIMA candidates",results["arima_search"].to_markdown(index=False),"",
              "## SARIMA candidates",results["sarima_search"].to_markdown(index=False),"",
              "## Residual diagnostics",diagnostics.to_markdown(index=False,floatfmt=".4f") if not diagnostics.empty else "Not available","",
              "## Figures"]
    for name,path in figures.items(): lines += ["",f"### {name}",f"![{name}]({Path(path).as_posix()})"]
    md=out/"FINAL_REPORT.md"; md.write_text("\n".join(lines)+"\n",encoding="utf-8")
    styles=getSampleStyleSheet(); styles.add(ParagraphStyle(name="Small",parent=styles["BodyText"],fontSize=8,leading=10))
    story=[Paragraph("Forecasting Shared Bicycle Demand in New York City",styles["Title"])]
    for h,b in sections: story += [Paragraph(h,styles["Heading2"]),Paragraph(b.replace("&","&amp;"),styles["Small"]),Spacer(1,3*mm)]
    story += [Paragraph("Forecast accuracy",styles["Heading2"])]
    data=[list(m.columns)]+m.round(3).astype(str).values.tolist()
    table=Table(data,repeatRows=1); table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#243B53")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.3,colors.grey),("FONTSIZE",(0,0),(-1,-1),7)]))
    story.append(table)
    for name,path in figures.items():
        if Path(path).exists(): story += [PageBreak(),Paragraph(name.replace("_"," ").title(),styles["Heading2"]),Image(str(path),width=175*mm,height=95*mm,kind="proportional")]
    pdf=out/"FINAL_REPORT.pdf"; SimpleDocTemplate(str(pdf),pagesize=A4,rightMargin=15*mm,leftMargin=15*mm).build(story)
    return md,pdf
