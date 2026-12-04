"""Create a concise PDF summary of the cleaned traffic dataset."""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "traffic_cleaned.csv"
RAW = ROOT / "data" / "raw" / "traffic_data.csv"
METRICS = ROOT / "models" / "traffic_model_metrics.json"
COMPARISON = ROOT / "models" / "model_comparison.csv"
OUTPUT = ROOT / "reports" / "traffic_report.pdf"


def main():
    source = CLEAN if CLEAN.exists() else RAW
    if not source.exists():
        raise FileNotFoundError("Traffic dataset missing. Run python -m src.download_traffic first.")
    df = pd.read_csv(source)
    df["traffic_volume"] = pd.to_numeric(df["traffic_volume"], errors="coerce")
    traffic = df["traffic_volume"].dropna()
    df["date_time"] = pd.to_datetime(df["date_time"], errors="coerce")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SmallNote", parent=styles["BodyText"], fontSize=8, leading=11, textColor=colors.HexColor("#526477")))
    story = [
        Paragraph("UrbanPulse AI – Historical Traffic Analysis", styles["Title"]),
        Spacer(1, 5 * mm),
        Paragraph("Dataset: UCI Metro Interstate Traffic Volume · Interstate 94, Minnesota, USA · 2012–2018", styles["BodyText"]),
        Spacer(1, 3 * mm),
        Paragraph("This report summarizes the locally available historical dataset. It is not live traffic information and does not describe current traffic in Ludhiana or another city.", styles["SmallNote"]),
        Spacer(1, 6 * mm),
        Paragraph("Dataset overview", styles["Heading2"]),
    ]
    overview = [
        ["Measure", "Value"],
        ["Rows in file", f"{len(df):,}"],
        ["Columns", f"{len(df.columns):,}"],
        ["Valid traffic observations", f"{traffic.count():,}"],
        ["Missing traffic values", f"{df['traffic_volume'].isna().sum():,}"],
        ["Duplicate rows", f"{df.duplicated().sum():,}"],
        ["Average hourly traffic", f"{traffic.mean():,.1f}"],
        ["Minimum / maximum", f"{traffic.min():,.0f} / {traffic.max():,.0f}"],
    ]
    table = Table(overview, colWidths=[75 * mm, 85 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#12354a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#cbd5df")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f6f9")]),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story += [table, Spacer(1, 6 * mm), Paragraph("Traffic observations", styles["Heading2"])]
    if "date_time" in df and df["date_time"].notna().any():
        hourly = df.dropna(subset=["date_time", "traffic_volume"]).assign(hour=lambda x: x["date_time"].dt.hour).groupby("hour")["traffic_volume"].mean()
        if not hourly.empty:
            story.append(Paragraph(f"Busiest average hour in this file: {int(hourly.idxmax()):02d}:00 ({hourly.max():,.1f} vehicles per hour).", styles["BodyText"]))
    if "weather_main" in df:
        weather = df.assign(traffic_volume=pd.to_numeric(df["traffic_volume"], errors="coerce")).groupby("weather_main")["traffic_volume"].mean().dropna().sort_values(ascending=False).head(5)
        if not weather.empty:
            story.append(Spacer(1, 2 * mm))
            story.append(Paragraph("Top weather categories by average traffic:", styles["Heading3"]))
            story.append(Paragraph("; ".join(f"{k}: {v:,.1f}" for k, v in weather.items()), styles["BodyText"]))
    if METRICS.exists():
        m = json.loads(METRICS.read_text(encoding="utf-8"))
        story += [Spacer(1, 6 * mm), Paragraph("Random Forest model evaluation", styles["Heading2"])]
        story.append(Paragraph(f"MAE: {m.get('mae', 0):,.2f} · RMSE: {m.get('rmse', 0):,.2f} · R²: {m.get('r2', 0):.4f}", styles["BodyText"]))
        story.append(Paragraph(f"Chronological split: {m.get('train_rows', 0):,} training rows and {m.get('test_rows', 0):,} test rows.", styles["SmallNote"]))
    if COMPARISON.exists():
        comp = pd.read_csv(COMPARISON)
        story += [Spacer(1, 6 * mm), Paragraph("Algorithm comparison", styles["Heading2"])]
        rows = [["Model", "MAE", "RMSE", "R²"]]
        for _, r in comp.iterrows():
            rows.append([str(r["model"]), f"{r['mae']:,.1f}", f"{r['rmse']:,.1f}", f"{r['r2']:.3f}"])
        t = Table(rows, colWidths=[55 * mm, 35 * mm, 35 * mm, 35 * mm])
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#12354a")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.4,colors.HexColor("#cbd5df")),("PADDING",(0,0),(-1,-1),6)]))
        story.append(t)
    story += [Spacer(1, 8 * mm), Paragraph("Interpretation: relationships in this dataset are descriptive. They do not prove that weather or a particular day caused a traffic change. Predictions are estimates, not official traffic counts.", styles["SmallNote"])]
    SimpleDocTemplate(str(OUTPUT), pagesize=A4, rightMargin=18*mm, leftMargin=18*mm, topMargin=16*mm, bottomMargin=16*mm).build(story)
    print(f"PDF report created: {OUTPUT}")


if __name__ == "__main__":
    main()
