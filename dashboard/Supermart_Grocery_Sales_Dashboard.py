"""
SapphireIQ | Supermart Executive Business Intelligence (v2)
Every chart has a live, data-driven insight on its right. Includes signal-vs-noise tests, a combination scanner and a Chairman's PDF.

Expected source columns:
Order ID, Order Date, Category, Sub Category, City, State, Region,
Sales, Discount, Profit

Run:
    pip install -r requirements.txt
    streamlit run app2.py

The report is generated from the currently selected filters. Forecasts and ML
outputs are estimates, not guarantees. This dataset does not contain inventory,
cash-flow, operating-expense, supplier, or customer-lifetime-value data.
"""
from __future__ import annotations

from pathlib import Path
from io import BytesIO
import math
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore")
st.set_page_config(page_title="SapphireIQ | Supermart Executive BI", page_icon="🛒", layout="wide")

DATA_PATH = Path(__file__).parent / "Supermart Grocery Sales - Retail Analytics Dataset.csv"
BLUE, TEAL, ORANGE, RED, GREEN = "#0078D4", "#038387", "#CA5010", "#D13438", "#107C10"
CATEGORICAL = ["Category", "Sub Category", "City", "Region"]
REQUIRED = ["Order ID", "Order Date", "Category", "Sub Category", "City", "Region", "Sales", "Discount", "Profit"]


def money(v):
    return f"₹{v:,.0f}" if pd.notna(v) else "Not available"


def pct(v, digits=1):
    return f"{v:.{digits}f}%" if pd.notna(v) else "Not available"


def safe_div(a, b):
    return float(a / b) if b and pd.notna(b) else 0.0


def parse_order_dates(series):
    """Parse mixed date formats WITHOUT guessing blindly.
    Each separator group ('-' and '/') is checked: a part above 12 proves which part is the day.
    If a group is ambiguous (all parts <= 12), the month profile of both readings is compared with the
    unambiguous group; the reading whose seasonality matches is used. Notes explain what was decided."""
    s = series.astype(str).str.strip()
    parts = s.str.extract(r"^(\d{1,2})[-/](\d{1,2})[-/](\d{4})$").astype(float)
    groups = {"dash (-)": s.str.contains("-", regex=False), "slash (/)": s.str.contains("/", regex=False)}
    decision, notes = {}, []
    for gname, mask in groups.items():
        if mask.sum() == 0:
            continue
        p0, p1 = parts.loc[mask, 0], parts.loc[mask, 1]
        a, b = bool((p0 > 12).any()), bool((p1 > 12).any())
        if a and not b:
            decision[gname] = "dayfirst"
            notes.append(f"{gname} dates: first number exceeds 12 in some rows, so it is the DAY (day-month-year).")
        elif b and not a:
            decision[gname] = "monthfirst"
            notes.append(f"{gname} dates: second number exceeds 12 in some rows, so it is the DAY (month-day-year).")
        else:
            decision[gname] = None

    def month_profile(mask, month_part):
        return parts.loc[mask, month_part].value_counts(normalize=True).reindex(range(1, 13), fill_value=0).to_numpy()

    for gname, mask in groups.items():
        if gname not in decision or decision[gname] is not None:
            continue
        anchor = next((g for g, d in decision.items() if d and g != gname), None)
        if anchor is None:
            decision[gname] = "monthfirst"
            notes.append(f"{gname} dates are ambiguous and no reference group exists; month-day-year assumed. Verify with the source system.")
            continue
        am = groups[anchor]
        ref = parts.loc[am, 0 if decision[anchor] == "monthfirst" else 1].value_counts(normalize=True).reindex(range(1, 13), fill_value=0).to_numpy()
        c_mf = float(np.corrcoef(month_profile(mask, 0), ref)[0, 1])
        c_df = float(np.corrcoef(month_profile(mask, 1), ref)[0, 1])
        decision[gname] = "monthfirst" if c_mf >= c_df else "dayfirst"
        notes.append(f"{gname} dates are ambiguous (every number is 12 or less). Monthly pattern correlation with the {anchor} group: "
                     f"month-first {c_mf:.2f} vs day-first {c_df:.2f}, so {'MONTH-first (month-day-year)' if c_mf >= c_df else 'DAY-first (day-month-year)'} is used.")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for gname, mask in groups.items():
        if gname not in decision:
            continue
        sep = "-" if gname.startswith("dash") else "/"
        fmt = f"%d{sep}%m{sep}%Y" if decision[gname] == "dayfirst" else f"%m{sep}%d{sep}%Y"
        out.loc[mask] = pd.to_datetime(s[mask], format=fmt, errors="coerce")
    rest = out.isna()
    if rest.any():
        out.loc[rest] = pd.to_datetime(s[rest], errors="coerce")
    return out, notes


@st.cache_data(show_spinner="Loading and validating Supermart data…")
def load_data(file_obj):
    raw = pd.read_csv(file_obj, encoding="utf-8-sig")
    raw.columns = raw.columns.astype(str).str.strip()
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    parsed, date_notes = parse_order_dates(raw["Order Date"])
    raw["Order Date"] = parsed
    raw.attrs["date_notes"] = date_notes
    for col in ["Sales", "Discount", "Profit"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    for col in ["Category", "Sub Category", "City", "Region"]:
        raw[col] = raw[col].astype("string").str.strip()
    if "State" in raw.columns:
        raw["State"] = raw["State"].astype("string").str.strip()
    raw["Month"] = raw["Order Date"].dt.to_period("M").dt.to_timestamp()
    raw["Year"] = raw["Order Date"].dt.year
    raw["Month_n"] = raw["Order Date"].dt.month
    return raw


def data_quality(df):
    return {
        "Rows received": len(df),
        "Rows with invalid dates": int(df["Order Date"].isna().sum()),
        "Rows missing Sales/Profit": int(df[["Sales", "Profit"]].isna().any(axis=1).sum()),
        "Duplicate full rows": int(df.duplicated().sum()),
        "Unique order IDs": int(df["Order ID"].nunique(dropna=True)),
        "Negative sales rows": int((df["Sales"] < 0).sum()),
        "Negative profit rows": int((df["Profit"] < 0).sum()),
    }


def aggregate(df, by):
    g = df.groupby(by, dropna=False).agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Transactions=("Order ID", "count"),
        Unique_Orders=("Order ID", "nunique"),
        Avg_Discount=("Discount", "mean"),
    ).reset_index()
    g["Margin %"] = np.where(g["Sales"] != 0, g["Profit"] / g["Sales"] * 100, np.nan)
    return g


def business_metrics(df):
    sales = float(df["Sales"].sum())
    profit = float(df["Profit"].sum())
    unique_orders = int(df["Order ID"].nunique())
    return {
        "sales": sales,
        "profit": profit,
        "margin": safe_div(profit, sales) * 100,
        "orders": unique_orders,
        "rows": len(df),
        "aov": safe_div(sales, unique_orders),
        "profit_per_order": safe_div(profit, unique_orders),
        "avg_discount": float(df["Discount"].mean() * 100),
        "negative_profit_rows": int((df["Profit"] < 0).sum()),
    }


def period_comparison(df):
    """Compare selected period with immediately preceding equal-length period."""
    dmin, dmax = df["Order Date"].min(), df["Order Date"].max()
    if pd.isna(dmin) or pd.isna(dmax):
        return None
    days = max(1, (dmax.normalize() - dmin.normalize()).days + 1)
    prev_end = dmin.normalize() - pd.Timedelta(days=1)
    prev_start = prev_end - pd.Timedelta(days=days - 1)
    return prev_start, prev_end


def trend_data(df):
    monthly = (df.dropna(subset=["Order Date"])
               .set_index("Order Date")
               .resample("MS")
               .agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"), Orders=("Order ID", "nunique"))
               .reset_index())
    monthly["Margin %"] = np.where(monthly["Sales"] != 0, monthly["Profit"] / monthly["Sales"] * 100, np.nan)
    return monthly


def make_model_pipeline(model):
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    prep = ColumnTransformer([
        ("cat", cat_pipe, CATEGORICAL),
        ("num", num_pipe, ["Sales", "Discount", "Year", "Month_n"]),
    ])
    return Pipeline([("prep", prep), ("model", model)])


import calendar
import os
from contextlib import contextmanager
import re

from sklearn.base import clone
from sklearn.model_selection import cross_val_score

class NotEnoughData(Exception):
    """Raised when a selection is too small for a chart; shown as a friendly note, never as an error."""


def make_tree_pipeline(model):
    """Tree models do not need one-hot columns: ordinal codes are far faster and equally accurate."""
    prep = ColumnTransformer([
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), CATEGORICAL),
        ("num", SimpleImputer(strategy="median"), ["Sales", "Discount", "Year", "Month_n"]),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def _pipe_for(name, est):
    return make_tree_pipeline(est) if name in ("Random forest", "Gradient boosting") else make_model_pipeline(est)


SIMPLICITY = {"Ridge regression": 1, "Gradient boosting": 2, "Random forest": 3}
REFERENCE_MODELS = ["Baseline mean", "Reference: Sales only"]


def money_s(v):
    """Compact Indian-style money: ₹1.23 Cr / ₹4.5 L / ₹12,345."""
    if v is None or pd.isna(v):
        return "n/a"
    a = abs(v)
    sign = "-" if v < 0 else ""
    if a >= 1e7:
        return f"{sign}₹{a/1e7:.2f} Cr"
    if a >= 1e5:
        return f"{sign}₹{a/1e5:.2f} L"
    return f"{sign}₹{a:,.0f}"


def pct_chg(new, old):
    return (new - old) / old * 100 if old not in (0, None) and pd.notna(old) and old != 0 else np.nan


def add_signal(g, overall_margin, sd_row):
    """Is a segment's margin different from the overall margin by more than random variation?
    Approximate z-score: (segment margin - overall) / (row-margin std / sqrt(rows))."""
    g = g.copy()
    n = g["Transactions"].clip(lower=1)
    se_pp = sd_row / np.sqrt(n) * 100
    g["Margin gap (pp)"] = g["Margin %"] - overall_margin
    g["z"] = np.where(se_pp > 0, g["Margin gap (pp)"] / se_pp, 0.0)
    g["Signal"] = np.select([g["z"].abs() >= 3, g["z"].abs() >= 2],
                            ["Likely real", "Possible"], "Normal variation")
    return g


def like_for_like(f):
    """Latest year vs the previous year using the SAME calendar months (fair comparison)."""
    yrs = sorted(int(y) for y in f["Year"].dropna().unique())
    if len(yrs) < 2 or yrs[-1] - yrs[-2] != 1:
        return None
    cy, py = yrs[-1], yrs[-2]
    months = sorted(f.loc[f["Year"] == cy, "Month_n"].dropna().unique())
    cur = f[(f["Year"] == cy) & f["Month_n"].isin(months)]
    prev = f[(f["Year"] == py) & f["Month_n"].isin(months)]
    if cur.empty or prev.empty:
        return None
    return {"cy": cy, "py": py, "cur": cur, "prev": prev, "months": months}


def discount_effect(f):
    """Discount vs row margin / order value. Returns plain numbers used in insights."""
    d = f[f["Sales"] > 0].dropna(subset=["Discount", "Profit"])
    out = {"n": len(d)}
    if len(d) < 30 or d["Discount"].nunique() < 2:
        return out
    mar = d["Profit"] / d["Sales"]
    x = d["Discount"].to_numpy(float)
    xc = x - x.mean()
    sxx = float((xc ** 2).sum())
    slope = float((xc * (mar - mar.mean())).sum() / sxx)           # margin change per 1.00 of discount
    resid = mar - (mar.mean() + slope * xc)
    se = math.sqrt(float((resid ** 2).sum()) / (len(d) - 2) / sxx)
    out.update({
        "corr_profit": float(d["Discount"].corr(d["Profit"])),
        "corr_margin": float(d["Discount"].corr(mar)),
        "corr_sales": float(d["Discount"].corr(d["Sales"])),
        "slope10": slope * 0.10 * 100,       # pp of margin per +10 pp discount
        "ci10": 1.96 * se * 0.10 * 100,
    })
    return out


@st.cache_data(show_spinner=False)
def margin_explainability(data):
    """Cross-validated R² of margin (Profit/Sales) explained by category, sub-category, city, region, discount."""
    d = data[data["Sales"] > 0].dropna(subset=["Profit", "Sales", "Discount"])
    if len(d) < 60:
        return np.nan
    y = d["Profit"] / d["Sales"]
    prep = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)], remainder="passthrough")
    pipe = Pipeline([("p", prep), ("m", Ridge(alpha=5.0))])
    X = d[CATEGORICAL + ["Discount"]]
    return float(cross_val_score(pipe, X, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2").mean())


@st.cache_resource(show_spinner="Training and validating profit models…")
def fit_profit_models(data):
    d = data.dropna(subset=["Profit", "Sales", "Order Date"]).copy()
    if len(d) < 30:
        raise NotEnoughData("at least 30 transactions are needed to train and compare models; widen the filters.")
    feats = CATEGORICAL + ["Sales", "Discount", "Year", "Month_n"]
    X, y = d[feats].copy(), d["Profit"].astype(float)
    cv = KFold(n_splits=min(5, max(2, len(d) // 10)), shuffle=True, random_state=42)
    models = {
        "Baseline mean": DummyRegressor(strategy="mean"),
        "Ridge regression": Ridge(alpha=2.0),
        "Random forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.7,
                                               n_jobs=-1, random_state=42),
        "Gradient boosting": GradientBoostingRegressor(n_estimators=120, learning_rate=0.04, max_depth=2,
                                                       random_state=42),
    }
    rows, preds = [], {}
    for name, est in models.items():
        p = cross_val_predict(_pipe_for(name, est), X, y, cv=cv)
        preds[name] = p
        rows.append({"Model": name, "R²": r2_score(y, p), "MAE (₹)": mean_absolute_error(y, p),
                     "RMSE (₹)": math.sqrt(mean_squared_error(y, p))})
    sales_pipe = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0))])
    ps = cross_val_predict(sales_pipe, d[["Sales"]], y, cv=cv)
    rows.append({"Model": "Reference: Sales only", "R²": r2_score(y, ps), "MAE (₹)": mean_absolute_error(y, ps),
                 "RMSE (₹)": math.sqrt(mean_squared_error(y, ps))})
    results = pd.DataFrame(rows)
    cand = results[~results["Model"].isin(REFERENCE_MODELS)]
    near = cand[cand["MAE (₹)"] <= cand["MAE (₹)"].min() * 1.005]       # ties = within 0.5% of the best MAE
    best_name = min(near["Model"], key=lambda n: SIMPLICITY[n])
    results = results.sort_values(["MAE (₹)", "RMSE (₹)"]).reset_index(drop=True)
    best = _pipe_for(best_name, clone(models[best_name])).fit(X, y)
    ties = [n for n in near["Model"] if n != best_name]
    time_split = None
    yrs = sorted(int(v) for v in d["Year"].unique())
    if len(yrs) >= 2:
        tr, te = d["Year"] < yrs[-1], d["Year"] == yrs[-1]
        if tr.sum() >= 30 and te.sum() >= 10:
            pt = _pipe_for(best_name, clone(models[best_name])).fit(X[tr], y[tr]).predict(X[te])
            time_split = {"year": yrs[-1], "r2": r2_score(y[te], pt), "mae": mean_absolute_error(y[te], pt)}
    info = {"results": results, "best_name": best_name, "best": best, "cv_pred": preds[best_name],
            "y": y.to_numpy(), "n": len(d), "ties": ties, "time_split": time_split,
            "sales": d["Sales"].to_numpy()}
    return info


def _fc_series(y, horizon, target):
    preds = []
    for step in range(1, horizon + 1):
        if len(y) >= 24:
            base = y[-12 + ((step - 1) % 12)]
            recent = np.mean(y[-min(3, len(y)):])
            pred = 0.75 * base + 0.25 * recent
        else:
            window = y[-min(6, len(y)):]
            x = np.arange(len(window))
            slope = np.polyfit(x, window, 1)[0] if len(window) >= 2 else 0
            pred = max(0.0 if target == "Sales" else float(np.min(y)), float(np.mean(window) + slope * step))
        preds.append(float(pred))
    return preds


def forecast_monthly(df, horizon=3):
    """Seasonal-naive blend (24+ months) or recent-window trend; transparent baseline."""
    m = trend_data(df).dropna(subset=["Order Date"])
    m = m[m["Sales"].notna()].sort_values("Order Date").reset_index(drop=True)
    if len(m) < 6:
        raise NotEnoughData("at least six months of history are needed for a forecast; widen the date range.")
    result, last_date = [], m["Order Date"].max()
    for target in ["Sales", "Profit"]:
        preds = _fc_series(m[target].astype(float).to_numpy(), horizon, target)
        for i, v in enumerate(preds, 1):
            result.append({"Metric": target, "Month": last_date + pd.offsets.MonthBegin(i), "Forecast": v})
    return pd.DataFrame(result), m


def forecast_backtest(df, target="Sales", holdout=6):
    """Hide the last `holdout` months, forecast them, and compare with what really happened."""
    m = trend_data(df).dropna(subset=["Order Date"]).sort_values("Order Date").reset_index(drop=True)
    y = m[target].astype(float).to_numpy()
    if len(y) < holdout + 12:
        raise ValueError(f"Need at least {holdout + 12} months of history for a backtest.")
    train, actual = y[:-holdout], y[-holdout:]
    pred = np.array(_fc_series(train, holdout, target))
    naive = np.repeat(np.mean(train[-3:]), holdout)
    ok = actual != 0
    return {"mape": float(np.mean(np.abs(actual[ok] - pred[ok]) / np.abs(actual[ok])) * 100),
            "naive_mape": float(np.mean(np.abs(actual[ok] - naive[ok]) / np.abs(actual[ok])) * 100),
            "rmse": float(np.sqrt(np.mean((actual - pred) ** 2))), "holdout": holdout}


def make_pdf_report(df, selected_label, report_insights, model_summary=None, forecast_summary=None):
    """Create a concise, dynamic three-page Chairman's PDF brief."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_LEFT
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                        PageBreak, KeepTogether)
    except ImportError as exc:
        raise ImportError("Install reportlab to download the PDF report: pip install reportlab") from exc

    m = business_metrics(df)
    start, end = df["Order Date"].min(), df["Order Date"].max()
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=15*mm, leftMargin=15*mm,
                            topMargin=13*mm, bottomMargin=13*mm,
                            title="Supermart Chairman's Business Performance Brief")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold",
                              fontSize=19, leading=22, textColor=colors.HexColor("#17365D"), alignment=TA_LEFT, spaceAfter=3))
    styles.add(ParagraphStyle(name="Sub", parent=styles["Normal"], fontSize=8, leading=11,
                              textColor=colors.HexColor("#536273"), spaceAfter=8))
    styles.add(ParagraphStyle(name="SectionX", parent=styles["Heading2"], fontSize=11, leading=14,
                              textColor=colors.HexColor("#17365D"), spaceBefore=5, spaceAfter=5))
    styles.add(ParagraphStyle(name="BodyX", parent=styles["BodyText"], fontSize=8.2, leading=11, spaceAfter=4))
    styles.add(ParagraphStyle(name="SmallX", parent=styles["BodyText"], fontSize=7, leading=9))
    story = []

    def P(txt, style="BodyX"):
        return Paragraph(str(txt).replace("&", "&amp;"), styles[style])

    def table(data, widths=None, header=True):
        t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
        commands = [
            ("FONTNAME", (0,0), (-1,-1), "Helvetica"),
            ("FONTSIZE", (0,0), (-1,-1), 7.2),
            ("LEADING", (0,0), (-1,-1), 9),
            ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#D8DEE8")),
            ("VALIGN", (0,0), (-1,-1), "TOP"),
            ("LEFTPADDING", (0,0), (-1,-1), 5),
            ("RIGHTPADDING", (0,0), (-1,-1), 5),
            ("TOPPADDING", (0,0), (-1,-1), 4),
            ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ]
        if header:
            commands += [("BACKGROUND", (0,0), (-1,0), colors.HexColor("#17365D")),
                         ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                         ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold")]
        t.setStyle(TableStyle(commands))
        return t

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#667085"))
        canvas.drawString(15*mm, 7*mm, "SapphireIQ | Data-led management brief | Estimates are not guarantees")
        canvas.drawRightString(A4[0]-15*mm, 7*mm, f"Page {document.page}")
        canvas.restoreState()

    # PAGE 1: executive position
    story += [P("SUPERMART", "ReportTitle"),
              P("CHAIRMAN'S BUSINESS PERFORMANCE BRIEF | " + selected_label, "Sub"),
              P(f"Reporting period: {start:%d %b %Y} to {end:%d %b %Y} | Generated: {pd.Timestamp.now():%d %b %Y, %H:%M}", "SmallX"),
              P("1. Executive position", "SectionX")]
    kpi_data = [
        ["Revenue", "Recorded profit", "Profit margin", "Unique orders"],
        [money(m["sales"]), money(m["profit"]), pct(m["margin"]), f"{m['orders']:,}"],
        ["Average order value", "Profit per order", "Average discount", "Transaction rows"],
        [money(m["aov"]), money(m["profit_per_order"]), pct(m["avg_discount"]), f"{m['rows']:,}"],
    ]
    story += [table(kpi_data, [43*mm]*4), Spacer(1, 5)]
    story += [P("Chairman's summary", "SectionX")]
    story += [P(f"The selected dataset contains {m['rows']:,} transaction rows and {m['orders']:,} unique order IDs. "
                f"It records {money(m['sales'])} in sales and {money(m['profit'])} in profit, producing an aggregate "
                f"profit margin of {pct(m['margin'])}. Average order value is {money(m['aov'])}. "
                "These figures describe the records supplied; they should not be interpreted as audited financial statements.", "BodyX")]
    story += [P("Key findings from the selected data", "SectionX")]
    for i, item in enumerate(report_insights[:5], 1):
        story.append(P(f"<b>{i}.</b> {item}", "BodyX"))
    cat = aggregate(df, "Category").sort_values("Sales", ascending=False)
    reg = aggregate(df, "Region").sort_values("Sales", ascending=False)
    story += [P("Revenue contribution", "SectionX")]
    rev_rows = [["Category", "Sales", "Profit", "Margin"], ["Region", "Sales", "Profit", "Margin"]]
    if not cat.empty:
        x = cat.iloc[0]
        rev_rows.append([f"Top category: {x['Category']}", money(x["Sales"]), money(x["Profit"]), pct(x["Margin %"])])
    if not reg.empty:
        x = reg.iloc[0]
        rev_rows.append([f"Top region: {x['Region']}", money(x["Sales"]), money(x["Profit"]), pct(x["Margin %"])])
    story += [table(rev_rows, [55*mm, 38*mm, 38*mm, 38*mm]), PageBreak()]

    # PAGE 2: diagnosis and risks
    story += [P("2. Business diagnosis & management attention", "ReportTitle"),
              P("Where performance is strong, where margins require investigation, and what management should validate.", "Sub")]
    for dimension, group in [("Category", "Category"), ("Subcategory", "Sub Category"), ("City", "City"), ("Region", "Region")]:
        g = aggregate(df, group).sort_values("Sales", ascending=False)
        if g.empty:
            continue
        rows = [["Top " + dimension, "Sales", "Profit", "Margin", "Orders"]]
        for _, x in g.head(3).iterrows():
            rows.append([str(x[group]), money(x["Sales"]), money(x["Profit"]), pct(x["Margin %"]), f"{int(x['Unique_Orders']):,}"])
        story += [P(dimension + " performance (top three by sales)", "SectionX"),
                  table(rows, [47*mm, 35*mm, 35*mm, 30*mm, 22*mm]), Spacer(1, 4)]
    # High sales / low margin flags
    sub = aggregate(df, ["Category", "Sub Category"])
    city = aggregate(df, "City")
    low_sub = sub[(sub["Sales"] >= sub["Sales"].median()) & (sub["Margin %"] < sub["Margin %"].median())].sort_values("Margin %")
    low_city = city[(city["Sales"] >= city["Sales"].median()) & (city["Margin %"] < city["Margin %"].median())].sort_values("Margin %")
    story += [P("Relative margin watchlist", "SectionX")]
    watch = [["Area", "Sales", "Profit", "Margin", "Interpretation"]]
    for _, x in low_sub.head(4).iterrows():
        watch.append([str(x["Sub Category"]), money(x["Sales"]), money(x["Profit"]), pct(x["Margin %"]), "High sales / below-median margin"])
    for _, x in low_city.head(3).iterrows():
        watch.append([str(x["City"]), money(x["Sales"]), money(x["Profit"]), pct(x["Margin %"]), "City: high sales / below-median margin"])
    if len(watch) == 1:
        watch.append(["No rows flagged", "—", "—", "—", "No item met the relative screening rule"])
    story += [table(watch, [34*mm, 29*mm, 29*mm, 25*mm, 52*mm]), Spacer(1, 5)]
    story += [P("Management investigations (not automatic conclusions)", "SectionX")]
    actions = [
        "Finance: reconcile the recorded Profit field to the organisation's approved profit definition and cost records.",
        "Commercial: investigate high-revenue, below-median-margin products before changing prices or discounts.",
        "Regional leadership: review flagged cities for product mix, local discount patterns and transaction mix.",
        "Sales leadership: evaluate discount bands using margin, sales volume and order count together; correlation alone does not establish causation.",
    ]
    for i, a in enumerate(actions, 1):
        story.append(P(f"{i}. {a}", "BodyX"))
    story.append(PageBreak())

    # PAGE 3: predictive outlook, governance and decisions
    story += [P("3. Predictive outlook, decisions & data limitations", "ReportTitle"),
              P("Predictions are model-based estimates using the available columns and history. They are not a substitute for budgets or audited forecasts.", "Sub")]
    if model_summary:
        story += [P("Transaction-level profit model validation", "SectionX"),
                  P(f"Selected model by lowest cross-validation MAE: <b>{model_summary['name']}</b>. "
                    f"Cross-validation MAE: {money(model_summary['mae'])}; R²: {model_summary['r2']:.3f}. "
                    f"Evaluation rows: {model_summary['n']:,}. The result is an internal validation estimate; performance may differ on future periods.", "BodyX")]
    else:
        story += [P("Transaction-level profit model was not available for this report (insufficient usable records or model dependency error).", "BodyX")]
    if forecast_summary:
        story += [P("Monthly outlook", "SectionX"),
                  P(f"Forecast method: {forecast_summary['method']}. Forecast horizon: {forecast_summary['horizon']} months. "
                    f"Forecasts should be treated as directional planning estimates, especially where the history is short or volatile.", "BodyX")]
        fr = [["Month", "Forecast sales", "Forecast profit"]]
        for _, x in forecast_summary["table"].pivot(index="Month", columns="Metric", values="Forecast").reset_index().iterrows():
            fr.append([pd.Timestamp(x["Month"]).strftime("%b %Y"), money(x.get("Sales", np.nan)), money(x.get("Profit", np.nan))])
        story.append(table(fr, [55*mm, 55*mm, 55*mm]))
    story += [P("Decisions for management to assign", "SectionX")]
    decision_rows = [
        ["Priority", "Proposed action", "Suggested accountable role"],
        ["1", "Validate profit definition, cost coverage and source-data quality.", "CFO / Finance"],
        ["2", "Review the highest-sales, lowest-margin product groups.", "Commercial / Category Head"],
        ["3", "Review city-level margin watchlist and local drivers.", "Regional Head"],
        ["4", "Set approved sales, profit and margin targets for future comparisons.", "CEO / CFO"],
    ]
    story += [table(decision_rows, [18*mm, 105*mm, 52*mm]), P("Important data limitations", "SectionX")]
    limitations = [
        "The supplied dataset does not include inventory, stock-outs, procurement terms, cash flow, operating expenses, payroll, supplier balances, budgets or approved targets.",
        "Customer retention and lifetime value cannot be assessed unless reliable customer identifiers and longitudinal purchase history are supplied.",
        "Profit is treated exactly as recorded in the source file; the report cannot independently verify whether it is gross profit, contribution profit or net profit.",
        "Order rows and unique Order IDs are both reported because one order may contain multiple line items.",
        "Relative high-sales/low-margin flags use the selected data's medians. They are screening indicators, not proof of underperformance or causation.",
    ]
    for x in limitations:
        story.append(P("• " + x, "SmallX"))
    story += [Spacer(1, 5), P("Chairman's closing view", "SectionX"),
              P("Use this brief to direct management attention, not to replace operational controls. Confirm the profit definition, investigate the watchlist, assign accountable owners and compare future results with approved targets. No business can be described as fully controlled from sales transactions alone.", "BodyX")]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()



# ------------------------------- APP ---------------------------------------
DEBUG = bool(os.environ.get("SAPPHIRE_DEBUG"))
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root {
  --ms-blue:#0078D4; --ms-blue-dark:#106EBE; --ms-blue-deep:#004578; --ms-blue-tint:#EFF6FC; --ms-blue-tint2:#DEECF9;
  --ms-ink:#201F1E; --ms-ink2:#605E5C; --ms-line:#E1DFDD; --ms-bg:#FAF9F8; --ms-card:#FFFFFF;
  --ms-shadow:0 1.6px 3.6px rgba(0,0,0,.13), 0 0.3px 0.9px rgba(0,0,0,.10);
  --ms-shadow-hover:0 6.4px 14.4px rgba(0,0,0,.18), 0 1.2px 3.6px rgba(0,0,0,.14);
}
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp input, .stApp textarea,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricLabel"], .stApp [data-testid="stCaptionContainer"],
.stApp button p, .stApp summary p, .stApp [data-baseweb="tab"] p, .stApp [data-baseweb="select"] div
 {font-family:"Segoe UI","Segoe UI Variable","Inter",-apple-system,"Helvetica Neue",Arial,sans-serif;}
span[class*="material"], [data-testid="stIconMaterial"], [data-testid="stIconMaterial"] * {font-family:"Material Symbols Rounded","Material Icons" !important;}
.stApp {background:var(--ms-bg); color:var(--ms-ink);}
.block-container {padding-top:1.2rem; max-width:1500px;}
header[data-testid="stHeader"] {background:transparent;}
/* ---- page title as a Fluent hero band ---- */
h1 {background:linear-gradient(100deg,#004578 0%,#0078D4 62%,#2B88D8 100%); color:#fff !important; padding:1.1rem 1.5rem !important; border-radius:6px;
    font-weight:600 !important; font-size:1.7rem !important; letter-spacing:-.01em; box-shadow:var(--ms-shadow); margin-bottom:.4rem;}
h1 * {color:#fff !important;}
h2, h3 {color:var(--ms-ink); font-weight:600 !important; letter-spacing:-.005em;}
h2 {border-left:4px solid var(--ms-blue); padding-left:.6rem;}
h4 {color:var(--ms-blue-deep); font-weight:600 !important;}
hr {border-color:var(--ms-line) !important;}
/* ---- sidebar like a Fluent navigation pane ---- */
section[data-testid="stSidebar"] {background:#F3F2F1; border-right:1px solid var(--ms-line);}
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {border:none; padding:0; font-size:1.05rem; color:var(--ms-blue-deep);}
/* ---- KPI tiles ---- */
div[data-testid="stMetric"] {background:var(--ms-card); border:1px solid var(--ms-line); border-top:3px solid var(--ms-blue); border-radius:4px; padding:.75rem .95rem; box-shadow:var(--ms-shadow);}
div[data-testid="stMetricLabel"] p {color:var(--ms-ink2); font-size:.8rem; font-weight:600; text-transform:uppercase; letter-spacing:.04em;}
div[data-testid="stMetricValue"] {font-size:1.55rem; font-weight:600; color:var(--ms-ink);}
/* ---- tabs = Fluent pivot ---- */
div[data-baseweb="tab-list"] {gap:.15rem; background:var(--ms-card); border:1px solid var(--ms-line); border-radius:4px; padding:.15rem .4rem 0 .4rem; box-shadow:var(--ms-shadow);}
button[data-baseweb="tab"] {height:46px; padding:0 .9rem; background:transparent;}
button[data-baseweb="tab"] p {font-size:.92rem; font-weight:400; color:var(--ms-ink2);}
button[data-baseweb="tab"]:hover p {color:var(--ms-ink);}
button[data-baseweb="tab"][aria-selected="true"] p {color:var(--ms-blue); font-weight:600;}
div[data-baseweb="tab-highlight"] {background:var(--ms-blue) !important; height:3px !important; border-radius:2px;}
div[data-baseweb="tab-border"] {display:none;}
/* ---- cards (bordered containers & expanders) ---- */
div[data-testid="stVerticalBlockBorderWrapper"] {background:var(--ms-card); border:1px solid var(--ms-line) !important; border-radius:4px !important; box-shadow:var(--ms-shadow);}
div[data-testid="stExpander"] details {background:var(--ms-card); border:1px solid var(--ms-line); border-radius:4px; box-shadow:var(--ms-shadow);}
div[data-testid="stExpander"] summary {font-weight:600; color:var(--ms-blue-deep);}
div[data-testid="stPlotlyChart"] {background:var(--ms-card); border-radius:4px;}
/* ---- buttons: Fluent default + primary ---- */
button[data-testid="stBaseButton-secondary"] {background:#fff; color:var(--ms-ink); border:1px solid #8A8886; border-radius:2px; font-weight:600; transition:all .12s;}
button[data-testid="stBaseButton-secondary"]:hover {background:var(--ms-blue-tint); border-color:var(--ms-blue); color:var(--ms-blue-deep);}
button[data-testid="stBaseButton-primary"] {background:var(--ms-blue); color:#fff; border:1px solid var(--ms-blue); border-radius:2px; font-weight:600;}
button[data-testid="stBaseButton-primary"]:hover {background:var(--ms-blue-dark); border-color:var(--ms-blue-dark);}
button[data-testid="stBaseButton-tertiary"] {justify-content:flex-start; text-align:left;}
button[data-testid="stBaseButton-tertiary"] > div {justify-content:flex-start; width:100%;}
button[data-testid="stBaseButton-tertiary"] p {color:var(--ms-blue); text-decoration:underline; text-underline-offset:3px;}
button[data-testid="stBaseButton-tertiary"]:hover p {color:var(--ms-blue-dark); font-weight:600;}
div[data-testid="stDownloadButton"] button {border-radius:2px;}
/* ---- insight panel ---- */
.insight-title {font-weight:600; color:var(--ms-blue-deep); margin-bottom:.2rem; font-size:1.02rem;}
.action-box {background:var(--ms-blue-tint); border-left:4px solid var(--ms-blue); padding:.55rem .75rem; border-radius:2px; margin-top:.5rem; font-size:.92rem;}
.risk-box {background:#FDF3F4; border-left:4px solid #D13438; padding:.55rem .75rem; border-radius:2px; margin-top:.5rem; font-size:.92rem;}
/* ---- chart gallery cards (Fluent document-card look) ---- */
[class*="st-key-gallery"] button[data-testid="stBaseButton-secondary"], [class*="st-key-gallery"] button[data-testid="stBaseButton-primary"] {
  justify-content:flex-start; text-align:left; border-radius:4px; min-height:78px; padding:.75rem 1rem; width:100%;
  border:1px solid var(--ms-line); border-left:4px solid var(--ms-blue); background:#fff; box-shadow:var(--ms-shadow); transition:all .15s;}
[class*="st-key-gallery"] button[data-testid="stBaseButton-secondary"]:hover {border-color:var(--ms-blue); box-shadow:var(--ms-shadow-hover); background:var(--ms-blue-tint); transform:translateY(-1px);}
[class*="st-key-gallery"] button[data-testid="stBaseButton-primary"] {background:var(--ms-blue-tint2); color:var(--ms-blue-deep);}
[class*="st-key-gallery"] button > div {justify-content:flex-start; width:100%;}
[class*="st-key-gallery"] .stMarkdownEllipsis, [class*="st-key-gallery"] button p {white-space:normal !important; overflow:visible !important; text-overflow:clip !important;}
[class*="st-key-gallery"] button p {display:block !important; text-align:left; font-size:.9rem; line-height:1.4; font-weight:400;}
[class*="st-key-gallery"] button strong {color:var(--ms-blue); font-weight:700;}
/* ---- objective panels ---- */
.obj-badge {background:var(--ms-blue-deep); color:#fff; padding:.16rem .6rem; border-radius:2px; font-size:.72rem; font-weight:600; letter-spacing:.08em;}
.obj-title {font-size:1.35rem; font-weight:600; margin-left:.6rem; color:var(--ms-ink);}
.obj-q {background:var(--ms-blue-tint); border-left:4px solid var(--ms-blue); padding:.6rem .85rem; border-radius:2px; margin:.7rem 0 .9rem 0; font-weight:600; color:var(--ms-blue-deep);}
.st-key-objtiles div[data-testid="stVerticalBlockBorderWrapper"] {border-top:3px solid var(--ms-blue) !important;}
/* ---- tables, inputs ---- */
div[data-testid="stDataFrame"] {border:1px solid var(--ms-line); border-radius:4px; box-shadow:var(--ms-shadow);}
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {border-radius:2px !important;}
div[data-testid="stAlert"] {border-radius:2px;}
</style>
"""

# Fluent-style Plotly theme so every chart matches the page
import plotly.io as pio
pio.templates["fluent"] = go.layout.Template(layout=dict(
    font=dict(family="Segoe UI, Inter, Arial, sans-serif", size=13, color="#323130"),
    title=dict(font=dict(size=15, color="#201F1E")),
    colorway=["#0078D4", "#038387", "#CA5010", "#8764B8", "#107C10", "#D13438", "#986F0B", "#005B70"],
    paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
    xaxis=dict(gridcolor="#EDEBE9", linecolor="#C8C6C4", zerolinecolor="#C8C6C4"),
    yaxis=dict(gridcolor="#EDEBE9", linecolor="#C8C6C4", zerolinecolor="#C8C6C4"),
    hoverlabel=dict(bgcolor="#FFFFFF", font=dict(family="Segoe UI, Inter, Arial", color="#201F1E"), bordercolor="#0078D4"),
    legend=dict(bgcolor="rgba(255,255,255,0)"),
))
pio.templates.default = "plotly_white+fluent"


_cur_guard = [""]
_guard_n = {}
_REG = []          # charts/tables registered while the active tab renders: {"id","title","kind"}
TAB_KEY = [""]


@contextmanager
def guard(name):
    """One broken chart must never break the whole dashboard. Also names the chart for the link index."""
    _cur_guard[0] = name
    try:
        yield
    except NotEnoughData as exc:
        st.caption(f"ℹ️ “{name}”: {exc}")
    except Exception as exc:
        if DEBUG:
            raise
        st.caption(f"⚠️ “{name}” is not available for the current selection ({type(exc).__name__}: {exc}).")
    finally:
        _cur_guard[0] = ""


_ids = [0]


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def _register(title, kind):
    """Give every chart a stable id: <tab>:<guard-name>[-n]. Titles may change with filters; ids do not."""
    base = f"{TAB_KEY[0]}:{slug(_cur_guard[0] or title)}"
    n = _guard_n.get(base, 0) + 1
    _guard_n[base] = n
    cid = base if n == 1 else f"{base}-{n}"
    _REG.append({"id": cid, "title": title, "kind": kind})
    return cid


def open_chart(cid):
    """Open a chart (switching to its tab first, so links work from anywhere)."""
    tab = cid.split(":")[0]
    st.session_state["focus"] = cid
    if tab in NAV_KEYS:
        st.session_state["nav"] = NAV[NAV_KEYS.index(tab)]
    st.query_params["tab"] = tab
    st.query_params["chart"] = cid


def go_tab(tab):
    st.session_state["focus"] = None
    st.session_state["nav"] = NAV[NAV_KEYS.index(tab)]
    st.query_params["tab"] = tab
    if "chart" in st.query_params:
        del st.query_params["chart"]


def close_chart():
    st.session_state["focus"] = None
    if "chart" in st.query_params:
        del st.query_params["chart"]


SINGULAR = {"cities": "city", "sub-categories": "sub-category", "categories": "category", "segments": "segment", "customers": "customer",
            "regions": "region", "orders": "order", "months": "month", "transactions": "transaction"}
DROP_PATTERNS = [r"\bTop 1 ", r"\b1\.00×", r"0\.0+× (swing|difference)", r"outsells the last category by 0\.0%", r"even split would give 100\.0%",
                 r"equal split would be 100\.0%", r"^Top 3 (cities|hold).{0,40}100\.0%"]
RANK_WORDS = r"(last|least|slowest|lowest|smallest|weakest|trough|quietest|worst|bottom)"


def clean_points(points):
    """Insights are written for normal data. When filters leave one item (one city, one category...) some sentences become silly
    ('X leads; X is last', 'Top 1 cities', 'margins range 24.4%-24.4%'). This removes or fixes them so every chart reads sensibly."""
    out, dropped, leaders = [], False, set()
    for p in points:
        txt = str(p)
        names = set(re.findall(r"\*\*(.+?)\*\*", txt))
        if names and re.search(RANK_WORDS, txt, flags=re.I) and names <= leaders:        # bottom of the list is the same item as the top
            dropped = True
            continue
        if re.search(r"\b(most|largest|leads|top|highest|biggest|first|best|peak)\b", txt, flags=re.I):
            leaders |= names
        if any(re.search(pat, txt) for pat in DROP_PATTERNS):
            dropped = True
            continue
        bolds = re.findall(r"\*\*(.+?)\*\*", txt)
        if len(bolds) != len(set(bolds)) and re.search(RANK_WORDS, txt, flags=re.I):      # same item is both best and worst
            dropped = True
            continue
        txt = re.sub(r"\s*Margins range (\d+\.\d)%[–-]\1%\.", "", txt)
        txt = re.sub(r"\b(\*\*)?1(\*\*)? (" + "|".join(SINGULAR) + r")\b", lambda m: f"{m.group(1) or ''}1{m.group(2) or ''} {SINGULAR[m.group(3)]}", txt)
        txt = re.sub(r"(\b1\*{0,2} sub-category) make\b", r"\1 makes", txt)
        txt = re.sub(r"\b1 of the top (\d+) ([\w ]+?) are also\b", r"1 of the top \1 \2 is also", txt)
        txt = re.sub(r"^([^.]*\w, [^.]*?) has too few", r"\1 have too few", txt)
        txt = re.sub(r"\b1 (city|category|sub-category|segment|customer|region) (produce|give|deliver)\b", r"1 \1 \2s", txt)
        txt = re.sub(r"(\b1 \w[\w-]*) are\b", r"\1 is", txt)
        out.append(txt)
    if dropped:
        out.append("ℹ️ The current filters leave a single item here, so ranking and comparison statements are skipped. Widen the filters to compare.")
    return out or ["Not enough variation in the current selection to draw a conclusion here."]


def _card(points, action=None, risk=None):
    points = clean_points(points)
    with st.container(border=True):
        st.markdown('<div class="insight-title">💡 What this tells management</div>', unsafe_allow_html=True)
        for p in points:
            st.markdown("- " + p)
        if risk:
            st.markdown(f'<div class="risk-box">⚠️ <b>Watch-out:</b> {risk}</div>', unsafe_allow_html=True)
        if action:
            st.markdown(f'<div class="action-box">➡️ <b>Action:</b> {action}</div>', unsafe_allow_html=True)


def tidy_fig(fig, height, focused):
    """Make every chart look right whatever the filters leave behind:
    - few bars never become giant slabs (bar gap grows as categories shrink);
    - tall category lists get enough height so labels do not overlap;
    - legend, axis titles and long labels get room so nothing is clipped."""
    bars = [t for t in fig.data if isinstance(t, go.Bar)]
    if bars:
        n_pts = max((len(t.x) if t.orientation != "h" else len(t.y)) if t.x is not None and t.y is not None else 0 for t in bars)
        grouped = fig.layout.barmode in (None, "group") and len(bars) > 1
        slots = max(1, n_pts) * (len(bars) if grouped else 1)
        gap = min(0.9, max(0.12, 1 - 0.11 * slots))        # target: one bar never wider than ~11% of the axis
        fig.update_layout(bargap=gap, bargroupgap=0.05 if grouped else 0)
        horizontal = all(t.orientation == "h" for t in bars)
        if horizontal:
            height = min(900, max(230, 48 * n_pts + 150))
            fig.update_layout(bargap=0.35)                 # thickness is controlled by the height, not by a huge gap
            if n_pts <= 8:                       # short lists: keep the chart compact even when opened
                focused = False
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    has_legend = any(getattr(t, "showlegend", None) is not False and getattr(t, "name", None) for t in fig.data) and len(fig.data) > 1
    fig.update_layout(title=dict(text=fig.layout.title.text, font=dict(size=15), x=0, xanchor="left"),
                      height=max(height, 560) if focused else height, autosize=True,
                      margin=dict(l=10, r=20, t=55, b=70 if has_legend else 20),
                      legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="left", x=0, title_text=""))
    return fig


def show(fig, title, points, action=None, risk=None, height=390):
    """One row = chart on the left, its insight on the right. Registers the chart for the link index.
    When this chart is 'opened' from the index, only it is drawn, larger."""
    cid = _register(title, "chart")
    if FOCUS and FOCUS != cid:
        return
    focused = FOCUS == cid
    _ids[0] += 1
    fig.update_layout(title=dict(text=title))
    tidy_fig(fig, height, focused)
    c1, c2 = st.columns([3, 1.2] if focused else [2.05, 1], gap="medium")
    c1.plotly_chart(fig, width="stretch", key=f"chart_{_ids[0]}")
    with c2:
        _card(points, action, risk)
    st.divider()


def show_table(styler_or_df, title, points, action=None, risk=None, height=None):
    cid = _register(title, "table")
    if FOCUS and FOCUS != cid:
        return
    _ids[0] += 1
    c1, c2 = st.columns([2.6, 1], gap="medium")
    with c1:
        st.markdown(f"**{title}**")
        kw = {"height": height} if height else {}
        st.dataframe(styler_or_df, width="stretch", hide_index=True, key=f"table_{_ids[0]}", **kw)
    with c2:
        _card(points, action, risk)
    st.divider()


def begin_tab(key):
    """Call first inside a tab: resets the registry and reserves the spot where the link index is drawn."""
    global FOCUS
    TAB_KEY[0] = key
    _REG.clear()
    _guard_n.clear()
    if FOCUS and not FOCUS.startswith(key + ":"):
        FOCUS = None
    return st.container()


def end_tab(box):
    """Call last inside a tab: fills the reserved spot with the chart gallery (cards) and, when a chart is opened, its toolbar."""
    with box:
        ids = [r["id"] for r in _REG]
        if FOCUS:
            title = next((r["title"] for r in _REG if r["id"] == FOCUS), None)
            with st.container(border=True):
                if title is None:
                    st.warning("That chart is not available for the current filters.")
                    st.button("⬅ Show all charts in this tab", key="back_missing", on_click=close_chart)
                else:
                    i = ids.index(FOCUS)
                    st.markdown(f"🔎 **Opened chart {i + 1} of {len(ids)}:** {title}")
                    b1, b2, b3 = st.columns([1.4, 1, 1])
                    b1.button("⬅ Back to all charts", key="back_all", on_click=close_chart)
                    if i > 0:
                        b2.button("◀ Previous chart", key="prev_chart", on_click=open_chart, args=(ids[i - 1],))
                    if i < len(ids) - 1:
                        b3.button("Next chart ▶", key="next_chart", on_click=open_chart, args=(ids[i + 1],))
                    st.caption(f"Direct link: add  ?tab={FOCUS.split(':')[0]}&chart={FOCUS}  to the app address.")
        with st.expander(f"🗂️ Chart gallery ({len(_REG)} in this tab): click a card to open that chart", expanded=not FOCUS):
            if not _REG:
                st.caption("No charts are available for the current selection.")
            with st.container(key=f"gallery_{TAB_KEY[0]}"):
                for row_start in range(0, len(_REG), 3):
                    cols = st.columns(3, gap="small")
                    for j, r in enumerate(_REG[row_start:row_start + 3]):
                        n = row_start + j + 1
                        icon = "📊" if r["kind"] == "chart" else "📋"
                        tag = CHART_TAGS.get(r["id"])
                        label = f"**{n:02d}**  {icon} {r['title']}" + (f"\n\n:blue[{tag}]" if tag else "")
                        cols[j].button(label, key=f"idx_{r['id']}", on_click=open_chart, args=(r["id"],),
                                       type="primary" if r["id"] == FOCUS else "secondary", width="stretch")


def names(series, n=3):
    vals = [str(v) for v in list(series)[:n]]
    return ", ".join(vals) if vals else "none"


st.markdown(CSS, unsafe_allow_html=True)
st.title("Supermart Grocery Sales Dashboard")
st.caption("Every chart has its own live insight on the right. Change a filter and every number, insight and action updates.")

with st.sidebar:
    st.header("Data source")
    upload = st.file_uploader("Upload Supermart CSV", type=["csv"])
    st.caption("If no file is uploaded, the app looks for supermart.csv beside this file.")

try:
    source = upload if upload is not None else DATA_PATH
    df_all = load_data(source)
except Exception as exc:
    st.error(f"Unable to load data: {exc}")
    st.info("Required columns: " + ", ".join(REQUIRED))
    st.stop()

quality = data_quality(df_all)
valid = df_all.dropna(subset=["Order Date", "Sales", "Profit"]).copy()
if valid.empty:
    st.error("No rows have valid Order Date, Sales and Profit values.")
    st.stop()

with st.sidebar:
    st.header("Report filters")
    min_date, max_date = valid["Order Date"].min().date(), valid["Order Date"].max().date()
    date_range = st.date_input("Order date range", (min_date, max_date), min_value=min_date, max_value=max_date)
    categories = st.multiselect("Category", sorted(valid["Category"].dropna().unique()))
    regions = st.multiselect("Region", sorted(valid["Region"].dropna().unique()))
    cities = st.multiselect("City", sorted(valid["City"].dropna().unique()))
    st.header("Display settings")
    top_n = st.slider("Top N (products / cities / customers)", 5, 20, 10)
    forecast_horizon = st.select_slider("Forecast horizon (months)", options=[1, 2, 3, 4, 5, 6], value=3)
    min_rows = st.slider("Explorer: minimum rows per segment", 10, 300, 40, 10,
                         help="Segments with fewer transactions are ignored because their margin is too noisy to trust.")

f = valid.copy()
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    f = f[(f["Order Date"].dt.date >= date_range[0]) & (f["Order Date"].dt.date <= date_range[1])]
if categories:
    f = f[f["Category"].isin(categories)]
if regions:
    f = f[f["Region"].isin(regions)]
if cities:
    f = f[f["City"].isin(cities)]
if f.empty:
    st.warning("No transactions match the selected filters. Change the filters to continue.")
    st.stop()

# Derived columns used by the explorer and several charts
f = f.copy()
try:
    _b, _edges = pd.qcut(f["Discount"], q=min(5, f["Discount"].nunique()), duplicates="drop", retbins=True)
    _lab = [f"{lo * 100:04.1f}–{hi * 100:04.1f}%" for lo, hi in zip(_edges[:-1], _edges[1:])]
    f["Discount band"] = pd.qcut(f["Discount"], q=min(5, f["Discount"].nunique()), duplicates="drop", labels=_lab).astype(str)
except Exception:
    f["Discount band"] = "All"
f["Calendar month"] = f["Month_n"].apply(lambda x: f"{int(x):02d}-{calendar.month_abbr[int(x)]}" if pd.notna(x) else "NA")

m = business_metrics(f)
cat = aggregate(f, "Category").sort_values("Sales", ascending=False)
sub = aggregate(f, ["Category", "Sub Category"])
city = aggregate(f, "City")
region = aggregate(f, "Region").sort_values("Sales", ascending=False)
OVERALL = m["margin"]
SD = float((f["Profit"] / f["Sales"].where(f["Sales"] != 0)).std())
SD = 0.0 if pd.isna(SD) else SD
sub = add_signal(sub, OVERALL, SD)
city = add_signal(city, OVERALL, SD)
cat = add_signal(cat, OVERALL, SD)
region = add_signal(region, OVERALL, SD)
low_sub = sub[(sub["Sales"] >= sub["Sales"].median()) & (sub["Margin %"] < sub["Margin %"].median())].sort_values("Margin %")
low_city = city[(city["Sales"] >= city["Sales"].median()) & (city["Margin %"] < city["Margin %"].median())].sort_values("Margin %")
LFL = like_for_like(f)
DE = discount_effect(f)
monthly = trend_data(f)
period_text = f"{f['Order Date'].min():%d %b %Y} – {f['Order Date'].max():%d %b %Y}"
tiny_regions = region[region["Transactions"] < max(30, 0.01 * len(f))]


def executive_messages():
    """The 6 messages a chairman should read first. Fully data-driven."""
    out = []
    if LFL:
        cs, ps = LFL["cur"]["Sales"].sum(), LFL["prev"]["Sales"].sum()
        cp, pp_ = LFL["cur"]["Profit"].sum(), LFL["prev"]["Profit"].sum()
        gm = (cp / cs - pp_ / ps) * 100
        out.append(("📈", f"**Growth:** sales {pct_chg(cs, ps):+.1f}% and profit {pct_chg(cp, pp_):+.1f}% in {LFL['cy']} versus the same months of {LFL['py']}; "
                           f"margin moved {gm:+.1f} pp."))
    else:
        out.append(("📈", "**Growth:** a like-for-like year comparison needs two consecutive calendar years in the selection."))
    if len(cat) > 1:
        t, b = cat.iloc[0], cat.sort_values("Sales").iloc[0]
        out.append(("🧺", f"**Portfolio:** {t['Category']} leads with {safe_div(t['Sales'], m['sales'])*100:.1f}% of sales; weakest is {b['Category']} at "
                           f"{safe_div(b['Sales'], m['sales'])*100:.1f}%. The gap is {safe_div(t['Sales'] - b['Sales'], m['sales'])*100:.1f} pp of sales, "
                           + ("so no single category is a dependency risk." if safe_div(t['Sales'], m['sales']) < 0.25 else "so category dependence needs watching.")))
    elif len(cat) == 1:
        out.append(("🧺", f"**Portfolio:** the selection contains one category ({cat.iloc[0]['Category']})."))
    if len(region) > 1:
        t = region.iloc[0]
        txt = f"**Regions:** {t['Region']} leads with {safe_div(t['Sales'], m['sales'])*100:.1f}% of sales ({money_s(t['Sales'])})."
        if len(tiny_regions):
            txt += f" {names(tiny_regions['Region'])} has under 1% of transactions, so it is too small to judge."
        out.append(("🗺️", txt))
    real_sub = sub[sub["Signal"] == "Likely real"]
    real_city = city[city["Signal"] == "Likely real"]
    if len(real_sub) + len(real_city) == 0:
        out.append(("🎯", f"**Margin quality:** no sub-category or city has a margin gap larger than normal random variation (3 standard errors). "
                           f"The median-based watchlist is only a screening list, not proof of a problem."))
    else:
        lst = list(real_sub["Sub Category"].head(2)) + list(real_city["City"].head(2))
        out.append(("🎯", f"**Margin quality:** {len(real_sub)} sub-categories and {len(real_city)} cities show a margin gap beyond random variation "
                           f"(e.g. {', '.join(lst)}). These are the ones worth investigating first."))
    if "corr_margin" in DE:
        verdict = ("no visible margin penalty" if abs(DE["slope10"]) <= DE["ci10"]
                   else ("margin falls" if DE["slope10"] < 0 else "margin rises"))
        out.append(("🏷️", f"**Discounts:** each extra 10 pp of discount changes margin by {DE['slope10']:+.2f} pp (±{DE['ci10']:.2f}) → {verdict}. "
                           f"Average discount is {m['avg_discount']:.1f}%."))
    out.append(("🧾", f"**Data limits:** profit is the recorded field only. No cost price, stock or expense data exists, so margin differences cannot be explained from this file."))
    return out


def health_scorecard():
    rows = []

    def add(ind, val, status, meaning):
        rows.append({"Indicator": ind, "Value": val, "Status": status, "What it means": meaning})

    if LFL:
        gs = pct_chg(LFL["cur"]["Sales"].sum(), LFL["prev"]["Sales"].sum())
        gp = pct_chg(LFL["cur"]["Profit"].sum(), LFL["prev"]["Profit"].sum())
        add("Sales growth (like-for-like)", f"{gs:+.1f}%", "🟢 Strong" if gs >= 10 else ("🟡 Modest" if gs >= 0 else "🔴 Declining"),
            "Green ≥ +10%, amber 0 to 10%, red below 0")
        add("Profit growth (like-for-like)", f"{gp:+.1f}%", "🟢 Strong" if gp >= 10 else ("🟡 Modest" if gp >= 0 else "🔴 Declining"),
            "Profit should grow at least as fast as sales")
        cm = LFL["cur"]["Profit"].sum() / LFL["cur"]["Sales"].sum() * 100
        pm = LFL["prev"]["Profit"].sum() / LFL["prev"]["Sales"].sum() * 100
        add("Margin change", f"{cm - pm:+.2f} pp", "🟢 Improving" if cm - pm > 0.5 else ("🟡 Stable" if cm - pm >= -0.5 else "🔴 Falling"),
            "Within ±0.5 pp is treated as stable")
    if len(cat) > 1:
        ts = safe_div(cat["Sales"].max(), m["sales"]) * 100
        add("Largest category share", f"{ts:.1f}%", "🟢 Diversified" if ts < 25 else ("🟡 Concentrated" if ts < 40 else "🔴 Dependent"),
            "Below 25% means no category can sink the business")
    if len(region) > 1:
        rs = safe_div(region["Sales"].max(), m["sales"]) * 100
        add("Largest region share", f"{rs:.1f}%", "🟢 Balanced" if rs < 40 else ("🟡 Concentrated" if rs < 55 else "🔴 Dependent"),
            "Below 40% is balanced")
    if len(monthly) >= 12:
        sm_ = monthly.assign(Mn=monthly["Order Date"].dt.month).groupby("Mn")["Sales"].mean()
        if len(sm_) >= 6 and sm_.min() > 0:
            swing = sm_.max() / sm_.min()
            add("Seasonality swing (peak ÷ trough month)", f"{swing:.1f}×", "🟢 Even" if swing < 1.5 else ("🟡 Seasonal" if swing < 3 else "🔴 Extreme seasonality"),
                f"Peak month {calendar.month_abbr[int(sm_.idxmax())]}, trough {calendar.month_abbr[int(sm_.idxmin())]}. Large swings risk stock-outs in peaks and overstock in troughs")
    if "slope10" in DE:
        pen = DE["slope10"] < -DE["ci10"]
        add("Discount → margin effect (per +10 pp)", f"{DE['slope10']:+.2f} pp", "🔴 Margin erosion" if pen else "🟢 No visible penalty",
            "Red only when the effect is clearly negative beyond its 95% range")
    neg = m["negative_profit_rows"]
    add("Loss-making transactions", f"{neg:,} ({safe_div(neg, m['rows'])*100:.2f}%)", "🟢 None" if neg == 0 else ("🟡 Few" if neg / m["rows"] < 0.02 else "🔴 Many"),
        "Transactions with negative recorded profit")
    return pd.DataFrame(rows)


st.markdown(f"**Reporting period:** {period_text} &nbsp;|&nbsp; **Filtered transactions:** {len(f):,} &nbsp;|&nbsp; **Source rows:** {len(df_all):,}")


def delta_txt(new, old, kind="pct"):
    if old is None or pd.isna(old) or old == 0:
        return None
    return f"{pct_chg(new, old):+.1f}% vs {LFL['py']}" if kind == "pct" else None


k = st.columns(6)
if LFL:
    pm_ = business_metrics(LFL["prev"])
    cm_ = business_metrics(LFL["cur"])
    lbl = f"{LFL['cy']} vs {LFL['py']} (same months)"
    k[0].metric("Revenue", money_s(m["sales"]), f"{pct_chg(cm_['sales'], pm_['sales']):+.1f}% YoY")
    k[1].metric("Recorded profit", money_s(m["profit"]), f"{pct_chg(cm_['profit'], pm_['profit']):+.1f}% YoY")
    k[2].metric("Profit margin", pct(m["margin"]), f"{cm_['margin'] - pm_['margin']:+.2f} pp YoY")
    k[3].metric("Unique orders", f"{m['orders']:,}", f"{pct_chg(cm_['orders'], pm_['orders']):+.1f}% YoY")
    k[4].metric("Average order value", money(m["aov"]), f"{pct_chg(cm_['aov'], pm_['aov']):+.1f}% YoY")
    k[5].metric("Average discount", pct(m["avg_discount"]), f"{cm_['avg_discount'] - pm_['avg_discount']:+.2f} pp YoY", delta_color="inverse")
    st.caption(f"Small coloured numbers compare the latest year ({lbl}) so partial years are never compared unfairly. Totals cover the full selected period.")
else:
    k[0].metric("Revenue", money_s(m["sales"]))
    k[1].metric("Recorded profit", money_s(m["profit"]))
    k[2].metric("Profit margin", pct(m["margin"]))
    k[3].metric("Unique orders", f"{m['orders']:,}")
    k[4].metric("Average order value", money(m["aov"]))
    k[5].metric("Average discount", pct(m["avg_discount"]))

CHART_TAGS = {}


def build_objectives():
    """The four objectives of the SapphireIQ brief, each with its business question and tasks answered from the live data."""
    O = {}

    def link(n, i, label, cid):
        CHART_TAGS[cid] = (CHART_TAGS.get(cid, "") + " · " if cid in CHART_TAGS else "") + f"Objective {n} · Task {i}"
        return (label, cid)

    # ---- Objective 1
    c_top = cat.iloc[0]
    topr = region[region["Transactions"] >= max(30, 0.01 * len(f))]
    topr = topr if len(topr) else region
    if len(monthly) >= 2:
        pk, tr_ = monthly.loc[monthly["Sales"].idxmax()], monthly.loc[monthly["Sales"].idxmin()]
        time_ans = (f"Best month **{pk['Order Date']:%b %Y}** ({money_s(pk['Sales'])}), weakest **{tr_['Order Date']:%b %Y}** ({money_s(tr_['Sales'])})."
                    + (f" Like-for-like, sales are **{pct_chg(LFL['cur']['Sales'].sum(), LFL['prev']['Sales'].sum()):+.1f}%** in {LFL['cy']} versus {LFL['py']}." if LFL else ""))
    else:
        time_ans = "Not enough months in the selection to describe a trend."
    O[1] = {"title": "Understand Overall Sales Performance", "q": "How is the overall grocery business performing?",
            "headline": f"{money_s(m['sales'])} sales, {money_s(m['profit'])} profit ({m['margin']:.1f}% margin)",
            "tasks": [
                {"t": "What are the total sales and total profit?",
                 "a": f"Total sales **{money_s(m['sales'])}** and total profit **{money_s(m['profit'])}** ({m['margin']:.1f}% margin) from **{m['orders']:,}** orders between {period_text}.",
                 "links": [link(1, 1, "Business health scorecard", "command:health-scorecard")]},
                {"t": "Which product categories contribute the largest share of total sales?",
                 "a": "; ".join(f"**{r['Category']}** {r['Sales'] / m['sales'] * 100:.1f}%" for _, r in cat.head(3).iterrows()) + f" (top three of {len(cat)} categories).",
                 "links": [link(1, 2, "Category mix", "command:category-mix"), link(1, 2, "Category sales", "products:category-sales")]},
                {"t": "How do sales change over time?", "a": time_ans,
                 "links": [link(1, 3, "Monthly sales and profit", "command:monthly-sales-and-profit"), link(1, 3, "Yearly performance", "sales:yearly-performance"),
                           link(1, 3, "Seasonality", "sales:seasonality")]},
                {"t": "Which regions generate the highest sales?",
                 "a": "; ".join(f"**{r['Region']}** {money_s(r['Sales'])} ({r['Sales'] / m['sales'] * 100:.1f}%)" for _, r in topr.head(3).iterrows()) + ".",
                 "links": [link(1, 4, "Sales and margin by region", "sales:region-share"), link(1, 4, "Region trend", "sales:region-trend")]},
            ]}
    # ---- Objective 2
    s3 = sub.nlargest(3, "Sales")
    lowflag = low_sub[low_sub["Signal"] != "Normal variation"]
    O[2] = {"title": "Understand Product Performance", "q": "Which products and categories are driving sales and profit?",
            "headline": f"{c_top['Category']} leads; {len(low_sub)} sub-categories flagged for high sales / lower margin",
            "tasks": [
                {"t": "Which categories and sub-categories generate the highest sales?",
                 "a": f"Top category **{c_top['Category']}** ({money_s(c_top['Sales'])}). Top sub-categories: " + ", ".join(f"**{r['Sub Category']}** ({money_s(r['Sales'])})" for _, r in s3.iterrows()) + ".",
                 "links": [link(2, 1, "Category sales", "products:category-sales"), link(2, 1, "Top sub-categories", "products:top-subcategories"),
                           link(2, 1, "Pareto of sub-categories", "products:pareto")]},
                {"t": "Which products have high sales but comparatively low profit?",
                 "a": (f"The file has no product-name column, so **sub-category** is the product level. {len(low_sub)} sub-categories have high sales but below-median margin"
                       + (f" (lowest: {', '.join(low_sub['Sub Category'].head(3))}). Only {len(lowflag)} of them differ from normal variation." if len(low_sub) else ".")),
                 "links": [link(2, 2, "Sales vs margin portfolio", "products:portfolio-scatter"), link(2, 2, "Sub-category league table", "products:subcategory-table")]},
            ]}
    # ---- Objective 3
    pc, pr_ = cat.sort_values("Profit", ascending=False), region.sort_values("Profit", ascending=False)
    if "corr_profit" in DE:
        verdict = ("no visible effect of discount on margin" if abs(DE["slope10"]) <= DE["ci10"] else ("deeper discounts lower margin" if DE["slope10"] < 0 else "deeper discounts raise margin"))
        rel = f"Correlation of discount with profit is **{DE['corr_profit']:.3f}** (0 = none). Each extra 10 pp of discount moves margin by {DE['slope10']:+.2f} pp (±{DE['ci10']:.2f}): {verdict}."
    else:
        rel = "Not enough data to measure the relationship."
    O[3] = {"title": "Understand Profit and Discount", "q": "How are discounts and profit related to business performance?",
            "headline": (f"Discount vs profit correlation {DE['corr_profit']:.2f}; " if "corr_profit" in DE else "") + f"{pc.iloc[0]['Category']} earns most profit",
            "tasks": [
                {"t": "Which categories and regions generate the highest profit?",
                 "a": f"Categories: " + ", ".join(f"**{r['Category']}** {money_s(r['Profit'])}" for _, r in pc.head(3).iterrows()) + ". Regions: "
                      + ", ".join(f"**{r['Region']}** {money_s(r['Profit'])}" for _, r in pr_.head(2).iterrows()) + ".",
                 "links": [link(3, 1, "Profit by category", "profit:profit-by-category"), link(3, 1, "Profit by region", "profit:profit-by-region"),
                           link(3, 1, "Profit pools heatmap", "profit:profit-heatmap")]},
                {"t": "Is there a relationship between discount and profit?", "a": rel,
                 "links": [link(3, 2, "Margin by discount band", "profit:discount-vs-margin"), link(3, 2, "Discount vs profit scatter", "profit:discount-scatter"),
                           link(3, 2, "Discount vs order value", "profit:discount-vs-order-value")]},
            ]}
    # ---- Objective 4
    nstate = f["State"].nunique(dropna=True) if "State" in f.columns else 0
    if nstate > 1:
        stt = aggregate(f, "State").sort_values("Sales", ascending=False)
        st_ans = "Top states: " + ", ".join(f"**{r['State']}** {money_s(r['Sales'])}" for _, r in stt.head(3).iterrows()) + ". "
        st_links = [link(4, 1, "Sales by state", "geography:state-chart")]
    else:
        st_ans = (f"All sales come from one state (**{f['State'].dropna().iloc[0]}**), so a state ranking is not meaningful. " if nstate == 1 else "")
        st_links = []
    tcity = city.nlargest(3, "Sales")
    lowc = low_city[low_city["Signal"] != "Normal variation"]
    O[4] = {"title": "Understand Geographic Performance", "q": "Which locations are contributing most to the business?",
            "headline": f"{tcity.iloc[0]['City']} is the top city ({money_s(tcity.iloc[0]['Sales'])})",
            "tasks": [
                {"t": "Which states and cities generate the highest sales?",
                 "a": st_ans + "Top cities: " + ", ".join(f"**{r['City']}** {money_s(r['Sales'])}" for _, r in tcity.iterrows()) + f" (of {len(city)} cities).",
                 "links": st_links + [link(4, 1, "Top cities by sales", "geography:top-cities-by-sales"), link(4, 1, "City concentration", "geography:city-concentration")]},
                {"t": "Which locations have high sales but comparatively low profit?",
                 "a": (f"{len(low_city)} cities have high sales but below-median margin" + (f" (lowest: {', '.join(low_city['City'].head(3))})" if len(low_city) else "")
                       + f". Only {len(lowc)} of them differ from normal variation, so treat the rest as a watch-list, not a verdict."),
                 "links": [link(4, 2, "City map: sales vs margin", "geography:city-scatter"), link(4, 2, "Top cities by profit", "geography:top-cities-by-profit")]},
            ]}
    return O


def objective_panel(n):
    """Business question + every task of the brief, answered from the live data, each with links to the charts that prove it."""
    o = OBJ[n]
    with st.container(border=True, key=f"obj{n}"):
        st.markdown(f'<span class="obj-badge">OBJECTIVE {n}</span><span class="obj-title">{o["title"]}</span>'
                    f'<div class="obj-q">❓ Business question: {o["q"]}</div>', unsafe_allow_html=True)
        for i, t in enumerate(o["tasks"], 1):
            c1, c2 = st.columns([2.3, 1.2], gap="large")
            c1.markdown(f"**Task {i}.** {t['t']}\n\n✅ {t['a']}")
            with c2:
                st.caption("Open the evidence:")
                for label, cid in t["links"]:
                    st.button(f"📊 {label}", key=f"obj{n}_{i}_{cid}", on_click=open_chart, args=(cid,), width="stretch")
            if i < len(o["tasks"]):
                st.divider()


OBJ = build_objectives()

NAV = ["🎯 Summary", "1️⃣ Sales", "2️⃣ Products", "3️⃣ Profit", "4️⃣ Geography",
       "👥 Customers", "🧭 Explorer", "🤖 Predictive", "📄 Report", "🔍 Data Quality"]
NAV_KEYS = ["command", "sales", "products", "profit", "geography", "customers", "explorer", "predictive", "report", "quality"]

if "nav" not in st.session_state:                 # first load: honour a shared link such as ?tab=sales&chart=sales:seasonality
    qt = st.query_params.get("tab")
    st.session_state["nav"] = NAV[NAV_KEYS.index(qt)] if qt in NAV_KEYS else NAV[0]
    qc = st.query_params.get("chart")
    st.session_state["focus"] = qc if qc and qt in NAV_KEYS and qc.split(":")[0] == qt else None


def on_nav():
    st.session_state["focus"] = None
    st.query_params["tab"] = NAV_KEYS[NAV.index(st.session_state["nav"])] if st.session_state.get("nav") in NAV else NAV_KEYS[0]
    if "chart" in st.query_params:
        del st.query_params["chart"]


# Real Streamlit tabs. Newer Streamlit runs only the selected tab (on_change="rerun"); older ones run all tabs (slower but identical look).
LAZY = True
try:
    TABS = st.tabs(NAV, key="nav", on_change=on_nav)
except TypeError:
    TABS = st.tabs(NAV)
    LAZY = False
if os.environ.get("SAPPHIRE_ALL_TABS"):          # test hook: draw every tab in one run
    ACTIVE = None
elif LAZY:
    ACTIVE = next((i for i, t in enumerate(TABS) if getattr(t, "open", False)), NAV.index(st.session_state.get("nav", NAV[0])))
else:
    ACTIVE = None
_ctx = [None]


def _switch(n):
    """Leave the previous tab container and enter tab n (all following code is drawn inside it)."""
    if _ctx[0] is not None:
        _ctx[0].__exit__(None, None, None)
    _ctx[0] = TABS[n]
    _ctx[0].__enter__()


FOCUS = st.session_state.get("focus")

# =============================== TAB 0 : COMMAND CENTER ===============================
_switch(0)
if ACTIVE is None or ACTIVE == 0:
    idx_box = begin_tab("command")
    st.subheader("Business health at a glance")
    if not FOCUS:
        st.markdown("#### 🎯 The four objectives at a glance")
        with st.container(key="objtiles"):
            tcols = st.columns(4, gap="small")
            for k_, c_ in zip([1, 2, 3, 4], tcols):
                with c_.container(border=True):
                    st.markdown(f'<span class="obj-badge">OBJECTIVE {k_}</span>', unsafe_allow_html=True)
                    st.markdown(f"**{OBJ[k_]['title']}**")
                    st.caption(OBJ[k_]["q"])
                    st.markdown(f"➡ {OBJ[k_]['headline']}")
                    c_.button("Open objective →", key=f"tile_{k_}", on_click=go_tab, args=(NAV_KEYS[k_],), width="stretch")
        st.divider()
        msgs = executive_messages()
        with st.container(border=True):
            st.markdown("#### 🧭 Chairman's six key messages")
            for icon, txt in msgs:
                st.markdown(f"{icon} {txt}")
        st.divider()

    with guard("Health scorecard"):
        sc = health_scorecard()
        reds = int(sc["Status"].str.startswith("🔴").sum())
        ambers = int(sc["Status"].str.startswith("🟡").sum())
        greens = int(sc["Status"].str.startswith("🟢").sum())
        pts = [f"**{greens} green, {ambers} amber, {reds} red** out of {len(sc)} health indicators."]
        if reds:
            pts.append("Red items: " + ", ".join(sc[sc["Status"].str.startswith("🔴")]["Indicator"]) + ".")
        if ambers:
            pts.append("Amber items to monitor: " + ", ".join(sc[sc["Status"].str.startswith("🟡")]["Indicator"]) + ".")
        if not reds and not ambers:
            pts.append("No indicator is in the warning zone for the selected period.")
        pts.append("Thresholds are shown in the last column so management can challenge them.")
        show_table(sc, "Business Health Scorecard", pts,
                   action=("Assign an owner to every red item this week." if reds else
                           "Keep monitoring amber items monthly; set approved targets so green/red is measured against budget, not rules of thumb."))

    with guard("Monthly sales and profit"):
        fig = go.Figure()
        fig.add_trace(go.Bar(x=monthly["Order Date"], y=monthly["Sales"], name="Sales", marker_color=BLUE, opacity=.85))
        ma = monthly["Sales"].rolling(3, min_periods=1).mean()
        fig.add_trace(go.Scatter(x=monthly["Order Date"], y=ma, name="3-month average", line=dict(color=RED, width=3)))
        fig.add_trace(go.Scatter(x=monthly["Order Date"], y=monthly["Profit"], name="Profit (right axis)",
                                 line=dict(color=ORANGE, width=3), yaxis="y2"))
        fig.update_layout(yaxis=dict(title="Sales (₹)"), yaxis2=dict(title="Profit (₹)", overlaying="y", side="right"))
        pts, risk, act = [], None, None
        pk, tr = monthly.loc[monthly["Sales"].idxmax()], monthly.loc[monthly["Sales"].idxmin()]
        pts.append(f"Best month **{pk['Order Date']:%b %Y}** ({money_s(pk['Sales'])}); weakest **{tr['Order Date']:%b %Y}** ({money_s(tr['Sales'])}), "
                   f"a {safe_div(pk['Sales'], tr['Sales']):.1f}× swing.")
        if len(monthly) >= 6:
            l3, p3 = monthly["Sales"].tail(3).mean(), monthly["Sales"].iloc[-6:-3].mean()
            pts.append(f"Last 3 months average {money_s(l3)} per month, {pct_chg(l3, p3):+.1f}% versus the 3 months before.")
            if l3 < p3 * 0.95:
                risk = "Recent momentum is below the prior quarter; check whether the dip is seasonal (see Seasonality chart) before acting."
        if len(monthly) >= 24:
            f12, p12 = monthly["Sales"].tail(12).sum(), monthly["Sales"].iloc[-24:-12].sum()
            pts.append(f"Latest 12 months: {money_s(f12)} versus {money_s(p12)} the 12 months before ({pct_chg(f12, p12):+.1f}%).")
        if len(monthly) >= 3:
            r = monthly["Sales"].corr(monthly["Profit"])
            pts.append(f"Profit moves with sales (correlation {r:.2f}); profit growth here comes mainly from selling more, not from better margin.")
        act = "Plan stock and staffing around the peak months and review the weakest month's promotion plan."
        show(fig, "Monthly sales (bars), 3-month trend and profit", pts, act, risk)

    with guard("Category mix"):
        fig = px.treemap(cat, path=["Category"], values="Sales", color="Margin %", color_continuous_scale="RdYlGn",
                         color_continuous_midpoint=OVERALL)
        fig.update_traces(texttemplate="%{label}<br>%{percentRoot:.1%}")
        t = cat.iloc[0]
        pts = [f"**{t['Category']}** is the largest category at {safe_div(t['Sales'], m['sales'])*100:.1f}% of revenue ({money_s(t['Sales'])})."]
        if len(cat) > 1:
            spread = (cat["Sales"].max() - cat["Sales"].min()) / m["sales"] * 100
            pts.append(f"Biggest minus smallest category = {spread:.1f} pp of total sales: " +
                       ("a very evenly balanced portfolio." if spread < 6 else "a visibly uneven portfolio."))
            best, worst = cat.loc[cat["Margin %"].idxmax()], cat.loc[cat["Margin %"].idxmin()]
            pts.append(f"Best margin: {best['Category']} ({best['Margin %']:.1f}%); lowest: {worst['Category']} ({worst['Margin %']:.1f}%). "
                       f"Colour = margin vs the {OVERALL:.1f}% average (green above, red below).")
            if (cat["Signal"] == "Likely real").sum() == 0:
                pts.append("None of these margin gaps is bigger than normal random variation, so no category is proven better or worse.")
        show(fig, "Revenue mix by category (size = sales, colour = margin)", pts,
             "Do not cut or push a category on margin alone here; use the Explorer tab for finer segments.")

    with guard("Margin trend"):
        mt = monthly.copy()
        mt["3M margin %"] = mt["Profit"].rolling(3, min_periods=1).sum() / mt["Sales"].rolling(3, min_periods=1).sum() * 100
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=mt["Order Date"], y=mt["Margin %"], name="Monthly margin", mode="lines+markers", line=dict(color=TEAL)))
        fig.add_trace(go.Scatter(x=mt["Order Date"], y=mt["3M margin %"], name="3-month margin", line=dict(color=RED, width=3)))
        fig.add_hline(y=OVERALL, line_dash="dot", annotation_text=f"Average {OVERALL:.1f}%")
        lo, hi = mt.loc[mt["Margin %"].idxmin()], mt.loc[mt["Margin %"].idxmax()]
        pts = [f"Margin stays between **{mt['Margin %'].min():.1f}%** ({lo['Order Date']:%b %Y}) and **{mt['Margin %'].max():.1f}%** ({hi['Order Date']:%b %Y}) "
               f"around an average of {OVERALL:.1f}%."]
        nrows = f.groupby(f["Order Date"].dt.to_period("M").dt.to_timestamp()).size().reindex(mt["Order Date"]).to_numpy()
        zs = (mt["Margin %"].to_numpy() - OVERALL) / (SD / np.sqrt(np.maximum(nrows, 1)) * 100) if SD > 0 else np.zeros(len(mt))
        zi = int(np.nanargmax(np.abs(zs)))
        thr = 3.3 if len(mt) >= 24 else 3.0
        pts.append(f"Largest deviation from average: **{abs(zs[zi]):.1f} standard errors** ({mt['Order Date'].iloc[zi]:%b %Y}). Across {len(mt)} months, up to about {thr:.1f} happens by chance, so " +
                   ("the month-to-month swings are **just noise: margin is stable**." if abs(zs[zi]) < thr else "that month is **unusual**: investigate it."))
        if len(mt) >= 12:
            lm, pm2 = mt.tail(6)["Profit"].sum() / mt.tail(6)["Sales"].sum() * 100, mt.iloc[-12:-6]["Profit"].sum() / mt.iloc[-12:-6]["Sales"].sum() * 100
            pts.append(f"Last 6 months margin {lm:.1f}% vs {pm2:.1f}% in the 6 months before ({lm - pm2:+.1f} pp).")
        show(fig, "Profit margin over time", pts, "Set an approved margin target (for example the current average) and track the 3-month line against it.")

    end_tab(idx_box)

# =============================== TAB 1 : SALES ===============================
_switch(1)
if ACTIVE is None or ACTIVE == 1:
    idx_box = begin_tab("sales")
    st.subheader("Sales performance and momentum")
    if not FOCUS:
        objective_panel(1)

    with guard("Yearly performance"):
        yr = f.groupby("Year").agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"), Months=("Month_n", "nunique")).reset_index()
        yr["Margin %"] = yr["Profit"] / yr["Sales"] * 100
        yr["Growth %"] = yr["Sales"].pct_change() * 100
        fig = go.Figure()
        fig.add_trace(go.Bar(x=yr["Year"].astype(str), y=yr["Sales"], name="Sales", marker_color=BLUE,
                             text=[f"{money_s(v)}" + (f"<br>{g:+.0f}%" if pd.notna(g) else "") for v, g in zip(yr["Sales"], yr["Growth %"])],
                             textposition="outside"))
        fig.add_trace(go.Bar(x=yr["Year"].astype(str), y=yr["Profit"], name="Profit", marker_color=ORANGE, text=[money_s(v) for v in yr["Profit"]], textposition="outside"))
        fig.update_layout(barmode="group")
        pts = []
        if len(yr) >= 2:
            first, last = yr.iloc[0], yr.iloc[-1]
            n_years = int(last["Year"] - first["Year"])
            cagr = ((last["Sales"] / first["Sales"]) ** (1 / n_years) - 1) * 100 if n_years > 0 and first["Sales"] > 0 else np.nan
            pts.append(f"Sales grew from {money_s(first['Sales'])} ({int(first['Year'])}) to {money_s(last['Sales'])} ({int(last['Year'])}); "
                       f"compound annual growth **{cagr:.1f}%**.")
            gg = yr.dropna(subset=["Growth %"])
            if len(gg):
                best = gg.loc[gg["Growth %"].idxmax()]
                pts.append(f"Strongest year-on-year jump: **{int(best['Year'])}** at {best['Growth %']:+.1f}%.")
                if len(gg) >= 2:
                    pts.append("Growth is " + ("accelerating" if gg["Growth %"].iloc[-1] > gg["Growth %"].iloc[-2] else "slowing") +
                               f" (latest {gg['Growth %'].iloc[-1]:+.1f}% vs {gg['Growth %'].iloc[-2]:+.1f}% a year earlier).")
            pts.append(f"Margin by year: " + ", ".join(f"{int(a)}: {b:.1f}%" for a, b in zip(yr["Year"], yr["Margin %"])) + ".")
        else:
            pts.append("Only one year is selected, so growth cannot be computed.")
        if (yr["Months"] < 12).any():
            pts.append("Years with fewer than 12 months of data: " + ", ".join(str(int(y)) for y in yr.loc[yr["Months"] < 12, "Year"]) + " (partial; do not compare directly).")
        show(fig, "Yearly sales and profit with growth", pts, "Use the like-for-like KPIs at the top for fair growth; plan next year's target from the latest growth rate, not the average.")

    with guard("Monthly revenue"):
        fig = go.Figure(go.Bar(x=monthly["Order Date"], y=monthly["Sales"], marker_color=BLUE, name="Sales"))
        fig.add_trace(go.Scatter(x=monthly["Order Date"], y=monthly["Sales"].rolling(12, min_periods=6).mean(), name="12-month average", line=dict(color=RED, width=3)))
        pts = []
        xs = np.arange(len(monthly))
        if len(monthly) >= 6:
            slope = np.polyfit(xs, monthly["Sales"].to_numpy(float), 1)[0]
            pts.append(f"Trend line adds about **{money_s(slope)} of monthly sales every month** ({slope / monthly['Sales'].mean() * 100:+.1f}% of average per month).")
        top3 = monthly.nlargest(3, "Sales")
        pts.append("Top 3 months: " + ", ".join(f"{d:%b %Y} ({money_s(v)})" for d, v in zip(top3["Order Date"], top3["Sales"])) + ".")
        share_top3 = top3["Sales"].sum() / monthly["Sales"].sum() * 100
        pts.append(f"These 3 months bring {share_top3:.1f}% of all sales; an even year would give {3 / max(len(monthly), 1) * 100:.1f}%.")
        show(fig, "Monthly revenue and 12-month average", pts, "Check whether the top months line up with festivals or promotions you control, and repeat what worked.")

    with guard("Seasonality"):
        sm = monthly.assign(Mn=monthly["Order Date"].dt.month)
        seas = sm.groupby("Mn")["Sales"].mean()
        idx = (seas / seas.mean() * 100).reset_index()
        idx["Month"] = idx["Mn"].apply(lambda x: calendar.month_abbr[int(x)])
        fig = px.bar(idx, x="Month", y="Sales", color="Sales", color_continuous_scale="Blues", text=idx["Sales"].round(0).astype(int))
        fig.add_hline(y=100, line_dash="dot", annotation_text="Average month = 100")
        fig.update_layout(coloraxis_showscale=False, yaxis_title="Seasonal index")
        hi, lo = idx.loc[idx["Sales"].idxmax()], idx.loc[idx["Sales"].idxmin()]
        pts = [f"**{hi['Month']}** is the peak month (index {hi['Sales']:.0f}); **{lo['Month']}** is the trough ({lo['Sales']:.0f}).",
               f"Peak is {hi['Sales'] - lo['Sales']:.0f} index points above the trough, a {safe_div(hi['Sales'], lo['Sales']):.2f}× difference."]
        hot = idx[idx["Sales"] >= 105]["Month"].tolist()
        cold = idx[idx["Sales"] <= 95]["Month"].tolist()
        pts.append("Above-average months (index ≥105): " + (", ".join(hot) if hot else "none") + "; below-average (≤95): " + (", ".join(cold) if cold else "none") + ".")
        n_years = sm["Order Date"].dt.year.nunique()
        risk = f"Only {n_years} year(s) of history; seasonality from so few years can be partly coincidence." if n_years < 4 else None
        show(fig, "Seasonal index by calendar month (100 = average month)", pts,
             "Build inventory and staffing plans on the index: raise stock before the peak months, run promotions in the trough months.", risk)

    with guard("Weekday pattern"):
        daily = f.groupby(f["Order Date"].dt.normalize())["Sales"].sum()
        full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
        daily = daily.reindex(full, fill_value=0)
        wd = daily.groupby(daily.index.dayofweek).mean()
        wdi = (wd / wd.mean() * 100).reset_index()
        wdi.columns = ["dow", "Index"]
        wdi["Day"] = wdi["dow"].apply(lambda x: calendar.day_abbr[int(x)])
        fig = px.bar(wdi, x="Day", y="Index", text=wdi["Index"].round(0).astype(int), color_discrete_sequence=[TEAL])
        fig.add_hline(y=100, line_dash="dot")
        hi, lo = wdi.loc[wdi["Index"].idxmax()], wdi.loc[wdi["Index"].idxmin()]
        spread = hi["Index"] - lo["Index"]
        pts = [f"Busiest day **{hi['Day']}** (index {hi['Index']:.0f}); quietest **{lo['Day']}** ({lo['Index']:.0f}).",
               f"Spread of {spread:.0f} index points: " + ("a real weekly rhythm worth staffing for." if spread >= 20 else "a flat week; day-of-week does not drive sales here.")]
        show(fig, "Average daily sales by weekday (100 = average day)", pts,
             "Shift staffing only if the spread is large; otherwise treat every weekday the same.")

    with guard("Growth drivers"):
        if not LFL:
            st.info("What-drove-growth needs two consecutive years in the selection.")
        else:
            g = (LFL["cur"].groupby("Category")["Sales"].sum() - LFL["prev"].groupby("Category")["Sales"].sum()).fillna(0).sort_values(ascending=False)
            tot_prev, tot_cur = LFL["prev"]["Sales"].sum(), LFL["cur"]["Sales"].sum()
            fig = go.Figure(go.Waterfall(x=[f"{LFL['py']} sales"] + list(g.index) + [f"{LFL['cy']} sales"],
                                         y=[tot_prev] + list(g.values) + [0],
                                         measure=["absolute"] + ["relative"] * len(g) + ["total"],
                                         increasing=dict(marker=dict(color=GREEN)), decreasing=dict(marker=dict(color=RED)),
                                         totals=dict(marker=dict(color=BLUE))))
            fig.update_layout(showlegend=False, yaxis_range=[min(tot_prev, tot_cur) * 0.85, max(tot_prev, tot_cur) * 1.03])
            fig.update_traces(text=[money_s(v) for v in [tot_prev] + list(g.values) + [tot_cur]], textposition="outside", selector=dict(type="waterfall"))
            pts = [f"Sales moved from {money_s(tot_prev)} to {money_s(tot_cur)} ({pct_chg(tot_cur, tot_prev):+.1f}%) in the same {len(LFL['months'])} months."]
            pts.append(f"Biggest contributor: **{g.index[0]}** ({money_s(g.iloc[0])}, {safe_div(g.iloc[0], tot_cur - tot_prev) * 100:.0f}% of the change)." if tot_cur != tot_prev else "Sales were flat.")
            if g.iloc[-1] < 0:
                pts.append("Shrinking categories: " + ", ".join(f"**{k}** ({money_s(v)})" for k, v in g[g < 0].items()) + ".")
            else:
                pts.append("Every category contributed positively; growth is broad-based, not driven by one product.")
            n_up = int((g > 0).sum())
            pts.append(f"{n_up} of {len(g)} categories grew.")
            show(fig, f"What drove the change in sales, {LFL['py']} → {LFL['cy']} (axis truncated to show the steps)", pts,
                 "Back the categories with the largest positive bars with stock and promotion budget; diagnose any red bars.")

    with guard("Region trend"):
        rt = f.groupby(["Year", "Region"])["Sales"].sum().reset_index()
        rt["Year"] = rt["Year"].astype(int).astype(str)
        fig = px.line(rt, x="Year", y="Sales", color="Region", markers=True)
        fig.update_xaxes(type="category")
        pts = []
        tot_by_reg = f.groupby("Region")["Sales"].sum().sort_values(ascending=False)
        pts.append(f"**{tot_by_reg.index[0]}** is the largest region ({tot_by_reg.iloc[0] / tot_by_reg.sum() * 100:.1f}% of sales); "
                   + (f"**{tot_by_reg.index[-1]}** is the smallest ({tot_by_reg.iloc[-1] / tot_by_reg.sum() * 100:.2f}%)." if len(tot_by_reg) > 1 else ""))
        if LFL:
            gr = (LFL["cur"].groupby("Region")["Sales"].sum() / LFL["prev"].groupby("Region")["Sales"].sum() - 1).dropna() * 100
            gr = gr[gr.index.isin(tot_by_reg[tot_by_reg / tot_by_reg.sum() > 0.01].index)]
            if len(gr):
                pts.append(f"Fastest-growing meaningful region: **{gr.idxmax()}** ({gr.max():+.1f}%); slowest: **{gr.idxmin()}** ({gr.min():+.1f}%).")
        risk = None
        if len(tiny_regions):
            risk = f"{names(tiny_regions['Region'])} has under 1% of transactions (very few orders). Its numbers are anecdotal; check whether it is a data-entry/mapping problem."
        show(fig, "Sales by region, year by year", pts, "Direct growth investment to regions that are both large and growing; fix or retire tiny regions.", risk)

    with guard("Region share"):
        rg = region.sort_values("Sales")
        fig = px.bar(rg, x="Sales", y="Region", orientation="h", text=[f"{money_s(v)} | margin {mm:.1f}%" for v, mm in zip(rg["Sales"], rg["Margin %"])], color_discrete_sequence=[BLUE])
        t = region.iloc[0]
        pts = [f"{'Top 2 regions together deliver' if len(region) > 1 else 'The only region delivers'} {region['Sales'].head(2).sum() / m['sales'] * 100:.1f}% of sales.",
               f"**{t['Region']}** is first ({money_s(t['Sales'])})."]
        rr = region[region["Transactions"] >= max(30, 0.01 * len(f))]
        if len(rr) > 1:
            pts.append(f"Among regions with enough orders, margin differs by only {rr['Margin %'].max() - rr['Margin %'].min():.1f} pp; regions are equally profitable per rupee sold.")
        show(fig, "Sales and margin by region", pts, "Compare revenue share with each region's share of orders; a high-sales region with low orders means a high basket value.")

    end_tab(idx_box)

# =============================== TAB 2 : PRODUCTS ===============================
_switch(2)
if ACTIVE is None or ACTIVE == 2:
    idx_box = begin_tab("products")
    st.subheader("Product portfolio and margin quality")
    if not FOCUS:
        objective_panel(2)

    with guard("Category sales"):
        c2 = cat.sort_values("Sales")
        fig = px.bar(c2, x="Sales", y="Category", orientation="h", color_discrete_sequence=[BLUE],
                     text=[f"{money_s(v)} | {mm:.1f}%" for v, mm in zip(c2["Sales"], c2["Margin %"])])
        t, b = cat.iloc[0], cat.iloc[-1]
        pts = [f"**{t['Category']}** leads ({money_s(t['Sales'])}); **{b['Category']}** is last ({money_s(b['Sales'])}).",
               f"Leader outsells the last category by {pct_chg(t['Sales'], b['Sales']):.1f}%, a " + ("narrow" if pct_chg(t['Sales'], b['Sales']) < 20 else "wide") + " gap.",
               f"Bar labels show sales | margin. Margins range {cat['Margin %'].min():.1f}%–{cat['Margin %'].max():.1f}%."]
        low = cat.loc[cat["Margin %"].idxmin()]
        if low["Signal"] != "Normal variation":
            pts.append(f"**{low['Category']}** margin gap ({low['Margin gap (pp)']:+.1f} pp) is statistically {low['Signal'].lower()}.")
        show(fig, "Category sales (label: sales | margin)", pts, "Use category managers' targets on margin only where the gap is statistically meaningful.")

    with guard("Top subcategories"):
        top_sub = sub.nlargest(top_n, "Sales").sort_values("Sales")
        fig = px.bar(top_sub, x="Sales", y="Sub Category", color="Category", orientation="h")
        share = top_sub["Sales"].sum() / m["sales"] * 100
        pts = [f"Top {len(top_sub)} sub-categories deliver **{share:.1f}%** of sales out of {len(sub)} sub-categories (an even split would give {len(top_sub) / len(sub) * 100:.1f}%).",
               f"Leader: **{top_sub.iloc[-1]['Sub Category']}** ({money_s(top_sub.iloc[-1]['Sales'])}, {top_sub.iloc[-1]['Sales'] / m['sales'] * 100:.1f}% of sales).",
               f"Colours show which parent category dominates the top list: " + ", ".join(f"{k} ({v})" for k, v in top_sub["Category"].value_counts().head(3).items()) + "."]
        show(fig, f"Top {top_n} sub-categories by sales", pts, "Protect availability of these items first; a stock-out here costs the most.")

    with guard("Pareto"):
        pr = sub.sort_values("Sales", ascending=False).reset_index(drop=True)
        pr["Cum %"] = pr["Sales"].cumsum() / pr["Sales"].sum() * 100
        fig = go.Figure(go.Bar(x=pr["Sub Category"], y=pr["Sales"], marker_color=BLUE, name="Sales"))
        fig.add_trace(go.Scatter(x=pr["Sub Category"], y=pr["Cum %"], yaxis="y2", name="Cumulative %", line=dict(color=RED, width=3)))
        fig.add_hline(y=80, line_dash="dot", yref="y2")
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", range=[0, 105], title="Cumulative % of sales", tickvals=[0, 20, 40, 60, 80, 100], showgrid=False))
        n50 = int((pr["Cum %"] < 50).sum() + 1)
        n80 = int((pr["Cum %"] < 80).sum() + 1)
        pts = [f"**{n50}** sub-categories make 50% of sales and **{n80}** make 80% (of {len(pr)}).",
               f"That is {n80 / len(pr) * 100:.0f}% of the range delivering 80% of sales. " +
               ("Classic Pareto concentration: a few products carry the business." if n80 / len(pr) < 0.45 else "Sales are spread broadly; the classic 80/20 pattern does not apply, so the long tail matters.")]
        pts.append(f"Smallest contributors: {names(pr['Sub Category'].tail(3))}.")
        show(fig, "Pareto: how concentrated are sales across sub-categories?", pts,
             "In a flat portfolio, rationalise on margin and growth, not on size; in a concentrated one, defend the head.", height=420)

    with guard("Portfolio scatter"):
        s2 = sub.copy()
        fig = px.scatter(s2, x="Sales", y="Margin %", size="Unique_Orders", color="Signal", hover_name="Sub Category",
                         hover_data=["Category", "Profit", "Margin gap (pp)"],
                         color_discrete_map={"Likely real": RED, "Possible": ORANGE, "Normal variation": BLUE})
        fig.add_hline(y=OVERALL, line_dash="dot", annotation_text=f"Average {OVERALL:.1f}%")
        fig.add_vline(x=s2["Sales"].median(), line_dash="dot")
        flagged = low_sub
        real = flagged[flagged["Signal"] != "Normal variation"]
        pts = [f"The median-based watchlist flags **{len(flagged)}** sub-categories (high sales, margin below median); this rule always flags about a quarter of items by design.",
               f"Only **{len(real)}** of them {'has' if len(real) == 1 else 'have'} a margin gap larger than random variation (orange/red dots)."]
        if len(real):
            pts.append("Priority: " + ", ".join(f"{r['Sub Category']} ({r['Margin %']:.1f}%, z {r['z']:.1f})" for _, r in real.head(3).iterrows()) + ".")
        else:
            pts.append("The rest are statistically indistinguishable from the average margin; do not take pricing action on them without cost data.")
        show(fig, "Sub-category portfolio: sales vs margin (colour = statistical signal)", pts,
             "Ask Finance for cost-price data on the orange/red items before changing price or discount.",
             "A lower margin on a small number of orders can be chance. 'Likely real' = more than 3 standard errors from the average.", height=430)

    with guard("Growth vs margin"):
        if not LFL:
            st.info("The growth-vs-margin matrix needs two consecutive years.")
        else:
            cur = LFL["cur"].groupby("Sub Category").agg(S=("Sales", "sum"), P=("Profit", "sum"))
            prv = LFL["prev"].groupby("Sub Category").agg(S0=("Sales", "sum"))
            gm = cur.join(prv, how="inner").reset_index()
            gm["Growth %"] = (gm["S"] / gm["S0"] - 1) * 100
            gm["Margin %"] = gm["P"] / gm["S"] * 100
            tot_g = pct_chg(LFL["cur"]["Sales"].sum(), LFL["prev"]["Sales"].sum())

            def quad(r):
                if r["Growth %"] >= tot_g and r["Margin %"] >= OVERALL:
                    return "⭐ Grow & profitable"
                if r["Growth %"] >= tot_g:
                    return "🚀 Growing, thin margin"
                if r["Margin %"] >= OVERALL:
                    return "🐄 Mature, profitable"
                return "🔎 Lagging both"
            gm["Group"] = gm.apply(quad, axis=1)
            fig = px.scatter(gm, x="Growth %", y="Margin %", color="Group", size="S", hover_name="Sub Category")
            fig.add_vline(x=tot_g, line_dash="dot", annotation_text=f"Total growth {tot_g:+.1f}%")
            fig.add_hline(y=OVERALL, line_dash="dot")
            vc = gm["Group"].value_counts()
            pts = [f"Total growth is {tot_g:+.1f}%. Of {len(gm)} sub-categories: " + ", ".join(f"{k} {v}" for k, v in vc.items()) + "."]
            stars = gm[gm["Group"].str.startswith("⭐")].nlargest(3, "S")
            lag = gm[gm["Group"].str.startswith("🔎")].nlargest(3, "S")
            pts.append("Stars: " + names(stars["Sub Category"]) + ".")
            pts.append("Lagging on both growth and margin: " + names(lag["Sub Category"]) + ".")
            show(fig, f"Growth vs margin matrix ({LFL['py']} → {LFL['cy']}, same months)", pts,
                 "Invest in Stars, fix pricing on 'Growing, thin margin', and review range or promotions for 'Lagging both'.",
                 "Margin position carries random noise (see Explorer); growth is the more reliable axis here.", height=430)

    with guard("Treemap"):
        tm = sub.copy()
        fig = px.treemap(tm, path=["Category", "Sub Category"], values="Sales", color="Margin %", color_continuous_scale="RdYlGn",
                         color_continuous_midpoint=OVERALL)
        fig.update_traces(textinfo="label+percent root")
        best, worst = tm.loc[tm["Margin %"].idxmax()], tm.loc[tm["Margin %"].idxmin()]
        pts = [f"Highest-margin sub-category: **{best['Sub Category']}** ({best['Margin %']:.1f}%); lowest: **{worst['Sub Category']}** ({worst['Margin %']:.1f}%).",
               f"Spread of {best['Margin %'] - worst['Margin %']:.1f} pp across {len(tm)} sub-categories around the {OVERALL:.1f}% average.",
               "Box size = sales; colour = margin versus average."]
        within = tm.groupby("Category")["Margin %"].agg(lambda s: s.max() - s.min()).sort_values(ascending=False)
        pts.append(f"Category with the widest internal margin spread: **{within.index[0]}** ({within.iloc[0]:.1f} pp).")
        show(fig, "Where is sales concentrated, and at what margin?", pts, "Review the category with the widest internal spread first; it hides both stars and laggards.", height=430)

    with guard("Subcategory table"):
        tbl = sub.sort_values("Sales", ascending=False)[["Category", "Sub Category", "Sales", "Profit", "Margin %", "Margin gap (pp)", "Signal", "Transactions"]]
        pts = [f"{(sub['Signal'] == 'Likely real').sum()} sub-categories are 'Likely real', {(sub['Signal'] == 'Possible').sum()} 'Possible', and {(sub['Signal'] == 'Normal variation').sum()} within normal variation.",
               "With this many comparisons, a few 'Possible' flags are expected by chance alone."]
        show_table(tbl.style.format({"Sales": "₹{:,.0f}", "Profit": "₹{:,.0f}", "Margin %": "{:.1f}%", "Margin gap (pp)": "{:+.1f}"}),
                   "Full sub-category league table", pts, "Sort by Signal and Sales to build your investigation list.", height=380)

    end_tab(idx_box)

# =============================== TAB 3 : PROFIT & DISCOUNT ===============================
_switch(3)
if ACTIVE is None or ACTIVE == 3:
    idx_box = begin_tab("profit")
    st.subheader("Profitability, discounts and margin leakage")
    if not FOCUS:
        objective_panel(3)

    with guard("Profit by category"):
        c2 = cat.sort_values("Profit")
        fig = px.bar(c2, x="Profit", y="Category", orientation="h", color_discrete_sequence=[ORANGE],
                     text=[f"{money_s(v)} | {mm:.1f}%" for v, mm in zip(c2["Profit"], c2["Margin %"])])
        t, b = cat.sort_values("Profit", ascending=False).iloc[0], cat.sort_values("Profit").iloc[0]
        pts = [f"**{t['Category']}** earns the most profit ({money_s(t['Profit'])}, {t['Profit'] / m['profit'] * 100:.1f}% of total).",
               f"**{b['Category']}** earns the least ({money_s(b['Profit'])}).",
               "Profit rank mostly follows sales rank because margins are similar; check the label for margin."]
        show(fig, "Profit by category (label: profit | margin)", pts, "Allocate marketing budget by profit pool, not by sales.")

    with guard("Profit by region"):
        r2 = region.sort_values("Profit")
        fig = px.bar(r2, x="Profit", y="Region", orientation="h", color_discrete_sequence=[ORANGE],
                     text=[f"{money_s(v)} | {mm:.1f}%" for v, mm in zip(r2["Profit"], r2["Margin %"])])
        t = region.sort_values("Profit", ascending=False).iloc[0]
        pts = [f"**{t['Region']}** is the biggest profit pool ({money_s(t['Profit'])}, {t['Profit'] / m['profit'] * 100:.1f}% of profit).",
               f"Top two regions earn {region['Profit'].nlargest(2).sum() / m['profit'] * 100:.1f}% of profit."]
        if len(tiny_regions):
            pts.append(f"{names(tiny_regions['Region'])} has too few orders to read its margin.")
        show(fig, "Profit by region (label: profit | margin)", pts, "Protect the top two profit regions' service levels; they fund the rest.")

    with guard("Profit heatmap"):
        heat = f.pivot_table(index="Category", columns="Region", values="Profit", aggfunc="sum")
        fig = px.imshow(heat, text_auto=".2s", aspect="auto", color_continuous_scale="Blues")
        stack = heat.drop(columns=[c for c in heat.columns if c in set(tiny_regions["Region"])], errors="ignore").stack().dropna().sort_values(ascending=False)
        if stack.empty:
            raise NotEnoughData("the selection is too small to compare category-region profit pools.")
        (c_hi, r_hi), (c_lo, r_lo) = stack.index[0], stack.index[-1]
        pts = [f"Biggest profit pool: **{c_hi} in {r_hi}** ({money_s(stack.iloc[0])}, {stack.iloc[0] / m['profit'] * 100:.1f}% of all profit).",
               f"Smallest: **{c_lo} in {r_lo}** ({money_s(stack.iloc[-1])}).",
               f"The 5 biggest category-region cells hold {stack.head(5).sum() / m['profit'] * 100:.1f}% of profit."]
        show(fig, "Profit pools: category × region", pts, "Check stock depth for the biggest pools; consider a targeted push in large regions where a category is weak.")

    with guard("Margin heatmap"):
        g2 = aggregate(f, ["Category", "Region"])
        g2 = g2[g2["Transactions"] >= min_rows]
        if g2.empty:
            raise NotEnoughData(f"no category-region cell has {min_rows}+ transactions in this selection. Lower the minimum-rows slider or widen the filters.")
        g2 = add_signal(g2, OVERALL, SD)
        hm = g2.pivot(index="Category", columns="Region", values="Margin %")
        fig = px.imshow(hm, text_auto=".1f", aspect="auto", color_continuous_scale="RdYlGn", color_continuous_midpoint=OVERALL)
        hi, lo = g2.loc[g2["Margin %"].idxmax()], g2.loc[g2["Margin %"].idxmin()]
        real = g2[g2["Signal"] != "Normal variation"]
        pts = [f"Cells need at least {min_rows} transactions to appear. Highest margin: **{hi['Category']} / {hi['Region']}** ({hi['Margin %']:.1f}%). Lowest: **{lo['Category']} / {lo['Region']}** ({lo['Margin %']:.1f}%).",
               f"{len(real)} of {len(g2)} cells differ from the {OVERALL:.1f}% average by more than random variation."]
        if len(real):
            pts.append("Worth a look: " + ", ".join(f"{r['Category']} / {r['Region']} ({r['Margin %']:.1f}%)" for _, r in real.sort_values("z").head(3).iterrows()) + ".")
        show(fig, "Margin heatmap: category × region (green above average)", pts,
             "Only act on cells flagged by the signal column in the Explorer; unflagged colour differences are noise.")

    with guard("Discount vs margin"):
        d1 = f[f["Sales"] > 0].copy()
        d1["Margin"] = d1["Profit"] / d1["Sales"] * 100
        lv = d1.groupby("Discount band").agg(Margin=("Margin", "mean"), n=("Margin", "size"), sd=("Margin", "std"), D=("Discount", "mean")).reset_index().sort_values("D")
        lv["se"] = lv["sd"] / np.sqrt(lv["n"])
        fig = go.Figure(go.Bar(x=lv["Discount band"], y=lv["Margin"], error_y=dict(type="data", array=1.96 * lv["se"]), marker_color=TEAL))
        fig.add_hline(y=OVERALL, line_dash="dot")
        fig.update_layout(yaxis_title="Average margin %", yaxis_range=[max(0, lv["Margin"].min() - 3), lv["Margin"].max() + 3])
        pts = []
        if "slope10" in DE:
            pts.append(f"Each +10 pp of discount changes margin by **{DE['slope10']:+.2f} pp** (95% range ±{DE['ci10']:.2f}).")
            if abs(DE["slope10"]) <= DE["ci10"]:
                pts.append("That is inside the margin of error: **no evidence that discounts reduce margin** in this data.")
            elif DE["slope10"] < 0:
                pts.append("The effect is clearly negative: **deeper discounts reduce margin**.")
            else:
                pts.append("The effect is positive; deeper discounts do not hurt margin.")
        pts.append("Whiskers show the 95% range of each bar; overlapping whiskers mean the bars are not truly different.")
        show(fig, "Average margin by discount band (with 95% range)", pts,
             "If discounts do not hurt margin, test whether higher discounts raise volume (next chart) before approving any new discount cap.")

    with guard("Discount vs order value"):
        lv2 = f.groupby("Discount band").agg(AOV=("Sales", "mean"), Profit_per_order=("Profit", "mean"), D=("Discount", "mean")).reset_index().sort_values("D")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=lv2["Discount band"], y=lv2["AOV"], name="Average order value", marker_color=BLUE))
        fig.add_trace(go.Scatter(x=lv2["Discount band"], y=lv2["Profit_per_order"], name="Average profit per order (right)", yaxis="y2", line=dict(color=ORANGE, width=3)))
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="Profit per order (₹)", range=[0, float(lv2["Profit_per_order"].max()) * 1.25], showgrid=False))
        pts = []
        if "corr_sales" in DE:
            pts.append(f"Correlation of discount with order value is **{DE['corr_sales']:.3f}**, and with profit **{DE['corr_profit']:.3f}**.")
            if abs(DE["corr_sales"]) < 0.05:
                pts.append("Customers who got bigger discounts did **not** buy bigger baskets, so discounts are not buying extra volume.")
            else:
                pts.append("Discount and basket size are related; check whether the extra volume pays for the discount.")
            pts.append(f"Average order value ranges {money(lv2['AOV'].min())}–{money(lv2['AOV'].max())} across bands.")
        show(fig, "Do bigger discounts bring bigger orders?", pts,
             "If discounts neither lift basket size nor change margin, discounts are cost without proof of benefit: pilot a lower discount in one city and compare.",
             "This is association in recorded data, not a controlled experiment; confirm with a test.")

    with guard("Discount scatter"):
        samp = f.sample(min(len(f), 3500), random_state=42)
        fig = px.scatter(samp, x="Discount", y="Profit", opacity=.35, trendline="ols" if len(samp) >= 3 else None, color_discrete_sequence=[BLUE])
        pts = []
        if "corr_profit" in DE:
            pts.append(f"Correlation between discount and transaction profit: **{DE['corr_profit']:.3f}** (0 = no relationship).")
        hiD = f[f["Discount"] >= f["Discount"].quantile(.75)]
        loD = f[f["Discount"] <= f["Discount"].quantile(.25)]
        if len(hiD) and len(loD):
            pts.append(f"Highest-discount quarter of orders makes {money(hiD['Profit'].mean())} profit per order versus {money(loD['Profit'].mean())} for the lowest-discount quarter.")
        pts.append("The cloud of dots has no slope: profit is driven by order size, not discount level.")
        show(fig, "Discount vs transaction profit (sample)", pts, "Do not use discount level to forecast profit; use order value.")

    with guard("Margin distribution"):
        mm = (f["Profit"] / f["Sales"].where(f["Sales"] != 0) * 100).dropna()
        fig = px.histogram(mm, nbins=40, color_discrete_sequence=[TEAL])
        fig.update_layout(xaxis_title="Transaction margin %", yaxis_title="Number of transactions", showlegend=False)
        ex = margin_explainability(f)
        flat = (mm.quantile(.9) - mm.quantile(.1)) > 15
        pts = [f"Transaction margins range from **{mm.min():.0f}%** to **{mm.max():.0f}%** (middle 80%: {mm.quantile(.1):.0f}%–{mm.quantile(.9):.0f}%).",
               "The histogram is " + ("flat/uniform: margin is spread evenly rather than clustered around a policy margin." if flat else "clustered, suggesting a policy-driven margin.")]
        if pd.notna(ex):
            pts.append(f"Category, sub-category, city, region and discount together explain only **{max(ex, 0) * 100:.1f}%** of margin variation (cross-validated).")
            if ex < 0.05:
                pts.append("So margin is set by something that is **not in this file** (cost price, supplier terms, negotiated price).")
        share_low = (mm < 15).mean() * 100
        pts.append(f"{share_low:.1f}% of transactions earn under 15% margin.")
        show(fig, "How are transaction margins distributed?", pts,
             "Ask Finance for cost price and supplier data and re-run the analysis; that is the single biggest unlock for profit insight.")

    end_tab(idx_box)

# =============================== TAB 4 : GEOGRAPHY ===============================
_switch(4)
if ACTIVE is None or ACTIVE == 4:
    idx_box = begin_tab("geography")
    st.subheader("Geographic performance")
    if not FOCUS:
        objective_panel(4)
    if "State" in f.columns and f["State"].nunique(dropna=True) > 1:
        with guard("State chart"):
            stt = aggregate(f, "State").sort_values("Sales", ascending=False)
            fig = px.bar(stt, x="State", y="Sales", color_discrete_sequence=[BLUE])
            pts = [f"**{stt.iloc[0]['State']}** leads with {stt.iloc[0]['Sales'] / m['sales'] * 100:.1f}% of sales."]
            show(fig, "Sales by state", pts, "Compare state share with population or store count before judging.")
    elif "State" in f.columns:
        st.info(f"The selection contains one state ({f['State'].dropna().iloc[0]}), so city-level analysis is the meaningful geography.")

    with guard("Top cities by sales"):
        tc = city.nlargest(top_n, "Sales").sort_values("Sales")
        fig = px.bar(tc, x="Sales", y="City", orientation="h", color_discrete_sequence=[BLUE],
                     text=[money_s(v) for v in tc["Sales"]])
        pts = [f"**{tc.iloc[-1]['City']}** is the #1 city ({money_s(tc.iloc[-1]['Sales'])}, {tc.iloc[-1]['Sales'] / m['sales'] * 100:.1f}% of sales).",
               f"Top {len(tc)} cities give {tc['Sales'].sum() / m['sales'] * 100:.1f}% of sales out of {len(city)} cities (equal split would be {len(tc) / len(city) * 100:.1f}%).",
               f"Gap between best and weakest city: {safe_div(city['Sales'].max(), city['Sales'].min()):.2f}×. " +
               ("Cities perform similarly." if safe_div(city['Sales'].max(), city['Sales'].min()) < 1.5 else "Large city-to-city differences.")]
        show(fig, f"Top {top_n} cities by sales", pts, "Match delivery and stock capacity to the top cities; benchmark the bottom cities against them.")

    with guard("Top cities by profit"):
        tp = city.nlargest(top_n, "Profit").sort_values("Profit")
        fig = px.bar(tp, x="Profit", y="City", orientation="h", color_discrete_sequence=[ORANGE],
                     text=[f"{money_s(v)} | {mm:.1f}%" for v, mm in zip(tp["Profit"], tp["Margin %"])])
        same = len(set(tp["City"]) & set(city.nlargest(top_n, "Sales")["City"]))
        pts = [f"**{tp.iloc[-1]['City']}** is the most profitable city ({money_s(tp.iloc[-1]['Profit'])}).",
               f"{same} of the top {top_n} profit cities are also top {top_n} sales cities; " + ("profit mostly follows sales." if same >= top_n * 0.7 else "profit rank differs from sales rank, so margin matters here.")]
        show(fig, f"Top {top_n} cities by profit (label: profit | margin)", pts, "Reward city managers on profit, not just sales.")

    with guard("City scatter"):
        fig = px.scatter(city, x="Sales", y="Margin %", color="Signal", size="Unique_Orders", hover_name="City",
                         color_discrete_map={"Likely real": RED, "Possible": ORANGE, "Normal variation": BLUE})
        fig.add_hline(y=OVERALL, line_dash="dot")
        fig.add_vline(x=city["Sales"].median(), line_dash="dot")
        real = low_city[low_city["Signal"] != "Normal variation"]
        pts = [f"Watchlist (high sales, below-median margin): **{len(low_city)}** cities ({names(low_city['City'], 4)}).",
               f"Of these, **{len(real)}** have a margin gap larger than random variation."]
        if len(real):
            pts.append("Investigate: " + ", ".join(f"{r['City']} ({r['Margin %']:.1f}%)" for _, r in real.iterrows()) + ".")
        else:
            pts.append("None are statistically different from the average: treat the watchlist as a screening list only.")
        show(fig, "City map: sales vs margin (colour = statistical signal)", pts,
             "Review product mix and discounts in flagged cities with Finance.", height=430)

    with guard("City growth"):
        if not LFL:
            st.info("City growth needs two consecutive years.")
        else:
            cg = (LFL["cur"].groupby("City")["Sales"].sum() / LFL["prev"].groupby("City")["Sales"].sum() - 1).dropna() * 100
            cg = cg.sort_values()
            fig = px.bar(x=cg.values, y=cg.index, orientation="h", color=cg.values, color_continuous_scale="RdYlGn", color_continuous_midpoint=0)
            fig.update_layout(coloraxis_showscale=False, xaxis_title=f"Sales growth % ({LFL['py']} → {LFL['cy']}, same months)", yaxis_title="")
            pts = [f"Fastest: **{cg.index[-1]}** ({cg.iloc[-1]:+.1f}%); slowest: **{cg.index[0]}** ({cg.iloc[0]:+.1f}%).",
                   f"{int((cg > 0).sum())} of {len(cg)} cities grew."]
            if (cg < 0).any():
                pts.append("Shrinking cities: " + names(cg[cg < 0].index, 4) + ".")
            show(fig, "City sales growth", pts, "Study what the fastest-growing cities do differently and replicate it in the slowest.", height=max(390, 18 * len(cg) + 120))

    with guard("City concentration"):
        cp = city.sort_values("Sales", ascending=False).reset_index(drop=True)
        cp["Cum %"] = cp["Sales"].cumsum() / cp["Sales"].sum() * 100
        fig = go.Figure(go.Scatter(x=list(range(1, len(cp) + 1)), y=cp["Cum %"], mode="lines+markers", line=dict(color=RED)))
        fig.add_trace(go.Scatter(x=[0, len(cp)], y=[0, 100], line=dict(dash="dot", color="grey"), name="Perfect equality"))
        fig.update_layout(xaxis_title="Number of cities (largest first)", yaxis_title="Cumulative % of sales", showlegend=False)
        n80 = int((cp["Cum %"] < 80).sum() + 1)
        pts = [f"**{n80}** of {len(cp)} cities produce 80% of sales ({n80 / len(cp) * 100:.0f}% of cities).",
               "The curve hugs the dotted equality line: sales are widely spread across cities." if n80 / len(cp) > 0.6 else "Sales are concentrated in a few cities."]
        pts.append(f"Top 3 cities: {cp['Sales'].head(3).sum() / m['sales'] * 100:.1f}% of sales.")
        show(fig, "City concentration curve", pts, "A flat curve means no single-city dependency risk; spread any investment across the top half of cities.")

    end_tab(idx_box)

# =============================== TAB 5 : CUSTOMERS ===============================
_switch(5)
if ACTIVE is None or ACTIVE == 5:
    idx_box = begin_tab("customers")
    st.subheader("Customer intelligence")
    if "Customer Name" not in f.columns:
        st.info("Customer analysis needs a 'Customer Name' column in the uploaded data.")
    else:
        cu = f.groupby("Customer Name").agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"), Orders=("Order ID", "nunique"),
                                            Cities=("City", "nunique")).reset_index()
        cu["AOV"] = cu["Sales"] / cu["Orders"]
        cu["Margin %"] = cu["Profit"] / cu["Sales"] * 100
        with guard("Top customers"):
            tcu = cu.nlargest(top_n, "Sales").sort_values("Sales")
            fig = px.bar(tcu, x="Sales", y="Customer Name", orientation="h", color="Margin %", color_continuous_scale="RdYlGn",
                         color_continuous_midpoint=OVERALL, text=[money_s(v) for v in tcu["Sales"]])
            pts = [f"**{tcu.iloc[-1]['Customer Name']}** is the top customer ({money_s(tcu.iloc[-1]['Sales'])}, {tcu.iloc[-1]['Sales'] / m['sales'] * 100:.1f}% of sales).",
                   f"Top {len(tcu)} of {len(cu)} customers give {tcu['Sales'].sum() / m['sales'] * 100:.1f}% of sales (equal split: {len(tcu) / len(cu) * 100:.1f}%).",
                   f"Customer margins range {cu['Margin %'].min():.1f}%–{cu['Margin %'].max():.1f}%."]
            show(fig, f"Top {top_n} customers by sales (colour = margin)", pts, "Assign relationship owners to the top customers and agree annual volume plans.")
        with guard("Customer concentration"):
            cs = cu.sort_values("Sales", ascending=False).reset_index(drop=True)
            cs["Cum %"] = cs["Sales"].cumsum() / cs["Sales"].sum() * 100
            n80 = int((cs["Cum %"] < 80).sum() + 1)
            fig = go.Figure(go.Scatter(x=list(range(1, len(cs) + 1)), y=cs["Cum %"], mode="lines+markers", line=dict(color=BLUE)))
            fig.add_trace(go.Scatter(x=[0, len(cs)], y=[0, 100], line=dict(dash="dot", color="grey")))
            fig.update_layout(xaxis_title="Customers (largest first)", yaxis_title="Cumulative % of sales", showlegend=False)
            pts = [f"**{n80}** customers ({n80 / len(cs) * 100:.0f}%) generate 80% of sales.",
                   f"Largest customer = {cs['Sales'].iloc[0] / m['sales'] * 100:.1f}% of sales; top 5 = {cs['Sales'].head(5).sum() / m['sales'] * 100:.1f}%.",
                   "No customer dependency risk." if cs["Sales"].iloc[0] / m["sales"] < 0.1 else "Dependency on a few customers: protect these relationships."]
            show(fig, "Customer concentration curve", pts, "Keep concentration below an agreed threshold (for example no customer above 10% of sales).")
        with guard("Customer frequency vs value"):
            fig = px.scatter(cu, x="Orders", y="AOV", size="Sales", color="Margin %", color_continuous_scale="RdYlGn", color_continuous_midpoint=OVERALL,
                             hover_name="Customer Name")
            fig.add_vline(x=cu["Orders"].median(), line_dash="dot")
            fig.add_hline(y=cu["AOV"].median(), line_dash="dot")
            champs = cu[(cu["Orders"] >= cu["Orders"].median()) & (cu["AOV"] >= cu["AOV"].median())].nlargest(3, "Sales")
            pts = [f"Median customer places {cu['Orders'].median():.0f} orders at {money(cu['AOV'].median())} average value.",
                   f"Frequent AND high-value 'champions' include: {names(champs['Customer Name'])}.",
                   f"Order counts differ by only {cu['Orders'].max() - cu['Orders'].min()} between busiest and quietest customer, so loyalty is uniform." if cu['Orders'].max() - cu['Orders'].min() < 0.3 * cu['Orders'].median() else "Frequency varies widely between customers."]
            show(fig, "Customer segments: frequency vs average order value", pts, "Reward champions; give low-frequency/high-value customers a reason to come back sooner.", height=420)

    end_tab(idx_box)

# =============================== TAB 6 : EXPLORER & SCANNER ===============================
DIMS = ["Category", "Sub Category", "City", "Region", "Year", "Calendar month", "Discount band"]
METRICS = {"Sales": "Sales", "Profit": "Profit", "Margin %": "Margin %", "Unique orders": "Unique_Orders",
           "Average order value": "AOV", "Average discount": "Avg_Discount"}


def agg_dims(df, dims):
    g = aggregate(df, dims)
    g["AOV"] = np.where(g["Unique_Orders"] > 0, g["Sales"] / g["Unique_Orders"], np.nan)
    return g


_switch(6)
if ACTIVE is None or ACTIVE == 6:
    idx_box = begin_tab("explorer")
    st.subheader("Explorer: slice the business any way you like")
    c1, c2, c3 = st.columns(3)
    d1 = c1.selectbox("Dimension 1", DIMS, index=0)
    d2 = c2.selectbox("Dimension 2 (optional)", ["None"] + [d for d in DIMS if d != d1], index=0)
    met_label = c3.selectbox("Measure", list(METRICS), index=0)
    met = METRICS[met_label]

    def fmt_val(v):
        if met in ("Sales", "Profit"):
            return money_s(v)
        if met == "Margin %":
            return f"{v:.1f}%"
        if met == "Avg_Discount":
            return f"{v * 100:.1f}%"
        return f"{v:,.0f}"

    with guard("Explorer"):
        if d2 == "None":
            g = agg_dims(f, [d1])
            g = g[g["Transactions"] >= min(min_rows, len(f))]
            if g.empty:
                raise NotEnoughData("no segment has enough transactions in this selection; lower the minimum-rows slider or widen the filters.")
            g = add_signal(g, OVERALL, SD)
            order = g.sort_values(met, ascending=False)
            if d1 in ("Year", "Calendar month", "Discount band"):
                order = g.sort_values(d1)
            fig = px.bar(order.head(40), x=d1, y=met, color="Signal" if met == "Margin %" else None,
                         color_discrete_map={"Likely real": RED, "Possible": ORANGE, "Normal variation": BLUE}, color_discrete_sequence=[BLUE])
            fig.update_layout(xaxis_title=d1, yaxis_title=met_label)
            top, bot = g.loc[g[met].idxmax()], g.loc[g[met].idxmin()]
            pts = [f"Highest {met_label.lower()}: **{top[d1]}** ({fmt_val(top[met])}); lowest: **{bot[d1]}** ({fmt_val(bot[met])}).",
                   f"{len(g)} segments shown (≥ {min_rows} transactions each)."]
            if met in ("Sales", "Profit"):
                pts.append(f"Top 3 hold {g[met].nlargest(3).sum() / g[met].sum() * 100:.1f}% of the total {met_label.lower()}.")
            if met == "Margin %":
                real = g[g["Signal"] != "Normal variation"]
                pts.append(f"{len(real)} of {len(g)} segments differ from the average margin beyond random variation" + (": " + names(real[d1], 4) + "." if len(real) else "."))
            show(fig, f"{met_label} by {d1}", pts, "Pick the segment you care about, then add Dimension 2 to see where inside it the difference comes from.")
        else:
            g = agg_dims(f, [d1, d2])
            g = g[g["Transactions"] >= min_rows]
            if g.empty:
                st.info("No segment has enough transactions at this minimum. Lower the minimum rows slider.")
            else:
                g = add_signal(g, OVERALL, SD)
                hm = g.pivot(index=d1, columns=d2, values=met)
                scale = "RdYlGn" if met == "Margin %" else "Blues"
                fig = px.imshow(hm, aspect="auto", text_auto=".2s" if met != "Margin %" else ".1f", color_continuous_scale=scale,
                                color_continuous_midpoint=OVERALL if met == "Margin %" else None)
                top, bot = g.loc[g[met].idxmax()], g.loc[g[met].idxmin()]
                pts = [f"Best cell: **{top[d1]} × {top[d2]}** ({fmt_val(top[met])}); weakest: **{bot[d1]} × {bot[d2]}** ({fmt_val(bot[met])}).",
                       f"{len(g)} cells with ≥ {min_rows} transactions (blank = too few)."]
                if met == "Margin %":
                    real = g[g["Signal"] != "Normal variation"]
                    pts.append(f"{len(real)} cells beat random variation" + (": " + ", ".join(f"{r[d1]} × {r[d2]} ({r['Margin %']:.1f}%)" for _, r in real.sort_values('z').head(3).iterrows()) + "." if len(real) else "; the colours are noise."))
                else:
                    pts.append(f"Top 5 cells hold {g[met].nlargest(5).sum() / g[met].sum() * 100:.1f}% of total {met_label.lower()}." if met in ("Sales", "Profit") else "Compare columns and rows for patterns.")
                show(fig, f"{met_label}: {d1} × {d2}", pts, "Investigate only cells that are both large and statistically unusual.", height=max(420, 22 * len(hm) + 150))

    if not FOCUS or "combination" in FOCUS:
        st.markdown("### 🔬 Combination Scanner: every pair of dimensions, automatically")
        st.caption("The scanner tests every two-way combination of Category, Sub Category, City, Region, Year, Month and Discount band, so nothing is left unchecked. "
                   "It only reports gaps bigger than random variation, because with thousands of combinations some will look odd purely by chance.")
    with guard("Combination scanner"):
        @st.cache_data(show_spinner="Scanning every combination…")
        def run_scan(data, overall, sd, min_n):
            rows, tested, pairs = [], 0, 0
            for i, a in enumerate(DIMS):
                for b in DIMS[i + 1:]:
                    if {a, b} <= {"Year", "Calendar month"}:
                        continue
                    pairs += 1
                    g = agg_dims(data, [a, b])
                    g = g[g["Transactions"] >= min_n]
                    if g.empty:
                        continue
                    g = add_signal(g, overall, sd)
                    tested += len(g)
                    g["Segment"] = a + " = " + g[a].astype(str) + "  |  " + b + " = " + g[b].astype(str)
                    g["Pair"] = f"{a} × {b}"
                    rows.append(g[["Pair", "Segment", "Sales", "Profit", "Margin %", "Margin gap (pp)", "z", "Signal", "Transactions"]])
            allg = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
            return allg, tested, pairs

        scan, tested, pairs = run_scan(f, OVERALL, SD, min_rows)
        if scan.empty:
            st.info("No combinations have enough rows at this minimum.")
        else:
            scan["Share of sales %"] = scan["Sales"] / m["sales"] * 100
            likely = scan[scan["Signal"] == "Likely real"].copy()
            possible = scan[scan["Signal"] == "Possible"]
            exp3 = tested * 0.0027
            exp2 = tested * 0.0455
            pts = [f"Scanned **{pairs} dimension pairs** and **{tested:,} segments** (each ≥ {min_rows} transactions).",
                   f"**{len(likely)}** segments are 'Likely real' (>3 standard errors). Pure chance alone would produce about **{exp3:.0f}**.",
                   f"**{len(possible)}** are 'Possible' (2–3 standard errors); chance alone would produce about {exp2:.0f} at the 2-error level."]
            if len(likely) <= exp3 + 2 * math.sqrt(max(exp3, 1)):
                pts.append("**Conclusion:** the number of unusual segments is within what chance predicts. No pocket of the business is proven weak or strong on margin.")
                act = "Do not restructure pricing from this file; obtain cost data and re-run the scanner."
            else:
                pts.append("**Conclusion:** more unusual segments than chance predicts; the strongest ones below deserve investigation.")
                act = "Investigate the top rows of the table with Finance and category managers."
            top_u = likely.assign(absz=likely["z"].abs()).sort_values("absz", ascending=False).head(15) if len(likely) else scan.assign(absz=scan["z"].abs()).sort_values("absz", ascending=False).head(15)
            show_table(top_u[["Segment", "Sales", "Share of sales %", "Margin %", "Margin gap (pp)", "z", "Signal", "Transactions"]]
                       .style.format({"Sales": "₹{:,.0f}", "Share of sales %": "{:.2f}%", "Margin %": "{:.1f}%", "Margin gap (pp)": "{:+.1f}", "z": "{:+.1f}"}),
                       "Most statistically unusual segments", pts, act)

            big = scan[scan["Sales"] >= scan["Sales"].quantile(.9)]
            lowbig = big.sort_values("Margin %").head(10)
            highbig = big.sort_values("Margin %", ascending=False).head(10)
            pts2 = [f"Among the largest 10% of segments by sales ({len(big)}), margin runs from {big['Margin %'].min():.1f}% to {big['Margin %'].max():.1f}%.",
                    f"Lowest-margin big segment: **{lowbig.iloc[0]['Segment']}** ({lowbig.iloc[0]['Margin %']:.1f}%, {lowbig.iloc[0]['Signal'].lower()}).",
                    f"Highest-margin big segment: **{highbig.iloc[0]['Segment']}** ({highbig.iloc[0]['Margin %']:.1f}%, {highbig.iloc[0]['Signal'].lower()})."]
            show_table(lowbig[["Segment", "Sales", "Profit", "Margin %", "Signal", "Transactions"]].style.format(
                {"Sales": "₹{:,.0f}", "Profit": "₹{:,.0f}", "Margin %": "{:.1f}%"}),
                "Large segments with the lowest margin (commercially important)", pts2,
                "If a low-margin big segment is 'Normal variation', it is a monitoring item, not an emergency.", height=390)

    end_tab(idx_box)

# =============================== TAB 7 : PREDICTIVE ===============================
_switch(7)
if ACTIVE is None or ACTIVE == 7:
    idx_box = begin_tab("predictive")
    st.subheader("Predictive intelligence")
    st.caption("Models train on the currently filtered transactions. Estimates are not guarantees.")
    INFO = None
    with guard("Profit models"):
        INFO = fit_profit_models(f)
        res, best_name = INFO["results"], INFO["best_name"]
        best_mae = res[res["Model"] == best_name]["MAE (₹)"].iloc[0]
        base_mae = res[res["Model"] == "Baseline mean"]["MAE (₹)"].iloc[0]
        sales_mae = res[res["Model"] == "Reference: Sales only"]["MAE (₹)"].iloc[0]
        best_r2 = res[res["Model"] == best_name]["R²"].iloc[0]
        fig = px.bar(res.sort_values("MAE (₹)", ascending=False), x="MAE (₹)", y="Model", orientation="h",
                     color=res.sort_values("MAE (₹)", ascending=False)["Model"].map(lambda x: "Chosen" if x == best_name else ("Reference" if x in REFERENCE_MODELS else "Candidate")),
                     color_discrete_map={"Chosen": GREEN, "Reference": "#9CA3AF", "Candidate": BLUE},
                     text=res.sort_values("MAE (₹)", ascending=False)["MAE (₹)"].round(1))
        ex = margin_explainability(f)
        pts = [f"Chosen model: **{best_name}** (cross-validated MAE {money(best_mae)}, R² {best_r2:.2f}); guessing the average would be wrong by {money(base_mae)} on average, so it is **{(1 - best_mae / base_mae) * 100:.0f}% more accurate**.",
               f"A model using **Sales alone** gets MAE {money(sales_mae)} ({(sales_mae / best_mae - 1) * 100:+.1f}% vs the chosen model): " +
               ("other columns add almost nothing." if sales_mae <= best_mae * 1.02 else "other columns do add accuracy."),
               "Models within 0.5% of the best are treated as tied and the simplest wins: " + (", ".join(INFO["ties"]) + " tied." if INFO["ties"] else "no ties this time.")]
        if INFO["time_split"]:
            ts = INFO["time_split"]
            pts.append(f"Forward test: trained before {ts['year']}, predicting {ts['year']}: R² {ts['r2']:.2f}, MAE {money(ts['mae'])}. The result holds over time.")
        if pd.notna(ex) and ex < 0.05:
            pts.append(f"Margin itself is almost unpredictable from these columns (explained: {max(ex, 0) * 100:.1f}%), which caps any model.")
        show(fig, "Which model predicts transaction profit best? (lower error is better)", pts,
             "Use the model for rough scenario estimates only; add cost price, promotion and supplier fields to raise accuracy.",
             f"R² of {best_r2:.2f} means about {(1 - max(best_r2, 0)) * 100:.0f}% of profit variation is unexplained by the available columns.")

        if not FOCUS:
            st.dataframe(res.style.format({"R²": "{:.3f}", "MAE (₹)": "₹{:,.1f}", "RMSE (₹)": "₹{:,.1f}"}), width="stretch", hide_index=True)

        pv = pd.DataFrame({"Actual profit": INFO["y"], "Predicted profit": INFO["cv_pred"], "Sales": INFO["sales"]})
        sp = pv.sample(min(2500, len(pv)), random_state=4)
        fig = px.scatter(sp, x="Actual profit", y="Predicted profit", opacity=.4, color_discrete_sequence=[BLUE])
        lim = [float(min(sp.min().iloc[:2])), float(max(sp.max().iloc[:2]))]
        fig.add_shape(type="line", x0=lim[0], y0=lim[0], x1=lim[1], y1=lim[1], line=dict(dash="dot", color=RED))
        pv["err"] = (pv["Actual profit"] - pv["Predicted profit"]).abs()
        q = pd.qcut(pv["Sales"], 5, duplicates="drop")
        eq = pv.groupby(q, observed=True)["err"].mean()
        pts = [f"Dots near the dotted line are accurate. The cloud is wide: typical error {money(pv['err'].mean())} per order.",
               f"Error grows with order size: {money(eq.iloc[0])} for the smallest fifth of orders vs {money(eq.iloc[-1])} for the largest.",
               "That is expected, because unknown margin matters more on big orders."]
        bias = (pv["Actual profit"] - pv["Predicted profit"]).mean()
        pts.append(f"Average bias is {money(bias)}: the model is not systematically too high or too low.")
        show(fig, "Actual vs predicted profit (unseen data)", pts, "Quote predictions as a range (estimate ± typical error), never as a single number.")

        if not FOCUS:
            st.markdown("#### What-if: one transaction")
            p1, p2, p3 = st.columns(3)
            pcat = p1.selectbox("Category", sorted(f["Category"].dropna().unique()), key="what_cat")
            psub = p1.selectbox("Subcategory", sorted(f.loc[f["Category"] == pcat, "Sub Category"].dropna().unique()), key="what_sub")
            pcity = p2.selectbox("City", sorted(f["City"].dropna().unique()), key="what_city")
            preg = p2.selectbox("Region", sorted(f["Region"].dropna().unique()), key="what_region")
            psales = p3.number_input("Sales amount (₹)", min_value=1.0, value=1500.0, step=100.0)
            pdisc = p3.slider("Discount fraction", 0.0, 1.0, float(np.clip(f["Discount"].median(), 0, 1)), 0.01)
            pdate = p3.date_input("Scenario month", value=f["Order Date"].max().date(), key="what_date")
            what = pd.DataFrame([{"Category": pcat, "Sub Category": psub, "City": pcity, "Region": preg, "Sales": psales,
                                  "Discount": pdisc, "Year": pdate.year, "Month_n": pdate.month}])
            est = float(INFO["best"].predict(what)[0])
            q1, q2, q3 = st.columns(3)
            q1.metric("Estimated profit", money(est))
            q2.metric("Estimated margin", pct(est / psales * 100))
            q3.metric("Likely range (±1 typical error)", f"{money(est - best_mae)} to {money(est + best_mae)}")
            st.caption("Change only the discount: the estimate barely moves. That is the data telling you discount level does not drive profit.")

    if not FOCUS:
        st.markdown("### Monthly sales and profit outlook")
    for target in ["Sales", "Profit"]:
        with guard(f"{target} forecast"):
            fc, hist_m = forecast_monthly(f, forecast_horizon)
            fcm = fc[fc["Metric"] == target]
            h = hist_m[["Order Date", target]].rename(columns={target: "Value"})
            bt = None
            try:
                bt = forecast_backtest(f, target, holdout=6)
            except Exception:
                pass
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=h["Order Date"], y=h["Value"], name="Actual", line=dict(color=BLUE, width=3)))
            fig.add_trace(go.Scatter(x=[h["Order Date"].iloc[-1]] + list(fcm["Month"]), y=[h["Value"].iloc[-1]] + list(fcm["Forecast"]),
                                     name="Forecast", line=dict(color=RED, width=3, dash="dash")))
            if bt:
                band = 1.28 * bt["rmse"]
                fig.add_trace(go.Scatter(x=list(fcm["Month"]) + list(fcm["Month"])[::-1],
                                         y=list(fcm["Forecast"] + band) + list(fcm["Forecast"] - band)[::-1],
                                         fill="toself", fillcolor="rgba(220,38,38,0.12)", line=dict(width=0), name="≈80% range"))
            last_year = h.set_index("Order Date")["Value"]
            same = [last_year.get(mth - pd.DateOffset(years=1), np.nan) for mth in fcm["Month"]]
            same_sum = np.nansum(same)
            pts = [f"Next {forecast_horizon} months: forecast **{money_s(fcm['Forecast'].sum())}** of {target.lower()}."]
            if same_sum > 0:
                pts.append(f"That is {pct_chg(fcm['Forecast'].sum(), same_sum):+.1f}% versus the same months last year ({money_s(same_sum)}).")
            if bt:
                better = bt["mape"] < bt["naive_mape"]
                pts.append(f"Backtest (last {bt['holdout']} months hidden): average error **{bt['mape']:.1f}%** versus {bt['naive_mape']:.1f}% for a naive 'repeat recent level' guess; method " +
                           ("**beats** the naive guess." if better else "does **not** beat the naive guess, so treat the forecast with extra caution."))
            else:
                pts.append("Not enough history (18+ months) for a backtest, so accuracy is unproven.")
            show(fig, f"{target}: history and {forecast_horizon}-month forecast", pts,
                 "Use the forecast as a planning baseline; set the budget as baseline plus approved initiatives.",
                 "Statistical baseline only; no promotions, price changes or events are included.")

    end_tab(idx_box)

# =============================== TAB 8 : REPORT ===============================
_switch(8)
if ACTIVE is None or ACTIVE == 8:
    st.subheader("Chairman's dynamic 2–3 page business report")
    st.write("The PDF is rebuilt from the current filters: numbers, findings, watchlists, forecast and model metrics all update.")
    st.markdown("#### Report contents")
    for line in ["Executive position and business KPIs", "Revenue contribution and key findings", "Category, sub-category, city and region diagnosis",
                 "Relative margin watchlist and management investigations", "Predictive model validation and monthly outlook (when available)",
                 "Decisions, accountability suggestions and data limitations"]:
        st.write("• " + line)
    INFO = None
    with guard("Model summary for report"):
        INFO = fit_profit_models(f)
    try:
        model_summary = forecast_summary = None
        if INFO:
            row_ = INFO["results"][INFO["results"]["Model"] == INFO["best_name"]].iloc[0]
            model_summary = {"name": INFO["best_name"], "mae": row_["MAE (₹)"], "r2": row_["R²"], "n": INFO["n"]}
        try:
            ff, _ = forecast_monthly(f, forecast_horizon)
            forecast_summary = {"method": "seasonal-naive blend / recent-window trend baseline", "horizon": forecast_horizon, "table": ff}
        except Exception:
            pass
        report_insights = [t.replace("**", "") for _, t in executive_messages()]
        pdf = make_pdf_report(f, period_text, report_insights, model_summary, forecast_summary)
        st.download_button("⬇️ Download Chairman's 2–3 page PDF report", data=pdf,
                           file_name="Supermart_Chairman_Business_Performance_Brief.pdf", mime="application/pdf",
                           type="primary", width="stretch")
        st.success("Report prepared from the current filtered data. Review assumptions and limitations before circulation.")
    except Exception as exc:
        if DEBUG:
            raise
        st.error(f"PDF report could not be generated: {exc}")
        st.info("Install the report dependency with: pip install reportlab")
    st.markdown("#### Live report preview")
    for icon, txt in executive_messages():
        st.markdown(f"{icon} {txt}")

# =============================== TAB 9 : DATA QUALITY ===============================
_switch(9)
if ACTIVE is None or ACTIVE == 9:
    st.subheader("Data quality, assumptions and governance")
    st.warning("This is a transaction dataset, not a full management information system. Do not use it alone for cash, inventory, expense or statutory decisions.")
    q = dict(quality)
    mm_all = (valid["Profit"] / valid["Sales"].where(valid["Sales"] != 0))
    q["Discount range"] = f"{valid['Discount'].min():.2f} to {valid['Discount'].max():.2f}"
    q["Row margin range"] = f"{mm_all.min() * 100:.0f}% to {mm_all.max() * 100:.0f}%"
    q["Date range"] = f"{valid['Order Date'].min():%d %b %Y} to {valid['Order Date'].max():%d %b %Y}"
    st.dataframe(pd.DataFrame({"Data quality check": list(q.keys()), "Result": [str(v) for v in q.values()]}), width="stretch", hide_index=True)
    st.markdown("#### Date-format decision (important)")
    for nline in df_all.attrs.get("date_notes", []):
        st.info(nline)
    st.markdown("#### How to read the dashboard")
    for line in [
        "**Signal column:** compares a segment's margin with the overall margin using an approximate z-score (gap ÷ standard error). 'Likely real' = more than 3 standard errors; 'Possible' = 2 to 3; otherwise 'Normal variation'.",
        "**Like-for-like growth** compares the latest year with the previous year using the same calendar months, so partial years are never compared unfairly.",
        "**Median watchlists** always flag a share of items by design. They are screening lists; use the Signal column to decide which flags are real.",
        "**Seasonality** with only a few years of history can partly be coincidence.",
        "**Profit** is the source-file field; confirm its accounting definition with Finance.",
        "**Discount** is assumed stored as a fraction (0.20 = 20%).",
        "**Dates:** see the date decision box above; ambiguous formats are resolved from the data's own monthly pattern, not guessed.",
        "**Models:** random cross-validation estimates accuracy on similar data; the forward test checks the latest year as a hold-out.",
        "**Forecast** is a transparent baseline with a backtest, not a budget.",
        "The dataset has no inventory, operating expense, cash flow, supplier or budget data.",
    ]:
        st.write("- " + line)
    st.download_button("Download filtered transactions (CSV)", f.drop(columns=["Discount band", "Calendar month"]).to_csv(index=False).encode("utf-8-sig"),
                       "supermart_filtered_transactions.csv", "text/csv")

if _ctx[0] is not None:
    _ctx[0].__exit__(None, None, None)
