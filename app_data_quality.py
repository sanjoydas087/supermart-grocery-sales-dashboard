"""
Supermart Grocery Sales Dashboard - Step 1: data loading, date parsing and data quality checks.
Run: streamlit run app_step1_data_quality.py   (supermart.csv must be in the same folder)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Supermart Sales | Step 1", page_icon="🛒", layout="wide")

DATA_PATH = Path(__file__).parent / "supermart.csv"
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




st.title("🛒 Supermart Grocery Sales | Step 1: data and quality checks")
st.caption("Load the CSV, read the dates safely, and check the data before any analysis.")

with st.sidebar:
    st.header("Data source")
    upload = st.file_uploader("Upload Supermart CSV", type=["csv"])
    st.caption("If no file is uploaded, the app looks for supermart.csv beside this file.")

try:
    df_all = load_data(upload if upload is not None else DATA_PATH)
except Exception as exc:
    st.error(f"Unable to load data: {exc}")
    st.info("Required columns: " + ", ".join(REQUIRED))
    st.stop()

quality = data_quality(df_all)
valid = df_all.dropna(subset=["Order Date", "Sales", "Profit"]).copy()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(df_all):,}")
c2.metric("Columns in file", df_all.shape[1] - 3)   # load_data adds Month, Year and Month_n
c3.metric("First order", f"{valid['Order Date'].min():%d %b %Y}")
c4.metric("Last order", f"{valid['Order Date'].max():%d %b %Y}")

st.subheader("Data quality checks")
q = dict(quality)
margin_all = valid["Profit"] / valid["Sales"].where(valid["Sales"] != 0)
q["Discount range"] = f"{valid['Discount'].min():.2f} to {valid['Discount'].max():.2f}"
q["Row margin range"] = f"{margin_all.min() * 100:.0f}% to {margin_all.max() * 100:.0f}%"
st.dataframe(pd.DataFrame({"Check": list(q.keys()), "Result": [str(v) for v in q.values()]}), width="stretch", hide_index=True)

st.subheader("Date-format decision")
for line in df_all.attrs.get("date_notes", []):
    st.info(line)

st.subheader("Preview of the cleaned data")
st.dataframe(df_all.head(50), width="stretch")
