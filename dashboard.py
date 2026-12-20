"""Dashboard analisis Hotel Booking Demand berbasis Streamlit."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent

RAW_FILENAME = "hotel_bookings.csv"
CLEAN_FILENAME = "hotel_bookings_clean.csv"

MONTH_ORDER = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

MONTH_ID_MAP = {
    "January": "Jan",
    "February": "Feb",
    "March": "Mar",
    "April": "Apr",
    "May": "Mei",
    "June": "Jun",
    "July": "Jul",
    "August": "Agu",
    "September": "Sep",
    "October": "Okt",
    "November": "Nov",
    "December": "Des",
}

LEAD_TIME_ORDER = [
    "0-7 hr",
    "8-30 hr",
    "31-90 hr",
    "91-180 hr",
    "181-365 hr",
    ">365 hr",
]

MODEL_NUM_COLS = [
    "lead_time",
    "adr",
    "total_nights",
    "total_guests",
    "previous_cancellations",
    "booking_changes",
    "total_of_special_requests",
    "required_car_parking_spaces",
    "days_in_waiting_list",
]

MODEL_CAT_COLS = [
    "hotel",
    "meal",
    "market_segment",
    "customer_type",
    "deposit_type",
]

# Verified palette matching the .docx report and WCAG AA contrast checks.
# Use TEAL_TEXT (#0F766E) for text/controls; TEAL_MARK (#0D9488) is for chart fills/lines only.
COLORS = {
    "canvas": "#F4F2EC",
    "surface": "#FFFFFF",
    "border": "#CBD5E1",
    "grid": "#E2E8F0",
    "body": "#334155",
    "muted": "#475569",
    "navy": "#0F2942",
    "teal_text": "#0F766E",
    "teal_mark": "#0D9488",
    "ochre_bar": "#B45309",
    "ochre_text": "#9A3412",
    "ochre_bg": "#FFF7ED",
    "crimson": "#B91C1C",
    "crimson_dark": "#881337",
    "crimson_bg": "#FEF2F2",
    "orange_bar": "#C2410C",
    "slate": "#64748B",
}

st.set_page_config(
    page_title="Hotel Booking Demand - Dashboard Analisis",
    layout="wide",
    initial_sidebar_state="expanded",
)


def fmt_int(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{int(round(float(value))):,}".replace(",", ".")


def fmt_dec(value: float | int | None, decimals: int = 2) -> str:
    if value is None or pd.isna(value):
        return "-"
    raw = f"{float(value):,.{decimals}f}"
    return raw.replace(",", "_").replace(".", ",").replace("_", ".")


def fmt_pct(value: float | None, decimals: int = 2, is_ratio: bool = True) -> str:
    if value is None or pd.isna(value):
        return "-"
    pct = float(value) * 100.0 if is_ratio else float(value)
    return f"{fmt_dec(pct, decimals)}%"


def fmt_eur(value: float | None, decimals: int = 2) -> str:
    if value is None or pd.isna(value):
        return "-"
    num = float(value)
    sign = "-" if num < 0 else ""
    return f"{sign}€{fmt_dec(abs(num), decimals)}"


def fmt_signed_pp(value_pp: float | None, decimals: int = 2) -> str:
    if value_pp is None or pd.isna(value_pp):
        return "-"
    sign = "+" if value_pp > 0 else ("-" if value_pp < 0 else "")
    return f"{sign}{fmt_dec(abs(value_pp), decimals)} pp"


def fmt_pvalue(p_value: float | None) -> str:
    if p_value is None or pd.isna(p_value):
        return "-"
    if p_value < 0.001:
        return "< 0,001"
    return fmt_dec(p_value, 4)


def inject_editorial_styles() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Serif:wght@600;700&display=swap');

        :root {{
            --canvas: {COLORS['canvas']};
            --surface: {COLORS['surface']};
            --border: {COLORS['border']};
            --navy: {COLORS['navy']};
            --body: {COLORS['body']};
            --muted: {COLORS['muted']};
            --teal-text: {COLORS['teal_text']};
            --crimson: {COLORS['crimson']};
            --crimson-bg: {COLORS['crimson_bg']};
            --ochre-text: {COLORS['ochre_text']};
            --ochre-bg: {COLORS['ochre_bg']};
            --font-serif: "IBM Plex Serif", Cambria, "Times New Roman", serif;
            --font-sans: "IBM Plex Sans", "Helvetica Neue", Arial, sans-serif;
            --font-num: "IBM Plex Sans", "Helvetica Neue", Arial, sans-serif;
        }}

        .stApp,
        .stApp p,
        .stApp li,
        .stApp label,
        .stApp button,
        .stApp input,
        .stApp table,
        section[data-testid="stSidebar"] {{
            font-family: var(--font-sans);
        }}

        .stApp {{
            background-color: var(--canvas);
            color: var(--body);
            overflow-x: hidden;
        }}

        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }}

        h1, h2, h3, .serif-title {{
            font-family: var(--font-serif) !important;
            color: var(--navy) !important;
            letter-spacing: -0.01em;
        }}

        section[data-testid="stSidebar"] {{
            background-color: var(--surface);
            border-right: 1px solid var(--border);
        }}

        section[data-testid="stSidebar"] .stMarkdown h2,
        section[data-testid="stSidebar"] .stMarkdown h3 {{
            font-family: var(--font-serif) !important;
            color: var(--navy) !important;
            margin-top: 0.25rem;
        }}

        /* Ensure interactive affordances and keyboard focus remain clearly visible. */
        button,
        [role="tab"],
        [role="button"],
        [data-baseweb="select"],
        [data-baseweb="slider"] [role="slider"],
        input[type="radio"],
        label {{
            cursor: pointer;
        }}

        button:focus-visible,
        [role="tab"]:focus-visible,
        [role="slider"]:focus-visible,
        a:focus-visible,
        input:focus-visible {{
            outline: 2px solid var(--navy) !important;
            outline-offset: 2px !important;
        }}

        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.25rem;
            border-bottom: 1px solid var(--border);
            flex-wrap: wrap;
        }}

        .stTabs [data-baseweb="tab"] {{
            min-height: 44px;
            padding: 0.55rem 1rem;
            font-family: var(--font-sans);
            font-size: 0.94rem;
            font-weight: 600;
            color: var(--muted);
            background-color: transparent;
            border-radius: 4px 4px 0 0;
            border-bottom: 2px solid transparent;
        }}

        .stTabs [data-baseweb="tab"]:hover {{
            color: var(--navy);
            background-color: #EFECE6;
        }}

        .stTabs [aria-selected="true"] {{
            color: var(--navy) !important;
            border-bottom: 2px solid var(--navy) !important;
            background-color: var(--surface);
        }}

        div[data-testid="stButton"] > button {{
            min-height: 44px;
            border: 1px solid var(--navy);
            border-radius: 4px;
            color: var(--navy);
            background-color: var(--surface);
            font-weight: 600;
            transition: background-color 120ms ease, color 120ms ease;
        }}

        div[data-testid="stButton"] > button:hover {{
            background-color: var(--navy);
            color: #FFFFFF;
        }}

        .hero-band {{
            background-color: var(--navy);
            border-bottom: 3px solid {COLORS['teal_mark']};
            border-radius: 4px;
            padding: clamp(1.25rem, 3vw, 2rem);
            margin-bottom: 1.35rem;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: flex-end;
            gap: 1.25rem;
        }}

        .hero-main {{
            flex: 1 1 420px;
            min-width: 0;
        }}

        .hero-band h1 {{
            margin: 0 0 0.45rem 0;
            font-family: var(--font-serif) !important;
            font-size: clamp(2rem, 3.2vw, 2.75rem);
            line-height: 1.12;
            letter-spacing: -0.02em;
            font-weight: 700;
            color: #FFFFFF !important;
        }}

        .hero-sub {{
            margin: 0;
            font-size: 0.98rem;
            line-height: 1.5;
            color: #E2E8F0;
            max-width: 68ch;
        }}

        .hero-meta-grid {{
            flex: 0 1 320px;
            border-left: 1px solid rgba(226, 232, 240, 0.28);
            padding-left: 1.15rem;
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.6rem 1.1rem;
            font-variant-numeric: tabular-nums;
        }}

        .hero-meta-label {{
            font-size: 0.74rem;
            color: #E2E8F0;
            letter-spacing: 0.02em;
            margin-bottom: 0.1rem;
        }}

        .hero-meta-value {{
            font-family: var(--font-num);
            font-size: 1.02rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            font-variant-numeric: lining-nums tabular-nums;
            font-feature-settings: "lnum" 1, "tnum" 1;
            color: #99F6E4;
            line-height: 1.25;
        }}

        .kpi-hero-band {{
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-top: 3px solid var(--navy);
            border-radius: 4px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 0.9rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1.25rem;
        }}

        .kpi-hero-primary {{
            flex: 1 1 320px;
            min-width: 0;
        }}

        .kpi-hero-label {{
            font-size: 0.84rem;
            font-weight: 600;
            color: var(--muted);
            margin-bottom: 0.25rem;
        }}

        .kpi-hero-value {{
            font-family: var(--font-num);
            font-size: clamp(2rem, 3vw, 2.45rem);
            font-weight: 700;
            letter-spacing: -0.015em;
            color: var(--navy);
            font-variant-numeric: lining-nums tabular-nums;
            font-feature-settings: "lnum" 1, "tnum" 1;
            line-height: 1.1;
            margin-bottom: 0.3rem;
        }}

        .kpi-hero-copy {{
            flex: 1 1 360px;
            margin: 0;
            font-size: 0.91rem;
            line-height: 1.55;
            color: var(--body);
        }}

        .focal-delta {{
            display: inline-block;
            font-size: 0.86rem;
            font-weight: 600;
            color: var(--teal-text);
            font-variant-numeric: tabular-nums;
        }}

        .focal-delta.risk {{
            color: var(--crimson);
        }}

        .metric-strip {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.85rem;
            margin-bottom: 0.8rem;
        }}

        .metric-cell {{
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-top: 2px solid var(--navy);
            border-radius: 4px;
            padding: 0.95rem 1.1rem;
        }}

        .metric-cell .m-label {{
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--muted);
            margin-bottom: 0.3rem;
        }}

        .metric-cell .m-value {{
            font-family: var(--font-num);
            font-size: 1.5rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            color: var(--navy);
            font-variant-numeric: lining-nums tabular-nums;
            font-feature-settings: "lnum" 1, "tnum" 1;
            line-height: 1.2;
        }}

        .metric-cell .m-sub {{
            font-size: 0.8rem;
            color: var(--muted);
            font-variant-numeric: tabular-nums;
            margin-top: 0.25rem;
            line-height: 1.4;
        }}

        .roc-strip {{
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.65rem 0 0.9rem 0;
        }}

        .roc-cell {{
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-top: 2px solid var(--navy);
            border-radius: 4px;
            padding: 0.75rem 0.9rem;
        }}

        .roc-cell .m-label {{
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--muted);
            margin-bottom: 0.2rem;
        }}

        .roc-cell .m-value {{
            font-family: var(--font-num);
            font-size: 1.3rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            color: var(--navy);
            font-variant-numeric: lining-nums tabular-nums;
            font-feature-settings: "lnum" 1, "tnum" 1;
            line-height: 1.2;
        }}

        .roc-cell .m-sub {{
            font-size: 0.78rem;
            color: var(--teal-text);
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            margin-top: 0.15rem;
        }}

        .ml-metric-grid {{
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.75rem 0 1rem 0;
        }}

        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: var(--surface);
            border: 1px solid var(--border) !important;
            border-top: 2px solid var(--navy) !important;
            border-radius: 4px !important;
            padding: 0.85rem 1.05rem 0.55rem 1.05rem;
        }}

        .callout-editorial {{
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-top: 2px solid var(--navy);
            border-radius: 4px;
            padding: 0.95rem 1.15rem;
            margin-top: 0.5rem;
            font-size: 0.9rem;
            line-height: 1.55;
            color: var(--body);
        }}

        .callout-risk {{
            background-color: var(--crimson-bg);
            border: 1px solid #FECACA;
            border-top: 2px solid var(--crimson);
            border-radius: 4px;
            padding: 0.95rem 1.15rem;
            font-size: 0.9rem;
            line-height: 1.55;
            color: var(--body);
        }}

        .callout-risk strong,
        .callout-risk .risk-head {{
            color: var(--crimson);
        }}

        .callout-warn {{
            background-color: var(--ochre-bg);
            border: 1px solid #FED7AA;
            border-top: 2px solid {COLORS['ochre_bar']};
            border-radius: 4px;
            padding: 0.95rem 1.15rem;
            font-size: 0.9rem;
            line-height: 1.55;
            color: var(--ochre-text);
        }}

        .section-rule {{
            border-top: 3px solid var(--navy);
            padding-top: 0.95rem;
            margin-top: 1.85rem;
            margin-bottom: 0.9rem;
        }}

        .section-rule h2 {{
            margin: 0 0 0.25rem 0;
            font-size: 1.4rem;
            color: var(--navy);
        }}

        .section-rule p {{
            margin: 0;
            font-size: 0.9rem;
            color: var(--muted);
        }}

        .insight-num {{
            font-family: var(--font-num);
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            color: var(--muted);
            font-variant-numeric: lining-nums tabular-nums;
            font-feature-settings: "lnum" 1, "tnum" 1;
            margin-bottom: 0.25rem;
        }}

        .insight-card {{
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-top: 2px solid var(--navy);
            border-radius: 4px;
            padding: 1rem 1.1rem;
            height: 100%;
        }}

        .insight-card.risk-top {{
            border-top: 2px solid var(--crimson);
        }}

        .insight-card.teal-top {{
            border-top: 2px solid var(--teal-text);
        }}

        .insight-card h3 {{
            margin: 0 0 0.45rem 0;
            font-size: 1.02rem;
            line-height: 1.3;
            color: var(--navy);
        }}

        .insight-stat {{
            font-family: var(--font-num);
            font-size: 1.45rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            color: var(--navy);
            font-variant-numeric: lining-nums tabular-nums;
            font-feature-settings: "lnum" 1, "tnum" 1;
            margin-bottom: 0.35rem;
        }}

        .insight-stat.risk {{
            color: var(--crimson);
        }}

        .insight-stat.teal {{
            color: var(--teal-text);
        }}

        .insight-card p {{
            margin: 0 0 0.45rem 0;
            font-size: 0.88rem;
            line-height: 1.5;
            color: var(--body);
        }}

        .insight-action {{
            margin-top: 0.55rem;
            padding-top: 0.5rem;
            border-top: 1px solid var(--grid);
            font-size: 0.84rem;
            color: var(--muted);
            line-height: 1.45;
        }}

        .sidebar-coverage {{
            background-color: var(--canvas);
            border: 1px solid var(--border);
            border-radius: 4px;
            padding: 0.8rem 0.9rem;
            font-size: 0.84rem;
            line-height: 1.5;
            color: var(--body);
            font-variant-numeric: tabular-nums;
            margin-top: 0.75rem;
        }}

        .sidebar-coverage strong {{
            color: var(--navy);
        }}

        .stat-note {{
            font-size: 0.83rem;
            color: var(--muted);
            line-height: 1.45;
            margin: 0.35rem 0 0 0;
        }}

        .empty-state {{
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-top: 2px solid {COLORS['ochre_bar']};
            border-radius: 4px;
            padding: 1.25rem 1.35rem;
            margin: 0.75rem 0 1rem 0;
        }}

        .empty-state h3 {{
            margin: 0 0 0.35rem 0;
            font-size: 1.1rem;
            color: var(--navy);
        }}

        .empty-state p {{
            margin: 0;
            font-size: 0.92rem;
            color: var(--body);
            line-height: 1.5;
        }}

        .footer-note {{
            margin-top: 2rem;
            padding-top: 0.85rem;
            border-top: 1px solid var(--border);
            font-size: 0.82rem;
            color: var(--muted);
            line-height: 1.5;
        }}

        @media (max-width: 960px) {{
            .metric-strip {{
                grid-template-columns: 1fr;
            }}
            .roc-strip,
            .ml-metric-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}

        @media (max-width: 768px) {{
            .hero-band {{
                flex-direction: column;
                align-items: stretch;
            }}
            .hero-meta-grid {{
                border-left: none;
                border-top: 1px solid rgba(226, 232, 240, 0.28);
                padding-left: 0;
                padding-top: 0.85rem;
                flex: 1 1 auto;
            }}
            .kpi-hero-band {{
                flex-direction: column;
                align-items: stretch;
            }}
        }}

        @media (max-width: 640px) {{
            .block-container {{
                padding-left: 0.9rem;
                padding-right: 0.9rem;
            }}
            .roc-strip,
            .ml-metric-grid {{
                grid-template-columns: 1fr;
            }}
            .stTabs [data-baseweb="tab"] {{
                padding: 0.45rem 0.7rem;
                font-size: 0.86rem;
            }}
        }}

        @media (prefers-reduced-motion: reduce) {{
            *, *::before, *::after {{
                animation-duration: 0.01ms !important;
                animation-iteration-count: 1 !important;
                transition-duration: 0.01ms !important;
                scroll-behavior: auto !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def resolve_dataset_path(filename: str) -> tuple[Path | None, list[str]]:
    """Cari file dataset di data/ terlebih dahulu, lalu root folder (beserta .gz)."""
    rel_candidates = [
        f"data/{filename}",
        filename,
        f"data/{filename}.gz",
        f"{filename}.gz",
    ]
    for rel in rel_candidates:
        candidate = BASE_DIR / rel
        if candidate.is_file():
            return candidate, rel_candidates
    return None, rel_candidates


def relative_label(path: Path) -> str:
    try:
        return path.resolve().relative_to(BASE_DIR).as_posix()
    except ValueError:
        return path.name


@st.cache_data(show_spinner=False)
def load_raw_data(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_data(show_spinner=False)
def load_clean_data(path_str: str) -> pd.DataFrame:
    df = pd.read_csv(path_str)
    if "arrival_date_month" in df.columns:
        df["arrival_date_month"] = pd.Categorical(
            df["arrival_date_month"].astype(str),
            categories=MONTH_ORDER,
            ordered=True,
        )
    if "lead_time_bin" in df.columns:
        df["lead_time_bin"] = pd.Categorical(
            df["lead_time_bin"].astype(str),
            categories=LEAD_TIME_ORDER,
            ordered=True,
        )
    if "arrival_date_year" in df.columns:
        df["arrival_date_year"] = df["arrival_date_year"].astype(int)
    return df


@st.cache_data(show_spinner=False)
def compute_cleaning_audit(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> dict:
    dedup = df_raw.drop_duplicates()

    raw_zero_guests = int(
        ((df_raw["adults"] + df_raw["children"].fillna(0) + df_raw["babies"]) == 0).sum()
    )
    dedup_zero_guests = int(
        ((dedup["adults"] + dedup["children"].fillna(0) + dedup["babies"]) == 0).sum()
    )
    after_zero_guests = dedup[
        (dedup["adults"] + dedup["children"].fillna(0) + dedup["babies"]) > 0
    ]

    raw_adr_neg = int((df_raw["adr"] < 0).sum())
    raw_adr_high = int((df_raw["adr"] >= 1000).sum())
    dedup_adr_neg = int((dedup["adr"] < 0).sum())
    dedup_adr_high = int((dedup["adr"] >= 1000).sum())
    after_adr = after_zero_guests[
        (after_zero_guests["adr"] >= 0) & (after_zero_guests["adr"] < 1000)
    ]

    raw_seg_undef = int((df_raw["market_segment"] == "Undefined").sum())
    dedup_seg_undef = int((after_adr["market_segment"] == "Undefined").sum())

    raw_meal_undef = int((df_raw["meal"] == "Undefined").sum())
    dedup_meal_undef = int((dedup["meal"] == "Undefined").sum())

    missing_cols = ["children", "country", "agent", "company"]
    missing_raw = {col: int(df_raw[col].isna().sum()) for col in missing_cols if col in df_raw.columns}
    missing_dedup = {col: int(dedup[col].isna().sum()) for col in missing_cols if col in dedup.columns}

    return {
        "raw_rows": int(df_raw.shape[0]),
        "raw_cols": int(df_raw.shape[1]),
        "clean_rows": int(df_clean.shape[0]),
        "clean_cols": int(df_clean.shape[1]),
        "removed_rows": int(df_raw.shape[0] - df_clean.shape[0]),
        "duplicate_rows": int(df_raw.duplicated().sum()),
        "dedup_rows": int(dedup.shape[0]),
        "dedup_cancel_rate": float(dedup["is_canceled"].mean()),
        "raw_cancel_rate": float(df_raw["is_canceled"].mean()),
        "clean_cancel_rate": float(df_clean["is_canceled"].mean()),
        "raw_adr_mean": float(df_raw["adr"].mean()),
        "clean_adr_mean": float(df_clean["adr"].mean()),
        "raw_adr_median": float(df_raw["adr"].median()),
        "clean_adr_median": float(df_clean["adr"].median()),
        "raw_adr_min": float(df_raw["adr"].min()),
        "raw_adr_max": float(df_raw["adr"].max()),
        "clean_adr_min": float(df_clean["adr"].min()),
        "clean_adr_max": float(df_clean["adr"].max()),
        "raw_zero_guests": raw_zero_guests,
        "dedup_zero_guests": dedup_zero_guests,
        "raw_adr_neg": raw_adr_neg,
        "raw_adr_high": raw_adr_high,
        "dedup_adr_neg": dedup_adr_neg,
        "dedup_adr_high": dedup_adr_high,
        "raw_seg_undef": raw_seg_undef,
        "dedup_seg_undef": dedup_seg_undef,
        "raw_meal_undef": raw_meal_undef,
        "dedup_meal_undef": dedup_meal_undef,
        "missing_raw": missing_raw,
        "missing_dedup": missing_dedup,
        "added_cols": [col for col in df_clean.columns if col not in df_raw.columns],
    }


def format_feature_label(raw_name: str) -> str:
    if raw_name.startswith("num__"):
        return raw_name.replace("num__", "", 1)
    if raw_name.startswith("cat__"):
        trimmed = raw_name.replace("cat__", "", 1)
        for col in MODEL_CAT_COLS:
            prefix = f"{col}_"
            if trimmed.startswith(prefix):
                return f"{col}: {trimmed[len(prefix):]}"
        return trimmed
    return raw_name


@st.cache_data(show_spinner=False)
def train_cancellation_models(df_model: pd.DataFrame) -> dict:
    # reservation_status dan tanggal status dikeluarkan agar tidak terjadi data leakage.
    data = df_model[MODEL_NUM_COLS + MODEL_CAT_COLS + ["is_canceled"]].dropna().copy()
    y = data["is_canceled"].astype(int)
    X_full = data[MODEL_NUM_COLS + MODEL_CAT_COLS]
    X_base = data[["lead_time", "adr"]]

    idx_train, idx_test = train_test_split(
        data.index,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), MODEL_NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), MODEL_CAT_COLS),
        ]
    )

    full_pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    base_pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    full_pipe.fit(X_full.loc[idx_train], y.loc[idx_train])
    base_pipe.fit(X_base.loc[idx_train], y.loc[idx_train])

    y_test = y.loc[idx_test].to_numpy()
    prob_full = full_pipe.predict_proba(X_full.loc[idx_test])[:, 1]
    prob_base = base_pipe.predict_proba(X_base.loc[idx_test])[:, 1]

    fpr_full, tpr_full, _ = roc_curve(y_test, prob_full)
    fpr_base, tpr_base, _ = roc_curve(y_test, prob_base)

    feat_names = full_pipe.named_steps["prep"].get_feature_names_out()
    coefs = full_pipe.named_steps["clf"].coef_[0]
    coef_df = pd.DataFrame(
        {
            "feature": feat_names,
            "label": [format_feature_label(name) for name in feat_names],
            "coef": coefs,
        }
    )
    coef_df["odds_ratio"] = np.exp(np.clip(coef_df["coef"], -20, 20))
    coef_df["abs_coef"] = coef_df["coef"].abs()
    coef_df["direction"] = np.where(
        coef_df["coef"] >= 0,
        "Menaikkan risiko batal",
        "Menurunkan risiko batal",
    )
    coef_df = coef_df.sort_values("abs_coef", ascending=False).reset_index(drop=True)

    return {
        "y_test": y_test,
        "prob_full": prob_full,
        "prob_base": prob_base,
        "fpr_full": fpr_full,
        "tpr_full": tpr_full,
        "auc_full": float(roc_auc_score(y_test, prob_full)),
        "fpr_base": fpr_base,
        "tpr_base": tpr_base,
        "auc_base": float(roc_auc_score(y_test, prob_base)),
        "n_train": int(len(idx_train)),
        "n_test": int(len(idx_test)),
        "coef_df": coef_df,
    }


def apply_chart_theme(
    fig: go.Figure,
    title: str,
    height: int = 360,
    xaxis_title: str = "",
    yaxis_title: str = "",
    show_legend: bool = False,
    margin: dict | None = None,
) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            x=0.0,
            xanchor="left",
            font=dict(
                family='"IBM Plex Serif", Cambria, "Times New Roman", serif',
                size=15,
                color=COLORS["navy"],
            ),
        ),
        font=dict(
            family='"IBM Plex Sans", "Helvetica Neue", Arial, sans-serif',
            size=12,
            color=COLORS["body"],
        ),
        paper_bgcolor=COLORS["surface"],
        plot_bgcolor=COLORS["surface"],
        height=height,
        separators=",.",
        showlegend=show_legend,
        margin=margin or dict(l=52, r=24, t=58, b=48),
        hoverlabel=dict(
            bgcolor=COLORS["navy"],
            bordercolor=COLORS["navy"],
            font=dict(color="#FFFFFF", size=12),
        ),
        xaxis=dict(
            title=dict(text=xaxis_title, font=dict(color=COLORS["muted"], size=12)),
            gridcolor=COLORS["grid"],
            linecolor=COLORS["border"],
            tickfont=dict(color=COLORS["body"]),
            zeroline=False,
        ),
        yaxis=dict(
            title=dict(text=yaxis_title, font=dict(color=COLORS["muted"], size=12)),
            gridcolor=COLORS["grid"],
            linecolor=COLORS["border"],
            tickfont=dict(color=COLORS["body"]),
            zeroline=False,
        ),
    )
    return fig


def init_filter_state(
    hotels: list[str],
    segments: list[str],
    years: list[int],
    lead_bins: list[str],
) -> None:
    defaults = {
        "flt_hotel": hotels,
        "flt_segment": segments,
        "flt_year": years,
        "flt_lead_bin": lead_bins,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = list(val)


def reset_filters_callback(
    hotels: list[str],
    segments: list[str],
    years: list[int],
    lead_bins: list[str],
) -> None:
    st.session_state["flt_hotel"] = list(hotels)
    st.session_state["flt_segment"] = list(segments)
    st.session_state["flt_year"] = list(years)
    st.session_state["flt_lead_bin"] = list(lead_bins)


def render_sidebar(
    df_clean: pd.DataFrame,
    raw_rel: str,
    clean_rel: str,
) -> tuple[pd.DataFrame, dict]:
    hotels = sorted(df_clean["hotel"].dropna().unique().tolist())
    segments = (
        df_clean.loc[df_clean["market_segment"] != "Undefined", "market_segment"]
        .value_counts()
        .index.tolist()
    )
    years = sorted(df_clean["arrival_date_year"].dropna().astype(int).unique().tolist())
    available_bins = [
        b for b in LEAD_TIME_ORDER if b in df_clean["lead_time_bin"].astype(str).unique()
    ]

    init_filter_state(hotels, segments, years, available_bins)

    with st.sidebar:
        st.markdown("### Filter Analisis")
        st.caption(
            "Filter ini berlaku pada seluruh grafik eksploratif, uji statistik, dan panel rekomendasi."
        )

        sel_hotels = st.multiselect(
            "Tipe Hotel",
            options=hotels,
            key="flt_hotel",
            placeholder="Pilih tipe hotel",
        )
        sel_segments = st.multiselect(
            "Segmen Pasar",
            options=segments,
            key="flt_segment",
            placeholder="Pilih segmen pasar",
        )
        sel_years = st.multiselect(
            "Tahun Kedatangan",
            options=years,
            key="flt_year",
            placeholder="Pilih tahun",
        )
        sel_bins = st.multiselect(
            "Kelompok lead_time",
            options=available_bins,
            key="flt_lead_bin",
            placeholder="Pilih rentang lead_time",
        )

        st.button(
            "Reset semua filter",
            on_click=reset_filters_callback,
            args=(hotels, segments, years, available_bins),
            width="stretch",
        )

        mask = (
            df_clean["hotel"].isin(sel_hotels)
            & df_clean["market_segment"].isin(sel_segments)
            & df_clean["arrival_date_year"].isin(sel_years)
            & df_clean["lead_time_bin"].astype(str).isin(sel_bins)
        )
        df_filtered = df_clean.loc[mask].copy()

        coverage = (len(df_filtered) / len(df_clean)) if len(df_clean) else 0.0
        st.markdown(
            f"""
            <div class="sidebar-coverage">
                <strong>Cakupan data aktif</strong><br>
                {fmt_int(len(df_filtered))} dari {fmt_int(len(df_clean))} reservasi ({fmt_pct(coverage, 1)})<br>
                <span style="color:{COLORS['muted']};">Sumber mentah: <code>{html.escape(raw_rel)}</code></span><br>
                <span style="color:{COLORS['muted']};">Sumber bersih: <code>{html.escape(clean_rel)}</code></span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    defaults = {
        "hotels": hotels,
        "segments": segments,
        "years": years,
        "bins": available_bins,
        "selected_hotels": sel_hotels,
        "selected_segments": sel_segments,
        "selected_years": sel_years,
        "selected_bins": sel_bins,
    }
    return df_filtered, defaults


def render_empty_filter_notice(defaults: dict, key_suffix: str) -> None:
    st.markdown(
        """
        <div class="empty-state">
            <h3>Tidak ada reservasi yang cocok dengan filter aktif</h3>
            <p>Salah satu filter sidebar sedang kosong atau kombinasi pilihan tidak memiliki baris pada data bersih. Gunakan tombol di bawah untuk mengembalikan seluruh 87.226 reservasi.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.button(
        "Reset semua filter",
        key=f"reset_empty_{key_suffix}",
        on_click=reset_filters_callback,
        args=(defaults["hotels"], defaults["segments"], defaults["years"], defaults["bins"]),
    )


def render_tab_kotor_vs_bersih(audit: dict, df_filtered: pd.DataFrame) -> None:
    cancel_diff_pp = (audit["clean_cancel_rate"] - audit["raw_cancel_rate"]) * 100.0
    adr_mean_diff = audit["clean_adr_mean"] - audit["raw_adr_mean"]
    adr_median_diff = audit["clean_adr_median"] - audit["raw_adr_median"]

    st.markdown(
        f"""
        <div class="kpi-hero-band">
            <div class="kpi-hero-primary">
                <div class="kpi-hero-label">Koreksi Bias Tingkat Pembatalan (Kotor ke Bersih)</div>
                <div class="kpi-hero-value">{fmt_pct(audit['raw_cancel_rate'])} &rarr; {fmt_pct(audit['clean_cancel_rate'])}</div>
                <div class="focal-delta">{fmt_signed_pp(cancel_diff_pp)} setelah deduplikasi dan penyaringan anomali</div>
            </div>
            <p class="kpi-hero-copy">
                Penghapusan <strong>{fmt_int(audit['duplicate_rows'])}</strong> baris duplikat persis menurunkan tingkat batal dari
                {fmt_pct(audit['raw_cancel_rate'])} menjadi {fmt_pct(audit['dedup_cancel_rate'])} ({fmt_int(audit['dedup_rows'])} baris),
                lalu penyaringan 0 tamu, anomali ADR, dan segmen <code>Undefined</code> menghasilkan angka akhir {fmt_pct(audit['clean_cancel_rate'])}.
                Tanpa tahap ini, estimasi potensi kehilangan pendapatan bias hampir 10 poin persentase.
            </p>
        </div>
        <div class="metric-strip">
            <div class="metric-cell">
                <div class="m-label">Dimensi Dataset</div>
                <div class="m-value">{fmt_int(audit['clean_rows'])} baris</div>
                <div class="m-sub">dari {fmt_int(audit['raw_rows'])} baris (-{fmt_int(audit['removed_rows'])}) | {audit['raw_cols']} &rarr; {audit['clean_cols']} kolom</div>
            </div>
            <div class="metric-cell">
                <div class="m-label">Rata-rata ADR</div>
                <div class="m-value">{fmt_eur(audit['clean_adr_mean'])}</div>
                <div class="m-sub">dari {fmt_eur(audit['raw_adr_mean'])} (+{fmt_eur(adr_mean_diff)}) | rentang {fmt_eur(audit['clean_adr_min'])} s.d. {fmt_eur(audit['clean_adr_max'])}</div>
            </div>
            <div class="metric-cell">
                <div class="m-label">Median ADR</div>
                <div class="m-value">{fmt_eur(audit['clean_adr_median'])}</div>
                <div class="m-sub">dari {fmt_eur(audit['raw_adr_median'])} (+{fmt_eur(adr_median_diff)}) | tahan terhadap nilai ekstrem</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not df_filtered.empty and len(df_filtered) < audit["clean_rows"]:
        st.markdown(
            f'<p class="stat-note">Perbandingan di atas menampilkan tolok ukur penuh sebelum dan sesudah pembersihan. '
            f'Pada filter aktif ({fmt_int(len(df_filtered))} baris): tingkat batal {fmt_pct(df_filtered["is_canceled"].mean())}, '
            f'rata-rata ADR {fmt_eur(df_filtered["adr"].mean())}, median ADR {fmt_eur(df_filtered["adr"].median())}.</p>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    col_wf, col_adr = st.columns([8, 4], gap="medium")

    with col_wf:
        wf_labels = [
            "Data Awal",
            "Duplikat Persis",
            "Anomali 0 Tamu",
            "Anomali ADR",
            "Segmen Undefined",
            "Data Bersih",
        ]
        wf_values = [
            audit["raw_rows"],
            -audit["duplicate_rows"],
            -audit["dedup_zero_guests"],
            -(audit["dedup_adr_neg"] + audit["dedup_adr_high"]),
            -audit["dedup_seg_undef"],
            audit["clean_rows"],
        ]
        wf_text = [
            fmt_int(audit["raw_rows"]),
            f"-{fmt_int(audit['duplicate_rows'])}",
            f"-{fmt_int(audit['dedup_zero_guests'])}",
            f"-{fmt_int(audit['dedup_adr_neg'] + audit['dedup_adr_high'])}",
            f"-{fmt_int(audit['dedup_seg_undef'])}",
            fmt_int(audit["clean_rows"]),
        ]
        fig_wf = go.Figure(
            go.Waterfall(
                measure=["absolute", "relative", "relative", "relative", "relative", "total"],
                x=wf_labels,
                y=wf_values,
                text=wf_text,
                textposition="outside",
                textfont=dict(color=COLORS["navy"], size=11),
                connector=dict(line=dict(color=COLORS["border"], width=1)),
                increasing=dict(marker=dict(color=COLORS["teal_mark"])),
                decreasing=dict(marker=dict(color=COLORS["crimson"])),
                totals=dict(marker=dict(color=COLORS["navy"])),
                hovertemplate="%{x}<br>Jumlah: %{text}<extra></extra>",
            )
        )
        apply_chart_theme(
            fig_wf,
            "Bagaimana 119.390 baris mentah menyusut menjadi 87.226 baris bersih?",
            height=360,
            yaxis_title="Jumlah Baris",
            margin=dict(l=64, r=24, t=58, b=64),
        )
        fig_wf.update_yaxes(range=[0, audit["raw_rows"] * 1.15])
        st.plotly_chart(fig_wf, width="stretch")

    with col_adr:
        fig_adr = go.Figure()
        categories = ["Rata-rata ADR", "Median ADR"]
        raw_vals = [audit["raw_adr_mean"], audit["raw_adr_median"]]
        clean_vals = [audit["clean_adr_mean"], audit["clean_adr_median"]]
        fig_adr.add_trace(
            go.Bar(
                name="Dataset Kotor",
                x=categories,
                y=raw_vals,
                marker_color=COLORS["slate"],
                text=[fmt_eur(v) for v in raw_vals],
                textposition="outside",
                textfont=dict(color=COLORS["navy"], size=11),
                hovertemplate="%{x} (Kotor): %{text}<extra></extra>",
            )
        )
        fig_adr.add_trace(
            go.Bar(
                name="Dataset Bersih",
                x=categories,
                y=clean_vals,
                marker_color=COLORS["teal_mark"],
                text=[fmt_eur(v) for v in clean_vals],
                textposition="outside",
                textfont=dict(color=COLORS["navy"], size=11),
                hovertemplate="%{x} (Bersih): %{text}<extra></extra>",
            )
        )
        apply_chart_theme(
            fig_adr,
            "Pergeseran rata-rata dan median ADR setelah anomali dihapus",
            height=360,
            yaxis_title="ADR (EUR)",
            show_legend=True,
            margin=dict(l=56, r=20, t=58, b=52),
        )
        fig_adr.update_layout(
            barmode="group",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        )
        fig_adr.update_yaxes(range=[0, max(clean_vals) * 1.24])
        st.plotly_chart(fig_adr, width="stretch")

    st.markdown("#### Ringkasan Audit Pembersihan")
    m_raw = audit["missing_raw"]
    m_ded = audit["missing_dedup"]
    audit_rows = [
        {
            "Komponen Audit": "Dimensi awal (kotor)",
            "Temuan Mentah": f"{fmt_int(audit['raw_rows'])} baris x {audit['raw_cols']} kolom",
            "Setelah Deduplikasi": f"{fmt_int(audit['dedup_rows'])} baris x {audit['raw_cols']} kolom",
            "Tindakan Pembersihan": "Berkas asli Kaggle hotel_bookings.csv dijadikan tolok ukur audit.",
        },
        {
            "Komponen Audit": "Baris duplikat persis",
            "Temuan Mentah": f"{fmt_int(audit['duplicate_rows'])} baris",
            "Setelah Deduplikasi": "0 baris",
            "Tindakan Pembersihan": f"Dihapus dengan drop_duplicates; tingkat batal turun {fmt_pct(audit['raw_cancel_rate'])} ke {fmt_pct(audit['dedup_cancel_rate'])}.",
        },
        {
            "Komponen Audit": "Anomali 0 tamu",
            "Temuan Mentah": f"{fmt_int(audit['raw_zero_guests'])} baris",
            "Setelah Deduplikasi": f"{fmt_int(audit['dedup_zero_guests'])} baris",
            "Tindakan Pembersihan": "Dihapus karena reservasi tanpa tamu (adults + children + babies = 0) tidak valid.",
        },
        {
            "Komponen Audit": "Anomali ADR (< €0 / >= €1.000)",
            "Temuan Mentah": f"{fmt_int(audit['raw_adr_neg'])} / {fmt_int(audit['raw_adr_high'])} baris ({fmt_eur(audit['raw_adr_min'])} dan {fmt_eur(audit['raw_adr_max'])})",
            "Setelah Deduplikasi": f"{fmt_int(audit['dedup_adr_neg'])} / {fmt_int(audit['dedup_adr_high'])} baris",
            "Tindakan Pembersihan": f"Difilter pada rentang €0,00 <= ADR < €1.000,00 (rentang bersih {fmt_eur(audit['clean_adr_min'])} s.d. {fmt_eur(audit['clean_adr_max'])}).",
        },
        {
            "Komponen Audit": "Kategori Undefined (market_segment)",
            "Temuan Mentah": f"{fmt_int(audit['raw_seg_undef'])} baris",
            "Setelah Deduplikasi": f"{fmt_int(audit['dedup_seg_undef'])} baris",
            "Tindakan Pembersihan": "Dihapus karena hanya n=2 (keduanya batal, memicu bias 100% pada grafik segmen).",
        },
        {
            "Komponen Audit": "Kategori Undefined (meal)",
            "Temuan Mentah": f"{fmt_int(audit['raw_meal_undef'])} baris",
            "Setelah Deduplikasi": f"{fmt_int(audit['dedup_meal_undef'])} baris",
            "Tindakan Pembersihan": "Digabung ke kategori SC (Self Catering) sesuai definisi kamus data.",
        },
        {
            "Komponen Audit": "Missing values: children / country",
            "Temuan Mentah": f"{fmt_int(m_raw.get('children', 0))} / {fmt_int(m_raw.get('country', 0))} baris",
            "Setelah Deduplikasi": f"{fmt_int(m_ded.get('children', 0))} / {fmt_int(m_ded.get('country', 0))} baris",
            "Tindakan Pembersihan": "children diisi 0 (integer); country diisi 'Unknown'.",
        },
        {
            "Komponen Audit": "Missing values: agent / company",
            "Temuan Mentah": f"{fmt_int(m_raw.get('agent', 0))} / {fmt_int(m_raw.get('company', 0))} baris",
            "Setelah Deduplikasi": f"{fmt_int(m_ded.get('agent', 0))} / {fmt_int(m_ded.get('company', 0))} baris",
            "Tindakan Pembersihan": "Kolom company (>94% kosong) dihapus; dibuat indikator biner has_agent dan has_company.",
        },
        {
            "Komponen Audit": "Dimensi bersih dan fitur turunan",
            "Temuan Mentah": "-",
            "Setelah Deduplikasi": f"{fmt_int(audit['clean_rows'])} baris x {audit['clean_cols']} kolom",
            "Tindakan Pembersihan": "Kolom tambahan: " + ", ".join(audit["added_cols"]) + ".",
        },
    ]
    st.dataframe(pd.DataFrame(audit_rows), hide_index=True, width="stretch")


def render_tab_visualisasi_laporan(
    df_filtered: pd.DataFrame,
    benchmark_ml: dict,
    defaults: dict,
) -> None:
    if df_filtered.empty:
        render_empty_filter_notice(defaults, "tab2")
        return

    row1_left, row1_right = st.columns([5, 7], gap="medium")

    with row1_left:
        hotel_stats = (
            df_filtered.groupby("hotel", observed=True)
            .agg(n=("is_canceled", "size"), cancel_rate=("is_canceled", "mean"))
            .reindex(["City Hotel", "Resort Hotel"])
            .dropna(subset=["n"])
            .reset_index()
        )
        hotel_stats["cancel_pct"] = hotel_stats["cancel_rate"] * 100.0
        bar_colors = [
            COLORS["navy"] if h == "City Hotel" else COLORS["teal_mark"]
            for h in hotel_stats["hotel"]
        ]
        fig_hotel = go.Figure(
            go.Bar(
                x=hotel_stats["hotel"],
                y=hotel_stats["cancel_pct"],
                marker_color=bar_colors,
                text=[fmt_pct(r, 1, is_ratio=False) for r in hotel_stats["cancel_pct"]],
                textposition="outside",
                textfont=dict(color=COLORS["navy"], size=12),
                customdata=[fmt_int(n) for n in hotel_stats["n"]],
                hovertemplate="%{x}<br>Tingkat batal: %{text}<br>Jumlah reservasi: %{customdata}<extra></extra>",
                width=0.55,
            )
        )
        apply_chart_theme(
            fig_hotel,
            "(a) Tingkat batal City Hotel vs Resort Hotel",
            height=340,
            yaxis_title="Tingkat Pembatalan (%)",
        )
        max_h = float(hotel_stats["cancel_pct"].max()) if not hotel_stats.empty else 40.0
        fig_hotel.update_yaxes(range=[0, max(max_h * 1.28, 10.0)])
        st.plotly_chart(fig_hotel, width="stretch")

    with row1_right:
        monthly = (
            df_filtered.groupby(["arrival_date_month", "hotel"], observed=True)["adr"]
            .mean()
            .unstack()
            .reindex(MONTH_ORDER)
        )
        month_labels = [MONTH_ID_MAP[m] for m in MONTH_ORDER]
        fig_adr = go.Figure()
        hotel_specs = [
            ("City Hotel", COLORS["navy"], "circle", 12),
            ("Resort Hotel", COLORS["teal_mark"], "square", 12),
        ]
        for h_name, color, symbol, yshift in hotel_specs:
            if h_name not in monthly.columns:
                continue
            series = monthly[h_name]
            if series.dropna().empty:
                continue
            fig_adr.add_trace(
                go.Scatter(
                    x=month_labels,
                    y=series.values,
                    mode="lines+markers",
                    name=h_name,
                    line=dict(color=color, width=2.4),
                    marker=dict(color=color, symbol=symbol, size=7),
                    customdata=[fmt_eur(v) if pd.notna(v) else "-" for v in series.values],
                    hovertemplate=f"{h_name}<br>Bulan: %{{x}}<br>ADR rata-rata: %{{customdata}}<extra></extra>",
                )
            )
            peak_month = series.idxmax()
            peak_val = float(series.loc[peak_month])
            peak_label = MONTH_ID_MAP.get(str(peak_month), str(peak_month))
            fig_adr.add_annotation(
                x=peak_label,
                y=peak_val,
                text=f"Puncak {peak_label}: {fmt_eur(peak_val)}",
                showarrow=True,
                arrowhead=2,
                ax=0,
                ay=-28 if h_name == "Resort Hotel" else 28,
                font=dict(
                    size=11,
                    color=COLORS["navy"] if h_name == "City Hotel" else COLORS["teal_text"],
                ),
                bgcolor=COLORS["surface"],
                bordercolor=COLORS["border"],
                borderwidth=1,
            )

        apply_chart_theme(
            fig_adr,
            "(b) Tren musiman rata-rata ADR bulanan (Jan-Des)",
            height=340,
            yaxis_title="Rata-rata ADR (EUR)",
            show_legend=True,
            margin=dict(l=58, r=28, t=58, b=46),
        )
        fig_adr.update_layout(
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0)
        )
        st.plotly_chart(fig_adr, width="stretch")

    row2_left, row2_right = st.columns([6, 6], gap="medium")

    with row2_left:
        lt_stats = (
            df_filtered.groupby("lead_time_bin", observed=True)
            .agg(n=("is_canceled", "size"), cancel_rate=("is_canceled", "mean"))
            .reindex(LEAD_TIME_ORDER)
            .dropna(subset=["n"])
            .reset_index()
        )
        lt_stats["cancel_pct"] = lt_stats["cancel_rate"] * 100.0
        lt_color_map = {
            "0-7 hr": COLORS["teal_text"],
            "8-30 hr": COLORS["teal_mark"],
            "31-90 hr": COLORS["ochre_bar"],
            "91-180 hr": COLORS["orange_bar"],
            "181-365 hr": COLORS["crimson"],
            ">365 hr": COLORS["crimson_dark"],
        }
        fig_lt = go.Figure(
            go.Bar(
                x=lt_stats["lead_time_bin"].astype(str),
                y=lt_stats["cancel_pct"],
                marker_color=[lt_color_map.get(str(b), COLORS["navy"]) for b in lt_stats["lead_time_bin"]],
                text=[fmt_pct(r, 1, is_ratio=False) for r in lt_stats["cancel_pct"]],
                textposition="outside",
                textfont=dict(color=COLORS["navy"], size=11),
                customdata=[fmt_int(n) for n in lt_stats["n"]],
                hovertemplate="Rentang: %{x}<br>Tingkat batal: %{text}<br>Jumlah reservasi: %{customdata}<extra></extra>",
            )
        )
        apply_chart_theme(
            fig_lt,
            "(c) Risiko pembatalan per kelompok lead_time",
            height=350,
            xaxis_title="Kelompok Jarak Pemesanan",
            yaxis_title="Tingkat Pembatalan (%)",
        )
        max_lt = float(lt_stats["cancel_pct"].max()) if not lt_stats.empty else 50.0
        fig_lt.update_yaxes(range=[0, max(max_lt * 1.25, 10.0)])
        st.plotly_chart(fig_lt, width="stretch")

    with row2_right:
        seg_df = df_filtered.loc[df_filtered["market_segment"] != "Undefined"]
        seg_stats = (
            seg_df.groupby("market_segment", observed=True)
            .agg(n=("is_canceled", "size"), cancel_rate=("is_canceled", "mean"))
            .reset_index()
        )
        seg_stats["cancel_pct"] = seg_stats["cancel_rate"] * 100.0
        seg_stats = seg_stats.sort_values("cancel_pct", ascending=True)

        seg_colors = []
        for _, row in seg_stats.iterrows():
            if row["market_segment"] == "Online TA" or row["cancel_pct"] >= 32:
                seg_colors.append(COLORS["crimson"])
            elif row["market_segment"] == "Groups" or row["cancel_pct"] >= 24:
                seg_colors.append(COLORS["ochre_bar"])
            else:
                seg_colors.append(COLORS["teal_mark"])

        fig_seg = go.Figure(
            go.Bar(
                y=seg_stats["market_segment"],
                x=seg_stats["cancel_pct"],
                orientation="h",
                marker_color=seg_colors,
                text=[fmt_pct(r, 1, is_ratio=False) for r in seg_stats["cancel_pct"]],
                textposition="outside",
                textfont=dict(color=COLORS["navy"], size=11),
                customdata=[fmt_int(n) for n in seg_stats["n"]],
                hovertemplate="Segmen: %{y}<br>Tingkat batal: %{text}<br>Jumlah reservasi: %{customdata}<extra></extra>",
            )
        )
        apply_chart_theme(
            fig_seg,
            "(d) Tingkat batal per market_segment (tanpa Undefined)",
            height=350,
            xaxis_title="Tingkat Pembatalan (%)",
            margin=dict(l=110, r=42, t=58, b=48),
        )
        max_seg = float(seg_stats["cancel_pct"].max()) if not seg_stats.empty else 40.0
        fig_seg.update_xaxes(range=[0, max(max_seg * 1.24, 10.0)])
        st.plotly_chart(fig_seg, width="stretch")

    y_te = benchmark_ml["y_test"]
    pred_full = (benchmark_ml["prob_full"] >= 0.50).astype(int)
    pred_base = (benchmark_ml["prob_base"] >= 0.50).astype(int)
    auc_gain = benchmark_ml["auc_full"] - benchmark_ml["auc_base"]

    st.markdown(
        f"""
        <div class='section-rule'>
            <h2>(e) Tolok Ukur Kurva ROC: Logistic Regression L2 vs Baseline</h2>
            <p>Evaluasi pada data bersih penuh (split terstratifikasi 80:20, n uji = {fmt_int(benchmark_ml['n_test'])}, tanpa <code>reservation_status</code>).</p>
        </div>
        <div class="roc-strip">
            <div class="roc-cell">
                <div class="m-label">ROC-AUC</div>
                <div class="m-value">{fmt_dec(benchmark_ml['auc_full'], 3)}</div>
                <div class="m-sub">Baseline {fmt_dec(benchmark_ml['auc_base'], 3)} (+{fmt_dec(auc_gain, 3)})</div>
            </div>
            <div class="roc-cell">
                <div class="m-label">Akurasi (0,50)</div>
                <div class="m-value">{fmt_pct(accuracy_score(y_te, pred_full), 1)}</div>
                <div class="m-sub">Baseline {fmt_pct(accuracy_score(y_te, pred_base), 1)}</div>
            </div>
            <div class="roc-cell">
                <div class="m-label">Precision (Batal)</div>
                <div class="m-value">{fmt_dec(precision_score(y_te, pred_full, zero_division=0), 3)}</div>
                <div class="m-sub">Baseline {fmt_dec(precision_score(y_te, pred_base, zero_division=0), 3)}</div>
            </div>
            <div class="roc-cell">
                <div class="m-label">Recall (Batal)</div>
                <div class="m-value">{fmt_dec(recall_score(y_te, pred_full, zero_division=0), 3)}</div>
                <div class="m-sub">Baseline {fmt_dec(recall_score(y_te, pred_base, zero_division=0), 3)}</div>
            </div>
            <div class="roc-cell">
                <div class="m-label">F1-Score (Batal)</div>
                <div class="m-value">{fmt_dec(f1_score(y_te, pred_full, zero_division=0), 3)}</div>
                <div class="m-sub">Baseline {fmt_dec(f1_score(y_te, pred_base, zero_division=0), 3)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fig_roc = go.Figure()
    fig_roc.add_trace(
        go.Scatter(
            x=benchmark_ml["fpr_full"],
            y=benchmark_ml["tpr_full"],
            mode="lines",
            name=f"Logistic Regression L2 (AUC = {fmt_dec(benchmark_ml['auc_full'], 3)})",
            line=dict(color=COLORS["teal_mark"], width=2.8),
            hovertemplate="FPR: %{x:.3f}<br>TPR (Recall): %{y:.3f}<extra>Logistic Regression L2</extra>",
        )
    )
    fig_roc.add_trace(
        go.Scatter(
            x=benchmark_ml["fpr_base"],
            y=benchmark_ml["tpr_base"],
            mode="lines",
            name=f"Baseline lead_time + adr (AUC = {fmt_dec(benchmark_ml['auc_base'], 3)})",
            line=dict(color=COLORS["navy"], width=2.1, dash="dashdot"),
            hovertemplate="FPR: %{x:.3f}<br>TPR (Recall): %{y:.3f}<extra>Baseline</extra>",
        )
    )
    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Guess (AUC = 0,500)",
            line=dict(color=COLORS["slate"], width=1.4, dash="dash"),
            hoverinfo="skip",
        )
    )
    apply_chart_theme(
        fig_roc,
        f"Kurva ROC Logistic Regression L2 vs Baseline (n uji = {fmt_int(benchmark_ml['n_test'])})",
        height=410,
        xaxis_title="False Positive Rate (1 - Specificity)",
        yaxis_title="True Positive Rate (Recall)",
        show_legend=True,
        margin=dict(l=58, r=28, t=58, b=54),
    )
    fig_roc.update_layout(
        legend=dict(
            x=0.98,
            y=0.04,
            xanchor="right",
            yanchor="bottom",
            bgcolor="rgba(255,255,255,0.94)",
            bordercolor=COLORS["border"],
            borderwidth=1,
        )
    )
    fig_roc.update_xaxes(range=[0, 1])
    fig_roc.update_yaxes(range=[0, 1.02])
    st.plotly_chart(fig_roc, width="stretch")
    st.markdown(
        '<p class="stat-note">Untuk mengubah ambang probabilitas, melihat Confusion Matrix, dan memeriksa koefisien model, buka tab <strong>4. Evaluasi &amp; Interpretasi Model ML</strong>.</p>',
        unsafe_allow_html=True,
    )


def render_tab_pendalaman(df_filtered: pd.DataFrame, defaults: dict) -> None:
    if df_filtered.empty:
        render_empty_filter_notice(defaults, "tab3")
        return

    col_dep_info, col_dep_chart = st.columns([5, 7], gap="medium")

    dep_stats = (
        df_filtered.groupby("deposit_type", observed=True)
        .agg(
            n=("is_canceled", "size"),
            canceled=("is_canceled", "sum"),
            cancel_rate=("is_canceled", "mean"),
        )
        .reset_index()
    )
    dep_stats["cancel_pct"] = dep_stats["cancel_rate"] * 100.0
    dep_stats = dep_stats.sort_values("cancel_pct", ascending=False)

    with col_dep_chart:
        dep_colors = [
            COLORS["crimson"]
            if d == "Non Refund"
            else (COLORS["navy"] if d == "No Deposit" else COLORS["teal_mark"])
            for d in dep_stats["deposit_type"]
        ]
        fig_dep = go.Figure(
            go.Bar(
                x=dep_stats["deposit_type"],
                y=dep_stats["cancel_pct"],
                marker_color=dep_colors,
                text=[
                    f"{fmt_pct(r, 2, is_ratio=False)}<br>(n={fmt_int(n)})"
                    for r, n in zip(dep_stats["cancel_pct"], dep_stats["n"])
                ],
                textposition="outside",
                textfont=dict(color=COLORS["navy"], size=11),
                hovertemplate="Tipe deposit: %{x}<br>Tingkat batal: %{y:.2f}%<extra></extra>",
                width=0.52,
            )
        )
        apply_chart_theme(
            fig_dep,
            "Anomali tipe deposit: tingkat pembatalan per deposit_type",
            height=360,
            yaxis_title="Tingkat Pembatalan (%)",
        )
        max_dep = float(dep_stats["cancel_pct"].max()) if not dep_stats.empty else 100.0
        fig_dep.update_yaxes(range=[0, max(max_dep * 1.24, 20.0)])
        st.plotly_chart(fig_dep, width="stretch")

    with col_dep_info:
        ct = pd.crosstab(df_filtered["deposit_type"], df_filtered["is_canceled"])
        non_refund_row = dep_stats.loc[dep_stats["deposit_type"] == "Non Refund"]
        if not non_refund_row.empty:
            nr_rate = float(non_refund_row["cancel_rate"].iloc[0])
            nr_count = int(non_refund_row["n"].iloc[0])
            st.markdown(
                f"""
                <div class="callout-risk">
                    <div class="risk-head"><strong>Temuan Anomali: Non Refund ({fmt_pct(nr_rate)})</strong></div>
                    Pada data terfilter terdapat <strong>{fmt_int(nr_count)}</strong> reservasi bertipe <code>Non Refund</code>.
                    Tingkat batal yang jauh di atas <code>No Deposit</code> bertentangan dengan intuisi bisnis dan
                    mengindikasikan kemungkinan kendala pencatatan deposit atau kegagalan konfirmasi agen/grup di sistem PMS.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="callout-warn">
                    Filter aktif tidak mencakup reservasi bertipe <code>Non Refund</code>.
                    Perluas filter segmen pasar, tahun, atau hotel untuk meninjau anomali <code>Non Refund</code> (94,70% pada data penuh).
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
        dep_table = pd.DataFrame(
            {
                "Tipe Deposit": dep_stats["deposit_type"],
                "Reservasi": [fmt_int(v) for v in dep_stats["n"]],
                "Batal": [fmt_int(v) for v in dep_stats["canceled"]],
                "Tingkat Batal": [fmt_pct(v) for v in dep_stats["cancel_rate"]],
            }
        )
        st.dataframe(dep_table, hide_index=True, width="stretch")

        if ct.shape[0] >= 2 and ct.shape[1] >= 2:
            chi2, p_chi, dof, _ = chi2_contingency(ct)
            st.markdown(
                f'<p class="stat-note"><strong>Uji Chi-Square Independensi:</strong> '
                f'chi2 = {fmt_dec(chi2, 2)}, df = {dof}, p = {fmt_pvalue(p_chi)}. '
                f'Terdapat keterkaitan signifikan antara tipe deposit dan status pembatalan.</p>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<p class="stat-note">Uji Chi-Square tidak dihitung karena filter aktif hanya menyisakan kurang dari dua kategori deposit atau satu kelas status pembatalan.</p>',
                unsafe_allow_html=True,
            )

    st.markdown("<div class='section-rule'><h2>Distribusi lead_time: Reservasi Batal vs Check-in</h2><p>Perbandingan kepadatan jarak pemesanan (hari sebelum kedatangan) beserta garis median masing-masing kelompok.</p></div>", unsafe_allow_html=True)

    lt_canceled = df_filtered.loc[df_filtered["is_canceled"] == 1, "lead_time"].dropna()
    lt_checkin = df_filtered.loc[df_filtered["is_canceled"] == 0, "lead_time"].dropna()

    col_hist, col_mw = st.columns([8, 4], gap="medium")

    with col_hist:
        fig_dist = go.Figure()
        if not lt_checkin.empty:
            fig_dist.add_trace(
                go.Histogram(
                    x=lt_checkin,
                    name=f"Check-in (n={fmt_int(len(lt_checkin))})",
                    histnorm="percent",
                    xbins=dict(start=0, end=max(450, float(df_filtered["lead_time"].max())), size=15),
                    marker_color=COLORS["teal_mark"],
                    opacity=0.62,
                    hovertemplate="Lead time: %{x} hari<br>Porsi Check-in: %{y:.2f}%<extra></extra>",
                )
            )
        if not lt_canceled.empty:
            fig_dist.add_trace(
                go.Histogram(
                    x=lt_canceled,
                    name=f"Batal (n={fmt_int(len(lt_canceled))})",
                    histnorm="percent",
                    xbins=dict(start=0, end=max(450, float(df_filtered["lead_time"].max())), size=15),
                    marker_color=COLORS["crimson"],
                    opacity=0.58,
                    hovertemplate="Lead time: %{x} hari<br>Porsi Batal: %{y:.2f}%<extra></extra>",
                )
            )

        if not lt_checkin.empty:
            med_in = float(lt_checkin.median())
            fig_dist.add_vline(
                x=med_in,
                line_width=2,
                line_dash="dash",
                line_color=COLORS["teal_text"],
                annotation_text=f"Median Check-in: {fmt_int(med_in)} hr",
                annotation_position="top right",
                annotation_font=dict(color=COLORS["teal_text"], size=11),
            )
        if not lt_canceled.empty:
            med_can = float(lt_canceled.median())
            fig_dist.add_vline(
                x=med_can,
                line_width=2,
                line_dash="dash",
                line_color=COLORS["crimson"],
                annotation_text=f"Median Batal: {fmt_int(med_can)} hr",
                annotation_position="top",
                annotation_font=dict(color=COLORS["crimson"], size=11),
                annotation_yshift=-18,
            )

        apply_chart_theme(
            fig_dist,
            "Reservasi yang batal cenderung dipesan lebih awal dibanding tamu check-in",
            height=360,
            xaxis_title="Jarak Pemesanan / lead_time (hari)",
            yaxis_title="Persentase dalam Kelompok (%)",
            show_legend=True,
            margin=dict(l=58, r=24, t=64, b=48),
        )
        fig_dist.update_layout(
            barmode="overlay",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        )
        max_x_view = min(500.0, max(120.0, float(df_filtered["lead_time"].quantile(0.995))))
        fig_dist.update_xaxes(range=[0, max_x_view])
        st.plotly_chart(fig_dist, width="stretch")

    with col_mw:
        summary_rows = []
        for label, series in [("Batal (1)", lt_canceled), ("Check-in (0)", lt_checkin)]:
            if series.empty:
                summary_rows.append(
                    {"Kelompok": label, "n": "0", "Median": "-", "Rata-rata": "-", "Q1 - Q3": "-"}
                )
            else:
                summary_rows.append(
                    {
                        "Kelompok": label,
                        "n": fmt_int(len(series)),
                        "Median": f"{fmt_int(series.median())} hr",
                        "Rata-rata": f"{fmt_dec(series.mean(), 2)} hr",
                        "Q1 - Q3": f"{fmt_int(series.quantile(0.25))} - {fmt_int(series.quantile(0.75))} hr",
                    }
                )
        st.markdown("#### Statistik Kuartil lead_time")
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")

        if len(lt_canceled) > 0 and len(lt_checkin) > 0:
            u_stat, p_mw = mannwhitneyu(lt_canceled, lt_checkin, alternative="greater")
            st.markdown(
                f"""
                <div class="callout-editorial">
                    <strong>Uji Mann-Whitney U (satu arah: batal &gt; check-in)</strong><br>
                    U = {fmt_dec(u_stat, 1)}<br>
                    p = {fmt_pvalue(p_mw)}<br>
                    Median selisih: {fmt_int(lt_canceled.median() - lt_checkin.median())} hari
                    lebih awal pada reservasi batal.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="callout-warn">Uji Mann-Whitney U memerlukan kedua kelompok (Batal dan Check-in) terisi pada data terfilter.</div>',
                unsafe_allow_html=True,
            )


def render_tab_model_ml(
    df_filtered: pd.DataFrame,
    benchmark_ml: dict,
) -> None:
    with st.container(border=True):
        ctrl_left, ctrl_right = st.columns([6, 6], gap="medium")
        with ctrl_left:
            scope_option = st.radio(
                "Sumber data evaluasi model",
                options=[
                    "Data bersih penuh (benchmark laporan)",
                    "Subset data terfilter aktif",
                ],
                horizontal=True,
                help="Mode benchmark mempertahankan hasil identik dengan laporan .docx (n uji = 17.446). Mode subset melatih ulang model pada filter sidebar aktif.",
            )
        with ctrl_right:
            threshold = st.slider(
                "Ambang probabilitas prediksi batal",
                min_value=0.10,
                max_value=0.90,
                value=0.50,
                step=0.05,
                format="%.2f",
                help="Reservasi dengan probabilitas batal >= ambang akan diprediksi sebagai Batal (1).",
            )

    active_ml = benchmark_ml
    scope_note = f"Split terstratifikasi 80:20 pada data bersih penuh (latih: {fmt_int(benchmark_ml['n_train'])}, uji: {fmt_int(benchmark_ml['n_test'])})."
    if scope_option == "Subset data terfilter aktif":
        cls_counts = df_filtered["is_canceled"].value_counts() if not df_filtered.empty else pd.Series(dtype=int)
        if len(df_filtered) >= 200 and cls_counts.get(0, 0) >= 20 and cls_counts.get(1, 0) >= 20:
            with st.spinner("Melatih ulang Logistic Regression L2 pada subset terfilter..."):
                active_ml = train_cancellation_models(df_filtered)
            scope_note = (
                f"Model dilatih ulang pada subset terfilter "
                f"(latih: {fmt_int(active_ml['n_train'])}, uji: {fmt_int(active_ml['n_test'])})."
            )
        else:
            st.markdown(
                """
                <div class="callout-warn">
                    Subset terfilter terlalu kecil untuk pembagian latih-uji terstratifikasi (minimal 200 baris dengan minimal 20 sampel di setiap kelas).
                    Evaluasi dikembalikan sementara ke benchmark data bersih penuh.
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(f'<p class="stat-note">{scope_note} Kolom <code>reservation_status</code> dikecualikan guna mencegah data leakage.</p>', unsafe_allow_html=True)

    y_true = active_ml["y_test"]
    y_pred_full = (active_ml["prob_full"] >= threshold).astype(int)
    y_pred_base = (active_ml["prob_base"] >= threshold).astype(int)

    acc_full = float(accuracy_score(y_true, y_pred_full))
    prec_full = float(precision_score(y_true, y_pred_full, zero_division=0))
    rec_full = float(recall_score(y_true, y_pred_full, zero_division=0))
    f1_full = float(f1_score(y_true, y_pred_full, zero_division=0))
    auc_full = active_ml["auc_full"]

    st.markdown(
        f"""
        <div class="ml-metric-grid">
            <div class="metric-cell">
                <div class="m-label">ROC-AUC</div>
                <div class="m-value">{fmt_dec(auc_full, 3)}</div>
                <div class="m-sub">Baseline: {fmt_dec(active_ml['auc_base'], 3)}</div>
            </div>
            <div class="metric-cell">
                <div class="m-label">Akurasi</div>
                <div class="m-value">{fmt_pct(acc_full, 1)}</div>
                <div class="m-sub">Ambang {fmt_dec(threshold, 2)}</div>
            </div>
            <div class="metric-cell">
                <div class="m-label">Precision (Batal)</div>
                <div class="m-value">{fmt_dec(prec_full, 3)}</div>
                <div class="m-sub">Ketepatan alarm batal</div>
            </div>
            <div class="metric-cell">
                <div class="m-label">Recall (Batal)</div>
                <div class="m-value">{fmt_dec(rec_full, 3)}</div>
                <div class="m-sub">Cakupan batal tertangkap</div>
            </div>
            <div class="metric-cell">
                <div class="m-label">F1-Score (Batal)</div>
                <div class="m-value">{fmt_dec(f1_full, 3)}</div>
                <div class="m-sub">Baseline: {fmt_dec(f1_score(y_true, y_pred_base, zero_division=0), 3)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_cm, col_eval = st.columns([6, 6], gap="medium")

    with col_cm:
        cm = confusion_matrix(y_true, y_pred_full, labels=[0, 1])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        total_actual_0 = max(tn + fp, 1)
        total_actual_1 = max(fn + tp, 1)

        z_vals = np.array([[tn, fp], [fn, tp]], dtype=float)
        max_cell = float(z_vals.max()) if z_vals.max() > 0 else 1.0
        labels_matrix = [
            [
                f"TN = {fmt_int(tn)}<br>({fmt_pct(tn / total_actual_0, 1)})",
                f"FP = {fmt_int(fp)}<br>({fmt_pct(fp / total_actual_0, 1)})",
            ],
            [
                f"FN = {fmt_int(fn)}<br>({fmt_pct(fn / total_actual_1, 1)})",
                f"TP = {fmt_int(tp)}<br>({fmt_pct(tp / total_actual_1, 1)})",
            ],
        ]

        fig_cm = go.Figure(
            go.Heatmap(
                z=z_vals,
                x=["Prediksi: Check-in (0)", "Prediksi: Batal (1)"],
                y=["Aktual: Check-in (0)", "Aktual: Batal (1)"],
                colorscale=[
                    [0.0, "#F1F5F9"],
                    [0.35, "#99F6E4"],
                    [0.7, "#0F766E"],
                    [1.0, "#0F2942"],
                ],
                showscale=False,
                hovertemplate="%{y}<br>%{x}<br>Jumlah: %{z:,.0f}<extra></extra>",
            )
        )
        for r_idx in range(2):
            for c_idx in range(2):
                val = z_vals[r_idx, c_idx]
                txt_color = "#FFFFFF" if (val / max_cell) >= 0.42 else COLORS["navy"]
                fig_cm.add_annotation(
                    x=["Prediksi: Check-in (0)", "Prediksi: Batal (1)"][c_idx],
                    y=["Aktual: Check-in (0)", "Aktual: Batal (1)"][r_idx],
                    text=labels_matrix[r_idx][c_idx],
                    showarrow=False,
                    font=dict(size=13, color=txt_color, family='"IBM Plex Sans", "Helvetica Neue", Arial, sans-serif'),
                )
        apply_chart_theme(
            fig_cm,
            f"Confusion Matrix pada ambang {fmt_dec(threshold, 2)}",
            height=340,
            margin=dict(l=125, r=24, t=58, b=52),
        )
        fig_cm.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_cm, width="stretch")

    with col_eval:
        st.markdown("#### Ringkasan Trade-off pada Ambang Aktif")
        eval_table = pd.DataFrame(
            [
                {
                    "Model": "Logistic Regression L2",
                    "ROC-AUC": fmt_dec(auc_full, 3),
                    "Akurasi": fmt_pct(acc_full, 1),
                    "Precision": fmt_dec(prec_full, 3),
                    "Recall": fmt_dec(rec_full, 3),
                    "F1-Score": fmt_dec(f1_full, 3),
                },
                {
                    "Model": "Baseline (lead_time + adr)",
                    "ROC-AUC": fmt_dec(active_ml["auc_base"], 3),
                    "Akurasi": fmt_pct(accuracy_score(y_true, y_pred_base), 1),
                    "Precision": fmt_dec(precision_score(y_true, y_pred_base, zero_division=0), 3),
                    "Recall": fmt_dec(recall_score(y_true, y_pred_base, zero_division=0), 3),
                    "F1-Score": fmt_dec(f1_score(y_true, y_pred_base, zero_division=0), 3),
                },
            ]
        )
        st.dataframe(eval_table, hide_index=True, width="stretch")

        st.markdown(
            f"""
            <div class="callout-editorial">
                <strong>Dampak operasional pada ambang {fmt_dec(threshold, 2)}:</strong><br>
                Dari {fmt_int(fn + tp)} reservasi yang benar-benar batal, model menandai <strong>{fmt_int(tp)}</strong>
                (Recall {fmt_pct(rec_full, 1)}) dan melewatkan <strong>{fmt_int(fn)}</strong> kasus (FN).
                Di sisi lain, terdapat <strong>{fmt_int(fp)}</strong> tamu check-in yang ikut menerima pengingat konfirmasi (FP).<br>
                Turunkan ambang (misal 0,30-0,40) bila biaya kehilangan kamar lebih besar daripada biaya pengiriman pengingat H-14/H-7.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        "<div class='section-rule'><h2>Top Koefisien Logistic Regression L2</h2>"
        "<p>Nilai positif (merah marun) menaikkan log-odds pembatalan; nilai negatif (teal) menurunkannya, dengan fitur numerik telah distandardisasi.</p></div>",
        unsafe_allow_html=True,
    )

    coef_df = active_ml["coef_df"]
    top_k = st.slider(
        "Jumlah faktor teratas per arah risiko",
        min_value=5,
        max_value=12,
        value=8,
        step=1,
    )
    pos_top = coef_df.loc[coef_df["coef"] > 0].sort_values("coef", ascending=False).head(top_k)
    neg_top = coef_df.loc[coef_df["coef"] < 0].sort_values("coef", ascending=True).head(top_k)

    # Ensure key business predictors remain highlighted if inside coef_df.
    must_show = ["required_car_parking_spaces", "total_of_special_requests"]
    extra_neg = coef_df.loc[
        coef_df["label"].isin(must_show) & ~coef_df["label"].isin(neg_top["label"])
    ]
    if not extra_neg.empty:
        neg_top = pd.concat([neg_top, extra_neg], ignore_index=True)

    plot_coef = pd.concat([neg_top, pos_top], ignore_index=True).sort_values("coef", ascending=True)
    coef_colors = [
        COLORS["crimson"] if c >= 0 else COLORS["teal_text"] for c in plot_coef["coef"]
    ]
    fig_coef = go.Figure(
        go.Bar(
            y=plot_coef["label"],
            x=plot_coef["coef"],
            orientation="h",
            marker_color=coef_colors,
            text=[fmt_dec(c, 3) for c in plot_coef["coef"]],
            textposition="outside",
            textfont=dict(color=COLORS["navy"], size=11),
            customdata=[fmt_dec(o, 2) for o in plot_coef["odds_ratio"]],
            hovertemplate="Fitur: %{y}<br>Koefisien: %{text}<br>Odds ratio: %{customdata}x<extra></extra>",
        )
    )
    fig_coef.add_vline(x=0, line_width=1.5, line_color=COLORS["navy"])
    apply_chart_theme(
        fig_coef,
        "Faktor pendorong vs penurun risiko pembatalan (koefisien L2)",
        height=max(420, len(plot_coef) * 28 + 110),
        xaxis_title="Bobot Koefisien (skala log-odds)",
        margin=dict(l=225, r=58, t=58, b=48),
    )
    min_c = float(plot_coef["coef"].min()) if not plot_coef.empty else -1.0
    max_c = float(plot_coef["coef"].max()) if not plot_coef.empty else 1.0
    pad_left = abs(min_c) * 0.25 + 0.35
    pad_right = abs(max_c) * 0.22 + 0.35
    fig_coef.update_xaxes(range=[min_c - pad_left, max_c + pad_right])
    st.plotly_chart(fig_coef, width="stretch")

    with st.expander("Lihat tabel lengkap seluruh koefisien dan odds ratio"):
        full_tbl = pd.DataFrame(
            {
                "Fitur": coef_df["label"],
                "Arah Risiko": coef_df["direction"],
                "Koefisien (log-odds)": [fmt_dec(v, 4) for v in coef_df["coef"]],
                "Odds Ratio": [f"{fmt_dec(v, 3)}x" for v in coef_df["odds_ratio"]],
            }
        )
        st.dataframe(full_tbl, hide_index=True, width="stretch")


def render_dynamic_insights(df_filtered: pd.DataFrame) -> None:
    st.markdown(
        "<div class='section-rule'><h2>Insight</h2>"
        "<p>Angka pada ketiga panel berikut dihitung ulang otomatis mengikuti filter aktif di sidebar.</p></div>",
        unsafe_allow_html=True,
    )
    if df_filtered.empty:
        st.markdown(
            '<p class="stat-note">Panel rekomendasi menunggu data aktif. Reset filter sidebar untuk menampilkan kalkulasi bisnis.</p>',
            unsafe_allow_html=True,
        )
        return

    c1, c2, c3 = st.columns([5, 3.5, 3.5], gap="medium")

    with c1:
        target_mask = (
            df_filtered["market_segment"].isin(["Online TA", "Groups"])
            & (df_filtered["lead_time"] > 90)
        )
        target_df = df_filtered.loc[target_mask]
        if target_df.empty:
            st.markdown(
                """
                <div class="insight-card risk-top">
                    <div class="insight-num">01 / OPERASIONAL</div>
                    <h3>Prioritas Konfirmasi H-14/H-7</h3>
                    <div class="insight-stat">-</div>
                    <p>Filter aktif tidak memuat reservasi <code>Online TA</code> atau <code>Groups</code> dengan <code>lead_time &gt; 90</code> hari.</p>
                    <div class="insight-action">Tindakan: perluas filter segmen dan kelompok lead_time untuk mengidentifikasi antrean pengingat prioritas.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            t_rate = float(target_df["is_canceled"].mean())
            no_req = target_df.loc[target_df["total_of_special_requests"] == 0]
            no_req_note = (
                f"{fmt_int(len(no_req))} di antaranya tanpa permintaan khusus "
                f"(tingkat batal {fmt_pct(no_req['is_canceled'].mean())})."
                if not no_req.empty
                else "Seluruh reservasi pada irisan ini memiliki minimal satu permintaan khusus."
            )
            st.markdown(
                f"""
                <div class="insight-card risk-top">
                    <div class="insight-num">01 / OPERASIONAL</div>
                    <h3>Prioritas Konfirmasi H-14/H-7</h3>
                    <div class="insight-stat risk">{fmt_pct(t_rate)} batal</div>
                    <p>
                        Terdapat <strong>{fmt_int(len(target_df))}</strong> reservasi <code>Online TA</code> &amp; <code>Groups</code>
                        dengan <code>lead_time &gt; 90</code> hari. {no_req_note}
                    </p>
                    <div class="insight-action">
                        Tindakan: jadwalkan pengingat otomatis H-14 dan H-7 khusus kelompok tanpa permintaan khusus agar kamar yang batal dapat segera dilepas kembali.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with c2:
        nr_df = df_filtered.loc[df_filtered["deposit_type"] == "Non Refund"]
        nd_df = df_filtered.loc[df_filtered["deposit_type"] == "No Deposit"]
        if nr_df.empty:
            st.markdown(
                """
                <div class="insight-card risk-top">
                    <div class="insight-num">02 / AUDIT DATA</div>
                    <h3>Audit Pencatatan Non Refund</h3>
                    <div class="insight-stat">-</div>
                    <p>Tidak ada reservasi bertipe <code>Non Refund</code> pada irisan filter aktif.</p>
                    <div class="insight-action">Tindakan: tinjau kembali data penuh untuk memverifikasi anomali pembatalan <code>Non Refund</code> (94,70%).</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            nr_rate = float(nr_df["is_canceled"].mean())
            nd_compare = (
                f"dibanding <code>No Deposit</code> sebesar <strong>{fmt_pct(nd_df['is_canceled'].mean())}</strong> ({fmt_int(len(nd_df))} reservasi)"
                if not nd_df.empty
                else "tanpa pembanding <code>No Deposit</code> pada filter aktif"
            )
            st.markdown(
                f"""
                <div class="insight-card risk-top">
                    <div class="insight-num">02 / AUDIT DATA</div>
                    <h3>Audit Pencatatan Non Refund</h3>
                    <div class="insight-stat risk">{fmt_pct(nr_rate)} batal</div>
                    <p>
                        Dari <strong>{fmt_int(len(nr_df))}</strong> reservasi <code>Non Refund</code>, {fmt_int(nr_df['is_canceled'].sum())} berakhir batal,
                        {nd_compare}.
                    </p>
                    <div class="insight-action">
                        Tindakan: audit definisi status dan alur pencatatan deposit <code>Non Refund</code> di sistem PMS bersama tim reservasi dan mitra agen.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with c3:
        lines = []
        for h_name in ["Resort Hotel", "City Hotel"]:
            sub = df_filtered.loc[df_filtered["hotel"] == h_name]
            if not sub.empty:
                m_avg = sub.groupby("arrival_date_month", observed=True)["adr"].mean().dropna()
                if not m_avg.empty:
                    hi_m = m_avg.idxmax()
                    lo_m = m_avg.idxmin()
                    lines.append(
                        f"<strong>{h_name}:</strong> puncak {MONTH_ID_MAP.get(str(hi_m), hi_m)} ({fmt_eur(m_avg.loc[hi_m])}), "
                        f"terendah {MONTH_ID_MAP.get(str(lo_m), lo_m)} ({fmt_eur(m_avg.loc[lo_m])})."
                    )
        direct_df = df_filtered.loc[df_filtered["market_segment"] == "Direct"]
        ota_df = df_filtered.loc[df_filtered["market_segment"] == "Online TA"]
        channel_text = ""
        if not direct_df.empty and not ota_df.empty:
            spread_pp = (ota_df["is_canceled"].mean() - direct_df["is_canceled"].mean()) * 100.0
            stat_val = f"{fmt_pct(direct_df['is_canceled'].mean())} Direct"
            channel_text = (
                f" Kanal <code>Direct</code> lebih rendah {fmt_dec(spread_pp, 2)} pp dibanding "
                f"<code>Online TA</code> ({fmt_pct(ota_df['is_canceled'].mean())})."
            )
        elif not direct_df.empty:
            stat_val = f"{fmt_pct(direct_df['is_canceled'].mean())} Direct"
            channel_text = f" Kanal <code>Direct</code> mencatat {fmt_int(len(direct_df))} reservasi pada filter aktif."
        else:
            stat_val = fmt_eur(df_filtered["adr"].mean())
            channel_text = " Rata-rata ADR dihitung dari seluruh segmen pada filter aktif."

        pricing_body = " ".join(lines) if lines else "Tidak cukup variasi bulan pada filter aktif."
        st.markdown(
            f"""
            <div class="insight-card teal-top">
                <div class="insight-num">03 / REVENUE &amp; KANAL</div>
                <h3>Dynamic Pricing &amp; Kanal Direct</h3>
                <div class="insight-stat teal">{stat_val}</div>
                <p>{pricing_body}{channel_text}</p>
                <div class="insight-action">
                    Tindakan: optimalkan tarif di bulan puncak musiman dan alokasikan insentif pemesanan langsung untuk menekan ketergantungan pada kanal berisiko tinggi.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    inject_editorial_styles()

    raw_path, raw_candidates = resolve_dataset_path(RAW_FILENAME)
    clean_path, clean_candidates = resolve_dataset_path(CLEAN_FILENAME)

    if raw_path is None or clean_path is None:
        missing_lines = []
        if raw_path is None:
            missing_lines.append(f"- `{RAW_FILENAME}` (dicek: {', '.join(raw_candidates)})")
        if clean_path is None:
            missing_lines.append(f"- `{CLEAN_FILENAME}` (dicek: {', '.join(clean_candidates)})")
        st.error(
            "Dataset lokal tidak ditemukan. Letakkan berkas berikut relatif terhadap folder `dashboard.py`:\n\n"
            + "\n".join(missing_lines)
        )
        st.stop()

    with st.spinner("Memuat dataset hotel dan menyiapkan model Logistic Regression L2..."):
        df_raw = load_raw_data(str(raw_path))
        df_clean = load_clean_data(str(clean_path))
        audit = compute_cleaning_audit(df_raw, df_clean)
        benchmark_ml = train_cancellation_models(df_clean)

    raw_rel = relative_label(raw_path)
    clean_rel = relative_label(clean_path)

    df_filtered, defaults = render_sidebar(df_clean, raw_rel, clean_rel)

    years_txt = (
        ", ".join(str(y) for y in sorted(defaults["selected_years"]))
        if defaults["selected_years"]
        else "tidak ada"
    )
    st.markdown(
        f"""
        <header class="hero-band">
            <div class="hero-main">
                <h1>Analisis Hotel Booking Demand</h1>
                <p class="hero-sub">
                    Perbandingan data mentah vs bersih, pola pembatalan musiman, dan evaluasi model Logistic Regression L2 tanpa data leakage.
                </p>
            </div>
            <div class="hero-meta-grid">
                <div>
                    <div class="hero-meta-label">Data aktif</div>
                    <div class="hero-meta-value">{fmt_int(len(df_filtered))} / {fmt_int(audit['clean_rows'])}</div>
                </div>
                <div>
                    <div class="hero-meta-label">Kotor ke bersih</div>
                    <div class="hero-meta-value">{fmt_int(audit['raw_rows'])} &rarr; {fmt_int(audit['clean_rows'])}</div>
                </div>
                <div>
                    <div class="hero-meta-label">Tahun dipilih</div>
                    <div class="hero-meta-value">{html.escape(years_txt)}</div>
                </div>
                <div>
                    <div class="hero-meta-label">Sumber data</div>
                    <div class="hero-meta-value">Kaggle (2015-2017)</div>
                </div>
            </div>
        </header>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Kotor vs Bersih",
            "2. Visualisasi Laporan (.docx)",
            "3. Pendalaman",
            "4. Evaluasi & Interpretasi Model ML",
        ]
    )

    with tab1:
        render_tab_kotor_vs_bersih(audit, df_filtered)

    with tab2:
        render_tab_visualisasi_laporan(df_filtered, benchmark_ml, defaults)

    with tab3:
        render_tab_pendalaman(df_filtered, defaults)

    with tab4:
        render_tab_model_ml(df_filtered, benchmark_ml)

    render_dynamic_insights(df_filtered)

    st.markdown(
        """
        <footer class="footer-note">
            Proyek Analisis Data Hotel Booking Demand (Masagus Muhammad Ramzi, Divisi Machine Learning, GDGOC Edition 2026/2027).
            Seluruh metrik dihitung langsung dari berkas CSV lokal tanpa angka sintetis.
        </footer>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
