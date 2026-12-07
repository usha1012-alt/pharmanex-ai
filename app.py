from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from fpdf import FPDF

# ==============================================================================
# PHARMANEX AI — Intelligent Healthcare Supply Chain & Redistribution Platform
# ==============================================================================

st.set_page_config(
    page_title="PharmaNex AI | Healthcare Supply-Chain Intelligence",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Paths and Schema Definitions ----------
ROOT_DIR = Path(__file__).resolve().parent
ROOT_DATA_FILE = ROOT_DIR / "inventory.csv"
DATA_DIR = ROOT_DIR / "data"
SUBDIR_DATA_FILE = DATA_DIR / "inventory.csv"

EXTENDED_COLUMNS = [
    "Facility",
    "Medicine",
    "Batch_Number",
    "Stock",
    "Daily_Consumption",
    "Demand_Variation_Pct",
    "Expiry_Date",
    "Days_To_Expiry",
    "Reorder_Level",
    "Safety_Stock",
    "Lead_Time_Days",
    "Distance_KM",
    "Record_Type",
]

LEGACY_REQUIRED_COLUMNS = [
    "Facility",
    "Medicine",
    "Stock",
    "Daily_Consumption",
    "Days_To_Expiry",
    "Reorder_Level",
    "Lead_Time_Days",
    "Distance_KM",
]

DEMO_ROWS = [
    ["Facility A", "Medicine X", "BATCH-MX-A01", 5, 1.25, 15.0, 120, 15, 10, 7, 6.0, "Simulated Demo"],
    ["Facility B", "Medicine X", "BATCH-MX-B01", 100, 2.0, 10.0, 30, 25, 20, 7, 14.0, "Simulated Demo"],
    ["Facility C", "Medicine X", "BATCH-MX-C01", 20, 1.5, 12.0, 95, 18, 12, 5, 22.0, "Simulated Demo"],
    ["Facility A", "Medicine Y", "BATCH-MY-A01", 80, 2.0, 10.0, 28, 22, 16, 5, 6.0, "Simulated Demo"],
    ["Facility B", "Medicine Y", "BATCH-MY-B01", 10, 2.5, 15.0, 150, 20, 15, 6, 14.0, "Simulated Demo"],
    ["Facility C", "Medicine Y", "BATCH-MY-C01", 15, 1.5, 10.0, 90, 16, 10, 5, 22.0, "Simulated Demo"],
    ["Facility A", "Medicine Z", "BATCH-MZ-A01", 20, 1.8, 10.0, 110, 18, 12, 6, 6.0, "Simulated Demo"],
    ["Facility B", "Medicine Z", "BATCH-MZ-B01", 15, 3.0, 20.0, 14, 24, 18, 7, 14.0, "Simulated Demo"],
    ["Facility C", "Medicine Z", "BATCH-MZ-C01", 120, 2.0, 10.0, 40, 25, 20, 6, 22.0, "Simulated Demo"],
]
DEMO_COLUMNS = [
    "Facility",
    "Medicine",
    "Batch_Number",
    "Stock",
    "Daily_Consumption",
    "Demand_Variation_Pct",
    "Days_To_Expiry",
    "Reorder_Level",
    "Safety_Stock",
    "Lead_Time_Days",
    "Distance_KM",
    "Record_Type",
]

MODULES = [
    "Executive Dashboard",
    "Smart Inventory Management",
    "AI Stockout Prediction",
    "Healthcare Facility Network",
    "Medicine Redistribution",
    "Procurement Planning",
    "Expiry Risk Intelligence",
    "AI Decision Intelligence",
    "What-If Simulation",
    "Reports & Analytics",
]

RISK_ORDER = ["Critical", "High", "Moderate", "Low", "Needs Data"]
RISK_COLORS = {
    "Critical": "#DC2626",
    "High": "#D97706",
    "Moderate": "#0284C7",
    "Low": "#0D9488",
    "Needs Data": "#64748B",
}
EXPIRY_COLORS = {
    "Expired (Do Not Dispense)": "#991B1B",
    "Critical Expiry (1-15d)": "#DC2626",
    "Approaching Expiry": "#D97706",
    "Healthy": "#0D9488",
}

# ---------- Design System & Custom CSS ----------
st.markdown(
    """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root {
  --navy: #0B2545;
  --navy-mid: #13315C;
  --med-blue: #135D96;
  --teal: #0D9488;
  --turquoise: #14B8A6;
  --bg: #F8FAFC;
  --surface: #FFFFFF;
  --surface-alt: #F1F5F9;
  --ink: #0F172A;
  --muted: #475569;
  --border: #E2E8F0;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

.stApp {
  background-color: var(--bg);
  color: var(--ink);
}

[data-testid="stHeader"] {
  background: rgba(248, 250, 252, 0.94);
  border-bottom: 1px solid var(--border);
}

.block-container {
  padding-top: 1.4rem;
  padding-bottom: 3rem;
  max-width: 1440px;
}

h1, h2, h3, h4 {
  color: var(--navy) !important;
  font-weight: 700 !important;
  letter-spacing: -0.02em;
}

[data-testid="stSidebar"] {
  background: #FFFFFF;
  border-right: 1px solid var(--border);
}

.brand-banner {
  background: linear-gradient(120deg, #0B2545 0%, #135D96 60%, #0D9488 100%);
  color: #FFFFFF;
  padding: 22px 28px;
  border-radius: 16px;
  margin-bottom: 18px;
  box-shadow: 0 6px 20px rgba(11, 37, 69, 0.10);
}

.brand-kicker {
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #99F6E4;
  margin-bottom: 4px;
}

.brand-title {
  font-size: 1.85rem;
  font-weight: 700;
  color: #FFFFFF;
  margin: 0;
  line-height: 1.2;
}

.brand-subtitle {
  font-size: 0.95rem;
  color: #E2E8F0;
  margin: 6px 0 0 0;
}

.kpi-card {
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 16px 18px;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
  height: 100%;
}

.kpi-label {
  font-size: 0.78rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
  margin-bottom: 6px;
}

.kpi-value {
  font-size: 1.65rem;
  font-weight: 700;
  color: var(--navy);
  line-height: 1.15;
}

.kpi-sub {
  font-size: 0.78rem;
  color: var(--muted);
  margin-top: 6px;
}

.section-card {
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 18px 20px;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
  margin-bottom: 16px;
}

.pill {
  display: inline-block;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 600;
}
.pill-critical { background: #FEE2E2; color: #991B1B; }
.pill-high { background: #FEF3C7; color: #92400E; }
.pill-moderate { background: #E0F2FE; color: #075985; }
.pill-low { background: #CCFBF1; color: #115E59; }
.pill-demo { background: #E0F2FE; color: #0B2545; }

.proposal-box {
  background: #F8FAFC;
  border: 1px solid #CBD5E1;
  border-left: 4px solid #0D9488;
  border-radius: 12px;
  padding: 18px 20px;
  margin-top: 10px;
}

div.stButton > button, div.stDownloadButton > button {
  border-radius: 8px;
  font-weight: 600;
  border: 1px solid var(--med-blue);
}

div.stButton > button[kind="primary"] {
  background-color: var(--med-blue);
  color: #FFFFFF;
  border-color: var(--med-blue);
}

div[data-testid="stForm"] {
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 18px;
}

div[data-testid="stMetric"] {
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px 16px;
}

hr {
  border-color: var(--border);
}

@media (max-width: 768px) {
  .brand-title { font-size: 1.45rem; }
  .kpi-value { font-size: 1.35rem; }
}
</style>
""",
    unsafe_allow_html=True,
)


# ==============================================================================
# DATA VALIDATION, LOADING & PERSISTENCE
# ==============================================================================


def _make_unique_batches(df: pd.DataFrame) -> pd.Series:
    """Generate deterministic unique batch IDs when legacy CSVs omit Batch_Number."""
    counts: dict[tuple[str, str], int] = {}
    batches = []
    for _, row in df.iterrows():
        key = (str(row["Facility"]).strip(), str(row["Medicine"]).strip())
        counts[key] = counts.get(key, 0) + 1
        med_code = "".join(ch for ch in key[1].upper() if ch.isalnum())[:4] or "MED"
        fac_code = "".join(ch for ch in key[0].upper() if ch.isalnum())[-2:] or "F"
        batches.append(f"BATCH-{med_code}-{fac_code}{counts[key]:02d}")
    return pd.Series(batches, index=df.index)


def validate_inventory(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize inventory records; supports extended and legacy schemas."""
    if frame is None or frame.empty:
        return pd.DataFrame(columns=EXTENDED_COLUMNS)

    df = frame.copy()
    df.columns = [str(c).strip() for c in df.columns]

    base_required = [
        "Facility",
        "Medicine",
        "Stock",
        "Daily_Consumption",
        "Reorder_Level",
        "Lead_Time_Days",
        "Distance_KM",
    ]
    missing_base = [c for c in base_required if c not in df.columns]
    if missing_base:
        raise ValueError("Missing required columns: " + ", ".join(missing_base))

    has_expiry_date = "Expiry_Date" in df.columns
    has_days_to_expiry = "Days_To_Expiry" in df.columns
    if not has_expiry_date and not has_days_to_expiry:
        raise ValueError("CSV must include either 'Expiry_Date' or 'Days_To_Expiry'.")

    for col in ["Facility", "Medicine"]:
        df[col] = df[col].astype(str).str.strip()
        if (df[col] == "").any() or df[col].str.lower().isin(["nan", "none", "null"]).any():
            raise ValueError(f"Column '{col}' contains blank or invalid values.")

    if "Batch_Number" not in df.columns:
        df["Batch_Number"] = _make_unique_batches(df)
    else:
        df["Batch_Number"] = df["Batch_Number"].astype(str).str.strip()
        blank_mask = (df["Batch_Number"] == "") | df["Batch_Number"].str.lower().isin(
            ["nan", "none", "null"]
        )
        if blank_mask.any():
            generated = _make_unique_batches(df)
            df.loc[blank_mask, "Batch_Number"] = generated.loc[blank_mask]

    if "Demand_Variation_Pct" not in df.columns:
        df["Demand_Variation_Pct"] = 10.0

    if "Safety_Stock" not in df.columns:
        reorder_tmp = pd.to_numeric(df["Reorder_Level"], errors="coerce").fillna(0)
        df["Safety_Stock"] = np.round(reorder_tmp * 0.75).astype(int)

    if "Record_Type" not in df.columns:
        df["Record_Type"] = "Uploaded Data"
    else:
        df["Record_Type"] = df["Record_Type"].astype(str).str.strip()
        df.loc[
            (df["Record_Type"] == "") | df["Record_Type"].str.lower().isin(["nan", "none"]),
            "Record_Type",
        ] = "Uploaded Data"

    non_negative_numeric = [
        "Stock",
        "Daily_Consumption",
        "Demand_Variation_Pct",
        "Reorder_Level",
        "Safety_Stock",
        "Lead_Time_Days",
        "Distance_KM",
    ]
    for col in non_negative_numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[non_negative_numeric].isna().any().any():
        raise ValueError("Numeric inventory fields contain blank or non-numeric values.")
    if (df[non_negative_numeric] < 0).any().any():
        raise ValueError("Stock, consumption, lead time, safety stock, and distance cannot be negative.")
    if (df["Demand_Variation_Pct"] > 200).any():
        raise ValueError("Demand_Variation_Pct must be between 0 and 200.")

    today = date.today()
    if has_expiry_date:
        parsed_dates = pd.to_datetime(df["Expiry_Date"], errors="coerce")
        if parsed_dates.isna().all() and has_days_to_expiry:
            has_expiry_date = False
        elif parsed_dates.isna().any():
            if has_days_to_expiry:
                days_num = pd.to_numeric(df["Days_To_Expiry"], errors="coerce")
                missing_dt = parsed_dates.isna() & days_num.notna()
                if missing_dt.any():
                    parsed_dates.loc[missing_dt] = pd.to_datetime(today) + pd.to_timedelta(
                        days_num.loc[missing_dt].round().astype(int), unit="D"
                    )
            if parsed_dates.isna().any():
                raise ValueError("Expiry_Date contains invalid dates (expected YYYY-MM-DD).")
        if has_expiry_date:
            df["Expiry_Date"] = parsed_dates.dt.date.astype(str)
            df["Days_To_Expiry"] = (parsed_dates.dt.date - today).apply(lambda d: int(d.days))

    if not has_expiry_date:
        df["Days_To_Expiry"] = pd.to_numeric(df["Days_To_Expiry"], errors="coerce")
        if df["Days_To_Expiry"].isna().any():
            raise ValueError("Days_To_Expiry contains blank or invalid numeric values.")
        if not np.all(np.isclose(df["Days_To_Expiry"], np.round(df["Days_To_Expiry"]))):
            raise ValueError("Days_To_Expiry must contain whole numbers.")
        df["Days_To_Expiry"] = df["Days_To_Expiry"].round().astype(int)
        df["Expiry_Date"] = [
            (today + timedelta(days=int(d))).isoformat() for d in df["Days_To_Expiry"]
        ]

    int_cols = ["Stock", "Reorder_Level", "Safety_Stock", "Lead_Time_Days", "Days_To_Expiry"]
    for col in int_cols:
        if not np.all(np.isclose(df[col], np.round(df[col]))):
            raise ValueError(f"Column '{col}' must contain whole numbers.")
        df[col] = df[col].round().astype(int)

    for col in ["Daily_Consumption", "Demand_Variation_Pct", "Distance_KM"]:
        df[col] = df[col].astype(float).round(2)

    dup_keys = (
        df["Facility"].str.casefold()
        + "||"
        + df["Medicine"].str.casefold()
        + "||"
        + df["Batch_Number"].str.casefold()
    )
    if dup_keys.duplicated().any():
        raise ValueError(
            "Duplicate batch detected: each (Facility, Medicine, Batch_Number) combination must be unique."
        )

    return df[EXTENDED_COLUMNS].reset_index(drop=True)


def build_demo_dataframe() -> pd.DataFrame:
    """Return a fresh copy of the Section 6 built-in simulated demonstration dataset."""
    raw = pd.DataFrame(DEMO_ROWS, columns=DEMO_COLUMNS)
    return validate_inventory(raw)


def load_initial_data() -> tuple[pd.DataFrame, str]:
    """Load root inventory.csv first, then data/inventory.csv, else built-in demo."""
    if ROOT_DATA_FILE.exists():
        return validate_inventory(pd.read_csv(ROOT_DATA_FILE)), "CSV: inventory.csv"
    if SUBDIR_DATA_FILE.exists():
        return validate_inventory(pd.read_csv(SUBDIR_DATA_FILE)), "CSV: data/inventory.csv"
    demo = build_demo_dataframe()
    return demo, "Built-in Simulated Demonstration"


def save_inventory(frame: pd.DataFrame) -> tuple[bool, str]:
    """Validate and persist inventory CSV where filesystem permits."""
    clean = validate_inventory(frame)
    # Persist without forcing stale static Expiry_Date if all records are demo, or write full CSV
    target = ROOT_DATA_FILE if ROOT_DATA_FILE.exists() or not SUBDIR_DATA_FILE.exists() else SUBDIR_DATA_FILE
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        clean.to_csv(target, index=False)
        return True, f"Saved to {target.name} (ephemeral on hosted cloud containers)"
    except OSError as exc:
        return False, f"Session updated; disk write skipped ({exc})"


# ==============================================================================
# ANALYTICS & AI DECISION ENGINES
# ==============================================================================


def aggregate_facility_medicine(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate batch records into facility-medicine supply posture, excluding expired stock from usable supply."""
    if frame.empty:
        return pd.DataFrame()

    df = frame.copy()
    df["Usable_Batch_Stock"] = np.where(df["Days_To_Expiry"] > 0, df["Stock"], 0)
    df["Expired_Batch_Stock"] = np.where(df["Days_To_Expiry"] <= 0, df["Stock"], 0)
    df["Usable_Expiry_Days"] = np.where(
        (df["Days_To_Expiry"] > 0) & (df["Stock"] > 0), df["Days_To_Expiry"], np.nan
    )

    grouped = (
        df.groupby(["Facility", "Medicine"], as_index=False)
        .agg(
            Usable_Stock=("Usable_Batch_Stock", "sum"),
            Expired_Stock=("Expired_Batch_Stock", "sum"),
            Total_Stock=("Stock", "sum"),
            Daily_Consumption=("Daily_Consumption", "max"),
            Demand_Variation_Pct=("Demand_Variation_Pct", "max"),
            Reorder_Level=("Reorder_Level", "max"),
            Safety_Stock=("Safety_Stock", "max"),
            Lead_Time_Days=("Lead_Time_Days", "max"),
            Distance_KM=("Distance_KM", "mean"),
            Earliest_Usable_Expiry_Days=("Usable_Expiry_Days", "min"),
            Nearest_Expiry_Date=("Expiry_Date", "min"),
            Batch_Count=("Batch_Number", "count"),
            Record_Type=("Record_Type", "first"),
        )
    )
    grouped["Distance_KM"] = grouped["Distance_KM"].round(1)
    return grouped


def calculate_stockout_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute stockout forecast, expected stockout dates, demand-variance buffer, and risk tier."""
    agg = aggregate_facility_medicine(frame)
    if agg.empty:
        return agg

    agg["Days_Remaining"] = np.where(
        agg["Daily_Consumption"] > 0,
        agg["Usable_Stock"] / agg["Daily_Consumption"],
        np.inf,
    )
    agg["Peak_Daily_Demand"] = agg["Daily_Consumption"] * (1.0 + agg["Demand_Variation_Pct"] / 100.0)
    agg["Stress_Days_Remaining"] = np.where(
        agg["Peak_Daily_Demand"] > 0,
        agg["Usable_Stock"] / agg["Peak_Daily_Demand"],
        np.inf,
    )

    today = date.today()

    def _stockout_date(row: pd.Series) -> str:
        if row["Usable_Stock"] <= 0:
            return "Stocked Out"
        if row["Daily_Consumption"] <= 0:
            return "No Consumption"
        days = int(np.floor(row["Days_Remaining"]))
        return (today + timedelta(days=days)).isoformat()

    def _classify_risk(row: pd.Series) -> str:
        if row["Daily_Consumption"] <= 0:
            return "Needs Data"
        if row["Usable_Stock"] <= 0 or row["Days_Remaining"] <= row["Lead_Time_Days"]:
            return "Critical"
        if (
            row["Usable_Stock"] <= row["Safety_Stock"]
            or row["Usable_Stock"] <= row["Reorder_Level"]
            or row["Stress_Days_Remaining"] <= row["Lead_Time_Days"] + 2
        ):
            return "High"
        if row["Days_Remaining"] <= row["Lead_Time_Days"] + 7:
            return "Moderate"
        return "Low"

    agg["Expected_Stockout_Date"] = agg.apply(_stockout_date, axis=1)
    agg["Risk"] = agg.apply(_classify_risk, axis=1)

    action_map = {
        "Critical": "Immediate inter-facility redistribution review and urgent procurement escalation",
        "High": "Initiate redistribution check or issue replenishment purchase order",
        "Moderate": "Monitor daily consumption and confirm supplier lead time",
        "Low": "Adequate coverage; maintain standard FEFO monitoring",
        "Needs Data": "Record verified average daily consumption rate",
    }
    agg["Recommended_Action"] = agg["Risk"].map(action_map)
    return agg


def calculate_expiry_intelligence(frame: pd.DataFrame, threshold_days: int = 30) -> pd.DataFrame:
    """Compute batch-level expiry status, consumable quantity before expiry, and projected wastage."""
    if frame.empty:
        return pd.DataFrame()

    df = frame.copy()

    def _expiry_category(days: int) -> str:
        if days <= 0:
            return "Expired (Do Not Dispense)"
        if days <= 15:
            return "Critical Expiry (1-15d)"
        if days <= threshold_days:
            return "Approaching Expiry"
        return "Healthy"

    df["Expiry_Category"] = df["Days_To_Expiry"].apply(_expiry_category)
    df["Consumable_Before_Expiry"] = np.where(
        df["Days_To_Expiry"] <= 0,
        0.0,
        (df["Daily_Consumption"] * df["Days_To_Expiry"]).round(1),
    )
    df["Projected_Wastage_Units"] = np.where(
        df["Days_To_Expiry"] <= 0,
        df["Stock"],
        np.maximum(0, np.floor(df["Stock"] - df["Consumable_Before_Expiry"]).astype(int)),
    )
    df["Quantity_At_Risk"] = np.where(df["Days_To_Expiry"] <= threshold_days, df["Stock"], 0)
    df["Dispense_Status"] = np.where(
        df["Days_To_Expiry"] <= 0,
        "BLOCKED - EXPIRED",
        np.where(df["Days_To_Expiry"] <= 15, "FEFO Priority Use", "Eligible"),
    )
    return df


def calculate_redistribution_plan(frame: pd.DataFrame, target_buffer_days: int = 7) -> pd.DataFrame:
    """
    Recommend safe inter-facility medicine transfers:
    - Protects donor safety stock and lead-time demand
    - Never transfers expired stock or batches expiring during transit
    - Caps transfer to what the receiver can safely consume before batch expiry
    - Prioritizes donor batches with projected expiry wastage (FEFO optimization)
    """
    pred = calculate_stockout_predictions(frame)
    exp = calculate_expiry_intelligence(frame, threshold_days=45)
    if pred.empty:
        return pd.DataFrame()

    recommendations = []

    for medicine in sorted(pred["Medicine"].unique()):
        med_pred = pred[pred["Medicine"] == medicine].copy()
        med_batches = exp[(exp["Medicine"] == medicine) & (exp["Days_To_Expiry"] >= 7) & (exp["Stock"] > 0)].copy()

        receivers = med_pred[med_pred["Risk"].isin(["Critical", "High", "Moderate"])].sort_values(
            "Days_Remaining", ascending=True
        )
        donors = med_pred[
            (med_pred["Daily_Consumption"] > 0)
            & (med_pred["Usable_Stock"] > np.maximum(med_pred["Reorder_Level"], med_pred["Safety_Stock"] + med_pred["Lead_Time_Days"] * med_pred["Daily_Consumption"]))
        ].copy()

        if receivers.empty or donors.empty:
            continue

        # Track remaining transferable stock per donor facility
        donor_pool: dict[str, dict] = {}
        for _, d_row in donors.iterrows():
            protected = max(
                float(d_row["Reorder_Level"]),
                float(d_row["Safety_Stock"]) + float(d_row["Lead_Time_Days"]) * float(d_row["Daily_Consumption"]),
            )
            transferable = int(np.floor(max(0.0, float(d_row["Usable_Stock"]) - protected)))
            if transferable < 1:
                continue

            fac_batches = med_batches[med_batches["Facility"] == d_row["Facility"]].sort_values(
                ["Projected_Wastage_Units", "Days_To_Expiry"], ascending=[False, True]
            )
            if fac_batches.empty:
                continue

            top_batch = fac_batches.iloc[0]
            donor_pool[d_row["Facility"]] = {
                "transferable": transferable,
                "usable_stock": int(d_row["Usable_Stock"]),
                "daily_consumption": float(d_row["Daily_Consumption"]),
                "distance": float(d_row["Distance_KM"]),
                "days_before": round(float(d_row["Days_Remaining"]), 1),
                "batch_number": str(top_batch["Batch_Number"]),
                "batch_days_to_expiry": int(top_batch["Days_To_Expiry"]),
                "expiry_date": str(top_batch["Expiry_Date"]),
                "wastage_units": int(top_batch["Projected_Wastage_Units"]),
            }

        # Sort donors to prioritize those with expiry wastage risk first, then largest transferable surplus
        ordered_donors = sorted(
            donor_pool.keys(),
            key=lambda f: (donor_pool[f]["wastage_units"] > 0, donor_pool[f]["transferable"]),
            reverse=True,
        )

        for _, r_row in receivers.iterrows():
            r_fac = str(r_row["Facility"])
            r_cons = float(r_row["Daily_Consumption"])
            if r_cons <= 0:
                continue

            target_stock = np.ceil(
                max(
                    float(r_row["Safety_Stock"]) + float(r_row["Lead_Time_Days"]) * r_cons,
                    (float(r_row["Lead_Time_Days"]) + target_buffer_days) * r_cons,
                )
            )
            required = int(max(0, target_stock - float(r_row["Usable_Stock"])))
            if required < 1:
                continue

            r_days_before = round(float(r_row["Days_Remaining"]), 1)

            for d_fac in ordered_donors:
                if d_fac == r_fac:
                    continue
                pool = donor_pool[d_fac]
                if pool["transferable"] < 1:
                    continue

                approx_km = round(pool["distance"] + float(r_row["Distance_KM"]), 1)
                transit_days = max(1, int(np.ceil(approx_km / 100.0)))
                remaining_shelf = pool["batch_days_to_expiry"] - transit_days
                if remaining_shelf < 5:
                    continue

                # Ensure receiver can consume transferred quantity before batch expires
                max_receiver_consumable = int(np.floor(r_cons * remaining_shelf))
                feasible_qty = min(required, pool["transferable"], max_receiver_consumable)
                if feasible_qty < 1:
                    continue

                r_new_stock = int(r_row["Usable_Stock"]) + feasible_qty
                r_days_after = round(r_new_stock / r_cons, 1)
                d_new_stock = pool["usable_stock"] - feasible_qty
                d_days_after = round(d_new_stock / pool["daily_consumption"], 1)
                wastage_saved = min(feasible_qty, pool["wastage_units"])

                impact_parts = [f"Receiver coverage +{round(r_days_after - r_days_before, 1)}d"]
                if wastage_saved > 0:
                    impact_parts.append(f"Prevents {wastage_saved} units expiry wastage")

                recommendations.append(
                    {
                        "Medicine": medicine,
                        "From_Facility": d_fac,
                        "To_Facility": r_fac,
                        "Source_Batch": pool["batch_number"],
                        "Batch_Expiry_Date": pool["expiry_date"],
                        "Batch_Days_To_Expiry": pool["batch_days_to_expiry"],
                        "Recommended_Units": int(feasible_qty),
                        "Approx_Distance_KM": approx_km,
                        "Donor_Days_Before": pool["days_before"],
                        "Donor_Days_After": d_days_after,
                        "Receiver_Days_Before": r_days_before,
                        "Receiver_Days_After": r_days_after,
                        "Expiry_Wastage_Prevented": int(wastage_saved),
                        "Expected_Impact": "; ".join(impact_parts),
                        "Proposal_Status": "Simulated - Pending Authorization",
                    }
                )

                pool["transferable"] -= feasible_qty
                pool["usable_stock"] -= feasible_qty
                pool["wastage_units"] = max(0, pool["wastage_units"] - wastage_saved)
                required -= feasible_qty
                if required < 1:
                    break

    return pd.DataFrame(recommendations)


def calculate_procurement_plan(frame: pd.DataFrame, safety_days: int = 7) -> pd.DataFrame:
    """
    Compute procurement recommendations factoring in demand variation, safety stock,
    lead time, and incoming safe redistribution to prevent duplicate ordering.
    """
    pred = calculate_stockout_predictions(frame)
    if pred.empty:
        return pred

    redist = calculate_redistribution_plan(frame, target_buffer_days=safety_days)
    incoming_map: dict[tuple[str, str], int] = {}
    if not redist.empty:
        for _, row in redist.iterrows():
            key = (str(row["To_Facility"]), str(row["Medicine"]))
            incoming_map[key] = incoming_map.get(key, 0) + int(row["Recommended_Units"])

    rows = []
    for _, row in pred.iterrows():
        key = (str(row["Facility"]), str(row["Medicine"]))
        incoming_transfer = incoming_map.get(key, 0)

        cons = float(row["Daily_Consumption"])
        peak_cons = float(row["Peak_Daily_Demand"])
        lead = int(row["Lead_Time_Days"])
        usable = int(row["Usable_Stock"])
        safety = int(row["Safety_Stock"])
        reorder = int(row["Reorder_Level"])

        if cons <= 0:
            forecast_req = 0
            gross_order = 0
            net_order = 0
            urgency = "Review Data"
            explanation = "Daily consumption is zero; verify consumption records before purchasing."
        else:
            forecast_req = int(
                np.ceil(
                    max(
                        safety + lead * peak_cons,
                        (lead + safety_days) * cons,
                        reorder + lead * cons,
                    )
                )
            )
            gross_order = max(0, forecast_req - usable)
            net_order = max(0, gross_order - incoming_transfer)

            if net_order == 0 and incoming_transfer > 0:
                urgency = "Covered by Transfer"
                explanation = (
                    f"Gross gap of {gross_order} units can be covered by {incoming_transfer} units via "
                    f"inter-facility redistribution; purchase order not immediately required."
                )
            elif net_order == 0:
                urgency = "Low"
                explanation = (
                    f"Current usable stock ({usable} units) meets forecasted requirement ({forecast_req} units)."
                )
            else:
                if row["Risk"] == "Critical":
                    urgency = "Urgent"
                elif row["Risk"] == "High":
                    urgency = "High"
                else:
                    urgency = "Medium"
                transfer_note = (
                    f" after accounting for {incoming_transfer} transferable units"
                    if incoming_transfer > 0
                    else ""
                )
                explanation = (
                    f"Target stock is {forecast_req} units (covering {lead}-day lead time, "
                    f"{row['Demand_Variation_Pct']:.0f}% demand variation, and {safety}-unit safety buffer). "
                    f"Net reorder of {net_order} units recommended{transfer_note}."
                )

        rows.append(
            {
                "Facility": row["Facility"],
                "Medicine": row["Medicine"],
                "Current_Usable_Stock": usable,
                "Daily_Consumption": cons,
                "Lead_Time_Days": lead,
                "Safety_Stock": safety,
                "Forecasted_Requirement": forecast_req,
                "Gross_Reorder_Qty": gross_order,
                "Redistribution_Offset": incoming_transfer,
                "Net_Suggested_Order": net_order,
                "Urgency": urgency,
                "Recommendation_Explanation": explanation,
            }
        )

    return pd.DataFrame(rows)


def calculate_facility_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize inventory health, shortages, surplus, and expiry exposure by facility."""
    pred = calculate_stockout_predictions(frame)
    exp = calculate_expiry_intelligence(frame)
    if pred.empty:
        return pd.DataFrame()

    redist = calculate_redistribution_plan(frame)
    med_avg = pred.groupby("Medicine")["Usable_Stock"].transform("mean")
    pred["Is_Surplus"] = (pred["Risk"] == "Low") & (pred["Usable_Stock"] > med_avg)

    fac_summary = (
        pred.groupby("Facility", as_index=False)
        .agg(
            Total_Usable_Units=("Usable_Stock", "sum"),
            Expired_Units=("Expired_Stock", "sum"),
            Medicines_Tracked=("Medicine", "nunique"),
            Critical_Alerts=("Risk", lambda s: int((s == "Critical").sum())),
            High_Alerts=("Risk", lambda s: int((s == "High").sum())),
            Surplus_Medicines=("Is_Surplus", "sum"),
            Avg_Days_Remaining=(
                "Days_Remaining",
                lambda s: round(float(s.replace(np.inf, np.nan).mean()), 1)
                if s.replace(np.inf, np.nan).notna().any()
                else np.nan,
            ),
            Distance_KM=("Distance_KM", "mean"),
        )
    )
    exp_fac = (
        exp.groupby("Facility", as_index=False)
        .agg(
            Units_At_Expiry_Risk=("Quantity_At_Risk", "sum"),
            Projected_Expiry_Wastage=("Projected_Wastage_Units", "sum"),
        )
    )
    fac_summary = fac_summary.merge(exp_fac, on="Facility", how="left")
    fac_summary["Distance_KM"] = fac_summary["Distance_KM"].round(1)

    if not redist.empty:
        in_units = redist.groupby("To_Facility")["Recommended_Units"].sum().to_dict()
        out_units = redist.groupby("From_Facility")["Recommended_Units"].sum().to_dict()
    else:
        in_units, out_units = {}, {}

    fac_summary["Recommended_Inbound_Units"] = fac_summary["Facility"].map(lambda f: int(in_units.get(f, 0)))
    fac_summary["Recommended_Outbound_Units"] = fac_summary["Facility"].map(lambda f: int(out_units.get(f, 0)))
    return fac_summary


def compute_inventory_health_score(pred: pd.DataFrame, exp: pd.DataFrame) -> tuple[int, str]:
    """Calculate a transparent 0-100 inventory health indicator from risk and expiry ratios."""
    if pred.empty:
        return 0, "No Data"
    total_rows = len(pred)
    risk_penalties = {"Critical": 30, "High": 18, "Moderate": 8, "Low": 0, "Needs Data": 12}
    avg_risk_penalty = sum(risk_penalties.get(r, 10) for r in pred["Risk"]) / total_rows

    total_units = max(1, int(exp["Stock"].sum()))
    at_risk_units = int(exp["Quantity_At_Risk"].sum())
    expiry_penalty = min(25.0, (at_risk_units / total_units) * 40.0)

    score = int(max(0, min(100, round(100 - avg_risk_penalty - expiry_penalty))))
    if score >= 80:
        label = "Healthy"
    elif score >= 60:
        label = "Watch"
    elif score >= 40:
        label = "At Risk"
    else:
        label = "Critical"
    return score, label


def generate_decision_intelligence(frame: pd.DataFrame) -> list[dict]:
    """Generate explainable, calculation-backed decision briefs for every at-risk item."""
    pred = calculate_stockout_predictions(frame)
    redist = calculate_redistribution_plan(frame)
    proc = calculate_procurement_plan(frame)
    exp = calculate_expiry_intelligence(frame)

    if pred.empty:
        return []

    at_risk = pred[pred["Risk"].isin(["Critical", "High", "Moderate"])].sort_values(
        ["Days_Remaining", "Facility"]
    )
    briefs = []
    for _, row in at_risk.iterrows():
        fac = str(row["Facility"])
        med = str(row["Medicine"])
        days = round(float(row["Days_Remaining"]), 1)
        stress_days = round(float(row["Stress_Days_Remaining"]), 1)
        lead = int(row["Lead_Time_Days"])
        usable = int(row["Usable_Stock"])
        cons = float(row["Daily_Consumption"])
        safety = int(row["Safety_Stock"])

        med_transfers = (
            redist[(redist["To_Facility"] == fac) & (redist["Medicine"] == med)]
            if not redist.empty
            else pd.DataFrame()
        )
        proc_row = proc[(proc["Facility"] == fac) & (proc["Medicine"] == med)].iloc[0]
        net_order = int(proc_row["Net_Suggested_Order"])

        # Affected facilities for the same medicine
        affected_other = pred[
            (pred["Medicine"] == med) & (pred["Risk"].isin(["Critical", "High", "Moderate"]))
        ]["Facility"].tolist()

        # Donor info
        if not med_transfers.empty:
            donor_descriptions = [
                f"{t['From_Facility']} ({t['Recommended_Units']} units from {t['Source_Batch']}, "
                f"expires in {t['Batch_Days_To_Expiry']} days)"
                for _, t in med_transfers.iterrows()
            ]
            total_in = int(med_transfers["Recommended_Units"].sum())
            new_days = round((usable + total_in) / cons, 1) if cons > 0 else days
            feasibility_text = (
                f"Yes. Safe redistribution of {total_in} units is feasible from "
                + "; ".join(donor_descriptions)
                + f" while protecting donor safety stock. This raises {fac} coverage from {days} to {new_days} days."
            )
            wastage_saved = int(med_transfers["Expiry_Wastage_Prevented"].sum())
            if wastage_saved > 0:
                feasibility_text += f" It also prevents {wastage_saved} units of expiry wastage at the donor facility."
        else:
            total_in = 0
            new_days = days
            feasibility_text = (
                f"No safe inter-facility donor has sufficient excess {med} above its protected safety stock."
            )

        # Procurement requirement
        if net_order > 0:
            proc_text = (
                f"Yes. Net purchase order of {net_order} units is recommended "
                f"(gross requirement {proc_row['Forecasted_Requirement']} units minus current stock {usable} "
                f"and redistribution offset {total_in})."
            )
        else:
            proc_text = (
                f"No immediate external purchase order needed if the {total_in}-unit transfer is authorized."
            )

        # Prioritized action & residual risk
        if row["Risk"] == "Critical" and total_in > 0:
            priority = f"1) Issue simulated transfer proposal ({total_in} units to {fac}) for immediate clinical/logistics approval; 2) Monitor replenishment lead time."
            residual = (
                f"Moderate residual exposure if demand surges above {row['Peak_Daily_Demand']:.2f} units/day "
                f"or if transfer approval is delayed beyond {max(1, int(days) - 1)} day(s)."
            )
        elif row["Risk"] == "Critical":
            priority = f"Escalate emergency procurement of {net_order} units and evaluate therapeutic alternatives."
            residual = f"High stockout risk remains during the {lead}-day supplier lead time."
        else:
            priority = f"Approve planned replenishment ({'transfer + ' if total_in > 0 else ''}{'PO ' + str(net_order) + ' units' if net_order > 0 else 'transfer'}) before stock drops below safety stock ({safety} units)."
            residual = "Low residual risk once replenishment arrives within standard lead time."

        fac_exp = exp[(exp["Facility"] == fac) & (exp["Medicine"] == med) & (exp["Days_To_Expiry"] <= 15)]
        if not fac_exp.empty:
            residual += f" Note: {int(fac_exp['Stock'].sum())} unit(s) at {fac} also have <= 15 days shelf life."

        why_text = (
            f"{fac} is at {row['Risk']} risk of a {med} shortage because usable inventory ({usable} units) "
            f"covers approximately {days} days at {cons:.2f} units/day ({stress_days} days under +{row['Demand_Variation_Pct']:.0f}% demand variation), "
            f"whereas supplier replenishment requires {lead} days (safety stock threshold: {safety} units)."
        )

        briefs.append(
            {
                "Facility": fac,
                "Medicine": med,
                "Risk": str(row["Risk"]),
                "Days_Remaining": days,
                "Why_Shortage": why_text,
                "Affected_Facilities": ", ".join(affected_other),
                "Redistribution_Feasibility": feasibility_text,
                "Procurement_Required": proc_text,
                "Prioritized_Action": priority,
                "Residual_Risk": residual,
            }
        )
    return briefs


# ==============================================================================
# PDF REPORT GENERATION (FPDF2 — Latin-1 safe)
# ==============================================================================


def _pdf_safe(text: object) -> str:
    """Sanitize strings to Latin-1 for built-in FPDF fonts."""
    s = str(text)
    replacements = {
        "—": "-",
        "–": "-",
        "•": "*",
        "÷": "/",
        "×": "x",
        "≤": "<=",
        "≥": ">=",
        "→": "->",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    return s.encode("latin-1", "replace").decode("latin-1")


def generate_pdf_report(title: str, subtitle: str, df_table: pd.DataFrame, notes: list[str] | None = None) -> bytes:
    """Create a clean, landscape PDF report table using FPDF2."""
    pdf = FPDF(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    # Header bar
    pdf.set_fill_color(11, 37, 69)
    pdf.rect(0, 0, 297, 24, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_xy(12, 6)
    pdf.cell(0, 7, _pdf_safe(f"PharmaNex AI - {title}"), ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_x(12)
    pdf.cell(0, 5, _pdf_safe(f"{subtitle} | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"), ln=True)

    pdf.set_text_color(15, 23, 42)
    pdf.ln(8)

    if notes:
        pdf.set_font("Helvetica", "I", 8.5)
        for note in notes:
            pdf.multi_cell(0, 4.5, _pdf_safe(note))
        pdf.ln(3)

    if df_table.empty:
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 8, "No records matched this report.", ln=True)
        return bytes(pdf.output())

    cols = list(df_table.columns)
    usable_width = 273.0
    col_w = usable_width / len(cols)
    font_size = 7.5 if len(cols) <= 9 else 6.5

    def _draw_header():
        pdf.set_fill_color(19, 93, 150)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", font_size)
        for c in cols:
            header_txt = _pdf_safe(str(c).replace("_", " "))
            max_chars = max(8, int(col_w * 0.45))
            if len(header_txt) > max_chars:
                header_txt = header_txt[: max_chars - 2] + ".."
            pdf.cell(col_w, 7, header_txt, border=1, align="L", fill=True)
        pdf.ln()
        pdf.set_text_color(15, 23, 42)
        pdf.set_font("Helvetica", "", font_size)

    _draw_header()
    for row_idx, (_, row) in enumerate(df_table.iterrows()):
        if pdf.get_y() > 186:
            pdf.add_page()
            _draw_header()
        fill = row_idx % 2 == 1
        pdf.set_fill_color(241, 245, 249)
        for c in cols:
            val = _pdf_safe(row[c])
            max_chars = max(10, int(col_w * 0.52))
            if len(val) > max_chars:
                val = val[: max_chars - 2] + ".."
            pdf.cell(col_w, 6, val, border=1, align="L", fill=fill)
        pdf.ln()

    return bytes(pdf.output())


# ==============================================================================
# UI HELPERS
# ==============================================================================


def render_kpi_card(col, label: str, value: str, sub: str = "", accent: str = "#0B2545"):
    col.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">{label}</div>
          <div class="kpi-value" style="color:{accent};">{value}</div>
          <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color="#0F172A", size=12),
        margin=dict(l=14, r=14, t=42, b=14),
        height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#E2E8F0")
    return fig


def risk_badge_html(risk: str) -> str:
    cls_map = {
        "Critical": "pill-critical",
        "High": "pill-high",
        "Moderate": "pill-moderate",
        "Low": "pill-low",
    }
    cls = cls_map.get(risk, "pill-demo")
    return f'<span class="pill {cls}">{risk}</span>'


# ==============================================================================
# SESSION INITIALIZATION & SIDEBAR NAVIGATION
# ==============================================================================

if "inventory" not in st.session_state:
    try:
        st.session_state.inventory, st.session_state.data_source = load_initial_data()
        st.session_state.data_error = None
    except Exception as exc:
        st.session_state.inventory = pd.DataFrame(columns=EXTENDED_COLUMNS)
        st.session_state.data_source = "Error loading CSV"
        st.session_state.data_error = str(exc)

if "active_module" not in st.session_state:
    st.session_state.active_module = MODULES[0]

if "audit_log" not in st.session_state:
    st.session_state.audit_log = []

df = st.session_state.inventory.copy()
pred_all = calculate_stockout_predictions(df) if not df.empty else pd.DataFrame()
exp_all = calculate_expiry_intelligence(df) if not df.empty else pd.DataFrame()
redist_all = calculate_redistribution_plan(df) if not df.empty else pd.DataFrame()
proc_all = calculate_procurement_plan(df) if not df.empty else pd.DataFrame()

# Sidebar
with st.sidebar:
    st.markdown("## PharmaNex AI")
    st.caption("Supply-Chain Intelligence Platform")
    selected_module = st.radio(
        "NAVIGATION",
        MODULES,
        index=MODULES.index(st.session_state.active_module)
        if st.session_state.active_module in MODULES
        else 0,
    )
    st.session_state.active_module = selected_module

    st.divider()
    st.markdown("**Active Dataset**")
    st.caption(st.session_state.data_source)
    if not df.empty:
        is_demo_present = (df["Record_Type"] == "Simulated Demo").any()
        if is_demo_present:
            st.info("Contains records labeled **Simulated Demo** for scenario demonstration.")
        crit_cnt = int((pred_all["Risk"] == "Critical").sum())
        st.caption(
            f"Facilities: {df['Facility'].nunique()} | Medicines: {df['Medicine'].nunique()} | Critical Alerts: {crit_cnt}"
        )

    if st.button("Reset to Simulated Demo", use_container_width=True):
        st.session_state.inventory = build_demo_dataframe()
        st.session_state.data_source = "Built-in Simulated Demonstration"
        st.session_state.data_error = None
        save_inventory(st.session_state.inventory)
        st.rerun()

    st.divider()
    st.caption(
        "Governance Notice: All redistribution proposals and forecasts are decision-support "
        "simulations requiring authorized healthcare and supply-chain approval."
    )

# Brand Header
st.markdown(
    """
<div class="brand-banner">
  <div class="brand-kicker">Intelligent Healthcare Supply Chain &amp; Medicine Redistribution Platform</div>
  <h1 class="brand-title">PharmaNex AI</h1>
  <p class="brand-subtitle">Predict Shortages. Connect Facilities. Save Essential Resources.</p>
</div>
""",
    unsafe_allow_html=True,
)

if st.session_state.data_error:
    st.error(f"Could not load inventory dataset: {st.session_state.data_error}")
    st.stop()

if df.empty:
    st.warning("No inventory records are currently loaded. Add a medicine batch or import a CSV in Smart Inventory Management.")


# ==============================================================================
# MODULE 1: EXECUTIVE DASHBOARD
# ==============================================================================
if selected_module == "Executive Dashboard":
    st.subheader("Executive Supply-Chain Overview")
    st.caption(
        "Real-time multi-facility metrics computed directly from active inventory records. "
        "Demo records are explicitly marked as simulated data."
    )

    if not df.empty:
        total_meds = int(df["Medicine"].nunique())
        total_facs = int(df["Facility"].nunique())
        total_units = int(df["Stock"].sum())
        critical_alerts = int((pred_all["Risk"] == "Critical").sum())
        predicted_stockouts = int(pred_all["Risk"].isin(["Critical", "High"]).sum())
        nearing_expiry = int((exp_all["Days_To_Expiry"] <= 30).sum())
        redist_opps = len(redist_all)
        redist_units = int(redist_all["Recommended_Units"].sum()) if not redist_all.empty else 0
        proc_recs = int((proc_all["Net_Suggested_Order"] > 0).sum()) if not proc_all.empty else 0
        health_score, health_label = compute_inventory_health_score(pred_all, exp_all)

        # Row 1 KPIs (5 cards)
        r1 = st.columns(5)
        render_kpi_card(r1[0], "Medicines Tracked", f"{total_meds}", "Unique formulations")
        render_kpi_card(r1[1], "Healthcare Facilities", f"{total_facs}", "Connected network nodes")
        render_kpi_card(r1[2], "Total Inventory Units", f"{total_units:,}", f"{len(df)} active batches")
        render_kpi_card(
            r1[3],
            "Critical Stock Alerts",
            f"{critical_alerts}",
            "Runout <= lead time",
            accent="#DC2626" if critical_alerts > 0 else "#0D9488",
        )
        render_kpi_card(
            r1[4],
            "Inventory Health",
            f"{health_score}/100",
            f"Status: {health_label}",
            accent="#0D9488" if health_score >= 70 else "#D97706",
        )

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

        # Row 2 KPIs (4 cards)
        r2 = st.columns(4)
        render_kpi_card(
            r2[0],
            "Predicted Stockouts",
            f"{predicted_stockouts}",
            "Critical + High risk lines",
            accent="#D97706" if predicted_stockouts > 0 else "#0D9488",
        )
        render_kpi_card(
            r2[1],
            "Nearing Expiry (<=30d)",
            f"{nearing_expiry}",
            f"{int(exp_all['Quantity_At_Risk'].sum()):,} units at risk",
            accent="#D97706" if nearing_expiry > 0 else "#0D9488",
        )
        render_kpi_card(
            r2[2],
            "Redistribution Options",
            f"{redist_opps}",
            f"{redist_units:,} transferable units",
            accent="#135D96",
        )
        render_kpi_card(
            r2[3],
            "Procurement Orders",
            f"{proc_recs}",
            "Net orders after transfers",
            accent="#0B2545",
        )

        st.divider()

        # Interactive Charts Row 1
        c_left, c_right = st.columns(2)
        with c_left:
            fig_stock = px.bar(
                pred_all,
                x="Medicine",
                y="Usable_Stock",
                color="Facility",
                barmode="group",
                title="Medicine Stock Distribution Across Facilities",
                color_discrete_sequence=["#0B2545", "#135D96", "#0D9488", "#14B8A6", "#64748B"],
            )
            fig_stock.update_layout(xaxis_title="Medicine", yaxis_title="Usable Units")
            st.plotly_chart(style_plotly(fig_stock), use_container_width=True)

        with c_right:
            fac_comp = calculate_facility_comparison(df)
            fig_fac = px.bar(
                fac_comp,
                x="Facility",
                y=["Total_Usable_Units", "Units_At_Expiry_Risk"],
                barmode="group",
                title="Facility-Wise Inventory vs. Expiry Exposure",
                color_discrete_map={
                    "Total_Usable_Units": "#135D96",
                    "Units_At_Expiry_Risk": "#D97706",
                },
            )
            fig_fac.update_layout(xaxis_title="Facility", yaxis_title="Units")
            st.plotly_chart(style_plotly(fig_fac), use_container_width=True)

        # Interactive Charts Row 2
        c1, c2, c3 = st.columns(3)
        with c1:
            risk_counts = (
                pred_all["Risk"].value_counts().reindex(RISK_ORDER, fill_value=0).reset_index()
            )
            risk_counts.columns = ["Risk", "Count"]
            fig_risk = px.bar(
                risk_counts,
                x="Risk",
                y="Count",
                color="Risk",
                title="Shortage Risk Overview",
                color_discrete_map=RISK_COLORS,
            )
            fig_risk.update_layout(showlegend=False, xaxis_title="", yaxis_title="Facility-Medicine Lines")
            st.plotly_chart(style_plotly(fig_risk, height=320), use_container_width=True)

        with c2:
            # 14-day projected depletion trend per medicine across network
            days_axis = np.arange(0, 15)
            trend_rows = []
            for med in sorted(pred_all["Medicine"].unique()):
                med_df = pred_all[pred_all["Medicine"] == med]
                total_med_stock = float(med_df["Usable_Stock"].sum())
                total_med_cons = float(med_df["Daily_Consumption"].sum())
                for d in days_axis:
                    trend_rows.append(
                        {
                            "Day": int(d),
                            "Medicine": med,
                            "Projected_Stock": max(0.0, round(total_med_stock - total_med_cons * d, 1)),
                        }
                    )
            trend_df = pd.DataFrame(trend_rows)
            fig_trend = px.line(
                trend_df,
                x="Day",
                y="Projected_Stock",
                color="Medicine",
                markers=True,
                title="Projected 14-Day Network Depletion",
                color_discrete_sequence=["#0B2545", "#0D9488", "#135D96", "#D97706"],
            )
            fig_trend.update_layout(xaxis_title="Days From Today", yaxis_title="Projected Units")
            st.plotly_chart(style_plotly(fig_trend, height=320), use_container_width=True)

        with c3:
            exp_counts = exp_all.groupby("Expiry_Category", as_index=False)["Stock"].sum()
            fig_exp = px.pie(
                exp_counts,
                names="Expiry_Category",
                values="Stock",
                hole=0.52,
                title="Expiry Risk Distribution (Units)",
                color="Expiry_Category",
                color_discrete_map=EXPIRY_COLORS,
            )
            st.plotly_chart(style_plotly(fig_exp, height=320), use_container_width=True)

        # Priority Action Queue
        st.subheader("Priority Action Queue")
        attention = pred_all[pred_all["Risk"].isin(["Critical", "High", "Moderate"])].sort_values(
            "Days_Remaining"
        )
        if attention.empty:
            st.success("All tracked facility-medicine pairs are currently in Low risk status.")
        else:
            view_att = attention.copy()
            view_att["Days_Remaining"] = view_att["Days_Remaining"].replace(np.inf, np.nan).round(1)
            st.dataframe(
                view_att[
                    [
                        "Facility",
                        "Medicine",
                        "Usable_Stock",
                        "Daily_Consumption",
                        "Days_Remaining",
                        "Expected_Stockout_Date",
                        "Risk",
                        "Recommended_Action",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )


# ==============================================================================
# MODULE 2: SMART INVENTORY MANAGEMENT
# ==============================================================================
elif selected_module == "Smart Inventory Management":
    st.subheader("Smart Inventory Management")
    st.caption("Manage batch-level stock records, receive or issue inventory, validate updates, and import/export CSVs.")

    # Search and Filters
    f_col1, f_col2, f_col3 = st.columns([2, 1.3, 1.3])
    search_query = f_col1.text_input("Search medicine or batch number", placeholder="e.g., Medicine X or BATCH-MX")
    fac_options = ["All Facilities"] + (sorted(df["Facility"].unique().tolist()) if not df.empty else [])
    fac_filter = f_col2.selectbox("Filter by healthcare facility", fac_options)
    status_filter = f_col3.selectbox(
        "Filter by expiry status",
        ["All Statuses", "Expired (Do Not Dispense)", "Critical Expiry (1-15d)", "Approaching Expiry", "Healthy"],
    )

    filtered_df = exp_all.copy() if not exp_all.empty else pd.DataFrame(columns=EXTENDED_COLUMNS)
    if not filtered_df.empty:
        if search_query.strip():
            q = search_query.strip().casefold()
            filtered_df = filtered_df[
                filtered_df["Medicine"].str.casefold().str.contains(q, regex=False)
                | filtered_df["Batch_Number"].str.casefold().str.contains(q, regex=False)
            ]
        if fac_filter != "All Facilities":
            filtered_df = filtered_df[filtered_df["Facility"] == fac_filter]
        if status_filter != "All Statuses":
            filtered_df = filtered_df[filtered_df["Expiry_Category"] == status_filter]

    st.markdown("#### Current Inventory Records")
    if filtered_df.empty:
        st.info("No matching inventory records found.")
    else:
        display_cols = [
            "Facility",
            "Medicine",
            "Batch_Number",
            "Stock",
            "Daily_Consumption",
            "Demand_Variation_Pct",
            "Expiry_Date",
            "Days_To_Expiry",
            "Reorder_Level",
            "Safety_Stock",
            "Lead_Time_Days",
            "Dispense_Status",
            "Record_Type",
        ]
        st.dataframe(filtered_df[display_cols], use_container_width=True, hide_index=True)

    # Management Tabs: Add, Transaction, Edit, Delete, CSV Import/Export
    tab_add, tab_tx, tab_edit, tab_del, tab_csv = st.tabs(
        ["Add Medicine Batch", "Receive / Issue Stock", "Edit Record", "Delete Record", "Import / Export CSV"]
    )

    with tab_add:
        with st.form("add_medicine_form", clear_on_submit=True):
            a1, a2, a3 = st.columns(3)
            new_fac = a1.text_input("Facility name", placeholder="e.g., Facility A")
            new_med = a2.text_input("Medicine name", placeholder="e.g., Amoxicillin 500mg")
            new_batch = a3.text_input("Batch number", placeholder="e.g., BATCH-AMX-01")

            b1, b2, b3, b4 = st.columns(4)
            new_stock = b1.number_input("Current stock (units)", min_value=0, step=1, value=50)
            new_cons = b2.number_input("Average daily consumption", min_value=0.0, step=0.5, value=2.0)
            new_var = b3.number_input("Demand variation (%)", min_value=0.0, max_value=200.0, step=1.0, value=10.0)
            new_exp_date = b4.date_input("Expiry date", value=date.today() + timedelta(days=90))

            c1, c2, c3, c4 = st.columns(4)
            new_reorder = c1.number_input("Reorder level", min_value=0, step=1, value=20)
            new_safety = c2.number_input("Safety stock", min_value=0, step=1, value=15)
            new_lead = c3.number_input("Supplier lead time (days)", min_value=0, step=1, value=7)
            new_dist = c4.number_input("Distance from hub (km)", min_value=0.0, step=1.0, value=10.0)

            submitted_add = st.form_submit_button("Add Medicine Record", type="primary")
            if submitted_add:
                if not new_fac.strip() or not new_med.strip() or not new_batch.strip():
                    st.error("Facility name, medicine name, and batch number are all required.")
                else:
                    row_dict = {
                        "Facility": new_fac.strip(),
                        "Medicine": new_med.strip(),
                        "Batch_Number": new_batch.strip(),
                        "Stock": int(new_stock),
                        "Daily_Consumption": float(new_cons),
                        "Demand_Variation_Pct": float(new_var),
                        "Expiry_Date": new_exp_date.isoformat(),
                        "Days_To_Expiry": int((new_exp_date - date.today()).days),
                        "Reorder_Level": int(new_reorder),
                        "Safety_Stock": int(new_safety),
                        "Lead_Time_Days": int(new_lead),
                        "Distance_KM": float(new_dist),
                        "Record_Type": "User Entry",
                    }
                    try:
                        candidate = pd.concat([df, pd.DataFrame([row_dict])], ignore_index=True)
                        validated = validate_inventory(candidate)
                        st.session_state.inventory = validated
                        _, msg = save_inventory(validated)
                        st.session_state.audit_log.append(
                            f"{datetime.now().strftime('%H:%M:%S')} - Added {new_med.strip()} ({new_batch.strip()}) at {new_fac.strip()}"
                        )
                        st.success(f"Record added successfully. {msg}")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Validation error: {exc}")

    with tab_tx:
        if df.empty:
            st.info("Add or import inventory first to record stock transactions.")
        else:
            tx_options = {
                f"{r.Facility} | {r.Medicine} | {r.Batch_Number} (Stock: {r.Stock}, Days to Expiry: {r.Days_To_Expiry})": i
                for i, r in df.iterrows()
            }
            chosen_tx = st.selectbox("Select batch for transaction", list(tx_options.keys()), key="tx_select")
            tx_idx = tx_options[chosen_tx]
            tx_row = df.loc[tx_idx]

            if int(tx_row["Days_To_Expiry"]) <= 0:
                st.error(
                    f"Batch {tx_row['Batch_Number']} is EXPIRED ({tx_row['Expiry_Date']}). "
                    "Issuing expired medicine is blocked for patient safety."
                )

            with st.form("stock_tx_form"):
                op = st.radio("Transaction type", ["Receive Stock", "Issue Stock"], horizontal=True)
                qty = st.number_input("Quantity (units)", min_value=1, step=1, value=1)
                apply_tx = st.form_submit_button("Apply Transaction", type="primary")
                if apply_tx:
                    current_qty = int(tx_row["Stock"])
                    if op == "Issue Stock" and int(tx_row["Days_To_Expiry"]) <= 0:
                        st.error("Blocked: cannot issue expired medicine.")
                    elif op == "Issue Stock" and qty > current_qty:
                        st.error(f"Cannot issue {qty} units; only {current_qty} units available.")
                    else:
                        updated = df.copy()
                        updated.loc[tx_idx, "Stock"] = current_qty + qty if op == "Receive Stock" else current_qty - qty
                        validated = validate_inventory(updated)
                        st.session_state.inventory = validated
                        _, msg = save_inventory(validated)
                        st.session_state.audit_log.append(
                            f"{datetime.now().strftime('%H:%M:%S')} - {op}: {qty} units of {tx_row['Medicine']} ({tx_row['Batch_Number']}) at {tx_row['Facility']}"
                        )
                        st.success(f"Transaction applied. {msg}")
                        st.rerun()

    with tab_edit:
        if df.empty:
            st.info("No records available to edit.")
        else:
            edit_options = {
                f"{r.Facility} | {r.Medicine} | {r.Batch_Number}": i for i, r in df.iterrows()
            }
            chosen_edit = st.selectbox("Select record to edit", list(edit_options.keys()), key="edit_select")
            e_idx = edit_options[chosen_edit]
            e_row = df.loc[e_idx]

            with st.form("edit_medicine_form"):
                ea, eb, ec, ed = st.columns(4)
                e_stock = ea.number_input("Stock", min_value=0, value=int(e_row["Stock"]), step=1)
                e_cons = eb.number_input("Daily consumption", min_value=0.0, value=float(e_row["Daily_Consumption"]), step=0.25)
                e_var = ec.number_input("Demand variation (%)", min_value=0.0, max_value=200.0, value=float(e_row["Demand_Variation_Pct"]), step=1.0)
                e_exp = ed.date_input("Expiry date", value=date.fromisoformat(str(e_row["Expiry_Date"])))

                ee, ef, eg, eh = st.columns(4)
                e_reorder = ee.number_input("Reorder level", min_value=0, value=int(e_row["Reorder_Level"]), step=1)
                e_safety = ef.number_input("Safety stock", min_value=0, value=int(e_row["Safety_Stock"]), step=1)
                e_lead = eg.number_input("Lead time (days)", min_value=0, value=int(e_row["Lead_Time_Days"]), step=1)
                e_dist = eh.number_input("Distance (km)", min_value=0.0, value=float(e_row["Distance_KM"]), step=1.0)

                save_ed = st.form_submit_button("Save Changes", type="primary")
                if save_ed:
                    updated = df.copy()
                    updated.loc[e_idx, "Stock"] = int(e_stock)
                    updated.loc[e_idx, "Daily_Consumption"] = float(e_cons)
                    updated.loc[e_idx, "Demand_Variation_Pct"] = float(e_var)
                    updated.loc[e_idx, "Expiry_Date"] = e_exp.isoformat()
                    updated.loc[e_idx, "Days_To_Expiry"] = int((e_exp - date.today()).days)
                    updated.loc[e_idx, "Reorder_Level"] = int(e_reorder)
                    updated.loc[e_idx, "Safety_Stock"] = int(e_safety)
                    updated.loc[e_idx, "Lead_Time_Days"] = int(e_lead)
                    updated.loc[e_idx, "Distance_KM"] = float(e_dist)
                    validated = validate_inventory(updated)
                    st.session_state.inventory = validated
                    _, msg = save_inventory(validated)
                    st.success(f"Record updated. {msg}")
                    st.rerun()

    with tab_del:
        if df.empty:
            st.info("No records available to delete.")
        else:
            del_options = {
                f"{r.Facility} | {r.Medicine} | {r.Batch_Number} ({r.Stock} units)": i
                for i, r in df.iterrows()
            }
            chosen_del = st.selectbox("Select record to delete", list(del_options.keys()), key="del_select")
            d_idx = del_options[chosen_del]
            confirm_del = st.checkbox(
                f"I confirm permanent removal of '{chosen_del}' from the active inventory session.",
                key=f"confirm_del_{chosen_del}",
            )
            if st.button("Delete Selected Record", type="primary", disabled=not confirm_del):
                updated = df.drop(index=d_idx).reset_index(drop=True)
                st.session_state.inventory = updated
                _, msg = save_inventory(updated)
                st.session_state.audit_log.append(
                    f"{datetime.now().strftime('%H:%M:%S')} - Deleted {chosen_del}"
                )
                st.success(f"Record deleted. {msg}")
                st.rerun()

    with tab_csv:
        st.markdown("##### Upload Inventory CSV")
        st.caption(
            "Supports both the full PharmaNex AI schema and the legacy 8-column MediStock schema "
            "(missing Batch_Number, Safety_Stock, and Demand_Variation_Pct are safely defaulted)."
        )
        st.code(", ".join(EXTENDED_COLUMNS), language="text")
        uploaded = st.file_uploader("Choose CSV file", type=["csv"])
        if uploaded is not None:
            try:
                raw_csv = pd.read_csv(uploaded)
                validated_upload = validate_inventory(raw_csv)
                st.success(f"Validated {len(validated_upload)} records successfully.")
                st.dataframe(validated_upload, use_container_width=True, hide_index=True)
                if st.button("Replace Active Inventory With Uploaded CSV", type="primary"):
                    st.session_state.inventory = validated_upload
                    st.session_state.data_source = f"Uploaded CSV ({len(validated_upload)} records)"
                    _, msg = save_inventory(validated_upload)
                    st.success(f"Inventory replaced. {msg}")
                    st.rerun()
            except Exception as exc:
                st.error(f"CSV validation failed: {exc}")

        if not df.empty:
            st.download_button(
                "Export Current Inventory CSV",
                df.to_csv(index=False).encode("utf-8"),
                "pharmanex_inventory.csv",
                "text/csv",
            )

    if st.session_state.audit_log:
        with st.expander("Session Activity Log", expanded=False):
            for entry in reversed(st.session_state.audit_log[-15:]):
                st.text(entry)


# ==============================================================================
# MODULE 3: AI STOCKOUT PREDICTION
# ==============================================================================
elif selected_module == "AI Stockout Prediction":
    st.subheader("AI Stockout Prediction Engine")
    st.caption(
        "Forecasts days of stock remaining and expected stockout dates from usable (non-expired) stock, "
        "average daily demand, demand variation, supplier lead time, and safety stock."
    )

    if not pred_all.empty:
        k1, k2, k3, k4 = st.columns(4)
        render_kpi_card(k1, "Critical Risk", str(int((pred_all["Risk"] == "Critical").sum())), "Immediate action", "#DC2626")
        render_kpi_card(k2, "High Risk", str(int((pred_all["Risk"] == "High").sum())), "Below safety/reorder", "#D97706")
        render_kpi_card(k3, "Moderate Risk", str(int((pred_all["Risk"] == "Moderate").sum())), "Within lead + 7d", "#0284C7")
        render_kpi_card(k4, "Low Risk", str(int((pred_all["Risk"] == "Low").sum())), "Healthy buffer", "#0D9488")

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

        show_pred = pred_all.copy()
        show_pred["Days_Remaining"] = show_pred["Days_Remaining"].replace(np.inf, np.nan).round(1)
        show_pred["Stress_Days_Remaining"] = show_pred["Stress_Days_Remaining"].replace(np.inf, np.nan).round(1)

        st.dataframe(
            show_pred[
                [
                    "Facility",
                    "Medicine",
                    "Usable_Stock",
                    "Daily_Consumption",
                    "Demand_Variation_Pct",
                    "Days_Remaining",
                    "Stress_Days_Remaining",
                    "Lead_Time_Days",
                    "Safety_Stock",
                    "Expected_Stockout_Date",
                    "Risk",
                    "Recommended_Action",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        # Chart: Days Remaining vs Supplier Lead Time
        plot_df = show_pred.dropna(subset=["Days_Remaining"]).copy()
        if not plot_df.empty:
            plot_df["Pair"] = plot_df["Facility"] + " — " + plot_df["Medicine"]
            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    x=plot_df["Pair"],
                    y=plot_df["Days_Remaining"],
                    name="Baseline Days Remaining",
                    marker_color=[RISK_COLORS.get(r, "#135D96") for r in plot_df["Risk"]],
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=plot_df["Pair"],
                    y=plot_df["Lead_Time_Days"],
                    name="Supplier Lead Time (Days)",
                    mode="markers+lines",
                    line=dict(color="#0B2545", width=2, dash="dash"),
                    marker=dict(size=8),
                )
            )
            fig.update_layout(
                title="Estimated Days of Stock Remaining vs. Supplier Lead Time",
                xaxis_title="Facility & Medicine",
                yaxis_title="Days",
            )
            st.plotly_chart(style_plotly(fig, height=380), use_container_width=True)

        st.info(
            "Forecasting Methodology & Transparency: Days Remaining = Usable Stock / Average Daily Consumption. "
            "Stress Days Remaining models peak demand = Average Daily Consumption x (1 + Demand Variation %). "
            "Because snapshot CSV inventories do not contain multi-month daily dispensing time series, PharmaNex AI "
            "uses explainable parametric forecasting and variance bounds rather than claiming unvalidated ML accuracy."
        )


# ==============================================================================
# MODULE 4: HEALTHCARE FACILITY NETWORK
# ==============================================================================
elif selected_module == "Healthcare Facility Network":
    st.subheader("Healthcare Facility Network")
    st.caption("Cross-facility visibility comparing medicine availability, shortages, surplus nodes, and transfer corridors.")

    if not pred_all.empty:
        fac_summary = calculate_facility_comparison(df)
        st.markdown("#### Facility Network Summary")
        st.dataframe(fac_summary, use_container_width=True, hide_index=True)

        # Availability Pivot Matrix (matching Section 6 matrix)
        st.markdown("#### Multi-Facility Medicine Availability Matrix (Usable Units)")
        pivot_stock = pred_all.pivot_table(
            index="Medicine", columns="Facility", values="Usable_Stock", aggfunc="sum", fill_value=0
        )
        st.dataframe(pivot_stock, use_container_width=True)

        # Interactive Network Visualization
        st.markdown("#### Visual Healthcare Facility Network & Redistribution Corridors")
        med_choices = ["All Medicines"] + sorted(pred_all["Medicine"].unique().tolist())
        net_med = st.selectbox("Filter network view by medicine", med_choices)

        facilities = sorted(fac_summary["Facility"].tolist())
        n_fac = len(facilities)
        angles = np.linspace(0, 2 * np.pi, n_fac, endpoint=False) + np.pi / 6
        coords = {
            fac: (float(np.cos(ang) * 1.4), float(np.sin(ang) * 1.1))
            for fac, ang in zip(facilities, angles)
        }

        fig_net = go.Figure()

        # Edges: recommended redistribution corridors
        net_redist = redist_all if net_med == "All Medicines" else redist_all[redist_all["Medicine"] == net_med]
        if not net_redist.empty:
            edge_agg = (
                net_redist.groupby(["From_Facility", "To_Facility"], as_index=False)
                .agg(
                    Units=("Recommended_Units", "sum"),
                    Meds=("Medicine", lambda s: ", ".join(sorted(set(s)))),
                )
            )
            for _, edge in edge_agg.iterrows():
                x0, y0 = coords[edge["From_Facility"]]
                x1, y1 = coords[edge["To_Facility"]]
                fig_net.add_trace(
                    go.Scatter(
                        x=[x0, x1],
                        y=[y0, y1],
                        mode="lines",
                        line=dict(width=3, color="#0D9488"),
                        hoverinfo="text",
                        text=f"Transfer: {edge['From_Facility']} -> {edge['To_Facility']} ({edge['Units']} units: {edge['Meds']})",
                        showlegend=False,
                    )
                )
                # Midpoint label
                fig_net.add_annotation(
                    x=(x0 + x1) / 2,
                    y=(y0 + y1) / 2,
                    text=f"{edge['From_Facility']} -> {edge['To_Facility']}: {edge['Units']}u",
                    showarrow=False,
                    font=dict(size=10, color="#0B2545"),
                    bgcolor="#CCFBF1",
                    bordercolor="#0D9488",
                    borderpad=3,
                )

        # Nodes: facilities
        node_x, node_y, node_colors, node_sizes, node_text, node_hover = [], [], [], [], [], []
        for _, f_row in fac_summary.iterrows():
            f_name = f_row["Facility"]
            x, y = coords[f_name]
            node_x.append(x)
            node_y.append(y)

            if net_med == "All Medicines":
                crit = int(f_row["Critical_Alerts"])
                high = int(f_row["High_Alerts"])
                status_color = "#DC2626" if crit > 0 else ("#D97706" if high > 0 else "#0D9488")
                stock_lbl = f"{int(f_row['Total_Usable_Units'])} units"
                hover_txt = (
                    f"<b>{f_name}</b><br>Total Usable Stock: {int(f_row['Total_Usable_Units'])}<br>"
                    f"Critical Alerts: {crit} | High Alerts: {high}<br>"
                    f"Surplus Medicines: {int(f_row['Surplus_Medicines'])}"
                )
                size = max(34, min(62, 26 + int(f_row["Total_Usable_Units"]) / 6))
            else:
                sub = pred_all[(pred_all["Facility"] == f_name) & (pred_all["Medicine"] == net_med)]
                if sub.empty:
                    status_color = "#64748B"
                    stock_lbl = "0 units"
                    hover_txt = f"<b>{f_name}</b><br>No {net_med} record"
                    size = 32
                else:
                    r_sub = sub.iloc[0]
                    status_color = RISK_COLORS.get(r_sub["Risk"], "#135D96")
                    stock_lbl = f"{int(r_sub['Usable_Stock'])} units ({r_sub['Risk']})"
                    days_v = round(float(r_sub["Days_Remaining"]), 1) if np.isfinite(r_sub["Days_Remaining"]) else "N/A"
                    hover_txt = (
                        f"<b>{f_name} — {net_med}</b><br>Usable Stock: {int(r_sub['Usable_Stock'])}<br>"
                        f"Days Remaining: {days_v}<br>Risk: {r_sub['Risk']}"
                    )
                    size = max(34, min(62, 28 + int(r_sub["Usable_Stock"]) / 3))

            node_colors.append(status_color)
            node_sizes.append(size)
            node_text.append(f"<b>{f_name}</b><br>{stock_lbl}")
            node_hover.append(hover_txt)

        fig_net.add_trace(
            go.Scatter(
                x=node_x,
                y=node_y,
                mode="markers+text",
                marker=dict(size=node_sizes, color=node_colors, line=dict(width=3, color="#FFFFFF")),
                text=node_text,
                textposition="bottom center",
                hoverinfo="text",
                hovertext=node_hover,
                showlegend=False,
            )
        )
        fig_net.update_layout(
            title="Facility Network Topology (Red: Critical, Amber: High/Watch, Teal: Low Risk/Surplus, Green Lines: Safe Transfers)",
            xaxis=dict(visible=False, range=[-2.2, 2.2]),
            yaxis=dict(visible=False, range=[-1.8, 1.8]),
            height=450,
            plot_bgcolor="#F8FAFC",
            paper_bgcolor="#FFFFFF",
            margin=dict(l=10, r=10, t=44, b=10),
        )
        st.plotly_chart(fig_net, use_container_width=True)


# ==============================================================================
# MODULE 5: INTELLIGENT MEDICINE REDISTRIBUTION
# ==============================================================================
elif selected_module == "Medicine Redistribution":
    st.subheader("Intelligent Medicine Redistribution Engine")
    st.caption(
        "Matches shortage facilities with safe donor surplus while protecting donor safety stock, "
        "checking batch expiry constraints, and prioritizing near-expiry stock to minimize wastage."
    )

    buffer_days = st.slider("Target receiver coverage buffer beyond lead time (days)", 3, 21, 7)
    redist_custom = calculate_redistribution_plan(df, target_buffer_days=buffer_days)

    if redist_custom.empty:
        st.info("No safe inter-facility redistribution transfers are currently feasible under safety-stock and expiry constraints.")
    else:
        r_k1, r_k2, r_k3 = st.columns(3)
        render_kpi_card(r_k1, "Transfer Proposals", str(len(redist_custom)), "Safety-stock protected", "#135D96")
        render_kpi_card(r_k2, "Total Recommended Units", f"{int(redist_custom['Recommended_Units'].sum()):,}", "Simulated transfers", "#0D9488")
        render_kpi_card(r_k3, "Expiry Wastage Prevented", f"{int(redist_custom['Expiry_Wastage_Prevented'].sum()):,}", "Units saved from expiry", "#0B2545")

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        st.dataframe(redist_custom, use_container_width=True, hide_index=True)

        # Impact Comparison Chart
        fig_imp = go.Figure()
        labels = redist_custom["Medicine"] + ": " + redist_custom["From_Facility"] + " -> " + redist_custom["To_Facility"]
        fig_imp.add_trace(go.Bar(x=labels, y=redist_custom["Receiver_Days_Before"], name="Receiver Days Before", marker_color="#DC2626"))
        fig_imp.add_trace(go.Bar(x=labels, y=redist_custom["Receiver_Days_After"], name="Receiver Days After", marker_color="#0D9488"))
        fig_imp.update_layout(barmode="group", title="Expected Receiver Stock Coverage Impact (Days)", yaxis_title="Days of Stock")
        st.plotly_chart(style_plotly(fig_imp), use_container_width=True)

        # Simulated Transfer Proposal Generator
        st.markdown("#### Generate Transfer Proposal for Authorized Personnel")
        prop_labels = [
            f"Proposal #{idx + 1}: {r['Medicine']} | {r['Recommended_Units']} units ({r['From_Facility']} -> {r['To_Facility']})"
            for idx, r in redist_custom.iterrows()
        ]
        sel_idx = st.selectbox("Select recommendation to generate formal proposal", range(len(prop_labels)), format_func=lambda i: prop_labels[i])
        sel_row = redist_custom.iloc[sel_idx]

        p1, p2 = st.columns(2)
        author_name = p1.text_input("Prepared by / Reviewing Officer", value="Pharmacy Operations Lead")
        transport_notes = p2.text_input("Cold-chain & logistics note", value="Verify batch integrity, storage temperature, and courier manifest before dispatch.")

        proposal_text = (
            f"PHARMANEX AI - SIMULATED MEDICINE REDISTRIBUTION PROPOSAL\n"
            f"==========================================================\n"
            f"Status:            SIMULATED - REQUIRES AUTHORIZED PERSONNEL APPROVAL\n"
            f"Generated At:      {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
            f"Prepared By:       {author_name}\n\n"
            f"Medicine:          {sel_row['Medicine']}\n"
            f"Source Facility:   {sel_row['From_Facility']} (Batch: {sel_row['Source_Batch']})\n"
            f"Batch Expiry Date: {sel_row['Batch_Expiry_Date']} ({sel_row['Batch_Days_To_Expiry']} days remaining)\n"
            f"Target Facility:   {sel_row['To_Facility']}\n"
            f"Transfer Quantity: {sel_row['Recommended_Units']} units\n"
            f"Approx. Distance:  {sel_row['Approx_Distance_KM']} km\n\n"
            f"Projected Operational Impact:\n"
            f"- Receiver Coverage: {sel_row['Receiver_Days_Before']} days -> {sel_row['Receiver_Days_After']} days\n"
            f"- Donor Coverage:    {sel_row['Donor_Days_Before']} days -> {sel_row['Donor_Days_After']} days (safety stock protected)\n"
            f"- Expiry Wastage Prevented: {sel_row['Expiry_Wastage_Prevented']} units\n\n"
            f"Logistics & Governance Note:\n{transport_notes}\n"
            f"Note: PharmaNex AI never automatically moves real clinical inventory."
        )

        st.markdown(f'<div class="proposal-box"><pre style="margin:0;white-space:pre-wrap;font-family:Inter,sans-serif;font-size:0.88rem;">{proposal_text}</pre></div>', unsafe_allow_html=True)

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download Transfer Proposal (TXT)",
            proposal_text.encode("utf-8"),
            f"pharmanex_transfer_proposal_{sel_row['Medicine'].lower().replace(' ', '_')}.txt",
            "text/plain",
        )
        dl2.download_button(
            "Download All Redistribution Proposals (CSV)",
            redist_custom.to_csv(index=False).encode("utf-8"),
            "pharmanex_redistribution_proposals.csv",
            "text/csv",
        )

    st.warning(
        "Safety & Compliance Rule: All redistribution outputs are simulated proposals. "
        "Confirm physical stock count, cold-chain requirements, batch integrity, and authorized sign-off prior to dispatch."
    )


# ==============================================================================
# MODULE 6: INTELLIGENT PROCUREMENT PLANNING
# ==============================================================================
elif selected_module == "Procurement Planning":
    st.subheader("Intelligent Procurement Planning")
    st.caption(
        "Computes net purchase recommendations incorporating demand variation, supplier lead time, "
        "safety stock, and safe inter-facility redistribution offsets to prevent duplicate ordering."
    )

    safety_buffer_days = st.slider("Target planning horizon buffer (days)", 3, 30, 7)
    proc_custom = calculate_procurement_plan(df, safety_days=safety_buffer_days)

    if not proc_custom.empty:
        pk1, pk2, pk3, pk4 = st.columns(4)
        render_kpi_card(pk1, "Gross Units Needed", f"{int(proc_custom['Gross_Reorder_Qty'].sum()):,}", "Before redistribution")
        render_kpi_card(pk2, "Offset via Redistribution", f"{int(proc_custom['Redistribution_Offset'].sum()):,}", "Avoided duplicate orders", "#0D9488")
        render_kpi_card(pk3, "Net Purchase Units", f"{int(proc_custom['Net_Suggested_Order'].sum()):,}", "Recommended PO total", "#135D96")
        urgent_cnt = int(proc_custom["Urgency"].isin(["Urgent", "High"]).sum())
        render_kpi_card(pk4, "Urgent / High PO Lines", str(urgent_cnt), "Priority procurement", "#DC2626" if urgent_cnt > 0 else "#0D9488")

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        st.dataframe(proc_custom, use_container_width=True, hide_index=True)

        fig_proc = go.Figure()
        pair_lbl = proc_custom["Facility"] + " — " + proc_custom["Medicine"]
        fig_proc.add_trace(go.Bar(x=pair_lbl, y=proc_custom["Gross_Reorder_Qty"], name="Gross Reorder Need", marker_color="#94A3B8"))
        fig_proc.add_trace(go.Bar(x=pair_lbl, y=proc_custom["Net_Suggested_Order"], name="Net Purchase Order (After Transfers)", marker_color="#135D96"))
        fig_proc.update_layout(barmode="group", title="Gross Requirement vs. Net Recommended Order", yaxis_title="Units")
        st.plotly_chart(style_plotly(fig_proc), use_container_width=True)

        st.download_button(
            "Download Procurement Plan CSV",
            proc_custom.to_csv(index=False).encode("utf-8"),
            "pharmanex_procurement_plan.csv",
            "text/csv",
        )


# ==============================================================================
# MODULE 7: EXPIRY RISK INTELLIGENCE
# ==============================================================================
elif selected_module == "Expiry Risk Intelligence":
    st.subheader("Expiry Risk Intelligence")
    st.caption(
        "Batch-level expiry monitoring separating expired stock (blocked from dispensing) from approaching-expiry "
        "batches, quantifying projected wastage before consumption."
    )

    exp_threshold = st.slider("Approaching expiry alert window (days)", 7, 180, 30)
    exp_view = calculate_expiry_intelligence(df, threshold_days=exp_threshold)

    if not exp_view.empty:
        expired_units = int(exp_view.loc[exp_view["Days_To_Expiry"] <= 0, "Stock"].sum())
        at_risk_units = int(exp_view["Quantity_At_Risk"].sum())
        proj_wastage = int(exp_view["Projected_Wastage_Units"].sum())

        ek1, ek2, ek3, ek4 = st.columns(4)
        render_kpi_card(ek1, "Expired Stock Units", f"{expired_units:,}", "Strictly blocked", "#991B1B" if expired_units > 0 else "#0D9488")
        render_kpi_card(ek2, f"Units Expiring <= {exp_threshold}d", f"{at_risk_units:,}", "Requires FEFO action", "#D97706" if at_risk_units > 0 else "#0D9488")
        render_kpi_card(ek3, "Projected Wastage", f"{proj_wastage:,}", "Exceeds consumption before expiry", "#DC2626" if proj_wastage > 0 else "#0D9488")
        render_kpi_card(ek4, "Batches Monitored", str(len(exp_view)), "Batch-level tracking")

        if expired_units > 0:
            st.error(
                f"CRITICAL SAFETY ALERT: {expired_units} expired unit(s) detected. "
                "Expired batches are quarantined from usable stock calculations and must NEVER be dispensed or transferred."
            )

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        st.dataframe(
            exp_view.sort_values("Days_To_Expiry")[
                [
                    "Facility",
                    "Medicine",
                    "Batch_Number",
                    "Stock",
                    "Expiry_Date",
                    "Days_To_Expiry",
                    "Daily_Consumption",
                    "Consumable_Before_Expiry",
                    "Projected_Wastage_Units",
                    "Expiry_Category",
                    "Dispense_Status",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        # Facility-wise Expiry Exposure Chart
        fac_exp = exp_view.groupby(["Facility", "Expiry_Category"], as_index=False)["Stock"].sum()
        fig_e = px.bar(
            fac_exp,
            x="Facility",
            y="Stock",
            color="Expiry_Category",
            title="Facility-Wise Expiry Risk Overview",
            color_discrete_map=EXPIRY_COLORS,
        )
        fig_e.update_layout(yaxis_title="Units")
        st.plotly_chart(style_plotly(fig_e), use_container_width=True)

        # Safe Redistribution for Expiring Stock
        expiring_transfers = (
            redist_all[redist_all["Expiry_Wastage_Prevented"] > 0]
            if not redist_all.empty
            else pd.DataFrame()
        )
        st.markdown("#### Safe Redistribution Suggestions for Expiring Surplus")
        if expiring_transfers.empty:
            st.info("No expiring surplus batches currently match a safe receiving facility.")
        else:
            st.success(
                f"{len(expiring_transfers)} safe transfer corridor(s) can rescue "
                f"{int(expiring_transfers['Expiry_Wastage_Prevented'].sum())} expiring unit(s) before expiry."
            )
            st.dataframe(
                expiring_transfers[
                    [
                        "Medicine",
                        "From_Facility",
                        "To_Facility",
                        "Source_Batch",
                        "Batch_Days_To_Expiry",
                        "Recommended_Units",
                        "Expiry_Wastage_Prevented",
                        "Expected_Impact",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )


# ==============================================================================
# MODULE 8: AI DECISION INTELLIGENCE
# ==============================================================================
elif selected_module == "AI Decision Intelligence":
    st.subheader("Explainable AI Decision Intelligence")
    st.caption(
        "Every explanation below is deterministically synthesized from live inventory, consumption, "
        "lead-time, expiry, and safety-stock calculations — never fabricated text."
    )

    briefs = generate_decision_intelligence(df)
    if not briefs:
        st.success("No shortages or elevated risk conditions are currently active across the facility network.")
    else:
        filter_risk = st.multiselect(
            "Filter by risk severity",
            ["Critical", "High", "Moderate"],
            default=["Critical", "High", "Moderate"],
        )
        filtered_briefs = [b for b in briefs if b["Risk"] in filter_risk]
        if not filtered_briefs:
            st.info("Select at least one risk level to view decision briefs.")
        for b in filtered_briefs:
            st.markdown(
                f"""
                <div class="section-card">
                  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
                    <div style="font-size:1.05rem;font-weight:700;color:#0B2545;">
                      {b['Facility']} &mdash; {b['Medicine']} ({b['Days_Remaining']} days remaining)
                    </div>
                    <div>{risk_badge_html(b['Risk'])}</div>
                  </div>
                  <p style="margin:4px 0;"><strong>Why Shortage May Occur:</strong> {b['Why_Shortage']}</p>
                  <p style="margin:4px 0;"><strong>Affected Facilities ({b['Medicine']}):</strong> {b['Affected_Facilities']}</p>
                  <p style="margin:4px 0;"><strong>Redistribution Feasibility:</strong> {b['Redistribution_Feasibility']}</p>
                  <p style="margin:4px 0;"><strong>Procurement Requirement:</strong> {b['Procurement_Required']}</p>
                  <p style="margin:4px 0;"><strong>Prioritized Action:</strong> {b['Prioritized_Action']}</p>
                  <p style="margin:4px 0;color:#475569;"><strong>Residual Risk:</strong> {b['Residual_Risk']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ==============================================================================
# MODULE 9: WHAT-IF SIMULATION
# ==============================================================================
elif selected_module == "What-If Simulation":
    st.subheader("Interactive What-If Scenario Simulator")
    st.warning("SIMULATED SCENARIO: Adjustments made here test operational resilience without modifying live inventory.")

    if not pred_all.empty:
        s_col1, s_col2 = st.columns(2)
        sel_fac = s_col1.selectbox("Target Healthcare Facility", sorted(pred_all["Facility"].unique().tolist()))
        fac_meds = sorted(pred_all.loc[pred_all["Facility"] == sel_fac, "Medicine"].unique().tolist())
        sel_med = s_col2.selectbox("Medicine", fac_meds)

        base_row = pred_all[(pred_all["Facility"] == sel_fac) & (pred_all["Medicine"] == sel_med)].iloc[0]

        with st.expander("Scenario Parameters", expanded=True):
            p1, p2, p3 = st.columns(3)
            demand_pct = p1.slider("Demand change (%)", -50, 150, 30, step=5)
            stock_override = p2.number_input(
                "Starting usable stock (units)",
                min_value=0,
                value=int(base_row["Usable_Stock"]),
                step=1,
            )
            lead_delay = p3.slider("Supplier delivery delay (extra days)", 0, 21, 5)

            p4, p5, p6 = st.columns(3)
            other_facs = [f for f in sorted(pred_all["Facility"].unique().tolist()) if f != sel_fac]
            donor_choice = p4.selectbox("Simulated donor facility (optional)", ["None"] + other_facs)
            transfer_qty = p5.number_input("Simulated incoming transfer quantity (units)", min_value=0, value=40 if donor_choice != "None" else 0, step=1)
            sim_safety = p6.number_input("Safety stock threshold (units)", min_value=0, value=int(base_row["Safety_Stock"]), step=1)

        # Baseline calculations
        base_stock = int(base_row["Usable_Stock"])
        base_cons = float(base_row["Daily_Consumption"])
        base_lead = int(base_row["Lead_Time_Days"])
        base_days = round(base_stock / base_cons, 1) if base_cons > 0 else np.inf
        base_risk = str(base_row["Risk"])

        # Simulated calculations
        sim_cons = round(base_cons * (1.0 + demand_pct / 100.0), 3)
        effective_transfer = int(transfer_qty) if donor_choice != "None" else 0
        sim_stock = int(stock_override) + effective_transfer
        sim_lead = base_lead + int(lead_delay)
        sim_days = round(sim_stock / sim_cons, 1) if sim_cons > 0 else np.inf

        if sim_cons <= 0:
            sim_risk = "Needs Data"
        elif sim_stock <= 0 or sim_days <= sim_lead:
            sim_risk = "Critical"
        elif sim_stock <= sim_safety or sim_stock <= int(base_row["Reorder_Level"]):
            sim_risk = "High"
        elif sim_days <= sim_lead + 7:
            sim_risk = "Moderate"
        else:
            sim_risk = "Low"

        sim_stockout_date = (
            "Stocked Out"
            if sim_stock <= 0
            else ("No Consumption" if sim_cons <= 0 else (date.today() + timedelta(days=int(np.floor(sim_days)))).isoformat())
        )

        # Donor impact check if donor selected
        donor_note = ""
        if donor_choice != "None" and effective_transfer > 0:
            d_match = pred_all[(pred_all["Facility"] == donor_choice) & (pred_all["Medicine"] == sel_med)]
            if d_match.empty:
                donor_note = f"{donor_choice} does not currently hold {sel_med}."
            else:
                d_r = d_match.iloc[0]
                d_after = int(d_r["Usable_Stock"]) - effective_transfer
                d_days_after = round(d_after / float(d_r["Daily_Consumption"]), 1) if float(d_r["Daily_Consumption"]) > 0 else np.inf
                if d_after < 0:
                    donor_note = f"Infeasible: {donor_choice} only holds {int(d_r['Usable_Stock'])} usable units."
                elif d_after < int(d_r["Safety_Stock"]):
                    donor_note = f"Warning: Transferring {effective_transfer} units drops {donor_choice} to {d_after} units ({d_days_after}d), below its {int(d_r['Safety_Stock'])}-unit safety stock."
                else:
                    donor_note = f"Feasible: {donor_choice} retains {d_after} units ({d_days_after} days coverage), above safety stock ({int(d_r['Safety_Stock'])} units)."

        st.markdown("#### Baseline vs. Simulated Outcome (Simulated Results)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Simulated Stock", f"{sim_stock} units", delta=f"{sim_stock - base_stock:+d} vs baseline")
        m2.metric(
            "Simulated Days Remaining",
            f"{sim_days} d" if np.isfinite(sim_days) else "N/A",
            delta=f"{round(sim_days - base_days, 1):+} d" if np.isfinite(sim_days) and np.isfinite(base_days) else None,
        )
        m3.metric("Simulated Lead Time", f"{sim_lead} days", delta=f"{lead_delay:+d} days delay", delta_color="inverse")
        m4.metric("Risk Classification", f"{sim_risk}", delta=f"Baseline: {base_risk}")

        st.caption(f"Simulated Expected Stockout Date: **{sim_stockout_date}** | Simulated Daily Demand: **{sim_cons:.2f} units/day**")
        if donor_note:
            st.info(f"Donor Impact ({donor_choice}): {donor_note}")

        # Trajectory comparison chart (21 days)
        horizon = np.arange(0, 22)
        traj_df = pd.DataFrame(
            {
                "Day": list(horizon) * 2,
                "Projected_Stock": [max(0.0, round(base_stock - base_cons * d, 1)) for d in horizon]
                + [max(0.0, round(sim_stock - sim_cons * d, 1)) for d in horizon],
                "Scenario": ["Baseline"] * len(horizon) + ["Simulated Scenario"] * len(horizon),
            }
        )
        fig_sim = px.line(
            traj_df,
            x="Day",
            y="Projected_Stock",
            color="Scenario",
            markers=True,
            title=f"21-Day Inventory Trajectory: {sel_fac} — {sel_med} (Simulated)",
            color_discrete_map={"Baseline": "#64748B", "Simulated Scenario": "#0D9488"},
        )
        fig_sim.add_hline(y=sim_safety, line_dash="dot", line_color="#DC2626", annotation_text="Safety Stock")
        st.plotly_chart(style_plotly(fig_sim, height=360), use_container_width=True)


# ==============================================================================
# MODULE 10: REPORTS & ANALYTICS
# ==============================================================================
elif selected_module == "Reports & Analytics":
    st.subheader("Reports & Analytics Center")
    st.caption("Preview and download structured CSV and PDF intelligence reports generated from live application data.")

    if not df.empty:
        fac_comp_report = calculate_facility_comparison(df)
        pred_report = pred_all.copy()
        pred_report["Days_Remaining"] = pred_report["Days_Remaining"].replace(np.inf, np.nan).round(1)

        report_catalog = {
            "Inventory Report": {
                "df": df,
                "filename": "pharmanex_inventory_report",
                "desc": "Complete batch-level inventory records including expiry dates, safety stock, and record provenance.",
            },
            "Stockout Prediction Report": {
                "df": pred_report[
                    [
                        "Facility",
                        "Medicine",
                        "Usable_Stock",
                        "Daily_Consumption",
                        "Days_Remaining",
                        "Lead_Time_Days",
                        "Expected_Stockout_Date",
                        "Risk",
                        "Recommended_Action",
                    ]
                ],
                "filename": "pharmanex_stockout_prediction_report",
                "desc": "Forecasted days remaining, expected stockout dates, and four-tier risk classifications.",
            },
            "Redistribution Report": {
                "df": redist_all,
                "filename": "pharmanex_redistribution_report",
                "desc": "Simulated safety-stock-protected inter-facility transfer recommendations pending authorization.",
            },
            "Procurement Report": {
                "df": proc_all,
                "filename": "pharmanex_procurement_report",
                "desc": "Net purchase recommendations incorporating demand variation, lead time, and redistribution offsets.",
            },
            "Expiry Risk Report": {
                "df": exp_all[
                    [
                        "Facility",
                        "Medicine",
                        "Batch_Number",
                        "Stock",
                        "Expiry_Date",
                        "Days_To_Expiry",
                        "Consumable_Before_Expiry",
                        "Projected_Wastage_Units",
                        "Expiry_Category",
                        "Dispense_Status",
                    ]
                ],
                "filename": "pharmanex_expiry_risk_report",
                "desc": "Batch-level expiry tracking, blocked expired stock, and projected wastage analysis.",
            },
            "Facility Comparison Report": {
                "df": fac_comp_report,
                "filename": "pharmanex_facility_comparison_report",
                "desc": "Cross-facility inventory posture, alert counts, surplus counts, and inbound/outbound transfer totals.",
            },
        }

        chosen_report = st.selectbox("Select report to preview and export", list(report_catalog.keys()))
        meta = report_catalog[chosen_report]
        rep_df = meta["df"]
        st.caption(meta["desc"])

        if rep_df.empty:
            st.info(f"No rows currently available for '{chosen_report}'.")
        else:
            st.dataframe(rep_df, use_container_width=True, hide_index=True)

            d_csv, d_pdf = st.columns(2)
            d_csv.download_button(
                f"Download {chosen_report} (CSV)",
                rep_df.to_csv(index=False).encode("utf-8"),
                f"{meta['filename']}.csv",
                "text/csv",
                use_container_width=True,
            )

            pdf_bytes = generate_pdf_report(
                chosen_report,
                meta["desc"],
                rep_df,
                notes=[
                    f"Data Source: {st.session_state.data_source}. Simulated demonstration records are not verified clinical hospital data.",
                    "Governance: Redistribution and procurement outputs are decision-support recommendations requiring authorized sign-off.",
                ],
            )
            d_pdf.download_button(
                f"Download {chosen_report} (PDF)",
                pdf_bytes,
                f"{meta['filename']}.pdf",
                "application/pdf",
                use_container_width=True,
            )


# ==============================================================================
# FOOTER
# ==============================================================================
st.divider()
st.caption(
    "PharmaNex AI | Intelligent Healthcare Supply Chain & Medicine Redistribution Platform | "
    "Prototype decision-support system: verify stock, expiry, and clinical requirements with authorized personnel. "
    "CSV storage on hosted containers is ephemeral and not intended for multi-user real-time synchronization."
)
