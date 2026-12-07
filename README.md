# PharmaNex AI

**Intelligent Healthcare Supply Chain and Medicine Redistribution Platform**

*Predict Shortages. Connect Facilities. Save Essential Resources.*

PharmaNex AI is a multi-facility healthcare supply-chain intelligence platform built with Streamlit, Pandas, NumPy, Plotly, and FPDF2. Instead of managing each facility in isolation, PharmaNex AI creates unified visibility across healthcare facilities to forecast medicine stockout risks, monitor batch-level expiry exposure, recommend safety-stock-protected inter-facility redistribution, optimize net procurement, and provide explainable decision intelligence.

---

## Core Modules

1. **Executive Dashboard** — Live network KPIs, inventory health score, stock distribution, facility comparison, shortage risk breakdown, consumption depletion trends, and expiry risk distribution.
2. **Smart Inventory Management** — Search and filter records, add new medicine batches, receive or issue stock with validation, edit details, delete records with confirmation, and import/export CSVs.
3. **AI Stockout Prediction** — Deterministic and demand-variation-adjusted days-remaining forecasting, expected stockout dates, and four-tier risk classification (`Critical`, `High`, `Moderate`, `Low`).
4. **Healthcare Facility Network** — Multi-facility availability matrix, shortage vs. surplus identification, facility comparison charts, and an interactive visual facility network graph.
5. **Intelligent Medicine Redistribution** — Identifies donor facilities with safe transferable surplus, protects donor safety stock, checks batch expiry and delivery feasibility, quantifies expected impact, and generates simulated transfer proposals pending authorized personnel approval.
6. **Intelligent Procurement Planning** — Calculates gross replenishment requirements and net purchase quantities after factoring in feasible redistribution to prevent duplicate or excessive orders.
7. **Expiry Risk Intelligence** — Batch-level expiry tracking distinguishing expired stock (blocked from dispensing/transfer) from approaching-expiry stock, projected expiry wastage, and FEFO redistribution suggestions.
8. **AI Decision Intelligence** — Transparent, calculation-backed narratives explaining why shortages occur, affected facilities, donor feasibility, procurement needs, priority actions, and residual risks.
9. **What-If Simulation** — Interactive scenario modeling for demand surges, stock changes, supplier lead-time delays, transfer quantities, and safety stock adjustments.
10. **Reports & Analytics** — Preview and download CSV and PDF reports for Inventory, Stockout Prediction, Redistribution, Procurement, Expiry Risk, and Facility Comparison.

---

## Built-In Demonstration Scenario (Simulated Data)

The included `inventory.csv` contains **simulated demonstration data** across three facilities (`Facility A`, `Facility B`, `Facility C`) and three medicines (`Medicine X`, `Medicine Y`, `Medicine Z`):

- **Medicine X**: `Facility A` holds `5` units (`~4.0` days remaining vs. `7`-day supplier lead time — **Critical**), while `Facility B` holds `100` units expiring in `30` days (`40` units at risk of expiring before consumption). PharmaNex AI identifies `Facility B` as a safe donor, protects its safety stock, and recommends redistribution to eliminate `Facility A`'s immediate shortage risk while reducing expiry wastage.
- **Medicine Y**: `Facility B` faces a critical shortage (`10` units), while `Facility A` holds surplus expiring stock (`80` units, `28` days to expiry).
- **Medicine Z**: `Facility B` faces combined critical stockout and expiry risk (`15` units, `14` days to expiry), while `Facility C` holds surplus expiring stock (`120` units, `40` days to expiry).

> **Important Disclaimer:** All included records are **simulated demonstration data**. Do not upload patient-identifiable data or rely on this application for unverified clinical or purchasing decisions. Transfer proposals are simulated recommendations requiring review and approval by authorized personnel.

---

## Run Locally

1. Install **Python 3.10 or newer** from [python.org](https://www.python.org/downloads/) (on Windows, check **Add Python to PATH**).
2. Open a terminal inside the project folder.
3. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
4. Launch the Streamlit application:
   ```bash
   python -m streamlit run app.py
   ```
5. Open the local URL shown in the terminal (typically `http://localhost:8501`).

---

## Deploy on Streamlit Community Cloud

1. Upload `app.py`, `requirements.txt`, `README.md`, and `inventory.csv` to a GitHub repository.
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with GitHub and select **Create app**.
3. Choose your repository, branch (`main`), and main file path (`app.py`).
4. Click **Deploy** to generate a public HTTPS URL.

---

## Data Schema & Persistence Notes

Required columns for CSV import (legacy 8-column MediStock CSVs are also automatically supported with safe defaults):

`Facility, Medicine, Batch_Number, Stock, Daily_Consumption, Demand_Variation_Pct, Days_To_Expiry, Reorder_Level, Safety_Stock, Lead_Time_Days, Distance_KM, Record_Type`

**CSV Persistence Limitation:** This application stores edits in session state and writes to local CSV storage where filesystem permissions allow. On hosted platforms such as Streamlit Community Cloud, local filesystem writes are ephemeral and reset when the container restarts or redeploys, and CSV files do not support multi-user real-time synchronization. For multi-user production operations, connect a managed database such as Supabase or PostgreSQL with authentication, role-based access control, and audit logging.
