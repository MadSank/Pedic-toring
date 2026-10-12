# Beyond the Stable Flag: Forecasting Tor Relay Departures to Protect Long-Lived Circuits

This repository provides the full, reproducible research implementation of the Computer Networks (CN) case study based on the research paper:
**"Beyond the Stable Flag: Forecasting Tor Relay Departures to Protect Long-Lived Circuits."**

---

## 1. Research Overview

Long-lived circuits in anonymity networks like Tor (e.g., onion services, SSH/VPN proxies, long-distance file transfers) suffer high disruption rates due to unanticipated relay churn. The standard Tor path selection relies on the heuristic `Stable` flag, which merely checks whether relay mean-time-to-failure (MTTF) or uptime exceeds median thresholds, ignoring dynamic degradation patterns.

This project investigates two core research questions:
- **RQ1 (Relay Departure Forecasting):** Can machine learning models (Logistic Regression, HistGradientBoosting) trained on historical presence and bandwidth dynamics accurately forecast relay departures over $H \in \{6, 24\}$ hour horizons, outperforming heuristic baselines?
- **RQ2 (Reliability vs. Anonymity Trade-off):** When clients construct 3-hop circuits using risk-weighted relay selection $\pi_i \propto b_i(1 - \hat{p}_i)^\alpha$, how much does circuit failure probability decrease, and how does this affect path diversity measured by Shannon entropy $H$ and effective candidate relay counts $2^H$?

---

## 2. Architecture & Directory Structure

```
d:\CN-caseStudy\
├── config/                     # Configuration files and YAML definitions
│   └── default.yaml            # Default hyperparameters, horizons, seeds, and paths
├── data/
│   ├── raw/                    # Raw CollecTor consensus archives (July-Aug 2026 .tar.xz)
│   ├── processed/              # Real parsed consensus timeline Parquet cache
│   └── synthetic/              # Synthetic demonstration timeline Parquet & provenance metadata
├── dashboard/                  # 7-page interactive Streamlit dashboard
│   ├── app.py                  # Entry point with executive summary & KPI metrics
│   ├── components/             # Reusable UI components (sidebar, Plotly charts, tables)
│   └── pages/                  # 7 specialized research inspection pages
├── results/
│   ├── models/                 # Serialized model pipelines (.joblib)
│   ├── tables/                 # Metrics summaries, deciles, simulation tables (.csv, .json)
│   └── export/                 # Publication-ready LaTeX tables (.tex) & 300-DPI figures (.png)
├── scripts/
│   ├── download_data.py        # CollecTor downloader & archive parser CLI
│   ├── run_experiments.py      # Unified end-to-end experiment runner
│   ├── export_results.py       # LaTeX table and figure export utility
│   └── train_models.py         # Model training script
├── src/
│   ├── data/                   # CollecTor downloader, parser, validator, and synthetic generator
│   ├── features/               # Temporal session tracking, rolling bandwidth, flags, label generation
│   ├── models/                 # LR, HistGradientBoosting, baselines, temporal splitter, evaluator
│   ├── simulation/             # Selection policies, Shannon entropy, Monte Carlo circuit simulator
│   └── utils/                  # Math utilities, constants, and provenance tracking
├── tests/                      # Deterministic unit and integration test suite (71 tests)
├── pytest.ini                  # Pytest configuration
├── requirements.txt            # Python dependencies
├── run.ps1                     # PowerShell one-click launcher
└── setup_env.ps1               # Environment bootstrap script
```

---

## 3. Mathematical & Methodological Specifications

### A. Departure Target Definition
For a snapshot at time $t$ and horizon $H \in \{6, 24\}$:
$$y_i^{(H)}(t) = \begin{cases} 
1 & \text{if relay } i \text{ is absent from } \ge 1 \text{ published consensus in } (t, t+H] \\
0 & \text{if relay } i \text{ is present in all published consensuses in } (t, t+H] \\
\text{NaN (censored)} & \text{if observation horizon extends past dataset end}
\end{cases}$$

### B. Missing Consensus Protocol
Tor consensus publication failed at `2026-07-16 19:00:00 UTC` (1,487 actual consensuses out of 1,488 hourly slots). Per research specifications:
- A missing consensus hour is **omitted from the absence check** and does not constitute a relay departure.
- Availability denominators are dynamically adjusted to count only actual published consensus documents.

### C. Temporal Leakage Prevention
To ensure strict chronological separation without future lookahead:
- $\max(t_{\text{train}} + H) < \min(t_{\text{test}})$, enforcing an explicit $H$-hour temporal gap.
- All imputation, standard scaling, and probability calibrations are fitted **strictly on $X_{\text{train}}$**.
- Risk deciles are binned purely on test set predicted scores, ensuring evaluation rank is independent of observed ground truth.

### D. Circuit Failure Probability
For a standard 3-hop circuit (Guard, Middle, Exit):
- **Identical position failure rate $f$:**
  $$P_{\text{fail}} = 1 - (1 - f)^3$$
- **Position-specific selection distributions $\pi^{(k)}$:**
  $$P_{\text{fail}} = 1 - \prod_{k=1}^3 \left( \sum_{i} \pi_i^{(k)} (1 - y_i) \right)$$

### E. Relay Selection Policies
1. `bandwidth`: $\pi_i \propto b_i$ (Tor standard baseline)
2. `stable_only`: $\pi_i \propto b_i \cdot \mathbf{1}_{\{\text{relay is Stable}\}}$
3. `uptime_7d`: $\pi_i \propto b_i \cdot \text{uptime\_7d}_i$
4. `risk_weighted`: $\pi_i \propto b_i (1 - \hat{p}_i)^\alpha$ for tuning parameter $\alpha \ge 0$
5. `risk_stable`: $\pi_i \propto b_i \cdot \mathbf{1}_{\{\text{relay is Stable}\}} \cdot (1 - \hat{p}_i)^\alpha$

### F. Anonymity & Diversity Metrics
- **Shannon Entropy (bits):** $H(\pi) = -\sum_{i} \pi_i \log_2(\pi_i)$
- **Effective Candidates:** $N_{\text{eff}} = 2^{H(\pi)}$
- **Entropy Loss:** $\Delta H = H_{\text{baseline}} - H_{\text{policy}}$

---

## 4. Setup & Installation

### Prerequisites
- Windows 10/11 with PowerShell 5.1+ or PowerShell Core.
- Python 3.10+ (tested on Python 3.13.14).

### Automated Setup
```powershell
.\setup_env.ps1
```

Or manually:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install pytest-cov
```

---

## 5. Execution Commands

### 1. Run Complete Test Suite & Coverage
```powershell
.\.venv\Scripts\python -m pytest -v --cov=src --cov-report=term-missing
```
*Current test suite: **71 passed in ~17s, 85% overall code coverage**.*

### 2. Run Experiments (Synthetic Demonstration Mode)
```powershell
.\.venv\Scripts\python scripts/run_experiments.py --synthetic --overwrite
```
This runs the full 2-stage experiment pipeline:
- Stage 1: Feature matrix building, chronological split, training LR, HGB, and 3 baselines for $H=6\text{h}$ and $H=24\text{h}$, evaluating PR-AUC, ROC-AUC, Brier score, and deciles.
- Stage 2: Multi-snapshot circuit reliability simulation across all 5 selection policies and $\alpha \in \{0, 1, 2, 4, 8, 16, 32\}$.
- Manifest generation: Saves execution parameters, environment, and file hashes to `results/tables/run_manifest.json`.

To run only specific horizons:
```powershell
.\.venv\Scripts\python scripts/run_experiments.py --synthetic --horizons 6 --overwrite
```

### 3. Export Publication Artifacts (LaTeX & Figures)
```powershell
.\.venv\Scripts\python scripts/export_results.py
```
Generates:
- `results/export/table_rq1_metrics_6h.tex` & `table_rq1_metrics_24h.tex`
- `results/export/table_rq2_simulation_6h.tex` & `table_rq2_simulation_24h.tex`
- `results/export/figure_tradeoff_6h.png` & `figure_tradeoff_24h.png` (300 DPI)

### 4. Launch Interactive Dashboard
```powershell
.\run.ps1
```
Or directly:
```powershell
.\.venv\Scripts\python -m streamlit run dashboard/app.py
```
Access the dashboard at `http://localhost:8501`.

---

## 6. Real-Archive Processing Boundary

The raw Tor CollecTor archives for July and August 2026 have been downloaded and validated:
- `data/raw/consensuses-2026-07.tar.xz` (~29 MB compressed)
- `data/raw/consensuses-2026-08.tar.xz` (~29 MB compressed)
- Contains **1,487 consensus documents** with known missing hour `2026-07-16 19:00:00 UTC`.

### Resource & Runtime Requirements for Real Extraction:
- **Disk Space:** ~3.2 GB uncompressed text documents.
- **Relay Records:** ~10.4 million individual relay-hour rows.
- **Estimated Runtime:** 45–75 minutes on standard single-threaded CPU.
- **Memory Requirements:** 8–16 GB RAM during 168-hour rolling feature construction.

### Command to Execute Real-Archive Processing:
```powershell
.\.venv\Scripts\python scripts/download_data.py --parse
```
Once parsed to `data/processed/relay_timeline.parquet`, run the experiment runner on real data:
```powershell
.\.venv\Scripts\python scripts/run_experiments.py --dataset data/processed/relay_timeline.parquet --overwrite
```

> **Research Integrity Warning:** Synthetic demonstration results illustrate architectural correctness, algorithms, and Pareto frontiers, but MUST NOT be cited or presented as empirical Tor measurements.

---

## 7. Troubleshooting

- **PowerShell ExecutionPolicy:** If script execution is restricted, run:
  ```powershell
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
  ```
- **Port Conflict in Streamlit:** If port 8501 is in use:
  ```powershell
  .\.venv\Scripts\python -m streamlit run dashboard/app.py --server.port 8502
  ```
- **Missing Results Warning in Dashboard:** If the dashboard displays "No results found", execute `python scripts/run_experiments.py --synthetic --overwrite` to generate initial artifacts.
