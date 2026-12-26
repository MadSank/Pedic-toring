# Beyond the Stable Flag: Forecasting Tor Relay Departures to Protect Long-Lived Circuits

Tor builds circuits through volunteer relays. When a relay on a long-lived circuit leaves, the circuit breaks.
This project asks whether past behaviour can tell which relays are about to leave, and whether choosing relays that
way makes circuits last longer without making users easier to identify.

It runs on every hourly list of relays that Tor published in July and August 2026: **14,859,352 relay-hours,
13,429 relays, 1,487 lists**.

## Results on the real network

Trained on 1 July to 7 August, tested on the rest of August.

**Yes, departures can be predicted, better than any simple rule here.** PR-AUC (higher is better; guessing scores
0.024 for 6 hours and 0.071 for 24), with 95% ranges from resampling whole test days:

| Method | 6 hours ahead | 24 hours ahead |
|---|---|---|
| Logistic regression | **0.308** (0.274 to 0.330) | **0.286** (0.265 to 0.307) |
| Gradient boosting | 0.290 (0.264 to 0.312) | 0.281 (0.262 to 0.301) |
| Rule: time since the relay came up | 0.199 (0.177 to 0.223) | 0.214 (0.198 to 0.234) |
| Rule: uptime over 7 days | 0.089 (0.080 to 0.098) | 0.151 (0.138 to 0.168) |
| Rule: Tor's `Stable` flag | 0.059 (0.053 to 0.068) | 0.112 (0.105 to 0.122) |

**Using the prediction to choose relays helps only when very little anonymity may be given up.** Share of three-relay circuits that break,
and the anonymity given up, against choosing by bandwidth alone:

| How relays are chosen | Break within 6 h | Break within 24 h | Anonymity lost (bits) |
|---|---|---|---|
| Bandwidth only | 5.16% | 15.98% | 0 |
| Bandwidth, weighted by predicted risk (best setting) | 3.91% | 14.11% | 0.07 (6 h), 0.08 (24 h) |
| Bandwidth, `Stable` relays only | 3.77% | 13.78% | 0.13 |
| Bandwidth x (7-day uptime)^32, no model | **3.76%** | **13.75%** | **0.07** |

- **Giving up less than about 0.05 bits:** risk weighting is the best choice. At 0.02 to 0.03 bits it breaks 4.0% of
  circuits within 6 hours, against 4.4% for the uptime rule.
- **Giving up more:** the uptime rule with no model wins. It breaks as few circuits as the `Stable` flag (the
  difference is within the noise) for about half the anonymity. Risk weighting stops improving at about 3.9%.

The power 32 was chosen on the training period. Risk weighting had its best setting picked on the test period, which
favours it, and it still came behind both rules in the table (the 95% ranges of the gaps exclude zero).

![Failures against anonymity lost, 6 hours](results/export/figure_tradeoff_6h.png)

### This does not match the paper

The paper reports a PR-AUC of 0.380 (6 h) and 0.327 (24 h) for gradient boosting, and risk weighting clearly ahead of
the `Stable` flag (2.51% against 3.36% of circuits breaking within 6 hours). The data here has exactly the paper's
number of relays and lists, but this code does not give those results. Even choosing by bandwidth alone, which
involves no model, breaks 5.16% of circuits here and 3.86% in the paper. Trying other test periods did not explain
the gap, so the two must differ in a step that this repository does not record. **Treat the numbers above as this
code's results, and the paper's as not reproduced.**

### Checks

- The faster reader gives the same relays, bandwidths and flags as the `stem` library on the two real lists that were
  compared, and the same inputs and labels as the original code on a sample of 255 real relays.
- Two inputs count from 1 July, when the data begins, so they might have misled the models. Tested inside the training
  period, dropping them made both models worse, so they stay (`scripts/check_window_age.py`).

### Limits

- Two months, 25 test days. Tor users keep the same first relay for months; the simulation picks a new one every hour.
- Any relay can take any place in the circuit. Real clients need an exit relay last and avoid related relays.
- "Leaves" means missing from at least one hourly list, so a one-hour absence counts.
- Anonymity is measured only as the spread of relay choice (entropy).

---

## 2. Architecture & Directory Structure

```
Pedic-toring/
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
│   ├── export/                 # LaTeX tables (.tex) & 300-DPI figures (.png)
│   └── synthetic/              # The same outputs on made-up data (not findings)
├── scripts/
│   ├── download_data.py        # CollecTor downloader & archive parser CLI
│   ├── run_real_data.py        # The whole study on the real archives, in little memory
│   ├── check_uptime_rule.py    # The no-model rule against the Stable flag and the risk model
│   ├── check_window_age.py     # Whether two inputs mislead the models
│   ├── run_experiments.py      # The same study on synthetic data
│   ├── export_results.py       # LaTeX table and figure export utility
│   └── train_models.py         # Model training script
├── src/
│   ├── data/                   # CollecTor downloader, parser, validator, and synthetic generator
│   ├── features/               # Temporal session tracking, rolling bandwidth, flags, label generation
│   ├── models/                 # LR, HistGradientBoosting, baselines, temporal splitter, evaluator
│   ├── simulation/             # Selection policies, Shannon entropy, Monte Carlo circuit simulator
│   └── utils/                  # Math utilities, constants, and provenance tracking
├── tests/                      # Deterministic unit and integration test suite (74 tests)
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
*74 tests.*

### 2. Run the study on the real archives
```powershell
.\.venv\Scripts\python scripts/download_data.py
.\.venv\Scripts\python scripts/run_real_data.py --overwrite
.\.venv\Scripts\python scripts/check_uptime_rule.py
.\.venv\Scripts\python scripts/check_window_age.py
```
The first command downloads two archives (about 55 MB) from the Tor Project's public CollecTor service. The second
reads them without unpacking and takes about 11 minutes on six threads. The numbers above are in
`results/tables/run_manifest.json` and `results/tables/uptime_rule_check.json`.

To try the code without a download, on made-up relays:
```powershell
.\.venv\Scripts\python scripts/run_experiments.py --synthetic --overwrite --results-dir results/synthetic
```
Synthetic results only show that the code works. They say nothing about Tor.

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

## 6. Troubleshooting

- **PowerShell ExecutionPolicy:** If script execution is restricted, run:
  ```powershell
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
  ```
- **Port Conflict in Streamlit:** If port 8501 is in use:
  ```powershell
  .\.venv\Scripts\python -m streamlit run dashboard/app.py --server.port 8502
  ```
- **Missing Results Warning in Dashboard:** If the dashboard displays "No results found", run one of the studies in section 5 first.
