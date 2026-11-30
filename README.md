# UPI Card Fraud Risk Desk

**Author:** Vedant Konde

> A production-style Indian digital-payments risk desk: SQL telemetry, applied
> tabular ML, SHAP explainability, PSI drift monitoring, and a live-formula
> unit-economics simulator — all wired end-to-end on deterministic synthetic
> data and verified by a passing pytest suite.

## 1. Executive Business Problem

Every approved fraudulent UPI/card transaction leaks margin; every blocked
legitimate transaction burns conversion. At a **₹15 Cr/day** platform, a 100 bps
fraud-loss gap is **₹15 L/day (~₹4.5 Cr/month)** of gross loss, while a 0.5%
false-positive friction gap on 1.85% take-rate / 60% GM-on-take is a similar
margin hit. This desk measures both sides and picks the strategy that maximizes
**net risk-adjusted contribution** under DPDP-2023 / RBI guidance.

## 2. Key Verified Outcomes

All figures below are pulled from runtime pipeline outputs
(`outputs/ml_metrics.json`, `outputs/sql/01_baseline_kris.csv`).

**Baseline KRI (full 100k population):**

| Metric | Value |
|---|---|
| Total txns | 100,000 |
| Total GMV | ₹23.35 Cr |
| Gross fraud GMV | ₹1.05 Cr |
| Gross fraud bps | 451.4 |
| Chargeback bps | 364.65 |
| Net write-off bps | 235.28 |

**Model quality (out-of-time test, days 22-30):**

| Model | PR-AUC | ROC-AUC | KS | Recall@1.5% FPR |
|---|---|---|---|---|
| Logistic Regression | 0.7432 | 0.9919 | 0.9255 | 0.8330 |
| LightGBM (primary) | 0.9532 | 0.9988 | 0.9710 | 0.9794 |

**Strategy comparison (test days 22-30, 533 fraud txns / 29,361 legit):**

| Strategy | Precision | Recall | FPR | Prevented fraud GMV | Blocked legit GMV |
|---|---|---|---|---|---|
| Baseline (no rules) | 0.0% | 0.0% | 0.0% | ₹0 | ₹0 |
| Rules-Only Hard-Block | 56.68% | 79.55% | 1.10% | ₹23,29,703 | ₹65,43,664 |
| ML Hard-Block (p≥0.60) | 89.56% | 88.56% | 0.19% | ₹26,78,189 | ₹41,4,484 |
| **Hybrid Tiered Step-Up** | 58.49% | **96.25%** | 1.24% | **₹30,00,862** | ₹66,27,658 (+₹80,326 stepped-up) |

## 3. System & Decision Architecture

```
 generate_transactions.py        [SQL telemetry]               [Applied ML]
 (seed=42, 100k rows)   -->   run_sql_suite.py (DuckDB, 12 q) --> train_hybrid_risk_model.py
   data/transactions_100k.csv     outputs/sql/*.csv               out-of-time: d1-21 train, d22-30 test
                                                        |
                                                        +--> causal features (zero future leakage)
                                                        +--> LogisticReg + LightGBM
                                                        +--> SHAP top-3 reasons + global chart
                                                        +--> PSI week1 vs week4 drift
                                                        |
                                                        v
                                            outputs/ml_metrics.json, scored_test_txns.csv,
                                            shap_top3_reasons.csv, shap_summary.png, psi_drift_report.csv
   [Unit economics]                       [Decision layer]
 build_excel_simulator.py  -->  deliverables/Fraud_vs_Conversion_Unit_Economics.xlsx
   (live SUMPRODUCT / cell-ref formulas; Assumptions -> Strategy -> Sensitivity)
 build_deck_pdf.py          -->  deliverables/Executive_Strategy_Deck.pdf (5 slides from the above)
 export_powerbi_views.py    -->  data/pbi_*.csv  -->  Power BI (docs/POWERBI_BUILD_GUIDE.md)
 hash_chain.py              -->  outputs/hash_chain.json (tamper-evident artifact chain)
```

## 4. Business & Regulatory Context

- **UPI dominance:** ~65% of volume rides UPI (RBI 2025 share). UPI mule
  velocity (device-level burst) is the highest-volume typology; card-testing
  and bust-out ride CC/UPI rails.
- **DPDP 2023 / RBI:** device + IP features are processed for legitimate
  interest in fraud prevention; no PII is stored in the risk features — only
  hashed device/IP keys. This dataset is synthetic; in production `device_id`
  and `ip_subnet` would be tokenized.
- **Unit economics:** 1.85% take-rate on 60% GM, 12% step-up OTP drop-off,
  ₹450/dispute ops cost, 28% chargeback recovery (RBI dispute-portal win rate).

## 5. Repository Structure & Reproducible Quickstart

```
upi-card-fraud-risk-desk/
├── requirements.txt
├── conftest.py
├── src/
│   ├── generate_transactions.py      # deterministic 100k-row generator (seed=42)
│   ├── run_sql_suite.py             # DuckDB runner, writes outputs/sql/*.csv
│   ├── features.py                  # causal, point-in-time features + rules
│   ├── train_hybrid_risk_model.py   # LR + LGBM + SHAP + PSI + strategies
│   ├── build_excel_simulator.py     # live-formula xlsx
│   ├── export_powerbi_views.py      # pbi_daily_kris / mcc_risk / typology
│   ├── build_deck_pdf.py            # 5-slide executive deck
│   └── hash_chain.py                # tamper-evident artifact chain
├── sql/01_*.sql .. sql/12_*.sql
├── data/                            # generated + pbi exports
├── outputs/                         # sql/, ml_metrics.json, shap/, psi/
├── deliverables/                    # xlsx + pdf
├── docs/INTERVIEW_DEFENSE.md, POWERBI_BUILD_GUIDE.md
├── exercises/                       # 3 broken files for manual diagnosis
└── tests/test_pipeline.py           # 14 assertions, pytest -v
```

```powershell
pip install -r requirements.txt
python src/generate_transactions.py      # -> data/transactions_100k.csv
python src/run_sql_suite.py             # -> outputs/sql/*.csv (12 queries)
python src/train_hybrid_risk_model.py   # -> outputs/ml_metrics.json + shap + psi
python src/build_excel_simulator.py     # -> deliverables/Fraud_vs_Conversion_Unit_Economics.xlsx
python src/export_powerbi_views.py      # -> data/pbi_*.csv
python src/build_deck_pdf.py           # -> deliverables/Executive_Strategy_Deck.pdf
python src/hash_chain.py               # -> outputs/hash_chain.json
python -m pytest tests/test_pipeline.py -v   # 14 passed
```

## 6. Visual & Output Previews

**Fraud by rail × MCC (from `outputs/sql/02_rail_and_mcc_breakdown.csv`):**

| Rail | MCC | Txns | Fraud bps |
|---|---|---|---|
| CC | Electronics | 1,385 | 1,522.21 |
| CC | Travel | 1,537 | 817.50 |
| CC | Digital_Goods | 963 | 303.93 |
| CC | Gaming_RMG | 1,990 | 216.76 |
| CC | E-Commerce | 5,042 | 27.39 |

Bust-out and card-testing big-attempts concentrate in CC Electronics/Travel
(high bps, small txns); mule + collusion ride UPI Gaming/Digital_Goods.

**SHAP top-3 reason sample (from `outputs/shap_top3_reasons.csv`):**
`VEL_USERS_15MIN=4; ACCT_AGE=38; AMT=14600` — 4 distinct users on the device
in 15 min, a 38-day-old account, ₹14,600 ticket: classic mule burst.

**PSI drift (from `outputs/psi_drift_report.csv`):** week1 vs week4, all
features + `p_score_lgbm` read **stable** (PSI < 0.002) — a clean
monitoring baseline; a real drift event would flag **drift-watch** (0.1-0.25)
or **material-drift** (>0.25).

**Power BI:** see `docs/POWERBI_BUILD_GUIDE.md` for the star schema, DAX
measures, and 4-page layout. The three `data/pbi_*.csv` files are the import
sources.

## 7. Known Limitations & Production Roadmap

**Limitations (honest):**
- Synthetic data: feature separation is cleaner than real UPI telemetry, so
  model AUC is optimistic (LightGBM PR-AUC 0.95). Real-world would be ~0.7-0.85.
- `rule_collusion` uses the row's own `is_chargeback` flag, which in a live
  system would have to be the *prior open* chargeback (causal proxy noted in
  code; a production pipeline would key on merchant CB history instead).
- The unit-economics model scales test-period GMV to a monthly figure; it
  assumes the test-period fraud/CB rates hold at scale.

**Production roadmap:**
- Replace `is_chargeback` signal with a point-in-time merchant CB history
  table (7/30-day windows), matching `sql/08`.
- Add real-time Kafka velocity streams; the 15-min window features already
  mirror that shape.
- Champion-challenger: ship LightGBM as champion, hold a re-trained model on a
  monthly cadence; auto-revert if PSI > 0.25 or canary FPR > 2.0% (see deck
  Slide 5 guardrails).
- DPDP-2023: tokenize `device_id` / `ip_subnet`, add consent signals, and log
  every SHAP reason to an audit trail for regulator explainability.
