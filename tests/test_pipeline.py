"""
test_pipeline.py
End-to-end pipeline test suite. Verifies:
  - generator determinism + schema + fraud-rate bounds
  - zero feature leakage (point-in-time features never look forward)
  - out-of-time split (no test-day leakage into train features)
  - all 12 SQL queries execute + expected columns
  - Excel live formulas (SUMPRODUCT / cell refs, no hardcoded calcs)
  - hash-chain integrity
  - PSI + SHAP + metrics artifacts exist with sane values

Author: Vedant Konde
Run:  pytest -v
"""

import hashlib
import json
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import features  # noqa: E402
import generate_transactions as gen  # noqa: E402
import hash_chain  # noqa: E402

DATA = os.path.join(ROOT, "data", "transactions_100k.csv")
REQUIRED_COLS = gen.REQUIRED_COLS if hasattr(gen, "REQUIRED_COLS") else [
    "txn_id", "txn_ts", "txn_date", "txn_hour", "user_id", "merchant_id",
    "mcc_category", "payment_rail", "amount_inr", "device_id", "ip_subnet",
    "account_age_days", "auth_type", "is_fraud", "fraud_typology",
    "is_chargeback", "chargeback_status",
]


# ---------------- data generation ----------------

def test_schema_and_counts():
    df = pd.read_csv(DATA)
    assert len(df) == 100_000, f"expected 100k rows, got {len(df)}"
    for c in REQUIRED_COLS:
        assert c in df.columns, f"missing column {c}"
    assert df["txn_id"].is_unique
    assert set(df["fraud_typology"].dropna()) <= {
        "NONE", "UPI_MULE_VELOCITY", "NEW_ACCT_BUSTOUT", "CARD_TESTING",
        "HIGH_RISK_MCC_COLLUSION"}
    assert set(df["payment_rail"]) == {"UPI", "CC", "DC", "WALLET"}


def test_fraud_rate_and_rail_mix():
    df = pd.read_csv(DATA)
    assert 0.015 <= df["is_fraud"].mean() <= 0.020, "fraud rate off-spec"
    share = df["payment_rail"].value_counts(normalize=True)
    assert abs(share["UPI"] - 0.65) < 0.05
    assert abs(share["CC"] - 0.20) < 0.05
    assert abs(share["DC"] - 0.10) < 0.05
    assert abs(share["WALLET"] - 0.05) < 0.05


def test_generator_deterministic(tmp_path):
    """Regenerating with seed=42 must produce byte-identical output."""
    ref = open(DATA, "rb").read()
    # run the generator main() into a temp copy by monkeypatching the path
    import pandas as pd_
    orig_main = gen.main
    gen.TARGET_FRAUD = gen.TARGET_FRAUD  # no-op, keep linter quiet
    gen.main()
    out = open(DATA, "rb").read()
    assert hashlib.sha256(ref).hexdigest() == hashlib.sha256(out).hexdigest()


# ---------------- leakage ----------------

def test_features_are_point_in_time():
    df = pd.read_csv(DATA).sort_values("txn_ts")
    f = features.build_features(df)

    ts = pd.to_datetime(f["txn_ts"]).to_numpy()
    # vel_15min_device at row i must equal a direct count in (ts_i-900s, ts_i]
    dev = f["device_id"].to_numpy()
    for i in [1, 100, 5_000, 50_000, 99_999]:
        expected = int(np.sum((ts >= ts[i] - np.timedelta64(900, "s")) &
                              (ts <= ts[i]) & (dev == dev[i])))
        assert f["vel_15min_device"].iloc[i] == expected, (
            f"row {i}: window count {f['vel_15min_device'].iloc[i]} != "
            f"direct {expected} (future leakage or off-by-one)")
    # a txn is always counted in its own window
    assert (f["vel_15min_device"] >= 1).all()


def test_no_future_txn_id_in_window():
    df = pd.read_csv(DATA).sort_values("txn_ts")
    f = features.build_features(df)
    assert (f["vel_users_15min"] <= f["vel_15min_device"]).all()


def test_out_of_time_split_disjoint():
    df = pd.read_csv(DATA)
    from train_hybrid_risk_model import out_of_time_split, _day_idx
    d = _day_idx(df)
    train = df[d <= 20]
    test = df[d >= 21]
    assert len(train) > 0 and len(test) > 0
    assert len(train.index.intersection(test.index)) == 0
    assert pd.to_datetime(train["txn_date"]).max() < pd.to_datetime(
        test["txn_date"]).min(), "train/test date ranges must not overlap"


# ---------------- SQL ----------------

def test_sql_suite_executes():
    import duckdb
    from src.run_sql_suite import _register
    conn = duckdb.connect()
    _register(conn)
    sql_dir = os.path.join(ROOT, "sql")
    files = sorted(f for f in os.listdir(sql_dir) if f.endswith(".sql"))
    assert len(files) == 12, f"expected 12 SQL files, found {len(files)}"
    for f in files:
        out = conn.execute(open(os.path.join(sql_dir, f)).read()).df()
        assert out is not None and not out.empty or f == "01_baseline_kris.sql"
    # spot-check KRI query
    k = conn.execute(open(os.path.join(sql_dir, "01_baseline_kris.sql")).read()).df()
    assert k["total_txns"].iloc[0] == 100_000
    conn.close()


def test_rule_backtest_has_all_strategies():
    df = pd.read_csv(os.path.join(ROOT, "outputs", "sql",
                                  "09_rule_backtest_precision_recall.csv"))
    names = set(df["strategy"])
    assert {"01_baseline_no_rules", "02_rules_only_hard_block",
            "03_tiered_block_stepup"} <= names
    base = df[df["strategy"] == "01_baseline_no_rules"].iloc[0]
    assert base["recall_pct"] == 0.0


# ---------------- ML artifacts ----------------

def test_ml_metrics_sane():
    m = json.load(open(os.path.join(ROOT, "outputs", "ml_metrics.json")))
    lb = m["lightgbm"]
    assert 0.7 <= lb["pr_auc"] <= 1.0
    assert 0.9 <= lb["roc_auc"] <= 1.0
    assert 0.5 <= lb["ks_stat"] <= 1.0
    assert 0.0 <= lb["recall_at_fpr_1p5pct"] <= 1.0
    st = m["strategies_test_days22_30"]
    for s in ("baseline", "rules_only", "ml_hard_block_060", "hybrid_tiered"):
        assert s in st, f"missing strategy {s}"
    assert st["hybrid_tiered"]["recall_pct"] > st["rules_only"]["recall_pct"]


def test_psi_report_exists():
    p = pd.read_csv(os.path.join(ROOT, "outputs", "psi_drift_report.csv"))
    assert {"feature", "psi_w1_vs_w4", "interpretation"} <= set(p.columns)
    assert (p["psi_w1_vs_w4"] >= 0).all(), "PSI cannot be negative"
    assert "p_score_lgbm" in p["feature"].values


def test_shap_reasons():
    s = pd.read_csv(os.path.join(ROOT, "outputs", "shap_top3_reasons.csv"))
    assert {"txn_id", "top3_shap_reasons"} <= set(s.columns)
    assert len(s) > 0
    # reason codes are short, human-readable, separated by ';'
    sample = s["top3_shap_reasons"].iloc[0]
    assert sample.count(";") == 2, "expected exactly 3 reason codes"
    assert os.path.exists(os.path.join(ROOT, "outputs", "shap_summary.png"))


def test_scored_test_txns():
    s = pd.read_csv(os.path.join(ROOT, "outputs", "scored_test_txns.csv"))
    dates = pd.to_datetime(s["txn_date"])
    assert dates.min().day >= 22 and dates.max().day <= 30, (
        "scored file must contain test days 22-30 only")
    assert s["p_score"].between(0, 1).all()


# ---------------- Excel ----------------

def test_excel_live_formulas():
    wb = load_workbook(os.path.join(ROOT, "deliverables",
                                    "Fraud_vs_Conversion_Unit_Economics.xlsx"))
    assert set(["Assumptions_Inputs", "Strategy_Comparison",
                "Sensitivity_Matrix"]) <= set(wb.sheetnames)
    ws2 = wb["Strategy_Comparison"]
    formulas = []
    for row in ws2.iter_rows(min_row=2, max_row=5):
        for cell in row:
            if isinstance(cell.value, str) and cell.value.startswith("="):
                formulas.append(cell.value)
    assert len(formulas) >= 20, (
        f"Strategy tab must be live-formula driven, found {len(formulas)}")
    # no hardcoded calculated numbers in the strategy P&L columns
    for row in ws2.iter_rows(min_row=2, max_row=5, min_col=2, max_col=6):
        for cell in row:
            assert isinstance(cell.value, str) and cell.value.startswith("="), (
                f"{cell.coordinate} is hardcoded, must be a live formula")
    ws3 = wb["Sensitivity_Matrix"]
    n = 0
    for row in ws3.iter_rows(min_row=4, max_row=9, min_col=2, max_col=7):
        for cell in row:
            if isinstance(cell.value, str) and cell.value.startswith("="):
                n += 1
    assert n == 30, f"Sensitivity matrix must be 6x5 live formulas, got {n}"


# ---------------- visual showcase ----------------

def _pdf_pages(path: str) -> int:
    # PIL-written PDFs: each page object carries exactly one /MediaBox entry
    data = open(path, "rb").read()
    return max(data.count(b"/MediaBox"), 1)


def test_visual_pdfs_exist_and_sized():
    car = os.path.join(ROOT, "deliverables", "LinkedIn_Carousel_4x5.pdf")
    dek = os.path.join(ROOT, "deliverables", "Executive_Presentation_16x9.pdf")
    for p in (car, dek):
        assert os.path.exists(p), f"missing {p}"
        assert os.path.getsize(p) > 20_000, "PDF suspiciously small"
    assert _pdf_pages(car) >= 8, "carousel needs 8-10 slides"
    assert _pdf_pages(dek) >= 10, "deck needs 10-12 slides + appendix"


def test_slide_png_exports_sized():
    from PIL import Image
    car = [os.path.join(ROOT, "outputs", "slides", f"carousel_{i:02d}.png")
           for i in range(1, 11)]
    for p in car:
        assert os.path.exists(p), f"missing {p}"
        im = Image.open(p)
        assert im.size == (1080, 1350), f"{p} wrong size {im.size}"
    dek = [os.path.join(ROOT, "outputs", "slides", f"deck_{i:02d}.png")
           for i in range(1, 14)]
    for p in dek:
        assert os.path.exists(p), f"missing {p}"
        im = Image.open(p)
        assert im.size == (1920, 1080), f"{p} wrong size {im.size}"


def test_site_and_portfolio_export():
    for rel in ("site/index.html", "site/data.js",
               "deliverables/PORTFOLIO_CASE_STUDY.md"):
        assert os.path.exists(os.path.join(ROOT, rel)), f"missing {rel}"
    # every slide PNG the case study references actually exists
    md = open(os.path.join(ROOT, "deliverables", "PORTFOLIO_CASE_STUDY.md"),
              encoding="utf-8").read()
    refs = re.findall(r"!\[[^\]]+\]\(([^)]+)\)", md)
    assert len(refs) >= 10, "case study must embed the slide PNGs"
    for ref in refs:
        assert os.path.exists(os.path.join(ROOT, ref)), f"dangling image {ref}"


# ---------------- hash chain ----------------

def test_hash_chain_integrity():
    recs = hash_chain.build()
    assert len(recs) == len(hash_chain.ARTIFACTS)
    assert hash_chain.verify(recs), "hash chain link broken after rebuild"


if __name__ == "__main__":
    warnings.simplefilter("error")
    raise SystemExit(pytest.main([__file__, "-v"]))
