"""
train_hybrid_risk_model.py
Applied tabular ML + governance: out-of-time split, LR vs LightGBM,
3 strategy comparisons, SHAP explainability, PSI drift monitoring.

Author: Vedant Konde

Pipeline:
  data/transactions_100k.csv
    -> causal features (src/features.py, zero future leakage)
    -> out-of-time split: days 1-21 train, days 22-30 test
    -> LogisticRegression (sklearn pipeline) + LightGBM
    -> metrics, strategy P&L, SHAP top-3 reasons, PSI drift
Outputs:
  outputs/ml_metrics.json
  outputs/scored_test_txns.csv
  outputs/shap_top3_reasons.csv
  outputs/shap_summary.png
  outputs/psi_drift_report.csv
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier

from features import (apply_rules, build_features, strategy_outcomes,
                      REQUIRED_COLS)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "transactions_100k.csv")
OUT = os.path.join(ROOT, "outputs")

NUMERIC_FEATS = [
    "log_amount", "account_age_days", "hour",
    "rail_CC", "rail_DC", "rail_WALLET",
    "mcc_Gaming_RMG", "mcc_Travel", "mcc_Electronics",
    "mcc_Digital_Goods", "mcc_Bill_Pay", "mcc_Grocery_QuickCom",
    "vel_15min_device", "vel_users_15min", "ip_probes_30m",
]
CAT_FEATS = ["mcc_category", "payment_rail", "auth_type"]
SEED = 42
BLOCK_T, STEP_T = 0.72, 0.35          # hybrid tiering thresholds
ML_HARD_T = 0.60                      # ml hard-block threshold
PSI_BINS = 10


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    assert set(REQUIRED_COLS) <= set(df.columns), "missing required columns"
    df["txn_ts"] = pd.to_datetime(df["txn_ts"])
    df = df.sort_values(["txn_ts", "txn_id"]).reset_index(drop=True)
    df = build_features(df)
    return apply_rules(df)


def _day_idx(df: pd.DataFrame) -> pd.Series:
    """0-based day index (day 0 = 2026-10-01)."""
    return pd.to_datetime(df["txn_date"]).dt.day - 1


def out_of_time_split(df: pd.DataFrame):
    """Days are 0-indexed: day_idx 0..20 train, 21..29 test."""
    day = _day_idx(df)
    train = df[day <= 20].copy()
    test = df[day >= 21].copy()
    return train, test


def build_lr() -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATS),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"),
         CAT_FEATS),
    ])
    return Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(penalty="l2", C=1.0, max_iter=2000,
                                   random_state=SEED)),
    ])


def build_lgbm() -> LGBMClassifier:
    return LGBMClassifier(
        objective="binary", n_estimators=600, learning_rate=0.05,
        num_leaves=31, min_child_samples=20, subsample=0.9,
        subsample_freq=1, colsample_bytree=0.9, reg_lambda=1.0,
        random_state=SEED, n_jobs=2, verbose=-1,
        class_weight={0: 1, 1: 4},   # ~4:1 oversample compensates 1.8% base
    )


def ks_stat(y, p) -> float:
    """Kolmogorov-Smirnov: max |TPR - FPR| across the score curve."""
    order = np.argsort(-p)
    y_s = y[order]
    P, N = int(y.sum()), int((1 - y).sum())
    tpr = np.cumsum(y_s) / P
    fpr = np.cumsum(1 - y_s) / N
    return float(np.abs(tpr - fpr).max())


def recall_at_fpr(y, p, fpr_cap=0.015) -> float:
    """Highest recall achievable while FPR <= fpr_cap."""
    fprs, recalls, _ = _prf_curves(y, p)
    ok = fprs <= fpr_cap
    if not ok.any():
        return 0.0
    return float(recalls[ok].max())


def _prf_curves(y, p):
    thresholds = np.unique(p)
    fprs, recalls = [], []
    P, N = int(y.sum()), int((1 - y).sum())
    for t in thresholds:
        pred = p >= t
        fprs.append((pred & (y == 0)).sum() / N)
        recalls.append((pred & (y == 1)).sum() / P)
    return np.array(fprs), np.array(recalls), thresholds


def strategy_metrics(df: pd.DataFrame, strat: str) -> dict:
    """df: test frame with p_score + rule flags. strat in
    {baseline, rules_only, ml_hard, hybrid}."""
    f = strategy_outcomes(df)
    n_fraud = int(f["is_fraud"].sum())
    n_legit = int((f["is_fraud"] == 0).sum())
    step_gmv = 0.0
    if strat == "baseline":
        tp = fp = stepup = 0
        prev_gmv = block_gmv = 0.0
    elif strat == "rules_only":
        blk = f["rules_block"].astype(bool)
        tp = int((blk & (f["is_fraud"] == 1)).sum())
        fp = int((blk & (f["is_fraud"] == 0)).sum())
        stepup = 0
        prev_gmv = f.loc[blk & (f["is_fraud"] == 1), "amount_inr"].sum()
        block_gmv = f.loc[blk & (f["is_fraud"] == 0), "amount_inr"].sum()
    elif strat == "ml_hard":
        blk = f["ml_block"].astype(bool)
        tp = int((blk & (f["is_fraud"] == 1)).sum())
        fp = int((blk & (f["is_fraud"] == 0)).sum())
        stepup = 0
        prev_gmv = f.loc[blk & (f["is_fraud"] == 1), "amount_inr"].sum()
        block_gmv = f.loc[blk & (f["is_fraud"] == 0), "amount_inr"].sum()
    else:  # hybrid
        blk = f["hyb_block"].astype(bool)
        stepmask = f["hyb_stepup"].astype(bool)
        stepup = int(stepmask.sum())
        tp = int((blk & (f["is_fraud"] == 1)).sum())
        fp = int((blk & (f["is_fraud"] == 0)).sum())
        prev_gmv = f.loc[blk & (f["is_fraud"] == 1), "amount_inr"].sum()
        block_gmv = f.loc[blk & (f["is_fraud"] == 0), "amount_inr"].sum()
        step_gmv = f.loc[stepmask, "amount_inr"].sum()

    res = {
        "n_fraud": n_fraud, "n_legit": n_legit,
        "tp": tp, "fp": fp, "n_stepup": stepup,
        "precision_pct": round(100 * tp / (tp + fp), 2) if (tp + fp) else 0.0,
        "recall_pct": round(100 * tp / n_fraud, 2) if n_fraud else 0.0,
        "fpr_pct": round(100 * fp / n_legit, 2) if n_legit else 0.0,
        "prevented_fraud_gmv_inr": round(float(prev_gmv), 0),
        "blocked_legit_gmv_inr": round(float(block_gmv), 0),
        "stepup_gmv_inr": round(float(step_gmv), 0),
    }
    return res


def shap_top_reasons(model, flagged: pd.DataFrame, explainer) -> pd.DataFrame:
    """Top-3 human-readable reason codes per flagged txn from SHAP values.
    Reason codes are stable, short, and audit-friendly."""
    X = flagged[NUMERIC_FEATS]
    sv = explainer(X).values
    if sv.ndim == 3:  # binary objective -> shape (n, m, 2); take class 1
        sv = sv[..., 1]
    feat_names = NUMERIC_FEATS
    top3 = []
    for i in range(len(flagged)):
        vals = np.abs(sv[i])
        top = np.argsort(-vals)[:3]
        row = [_reason_code(feat_names[j], sv[i, j], flagged.iloc[i])
               for j in top]
        top3.append("; ".join(row))
    return pd.DataFrame({"txn_id": flagged["txn_id"], "top3_shap_reasons": top3})


def _reason_code(feat: str, shap_v: float, row) -> str:
    """Map a single SHAP contribution to a short, human-readable reason code
    so a fraud analyst can audit one txn in under 5 seconds."""
    if feat == "vel_15min_device":
        return f"DEV_VEL_15MIN={int(row['vel_15min_device'])}"
    if feat == "vel_users_15min":
        return f"VEL_USERS_15MIN={int(row['vel_users_15min'])}"
    if feat == "ip_probes_30m":
        return f"IP_PROBES_30M={int(row['ip_probes_30m'])}"
    if feat == "log_amount":
        return f"AMT={int(row['amount_inr'])}"
    if feat == "account_age_days":
        return f"ACCT_AGE={int(row['account_age_days'])}"
    if feat == "hour":
        return f"HOUR={int(row['hour'])}"
    if feat in ("rail_CC", "rail_DC", "rail_WALLET"):
        return f"{feat.replace('rail_', 'RAIL_')}=1"
    return f"{feat}={shap_v:.3f}"


def psi(baseline: np.ndarray, current: np.ndarray,
        bins: int = PSI_BINS) -> dict:
    """Population Stability Index on a numeric feature or score."""
    if np.std(baseline) < 1e-9 or np.std(current) < 1e-9:
        return {"psi": 0.0, "interpretation": "flat"}
    # shared quantile bins from baseline
    qs = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.quantile(baseline, qs / 100.0))
    if len(edges) < 3:
        return {"psi": 0.0, "interpretation": "constant"}
    b, _ = np.histogram(baseline, bins=edges, density=True)
    c, _ = np.histogram(current, bins=edges, density=True)
    b = np.concatenate([b, [1e-9]])
    c = np.concatenate([c, [1e-9]])
    bp = b / b.sum()
    cp = c / c.sum()
    psi = float(np.sum((cp - bp) * np.log(cp / bp)))
    interp = ("stable" if psi < 0.1
              else ("drift-watch" if psi < 0.25 else "material-drift"))
    return {"psi": round(psi, 4), "interpretation": interp}


def main():
    os.makedirs(OUT, exist_ok=True)
    df = load()
    train, test = out_of_time_split(df)
    print(f"train={len(train)}  test={len(test)}  "
          f"fraud: {train['is_fraud'].mean():.4f} / {test['is_fraud'].mean():.4f}")

    # ---- train logistic regression + lightgbm ----
    lr = build_lr()
    lr.fit(train[NUMERIC_FEATS + CAT_FEATS], train["is_fraud"])
    lgbm = build_lgbm()
    lgbm.fit(train[NUMERIC_FEATS], train["is_fraud"])

    # ---- score test ----
    test["p_lr"] = lr.predict_proba(test[NUMERIC_FEATS + CAT_FEATS])[:, 1]
    test["p_score"] = lgbm.predict_proba(test[NUMERIC_FEATS])[:, 1]

    # ---- headline metrics on LightGBM (primary model) ----
    p = test["p_score"].to_numpy()
    y = test["is_fraud"].to_numpy()
    head = {
        "model": "LightGBM (primary)",
        "pr_auc": round(average_precision_score(y, p), 4),
        "roc_auc": round(roc_auc_score(y, p), 4),
        "ks_stat": round(ks_stat(y, p), 4),
        "recall_at_fpr_1p5pct": round(recall_at_fpr(y, p, 0.015), 4),
    }
    p_lr = test["p_lr"].to_numpy()
    head_lr = {
        "model": "LogisticRegression (baseline)",
        "pr_auc": round(average_precision_score(y, p_lr), 4),
        "roc_auc": round(roc_auc_score(y, p_lr), 4),
        "ks_stat": round(ks_stat(y, p_lr), 4),
        "recall_at_fpr_1p5pct": round(recall_at_fpr(y, p_lr, 0.015), 4),
    }

    # ---- 3 strategy comparisons on test ----
    strat = {
        "baseline": strategy_metrics(test, "baseline"),
        "rules_only": strategy_metrics(test, "rules_only"),
        "ml_hard_block_060": strategy_metrics(test, "ml_hard"),
        "hybrid_tiered": strategy_metrics(test, "hybrid"),
    }

    # ---- SHAP top-3 reasons on flagged test txns ----
    flag_mask = (test["p_score"] >= STEP_T) | test["rule_any"]
    flagged = test[flag_mask].copy()
    flagged = flagged.sort_values("p_score", ascending=False)
    explainer = shap.TreeExplainer(lgbm)
    top3 = shap_top_reasons(lgbm, flagged.head(500), explainer)
    top3.to_csv(os.path.join(OUT, "shap_top3_reasons.csv"), index=False)

    # global SHAP summary plot (numeric features only, matching the model)
    X_bg = test[NUMERIC_FEATS].head(5000)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(explainer(X_bg), X_bg, show=False, max_display=15)
    plt.title("SHAP global feature importance (LightGBM, test sample)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "shap_summary.png"), dpi=130)
    plt.close()

    # ---- PSI drift: week1 (day1-7) vs week4 (day22-28) ----
    day_idx = _day_idx(df)
    week1 = df[day_idx <= 6]
    week4 = df[(day_idx >= 21) & (day_idx <= 27)]
    psi_rows = []
    for feat in NUMERIC_FEATS:
        psi_rows.append({"feature": feat,
                         "psi_w1_vs_w4": psi(week1[feat].to_numpy(),
                                              week4[feat].to_numpy())["psi"],
                         "interpretation": psi(
                             week1[feat].to_numpy(),
                             week4[feat].to_numpy())["interpretation"]})
    # model-score PSI
    df_scored = df.copy()
    df_scored["p_score"] = lgbm.predict_proba(df_scored[NUMERIC_FEATS])[:, 1]
    psi_rows.append({"feature": "p_score_lgbm",
                    "psi_w1_vs_w4": psi(df_scored[day_idx <= 6]["p_score"].to_numpy(),
                                         df_scored[(day_idx >= 21) & (day_idx <= 27)]["p_score"].to_numpy())["psi"],
                    "interpretation": psi(df_scored[day_idx <= 6]["p_score"].to_numpy(),
                                          df_scored[(day_idx >= 21) & (day_idx <= 27)]["p_score"].to_numpy())["interpretation"]})
    pd.DataFrame(psi_rows).to_csv(os.path.join(OUT, "psi_drift_report.csv"),
                                  index=False)

    # ---- scored test txns export ----
    cols_out = ["txn_id", "txn_date", "user_id", "merchant_id", "mcc_category",
                "payment_rail", "amount_inr", "device_id", "account_age_days",
                "auth_type", "is_fraud", "fraud_typology", "p_score", "p_lr",
                "rule_any", "vel_15min_device", "vel_users_15min", "ip_probes_30m",
                "hour", "log_amount"]
    test[cols_out].to_csv(os.path.join(OUT, "scored_test_txns.csv"), index=False)

    # ---- ml_metrics.json ----
    metrics = {
        "split": {"train_days": "2026-10-01..2026-10-21",
                   "test_days": "2026-10-22..2026-10-30"},
        "lightgbm": head,
        "logistic_regression": head_lr,
        "strategies_test_days22_30": strat,
        "shap_top3_reasons_n": len(top3),
        "psi_drift": psi_rows,
    }
    with open(os.path.join(OUT, "ml_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2, default=str)

    print("\n=== LightGBM ===")
    for k, v in head.items():
        print(f"  {k:20s} {v}")
    print("\n=== LogisticRegression ===")
    for k, v in head_lr.items():
        print(f"  {k:20s} {v}")
    print("\n=== Strategies (test days 22-30) ===")
    for name, s in strat.items():
        print(f"  {name:22s} tp={s['tp']:5d} fp={s['fp']:5d} "
              f"P={s['precision_pct']:6.2f}% R={s['recall_pct']:6.2f}% "
              f"FPR={s['fpr_pct']:6.2f}% "
              f"prev_gmv={s['prevented_fraud_gmv_inr']:>12,.0f}  "
              f"block_legit={s['blocked_legit_gmv_inr']:>12,.0f}")
    print("\nwrote outputs/ml_metrics.json, scored_test_txns.csv, "
          "shap_top3_reasons.csv, shap_summary.png, psi_drift_report.csv")


if __name__ == "__main__":
    main()
