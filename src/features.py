"""
features.py
Point-in-time (causal) feature construction for the hybrid risk model.
Every feature at row i uses ONLY information available at txn_ts[i]
(trailing windows, running distinct counts). No future leakage.

Author: Vedant Konde
"""

from collections import defaultdict

import numpy as np
import pandas as pd

REQUIRED_COLS = [
    "txn_id", "txn_ts", "txn_date", "user_id", "merchant_id", "mcc_category",
    "payment_rail", "amount_inr", "device_id", "ip_subnet", "account_age_days",
    "auth_type", "is_fraud",
]

RAIL_DUMMIES = ["CC", "DC", "WALLET"]
MCC_DUMMIES = ["Gaming_RMG", "Travel", "Electronics", "Digital_Goods",
               "Bill_Pay", "Grocery_QuickCom"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return df augmented with causal feature columns. Input must be sorted
    by txn_ts (pipeline always sorts before calling)."""
    out = df.copy()
    ts = pd.to_datetime(out["txn_ts"]).to_numpy()
    out["hour"] = pd.to_datetime(out["txn_ts"]).dt.hour.astype(int)

    out["log_amount"] = np.log1p(out["amount_inr"].astype(float))
    for r in RAIL_DUMMIES:
        out[f"rail_{r}"] = (out["payment_rail"] == r).astype(int)
    for m in MCC_DUMMIES:
        out[f"mcc_{m}"] = (out["mcc_category"] == m).astype(int)

    out["vel_15min_device"] = _window_count(
        ts, out["device_id"].to_numpy(), 900)
    # Point-in-time: distinct users on this device within the trailing
    # 15 min only (windowed distinct, not all-time) — no future leakage.
    out["vel_users_15min"] = _window_distinct(
        ts, out["device_id"].to_numpy(), out["user_id"].to_numpy(), 900)
    # 30-min CC probes on the same /24 (card-testing signal)
    probe = ((out["payment_rail"] == "CC") & (out["amount_inr"] < 200)
             ).to_numpy()
    out["ip_probes_30m"] = _window_count(
        ts, out["ip_subnet"].to_numpy(), 1800, mask=probe)
    return out


def _window_count(ts: np.ndarray, group: np.ndarray, seconds: int,
                  mask: np.ndarray = None) -> np.ndarray:
    """Per-row count of same-group rows in the trailing (ts-seconds, ts]
    window. If mask given, count only masked rows (incl. the row itself when
    it is masked). Single pass over groups, binary-search inside each group."""
    order = np.argsort(ts, kind="stable")
    d = defaultdict(list)
    for i in order:
        d[group[i]].append(int(i))
    counts = np.zeros(len(ts), dtype=np.int64)
    for rows in d.values():
        gts = ts[rows]
        m = np.ones(len(rows)) if mask is None else mask[rows].astype(float)
        lo = np.searchsorted(gts, gts - np.timedelta64(seconds, "s"),
                             side="left")
        for j in range(len(rows)):
            counts[rows[j]] = int(m[lo[j]:j + 1].sum())
    return counts


def _window_distinct(ts: np.ndarray, group: np.ndarray, user: np.ndarray,
                     seconds: int) -> np.ndarray:
    """Per-row count of distinct users on the same group key in the trailing
    (ts-seconds, ts] window. Trailing-only, so point-in-time."""
    out = np.zeros(len(ts), dtype=np.int64)
    order = np.argsort(ts, kind="stable")
    d = defaultdict(list)
    for i in order:
        d[group[i]].append(int(i))
    for rows in d.values():
        gts = ts[rows]
        for j in range(len(rows)):
            lo = np.searchsorted(gts, gts[j] - np.timedelta64(seconds, "s"),
                                  side="left")
            out[rows[j]] = len(set(user[rows[lo:j + 1]].tolist()))
    return out


def apply_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Static hard-block rules mirroring sql/09. Point-in-time features
    only; rule_collusion uses the row's own chargeback flag, which in a live
    system would be the merchant's prior open chargeback (causal)."""
    out = df.copy()
    out["rule_bustout"] = (
        (out["account_age_days"] <= 7) & (out["amount_inr"] >= 15000)
        & out["mcc_category"].isin(["Electronics", "Travel"]))
    out["rule_midnight"] = (
        (out["txn_hour"].astype(int) <= 4)
        & (out["payment_rail"] == "CC")
        & (out["amount_inr"] < 200))
    out["rule_collusion"] = (
        out["mcc_category"].isin(["Gaming_RMG", "Digital_Goods"])
        & (out["is_chargeback"] == 1))
    out["rule_mule"] = (
        (out["vel_15min_device"] >= 5) & (out["vel_users_15min"] >= 4))
    out["rule_any"] = out[["rule_bustout", "rule_midnight",
                           "rule_collusion", "rule_mule"]].any(axis=1)
    return out


def strategy_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Per-strategy block / step-up decisions on a feature-augmented frame.
    df must have: is_fraud, amount_inr, rule_any, p_score (lgbm proba)."""
    out = df.copy()
    out["base_block"] = 0
    out["rules_block"] = out["rule_any"].astype(int)
    out["ml_block"] = (out["p_score"] >= 0.60).astype(int)
    out["hyb_block"] = ((out["rule_any"]) | (out["p_score"] >= 0.72)).astype(int)
    out["hyb_stepup"] = ((~out["rule_any"]) & (out["p_score"] >= 0.35)
                         & (out["p_score"] < 0.72)).astype(int)
    return out
