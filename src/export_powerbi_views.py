"""
export_powerbi_views.py
Exports three Power BI fact/dimension tables from the labeled transaction
data for the desk dashboard (see docs/POWERBI_BUILD_GUIDE.md).

Author: Vedant Konde

Outputs:
  data/pbi_daily_kris.csv       : one row per day (KRI time dimension)
  data/pbi_mcc_risk.csv        : rail x MCC fact (fraud bps, AOV, FP risk)
  data/pbi_typology_summary.csv : fraud-typology rollup with chargeback outcome
"""

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "transactions_100k.csv")


def daily_kris(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(
        txn_date=pd.to_datetime(df["txn_ts"]).dt.date.astype(str),
        fraud_gmv=df["amount_inr"].where(df["is_fraud"] == 1, 0.0),
        wo_gmv=df["amount_inr"].where(
            df["chargeback_status"] == "WRITTEN_OFF", 0.0),
    )
    out = d.groupby("txn_date").agg(
        txns=("txn_id", "count"),
        gmv_inr=("amount_inr", "sum"),
        fraud_txns=("is_fraud", "sum"),
        fraud_gmv_inr=("fraud_gmv", "sum"),
        charged_back=("is_chargeback", "sum"),
        written_off_gmv_inr=("wo_gmv", "sum"),
    ).reset_index()
    out["gross_fraud_bps"] = (10000 * out["fraud_gmv_inr"] /
                              out["gmv_inr"]).round(2)
    out["net_writeoff_bps"] = (10000 * out["written_off_gmv_inr"] /
                               out["gmv_inr"]).round(2)
    out["approval_rate_pct"] = (100 * (out["txns"] - out["fraud_txns"]) /
                                out["txns"]).round(2)
    out["fp_friction_pct"] = 0.0  # populated by strategy layer in PBI
    return out


def mcc_risk(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(fraud_gmv=df["amount_inr"].where(df["is_fraud"] == 1, 0.0))
    out = d.groupby(["payment_rail", "mcc_category"]).agg(
        txns=("txn_id", "count"),
        gmv_inr=("amount_inr", "sum"),
        fraud_gmv_inr=("fraud_gmv", "sum"),
        cb_txns=("is_chargeback", "sum"),
    ).reset_index()
    out["aov_inr"] = (out["gmv_inr"] / out["txns"]).round(0)
    out["fraud_bps"] = (10000 * out["fraud_gmv_inr"] / out["gmv_inr"]).round(2)
    out["cb_txn_pct"] = (100 * out["cb_txns"] / out["txns"]).round(3)
    return out


def typology_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = df[df["is_fraud"] == 1].groupby("fraud_typology").agg(
        fraud_txns=("txn_id", "count"),
        fraud_gmv_inr=("amount_inr", "sum"),
        cb_txns=("is_chargeback", "sum"),
        recovered=("chargeback_status", lambda s: (s == "RECOVERED").sum()),
        written_off=("chargeback_status", lambda s: (s == "WRITTEN_OFF").sum()),
    ).reset_index()
    out["recovery_rate_pct"] = (100 * out["recovered"] /
                                out["cb_txns"].replace(0, 1)).round(2)
    return out


def main():
    df = pd.read_csv(SRC)
    daily_kris(df).to_csv(os.path.join(ROOT, "data", "pbi_daily_kris.csv"),
                          index=False)
    mcc_risk(df).to_csv(os.path.join(ROOT, "data", "pbi_mcc_risk.csv"),
                        index=False)
    typology_summary(df).to_csv(os.path.join(ROOT, "data", "pbi_typology_summary.csv"),
                                 index=False)
    print("wrote data/pbi_daily_kris.csv, data/pbi_mcc_risk.csv, "
          "data/pbi_typology_summary.csv")


if __name__ == "__main__":
    main()
