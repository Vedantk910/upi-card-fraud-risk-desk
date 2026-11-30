"""
run_sql_suite.py
Executes sql/01_*.sql .. sql/12_*.sql against data/transactions_100k.csv
using DuckDB and writes each result to outputs/sql/<same-name>.csv.

Author: Vedant Konde

Usage:  python src/run_sql_suite.py
"""

import os
import re
import duckdb
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "transactions_100k.csv")
SQL_DIR = os.path.join(ROOT, "sql")
OUT_DIR = os.path.join(ROOT, "outputs", "sql")


def _register(conn):
    """Register CSV as table `txns_raw` and expose a typed view `txns`."""
    conn.execute(f"CREATE TABLE txns_raw AS SELECT * FROM read_csv('{DATA}')")
    conn.execute("""
        CREATE VIEW txns AS
        SELECT
          txn_id,
          txn_ts,
          txn_date,
          CAST(txn_hour AS INTEGER) AS txn_hour,
          user_id,
          merchant_id,
          mcc_category,
          payment_rail,
          CAST(amount_inr AS DOUBLE) AS amount_inr,
          device_id,
          ip_subnet,
          CAST(account_age_days AS INTEGER) AS account_age_days,
          auth_type,
          CAST(is_fraud AS INTEGER) AS is_fraud,
          fraud_typology,
          CAST(is_chargeback AS INTEGER) AS is_chargeback,
          chargeback_status
        FROM txns_raw
    """)


def run_suite():
    os.makedirs(OUT_DIR, exist_ok=True)
    conn = duckdb.connect()
    _register(conn)

    files = sorted(f for f in os.listdir(SQL_DIR)
                   if re.match(r"^\d{2}_.+\.sql$", f))
    results = {}
    for f in files:
        name = f.rsplit(".", 1)[0]
        with open(os.path.join(SQL_DIR, f)) as fh:
            sql = fh.read()
        df = conn.execute(sql).df()
        out = os.path.join(OUT_DIR, f"{name}.csv")
        df.to_csv(out, index=False)
        results[f] = (df, out)
        print(f"[ok] {f:32s} {len(df):>6d} rows -> {out}")

    conn.close()
    print(f"\n{len(files)} queries executed, outputs in outputs/sql/")
    return results


if __name__ == "__main__":
    run_suite()
