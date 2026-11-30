-- 01_baseline_kris.sql
-- KRI dashboard baseline. GMV in INR Cr (1 Cr = 1e7 INR). bps = 10000 * ratio.
-- Reads the `txns` view created by src/run_sql_suite.py.
WITH t AS (SELECT * FROM txns)
SELECT
  COUNT(*)                                                          AS total_txns,
  ROUND(SUM(amount_inr) / 1e7, 2)                                   AS total_gmv_cr,
  ROUND(SUM(CASE WHEN is_fraud = 1 THEN amount_inr ELSE 0 END) / 1e7, 2) AS gross_fraud_gmv_cr,
  ROUND(10000.0 * SUM(CASE WHEN is_fraud = 1 THEN amount_inr ELSE 0 END)
        / NULLIF(SUM(amount_inr), 0), 2)                            AS gross_fraud_bps,
  ROUND(10000.0 * SUM(CASE WHEN is_chargeback = 1 THEN amount_inr ELSE 0 END)
        / NULLIF(SUM(amount_inr), 0), 2)                             AS chargeback_bps,
  ROUND(10000.0 * SUM(CASE WHEN chargeback_status = 'WRITTEN_OFF' THEN amount_inr ELSE 0 END)
        / NULLIF(SUM(amount_inr), 0), 2)                             AS net_writeoff_bps
FROM t;
