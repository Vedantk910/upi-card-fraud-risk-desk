-- 06_cohort_account_age_risk.sql
-- Fraud bps by account-age cohort. 0-7d is the bust-out sweet spot; 31-90d
-- is the "mature but not yet established" band; 90d+ is baseline.
-- Buckets match the spec: 0-7d, 8-30d, 31-90d, 90d+.
SELECT
  CASE
    WHEN account_age_days BETWEEN 0  AND 7  THEN '0-7d'
    WHEN account_age_days BETWEEN 8  AND 30  THEN '8-30d'
    WHEN account_age_days BETWEEN 31 AND 90  THEN '31-90d'
    ELSE '90d+'
  END AS age_bucket,
  COUNT(*) AS txns,
  ROUND(SUM(amount_inr) / 1e7, 2) AS gmv_cr,
  ROUND(10000.0 * SUM(CASE WHEN is_fraud = 1 THEN amount_inr ELSE 0 END)
        / NULLIF(SUM(amount_inr), 0), 2) AS fraud_bps,
  ROUND(100.0 * SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) / COUNT(*), 2)
    AS fraud_txn_pct
FROM txns
GROUP BY 1
ORDER BY MIN(account_age_days);
