-- 02_rail_and_mcc_breakdown.sql
-- Rail x MCC volume + fraud intensity. AOV = GMV / txns; fraud_bps = 10000 * ratio.
SELECT
  payment_rail,
  mcc_category,
  COUNT(*) AS txns,
  ROUND(SUM(amount_inr) / 1e7, 2) AS gmv_cr,
  ROUND(SUM(amount_inr) * 1.0 / COUNT(*), 0) AS aov_inr,
  ROUND(10000.0 * SUM(CASE WHEN is_fraud = 1 THEN amount_inr ELSE 0 END)
        / NULLIF(SUM(amount_inr), 0), 2) AS fraud_bps
FROM txns
GROUP BY payment_rail, mcc_category
ORDER BY payment_rail, gmv_cr DESC;
