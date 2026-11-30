-- 08_rolling_7day_merchant_cb.sql
-- 7-day rolling chargeback rate per merchant (SUM OVER, RANGE 6 days).
-- A merchant whose rolling CB rate exceeds 0.08 is a collusion red flag
-- (spec 1d: rogue merchants show >8% chargeback rate).
WITH base AS (
  SELECT
    txn_id,
    merchant_id,
    CAST(txn_ts AS DATE) AS d,
    is_chargeback,
    is_fraud
  FROM txns
),
rollup AS (
  SELECT
    merchant_id,
    d,
    COUNT(*) OVER w AS txns_7d,
    SUM(CASE WHEN is_chargeback = 1 THEN 1 ELSE 0 END) OVER w AS cb_7d,
    SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) OVER w AS fraud_7d,
    ROUND(SUM(CASE WHEN is_chargeback = 1 THEN 1 ELSE 0 END) OVER w * 1.0
          / NULLIF(COUNT(*) OVER w, 0), 4) AS cb_rate_7d
  FROM base
  WINDOW w AS (
    PARTITION BY merchant_id
    ORDER BY d
    RANGE BETWEEN 6 PRECEDING AND CURRENT ROW
  )
)
SELECT DISTINCT *
FROM rollup
WHERE cb_rate_7d > 0.08
ORDER BY merchant_id, d;
