-- 10_false_positive_friction_audit.sql
-- Legit GMV at risk from the static rules (false positives by rail and MCC).
-- "At risk" = legit txn matching a rule that would block/step it up.
WITH vel AS (
  SELECT txn_id,
         COUNT(*) OVER w AS vel_15min
  FROM txns
  WINDOW w AS (
    PARTITION BY device_id
    ORDER BY CAST(txn_ts AS TIMESTAMP)
    RANGE BETWEEN INTERVAL '15' MINUTE PRECEDING AND CURRENT ROW
  )
),
devhist AS (
  SELECT txn_id,
         COUNT(DISTINCT user_id) OVER w AS dev_users_seen
  FROM txns
  WINDOW w AS (
    PARTITION BY device_id
    ORDER BY CAST(txn_ts AS TIMESTAMP)
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  )
),
fp AS (
  SELECT
    t.payment_rail,
    t.mcc_category,
    t.txn_id,
    t.amount_inr,
    (
      (t.account_age_days <= 7 AND t.amount_inr >= 15000
       AND t.mcc_category IN ('Electronics','Travel'))
      OR (t.txn_hour BETWEEN 0 AND 4
          AND (t.txn_hour < 4 OR (t.txn_hour = 4 AND CAST(t.txn_ts AS TIME) < TIME '04:30:00'))
          AND t.amount_inr < 200 AND t.payment_rail = 'CC')
      OR (t.mcc_category IN ('Gaming_RMG','Digital_Goods') AND t.is_chargeback = 1)
      OR (v.vel_15min >= 5 AND h.dev_users_seen >= 4)
    ) AS at_risk
  FROM txns t
  JOIN vel v     ON t.txn_id = v.txn_id
  JOIN devhist h ON t.txn_id = h.txn_id
  WHERE t.is_fraud = 0
)
SELECT
  payment_rail,
  mcc_category,
  SUM(CASE WHEN at_risk THEN 1 ELSE 0 END) AS fp_txns,
  ROUND(SUM(CASE WHEN at_risk THEN amount_inr ELSE 0 END) / 1e7, 4) AS fp_gmv_cr,
  ROUND(100.0 * SUM(CASE WHEN at_risk THEN 1 ELSE 0 END) / COUNT(*), 2) AS fp_txn_pct,
  ROUND(100.0 * SUM(CASE WHEN at_risk THEN amount_inr ELSE 0 END)
        / NULLIF(SUM(amount_inr), 0), 2) AS fp_gmv_pct
FROM fp
GROUP BY payment_rail, mcc_category
ORDER BY fp_gmv_cr DESC;
