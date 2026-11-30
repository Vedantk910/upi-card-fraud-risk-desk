-- 09_rule_backtest_precision_recall.sql
-- Backtest three strategies against labeled outcomes:
--   (1) Baseline: no rules -> every txn approved (all fraud lands)
--   (2) Rules-Only Hard-Block: block when any static rule fires
--   (3) Tiered Block + Step-Up: hard-block the strongest signal only; the
--       weaker rules trigger an OTP step-up (counted separately, not blocked)
-- Rule definitions encode the four spec typologies:
--   r_bustout      : account_age <= 7 AND amount >= 15k AND Electronics/Travel
--   r_midnight     : 00:00-04:30 AND CC AND amount < 200 (probe)
--   r_collusion    : Gaming/Digital_Goods AND open chargeback
--   r_mule         : device velocity >= 5 in 15 min AND >= 4 distinct users on device
-- Point-in-time: velocity / distinct-user counts use trailing windows only.
WITH vel AS (
  SELECT
    txn_id,
    COUNT(*) OVER w15 AS vel_15min
  FROM txns
  WINDOW w15 AS (
    PARTITION BY device_id
    ORDER BY CAST(txn_ts AS TIMESTAMP)
    RANGE BETWEEN INTERVAL '15' MINUTE PRECEDING AND CURRENT ROW
  )
),
devhist AS (
  SELECT
    txn_id,
    COUNT(DISTINCT user_id) OVER wr AS dev_users_seen
  FROM txns
  WINDOW wr AS (
    PARTITION BY device_id
    ORDER BY CAST(txn_ts AS TIMESTAMP)
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  )
),
feat AS (
  SELECT
    t.txn_id, t.is_fraud, t.amount_inr,
    CASE WHEN t.account_age_days <= 7
          AND t.amount_inr >= 15000
          AND t.mcc_category IN ('Electronics','Travel') THEN 1 ELSE 0 END AS r_bustout,
    CASE WHEN t.txn_hour BETWEEN 0 AND 4
          AND (t.txn_hour < 4 OR (t.txn_hour = 4 AND CAST(t.txn_ts AS TIME) < TIME '04:30:00'))
          AND t.amount_inr < 200
          AND t.payment_rail = 'CC' THEN 1 ELSE 0 END AS r_midnight,
    CASE WHEN t.mcc_category IN ('Gaming_RMG','Digital_Goods')
          AND t.is_chargeback = 1 THEN 1 ELSE 0 END AS r_collusion,
    v.vel_15min,
    h.dev_users_seen
  FROM txns t
  JOIN vel     v ON t.txn_id = v.txn_id
  JOIN devhist h ON t.txn_id = h.txn_id
),
flagged AS (
  SELECT
    f.*,
    CASE WHEN vel_15min >= 5 AND dev_users_seen >= 4 THEN 1 ELSE 0 END AS r_mule,
    CASE WHEN r_bustout = 1 OR r_midnight = 1 OR r_collusion = 1 OR r_mule = 1
         THEN 1 ELSE 0 END AS rule_any,
    CASE WHEN r_mule = 1 THEN 1 ELSE 0 END AS tier_block,
    CASE WHEN (r_mule = 0) AND (r_bustout = 1 OR r_midnight = 1 OR r_collusion = 1)
         THEN 1 ELSE 0 END AS tier_stepup
  FROM feat f
)
SELECT
  strategy,
  SUM(n_fraud) AS n_fraud,
  SUM(n_legit) AS n_legit,
  SUM(tp)      AS tp,
  SUM(fp)       AS fp,
  SUM(n_stepup) AS n_stepup,
  ROUND(SUM(tp) * 100.0 / NULLIF(SUM(tp) + SUM(fp), 0), 2) AS precision_pct,
  ROUND(SUM(tp) * 100.0 / NULLIF(SUM(n_fraud), 0), 2)     AS recall_pct,
  ROUND(SUM(fp) * 100.0 / NULLIF(SUM(n_legit), 0), 2)     AS fpr_pct,
  SUM(prevented_fraud_gmv_inr) AS prevented_fraud_gmv_inr,
  SUM(blocked_legit_gmv_inr)   AS blocked_legit_gmv_inr
FROM (
  SELECT '01_baseline_no_rules' AS strategy,
         is_fraud AS n_fraud, (1 - is_fraud) AS n_legit,
         0 AS tp, 0 AS fp, 0 AS n_stepup,
         0 AS prevented_fraud_gmv_inr, 0 AS blocked_legit_gmv_inr
  FROM flagged
  UNION ALL
  SELECT '02_rules_only_hard_block',
         is_fraud, 1 - is_fraud,
         CASE WHEN is_fraud = 1 AND rule_any = 1 THEN 1 ELSE 0 END,
         CASE WHEN is_fraud = 0 AND rule_any = 1 THEN 1 ELSE 0 END,
         0,
         CASE WHEN is_fraud = 1 AND rule_any = 1 THEN amount_inr ELSE 0 END,
         CASE WHEN is_fraud = 0 AND rule_any = 1 THEN amount_inr ELSE 0 END
  FROM flagged
  UNION ALL
  SELECT '03_tiered_block_stepup',
         is_fraud, 1 - is_fraud,
         CASE WHEN is_fraud = 1 AND tier_block = 1 THEN 1 ELSE 0 END,
         CASE WHEN is_fraud = 0 AND tier_block = 1 THEN 1 ELSE 0 END,
         tier_stepup,
         CASE WHEN is_fraud = 1 AND tier_block = 1 THEN amount_inr ELSE 0 END,
         CASE WHEN is_fraud = 0 AND tier_block = 1 THEN amount_inr ELSE 0 END
  FROM flagged
) s
GROUP BY strategy
ORDER BY strategy;
