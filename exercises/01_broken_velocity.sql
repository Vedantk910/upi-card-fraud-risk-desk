-- EXERCISE 01 (BROKEN) — 15-minute rolling device velocity
-- Two subtle bugs planted. Find and fix both so the output matches
-- sql/03_velocity_burst_detection.sql semantics.
SELECT * FROM (
  SELECT
    txn_id, txn_ts, device_id, user_id, amount_inr, is_fraud,
    COUNT(*) OVER (
      PARTITION BY user_id                      -- BUG 1?
      ORDER BY CAST(txn_ts AS TIMESTAMP)
      RANGE BETWEEN INTERVAL '15' MINUTE PRECEDING AND CURRENT ROW
    ) AS rolling_15min_count
  FROM txns
) x
WHERE rolling_15min_count >= 4                -- BUG 2?
ORDER BY txn_ts;
