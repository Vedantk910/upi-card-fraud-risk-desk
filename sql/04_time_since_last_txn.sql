-- 04_time_since_last_txn.sql
-- Inter-transaction latency per user and per device via LAG.
-- NULL (first txn for that entity) becomes 0 so downstream features are clean.
WITH user_lag AS (
  SELECT
    txn_id,
    LAG(CAST(txn_ts AS TIMESTAMP)) OVER (
      PARTITION BY user_id ORDER BY CAST(txn_ts AS TIMESTAMP)
    ) AS prev_ts_user
  FROM txns
),
device_lag AS (
  SELECT
    txn_id,
    LAG(CAST(txn_ts AS TIMESTAMP)) OVER (
      PARTITION BY device_id ORDER BY CAST(txn_ts AS TIMESTAMP)
    ) AS prev_ts_device
  FROM txns
)
SELECT
  u.txn_id,
  u.user_id,
  u.device_id,
  u.txn_ts,
  COALESCE(EXTRACT(EPOCH FROM CAST(u.txn_ts AS TIMESTAMP) - l1.prev_ts_user), 0)
    AS sec_since_last_user,
  COALESCE(EXTRACT(EPOCH FROM CAST(u.txn_ts AS TIMESTAMP) - l2.prev_ts_device), 0)
    AS sec_since_last_device
FROM txns u
LEFT JOIN user_lag l1   ON u.txn_id = l1.txn_id
LEFT JOIN device_lag l2 ON u.txn_id = l2.txn_id
ORDER BY u.txn_ts;
