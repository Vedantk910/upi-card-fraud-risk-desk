-- 03_velocity_burst_detection.sql
-- 15-minute rolling velocity per device. The RANGE window counts how many
-- txns landed within the trailing 15 minutes on the same device_id; a burst
-- is when that count reaches >=5 (mule velocity signature, spec item 1a).
SELECT * FROM (
  SELECT
    txn_id, txn_ts, device_id, user_id, amount_inr, is_fraud, fraud_typology,
    COUNT(*) OVER (
      PARTITION BY device_id
      ORDER BY CAST(txn_ts AS TIMESTAMP)
      RANGE BETWEEN INTERVAL '15' MINUTE PRECEDING AND CURRENT ROW
    ) AS rolling_15min_count
  FROM txns
) x
WHERE rolling_15min_count >= 5
ORDER BY txn_ts, rolling_15min_count DESC
LIMIT 1000;
