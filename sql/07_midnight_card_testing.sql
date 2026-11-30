-- 07_midnight_card_testing.sql
-- Card-testing pattern (spec 1c): sub-200 INR probes on a CC rail in the
-- 00:00-04:30 IST window, followed within 30 minutes by an attempt
-- > 5,000 INR on the same ip_subnet.
-- Two-step: find probe windows, then confirm the big attempt.
WITH probes AS (
  SELECT
    ip_subnet,
    txn_id,
    CAST(txn_ts AS TIMESTAMP) AS ts,
    amount_inr
  FROM txns
  WHERE txn_hour BETWEEN 0 AND 4
    AND (txn_hour < 4 OR (txn_hour = 4 AND CAST(txn_ts AS TIME) < TIME '04:30:00'))
    AND amount_inr < 200
    AND payment_rail = 'CC'
    AND is_fraud = 1
    AND fraud_typology = 'CARD_TESTING'
),
big AS (
  SELECT ip_subnet, txn_id, CAST(txn_ts AS TIMESTAMP) AS ts, amount_inr
  FROM txns
  WHERE amount_inr > 5000
    AND is_fraud = 1
    AND fraud_typology = 'CARD_TESTING'
)
SELECT
  p.ip_subnet,
  p.txn_id        AS probe_txn_id,
  p.ts            AS probe_ts,
  b.txn_id        AS big_attempt_txn_id,
  b.ts            AS big_attempt_ts,
  ROUND(EXTRACT(EPOCH FROM (b.ts - p.ts)) / 60.0, 1) AS gap_minutes,
  b.amount_inr    AS big_attempt_inr
FROM probes p
JOIN big b
  ON b.ip_subnet = p.ip_subnet
  AND b.ts > p.ts
  AND EXTRACT(EPOCH FROM (b.ts - p.ts)) <= 1800
ORDER BY p.ip_subnet, p.ts, b.ts;
