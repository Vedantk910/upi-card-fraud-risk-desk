-- EXERCISE 02 (BROKEN) — 7-day rolling merchant chargeback rate
-- One subtle bug planted. The output should flag any merchant-day whose
-- trailing 7-day chargeback rate exceeds 0.08 (mirror sql/08 semantics).
WITH base AS (
  SELECT
    merchant_id,
    CAST(txn_ts AS DATE) AS d,
    is_chargeback
  FROM txns
),
rollup AS (
  SELECT
    merchant_id,
    d,
    COUNT(*) OVER w AS txns_7d,
    SUM(CASE WHEN is_chargeback = 1 THEN 1 ELSE 0 END) OVER w AS cb_7d,
    ROUND(SUM(CASE WHEN is_chargeback = 1 THEN 1 ELSE 0 END) OVER w * 1.0
          / NULLIF(COUNT(*) OVER w, 0), 4) AS cb_rate_7d
  FROM base
  WINDOW w AS (
    PARTITION BY merchant_id
    ORDER BY d
    RANGE BETWEEN 7 PRECEDING AND CURRENT ROW
  )
)
SELECT DISTINCT *
FROM rollup
WHERE cb_rate_7d > 0.08
ORDER BY merchant_id, d;
