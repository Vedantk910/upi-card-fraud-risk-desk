-- 11_chargeback_recovery_funnel.sql
-- Chargeback funnel: all txns -> charged back -> recovered vs written off.
-- Recovery rate = RECOVERED / charged-back txns (spec: ~28%).
SELECT
  COUNT(*) AS total_txns,
  SUM(is_chargeback) AS charged_back_txns,
  SUM(CASE WHEN chargeback_status = 'RECOVERED'   THEN 1 ELSE 0 END) AS recovered,
  SUM(CASE WHEN chargeback_status = 'WRITTEN_OFF' THEN 1 ELSE 0 END) AS written_off,
  ROUND(SUM(is_chargeback) * 100.0 / COUNT(*), 3)                    AS cb_rate_pct,
  ROUND(SUM(CASE WHEN chargeback_status = 'RECOVERED' THEN 1 ELSE 0 END) * 100.0
        / NULLIF(SUM(is_chargeback), 0), 2)                           AS recovery_rate_pct,
  ROUND(SUM(CASE WHEN chargeback_status = 'WRITTEN_OFF' THEN amount_inr ELSE 0 END) / 1e7, 2)
    AS written_off_gmv_cr,
  ROUND(10000.0 * SUM(CASE WHEN chargeback_status = 'WRITTEN_OFF' THEN amount_inr ELSE 0 END)
        / NULLIF(SUM(amount_inr), 0), 2)                              AS net_writeoff_bps
FROM txns;
