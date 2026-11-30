-- 12_merchant_risk_scorecard.sql
-- Top-25 merchant risk scorecard.
-- composite = 100 * (0.5*fraud_intensity + 0.3*cb_rate + 0.2*high-risk-MCC share)
--             * volume_boost
-- fraud_intensity = merchant fraud_bps / 200, capped at 1.0
-- cb_rate         = merchant chargeback txn-rate / 0.30, capped at 1.0
-- hr_mcc share    = GMV share of Gaming_RMG + Digital_Goods / 1.0, capped at 1.0
-- volume_boost    = GREATEST(vol_share * 800, 1.0): a merchant at the median
--                   volume weight gets 1.0; each 10x median gets 10x score.
-- This makes the score "volume-weighted": a big merchant with a 2% fraud rate
-- outranks a tiny merchant with a 30% fraud rate, since more INR is exposed.
WITH gmv AS (
  SELECT
    merchant_id,
    COUNT(*) AS m_txns,
    SUM(amount_inr) AS m_gmv,
    SUM(CASE WHEN is_fraud = 1 THEN amount_inr ELSE 0 END) AS m_fraud_gmv,
    SUM(CASE WHEN is_chargeback = 1 THEN 1 ELSE 0 END) AS m_cb,
    SUM(CASE WHEN is_chargeback = 1 THEN amount_inr ELSE 0 END) AS m_cb_gmv,
    SUM(CASE WHEN mcc_category IN ('Gaming_RMG','Digital_Goods')
             THEN amount_inr ELSE 0 END) AS m_hr_gmv
  FROM txns
  GROUP BY merchant_id
),
tot AS (SELECT SUM(m_gmv) AS tot_gmv FROM gmv),
scored AS (
  SELECT
    g.merchant_id,
    g.m_txns,
    ROUND(g.m_gmv / 1e7, 3)                                            AS gmv_cr,
    ROUND(10000.0 * g.m_fraud_gmv / NULLIF(g.m_gmv, 0), 1)           AS fraud_bps,
    ROUND(g.m_cb * 1.0 / NULLIF(g.m_txns, 0), 4)                      AS cb_rate,
    ROUND(g.m_cb_gmv / 1e7, 3)                                        AS cb_gmv_cr,
    ROUND((g.m_hr_gmv / NULLIF(g.m_gmv, 0)) * 100, 1)                AS hr_mcc_gmv_pct,
    ROUND(g.m_gmv / t.tot_gmv, 5)                                     AS vol_share,
    LEAST(10000.0 * g.m_fraud_gmv / NULLIF(g.m_gmv, 0) / 200.0, 1.0)  AS c_fraud,
    LEAST(g.m_cb * 1.0 / NULLIF(g.m_txns, 0) / 0.30, 1.0)            AS c_cb,
    LEAST(g.m_hr_gmv / NULLIF(g.m_gmv, 0) / 1.0, 1.0)                AS c_hr,
    GREATEST(g.m_gmv / t.tot_gmv * 800.0, 1.0)                        AS vol_boost
  FROM gmv g
  CROSS JOIN tot t
),
final AS (
  SELECT
    s.*,
    LEAST(100.0 * (0.5 * c_fraud + 0.3 * c_cb + 0.2 * c_hr) * vol_boost, 100.0)
      AS composite_risk_score,
    DENSE_RANK() OVER (ORDER BY
      LEAST(100.0 * (0.5 * c_fraud + 0.3 * c_cb + 0.2 * c_hr) * vol_boost, 100.0) DESC
    ) AS risk_rank
  FROM scored s
)
SELECT
  risk_rank,
  merchant_id, m_txns, gmv_cr, fraud_bps, cb_rate, cb_gmv_cr,
  hr_mcc_gmv_pct, vol_share,
  ROUND(composite_risk_score, 2) AS composite_risk_score
FROM final
WHERE risk_rank <= 25
ORDER BY risk_rank, composite_risk_score DESC;
