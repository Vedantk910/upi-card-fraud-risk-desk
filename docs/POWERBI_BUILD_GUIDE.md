# Power BI Build Guide — UPI Card Fraud Risk Desk

Author: Vedant Konde

Three fact/dimension tables are exported by `src/export_powerbi_views.py`:

| File | Grain | Use |
|---|---|---|
| `data/pbi_daily_kris.csv` | 1 row / day | KRI trend page |
| `data/pbi_mcc_risk.csv` | rail × MCC | Risk-intensity matrix |
| `data/pbi_typology_summary.csv` | typology | Typology mix + recovery |

## Star-schema relationships

```
[Date]  --(txn_date FK)-->  [FactDailyKRI]
                              [FactMCCRisk]   (rail + MCC as dimensions)
                              [FactTypology]   (fraud_typology dimension)
```

- `Date` is a date table (continuous, mark as date table, `txn_date` as primary key).
- `FactDailyKRI.txn_date` → `Date.txn_date` (many-to-one).
- `FactMCCRisk` and `FactTypology` are independent facts; connect them to `Date`
  only if you add a `txn_date` column (they are period totals, so keep them as
  separate pages, not joined to the daily fact).

## DAX measures

Create these in the `FactDailyKRI` table (or a dedicated `Measures` table):

```DAX
-- Daily GMV in Cr
GMV Cr = SUM(FactDailyKRI[gmv_inr]) / 10000000

-- Gross fraud bps (10000 * fraud gmv / total gmv)
Gross Fraud bps =
  VAR g = SUM(FactDailyKRI[gmv_inr])
  VAR f = SUM(FactDailyKRI[fraud_gmv_inr])
  RETURN IF(g > 0, 10000 * DIVIDE(f, g, 0), BLANK())

-- Net write-off bps (only WRITTEN_OFF gmv, excludes RECOVERED)
Net Write-off bps =
  VAR g = SUM(FactDailyKRI[gmv_inr])
  VAR w = SUM(FactDailyKRI[written_off_gmv_inr])
  RETURN IF(g > 0, 10000 * DIVIDE(w, g, 0), BLANK())

-- Approval rate % (approved / total txns)
Approval Rate % =
  VAR t = SUM(FactDailyKRI[txns])
  VAR f = SUM(FactDailyKRI[fraud_txns])
  RETURN IF(t > 0, 100 * DIVIDE(t - f, t, 0), BLANK())

-- FP Friction % (strategy-layer input; default 0 until a strategy deploys)
FP Friction % = AVERAGEX(FactDailyKRI, FactDailyKRI[fp_friction_pct])
```

For `FactMCCRisk`:

```DAX
MCC Fraud bps =
  VAR g = SUM(FactMCCRisk[gmv_inr])
  VAR f = SUM(FactMCCRisk[fraud_gmv_inr])
  RETURN IF(g > 0, 10000 * DIVIDE(f, g, 0), BLANK())
```

For `FactTypology`:

```DAX
Typology Recovery % =
  DIVIDE(SUM(FactTypology[recovered]),
         SUM(FactTypology[cb_txns]), 0) * 100
```

## Page layout

1. **KRI Trend** — line chart of `Gross Fraud bps`, `Net Write-off bps`,
   `Approval Rate %` over `Date.txn_date`; `GMV Cr` as a secondary-axis KPI.
2. **Rail × MCC Heatmap** — matrix of `MCC Fraud bps` with `payment_rail` on
   rows, `mcc_category` on columns, color-scaled by value.
3. **Typology Mix** — donut on `fraud_typology` with `Typology Recovery %`
   as tooltip; bar chart of `fraud_gmv_inr` by typology.
4. **Daily KPIs** — 4 cards: `GMV Cr`, `Gross Fraud bps`, `Net Write-off bps`,
   `Approval Rate %` (all on the daily fact, filtered by a `Date` slicer).

## Setup

1. Import the three CSVs (Do Not Connect → Import).
2. Create the `Date` table (or use the CSVs' `txn_date` and mark as date).
3. Mark relationships per the star-schema section.
4. Add the DAX measures to a `Measures` table.
5. Build the four pages per the layout.
