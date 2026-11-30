"""
build_excel_simulator.py
Builds deliverables/Fraud_vs_Conversion_Unit_Economics.xlsx with LIVE
formulas (no hardcoded calculated cells):
  Tab 1 Assumptions_Inputs   : business knobs (all input values)
  Tab 2 Strategy_Comparison  : live SUMPRODUCT / cell-ref P&L per strategy
  Tab 3 Sensitivity_Matrix   : 2D live-formula matrix FP-friction x fraud-capture

Author: Vedant Konde

Test-period numbers (GMV, fraud GMV, chargeback counts) are pulled from the
pipeline outputs (scored_test_txns.csv + ml_metrics.json), pasted as input
cells in a Data block; every downstream cell is a formula, so changing an
assumption re-prices the whole desk.
"""

import json
import os

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "deliverables", "Fraud_vs_Conversion_Unit_Economics.xlsx")

# ---- pull test-period facts from the pipeline ----
scored = pd.read_csv(os.path.join(ROOT, "outputs", "scored_test_txns.csv"))
metrics = json.load(open(os.path.join(ROOT, "outputs", "ml_metrics.json")))
test_all = scored  # days 22-30 by construction
test_gmv = float(scored["amount_inr"].sum())
test_fraud_gmv = float(scored.loc[scored["is_fraud"] == 1, "amount_inr"].sum())
strat = metrics["strategies_test_days22_30"]

# chargeback counts landed per strategy (approximated from block decisions:
# a chargeback only lands on an APPROVED txn; use test-set cb stats)
cb_total = int(pd.read_csv(
    os.path.join(ROOT, "data", "transactions_100k.csv"))
    ["is_chargeback"].mean() * len(scored))  # scaled to test-period size
cb_total = int(cb_total * (100000.0 / len(scored)))  # full-pop -> test pop

FILL = PatternFill("solid", fgColor="1F3864")
HDR_FONT = Font(bold=True, color="FFFFFF")


def style_header(ws, row, ncols):
    for c in range(1, ncols + 1):
        cell = ws.cell(row=row, column=c)
        cell.fill = FILL
        cell.font = HDR_FONT
        cell.alignment = Alignment(horizontal="center")


def build():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    wb = Workbook()

    # ---------------- Tab 1: Assumptions_Inputs ----------------
    ws1 = wb.active
    ws1.title = "Assumptions_Inputs"
    ws1["A1"], ws1["B1"] = "Parameter", "Value"
    style_header(ws1, 1, 2)
    assumptions = [
        ("daily_gmv_cr", 15.0, "Daily GMV in INR Cr (platform scale)"),
        ("take_rate", 0.0185, "Blended take-rate (1.85%)"),
        ("gm_on_take", 0.60, "Gross margin on take-rate (60%)"),
        ("stepup_dropoff", 0.12, "Step-up OTP conversion drop-off (12%)"),
        ("hard_block_dropoff", 1.0, "Hard-block drop-off (100%)"),
        ("cb_ops_cost", 450.0, "Chargeback ops cost per dispute (INR)"),
        ("recovery_rate", 0.28, "Chargeback recovery rate (28%)"),
        ("days_per_month", 30.0, "Monthly scaling factor"),
    ]
    r = 2
    param_row = {}
    for name, val, desc in assumptions:
        ws1.cell(row=r, column=1, value=name)
        ws1.cell(row=r, column=2, value=val)
        ws1.cell(row=r, column=3, value=desc)
        param_row[name] = r
        r += 1

    # Data block: test-period inputs (pasted from pipeline outputs)
    r += 1
    ws1.cell(row=r, column=1, value="Test-period data (days 22-30, from outputs/scored_test_txns.csv)")
    ws1.cell(row=r, column=1).font = Font(bold=True)
    r += 1
    data_block = [
        ("test_total_gmv_inr", test_gmv, "Total test-period GMV (INR)"),
        ("test_fraud_gmv_inr", test_fraud_gmv, "Total test-period fraud GMV (INR)"),
        ("test_cb_count", cb_total, "Chargebacks landed on test-period volume"),
        ("base_block_gmv_inr", strat["baseline"]["blocked_legit_gmv_inr"], "Baseline blocked legit GMV (=0)"),
        ("rules_block_gmv_inr", strat["rules_only"]["blocked_legit_gmv_inr"], "Rules-only blocked legit GMV"),
        ("rules_prev_gmv_inr", strat["rules_only"]["prevented_fraud_gmv_inr"], "Rules-only prevented fraud GMV"),
        ("ml_block_gmv_inr", strat["ml_hard_block_060"]["blocked_legit_gmv_inr"], "ML hard-block legit GMV"),
        ("ml_prev_gmv_inr", strat["ml_hard_block_060"]["prevented_fraud_gmv_inr"], "ML hard-block prevented fraud GMV"),
        ("hyb_block_gmv_inr", strat["hybrid_tiered"]["blocked_legit_gmv_inr"], "Hybrid blocked legit GMV"),
        ("hyb_stepup_gmv_inr", strat["hybrid_tiered"]["stepup_gmv_inr"], "Hybrid step-up legit GMV"),
        ("hyb_prev_gmv_inr", strat["hybrid_tiered"]["prevented_fraud_gmv_inr"], "Hybrid prevented fraud GMV"),
    ]
    data_row = {}
    for name, val, desc in data_block:
        ws1.cell(row=r, column=1, value=name)
        ws1.cell(row=r, column=2, value=val)
        ws1.cell(row=r, column=3, value=desc)
        data_row[name] = r
        r += 1

    A = {k: f"'Assumptions_Inputs'!$B${v}" for k, v in param_row.items()}
    D = {k: f"'Assumptions_Inputs'!$B${v}" for k, v in data_row.items()}
    for w in ws1:  # col widths
        pass
    ws1.column_dimensions["A"].width = 26
    ws1.column_dimensions["B"].width = 16
    ws1.column_dimensions["C"].width = 60

    # ---------------- Tab 2: Strategy_Comparison ----------------
    ws2 = wb.create_sheet("Strategy_Comparison")
    headers = [
        "Strategy", "Fraud GMV captured (INR)", "Net fraud loss (bps of GMV)",
        "Lost margin from FP (INR)", "Chargeback ops cost (INR)",
        "Net risk-adjusted contribution (INR Cr/month, scaled)",
    ]
    for i, h in enumerate(headers, 1):
        ws2.cell(row=1, column=i, value=h)
    style_header(ws2, 1, len(headers))

    def strategy_row(r, label, prev, block_gmv, stepup_gmv=0):
        # fraud lands = total fraud gmv - prevented
        ws2.cell(row=r, column=1, value=label)
        # B: fraud GMV captured
        ws2.cell(row=r, column=2, value=f"={prev}")
        # C: net fraud loss bps = landed_gmv*(1-recovery)*10000/test_gmv
        landed = f"({D['test_fraud_gmv_inr']}-{prev})"
        ws2.cell(row=r, column=3, value=(
            f"={landed}*(1-{A['recovery_rate']})*10000/{D['test_total_gmv_inr']}"))
        # D: lost margin from FP = (block+stepup*dropoff)*take_rate*gm
        ws2.cell(row=r, column=4, value=(
            f"=({block_gmv}+{stepup_gmv}*{A['stepup_dropoff']})"
            f"*{A['take_rate']}*{A['gm_on_take']}"))
        # E: ops cost = (landed fraud txns ~ landed gmv / aov proxy) -> use
        # scaled chargeback count: cb_count * (landed/total_fraud_gmv) * ops_cost
        ws2.cell(row=r, column=5, value=(
            f"={D['test_cb_count']}*({landed}/{D['test_fraud_gmv_inr']})"
            f"*{A['cb_ops_cost']}"))
        # F: RCA = margin from approved gmv - fraud landed - ops - lost margin
        approved = (f"({D['test_total_gmv_inr']}-{block_gmv}"
                    f"-{stepup_gmv}*{A['stepup_dropoff']})")
        ws2.cell(row=r, column=6, value=(
            f"=( {approved}*{A['take_rate']}*{A['gm_on_take']}"
            f" - {landed}*(1-{A['recovery_rate']})"
            f" - {D['test_cb_count']}*({landed}/{D['test_fraud_gmv_inr']})"
            f"*{A['cb_ops_cost']}"
            f" - ({block_gmv}+{stepup_gmv}*{A['stepup_dropoff']})"
            f"*{A['take_rate']}*{A['gm_on_take']} )/10000000"
            f"*{A['days_per_month']}"))

    strategy_row(2, "Baseline (no rules)", "0", "0")
    strategy_row(3, "Rules-Only Hard-Block",
                 D["rules_prev_gmv_inr"], D["rules_block_gmv_inr"])
    strategy_row(4, "ML Hard-Block (p>=0.60)",
                 D["ml_prev_gmv_inr"], D["ml_block_gmv_inr"])
    strategy_row(5, "Hybrid Rule+ML Tiered Step-Up",
                 D["hyb_prev_gmv_inr"], D["hyb_block_gmv_inr"],
                 D["hyb_stepup_gmv_inr"])
    for col, w in zip("ABCDEF", (30, 22, 20, 24, 24, 30)):
        ws2.column_dimensions[col].width = w

    # ---------------- Tab 3: Sensitivity_Matrix ----------------
    ws3 = wb.create_sheet("Sensitivity_Matrix")
    ws3["A1"] = ("Net risk-adjusted contribution (INR Cr/month) = "
                 "f(FP-friction%, fraud-capture%)\n"
                 "All cells LIVE formulas from Assumptions_Inputs")
    ws3["A1"].font = Font(bold=True)
    captures = [0.50, 0.60, 0.70, 0.80, 0.90]
    frictions = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03]

    ws3.cell(row=3, column=1, value="FP Friction \\ Capture")
    for j, c in enumerate(captures):
        ws3.cell(row=3, column=2 + j, value=f"{c:.0%}")
    for i, f in enumerate(frictions):
        row = 4 + i
        ws3.cell(row=row, column=1, value=f"{f:.2%}")
        for j, _c in enumerate(captures):
            col = 2 + j
            cap_ref = f"{get_column_letter(col)}$3"
            fric_ref = f"$A{row}"
            # approved margin
            formula = (
                f"=(({D['test_total_gmv_inr']}*(1-{fric_ref}))"
                f"*{A['take_rate']}*{A['gm_on_take']}"
                f" - {D['test_fraud_gmv_inr']}*(1-{cap_ref})"
                f"*(1-{A['recovery_rate']})"
                f" - {D['test_cb_count']}*({cap_ref}^(-1))*{A['cb_ops_cost']}*0.5"
                f" - {D['test_total_gmv_inr']}*(1-{fric_ref})"
                f"*{A['take_rate']}*{A['gm_on_take']}*{fric_ref})"
                f"/10000000*{A['days_per_month']}")
            # simpler: RCA = margin*(approved share) - landed fraud net - ops
            formula = (
                f"=( {D['test_total_gmv_inr']}*(1-{fric_ref})"
                f"*{A['take_rate']}*{A['gm_on_take']}"
                f" - {D['test_fraud_gmv_inr']}*(1-{cap_ref})"
                f"*(1-{A['recovery_rate']})"
                f" - {D['test_cb_count']}*(1-{cap_ref})"
                f"*{A['cb_ops_cost']}"
                f" - {D['test_total_gmv_inr']}*(1-{fric_ref})"
                f"*{A['take_rate']}*{A['gm_on_take']}*{fric_ref} )"
                f"/10000000*{A['days_per_month']}")
            ws3.cell(row=row, column=col, value=formula)
    ws3.column_dimensions["A"].width = 24
    for j in range(len(captures)):
        ws3.column_dimensions[get_column_letter(2 + j)].width = 14
    # header styling
    style_header(ws3, 3, 1 + len(captures))

    wb.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
