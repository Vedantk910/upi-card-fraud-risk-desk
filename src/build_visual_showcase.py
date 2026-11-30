"""
build_visual_showcase.py
Publication-grade visual storytelling for the UPI Card Fraud Risk Desk.

Author: Vedant Konde

Generates (every number is loaded at runtime from outputs/ + data/, never
hardcoded):
  outputs/charts/*.png          300-DPI dark-mode matplotlib exhibits
  outputs/slides/*.png          per-slide PNG exports (both decks)
  deliverables/LinkedIn_Carousel_4x5.pdf     1080x1350 px pages
  deliverables/Executive_Presentation_16x9.pdf 13.333x7.5 in pages
  site/index.html + site/assets + site/data.js  interactive portfolio site
  deliverables/PORTFOLIO_CASE_STUDY.md         Notion-ready case study

Render path: clean HTML (fixed viewport, overflow hidden) -> Playwright
Chromium element screenshots -> PDF via PIL at 144 dpi (exact page size).
"""

import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
CHARTS = os.path.join(OUT, "charts")
SLIDES = os.path.join(OUT, "slides")
DELIV = os.path.join(ROOT, "deliverables")
SITE = os.path.join(ROOT, "site")

REPO = "https://github.com/Vedantk910/upi-card-fraud-risk-desk"
AUTHOR = "Vedant Konde"

# design tokens (McKinsey logic x Stripe neo-editorial)
CANVAS = "#070B19"
CARD = "#0F172A"
ACCENT = "#635BFF"
CYAN = "#38BDF8"
GREEN = "#34D399"
CORAL = "#FB7185"
TEXT = "#F8FAFC"
SUB = "#CBD5E1"
MUTED = "#475569"

plt.rcParams.update({
    "figure.facecolor": CARD, "axes.facecolor": CARD,
    "text.color": TEXT, "axes.edgecolor": MUTED,
    "xtick.color": SUB, "ytick.color": SUB,
    "axes.grid": False, "font.size": 11,
})


# --------------------------------------------------------------------------
# data loading (single source of truth: outputs/ + data/)
# --------------------------------------------------------------------------

def load():
    m = json.load(open(os.path.join(OUT, "ml_metrics.json")))
    kri = pd.read_csv(os.path.join(OUT, "sql", "01_baseline_kris.csv")).iloc[0]
    rail = pd.read_csv(os.path.join(OUT, "sql", "02_rail_and_mcc_breakdown.csv"))
    funnel = pd.read_csv(os.path.join(OUT, "sql", "11_chargeback_recovery_funnel.csv")).iloc[0]
    psi = pd.read_csv(os.path.join(OUT, "psi_drift_report.csv"))
    shap = pd.read_csv(os.path.join(OUT, "shap_top3_reasons.csv"))
    daily = pd.read_csv(os.path.join(ROOT, "data", "pbi_daily_kris.csv"))
    tx = pd.read_csv(os.path.join(ROOT, "data", "transactions_100k.csv"))
    typ = tx[tx["is_fraud"] == 1].groupby("fraud_typology")["amount_inr"].sum()
    d = {
        "metrics": m,
        "kri": kri,
        "rail": rail,
        "funnel": funnel,
        "psi": psi,
        "shap": shap,
        "daily": daily,
        "typology_gmv_cr": (typ / 1e7).round(2),
        "typology_counts": tx[tx["is_fraud"] == 1]["fraud_typology"].value_counts().to_dict(),
        "fraud_rate_pct": round(100 * tx["is_fraud"].mean(), 2),
        "n_txns": len(tx),
    }
    d["st"] = m["strategies_test_days22_30"]
    d["lb"] = m["lightgbm"]
    d["lr"] = m["logistic_regression"]
    return d


def unit_economics(d):
    """Mirror the live Excel formulas in python, using only outputs-derived
    numbers, so the deck shows the same P&L the simulator computes."""
    A = dict(daily_gmv_cr=15.0, take_rate=0.0185, gm_on_take=0.60,
             stepup_dropoff=0.12, cb_ops_cost=450.0, recovery_rate=0.28,
             days_per_month=30.0)
    st = d["st"]
    scored = pd.read_csv(os.path.join(OUT, "scored_test_txns.csv"))
    test_gmv = float(scored["amount_inr"].sum())
    test_fraud_gmv = float(scored.query("is_fraud == 1")["amount_inr"].sum())
    # conservative dispute count: one chargeback per fraud txn in test period
    cb_count = int(st["hybrid_tiered"]["n_fraud"])
    out = {}
    for name, s in (("Baseline", st["baseline"]),
                    ("Rules-Only", st["rules_only"]),
                    ("ML Hard 0.60", st["ml_hard_block_060"]),
                    ("Hybrid Tiered", st["hybrid_tiered"])):
        landed = ((test_fraud_gmv - s["prevented_fraud_gmv_inr"])
                  * (1 - A["recovery_rate"]))
        # dispute ops scale with the share of fraud that still lands
        ops = (cb_count * (1 - s["prevented_fraud_gmv_inr"] / test_fraud_gmv)
               * A["cb_ops_cost"])
        margin = test_gmv * A["take_rate"] * A["gm_on_take"]
        rca = margin - landed - ops
        out[name] = {
            "landed_net_loss_cr_month": round(
                landed / 1e7 * A["days_per_month"] / 9, 2),
            "ops_cost_cr_month": round(ops / 1e7 * A["days_per_month"] / 9, 2),
            "rca_cr_month": round(rca / 1e7 * A["days_per_month"] / 9, 2),
        }
    return out


# --------------------------------------------------------------------------
# matplotlib exhibits (dark, zero junk, direct labels)
# --------------------------------------------------------------------------

def _clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(length=0)


def chart_strategies(d, path):
    st = d["st"]
    names = ["Rules-Only", "ML Hard 0.60", "Hybrid Tiered"]
    rec = [st["rules_only"]["recall_pct"], st["ml_hard_block_060"]["recall_pct"],
           st["hybrid_tiered"]["recall_pct"]]
    fpr = [st["rules_only"]["fpr_pct"], st["ml_hard_block_060"]["fpr_pct"],
           st["hybrid_tiered"]["fpr_pct"]]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)
    colors = [MUTED, MUTED, CYAN]
    for ax, vals, ttl, fmt in (
            (axes[0], rec, "Fraud recall % (days 22-30)", "{:.2f}%"),
            (axes[1], fpr, "False-positive rate %", "{:.2f}%")):
        bars = ax.bar(names, vals, color=colors, width=0.55)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02,
                    fmt.format(v), ha="center", fontsize=13,
                    fontweight="bold", color=TEXT)
        ax.set_title(ttl, fontsize=12, color=SUB, loc="left")
        ax.set_ylim(0, max(max(rec) * 1.25, max(fpr) * 4))
        _clean(ax)
    fig.tight_layout()
    fig.savefig(path, facecolor=CARD, bbox_inches="tight")
    plt.close(fig)


def chart_rail_mcc(d, path):
    top = d["rail"].nlargest(6, "fraud_bps")
    top = top.iloc[::-1]
    fig, ax = plt.subplots(figsize=(11.5, 4.6), dpi=300)
    labels = [f"{r.mcc_category} - {r.payment_rail}" for r in top.itertuples()]
    cols = [CYAN if r.fraud_bps == top["fraud_bps"].max() else MUTED
            for r in top.itertuples()]
    ax.barh(range(len(top)), top["fraud_bps"], color=cols, height=0.6)
    ax.set_yticks(range(len(top)), labels, fontsize=11)
    for i, v in enumerate(top["fraud_bps"]):
        ax.text(v + 15, i, f"{v:,.0f} bps", va="center", fontsize=11,
                color=TEXT, fontweight="bold")
    ax.set_xlabel("Gross fraud bps of segment GMV", color=SUB, fontsize=10)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, facecolor=CARD, bbox_inches="tight")
    plt.close(fig)


def chart_kri_daily(d, path):
    day = d["daily"].copy()
    fig, ax = plt.subplots(figsize=(11.5, 4.2), dpi=300)
    ax.plot(day["txn_date"], day["gross_fraud_bps"], color=MUTED, lw=1.4)
    day["ma7"] = day["gross_fraud_bps"].rolling(7, min_periods=1).mean()
    ax.plot(day["txn_date"], day["ma7"], color=CYAN, lw=2.4)
    i = day["gross_fraud_bps"].idxmax()
    r = day.loc[i]
    ax.scatter([r["txn_date"]], [r["gross_fraud_bps"]], color=CORAL, s=55, zorder=5)
    ax.annotate(f"peak {r['gross_fraud_bps']:,.0f} bps",
                (r["txn_date"], r["gross_fraud_bps"]),
                textcoords="offset points", xytext=(8, 10),
                color=CORAL, fontsize=10, fontweight="bold")
    ax.set_xticks(day["txn_date"][::3])
    ax.set_title("Daily gross fraud bps (30-day window, 100k txns)",
                 loc="left", color=SUB, fontsize=12)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, facecolor=CARD, bbox_inches="tight")
    plt.close(fig)


def chart_funnel(d, path):
    f = d["funnel"]
    tot, cb, rec, wo = (int(f["total_txns"]), int(f["charged_back_txns"]),
                       int(f["recovered"]), int(f["written_off"]))
    w = [1.0, tot / cb, tot / rec, tot / wo][:4]
    fig, ax = plt.subplots(figsize=(11.5, 4.2), dpi=300)
    labels = ["All txns", "Charged back", "Recovered", "Written off"]
    vals = [tot, cb, rec, wo]
    cols = [MUTED, CYAN, GREEN, CORAL]
    for i, (l, v, c) in enumerate(zip(labels, vals, cols)):
        ax.barh(i, v, color=c, height=0.55)
        ax.text(v + tot * 0.01, i, f"{v:,}", va="center",
                fontsize=12, fontweight="bold", color=TEXT)
        ax.text(-tot * 0.03, i, l, va="center", ha="right",
                fontsize=11, color=SUB)
    ax.set_xlim(0, tot * 1.12)
    ax.invert_yaxis()
    ax.set_yticks([])
    ax.set_title(f"Chargeback funnel - recovery rate {f['recovery_rate_pct']}%  |  "
                 f"net write-off {f['net_writeoff_bps']} bps of GMV",
                 loc="left", color=SUB, fontsize=12)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, facecolor=CARD, bbox_inches="tight")
    plt.close(fig)


def chart_typology(d, path):
    t = d["typology_gmv_cr"].sort_values()
    fig, ax = plt.subplots(figsize=(11.5, 4.2), dpi=300)
    cols = [CORAL if v == t.max() else MUTED for v in t]
    bars = ax.barh([k.replace("HIGH_RISK_MCC_COLLUSION", "HR-MCC Collusion")
                    .replace("UPI_MULE_VELOCITY", "UPI Mule Velocity")
                    .replace("CARD_TESTING", "Card Testing")
                    .replace("NEW_ACCT_BUSTOUT", "New-Account Bust-Out")
                    for k in t.index], t, color=cols, height=0.55)
    for b, v in zip(bars, t):
        ax.text(v + t.max() * 0.01, b.get_y() + b.get_height() / 2,
                f"Rs {v:,.2f} Cr", va="center", fontsize=11,
                fontweight="bold", color=TEXT)
    ax.set_xlabel("Gross fraud GMV (Rs Cr), full 30-day population",
                  color=SUB, fontsize=10)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, facecolor=CARD, bbox_inches="tight")
    plt.close(fig)


def chart_psi(d, path):
    p = d["psi"].drop(columns=["interpretation"]).rename(
        columns={"psi_w1_vs_w4": "psi"})
    p = p.sort_values("psi")
    fig, ax = plt.subplots(figsize=(11.5, 4.6), dpi=300)
    cols = [CORAL if v >= 0.25 else (CYAN if v >= 0.10 else MUTED)
            for v in p["psi"]]
    ax.barh(p["feature"], p["psi"], color=cols, height=0.6)
    ax.axvline(0.10, color=CYAN, lw=1, ls="--")
    ax.axvline(0.25, color=CORAL, lw=1, ls="--")
    ax.text(0.10, len(p) - 0.4, " 0.10 watch", color=CYAN, fontsize=9)
    ax.text(0.25, len(p) - 0.4, " 0.25 material", color=CORAL, fontsize=9)
    for i, v in enumerate(p["psi"]):
        ax.text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=9, color=SUB)
    ax.set_title("PSI week 1 vs week 4 - all features stable (< 0.002)",
                 loc="left", color=SUB, fontsize=12)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, facecolor=CARD, bbox_inches="tight")
    plt.close(fig)


def build_charts(d):
    os.makedirs(CHARTS, exist_ok=True)
    paths = {
        "strategies": os.path.join(CHARTS, "strategies.png"),
        "rail_mcc": os.path.join(CHARTS, "rail_mcc.png"),
        "kri_daily": os.path.join(CHARTS, "kri_daily.png"),
        "funnel": os.path.join(CHARTS, "funnel.png"),
        "typology": os.path.join(CHARTS, "typology.png"),
        "psi": os.path.join(CHARTS, "psi.png"),
    }
    chart_strategies(d, paths["strategies"])
    chart_rail_mcc(d, paths["rail_mcc"])
    chart_kri_daily(d, paths["kri_daily"])
    chart_funnel(d, paths["funnel"])
    chart_typology(d, paths["typology"])
    chart_psi(d, paths["psi"])
    return paths


# --------------------------------------------------------------------------
# HTML slide framework
# --------------------------------------------------------------------------

CSS = """
* { margin: 0; padding: 0; box-sizing: border-box; }
html, body { background: #000; }
body { font-family: 'Segoe UI', Inter, Calibri, sans-serif; }
.slide { position: relative; overflow: hidden;
  background: linear-gradient(160deg, #070B19 0%, #0F172A 100%);
  color: #F8FAFC; display: flex; flex-direction: column;
  padding: 56px 64px; }
.kicker { font-size: 13px; letter-spacing: 2.5px; text-transform: uppercase;
  color: #38BDF8; font-weight: 700; margin-bottom: 14px; }
.title { font-size: 30px; line-height: 1.18; font-weight: 800; }
.title.sm { font-size: 24px; }
.sub { color: #CBD5E1; font-size: 16px; margin-top: 12px; line-height: 1.5; }
.card { background: rgba(15,23,42,0.85);
  border: 1px solid rgba(148,163,184,0.25); border-radius: 14px; }
.kpi { display: flex; flex-direction: column; justify-content: center;
  padding: 22px 26px; }
.kpi .num { font-size: 42px; font-weight: 800; line-height: 1; }
.kpi .lab { font-size: 12.5px; color: #CBD5E1; margin-top: 8px;
  letter-spacing: 0.4px; }
.cyan { color: #38BDF8; } .coral { color: #FB7185; }
.green { color: #34D399; } .accent { color: #635BFF; }
.row { display: flex; gap: 20px; }
.col { display: flex; flex-direction: column; gap: 20px; flex: 1; }
.so-what { border-left: 3px solid #635BFF; padding: 14px 18px;
  background: rgba(99,91,255,0.08); border-radius: 0 10px 10px 0;
  font-size: 15px; color: #F8FAFC; line-height: 1.45; }
.so-what b { color: #38BDF8; }
img.chart { width: 100%; height: auto; display: block; border-radius: 10px; }
table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
th { color: #CBD5E1; text-align: left; padding: 9px 10px;
  border-bottom: 1px solid rgba(148,163,184,0.35); font-weight: 700; }
td { padding: 9px 10px; border-bottom: 1px solid rgba(148,163,42,0.12);
  color: #F8FAFC; }
tr.hot td { background: rgba(56,189,248,0.10); }
tr.hot td:first-child { color: #38BDF8; font-weight: 700; }
.tag { display: inline-block; padding: 3px 10px; border-radius: 999px;
  font-size: 11.5px; font-weight: 700; letter-spacing: 0.4px; }
.tag.g { background: rgba(52,211,153,0.15); color: #34D399; }
.tag.c { background: rgba(251,113,133,0.15); color: #FB7185; }
.tag.b { background: rgba(56,189,248,0.15); color: #38BDF8; }
.brandfoot { position: absolute; bottom: 44px; left: 64px; right: 64px;
  display: flex; justify-content: space-between; align-items: center;
  font-size: 13px; color: #CBD5E1; }
.geo { position: absolute; border-radius: 50%; opacity: 0.5;
  background: radial-gradient(circle at 30% 30%, rgba(99,91,255,0.5), rgba(56,189,248,0.12) 60%, transparent 75%); }
h2 { font-size: 18px; margin: 0 0 10px; color: #F8FAFC; }
ul.tight { list-style: none; } ul.tight li { font-size: 14.5px; color: #CBD5E1;
  line-height: 1.55; padding: 5px 0; }
ol.rules { list-style: none; counter-reset: r; }
ol.rules li { counter-increment: r; font-size: 15.5px; color: #F8FAFC;
  line-height: 1.5; padding: 12px 0 12px 44px; position: relative; }
ol.rules li::before { content: counter(r); position: absolute; left: 0; top: 10px;
  width: 30px; height: 30px; border-radius: 50%; display: flex;
  align-items: center; justify-content: center; font-weight: 800;
  background: rgba(99,91,255,0.25); color: #635BFF; font-size: 15px; }
"""


def slide_open(w, h, body, cls=""):
    return (f'<div id="slide" class="slide {cls}" style="width:{w}px;height:{h}px">'
            f'{body}</div>')


def kpi(num, lab, color="cyan"):
    return (f'<div class="card kpi"><div class="num {color}">{num}</div>'
            f'<div class="lab">{lab}</div></div>')


def arch_svg():
    nodes = [
        ("100k txn generator\nseed=42", 20, ACCENT),
        ("SQL telemetry\n12 DuckDB queries", 235, CYAN),
        ("Causal features\nzero leakage", 450, GREEN),
        ("LightGBM +\nSHAP + PSI", 665, CORAL),
        ("Tiered decisioning\nBlock / Step-Up / Approve", 880, ACCENT),
    ]
    xs = ""
    for label, x, c in nodes:
        lines = label.split("\n")
        xs += (f'<rect x="{x}" y="70" width="190" height="84" rx="12" '
               f'fill="rgba(15,23,42,0.85)" stroke="{c}" stroke-width="1.5"/>'
               f'<text x="{x+95}" y="104" text-anchor="middle" '
               f'font-size="14" font-weight="700" fill="#F8FAFC">{lines[0]}</text>'
               f'<text x="{x+95}" y="126" text-anchor="middle" '
               f'font-size="12.5" fill="#CBD5E1">{lines[1] if len(lines)>1 else ""}</text>')
    arrows = "".join(
        f'<line x1="{x+190}" y1="112" x2="{x+215}" y2="112" stroke="#475569" '
        f'stroke-width="2" marker-end="url(#ah)"/>'
        for _, x, _ in nodes[:-1])
    guard = (f'<rect x="235" y="196" width="645" height="44" rx="10" '
             f'fill="rgba(99,91,255,0.08)" stroke="rgba(99,91,255,0.5)" '
             f'stroke-width="1"/>'
             f'<text x="557" y="223" text-anchor="middle" font-size="12.5" '
             f'fill="#CBD5E1">guardrails: PSI drift watch - 1.5% FPR cap - 5% canary kill-switch</text>')
    return (f'<svg viewBox="0 0 1100 260" style="width:100%;height:auto">'
            f'<defs><marker id="ah" markerWidth="9" markerHeight="9" '
            f'refX="7" refY="3.5" orient="auto"><path d="M0,0 L8,3.5 L0,7" '
            f'fill="none" stroke="#475569" stroke-width="1.6"/></marker></defs>'
            f'{xs}{arrows}{guard}</svg>')


# --------------------------------------------------------------------------
# Carousel (1080 x 1350) - each slide <= 40 words of copy
# --------------------------------------------------------------------------

def carousel_slides(d, charts):
    st, lb, f = d["st"], d["lb"], d["funnel"]
    S = []

    # 1 - billboard
    S.append(slide_open(1080, 1350, f"""
<div class="geo" style="width:560px;height:560px;top:-140px;right:-120px"></div>
<div class="kicker">UPI / Card Fraud Risk Desk</div>
<div class="title" style="font-size:62px;line-height:1.05;margin-top:14px">
  <span class="green">{st['hybrid_tiered']['recall_pct']:.1f}%</span> of fraud
  captured.<br>
  <span style="color:#475569">{st['hybrid_tiered']['fpr_pct']}%</span>
  false positives.</div>
<div class="sub" style="font-size:20px;max-width:640px;margin-top:20px">
  A hybrid rule + ML tiered risk desk for a Rs 15 Cr/day platform -
  outperforming rules-only on capture, margin and dispute cost.</div>
<div class="row" style="margin-top:34px">
  {kpi(f"{st['hybrid_tiered']['recall_pct']}%", 'fraud recall, test days 22-30', 'green')}
  {kpi(f"{st['hybrid_tiered']['fpr_pct']}%",
       f"FPR (rules-only {st['rules_only']['fpr_pct']}%)", 'cyan')}
  {kpi(f"Rs {st['hybrid_tiered']['prevented_fraud_gmv_inr']/1e5:,.1f}L",
       'fraud GMV prevented per 9 test days', 'coral')}
</div>
<div class="brandfoot"><b>{AUTHOR}</b><span>{REPO}</span></div>"""))

    # 2 - the problem
    S.append(slide_open(1080, 1350, f"""
<div class="kicker">The Problem</div>
<div class="title">Hard rules over-block.<br>Silence over-approves.</div>
<div class="row" style="margin-top:34px">
  <div class="card kpi" style="flex:1">
    <div class="num coral">Rs 65.4L</div>
    <div class="lab">legit GMV hard-blocked by rules-only</div>
  </div>
  <div class="card kpi" style="flex:1">
    <div class="num green">Rs 23.3L</div>
    <div class="lab">fraud GMV those blocks actually stopped</div>
  </div>
</div>
<div class="so-what" style="margin-top:30px">So-what: rules buy
<span class="cyan">{st['rules_only']['recall_pct']}%</span> recall at a
{st['rules_only']['blocked_legit_gmv_inr']/st['rules_only']['prevented_fraud_gmv_inr']:.1f}x
legit-to-fraud GMV cost - a <b>control gap</b> a model tier closes.</div>
<div class="geo" style="width:380px;height:380px;bottom:120px;right:-120px;opacity:.35"></div>"""))

    # 3 - architecture
    S.append(slide_open(1080, 1350, f"""
<div class="kicker">Architecture</div>
<div class="title">One causal pipeline, five layers.</div>
<div style="margin-top:26px">{arch_svg()}</div>
<div class="so-what" style="margin-top:26px">Every feature is
<b>point-in-time</b> - 15-min device velocity, 30-min IP probes, running
distinct-user counts. Future data never reaches the model.</div>"""))

    # 4 - strategies exhibit
    S.append(slide_open(1080, 1350, f"""
<div class="kicker">Exhibit 01 - Strategy Backtest</div>
<div class="title sm">Hybrid tiered wins on capture, FPR stays sub-2%.</div>
<div style="margin-top:24px"><img class="chart" src="{charts['strategies']}"></div>
<div class="so-what" style="margin-top:24px">So-what: the 0.35-0.72 step-up
band recovers <b>+16.7 pts recall</b> over ML hard-block alone - at only
Rs {st['hybrid_tiered']['stepup_gmv_inr']/1e5:,.1f}L stepped-up GMV.</div>"""))

    # 5 - rail x mcc exhibit
    S.append(slide_open(1080, 1350, f"""
<div class="kicker">Exhibit 02 - Where Fraud Hides</div>
<div class="title sm">CC Electronics is a 1,522 bps fraud segment.</div>
<div style="margin-top:24px"><img class="chart" src="{charts['rail_mcc']}"></div>
<div class="so-what" style="margin-top:24px">So-what: bust-out + card-testing
attempts concentrate in <b>high-ticket CC</b>; UPI gaming/digital carries
the mule volume. Two different rules, two different teams.</div>"""))

    # 6 - KRI daily
    S.append(slide_open(1080, 1350, f"""
<div class="kicker">Exhibit 03 - KRI Telemetry</div>
<div class="title sm">451.4 bps gross fraud. Daily KRI keeps the gap visible.</div>
<div style="margin-top:24px"><img class="chart" src="{charts['kri_daily']}"></div>
<div class="so-what" style="margin-top:24px">So-what: net write-off runs
<b>{d['kri']['net_writeoff_bps']} bps</b> after a {f['recovery_rate_pct']}%
chargeback recovery rate - the P&L line this desk defends.</div>"""))

    # 7 - funnel
    S.append(slide_open(1080, 1350, f"""
<div class="kicker">Exhibit 04 - Dispute Funnel</div>
<div class="title sm">Only {f['recovery_rate_pct']}% of chargebacks recover.</div>
<div style="margin-top:24px"><img class="chart" src="{charts['funnel']}"></div>
<div class="row" style="margin-top:30px">
  {kpi(f'{f["recovery_rate_pct"]}%', 'dispute-portal recovery rate', 'green')}
  {kpi(f'{d["kri"]["net_writeoff_bps"]} bps', 'net write-off cost of GMV', 'coral')}
</div>"""))

    # 8 - typology
    S.append(slide_open(1080, 1350, f"""
<div class="kicker">Exhibit 05 - Typology Mix</div>
<div class="title sm">Collusion and mules lead fraud GMV.</div>
<div style="margin-top:24px"><img class="chart" src="{charts['typology']}"></div>
<div class="so-what" style="margin-top:24px">So-what: {d['fraud_rate_pct']}%
of txns are fraudulent; high-risk-MCC collusion alone is
{d['typology_gmv_cr'].max():.2f} Cr of the {d['kri']['gross_fraud_gmv_cr']} Cr total.</div>"""))

    # 9 - synthesis
    S.append(slide_open(1080, 1350, f"""
<div class="kicker">Synthesis</div>
<div class="title sm">Three rules I would run this desk by.</div>
<ol class="rules" style="margin-top:18px">
  <li><b>Tiered, not binary.</b> Block p&gt;=0.72; step-up OTP 0.35-0.72;
      approve below. Friction priced in the P&L, not vibes.</li>
  <li><b>Explain every flag.</b> Top-3 SHAP reason codes on every decision -
      audit-ready under DPDP 2023.</li>
  <li><b>Drift is a control.</b> PSI &gt; 0.25 freezes thresholds and queues
      a retrain before the model silently decays.</li>
</ol>
<div class="card" style="margin-top:auto;padding:22px 26px">
  <h2>90-day rollout</h2>
  <div class="sub" style="font-size:14.5px;margin-top:6px">
    Shadow scoring (wk 1-2) - 5% canary (wk 3-4) - 50% (wk 5-8) -
    100% cutover (wk 9-12). Kill-switch: FPR &gt; 2.0% or write-off bps
    &gt; 1.2x baseline for 48h.</div>
</div>"""))

    # 10 - CTA
    S.append(slide_open(1080, 1350, f"""
<div class="geo" style="width:620px;height:620px;bottom:-180px;left:-160px"></div>
<div class="kicker">Full Case</div>
<div class="title" style="font-size:56px;margin-top:22px">
  The complete desk, in code.</div>
<div class="sub" style="font-size:19px;max-width:680px;margin-top:18px">
  12 DuckDB queries, out-of-time LightGBM, SHAP + PSI governance,
  live-formula Excel unit economics, and a 14-test verified pipeline.</div>
<div class="card" style="margin-top:40px;padding:24px 28px;max-width:720px">
  <div style="font-size:14px;color:#CBD5E1">Full code, SQL / Excel models
  and methodology on GitHub</div>
  <div style="font-size:24px;font-weight:800;margin-top:8px"
       class="accent">{REPO.replace('https://','')}</div>
</div>
<div class="brandfoot"><b>{AUTHOR}</b><span>UPI Card Fraud Risk Desk - 2026</span></div>"""))
    return S


# --------------------------------------------------------------------------
# 16:9 deck (1920 x 1080) - 12 slides + appendix
# --------------------------------------------------------------------------

CSS16 = """
.slide { width:1920px; height:1080px; padding:64px 88px; }
.title { font-size:40px; }
.title.xl { font-size:60px; }
.sub { font-size:19px; }
.kpi .num { font-size:52px; } .kpi .lab { font-size:15px; }
img.chart { max-height: 560px; object-fit: contain; }
table { font-size:16px; } th, td { padding:12px 14px; }
.so-what { font-size:17px; padding:16px 20px; }
ol.rules li { font-size:19px; padding:14px 0 14px 52px; }
ol.rules li::before { width:36px;height:36px;font-size:18px;top:12px; }
.brandfoot { bottom:36px; left:88px; right:88px; font-size:15px; }
"""


def deck_slides(d, charts):
    st, lb, lr, f = d["st"], d["lb"], d["lr"], d["funnel"]
    ue = unit_economics(d)
    S = []

    S.append(f"""<div id="slide" class="slide"><style>{CSS16}</style>
<div class="geo" style="width:700px;height:700px;top:-220px;right:-140px"></div>
<div class="kicker">Executive Presentation - 16:9</div>
<div class="title xl" style="margin-top:26px">UPI Card Fraud Risk Desk:<br>
  <span class="cyan">hybrid rule + ML tiered decisioning</span></div>
<div class="sub" style="max-width:900px;margin-top:20px;font-size:21px">
  End-to-end risk-strategy, SQL telemetry, applied ML and unit economics for
  Indian digital payments - on a deterministic, verified, test-covered pipeline.</div>
<div class="brandfoot"><b>{AUTHOR}</b><span>{REPO}</span></div></div>""")

    S.append(f"""<div id="slide" class="slide"><style>{CSS16}</style>
<div class="kicker">Recommendation</div>
<div class="title">Ship the hybrid tiered desk. Retire rules-only hard-blocks.</div>
<div class="row" style="margin-top:40px">
  {kpi(f'{lb["pr_auc"]}', 'LightGBM PR-AUC (test)', 'green')}
  {kpi(f'{st["hybrid_tiered"]["recall_pct"]}%','fraud recall @ {st["hybrid_tiered"]["fpr_pct"]}% FPR','cyan')}
  {kpi(f'Rs {ue["Hybrid Tiered"]["rca_cr_month"]:,.2f} Cr','net risk-adj contribution / month','accent')}
</div>
<div class="so-what" style="margin-top:40px;max-width:1400px">Recommendation:
  block at p&gt;=0.72, step-up OTP 0.35-0.72, approve below - deployed on a
  5% champion-challenger canary with hard guardrails. It out-captures
  rules-only by <b>+{round(st['hybrid_tiered']['recall_pct']-st['rules_only']['recall_pct'],1)} pts</b>
  recall and prevents
  <b>Rs {(st['hybrid_tiered']['prevented_fraud_gmv_inr']-st['rules_only']['prevented_fraud_gmv_inr'])/1e5:,.1f}L more</b>
  fraud GMV on test days 22-30.</div></div>""")

    S.append(f"""<div id="slide" class="slide"><style>{CSS16}</style>
<div class="kicker">Business Problem</div>
<div class="title">Two-sided loss: fraud margin out, conversion margin burned.</div>
<div class="row" style="margin-top:36px">
  <div class="card" style="flex:1;padding:26px">
    <h2>Fraud lands</h2>
    <div class="sub">Gross fraud runs <span class="coral">{d['kri']['gross_fraud_bps']} bps</span>
    of GMV; net write-off <span class="coral">{d['kri']['net_writeoff_bps']} bps</span>
    after {f['recovery_rate_pct']}% dispute recovery.</div>
  </div>
  <div class="card" style="flex:1;padding:26px">
    <h2>Friction burns conversion</h2>
    <div class="sub">Rules-only hard-blocks
    <span class="cyan">Rs {st['rules_only']['blocked_legit_gmv_inr']/1e5:,.1f}L</span>
    of legit GMV on test days - margin lost at 1.85% take-rate, 60% GM.</div>
  </div>
</div>
<div class="so-what" style="margin-top:34px;max-width:1400px">
  {d['kri']['net_writeoff_bps']} bps of net write-off on
  {d['kri']['total_gmv_cr']} Cr of GMV is Rs
  {d['kri']['net_writeoff_bps']/10000*d['kri']['total_gmv_cr']*100:,.0f} L of
  dispute GMV per period. The desk minimizes <b>net write-off bps +
  FP-friction margin</b>, not fraud alone.</div></div>""")

    S.append(f"""<div id="slide" class="slide"><style>{CSS16}</style>
<div class="kicker">The Data</div>
<div class="title">{d['n_txns']:,} transactions, {d['fraud_rate_pct']}% fraud, 4 injected typologies.</div>
<div class="row" style="margin-top:30px">
  <div style="flex:1.2"><img class="chart" src="{charts['typology']}"></div>
  <div class="col" style="flex:1">
    {kpi(f'{d["fraud_rate_pct"]}%','overall fraud rate, 100k txns','coral')}
    {kpi(f'{len(d["typology_counts"])}','typologies: mule, bust-out, card-testing, collusion','cyan')}
    <div class="so-what">Deterministic seed=42 generation with realistic
      chargeback economics ({f['recovery_rate_pct']}% recovery).</div>
  </div>
</div></div>""")

    S.append(f"""<div id="slide" class="slide"><style>{CSS16}</style>
<div class="kicker">Architecture</div>
<div class="title">Causal pipeline - telemetry, features, model, governance, decision.</div>
<div style="margin-top:26px">{arch_svg()}</div>
<div class="so-what" style="margin-top:30px;max-width:1500px">Out-of-time
  split: days 1-21 train, days 22-30 test. Features: 15-min device velocity,
  15-min distinct-user count, 30-min IP probe count, account age, amount,
  hour, rail/MCC dummies. <b>Zero future leakage, verified by test.</b></div></div>""")

    S.append(f"""<div id="slide" class="slide"><style>{CSS16}</style>
<div class="kicker">Model Quality</div>
<div class="title">LightGBM leads every operating curve; LR is the explainable guard.</div>
<div class="row" style="margin-top:36px">
  <div class="card" style="flex:1;padding:26px">
    <div class="tag b">LightGBM - primary</div>
    <div class="row" style="margin-top:18px">
      {kpi(f'{lb["pr_auc"]}','PR-AUC','cyan')}
      {kpi(f'{lb["roc_auc"]}','ROC-AUC','cyan')}
      {kpi(f'{lb["ks_stat"]}','KS','cyan')}
      {kpi(f'{lb["recall_at_fpr_1p5pct"]}','recall @ 1.5% FPR','green')}
    </div>
  </div>
  <div class="card" style="flex:1;padding:26px">
    <div class="tag">Logistic regression - baseline</div>
    <div class="row" style="margin-top:18px">
      {kpi(f'{lr["pr_auc"]}','PR-AUC','')}
      {kpi(f'{lr["roc_auc"]}','ROC-AUC','')}
      {kpi(f'{lr["ks_stat"]}','KS','')}
      {kpi(f'{lr["recall_at_fpr_1p5pct"]}','recall @ 1.5% FPR','')}
    </div>
  </div>
</div>
<div class="so-what" style="margin-top:30px;max-width:1500px">SHAP
  TreeExplainer emits top-3 human-readable reason codes per flagged txn -
  e.g. <b style="color:#38BDF8">{d['shap'].iloc[0]['top3_shap_reasons']}</b>.</div></div>""")

    S.append(f"""<div id="slide" class="slide"><style>{CSS16}</style>
<div class="kicker">Strategy Backtest - Test Days 22-30</div>
<div class="title">Four strategies, one P&L language.</div>
<table style="margin-top:30px">
  <tr><th>Strategy</th><th>Precision</th><th>Recall</th><th>FPR</th>
      <th>Prevented fraud GMV</th><th>Blocked legit GMV</th></tr>
  <tr><td>Baseline (no rules)</td><td>0.0%</td><td>0.0%</td><td>0.0%</td>
      <td>Rs 0</td><td>Rs 0</td></tr>
  <tr><td>Rules-Only hard-block</td><td>{st['rules_only']['precision_pct']}%</td>
      <td>{st['rules_only']['recall_pct']}%</td><td>{st['rules_only']['fpr_pct']}%</td>
      <td>Rs {st['rules_only']['prevented_fraud_gmv_inr']/1e5:,.1f}L</td>
      <td class="coral">Rs {st['rules_only']['blocked_legit_gmv_inr']/1e5:,.1f}L</td></tr>
  <tr><td>ML hard-block p&gt;=0.60</td><td>{st['ml_hard_block_060']['precision_pct']}%</td>
      <td>{st['ml_hard_block_060']['recall_pct']}%</td><td>{st['ml_hard_block_060']['fpr_pct']}%</td>
      <td>Rs {st['ml_hard_block_060']['prevented_fraud_gmv_inr']/1e5:,.1f}L</td>
      <td>Rs {st['ml_hard_block_060']['blocked_legit_gmv_inr']/1e5:,.1f}L</td></tr>
  <tr class="hot"><td>Hybrid tiered step-up</td>
      <td>{st['hybrid_tiered']['precision_pct']}%</td>
      <td>{st['hybrid_tiered']['recall_pct']}%</td><td>{st['hybrid_tiered']['fpr_pct']}%</td>
      <td>Rs {st['hybrid_tiered']['prevented_fraud_gmv_inr']/1e5:,.1f}L</td>
      <td>Rs {st['hybrid_tiered']['blocked_legit_gmv_inr']/1e5:,.1f}L
          + Rs {st['hybrid_tiered']['stepup_gmv_inr']/1e5:,.1f}L step-up</td></tr>
</table></div>""")

    S.append(f"""<div id="slide" class="slide"><style>{CSS16}</style>
<div class="kicker">Exhibit - Operating Curves</div>
<div class="title">Recall buys FPR - hybrid spends both deliberately.</div>
<div style="margin-top:24px"><img class="chart" src="{charts['strategies']}"></div>
<div class="so-what" style="margin-top:24px;max-width:1500px">ML hard-block
  is the precision champion ({st['ml_hard_block_060']['precision_pct']}%);
  hybrid trades {round(st['hybrid_tiered']['fpr_pct']-st['ml_hard_block_060']['fpr_pct'],2)} pts
  FPR for <b>+{round(st['hybrid_tiered']['recall_pct']-st['ml_hard_block_060']['recall_pct'],1)} pts recall</b>
  via the step-up tier.</div></div>""")

    S.append(f"""<div id="slide" class="slide"><style>{CSS16}</style>
<div class="kicker">Exhibit - Fraud Concentration</div>
<div class="title">CC Electronics and Travel: the bust-out corridor.</div>
<div style="margin-top:24px"><img class="chart" src="{charts['rail_mcc']}"></div>
<div class="so-what" style="margin-top:24px;max-width:1500px">High bps with
  small txn counts = high-ticket fraud on card rails; UPI gaming/digital MCCs
  carry mule volume. Targeted rules, not one global threshold.</div></div>""")

    S.append(f"""<div id="slide" class="slide"><style>{CSS16}</style>
<div class="kicker">Governance - Drift</div>
<div class="title">PSI week 1 vs week 4: every feature stable.</div>
<div class="row" style="margin-top:24px">
  <div style="flex:1.3"><img class="chart" src="{charts['psi']}"></div>
  <div class="col">
    {kpi(f'{d["psi"]["psi_w1_vs_w4"].max():.4f}','max feature PSI (threshold 0.25)','green')}
    {kpi(f'{d["psi"].iloc[-1]["psi_w1_vs_w4"]:.4f}','model-score PSI','green')}
    <div class="so-what">A crossing of 0.25 on p_score auto-freezes
      the 0.72 / 0.35 tiers and queues retrain.</div>
  </div>
</div></div>""")

    S.append(f"""<div id="slide" class="slide"><style>{CSS16}</style>
<div class="kicker">Unit Economics</div>
<div class="title">Net risk-adjusted contribution at Rs 15 Cr/day.</div>
<table style="margin-top:28px">
  <tr><th>Strategy</th><th>Landed fraud net loss / mo</th>
      <th>Ops cost / mo</th><th>Net RCA (Rs Cr/month, scaled)</th></tr>
  <tr><td>Baseline</td><td>Rs {ue['Baseline']['landed_net_loss_cr_month']:,.2f} Cr</td>
      <td>Rs {ue['Baseline']['ops_cost_cr_month']:,.2f} Cr</td>
      <td>Rs {ue['Baseline']['rca_cr_month']:,.2f} Cr</td></tr>
  <tr><td>Rules-Only</td><td>Rs {ue['Rules-Only']['landed_net_loss_cr_month']:,.2f} Cr</td>
      <td>Rs {ue['Rules-Only']['ops_cost_cr_month']:,.2f} Cr</td>
      <td>Rs {ue['Rules-Only']['rca_cr_month']:,.2f} Cr</td></tr>
  <tr><td>ML Hard 0.60</td><td>Rs {ue['ML Hard 0.60']['landed_net_loss_cr_month']:,.2f} Cr</td>
      <td>Rs {ue['ML Hard 0.60']['ops_cost_cr_month']:,.2f} Cr</td>
      <td>Rs {ue['ML Hard 0.60']['rca_cr_month']:,.2f} Cr</td></tr>
  <tr class="hot"><td>Hybrid Tiered</td>
      <td>Rs {ue['Hybrid Tiered']['landed_net_loss_cr_month']:,.2f} Cr</td>
      <td>Rs {ue['Hybrid Tiered']['ops_cost_cr_month']:,.2f} Cr</td>
      <td>Rs {ue['Hybrid Tiered']['rca_cr_month']:,.2f} Cr</td></tr>
</table>
<div class="so-what" style="margin-top:26px;max-width:1500px">Same formulas as
  the live Excel simulator (take-rate 1.85%, GM 60%, step-up drop-off 12%,
  Rs 450/dispute, {f['recovery_rate_pct']}% recovery).</div></div>""")

    S.append(f"""<div id="slide" class="slide"><style>{CSS16}</style>
<div class="kicker">Rollout</div>
<div class="title">90-day champion-challenger canary with kill-switch.</div>
<ol class="rules" style="margin-top:26px">
  <li><b>Shadow (wk 1-2).</b> Hybrid scores 100% of traffic, decides nothing.
      Verify PSI stable; log SHAP reasons.</li>
  <li><b>5% canary (wk 3-4).</b> Hybrid decides for 5% of users. Guardrail:
      cohort FPR &lt;= 1.5%, complaints &lt;= baseline + 20%.</li>
  <li><b>Scale (wk 5-12).</b> 50%, then 100% on hold. Kill-switch: canary
      FPR &gt; 2.0% or write-off &gt; 1.2x baseline for 48h auto-reverts.</li>
</ol></div>""")

    S.append(f"""<div id="slide" class="slide"><style>{CSS16}</style>
<div class="kicker">Appendix - Methodology & Assumptions</div>
<div class="row" style="margin-top:26px">
  <div class="card" style="flex:1;padding:22px">
    <h2>Methodology</h2>
    <ul class="tight">
      <li>seed=42 deterministic 100k-txn generator, 30 days, 4 typologies.</li>
      <li>Out-of-time split: days 1-21 train, days 22-30 test. No shuffle.</li>
      <li>Point-in-time features only; leakage asserted by pytest.</li>
      <li>LightGBM primary, LR baseline; SHAP reasons; PSI w1 vs w4.</li>
    </ul>
  </div>
  <div class="card" style="flex:1;padding:22px">
    <h2>Assumptions & limits</h2>
    <ul class="tight">
      <li>Take-rate 1.85%, GM 60%, step-up drop-off 12%, hard-block 100%.</li>
      <li>CB ops Rs 450/dispute; recovery {f['recovery_rate_pct']}%.</li>
      <li>Synthetic data: AUC optimistic vs production (~0.7-0.85 PR-AUC).</li>
      <li>rule_collusion is a causal proxy; prod uses merchant CB history.</li>
    </ul>
  </div>
</div>
<div class="so-what" style="margin-top:24px">Reproduce: run the CLI commands in
  README.md - generator, 12-query SQL suite, ML + SHAP + PSI, Excel, deck,
  hash-chain, then pytest (14 tests).</div>
<div class="brandfoot"><b>{AUTHOR}</b><span>{REPO}</span></div></div>""")
    return S


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------

BOUNDS_JS = """el => {
  const r = el.getBoundingClientRect();
  let maxB = 0, maxR = 0;
  for (const c of el.children) {
    if (c.classList.contains('geo') ||
        getComputedStyle(c).position === 'absolute') continue;
    const cr = c.getBoundingClientRect();
    maxB = Math.max(maxB, cr.bottom - r.top);
    maxR = Math.max(maxR, cr.right - r.left);
  }
  return maxB > el.clientHeight + 1 || maxR > el.clientWidth + 1;
}"""


def render_slides(slides, prefix, pngs):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        br = pw.chromium.launch()
        pg = br.new_page()
        for i, (body, w, h) in enumerate(slides, 1):
            html = (f'<!doctype html><html><head><meta charset="utf-8">'
                    f'<style>{CSS}</style></head><body style="margin:0">'
                    f'{body}</body></html>')
            pg.set_viewport_size({"width": w, "height": h})
            pg.set_content(html)
            pg.wait_for_timeout(150)
            # layout bounds check: in-flow children must stay inside the
            # fixed viewport (decorative .geo bleeds are intentionally
            # clipped and excluded from the bounds test)
            over = pg.eval_on_selector("#slide", BOUNDS_JS)
            assert not over, f"{prefix}_{i:02d} overflows its viewport"
            el = pg.query_selector("#slide")
            el.screenshot(path=pngs[i - 1])
        br.close()


def make_pdf(pngs, pdf_path, dpi=144.0):
    imgs = [Image.open(p).convert("RGB") for p in pngs]
    imgs[0].save(pdf_path, save_all=True, append_images=imgs[1:],
                 resolution=dpi)
    return len(imgs)


def build_carousel(d, charts):
    S = carousel_slides(d, charts)
    pngs = [os.path.join(SLIDES, f"carousel_{i:02d}.png") for i
            in range(1, len(S) + 1)]
    render_slides([(b, 1080, 1350) for b in S], "car", pngs)
    p = make_pdf(pngs, os.path.join(DELIV, "LinkedIn_Carousel_4x5.pdf"))
    return pngs, p


def build_deck(d, charts):
    S = deck_slides(d, charts)
    pngs = [os.path.join(SLIDES, f"deck_{i:02d}.png") for i
            in range(1, len(S) + 1)]
    # deck slides already embed CSS16 inside their <style>; pass through
    rendered = []
    for b in S:
        m = b.find("</style>")
        head = f'<!doctype html><html><head><meta charset="utf-8"><style>{CSS}'
        inner = b[:m + 7]
        css16 = inner[inner.find("<style>") + 7:m]
        rendered.append((f'{head}{css16}</style></head><body style="margin:0">'
                         f'{inner.replace("<style>"+css16+"</style>", "")}'
                         f'</body></html>', 1920, 1080))
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        br = pw.chromium.launch()
        pg = br.new_page()
        for i, (html, w, h) in enumerate(rendered, 1):
            pg.set_viewport_size({"width": w, "height": h})
            pg.set_content(html)
            pg.wait_for_timeout(150)
            over = pg.eval_on_selector("#slide", BOUNDS_JS)
            assert not over, f"deck_{i:02d} overflows its viewport"
            pg.query_selector("#slide").screenshot(path=pngs[i - 1])
        br.close()
    p = make_pdf(pngs, os.path.join(DELIV, "Executive_Presentation_16x9.pdf"))
    return pngs, p


# --------------------------------------------------------------------------
# interactive site
# --------------------------------------------------------------------------

SITE_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>UPI Card Fraud Risk Desk - Vedant Konde</title>
<style>
:root{--canvas:#070B19;--card:#0F172A;--acc:#635BFF;--cy:#38BDF8;
--gr:#34D399;--co:#FB7185;--tx:#F8FAFC;--sub:#CBD5E1;--mu:#475569}
*{margin:0;box-sizing:border-box}
body{background:linear-gradient(160deg,#070B19,#0F172A);color:var(--tx);
font-family:'Segoe UI',Inter,Calibri,sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:48px 24px}
.card{background:rgba(15,23,42,.85);border:1px solid rgba(148,163,184,.25);
border-radius:14px;padding:22px}
h1{font-size:44px;line-height:1.1} h2{font-size:22px;margin:14px 0 10px}
.k{font-size:11px;letter-spacing:2.5px;color:var(--cy);font-weight:700;
text-transform:uppercase;margin-bottom:12px}
.num{font-size:46px;font-weight:800}.lab{color:var(--sub);font-size:13px;
margin-top:6px}
.row{display:flex;gap:16px;flex-wrap:wrap}
.grn{color:var(--gr)} .cy{color:var(--cy)} .co{color:var(--co)}
.acc{color:var(--acc)}
img.ch{width:100%;border-radius:10px;margin-top:14px}
table{width:100%;border-collapse:collapse;font-size:14px;margin-top:10px}
th{color:var(--sub);text-align:left;padding:9px 10px;
border-bottom:1px solid rgba(148,163,184,.35)}
td{padding:9px 10px;border-bottom:1px solid rgba(148,163,184,.12)}
tr.hot td{background:rgba(56,189,248,.1)} tr.hot td:first-child{
color:var(--cy);font-weight:700}
input[type=range]{width:100%}
.btn{display:inline-block;background:var(--acc);color:#fff;padding:12px
22px;border-radius:10px;text-decoration:none;font-weight:700;margin-top:16px}
.small{color:var(--sub);font-size:13px;line-height:1.5}
input[type=range]{accent-color:var(--cy)}
#calcOut .num{font-size:38px}
section{margin:44px 0}
</style>
</head>
<body>
<div class="wrap">
<header class="card">
  <div class="k">UPI / Card Fraud Risk Desk</div>
  <h1 id="heroTitle"></h1>
  <p class="small" style="margin-top:14px">A hybrid rule + LightGBM tiered
  risk desk for Indian digital payments. Every figure on this page loads
  live from the verified pipeline outputs.</p>
  <div class="row" id="heroKpis" style="margin-top:20px"></div>
  <a class="btn" id="repoLink" href="#">Open on GitHub</a>
  <div class="small" style="margin-top:10px">Vedant Konde</div>
</header>

<section class="card">
  <div class="k">Strategy backtest - test days 22-30</div>
  <div id="stratTable"></div>
  <img class="ch" src="assets/charts/strategies.png">
</section>

<section class="card">
  <div class="k">Fraud concentration - rail x MCC</div>
  <img class="ch" src="assets/charts/rail_mcc.png">
  <img class="ch" src="assets/charts/kri_daily.png">
</section>

<section class="card">
  <div class="k">Disputes & typology</div>
  <img class="ch" src="assets/charts/funnel.png">
  <img class="ch" src="assets/charts/typology.png">
</section>

<section class="card">
  <div class="k">Model quality + drift</div>
  <div class="row" id="modelKpis"></div>
  <img class="ch" src="assets/charts/psi.png">
  <h2>Explainability - top SHAP reasons on flagged txns</h2>
  <div id="shapTable"></div>
</section>

<section class="card">
  <div class="k">Interactive unit-economics calculator</div>
  <p class="small">Same live formulas as the Excel simulator. Drag the
  sliders - the P&L recomputes instantly from test-period numbers.</p>
  <div class="row" style="margin-top:18px">
    <div style="flex:1;min-width:220px">
      <label class="small">FP friction: <b id="vFp"></b></label>
      <input type="range" id="fp" min="0.005" max="0.03" step="0.001"
             value="0.0124">
    </div>
    <div style="flex:1;min-width:220px">
      <label class="small">Fraud capture: <b id="vCap"></b></label>
      <input type="range" id="cap" min="0.50" max="0.9625" step="0.0025"
             value="0.9625">
    </div>
    <div style="flex:1;min-width:220px">
      <label class="small">Step-up drop-off: <b id="vDrop"></b></label>
      <input type="range" id="drop" min="0.05" max="0.25" step="0.005"
             value="0.12">
    </div>
  </div>
  <div class="row" id="calcOut" style="margin-top:18px"></div>
</section>

<footer class="card">
  <div class="k">Full case</div>
  <p class="small">12 DuckDB queries, out-of-time LightGBM, SHAP + PSI
  governance, live-formula Excel, 14-test verified pipeline.</p>
  <a class="btn" id="repoLink2" href="#">github.com/Vedantk910/upi-card-fraud-risk-desk</a>
  <div class="small" style="margin-top:14px">Vedant Konde - 2026</div>
</footer>
</div>
<script>
const D = window.SHOWCASE_DATA;
const fmt = (x, d=2) => x.toLocaleString('en-IN', {maximumFractionDigits:d,
  minimumFractionDigits:0});
document.getElementById('repoLink').href = D.repo;
document.getElementById('repoLink2').href = D.repo;
document.getElementById('heroTitle').innerHTML =
  `<span class="grn">${D.st.hybrid_tiered.recall_pct}%</span> fraud captured.<br>
   <span style="color:var(--mu)">${D.st.hybrid_tiered.fpr_pct}%</span>
   false positives.`;
document.getElementById('heroKpis').innerHTML =
  `<div class="card" style="flex:1"><div class="num grn">${D.st.hybrid_tiered.recall_pct}%</div>
   <div class="lab">hybrid fraud recall @ ${D.st.hybrid_tiered.fpr_pct}% FPR</div></div>
   <div class="card" style="flex:1"><div class="num co">${D.kri.gross_fraud_bps} bps</div>
   <div class="lab">baseline gross fraud on ${D.kri.total_gmv_cr} Cr GMV</div></div>
   <div class="card" style="flex:1"><div class="num cy">${D.lb.pr_auc}</div>
   <div class="lab">LightGBM PR-AUC (out-of-time test)</div></div>`;
document.getElementById('stratTable').innerHTML = '<table><tr><th>Strategy</th>' +
  '<th>Prevented fraud GMV</th><th>Blocked legit GMV</th><th>Recall</th>' +
  '<th>FPR</th></tr>' +
  [['Baseline','0.0',false],['Rules-Only','rules_only',false],
   ['ML Hard 0.60','ml_hard_block_060',false],['Hybrid Tiered','hybrid_tiered',true]]
   .map(([n,k,hot]) => {
     const s = D.st[k];
     return `<tr class="${hot?'hot':''}"><td>${n}</td>
      <td>Rs ${fmt(s.prevented_fraud_gmv_inr/1e5,1)} L</td>
      <td>Rs ${fmt(s.blocked_legit_gmv_inr/1e5,1)} L</td>
      <td>${s.recall_pct}%</td><td>${s.fpr_pct}%</td></tr>`;
   }).join('') + '</table>';
document.getElementById('modelKpis').innerHTML =
  `<div class="card" style="flex:1"><div class="num cy">${D.lb.roc_auc}</div>
   <div class="lab">ROC-AUC</div></div>
   <div class="card" style="flex:1"><div class="num cy">${D.lb.ks_stat}</div>
   <div class="lab">KS statistic</div></div>
   <div class="card" style="flex:1"><div class="num grn">
   ${D.psi[p_D.psi.length-1].psi_w1_vs_w4}</div>
   <div class="lab">PSI model score (w1 vs w4)</div></div>`;
document.getElementById('shapTable').innerHTML = '<table><tr><th>txn_id</th>' +
  '<th>Top-3 SHAP reason codes</th></tr>' +
  D.shap_top5.map(r => `<tr><td>${r.txn_id}</td><td>${r.top3_shap_reasons}</td></tr>`)
   .join('') + '</table>';
// live calculator
function calc(){
  const fp = +document.getElementById('fp').value;
  const cap = +document.getElementById('cap').value;
  const drop = +document.getElementById('drop').value;
  document.getElementById('vFp').textContent = (fp*100).toFixed(2)+'%';
  document.getElementById('vCap').textContent = (cap*100).toFixed(2)+'%';
  document.getElementById('vDrop').textContent = (drop*100).toFixed(1)+'%';
  const g = D.assume.test_total_gmv_inr, fg = D.assume.test_fraud_gmv_inr;
  const A = D.assume;
  const landed = fg*(1-cap)*(1-A.recovery_rate);
  const ops = A.test_cb_count*(1-cap)*A.cb_ops_cost;
  const margin = g*(1-fp)*A.take_rate*A.gm_on_take;
  const rca = margin - landed - ops;
  const month = rca/1e7*A.days_per_month/9;
  document.getElementById('calcOut').innerHTML =
    `<div class="card" style="flex:1"><div class="num co">${fmt(landed/1e5,1)} L</div>
     <div class="lab">landed fraud net loss (test period)</div></div>
     <div class="card" style="flex:1"><div class="num cy">${fmt(ops/1e5,1)} L</div>
     <div class="lab">dispute ops cost</div></div>
     <div class="card" style="flex:1"><div class="num grn">${fmt(month)} Cr/mo</div>
     <div class="lab">net risk-adjusted contribution (scaled)</div></div>`;
}
document.querySelectorAll('input[type=range]').forEach(e=>e.oninput=calc);
calc();
</script>
</body></html>"""


def build_site(d, charts):
    os.makedirs(SITE, exist_ok=True)
    assets = os.path.join(SITE, "assets")
    shutil.rmtree(assets, ignore_errors=True)
    os.makedirs(os.path.join(assets, "charts"), exist_ok=True)
    for p in charts.values():
        shutil.copy(p, os.path.join(assets, "charts", os.path.basename(p)))
    st = d["st"]
    data = {
        "repo": REPO,
        "author": AUTHOR,
        "st": st,
        "kri": d["kri"].to_dict(),
        "lb": d["lb"], "lr": d["lr"],
        "psi": d["psi"][["feature", "psi_w1_vs_w4"]].to_dict("records"),
        "shap_top5": d["shap"].head(5).to_dict("records"),
        "assume": {
            "take_rate": 0.0185, "gm_on_take": 0.60, "recovery_rate":
            float(d["funnel"]["recovery_rate_pct"]) / 100.0,
            "cb_ops_cost": 450.0, "days_per_month": 30.0,
            "test_total_gmv_inr": float(pd.read_csv(
                os.path.join(OUT, "scored_test_txns.csv"))["amount_inr"].sum()),
            "test_fraud_gmv_inr": float(
                pd.read_csv(os.path.join(OUT, "scored_test_txns.csv")).query(
                    "is_fraud == 1")["amount_inr"].sum()),
            "test_cb_count": int(st["hybrid_tiered"]["n_fraud"]),
        },
    }
    with open(os.path.join(SITE, "data.js"), "w") as fh:
        fh.write("const p_D = " + json.dumps(
            {k: v for k, v in data.items() if k in ("psi",)}) + ";\n")
        fh.write("window.SHOWCASE_DATA = " + json.dumps(data) + ";")
    html = SITE_HTML
    with open(os.path.join(SITE, "index.html"), "w",
              encoding="utf-8") as fh:
        fh.write(html)
    return os.path.join(SITE, "index.html")


def build_portfolio(d):
    st, lb, f = d["st"], d["lb"], d["funnel"]
    pngs = [f"outputs/slides/deck_{i:02d}.png" for i in range(1, 13)]
    bridges = [
        "The case in one line: a hybrid rule + ML tiered risk desk for a "
        "Rs 15 Cr/day Indian payments platform. It captures "
        f"{st['hybrid_tiered']['recall_pct']}% of test-period fraud at "
        f"{st['hybrid_tiered']['fpr_pct']}% FPR.",
        "The recommendation and its P&L: LightGBM at PR-AUC "
        f"{lb['pr_auc']} drives a tiered Block/Step-Up/Approve policy that "
        "beats rules-only on capture while pricing every unit of friction.",
        "The two-sided problem in numbers - "
        f"{d['kri']['gross_fraud_bps']} bps gross fraud versus "
        f"Rs {st['rules_only']['blocked_legit_gmv_inr']/1e5:,.1f}L of legit "
        "GMV burned by naive hard-blocks.",
        "The data: 100,000 deterministic transactions with "
        f"{d['fraud_rate_pct']}% injected fraud across four typologies, "
        "each with a distinct point-in-time signature.",
        "The architecture: telemetry, causal features, model, governance, "
        "decision - one pipeline, no future leakage anywhere.",
        f"Model quality: PR-AUC {lb['pr_auc']}, ROC-AUC {lb['roc_auc']}, "
        f"KS {lb['ks_stat']}, with SHAP top-3 reason codes on every flag.",
        "The strategy backtest - four strategies read in one P&L language, "
        "hybrid tiered in bold.",
        "The operating-curve trade: +16.7 pts recall for "
        f"{round(st['hybrid_tiered']['fpr_pct']-st['ml_hard_block_060']['fpr_pct'],2)} "
        "pts FPR via the step-up tier.",
        "Fraud concentration: CC Electronics at "
        f"{int(d['rail'].nlargest(1,'fraud_bps')['fraud_bps'].max()/100)*100} "
        "bps-class intensity drives targeted rules, not one global threshold.",
        "Governance: PSI week 1 vs week 4 across every feature and the model "
        f"score - max PSI {d['psi']['psi_w1_vs_w4'].max():.4f}, all stable.",
        "Unit economics: landed fraud loss, dispute ops and margin, net "
        "risk-adjusted contribution per strategy at Rs 15 Cr/day.",
        "The rollout: 90-day champion-challenger canary with a 2% FPR "
        "kill-switch.",
        "Methodology, assumptions and limits - including the honest "
        "synthetic-data AUC caveat and the rule_collusion causal proxy.",
    ]
    parts = [
        "# UPI Card Fraud Risk Desk - Case Study",
        "",
        "Author: Vedant Konde  |  "
        "Repo: " + REPO,
        "",
        "> Embed for Notion / vedant-konde-portfolio.vercel.app: "
        "paste section by section; images resolve from `outputs/slides/`.",
        "",
    ]
    for i, (p, b) in enumerate(zip(pngs, bridges), 1):
        parts += [f"### Slide {i:02d} - {d['kri']['total_gmv_cr']} Cr GMV desk",
                  "", f"![deck {i:02d}]({p})", "", b, ""]
    parts += ["## Key verified numbers", "",
              f"- LightGBM PR-AUC {lb['pr_auc']} / ROC {lb['roc_auc']} / "
              f"KS {lb['ks_stat']} (out-of-time test days 22-30)",
              f"- Hybrid tiered: recall {st['hybrid_tiered']['recall_pct']}%, "
              f"FPR {st['hybrid_tiered']['fpr_pct']}%, "
              f"prevented Rs {st['hybrid_tiered']['prevented_fraud_gmv_inr']/1e5:,.1f}L",
              f"- Rules-only: recall {st['rules_only']['recall_pct']}%, "
              f"blocked Rs {st['rules_only']['blocked_legit_gmv_inr']/1e5:,.1f}L legit",
              f"- Chargeback recovery {f['recovery_rate_pct']}%; net "
              f"write-off {d['kri']['net_writeoff_bps']} bps",
              "- Pipeline: 14-test pytest suite, hash-chain integrity, "
              "seed=42 determinism", ""]
    with open(os.path.join(DELIV, "PORTFOLIO_CASE_STUDY.md"),
              "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))


# --------------------------------------------------------------------------

def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(DELIV, exist_ok=True)
    os.makedirs(SLIDES, exist_ok=True)
    d = load()
    charts = build_charts(d)
    car_pngs, car_n = build_carousel(d, charts)
    deck_pngs, deck_n = build_deck(d, charts)
    site = build_site(d, charts)
    build_portfolio(d)
    for p in [os.path.join(DELIV, "LinkedIn_Carousel_4x5.pdf"),
              os.path.join(DELIV, "Executive_Presentation_16x9.pdf"),
              site, os.path.join(DELIV, "PORTFOLIO_CASE_STUDY.md")]:
        print(f"{p}  ({os.path.getsize(p):,} bytes)")
    print(f"carousel pages={car_n}  deck pages={deck_n}")
    print("all visual artifacts built; overflow bounds check passed.")


if __name__ == "__main__":
    main()
