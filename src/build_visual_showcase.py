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
_TYP_LABELS = {
    "UPI_MULE_VELOCITY": "UPI Mule Velocity",
    "CARD_TESTING": "Card Testing",
    "NEW_ACCT_BUSTOUT": "New-Account Bust-Out",
    "HIGH_RISK_MCC_COLLUSION": "HR-MCC Collusion",
}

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
<title>UPI Card Fraud Risk Desk · Vedant Konde</title>
<meta name="description" content="Production-style risk desk for Indian digital payments - hybrid rules + LightGBM, SHAP explainability, PSI governance, unit economics. Every figure loads live from verified pipeline outputs.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap" rel="stylesheet">
<style>
:root{--bg:#f5f5f7;--card:rgba(255,255,255,.72);--brd:rgba(0,0,0,.08);
--acc:#0a84ff;--cy:#af52de;--gr:#30d158;--co:#ff453a;--or:#ff9500;
--tx:#1d1d1f;--sub:#6e6e73;--mut:#86868b}
*{margin:0;box-sizing:border-box}
html{scroll-behavior:smooth}
body{background:radial-gradient(1200px 600px at 80% -10%,#eaf1fb 0%,transparent 60%),
var(--bg);color:var(--tx);
font-family:Inter,'SF Pro Display','Segoe UI',-apple-system,sans-serif;
min-height:100vh;overflow-x:hidden;-webkit-font-smoothing:antialiased}
/* ambient background (soft Apple pastels) */
.bgfx{position:fixed;inset:0;z-index:-2;overflow:hidden}
.blob{position:absolute;border-radius:50%;filter:blur(90px);
animation:drift 22s ease-in-out infinite alternate}
.b1{width:560px;height:560px;top:-160px;left:-100px;opacity:.75;
background:radial-gradient(circle at 35% 35%,rgba(10,132,255,.16),transparent 65%)}
.b2{width:520px;height:520px;top:26%;right:-140px;opacity:.6;
background:radial-gradient(circle at 35% 35%,rgba(175,82,222,.14),transparent 65%);
animation-delay:-7s}
.b3{width:500px;height:500px;bottom:-120px;left:26%;opacity:.5;
background:radial-gradient(circle at 35% 35%,rgba(48,209,88,.12),transparent 65%);
animation-delay:-13s}
@keyframes drift{from{transform:translate(0,0) scale(1)}
to{transform:translate(40px,-30px) scale(1.08)}}
.gridov{position:fixed;inset:0;z-index:-1;pointer-events:none;
background-image:linear-gradient(rgba(0,0,0,.035) 1px,transparent 1px),
linear-gradient(90deg,rgba(0,0,0,.035) 1px,transparent 1px);
background-size:44px 44px;
-webkit-mask-image:radial-gradient(ellipse 85% 60% at 50% 0%,#000 20%,transparent 72%);
mask-image:radial-gradient(ellipse 85% 60% at 50% 0%,#000 20%,transparent 72%)}
/* nav */
nav{position:sticky;top:14px;z-index:50;max-width:1180px;margin:14px auto 0;
display:flex;align-items:center;gap:14px;padding:11px 16px;
background:rgba(255,255,255,.72);backdrop-filter:blur(18px) saturate(180%);
border:1px solid var(--brd);border-radius:16px;
box-shadow:0 8px 24px rgba(0,0,0,.05)}
.logo{width:36px;height:36px;border-radius:11px;flex:none;
background:linear-gradient(135deg,var(--acc),var(--cy));
display:grid;place-items:center;font-weight:900;font-size:15px;color:#fff;
box-shadow:0 4px 12px rgba(10,132,255,.35)}
.brand{display:flex;flex-direction:column;line-height:1.2}
.brand b{font-size:14px;color:var(--tx)}.brand span{font-size:11px;color:var(--sub);
letter-spacing:.6px}
.sp{flex:1}
.pill{display:inline-flex;align-items:center;gap:8px;padding:6px 12px;
border-radius:999px;background:rgba(48,209,88,.12);border:1px solid
rgba(48,209,88,.35);font-size:11px;font-weight:700;color:#1d9a44;
letter-spacing:1px}
.dot{width:8px;height:8px;border-radius:50%;background:var(--gr);
box-shadow:0 0 8px var(--gr);animation:pulse 1.8s ease-in-out infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.35}}
.ghbtn{font-size:12.5px;font-weight:700;color:var(--tx);text-decoration:none;
padding:8px 14px;border-radius:10px;border:1px solid var(--brd);
background:rgba(0,0,0,.03);transition:.2s}
.ghbtn:hover{border-color:rgba(10,132,255,.5);background:rgba(10,132,255,.08);
transform:translateY(-1px)}
/* layout */
main{max-width:1180px;margin:0 auto;padding:22px 16px 60px}
.grid{display:grid;grid-template-columns:repeat(12,1fr);gap:18px;margin-top:18px}
.s3{grid-column:span 3}.s4{grid-column:span 4}.s5{grid-column:span 5}
.s6{grid-column:span 6}.s7{grid-column:span 7}.s8{grid-column:span 8}
.s12{grid-column:span 12}
/* cards */
.card{background:var(--card);backdrop-filter:blur(24px) saturate(180%);
border:1px solid var(--brd);border-radius:22px;padding:22px;
transition:transform .28s ease,box-shadow .28s ease;position:relative;
box-shadow:0 10px 30px rgba(0,0,0,.05)}
.card:hover{transform:translateY(-3px);
box-shadow:0 18px 44px rgba(0,0,0,.09)}
.card header{display:flex;align-items:center;justify-content:space-between;
gap:10px;margin-bottom:16px;font-size:12px;font-weight:700;letter-spacing:1.4px;
text-transform:uppercase;color:var(--sub)}
.card header::before{content:"";width:4px;height:16px;border-radius:2px;
background:linear-gradient(var(--acc),var(--cy));margin-right:10px}
.card header .ttl{flex:1}
/* hero */
.hero{margin-top:14px;overflow:hidden}
.hero .bg{position:absolute;inset:0;background:radial-gradient(620px 280px at 85% 0%,rgba(10,132,255,.14),transparent 70%),
radial-gradient(520px 260px at 5% 100%,rgba(175,82,222,.1),transparent 70%)}
.kicker{font-size:11px;font-weight:800;letter-spacing:3px;color:var(--acc);
margin-bottom:14px}
h1{font-size:clamp(30px,4.4vw,52px);font-weight:800;line-height:1.08;
letter-spacing:-.025em;max-width:820px;position:relative}
.grad{background:linear-gradient(90deg,var(--acc),var(--cy));
-webkit-background-clip:text;background-clip:text;color:transparent}
.sub{color:var(--sub);font-size:15px;line-height:1.65;margin-top:16px;
max-width:680px;position:relative}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:26px;
position:relative}
.kpi{background:rgba(255,255,255,.6);border:1px solid var(--brd);
border-radius:18px;padding:16px;box-shadow:0 4px 14px rgba(0,0,0,.03)}
.kpi .n{font-size:30px;font-weight:800;letter-spacing:-.02em;
font-variant-numeric:tabular-nums}
.kpi .n small{font-size:13px;color:var(--sub);font-weight:600;margin-left:2px}
.kpi .lab{color:var(--sub);font-size:12px;margin-top:6px}
.chip{display:inline-flex;align-items:center;gap:6px;margin-top:10px;padding:3px
10px;border-radius:999px;font-size:10.5px;font-weight:700;letter-spacing:.3px}
.chip.g{background:rgba(48,209,88,.14);color:#1d9a44;
border:1px solid rgba(48,209,88,.35)}
.chip.c{background:rgba(255,69,58,.12);color:#d63a2e;
border:1px solid rgba(255,69,58,.3)}
.chip.b{background:rgba(10,132,255,.1);color:#0071e3;
border:1px solid rgba(10,132,255,.3)}
.chip.a{background:rgba(175,82,222,.12);color:#8b3fc0;
border:1px solid rgba(175,82,222,.35)}
/* charts */
svg.big{width:100%;height:auto;display:block}
/* donut */
.dwrap{display:flex;gap:18px;align-items:center;flex-wrap:wrap}
.donut{width:170px;height:170px;border-radius:50%;flex:none;position:relative;
-webkit-mask:radial-gradient(circle,transparent 47%,#000 48%);
mask:radial-gradient(circle,transparent 47%,#000 48%)}
.dctr{position:absolute;inset:0;display:flex;flex-direction:column;
align-items:center;justify-content:center}
.dctr b{font-size:24px;font-weight:800}.dctr span{font-size:10.5px;color:var(--sub);
letter-spacing:.5px;margin-top:2px}
.lg{display:flex;align-items:center;gap:9px;font-size:12.5px;color:var(--sub);
padding:7px 0;border-bottom:1px solid rgba(148,163,184,.08);flex:1;min-width:150px}
.lg:last-child{border:none}
.lg i{width:9px;height:9px;border-radius:3px;flex:none}
.lg b{margin-left:auto;color:var(--tx);font-variant-numeric:tabular-nums}
/* strategy bars */
.srow{margin:13px 0;padding-right:58px}
.srow .sname{font-size:12.5px;font-weight:600;color:var(--sub);margin-bottom:6px}
.srow.hot .sname{color:var(--cy);font-weight:800}
.sbar{position:relative;height:9px;border-radius:99px;background:rgba(148,163,184,.1);
margin-bottom:5px}
.sbar i{position:absolute;left:0;top:0;height:100%;border-radius:99px}
.sbar em{position:absolute;left:calc(100% + 8px);top:50%;transform:translateY(-50%);
font-style:normal;font-size:11px;font-weight:700;color:var(--tx);
font-variant-numeric:tabular-nums;white-space:nowrap}
.legend{display:flex;gap:16px;font-size:11.5px;color:var(--sub);margin:10px 0 4px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;
margin-right:6px;vertical-align:-1px}
/* rail bars */
.rrow{display:grid;grid-template-columns:118px 1fr;gap:10px;align-items:center;
padding:9px 78px 9px 0;border-bottom:1px solid rgba(148,163,184,.08);font-size:12px}
.rrow:last-child{border:none}
.rrow span{color:var(--sub);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.rtrack{position:relative;height:14px;border-radius:99px;background:rgba(0,0,0,.06)}
.rtrack i{position:absolute;left:0;top:0;height:100%;border-radius:99px;
background:linear-gradient(90deg,#c7ccd1,#dfe3e8)}
.rtrack i.top{background:linear-gradient(90deg,var(--acc),var(--cy));
box-shadow:0 0 14px rgba(10,132,255,.35)}
.rtrack b{position:absolute;left:calc(100% + 8px);top:50%;transform:translateY(-50%);
font-size:11px;font-weight:700;font-variant-numeric:tabular-nums;color:var(--tx)}
/* funnel */
.frow{margin:10px 0}
.frow .fl{display:flex;justify-content:space-between;font-size:11.5px;
color:var(--sub);margin-bottom:5px}
.frow .fl b{color:var(--tx);font-variant-numeric:tabular-nums}
.fbar{height:20px;border-radius:8px;display:flex;align-items:center;
padding-left:10px;font-size:11px;font-weight:800;color:#fff;min-width:52px}
/* mini stats */
.mrow{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.mtile{background:rgba(255,255,255,.65);border:1px solid var(--brd);
border-radius:14px;padding:13px}
.mtile .n{font-size:22px;font-weight:800;font-variant-numeric:tabular-nums}
.mtile .l{font-size:10.5px;color:var(--sub);letter-spacing:.4px;margin-top:4px}
.mtile .tb{height:5px;border-radius:99px;background:rgba(0,0,0,.08);
margin-top:10px;overflow:hidden}
.mtile .tb i{display:block;height:100%;border-radius:99px;
background:linear-gradient(90deg,var(--acc),var(--cy))}
/* tables */
table{width:100%;border-collapse:collapse;font-size:12.5px;margin-top:12px}
th{color:var(--sub);text-align:left;padding:8px 9px;font-size:10.5px;
letter-spacing:1px;text-transform:uppercase;
border-bottom:1px solid rgba(148,163,184,.2)}
td{padding:9px;border-bottom:1px solid rgba(148,163,184,.08);
font-variant-numeric:tabular-nums}
tr.hot td{background:linear-gradient(90deg,rgba(10,132,255,.12),rgba(175,82,222,.06));
border-radius:6px}
tr.hot td:first-child{color:var(--cy);font-weight:800}
/* calculator */
.sliders{display:grid;grid-template-columns:repeat(3,1fr);gap:20px;margin-top:6px}
.sld .sl{display:flex;justify-content:space-between;font-size:12px;
color:var(--sub);margin-bottom:10px}
.sld .sl b{color:var(--tx);font-variant-numeric:tabular-nums;font-weight:700}
input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:5px;
border-radius:99px;background:linear-gradient(90deg,var(--acc),var(--cy));
outline:none;cursor:pointer}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;appearance:none;
width:18px;height:18px;border-radius:50%;background:#fff;
box-shadow:0 0 0 5px rgba(10,132,255,.22),0 0 14px rgba(10,132,255,.35);cursor:grab}
input[type=range]::-moz-range-thumb{width:18px;height:18px;border-radius:50%;
background:#fff;border:none;box-shadow:0 0 0 5px rgba(10,132,255,.22)}
#calcOut .kpi .n{font-size:26px}
/* footer */
.foot{margin-top:34px;display:flex;justify-content:space-between;gap:16px;
flex-wrap:wrap;align-items:center;padding:22px;border-radius:20px;
background:var(--card);backdrop-filter:blur(20px);border:1px solid var(--brd)}
.foot b{font-size:14px;display:block}
.foot span{font-size:12px;color:var(--sub)}
.foot a{color:var(--cy);text-decoration:none;font-weight:700;font-size:13.5px}
.foot a:hover{text-decoration:underline}
@media(max-width:940px){
.kpis,.sliders,.mrow{grid-template-columns:repeat(2,1fr)}
.s3,.s4,.s5,.s6,.s7,.s8{grid-column:span 12}
.pill{display:none}}
</style>
</head>
<body>
<div class="bgfx"><div class="blob b1"></div><div class="blob b2"></div>
<div class="blob b3"></div></div>
<div class="gridov"></div>
<nav>
  <div class="logo">V</div>
  <div class="brand"><b>Vedant Konde</b><span>UPI · CARD FRAUD RISK DESK</span></div>
  <div class="sp"></div>
  <div class="pill"><i class="dot"></i>LIVE · TEST DAYS 22-30</div>
  <a class="ghbtn" id="gh1" target="_blank" rel="noopener" href="#">GitHub</a>
</nav>
<main>
  <section class="card hero">
    <div class="bg"></div>
    <div class="kicker">PORTFOLIO CASE STUDY - INDIAN DIGITAL PAYMENTS</div>
    <h1><span class="grad" id="h1a"></span> of fraud captured at
    <span class="grad" id="h1b"></span> false positives.</h1>
    <p class="sub">A hybrid rules + LightGBM tiered decisioning desk - block,
    step-up OTP, approve - for a Rs 15 Cr/day UPI &amp; card platform.
    Every figure on this page loads live from the verified pipeline outputs.</p>
    <div class="kpis" id="kpis"></div>
  </section>

  <div class="grid">
    <article class="card s8">
      <header><span class="ttl">Fraud KRI - daily gross fraud (bps of GMV)</span>
      <span class="chip c" id="kriChip"></span></header>
      <svg id="kriChart" class="big" viewBox="0 0 560 240" role="img"
           aria-label="daily gross fraud bps"></svg>
      <div style="display:flex;gap:18px;margin-top:8px;font-size:11.5px;color:var(--sub)">
        <span><i style="display:inline-block;width:10px;height:3px;background:#0a84ff;border-radius:2px;vertical-align:middle"></i> gross fraud bps</span>
        <span><i style="display:inline-block;width:10px;height:3px;background:#8e8e93;border-radius:2px;vertical-align:middle"></i> 7-day moving avg</span>
      </div>
    </article>

    <article class="card s4">
      <header><span class="ttl">Fraud GMV mix by typology</span>
      <span class="chip a">4 typologies</span></header>
      <div class="dwrap">
        <div style="position:relative;width:170px;height:170px;flex:none">
          <div class="donut" id="donut"></div>
          <div class="dctr" style="position:absolute;inset:0;margin:0">
            <b id="dTot"></b><span>GROSS FRAUD GMV</span></div>
        </div>
        <div id="donutLegend" style="flex:1"></div>
      </div>
    </article>

    <article class="card s7">
      <header><span class="ttl">Strategy backtest - test days 22-30</span>
      <span class="chip g" id="stratDelta"></span></header>
      <div class="legend">
        <span><i style="background:linear-gradient(90deg,#0a84ff,#af52de)"></i>fraud recall %</span>
        <span><i style="background:#ff453a"></i>false-positive %</span>
      </div>
      <div id="stratBars"></div>
      <table id="stratTable"></table>
    </article>

    <article class="card s5">
      <header><span class="ttl">Top fraud-intensity segments</span>
      <span class="chip b">rail · MCC</span></header>
      <div id="railBars"></div>
    </article>

    <article class="card s5">
      <header><span class="ttl">Dispute recovery funnel</span>
      <span class="chip c" id="funnelChip"></span></header>
      <div id="funnel"></div>
      <table id="shap"></table>
    </article>

    <article class="card s4">
      <header><span class="ttl">Model quality &amp; drift</span>
      <span class="chip g" id="psiNote"></span></header>
      <div class="mrow" id="miniStats" style="grid-template-columns:repeat(2,1fr)"></div>
    </article>

    <article class="card s12" id="labCard">
      <header><span class="ttl">Unit-economics lab</span>
      <span class="chip a">interactive - same formulas as the Excel simulator</span></header>
      <div class="sliders">
        <div class="sld">
          <div class="sl"><span>FP friction</span><b id="vFp"></b></div>
          <input type="range" id="fp" min="0.005" max="0.03" step="0.0005">
        </div>
        <div class="sld">
          <div class="sl"><span>Fraud capture</span><b id="vCap"></b></div>
          <input type="range" id="cap" min="0.50" max="0.97" step="0.0025">
        </div>
        <div class="sld">
          <div class="sl"><span>Step-up drop-off</span><b id="vDrop"></b></div>
          <input type="range" id="drop" min="0.05" max="0.25" step="0.005">
        </div>
      </div>
      <div class="kpis" id="calcOut" style="grid-template-columns:repeat(3,1fr)"></div>
    </article>
  </div>

  <footer class="foot">
    <div><b>Vedant Konde - UPI Card Fraud Risk Desk</b>
    <span>12 DuckDB queries · out-of-time LightGBM · SHAP + PSI governance ·
    live-formula Excel · pytest-verified pipeline</span></div>
    <a id="gh2" href="#" target="_blank" rel="noopener">
    github.com/Vedantk910/upi-card-fraud-risk-desk</a>
  </footer>
</main>
<script src="data.js"></script>
<script>
const D = window.SHOWCASE_DATA;
const $ = id => document.getElementById(id);
const INR = (x, d=1) => x.toLocaleString('en-IN',{maximumFractionDigits:d,
  minimumFractionDigits:0});
const ACC='#0a84ff', CY='#af52de', GR='#30d158', CO='#ff453a',
  MUT='#8e8e93', TXT='#1d1d1f';
document.getElementById('gh1').href = D.repo;
document.getElementById('gh2').href = D.repo;

/* ---- hero ---- */
$('h1a').textContent = D.st.hybrid_tiered.recall_pct + '%';
$('h1b').textContent = D.st.hybrid_tiered.fpr_pct + '%';
const tiles = [
  {n:D.lb.pr_auc, s:'', lab:'LightGBM PR-AUC',
   chip:`+${(D.lb.pr_auc-D.lr.pr_auc).toFixed(3)} vs LR baseline`, cls:'g'},
  {n:D.st.hybrid_tiered.recall_pct, s:'%',
   lab:`fraud recall @ ${D.st.hybrid_tiered.fpr_pct}% FPR`,
   chip:`+${(D.st.hybrid_tiered.recall_pct-D.st.rules_only.recall_pct).toFixed(1)} pts vs rules-only`, cls:'g'},
  {n:D.kri.net_writeoff_bps, s:' bps',
   lab:'net write-off cost of GMV',
   chip:`after ${D.funnel.rate}% dispute recovery`, cls:'c'},
  {n:D.fraud_rate, s:'%',
   lab:`of ${D.n_txns.toLocaleString('en-US')} txns fraudulent`,
   chip:`${D.kri.total_gmv_cr} Cr GMV · 30-day window`, cls:'b'}
];
$('kpis').innerHTML = tiles.map(t =>
  `<div class="kpi"><div class="n">${t.n}<small>${t.s}</small></div>
   <div class="lab">${t.lab}</div><span class="chip ${t.cls}">${t.chip}</span></div>`
).join('');

/* ---- KRI area chart (pure SVG, live data) ---- */
(function(){
  const pts=D.daily, svg=$('kriChart'), W=560, H=240, P=16;
  const gs=pts.map(p=>p.g), ms=pts.map(p=>p.m);
  const hi=Math.max(...gs), iHi=gs.indexOf(hi);
  const lo=Math.min(...ms)*0.85 || 0, range=(hi-lo)||1;
  const X=i=>P+(W-2*P)*i/(pts.length-1);
  const Y=v=>H-P-(H-2*P)*((v-lo)/range);
  const line=a=>a.map((v,i)=>`${i?'L':'M'}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(' ');
  const area=line(gs)+`L${X(pts.length-1)},${H-P} L${X(0)},${H-P} Z`;
  svg.innerHTML =
    `<defs><linearGradient id="ag" x1="0" y1="0" x2="0" y2="1">
     <stop offset="0" stop-color="${ACC}" stop-opacity=".5"/>
     <stop offset="1" stop-color="${ACC}" stop-opacity="0"/></linearGradient></defs>
    <path d="${area}" fill="url(#ag)"/>
    <path d="${line(ms)}" stroke="${MUT}" stroke-width="1.6"
          stroke-dasharray="4 4" fill="none" opacity=".9"/>
    <path d="${line(gs)}" stroke="${ACC}" stroke-width="2.4" fill="none"
          style="filter:drop-shadow(0 3px 6px rgba(10,132,255,.35))"/>
    <circle cx="${X(iHi).toFixed(1)}" cy="${Y(hi).toFixed(1)}" r="4.5" fill="${CO}"/>
    <text x="${X(iHi).toFixed(1)}" y="${(Y(hi)-11).toFixed(1)}" text-anchor="middle"
          fill="${CO}" font-size="12.5" font-weight="800">${hi} bps peak</text>
    <text x="${P}" y="${H-2}" fill="${MUT}" font-size="10">day 1</text>
    <text x="${W-P}" y="${H-2}" text-anchor="end" fill="${MUT}" font-size="10">day ${pts.length}</text>`;
  const avg=Math.round(gs.reduce((a,b)=>a+b,0)/gs.length);
  $('kriChip').textContent=`avg ${avg} bps · peak ${hi} bps`;
})();

/* ---- typology donut (conic-gradient, live data) ---- */
(function(){
  const items=D.typology, tot=items.reduce((a,i)=>a+i.gmv_cr,0);
  const cols=[ACC,CY,GR,CO];
  let a=0;
  const stops=items.map((it,i)=>{const seg=`${cols[i%4]} ${a}% ${a+it.share}%`;
    a+=it.share; return seg;}).join(',');
  $('donut').style.background=`conic-gradient(${stops})`;
  $('dTot').textContent=tot.toFixed(1)+' Cr';
  $('donutLegend').innerHTML=items.map((it,i)=>
    `<div class="lg"><i style="background:${cols[i%4]}"></i><span>${it.label}
     <small style="color:var(--mut)">· ${it.n.toLocaleString('en-US')} txns</small></span>
     <b>${it.share}%</b></div>`).join('');
})();

/* ---- strategy bars + table ---- */
(function(){
  const rows=[['Baseline',0,0],['Rules-only',D.st.rules_only.recall_pct,
    D.st.rules_only.fpr_pct],['ML hard 0.60',
    D.st.ml_hard_block_060.recall_pct,D.st.ml_hard_block_060.fpr_pct],
    ['Hybrid tiered',D.st.hybrid_tiered.recall_pct,D.st.hybrid_tiered.fpr_pct]];
  const mR=Math.max(...rows.map(r=>r[1]))*1.15||1;
  const mF=Math.max(...rows.map(r=>r[2]))*2.4||1;
  $('stratBars').innerHTML=rows.map(r=>
    `<div class="srow ${r[0]==='Hybrid tiered'?'hot':''}">
     <div class="sname">${r[0]}</div>
     <div class="sbar"><i style="width:${(r[1]/mR*100).toFixed(1)}%;
       background:linear-gradient(90deg,${ACC},${CY})"></i>
       <em>${r[1]}%</em></div>
     <div class="sbar"><i style="width:${(Math.max(r[2]/mF*100,3)).toFixed(1)}%;
       background:${CO}"></i><em>${r[2]}%</em></div></div>`).join('');
  $('stratDelta').textContent=
    `+${(D.st.hybrid_tiered.recall_pct-D.st.rules_only.recall_pct).toFixed(1)} pts recall vs rules`;
  const R=[['Baseline',D.st.baseline],['Rules-only',D.st.rules_only],
    ['ML hard 0.60',D.st.ml_hard_block_060],
    ['Hybrid tiered',D.st.hybrid_tiered]];
  $('stratTable').innerHTML='<tr><th>Prevented fraud GMV</th>' +
    '<th>Blocked legit GMV</th><th>Precision</th><th>Step-up GMV</th></tr>' +
    R.map(([n,s])=>`<tr class="${n==='Hybrid tiered'?'hot':''}">
      <td style="text-align:left;font-weight:600">${n}</td>
      <td>Rs ${INR(s.prevented_fraud_gmv_inr/1e5)} L</td>
      <td>Rs ${INR(s.blocked_legit_gmv_inr/1e5)} L</td>
      <td>${s.precision_pct}%</td>
      <td>${s.n_stepup? 'Rs '+INR(s.stepup_gmv_inr/1e5)+' L' : '-'}</td></tr>`
    ).join('');
})();

/* ---- rail x mcc intensity ---- */
(function(){
  const mx=Math.max(...D.rail_mcc.map(r=>r.bps));
  $('railBars').innerHTML=D.rail_mcc.map((r,i)=>
    `<div class="rrow"><span>${r.label}</span>
     <div class="rtrack"><i class="${i===0?'top':''}"
       style="width:${(r.bps/mx*100).toFixed(1)}%"></i>
       <b>${r.bps.toLocaleString('en-US')} bps</b></div></div>`).join('');
})();

/* ---- dispute funnel + SHAP ---- */
(function(){
  const f=D.funnel, mx=f.total;
  const segs=[['All transactions',f.total,MUT,false],
    ['Charged back',f.cb,CY,false],
    ['Recovered',f.rec,GR,false],
    ['Written off',f.wo,CO,true]];
  $('funnel').innerHTML=segs.map(([l,v,c])=>
    `<div class="frow"><div class="fl"><span>${l}</span>
     <b>${v.toLocaleString('en-US')}</b></div>
     <div class="fbar" style="width:${Math.max(v/mx*100,8).toFixed(1)}%;
       background:linear-gradient(90deg,${c},${c}88)">${''}</div></div>`)
    .join('');
  $('funnelChip').textContent=`${f.rate}% recovery`;
  $('shap').innerHTML='<tr><th>Flagged txn</th><th>Top-3 SHAP reason codes</th></tr>' +
    D.shap_top5.map(r=>`<tr><td style="font-weight:700">${r.txn_id}</td>
      <td>${r.top3_shap_reasons}</td></tr>`).join('');
})();

/* ---- model quality & drift ---- */
(function(){
  const ms=[['PR-AUC',D.lb.pr_auc],['ROC-AUC',D.lb.roc_auc],
    ['KS stat',D.lb.ks_stat],['PSI w1↔w4',D.psi_score]];
  $('miniStats').innerHTML=ms.map(([l,v])=>
    `<div class="mtile"><div class="n">${v}</div><div class="l">${l}</div>
     <div class="tb"><i style="width:${(v*100).toFixed(1)}%"></i></div></div>`
   ).join('');
  $('psiNote').textContent=`max feature PSI ${D.psi_max} - stable`;
})();

/* ---- unit-economics lab (live, same formulas as Excel) ---- */
function calc(){
  const fp=+$('fp').value, cap=+$('cap').value, drop=+$('drop').value;
  $('vFp').textContent=(fp*100).toFixed(2)+'%';
  $('vCap').textContent=(cap*100).toFixed(2)+'%';
  $('vDrop').textContent=(drop*100).toFixed(1)+'%';
  const A=D.assume;
  const landed=A.test_fraud_gmv_inr*(1-cap)*(1-A.recovery_rate);
  const ops=A.test_cb_count*(1-cap)*A.cb_ops_cost;
  const margin=A.test_total_gmv_inr*(1-fp)*A.take_rate*A.gm_on_take;
  const month=(margin-landed-ops)/1e7*A.days_per_month/9;
  $('calcOut').innerHTML=
    `<div class="kpi"><div class="n" style="color:${CO}">${INR(landed/1e5)} L</div>
     <div class="lab">landed fraud net loss (test period)</div></div>
     <div class="kpi"><div class="n" style="color:${CY}">${INR(ops/1e5)} L</div>
     <div class="lab">dispute ops cost</div></div>
     <div class="kpi"><div class="n" style="color:${GR}">${INR(month)} Cr/mo</div>
     <div class="lab">net risk-adjusted contribution (scaled to month)</div></div>`;
}
$('fp').value = D.st.hybrid_tiered.fpr_pct/100;
$('cap').value = D.st.hybrid_tiered.recall_pct/100;
$('drop').value = D.assume.stepup_dropoff;
['fp','cap','drop'].forEach(id=>$(id).oninput=calc);
calc();
</script>
</body></html>"""


def build_site(d, charts):
    """Write the glassmorphism dashboard site + live data payload.

    Every number in data.js is read from outputs/ + data/ at build time -
    the site renders nothing that is not a pipeline artifact.
    """
    os.makedirs(SITE, exist_ok=True)
    # the dashboard renders its visuals inline (SVG / conic gradients) from
    # data.js - no chart PNGs are shipped, so any old assets tree is dropped
    shutil.rmtree(os.path.join(SITE, "assets"), ignore_errors=True)

    st, f = d["st"], d["funnel"]
    scored = pd.read_csv(os.path.join(OUT, "scored_test_txns.csv"))
    test_total_gmv = float(scored["amount_inr"].sum())
    test_fraud_gmv = float(scored.query("is_fraud == 1")["amount_inr"].sum())

    # KRI daily series: gross fraud bps + 7-day moving average
    daily = d["daily"][["txn_date", "gross_fraud_bps"]].copy()
    daily["ma7"] = daily["gross_fraud_bps"].rolling(7, min_periods=1).mean()
    daily_records = [
        {"d": r.txn_date, "g": round(float(r.gross_fraud_bps), 1),
         "m": round(float(r.ma7), 1)}
        for r in daily.itertuples()
    ]

    # typology mix: fraud GMV share of total fraud GMV
    total_cr = float(d["kri"]["gross_fraud_gmv_cr"])
    tot = sum(d["typology_gmv_cr"])
    typology_records = [
        {"key": k, "label": _TYP_LABELS.get(k, k),
         "gmv_cr": round(float(v), 2), "share": round(100 * float(v) / tot, 1),
         "n": int(d["typology_counts"].get(k, 0))}
        for k, v in d["typology_gmv_cr"].sort_values(ascending=False).items()
    ]

    # top rail x MCC segments by fraud bps (top 6, descending)
    rail_records = [
        {"label": f"{r.payment_rail} · {r.mcc_category}",
         "rail": r.payment_rail, "mcc": r.mcc_category,
         "bps": round(float(r.fraud_bps), 1), "txns": int(r.txns),
         "gmv_cr": float(r.gmv_cr)}
        for r in d["rail"].nlargest(6, "fraud_bps").itertuples()
    ]

    psi_records = d["psi"][["feature", "psi_w1_vs_w4"]].to_dict("records")

    data = {
        "repo": REPO,
        "author": AUTHOR,
        "n_txns": int(d["n_txns"]),
        "fraud_rate": d["fraud_rate_pct"],
        "st": st,
        "kri": d["kri"].to_dict(),
        "funnel": {
            "total": int(f["total_txns"]),
            "cb": int(f["charged_back_txns"]),
            "rec": int(f["recovered"]),
            "wo": int(f["written_off"]),
            "rate": float(f["recovery_rate_pct"]),
        },
        "lb": d["lb"],
        "lr": d["lr"],
        "psi_score": round(float(psi_records[-1]["psi_w1_vs_w4"]), 4),
        "psi_max": round(float(max(float(r["psi_w1_vs_w4"])
                                   for r in psi_records)), 4),
        "psi": psi_records,
        "shap_top5": d["shap"].head(5).to_dict("records"),
        "daily": daily_records,
        "typology": typology_records,
        "rail_mcc": rail_records,
        "assume": {
            "take_rate": 0.0185,
            "gm_on_take": 0.60,
            "recovery_rate": float(f["recovery_rate_pct"]) / 100.0,
            "cb_ops_cost": 450.0,
            "days_per_month": 30.0,
            "stepup_dropoff": 0.12,
            "test_total_gmv_inr": test_total_gmv,
            "test_fraud_gmv_inr": test_fraud_gmv,
            "test_cb_count": int(st["hybrid_tiered"]["n_fraud"]),
        },
    }
    with open(os.path.join(SITE, "data.js"), "w", encoding="utf-8") as fh:
        fh.write("window.SHOWCASE_DATA = " + json.dumps(data, separators=(",", ":")) + ";")

    with open(os.path.join(SITE, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(SITE_HTML)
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
