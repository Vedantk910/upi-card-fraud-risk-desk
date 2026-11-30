"""
generate_transactions.py
Deterministic synthetic UPI/card transaction generator (30 days, 100k rows).

Author: Vedant Konde

Produces data/transactions_100k.csv with a realistic Indian digital-payments
mix and four injected fraud typologies at ~1.8% overall fraud rate.

Design notes (why these numbers):
- UPI 65% / CC 20% / DC 10% / WALLET 5% mirrors 2025 RBI UPI volume share.
- Fraud ~1.8% (gross fraud GMV ~ 10-14 bps of GMV) is in line with
  disclosed Indian card-network fraud loss ratios.
- Chargeback recovery ~28% reflects typical RBI dispute-portal win rates.
- Account-age buckets, mule bursts, card-testing probes, and rogue
  merchant chargeback rates are tuned so the SQL velocity / cohort /
  midnight-probe queries have clean signal-to-noise.

Determinism: single np.random.default_rng(42); every draw order fixed.
"""

import os
import numpy as np
import pandas as pd

SEED = 42
N_TXN = 100_000
N_USERS = 25_000
N_MERCHANTS = 800
N_DAYS = 30
START_DATE = "2026-10-01"
TARGET_FRAUD = 1_800  # ~1.8% of 100k

MCC_MIX = {
    "E-Commerce": 0.25,
    "Grocery_QuickCom": 0.25,
    "Bill_Pay": 0.20,
    "Gaming_RMG": 0.10,
    "Travel": 0.08,
    "Electronics": 0.07,
    "Digital_Goods": 0.05,
}
RAIL_MIX = {"UPI": 0.65, "CC": 0.20, "DC": 0.10, "WALLET": 0.05}

# Diurnal weights, hour 0..23 (IST). Evenings 19-21 peak, near-midnight low.
HOUR_WEIGHTS = np.array([
    0.4, 0.3, 0.2, 0.2, 0.3, 0.5, 0.8, 1.0, 1.2, 1.4,
    1.5, 1.7, 2.0, 1.8, 1.5, 1.4, 1.5, 1.7, 2.0, 2.3,
    2.4, 2.0, 1.6, 0.9,
])

# Log-normal amount parameters per MCC (median in INR, sigma).
MCC_AMOUNT = {
    "E-Commerce": (7.0, 0.9),
    "Grocery_QuickCom": (6.4, 0.7),
    "Bill_Pay": (7.0, 0.6),
    "Gaming_RMG": (6.0, 0.6),
    "Travel": (8.8, 0.5),
    "Electronics": (9.0, 0.7),
    "Digital_Goods": (6.0, 0.8),
}

# Fraud-event counts. Top-up fills the remainder with low-value collusion
# txns so total fraud == TARGET_FRAUD without inflating fraud GMV bps.
N_MULE_EVENTS = 45      # 45 x ~8 txns = ~360 mule txns
N_BUSTOUT_FIXED = 70    # high-ticket, kept small so GMV bps stay credible
N_CARDTEST_EVENTS = 50  # 50 x ~5 probes + 50 bigs = ~300 txns
N_COLLUSION = 320       # low-value gaming/digital collusion
N_ROGUE_MERCHANTS = 15


def _iso(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def _subnets(rng: np.random.Generator, n_users: int):
    """One unique /24 per user (avoids accidental device-graph positives),
    plus a 40% mobile /24. Ranges 100.x/101.x stay disjoint from the
    fraud-dedicated 103-105.x blocks so SQL #05 is clean."""
    home = [f"100.{i // 256}.{i % 256}.0/24" for i in range(n_users)]
    mobile = [f"101.{i // 256}.{i % 256}.0/24" for i in range(n_users)]
    return home, mobile


def build_base_users(rng):
    """User pools (disjoint):
    - regular  0..23899
    - card-attacker 23900..23949
    - bustout-fresh 23950..24449
    - mule-pool 24450..24999
    Account age: regular users are mostly mature (90d+ 40%); fresh/mule
    pools are young so age-driven signals stay meaningful.
    """
    ages = np.empty(N_USERS, dtype=np.int32)
    # regular users: 55% mature (8-730d), 45% fresh (0-7d)
    which = rng.random(23900) < 0.55
    mature = rng.integers(8, 730, 23900)
    fresh = rng.integers(0, 8, 23900)
    ages[:23900] = np.where(which, mature, fresh)
    ages[23900:23950] = rng.integers(0, 30, 50)      # attackers
    ages[23950:24450] = rng.integers(0, 8, 500)      # bustout: <=7 days
    ages[24450:] = rng.integers(0, 45, N_USERS - 24450)  # mules: young accounts
    return ages


def build_merchants(rng):
    """800 merchants; 15 rogue in Gaming/Digital_Goods. Rogue merchants get
    extra legit volume so their 7-day rolling chargeback rate lands >8%
    (the collusion threshold used in SQL #12 scorecard)."""
    mccs = list(MCC_MIX.keys())
    probs = np.array([MCC_MIX[m] for m in mccs])
    mmcc = rng.choice(mccs, N_MERCHANTS, p=probs)
    mmcc = np.array(mmcc, dtype=object)
    gaming = np.where(mmcc == "Gaming_RMG")[0]
    digital = np.where(mmcc == "Digital_Goods")[0]
    pick = np.concatenate([gaming, digital])
    if len(pick) < N_ROGUE_MERCHANTS:  # ensure enough candidates
        pick = np.concatenate([pick, np.arange(N_MERCHANTS) % N_ROGUE_MERCHANTS])
    rogue = rng.choice(pick, N_ROGUE_MERCHANTS, replace=False)
    return mmcc, rogue


def auth_for(rng, rails):
    out = np.empty(len(rails), dtype=object)
    for i, r in enumerate(rails):
        if r == "UPI":
            out[i] = rng.choice(["UPI_PIN", "FRICTIONLESS"], p=[0.7, 0.3])
        elif r == "CC":
            out[i] = rng.choice(["3DS_OTP", "FRICTIONLESS"], p=[0.4, 0.6])
        elif r == "DC":
            out[i] = rng.choice(["3DS_OTP", "FRICTIONLESS"], p=[0.3, 0.7])
        else:
            out[i] = "FRICTIONLESS"
    return out


def legit_chargebacks(rng, n, p_friendly=0.0015, p_recover=0.28):
    """~0.15% of legit txns end in a friendly-fraud chargeback;
    ~28% of all chargebacks recover via dispute portal."""
    is_cb = rng.random(n) < p_friendly
    is_rec = rng.random(n) < p_recover
    status = np.where(is_cb, np.where(is_rec, "RECOVERED", "WRITTEN_OFF"), "NONE")
    return is_cb.astype(np.int8), status.astype(object)


def main():
    rng = np.random.default_rng(SEED)
    base = pd.Timestamp(START_DATE)

    user_ages = build_base_users(rng)
    m_mcc, rogue = build_merchants(rng)
    rogue_set = set(int(r) for r in rogue)
    home, mobile = _subnets(rng, N_USERS)

    rows = []

    def add(txn_ts, user, merch, mcc, rail, amount, device, subnet,
            auth, fraud, typology, cb, cb_status):
        rows.append({
            "txn_ts": _iso(txn_ts),
            "user_id": f"U{int(user) + 1:05d}",
            "merchant_id": f"M{int(merch) + 1:04d}",
            "mcc_category": mcc,
            "payment_rail": rail,
            "amount_inr": int(round(amount)),
            "device_id": device,
            "ip_subnet": subnet,
            "account_age_days": int(user_ages[user]),
            "auth_type": auth,
            "is_fraud": int(fraud),
            "fraud_typology": typology,
            "is_chargeback": int(cb),
            "chargeback_status": cb_status,
        })

    # ---- Realistic noise: legit "power users" ----
    # Young accounts + heavy UPI velocity on gaming/digital MCCs that LOOK
    # like mule bursts but are NOT fraud (gaming squads, group buys, shared
    # family devices). Keeps the velocity signal non-deterministic.
    N_POWER_USERS = 120
    for k in range(N_POWER_USERS):
        u = int(rng.integers(0, 23_900))
        user_ages[u] = int(rng.integers(0, 30))
        dev = f"DPOWER{k:03d}"
        day = int(rng.integers(0, N_DAYS))
        start = base + pd.Timedelta(days=day, hours=int(rng.integers(10, 23)))
        for r in range(int(rng.integers(3, 6))):
            t = start + pd.Timedelta(minutes=int(rng.integers(0, 20)))
            m = int(rogue[rng.integers(0, N_ROGUE_MERCHANTS)])
            mcc = "Gaming_RMG" if rng.random() < 0.5 else "Digital_Goods"
            amt = round(float(rng.uniform(1_000, 9_000)) / 100.0) * 100
            cb = int(rng.random() < 0.002)
            add(t, u, m, mcc, "UPI", amt, dev, mobile[u], "UPI_PIN",
                0, "NONE", cb, "WRITTEN_OFF" if cb else "NONE")
    n_power_rows = len(rows)  # legit rows already added; fold into total

    # ---------------- Legit transactions ----------------
    n_legit = N_TXN - TARGET_FRAUD - n_power_rows
    mccs = list(MCC_MIX.keys())
    mcc_probs = np.array([MCC_MIX[m] for m in mccs])
    rails = list(RAIL_MIX.keys())
    rail_probs = np.array([RAIL_MIX[r] for r in rails])

    users_l = rng.zipf(1.3, n_legit) - 1
    users_l = np.minimum(users_l, 23_899)
    mcc_l = rng.choice(mccs, n_legit, p=mcc_probs)
    rail_l = rng.choice(rails, n_legit, p=rail_probs)
    days_l = rng.integers(0, N_DAYS, n_legit)
    hours_l = rng.choice(24, n_legit, p=HOUR_WEIGHTS / HOUR_WEIGHTS.sum())
    mins_l = rng.integers(0, 60, n_legit)
    secs_l = rng.integers(0, 60, n_legit)

    # Merchants: Gaming/Digital_Goods get a 25% share to the rogue pool so
    # those 15 merchants carry real volume + real fraud (collusion signal).
    merch_l = np.empty(n_legit, dtype=int)
    per_mcc = {m: [] for m in mccs}
    for m in mccs:
        pool = [j for j in range(N_MERCHANTS) if m_mcc[j] == m]
        per_mcc[m] = pool
    for i in range(n_legit):
        m = mcc_l[i]
        if m in ("Gaming_RMG", "Digital_Goods") and rng.random() < 0.25:
            merch_l[i] = int(rogue[rng.integers(0, N_ROGUE_MERCHANTS)])
        else:
            pool = per_mcc[m]
            merch_l[i] = int(pool[rng.integers(0, len(pool))])

    # Amounts: log-normal per MCC; Electronics capped to stay sane.
    amt_l = np.empty(n_legit)
    for m, (mu, sigma) in MCC_AMOUNT.items():
        sel = mcc_l == m
        amt_l[sel] = rng.lognormal(mu, sigma, int(sel.sum()))
    amt_l = np.clip(amt_l, 10, 3_00_000)  # cap legit at 3L; bustout/fraud can exceed

    dev_l = [f"D{int(u) + 1:05d}" for u in users_l]
    subnet_l = [mobile[int(u)] if rng.random() < 0.4 else home[int(u)]
                for u in users_l]
    auth_l = auth_for(rng, rail_l)

    ts_l = [base + pd.Timedelta(days=int(d), hours=int(h),
                                minutes=int(mi), seconds=int(s))
            for d, h, mi, s in zip(days_l, hours_l, mins_l, secs_l)]

    cb_l, cbstat_l = legit_chargebacks(rng, n_legit)
    for i in range(n_legit):
        add(ts_l[i], users_l[i], merch_l[i], mcc_l[i], rail_l[i], amt_l[i],
            dev_l[i], subnet_l[i], auth_l[i], 0, "NONE",
            cb_l[i], cbstat_l[i])

    def fraud_chargeback():
        """75-85% of fraud txns generate a chargeback; 28% recover."""
        if rng.random() < rng.uniform(0.75, 0.85):
            return 1, ("RECOVERED" if rng.random() < 0.28 else "WRITTEN_OFF")
        return 0, "NONE"

    # (i) Friendly-fraud chargebacks on ~0.4% of legit Gaming/Digital_Goods:
    #     legitimate gamers dispute purchases (a real RBI-portal pattern),
    #     which blurs the "high-risk MCC + chargeback = fraud" signal.
    gi = np.where((mcc_l == "Gaming_RMG") | (mcc_l == "Digital_Goods"))[0]
    noisy = gi[rng.choice(len(gi), int(len(gi) * 0.004) + 1, replace=False)]
    for i in noisy:
        rows[i]["is_chargeback"] = 1
        rows[i]["chargeback_status"] = (
            "RECOVERED" if rng.random() < 0.28 else "WRITTEN_OFF")

    # ---------------- (a) UPI mule velocity bursts ----------------
    mule_users = np.arange(24_450, 25_000)
    for e in range(N_MULE_EVENTS):
        day = int(rng.integers(0, N_DAYS))
        start = base + pd.Timedelta(days=day, hours=int(rng.integers(9, 22)))
        n_u = int(rng.integers(4, 7))            # >=4 distinct users
        ev_users = mule_users[rng.integers(0, len(mule_users), n_u)]
        n_txn = int(rng.integers(5, 13))         # 5-12 rapid txns
        offsets = np.sort(rng.integers(0, 900, n_txn))  # within 15 min
        dev = f"DMULE{e:03d}"
        subnet = f"103.1.{e}.0/24"
        for k in range(n_txn):
            t = start + pd.Timedelta(seconds=int(offsets[k]))
            u = int(ev_users[rng.integers(0, n_u)])
            m = int(rng.choice([m for m in rogue_set]))
            mcc = rng.choice(["Gaming_RMG", "Digital_Goods", "E-Commerce"],
                             p=[0.4, 0.4, 0.2])
            rail = rng.choice(["UPI", "WALLET"], p=[0.8, 0.2])
            amt = round(float(rng.uniform(2_000, 18_000)) / 100.0) * 100
            cb, st = fraud_chargeback()
            add(t, u, m, mcc, rail, amt, dev, subnet,
                "UPI_PIN" if rail == "UPI" else "FRICTIONLESS",
                1, "UPI_MULE_VELOCITY", cb, st)

    # ---------------- (b) New-account bust-out ----------------
    bust_users = np.arange(23_950, 24_450)
    for _ in range(N_BUSTOUT_FIXED):
        u = int(bust_users[rng.integers(0, len(bust_users))])
        day = int(rng.integers(0, N_DAYS))
        t = (base + pd.Timedelta(days=day, hours=int(rng.integers(10, 23)),
                                 minutes=int(rng.integers(0, 60)),
                                 seconds=int(rng.integers(0, 60))))
        m = int(per_mcc["Electronics"][rng.integers(0, len(per_mcc["Electronics"]))])
        if rng.random() < 0.5:
            m = int(per_mcc["Travel"][rng.integers(0, len(per_mcc["Travel"]))])
        mcc = "Electronics" if m_mcc[m] == "Electronics" else "Travel"
        rail = rng.choice(["CC", "UPI"], p=[0.6, 0.4])
        amt = round(float(rng.uniform(15_000, 85_000)) / 500.0) * 500
        cb, st = fraud_chargeback()
        add(t, u, m, mcc, rail, amt, f"DB{u - 23_950:04d}",
            mobile[u], "3DS_OTP" if rail == "CC" else "FRICTIONLESS",
            1, "NEW_ACCT_BUSTOUT", cb, st)

    # ---------------- (c) Midnight card testing ----------------
    for e in range(N_CARDTEST_EVENTS):
        u = 23_900 + e
        day = int(rng.integers(0, N_DAYS))
        # 00:00-04:30 IST window; hour 4 capped at 30 min per spec
        h = int(rng.integers(0, 5))
        mi = 0 if h < 4 else int(rng.integers(0, 31))
        t0 = base + pd.Timedelta(days=day, hours=h, minutes=mi)
        subnet = f"104.2.{e}.0/24"
        n_probe = int(rng.integers(3, 7))
        for k in range(n_probe):
            t = t0 + pd.Timedelta(minutes=int(k * int(rng.integers(2, 8))))
            m = int(per_mcc["E-Commerce"][rng.integers(0, len(per_mcc["E-Commerce"]))])
            amt = float(rng.uniform(10, 199))
            cb, st = fraud_chargeback()
            add(t, u, m, "E-Commerce", "CC", amt, f"DATT{e:03d}", subnet,
                "3DS_OTP", 1, "CARD_TESTING", cb, st)
        # Big attempt within 30 min of last probe (> 5k, usually declined ->
        # still a fraud txn in our telemetry).
        t_big = t0 + pd.Timedelta(minutes=int(n_probe * int(4)) + int(rng.integers(0, 15)))
        m = int(per_mcc["Electronics"][rng.integers(0, len(per_mcc["Electronics"]))])
        amt = float(rng.uniform(5_000, 40_000))
        cb, st = fraud_chargeback()
        add(t_big, u, m, "Electronics", "CC", amt, f"DATT{e:03d}", subnet,
            "3DS_OTP", 1, "CARD_TESTING", cb, st)

    # ---------------- (d) High-risk MCC collusion ----------------
    for i in range(N_COLLUSION):
        m = int(rogue[i % N_ROGUE_MERCHANTS])
        u = int(mule_users[rng.integers(0, len(mule_users))])
        day = int(rng.integers(0, N_DAYS))
        t = (base + pd.Timedelta(days=day, hours=int(rng.integers(10, 23)),
                                 minutes=int(rng.integers(0, 60)),
                                 seconds=int(rng.integers(0, 60))))
        mcc = "Gaming_RMG" if rng.random() < 0.5 else "Digital_Goods"
        rail = rng.choice(["UPI", "CC", "WALLET"], p=[0.5, 0.3, 0.2])
        mu, sigma = MCC_AMOUNT[mcc]
        amt = float(np.clip(rng.lognormal(mu, sigma), 10, 1_000_000))
        cb, st = fraud_chargeback()
        add(t, u, m, mcc, rail, amt, f"DMULE{int(rng.integers(0, N_MULE_EVENTS)):03d}",
            f"103.1.{int(rng.integers(0, N_MULE_EVENTS))}.0/24",
            "UPI_PIN" if rail == "UPI" else "FRICTIONLESS",
            1, "HIGH_RISK_MCC_COLLUSION", cb, st)

    # ---------------- Top-up: low-value collusion txns ----------------
    # Fill the remainder with small-amount Gaming/Digital_Goods collusion on
    # the rogue merchants so total fraud count hits TARGET_FRAUD while gross
    # fraud GMV bps stay defensible (~400-600 bps, realistic for India).
    df_tmp = pd.DataFrame(rows)
    n_now = int(df_tmp["is_fraud"].sum())
    topup = max(TARGET_FRAUD - n_now, 0)
    for k in range(topup):
        u = int(mule_users[rng.integers(0, len(mule_users))])
        day = int(rng.integers(0, N_DAYS))
        t = (base + pd.Timedelta(days=day, hours=int(rng.integers(10, 23)),
                                 minutes=int(rng.integers(0, 60)),
                                 seconds=int(rng.integers(0, 60))))
        m = int(rng.choice([mm for mm in rogue_set]))
        mcc = "Gaming_RMG" if rng.random() < 0.5 else "Digital_Goods"
        rail = "UPI"
        amt = round(float(rng.uniform(500, 4_000)) / 10.0) * 10
        cb, st = fraud_chargeback()
        add(t, u, m, mcc, rail, amt, f"DMULE{k % N_MULE_EVENTS:03d}",
            f"103.1.{k % N_MULE_EVENTS}.0/24",
            "UPI_PIN", 1, "HIGH_RISK_MCC_COLLUSION", cb, st)

    # ---------------- Assemble, sort, finalize ----------------
    df = pd.DataFrame(rows)
    df = df.sort_values(["txn_ts", "user_id"], kind="mergesort").reset_index(drop=True)
    df["txn_id"] = [f"TXN{i:06d}" for i in range(len(df))]

    ts = pd.to_datetime(df["txn_ts"])
    df["txn_date"] = ts.dt.date.astype(str)
    df["txn_hour"] = ts.dt.hour.astype(int)

    df["is_fraud"] = df["is_fraud"].astype(int)
    df["is_chargeback"] = df["is_chargeback"].astype(int)

    cols = ["txn_id", "txn_ts", "txn_date", "txn_hour", "user_id", "merchant_id",
            "mcc_category", "payment_rail", "amount_inr", "device_id", "ip_subnet",
            "account_age_days", "auth_type", "is_fraud", "fraud_typology",
            "is_chargeback", "chargeback_status"]
    df = df[cols]

    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "data", "transactions_100k.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)

    fraud_rate = df["is_fraud"].mean()
    gmv = df["amount_inr"].sum()
    fgmv = df.loc[df["is_fraud"] == 1, "amount_inr"].sum()
    print(f"rows={len(df)}  fraud_rate={fraud_rate:.4f}  "
          f"gmv={gmv / 1e7:.2f}Cr  fraud_gmv_bps={10000 * fgmv / gmv:.1f}")
    print(df["fraud_typology"].value_counts().to_string())
    print(f"chargebacks={int(df['is_chargeback'].sum())}  "
          f"recovered={int((df['chargeback_status'] == 'RECOVERED').sum())}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
