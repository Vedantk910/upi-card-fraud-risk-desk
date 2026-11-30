# Interview Defense — UPI Card Fraud Risk Desk

Author: Vedant Konde

## (a) 3-Minute Executive Walkthrough Script

> "This is a production-style risk-strategy desk for Indian digital payments.
> The business problem is two-sided: we leak margin on every fraud we approve,
> and we burn conversion on every legit txn we block. At ₹15 Cr/day GMV with a
> 1.85% take-rate and 60% margin, even 100 bps of fraud loss is ₹4.5 Cr a
> month.
>
> I built it in four layers. First, a deterministic 100,000-row transaction
> generator that injects four realistic typologies at ~1.8% fraud — UPI mule
> velocity, new-account bust-out, midnight card-testing, and high-risk-MCC
> merchant collusion — with chargeback/recovery economics tied to the RBI
> dispute pattern.
>
> Second, twelve DuckDB telemetry queries: rolling 15-minute device velocity,
> mule graph, midnight-probe detection, 7-day rolling merchant chargeback, and
> a rule backtest with precision/recall/FPR.
>
> Third, an applied ML layer with strict out-of-time split — days 1-21 train,
> days 22-30 test — zero feature leakage. LightGBM lands at PR-AUC 0.953,
> recall 97.9% at a 1.5% FPR cap. The winning strategy is a hybrid tiered
> decision: block at p≥0.72, OTP step-up between 0.35 and 0.72. It captures
> 96.25% of test-period fraud GMV while the rules-only approach over-blocks
> ₹65 lakh of legit GMV for only 79.55% recall.
>
> Fourth, governance: SHAP top-3 human-readable reason codes per flagged txn,
> PSI drift monitoring between week-1 and week-4, a live-formula Excel
> unit-economics simulator, and a 5% champion-challenger canary with hard
> guardrails and a kill-switch. The pytest suite verifies schema, zero
> leakage, SQL execution, Excel formula liveness, and hash-chain integrity —
> 14 tests, 100% green. My recommendation: ship the hybrid tiered strategy on
> a 5% canary, measure net risk-adjusted contribution, and cut over at week 4."

## (b) 10 Tough Hiring-Manager Follow-ups

**1. Why out-of-time split instead of k-fold?**
Fraud patterns drift with seasonality and attacker adaptation. A time-based
split tests the model against genuinely new behavior; a random k-fold would
leak future-day fraud into training via correlated device/IP features and
overstate PR-AUC. I train days 1-21, test days 22-30.

**2. How do you guarantee zero feature leakage?**
Every engineered feature is a trailing window ending AT `txn_ts`:
`vel_15min_device` (15-min count), `vel_users_15min` (distinct users in the
trailing window), `ip_probes_30m` (CC sub-₹200 probes on the /24 in the last
30 min). `tests/test_pipeline.py::test_features_are_point_in_time` recomputes
these by hand at 5 sample rows and asserts equality — a future-looking window
would fail.

**3. Your LightGBM ROC-AUC is 0.9988 — isn't that too good to be true?**
Yes, and I'd say so in the room. Synthetic injection gives cleaner
separation than production; I cap legit amounts and inject friendly-fraud
noise plus "power user" velocity so it's not trivial. A production
LightGBM on this feature set typically lands at PR-AUC 0.7-0.85; I'd
report that range as the honest expectation and treat 0.95 as the
upper bound the lab data supports.

**4. Why is hybrid recall (96.25%) higher than rules-only (79.55%) but precision lower (58.49% vs 56.68%)?**
Hybrid = rules OR p≥0.72, so it inherits every rule hit and adds model-only
catches — recall goes up. But the model's 0.35-0.72 band pulls in borderline
legit txns as step-ups, and the model-only block tier adds FPs the rules
didn't. The trade is deliberate: I'd accept more step-up friction because
step-up OTP (12% drop-off) is far cheaper than a hard block (100% drop-off)
in the Excel P&L.

**5. What's the unit-economics kill-criterion for the hybrid strategy?**
From the Excel simulator: hybrid RCA turns negative when FP-friction exceeds
~2% of GMV at sub-60% fraud capture, OR when the step-up drop-off doubles to
~25%. At the verified test numbers, hybrid still wins net vs ML hard-block
only if step-up drop-off stays ≤15% — I'd monitor OTP completion weekly and
re-tune the 0.35-0.72 band.

**6. How does this respect DPDP 2023?**
No PII in features: `device_id` and `ip_subnet` are synthetic tokens. In
production I'd tokenize both, process under legitimate-interest for fraud
prevention, and log SHAP reason codes to a regulated audit trail. The
`ip_subnet` /24 keeps the data minimally identifiable.

**7. Your `rule_collusion` uses the row's own `is_chargeback`. Isn't that circular?**
You're right, and it's called out in `src/features.py`: it's a causal proxy
for "merchant's prior open chargeback". A production feature would be a
point-in-time join to a 7/30-day merchant CB history table — which is
exactly what `sql/08_rolling_7day_merchant_cb.sql` already builds.

**8. Why PSI week1 vs week4 and not vs train?**
Week-over-week PSI catches drift early without the seasonality of a 30-day
baseline. I set the thresholds at 0.10 (stable) / 0.25 (material); a
crossing of 0.25 on `p_score_lgbm` auto-freezes the 0.72/0.35 thresholds and
queues a retrain. All features read stable on the synthetic data, which is
the correct baseline behavior.

**9. How would you scale this to real-time?**
The window features (`vel_15min_device`, `ip_probes_30m`) mirror a Kafka
stream with 15-min / 30-min tumbling windows keyed by device/IP. The batch
model retrain stays daily; SHAP reasons are computed in the scoring service
and pushed to the decision log. The 5% canary runs on `user_id` hash so the
champion/challenger comparison is A/B clean.

**10. What would you do differently if fraud were 0.1% instead of 1.8%?**
Class imbalance would be 1000:1 — I'd switch to anomaly detection on the
velocity/graph features (IsolationForest / autoencoder) as a pre-filter, keep
LGBM only on the flagged 1-2%, and raise the step-up band because FPs at
scale would drown the conversion benefit. The tiered decisioning structure
stays; only the model layer changes.

## (c) Broken Exercises

Diagnose and fix each manually:

1. `exercises/01_broken_velocity.sql` — 15-min rolling velocity; 2 subtle bugs.
2. `exercises/02_broken_merchant_cb.sql` — 7-day rolling CB rate; 1 subtle bug.
3. `exercises/03_broken_psi.py` — PSI drift monitor; 2 subtle bugs.
