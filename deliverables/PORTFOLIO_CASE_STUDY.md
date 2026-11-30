# UPI Card Fraud Risk Desk - Case Study

Author: Vedant Konde  |  Repo: https://github.com/Vedantk910/upi-card-fraud-risk-desk

> Embed for Notion / vedant-konde-portfolio.vercel.app: paste section by section; images resolve from `outputs/slides/`.

### Slide 01 - 23.35 Cr GMV desk

![deck 01](outputs/slides/deck_01.png)

The case in one line: a hybrid rule + ML tiered risk desk for a Rs 15 Cr/day Indian payments platform. It captures 96.25% of test-period fraud at 1.24% FPR.

### Slide 02 - 23.35 Cr GMV desk

![deck 02](outputs/slides/deck_02.png)

The recommendation and its P&L: LightGBM at PR-AUC 0.9532 drives a tiered Block/Step-Up/Approve policy that beats rules-only on capture while pricing every unit of friction.

### Slide 03 - 23.35 Cr GMV desk

![deck 03](outputs/slides/deck_03.png)

The two-sided problem in numbers - 451.4 bps gross fraud versus Rs 65.4L of legit GMV burned by naive hard-blocks.

### Slide 04 - 23.35 Cr GMV desk

![deck 04](outputs/slides/deck_04.png)

The data: 100,000 deterministic transactions with 1.8% injected fraud across four typologies, each with a distinct point-in-time signature.

### Slide 05 - 23.35 Cr GMV desk

![deck 05](outputs/slides/deck_05.png)

The architecture: telemetry, causal features, model, governance, decision - one pipeline, no future leakage anywhere.

### Slide 06 - 23.35 Cr GMV desk

![deck 06](outputs/slides/deck_06.png)

Model quality: PR-AUC 0.9532, ROC-AUC 0.9988, KS 0.971, with SHAP top-3 reason codes on every flag.

### Slide 07 - 23.35 Cr GMV desk

![deck 07](outputs/slides/deck_07.png)

The strategy backtest - four strategies read in one P&L language, hybrid tiered in bold.

### Slide 08 - 23.35 Cr GMV desk

![deck 08](outputs/slides/deck_08.png)

The operating-curve trade: +16.7 pts recall for 1.05 pts FPR via the step-up tier.

### Slide 09 - 23.35 Cr GMV desk

![deck 09](outputs/slides/deck_09.png)

Fraud concentration: CC Electronics at 7200 bps-class intensity drives targeted rules, not one global threshold.

### Slide 10 - 23.35 Cr GMV desk

![deck 10](outputs/slides/deck_10.png)

Governance: PSI week 1 vs week 4 across every feature and the model score - max PSI 0.0012, all stable.

### Slide 11 - 23.35 Cr GMV desk

![deck 11](outputs/slides/deck_11.png)

Unit economics: landed fraud loss, dispute ops and margin, net risk-adjusted contribution per strategy at Rs 15 Cr/day.

### Slide 12 - 23.35 Cr GMV desk

![deck 12](outputs/slides/deck_12.png)

The rollout: 90-day champion-challenger canary with a 2% FPR kill-switch.

## Key verified numbers

- LightGBM PR-AUC 0.9532 / ROC 0.9988 / KS 0.971 (out-of-time test days 22-30)
- Hybrid tiered: recall 96.25%, FPR 1.24%, prevented Rs 30.0L
- Rules-only: recall 79.55%, blocked Rs 65.4L legit
- Chargeback recovery 29.42%; net write-off 235.28 bps
- Pipeline: 14-test pytest suite, hash-chain integrity, seed=42 determinism
