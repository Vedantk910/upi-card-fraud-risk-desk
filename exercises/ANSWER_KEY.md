# Exercise Answer Key

Verify your fixes before reading.

## 01_broken_velocity.sql
1. **Partition key**: `PARTITION BY user_id` → `PARTITION BY device_id`.
   Mule velocity is a *device* signal (multiple users, one device); partitioning
   by user makes the count 1-per-user and the burst disappears.
2. **Threshold**: `>= 4` → `>= 5`. Spec 1a fires on 5-12 rapid txns; the
   burst threshold is the 5th txn in the window.

## 02_broken_merchant_cb.sql
1. **Window width**: `RANGE BETWEEN 7 PRECEDING AND CURRENT ROW` spans 8
   calendar days. A "7-day rolling rate" needs `6 PRECEDING AND CURRENT ROW`
   (6 + current = 7).

## 03_broken_psi.py
1. **No mass protection**: zero-count bins make `log(0)` → NaN. Add a small
   epsilon to both distributions before normalizing
   (`b = np.concatenate([b, [1e-9]])`-style or `bp = (b + 1e-9) / (b + 1e-9).sum()`).
2. **Swapped direction**: `(bp - cp) * log(bp / cp)` returns the *negative* of
   PSI. PSI is defined as `sum((cp - bp) * log(cp / bp))` ≥ 0.
