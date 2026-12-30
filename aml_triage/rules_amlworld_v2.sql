-- rules_amlworld_v2: monitoring rules redesigned for IBM AMLworld, tuned on the training days (Sept 1-4) only.
-- Kept from v1: fan-in, fan-out, structuring. Dropped: rapid movement (0.36% precision, 4,300 alerts a day on
-- training days, adding only 2.5 points of recall). Added: two rules on ACH payments between accounts that have
-- never transacted before, which carried 75% of training-day laundering at 13 times the normal rate.

-- Remove helper tables left over from a previous run.
DROP TABLE IF EXISTS tx_w;
-- All transactions with their window number, exactly as in v1.
CREATE TEMP TABLE tx_w AS
SELECT *, CAST((julianday(ts) - julianday(:start)) / :window AS INTEGER) AS wk FROM transactions;

-- The first time each sender-receiver pair ever transacted. A payment at that time is a "new counterparty" payment.
DROP TABLE IF EXISTS pair_first;
CREATE TEMP TABLE pair_first AS
SELECT from_account, to_account, MIN(ts) AS first_ts FROM tx_w GROUP BY from_account, to_account;

-- New-counterparty ACH payments only.
DROP TABLE IF EXISTS new_ach;
CREATE TEMP TABLE new_ach AS
SELECT t.* FROM tx_w t JOIN pair_first p
  ON t.from_account = p.from_account AND t.to_account = p.to_account AND t.ts = p.first_ts
WHERE t.payment_format = 'ACH';

DROP TABLE IF EXISTS raw_alerts;
CREATE TABLE raw_alerts (rule_id TEXT, subject_account TEXT, wk INTEGER, metric REAL, threshold REAL, triggering_txn_ids TEXT);

-- FAN-IN (from v1): 10 or more different senders in one window.
INSERT INTO raw_alerts
SELECT 'fan_in_v1', to_account, wk, COUNT(DISTINCT from_account), 10, group_concat(txn_id)
FROM tx_w WHERE from_account <> 'CASH'
GROUP BY to_account, wk
HAVING COUNT(DISTINCT from_account) >= 10;

-- FAN-OUT (from v1): 10 or more different recipients in one window.
INSERT INTO raw_alerts
SELECT 'fan_out_v1', from_account, wk, COUNT(DISTINCT to_account), 10, group_concat(txn_id)
FROM tx_w WHERE from_account <> 'CASH'
GROUP BY from_account, wk
HAVING COUNT(DISTINCT to_account) >= 10;

-- STRUCTURING (from v1): 3 or more cash or cheque deposits between $8,000 and $10,000, over $10,000 in total.
INSERT INTO raw_alerts
SELECT 'structuring_v1', to_account, wk, COUNT(*), 3, group_concat(txn_id)
FROM tx_w
WHERE payment_format IN ('Cash', 'Cheque') AND amount_usd >= 8000 AND amount_usd < 10000
GROUP BY to_account, wk
HAVING COUNT(*) >= 3 AND SUM(amount_usd) > 10000;

-- NEW: 2 or more ACH payments RECEIVED from first-time senders in one window, at least $1,000 in total.
-- Gathering money from accounts it has never dealt with is the placement and layering step.
INSERT INTO raw_alerts
SELECT 'new_cp_ach_in_v2', to_account, wk, COUNT(*), 2, group_concat(txn_id)
FROM new_ach
GROUP BY to_account, wk
HAVING COUNT(*) >= 2 AND SUM(amount_usd) >= 1000;

-- NEW: 2 or more ACH payments SENT to first-time recipients in one window, at least $1,000 in total.
-- Spreading money to accounts it has never dealt with is the scatter step.
INSERT INTO raw_alerts
SELECT 'new_cp_ach_out_v2', from_account, wk, COUNT(*), 2, group_concat(txn_id)
FROM new_ach
GROUP BY from_account, wk
HAVING COUNT(*) >= 2 AND SUM(amount_usd) >= 1000;
