-- rules_v1: weekly monitoring rules over the ledger (SQLite).
-- Each rule creates one alert per account per week when the account breaks it.

-- Remove the helper table if it is left over from a previous run.
DROP TABLE IF EXISTS tx_w;
-- Make a temporary copy of all transactions with one extra column: the week number.
CREATE TEMP TABLE tx_w AS
-- julianday turns a date into a day number. Days since the start, divided by the window length (7 days), rounded down, gives the window number.
SELECT *, CAST((julianday(ts) - julianday(:start)) / :window AS INTEGER) AS wk FROM transactions;

-- Remove the alerts table from a previous run.
DROP TABLE IF EXISTS raw_alerts;
-- Create an empty table to hold every alert the rules raise.
-- metric is the measured value (for example 14 senders) and threshold is the rule's limit (10).
-- triggering_txn_ids lists the transactions that caused the alert, separated by commas.
CREATE TABLE raw_alerts (rule_id TEXT, subject_account TEXT, wk INTEGER, metric REAL, threshold REAL, triggering_txn_ids TEXT);

-- RULE 1, FAN-IN: 10 or more different senders paid one account in the same week.
INSERT INTO raw_alerts
-- Save the rule name, the receiving account, the week, how many different senders, the limit, and the transaction IDs.
SELECT 'fan_in_v1', to_account, wk, COUNT(DISTINCT from_account), 10, group_concat(txn_id)
-- Look at all transactions, but ignore cash deposits ("CASH" is not a real sender).
FROM tx_w WHERE from_account <> 'CASH'
-- Make one group per receiving account per week.
GROUP BY to_account, wk
-- Keep only the groups with 10 or more different senders.
HAVING COUNT(DISTINCT from_account) >= 10;

-- RULE 2, FAN-OUT: one account paid 10 or more different recipients in the same week.
INSERT INTO raw_alerts
-- Save the rule name, the sending account, the week, how many different recipients, the limit, and the transaction IDs.
SELECT 'fan_out_v1', from_account, wk, COUNT(DISTINCT to_account), 10, group_concat(txn_id)
-- Ignore cash rows.
FROM tx_w WHERE from_account <> 'CASH'
-- Make one group per sending account per week.
GROUP BY from_account, wk
-- Keep only the groups with 10 or more different recipients.
HAVING COUNT(DISTINCT to_account) >= 10;

-- RULE 3, STRUCTURING: 3 or more cash or cheque deposits just under $10,000 in a week, adding up to more than $10,000.
INSERT INTO raw_alerts
-- Save the rule name, the account receiving the deposits, the week, how many such deposits, the limit (3), and the transaction IDs.
SELECT 'structuring_v1', to_account, wk, COUNT(*), 3, group_concat(txn_id)
-- Only look at cash or cheque payments.
FROM tx_w
WHERE payment_format IN ('Cash', 'Cheque')
-- And only amounts from $8,000 up to just under $10,000.
  AND amount_usd >= 8000 AND amount_usd < 10000
-- Make one group per receiving account per week.
GROUP BY to_account, wk
-- Keep groups with at least 3 such deposits whose total is over $10,000.
HAVING COUNT(*) >= 3 AND SUM(amount_usd) > 10000;

-- RULE 4, RAPID MOVEMENT: at least $20,000 came in and at least 80 percent of it went out in the same week.
INSERT INTO raw_alerts
-- Save the rule name, the account, the week, the share sent out (out divided by in), the limit (0.8), and all IDs in and out.
SELECT 'rapid_movement_v1', i.acct, i.wk, o.amt_out / i.amt_in, 0.8, i.ids || ',' || o.ids
-- Subquery i: money IN per account per week, with the incoming transaction IDs.
FROM (SELECT to_account AS acct, wk, SUM(amount_usd) AS amt_in, group_concat(txn_id) AS ids
      FROM tx_w WHERE to_account <> 'CASH' GROUP BY to_account, wk) i
-- Subquery o: money OUT per account per week, with the outgoing transaction IDs.
JOIN (SELECT from_account AS acct, wk, SUM(amount_usd) AS amt_out, group_concat(txn_id) AS ids
      FROM tx_w WHERE from_account <> 'CASH' GROUP BY from_account, wk) o
-- Match the same account in the same week.
  ON i.acct = o.acct AND i.wk = o.wk
-- Keep weeks with at least $20,000 in and at least 80 percent of it sent out.
WHERE i.amt_in >= 20000 AND o.amt_out >= 0.8 * i.amt_in;