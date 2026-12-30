"""Run the SQL rules, build the alerts table, label alerts from the answer key, and split by time.

Run:  python -m aml_triage.rules
"""
# sqlite3 lets Python talk to the database file.
import sqlite3

# numpy for quick maths, pandas for tables.
import numpy as np
import pandas as pd

# Our shared settings (dates, paths, versions).
from . import config as C


def run_rules(con):
    """Run every statement in rules.sql and return the alerts as a table."""
    # Read the whole rules.sql file as text.
    sql = (C.ROOT / "aml_triage" / C.RULES_FILE).read_text()
    # Throw away comment lines (they start with --), keep everything else.
    sql = "\n".join(line for line in sql.splitlines() if not line.strip().startswith("--"))
    # Split the file into separate statements at each semicolon, and skip empty pieces.
    for stmt in [s.strip() for s in sql.split(";") if s.strip()]:
        # If the statement uses :start, pass the real start date as a proper text value.
        if ":start" in stmt:
            con.execute(stmt, {"start": C.START, "window": C.WINDOW_DAYS})
        # Otherwise just run it.
        else:
            con.execute(stmt)
    # Save the changes to the database.
    con.commit()
    # Read all the alerts the rules created into a pandas table.
    raw = pd.read_sql("SELECT * FROM raw_alerts", con)
    # Turn the start date into a real date object.
    start = pd.Timestamp(C.START)
    # Each alert's window starts on day (week number x 7) after the start.
    raw["window_start"] = [start + pd.Timedelta(days=C.WINDOW_DAYS * int(w)) for w in raw.wk]
    # Each window is 7 days long.
    raw["window_end"] = raw.window_start + pd.Timedelta(days=C.WINDOW_DAYS)
    # Sort by date, then rule, then account, so the order is always the same.
    raw = raw.sort_values(["window_start", "rule_id", "subject_account"], kind="mergesort").reset_index(drop=True)
    # Give each alert an ID like AL-00001 in that order.
    raw["alert_id"] = [f"AL-{i:05d}" for i in range(1, len(raw) + 1)]
    # Record which version of the rules made these alerts.
    raw["rule_version"] = C.RULE_VERSION
    # Hand back the table.
    return raw


def label_alerts(alerts, tx):
    """An alert is a true case (1) if its account touched a laundering transaction in that week."""
    # Keep only the laundering transactions (the answer key).
    bad = tx[tx.is_laundering == 1].copy()
    # Turn their time text into real timestamps.
    bad["ts"] = pd.to_datetime(bad.ts)
    # Stack the senders and the receivers into one list of (account, time) pairs.
    touched = pd.concat([bad[["from_account", "ts"]].rename(columns={"from_account": "acct"}),
                         bad[["to_account", "ts"]].rename(columns={"to_account": "acct"})])
    # Work out the week number of each one, the same way the SQL does.
    touched["wk"] = ((touched.ts - pd.Timestamp(C.START)).dt.days // C.WINDOW_DAYS).astype(int)
    # Make a set of (account, week) pairs that touched laundering. Sets make lookups instant.
    hit = set(zip(touched.acct, touched.wk))
    # Label each alert 1 if its (account, week) is in the set, otherwise 0.
    alerts["label"] = [int((a, w) in hit) for a, w in zip(alerts.subject_account, alerts.wk)]
    # Hand back the alerts with their labels.
    return alerts


def split_by_time(alerts):
    """Earliest 60% of alerts are train, next 20% validation, last 20% test. A week is never split."""
    # If the split is pinned to fixed windows (AMLworld), use it, so different rule versions use the same days.
    if C.SPLIT_WINDOWS:
        alerts["split"] = alerts.wk.map({w: s for s, ws in C.SPLIT_WINDOWS.items() for w in ws})
        return alerts
    # Count how many alerts each week has, in week order.
    weeks = alerts.groupby("wk").size().sort_index()
    # Running share of all alerts up to and including each week (goes from small up to 1.0).
    cum = weeks.cumsum() / weeks.sum()
    # Weeks up to 60% are train, up to 80% are validation, the rest are test.
    split = {w: "train" if c <= 0.6 else "valid" if c <= 0.8 + 1e-9 else "test" for w, c in cum.items()}
    # Give every alert the split of its week.
    alerts["split"] = alerts.wk.map(split)
    # Hand back the alerts with their split.
    return alerts


def rule_recall(con, alerts):
    """Share of laundering transactions that appear in at least one alert."""
    # Start an empty set to collect every transaction ID that triggered any alert.
    trig = set()
    # Each alert stores its IDs as one comma-separated text, so split it and add them all.
    for ids in alerts.triggering_txn_ids:
        trig.update(ids.split(","))
    # Get the IDs of all laundering transactions.
    bad = pd.read_sql("SELECT txn_id FROM transactions WHERE is_laundering = 1", con).txn_id
    # The share of laundering IDs that were caught: True counts as 1, False as 0, so the mean is the share.
    return float(np.mean([t in trig for t in bad]))


def main():
    # Open the database.
    con = sqlite3.connect(C.LEDGER_DB)
    # Step 1: run the rules.
    alerts = run_rules(con)
    # Load the columns needed for labelling.
    tx = pd.read_sql("SELECT txn_id, ts, from_account, to_account, is_laundering FROM transactions", con)
    # Step 2: label every alert.
    alerts = label_alerts(alerts, tx)
    # Step 3: split by time.
    alerts = split_by_time(alerts)
    # Step 4: how much laundering did the rules catch at all?
    rr = rule_recall(con, alerts)
    # Store dates as plain text in the database.
    alerts["window_start"] = alerts.window_start.dt.strftime("%Y-%m-%d")
    alerts["window_end"] = alerts.window_end.dt.strftime("%Y-%m-%d")
    # The columns we want to keep, in a sensible order.
    cols = ["alert_id", "rule_id", "rule_version", "subject_account", "wk", "window_start", "window_end",
            "metric", "threshold", "triggering_txn_ids", "label", "split"]
    # Save the alerts table, replacing any older one.
    alerts[cols].to_sql("alerts", con, index=False, if_exists="replace")
    # The raw table is no longer needed.
    con.execute("DROP TABLE IF EXISTS raw_alerts")
    # Save and print a report.
    con.commit()
    # Alerts and true cases per rule.
    print(alerts.groupby("rule_id").agg(n=("label", "size"), true=("label", "sum")))
    # Alerts, true cases and number of weeks per split.
    print(alerts.groupby("split").agg(n=("label", "size"), true=("label", "sum"), weeks=("wk", "nunique")))
    # The headline numbers.
    print(f"alerts: {len(alerts):,}  false-alarm share: {1 - alerts.label.mean():.1%}  "
          f"rule recall on laundering transactions: {rr:.1%}")
    # Close the database.
    con.close()


# Run main() when started with: python -m aml_triage.rules
if __name__ == "__main__":
    main()