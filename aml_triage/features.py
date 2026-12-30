"""Deterministic features computed from an evidence bundle. No language-model text is ever used."""
# numpy for maths, pandas for tables and dates.
import numpy as np
import pandas as pd

from . import config as C

# The four rule names, used to make one yes/no feature per rule.
# (Set in config: the 4 original rules on our bank, the redesigned set on AMLworld.)
RULES = list(C.RULE_IDS)
# Turn risk ratings into numbers the model can use.
RISK = {"low": 0, "medium": 1, "high": 2}

# The 36 features, in 4 groups. The order matters: the model always sees them in this order.
FEATURE_GROUPS = {
    "behaviour": ["turnover_vs_expected", "change_vs_baseline", "cash_share", "foreign_ccy_share", "window_in_usd",
                  "window_out_usd", "account_age_days", "kyc_risk", "is_business"],
    "graph": ["in_degree", "out_degree", "fan_ratio", "two_hop_reach", "in_cycle", "n_cycles",
              "escalated_1hop", "escalated_2hop", "media_hits", "prior_escalations", "prior_alerts"],
    "timing": ["passthrough_hours", "share_out_within_48h", "burst_24h", "night_share", "median_amount", "round_share"],
    "rule": ["rule_" + r for r in RULES] + ["rule_excess", "amount_near_10k_share"],
}
# One flat list of all feature names, in order.
FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]
# Just the rule features, for the "rules only" baseline model we compare against later.
RULE_ONLY = FEATURE_GROUPS["rule"]

# Plain-English names, shown to analysts as the reasons behind a score.
LABELS = {
    "turnover_vs_expected": "Window turnover vs declared monthly volume",
    "change_vs_baseline": "Activity vs the account's own prior 4 weeks",
    "cash_share": "Share of value in cash or cheque",
    "foreign_ccy_share": "Share of value in foreign currency",
    "window_in_usd": "Money in during the window",
    "window_out_usd": "Money out during the window",
    "account_age_days": "Account age",
    "kyc_risk": "KYC risk rating",
    "is_business": "Business customer",
    "in_degree": "Distinct senders",
    "out_degree": "Distinct recipients",
    "fan_ratio": "Fan ratio (senders vs recipients)",
    "two_hop_reach": "Accounts reached in 2 hops",
    "in_cycle": "Money flows in a loop through the account",
    "n_cycles": "Number of loops found",
    "escalated_1hop": "Direct counterparty previously escalated",
    "escalated_2hop": "Escalated account 2 hops away",
    "media_hits": "Adverse media hits",
    "prior_escalations": "Earlier alerts escalated",
    "prior_alerts": "Earlier alerts",
    "passthrough_hours": "Median hours from money in to money out",
    "share_out_within_48h": "Share of inflow sent out within 48h",
    "burst_24h": "Most transactions in any 24 hours",
    "night_share": "Share of activity between midnight and 5am",
    "median_amount": "Median transaction amount",
    "round_share": "Share of round-number amounts",
    "rule_excess": "How far over the rule threshold",
    "amount_near_10k_share": "Share of deposits between $8k and $10k",
}
# Add a plain name for each rule's yes/no feature.
for r in RULES:
    LABELS["rule_" + r] = f"Rule fired: {r}"


def compute(bundle):
    """Turn one evidence bundle into a dictionary of 36 numbers."""
    # The alert's basic facts.
    al = bundle["alert"]
    # The account under investigation.
    a = al["subject_account"]
    # The start and end of the alert week, as real dates.
    ws, we = pd.Timestamp(al["window_start"]), pd.Timestamp(al["window_end"])
    # All transactions in the bundle as a table.
    tx = pd.DataFrame(list(bundle["txns"].values()))
    # Keep only the subject's own transactions (the bundle can also hold a neighbour's history).
    tx = tx[(tx.from_account == a) | (tx.to_account == a)] if len(tx) else tx
    # Start every feature at 0, so a missing value never breaks the model.
    f = dict.fromkeys(FEATURES, 0.0)

    # ---------- behaviour and timing, from the transactions ----------
    if len(tx):
        # Turn time text into real timestamps.
        tx["ts"] = pd.to_datetime(tx.ts)
        # The alert week.
        win = tx[(tx.ts >= ws) & (tx.ts < we)]
        # The 4 weeks before it: the account's own normal.
        base = tx[tx.ts < ws]
        # Money in and money out during the alert week.
        inn, out = win[win.to_account == a], win[win.from_account == a]
        f["window_in_usd"] = float(inn.amount_usd.sum())
        f["window_out_usd"] = float(out.amount_usd.sum())
        # Total activity this week.
        vol = f["window_in_usd"] + f["window_out_usd"]
        # Average weekly activity over the 4 weeks before.
        # (4 earlier weeks on our synthetic bank; 3 earlier days on AMLworld.)
        base_weekly = base.amount_usd.sum() / (C.HISTORY_DAYS / C.WINDOW_DAYS)
        # How much bigger this week is than normal, on a log scale (0 means the same as usual).
        f["change_vs_baseline"] = float(np.log1p(vol) - np.log1p(base_weekly))
        if len(win):
            # Share of this week's value moved as cash or cheque.
            f["cash_share"] = float(win[win.payment_format.isin(["Cash", "Cheque"])].amount_usd.sum() / max(vol, 1))
            # Share of this week's value in a foreign currency.
            f["foreign_ccy_share"] = float(win[win.currency != "US Dollar"].amount_usd.sum() / max(vol, 1))
            # Share of transactions between midnight and 5am.
            f["night_share"] = float((win.ts.dt.hour < 5).mean())
            # The typical (median) transaction size.
            f["median_amount"] = float(win.amount_usd.median())
            # Share of suspiciously round amounts (whole hundreds).
            f["round_share"] = float(((win.amount_usd % 100) < 1).mean())
            # Times as seconds, sorted, for the burst calculation.
            times = np.sort(win.ts.values.astype("datetime64[s]").astype(np.int64))
            # For each transaction, find where the window 24 hours later ends.
            j = np.searchsorted(times, times + 86400)
            # The most transactions packed into any 24 hours.
            f["burst_24h"] = float((j - np.arange(len(times))).max())
            # Deposits received this week.
            dep = win[win.to_account == a]
            if len(dep):
                # Share of deposits sitting just under the $10,000 reporting limit.
                f["amount_near_10k_share"] = float(((dep.amount_usd >= 8000) & (dep.amount_usd < 10000)).mean())
        # Pass-through: how quickly does money that comes in go back out?
        if len(inn) and len(out):
            # Arrival times of incoming money, in seconds, sorted.
            tin = np.sort(inn.ts.values.astype("datetime64[s]").astype(np.int64))
            gaps = []
            # For each outgoing payment, find the latest incoming payment before it.
            for t in out.ts.values.astype("datetime64[s]").astype(np.int64):
                k = np.searchsorted(tin, t) - 1
                # If money had arrived before it, record the gap in hours.
                if k >= 0:
                    gaps.append((t - tin[k]) / 3600)
            # The typical gap. 999 means "never passed straight through".
            f["passthrough_hours"] = float(np.median(gaps)) if gaps else 999.0
            # How much of the incoming money left again within 48 hours.
            fast = 0.0
            for r in inn.itertuples():
                # Money sent out within 48 hours after this payment arrived.
                fast_out = out[(out.ts >= r.ts) & (out.ts <= r.ts + pd.Timedelta(hours=48))].amount_usd.sum()
                # Count at most the amount that came in.
                fast += min(r.amount_usd, fast_out)
            # As a share of all incoming money (capped at 1.5 in case payments overlap).
            f["share_out_within_48h"] = float(min(fast / max(f["window_in_usd"], 1), 1.5))
        else:
            # No in-and-out this week, so no pass-through.
            f["passthrough_hours"] = 999.0

    # ---------- profile ----------
    # The subject's KYC profile, if the agent fetched it.
    k = bundle["kyc"].get(bundle["subject_kyc_id"])
    if k:
        # Declared monthly volume turned into a weekly figure (at least $100, so we never divide by zero).
        exp_weekly = max(k["expected_monthly_usd"], 100) / 4.3
        # This week's activity compared with what the customer said, on a log scale.
        f["turnover_vs_expected"] = float(np.log1p((f["window_in_usd"] + f["window_out_usd"]) / exp_weekly))
        # How long the customer has been with the bank.
        f["account_age_days"] = float((ws - pd.Timestamp(k["onboarded_on"])).days)
        # Risk rating as 0, 1 or 2.
        f["kyc_risk"] = float(RISK.get(k["risk_rating"], 1))
        # 1 for a business, 0 for a person.
        f["is_business"] = float(k["customer_type"] == "business")

    # ---------- network ----------
    # The graph tool's result (empty if it was not called).
    g = bundle["graph"] or {}
    # Number of different senders and recipients.
    f["in_degree"] = float(g.get("in_degree", 0))
    f["out_degree"] = float(g.get("out_degree", 0))
    # Positive means many senders and few recipients (fan-in shape); negative means the opposite.
    f["fan_ratio"] = float(np.log1p(f["in_degree"]) - np.log1p(f["out_degree"]))
    # How far the money network spreads in two steps, on a log scale.
    f["two_hop_reach"] = float(np.log1p(g.get("two_hop_count", 0)))
    # Money loops through the account: how many, and yes/no.
    f["n_cycles"] = float(len(g.get("cycles", [])))
    f["in_cycle"] = float(f["n_cycles"] > 0)
    # Previously escalated accounts nearby, one and two steps away.
    near = g.get("escalated_nearby", [])
    f["escalated_1hop"] = float(sum(1 for n in near if n["hops"] == 1))
    f["escalated_2hop"] = float(sum(1 for n in near if n["hops"] == 2))
    # News hits about the subject.
    f["media_hits"] = float(sum(1 for m in bundle["media"] if m["entity_id"] == "E" + a[1:]))
    # Earlier alerts, and how many of them were escalated.
    f["prior_alerts"] = float(len(bundle["prior_alerts"]))
    f["prior_escalations"] = float(sum(1 for p in bundle["prior_alerts"] if p["disposition"] == "escalated"))

    # ---------- rule context ----------
    # One yes/no feature per rule.
    for r in RULES:
        f["rule_" + r] = float(al["rule_id"] == r)
    # How far over the limit: 15 senders against a limit of 10 gives 1.5.
    f["rule_excess"] = float(al["metric"] / al["threshold"]) if al["threshold"] else 0.0
    # Hand back all 36 numbers.
    return f