"""Read-only investigation tools.

Every tool reads from a read-only snapshot of the ledger, returns plain data with
record IDs, and never sees the is_laundering label. The ToolRunner logs every call
(arguments + result hash) before the result is used.
"""
# For the database file.
import sqlite3
# A dictionary that creates a default value the first time a key is used.
from collections import defaultdict

# numpy for fast array maths, pandas for tables.
import numpy as np
import pandas as pd

# Shared settings, and the hashing helpers from audit.py.
from . import config as C
from .audit import canonical, sha256

# The transaction columns the tools may see. Notice: no is_laundering.
TX_COLS = ["txn_id", "ts", "from_account", "to_account", "amount_usd", "currency", "payment_format"]


class LedgerStore:
    """A fast, read-only, in-memory copy of one snapshot of the ledger."""

    def __init__(self, path=C.LEDGER_DB):
        # Open the database in read-only mode (mode=ro). Any attempt to write would fail.
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        # Load only the allowed columns. The label never enters memory here.
        tx = pd.read_sql("SELECT " + ", ".join(TX_COLS) + " FROM transactions", con)
        # A short fingerprint of this data snapshot, so the audit log records which data was used.
        self.snapshot_id = sha256(canonical([len(tx), tx.txn_id.iloc[0], tx.txn_id.iloc[-1],
                                             float(tx.amount_usd.sum())]))[:16]
        # Convert each timestamp to seconds since 1970, so time comparisons are fast number comparisons.
        tx["t"] = pd.to_datetime(tx.ts).values.astype("datetime64[s]").astype(np.int64)
        # Keep the table.
        self.tx = tx
        # Keep plain numpy arrays of the main columns, which are much faster to index than pandas columns.
        self.t = tx.t.values
        self.frm = tx.from_account.values
        self.to = tx.to_account.values
        self.usd = tx.amount_usd.values
        self.ids = tx.txn_id.values
        # The index: for each sender, the row positions of everything they sent.
        self.by_from = {k: v.values for k, v in tx.groupby("from_account").groups.items()}
        # And for each receiver, the row positions of everything they received.
        self.by_to = {k: v.values for k, v in tx.groupby("to_account").groups.items()}
        # KYC profiles and account details, looked up by account ID.
        self.kyc = pd.read_sql("SELECT * FROM kyc_profiles", con).set_index("account_id")
        self.accounts = pd.read_sql("SELECT * FROM accounts", con).set_index("account_id")
        # News hits.
        self.media = pd.read_sql("SELECT * FROM adverse_media", con)
        # Past alerts. Their labels stand in for past analyst decisions, used only after a delay.
        al = pd.read_sql("SELECT alert_id, rule_id, subject_account, window_start, window_end, label FROM alerts", con)
        # The date each alert's window ended, as a real date.
        al["we"] = pd.to_datetime(al.window_end)
        self.alerts = al
        # Everything is in memory now, so close the database.
        con.close()

    @staticmethod
    def sec(date):
        """Turn a date like '2026-03-02' into seconds since 1970."""
        # pandas gives nanoseconds, so divide by a billion.
        return int(pd.Timestamp(date).value // 10**9)

    def rows(self, acct, start, end, direction="both"):
        """Row positions of an account's transactions between start (included) and end (not included)."""
        # Turn the dates into seconds.
        s, e = self.sec(start), self.sec(end)
        # Collect the candidate rows here.
        parts = []
        # Payments the account sent.
        if direction in ("both", "out"):
            parts.append(self.by_from.get(acct, np.empty(0, dtype=np.int64)))
        # Payments the account received.
        if direction in ("both", "in"):
            parts.append(self.by_to.get(acct, np.empty(0, dtype=np.int64)))
        # Join them and remove duplicates (unique also sorts them).
        idx = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
        # Keep only the rows inside the time window.
        return idx[(self.t[idx] >= s) & (self.t[idx] < e)]

    def records(self, idx):
        """Turn row positions into a list of transaction dictionaries."""
        return self.tx.iloc[idx][TX_COLS].to_dict("records")

    def escalated_accounts(self, as_of):
        """Accounts escalated in alerts that were already decided by this date (allowing a one-week delay)."""
        # Only alerts whose window ended at least a week before this date count.
        cutoff = pd.Timestamp(as_of) - pd.Timedelta(days=C.DISPOSITION_LAG_DAYS)
        a = self.alerts
        # Return the set of accounts whose earlier alert was escalated (label 1) before the cutoff.
        return set(a[(a.label == 1) & (a.we <= cutoff)].subject_account)


# ---------------------------------------------------------------- the five tools

def account_history(store, account_id, start, end):
    """Every transaction the account sent or received between two dates, with totals."""
    # Find the rows and turn them into records, in time order.
    recs = store.records(np.sort(store.rows(account_id, start, end)))
    # Total money received.
    tin = sum(r["amount_usd"] for r in recs if r["to_account"] == account_id)
    # Total money sent.
    tout = sum(r["amount_usd"] for r in recs if r["from_account"] == account_id)
    # Return plain data the agent and the scorer can use.
    return {"account_id": account_id, "start": str(start), "end": str(end), "transactions": recs,
            "total_in_usd": round(tin, 2), "total_out_usd": round(tout, 2), "count": len(recs)}


def _out_neighbors(store, node, s, e):
    """Helper: the accounts this node paid between times s and e (in seconds)."""
    # The rows this node sent.
    idx = store.by_from.get(node)
    # If it never sent anything, there are no neighbours.
    if idx is None:
        return set()
    # Keep only payments in the time window.
    m = (store.t[idx] >= s) & (store.t[idx] < e)
    # Return the set of receivers.
    return set(store.to[idx[m]])


def counterparty_graph(store, account_id, start, end, hops=2, as_of=None):
    """Who the account traded with (1 and 2 hops), short money loops, and nearby escalated accounts."""
    # The window in seconds, for the loop search.
    s, e = store.sec(start), store.sec(end)
    # The account's own transactions in the window.
    one = store.rows(account_id, start, end)
    # Edges: for each (from, to) pair, keep [total dollars, number of payments, list of IDs].
    edges = defaultdict(lambda: [0.0, 0, []])
    # The accounts one hop away.
    nbrs = set()
    # Go through the account's own transactions.
    for i in one:
        # Who sent it and who received it.
        f, t = store.frm[i], store.to[i]
        # Add this payment to its edge.
        k = edges[(f, t)]
        k[0] += store.usd[i]; k[1] += 1; k[2].append(store.ids[i])
        # The other side of the payment is a 1-hop neighbour.
        nbrs.add(t if f == account_id else f)
    # CASH is not a real account, so it is not a neighbour.
    nbrs.discard("CASH")
    # The accounts two hops away.
    two = set()
    # Only go further if two hops were asked for.
    if hops >= 2:
        # Look at each neighbour's own activity (capped at 300 neighbours to stay fast).
        for n in list(nbrs)[:300]:
            for i in store.rows(n, start, end):
                f, t = store.frm[i], store.to[i]
                # Skip payments with our own account, already counted above.
                if account_id in (f, t):
                    continue
                # Add the payment to its edge (dollars and count only, no IDs for 2-hop edges).
                k = edges[(f, t)]
                k[0] += store.usd[i]; k[1] += 1
                # The other side is two hops away.
                two.add(t if f == n else f)
        # Remove anything already counted as 1 hop, the account itself, and CASH.
        two -= nbrs | {account_id, "CASH"}
    # Look for money loops of 2 to 4 steps that start and end at our account (depth-first search).
    cycles, stack, visited = [], [(account_id, [account_id])], 0
    # Keep exploring paths until there are none left, with a safety cap of 4,000 steps.
    while stack and visited < 4000:
        # Take the most recent path to extend.
        node, path = stack.pop()
        visited += 1
        # Try every account this node paid in the window.
        for nxt in _out_neighbors(store, node, s, e):
            # Back at the start after at least 2 steps: a loop.
            if nxt == account_id and len(path) >= 2:
                cycles.append(path + [account_id])
            # Otherwise keep going, if this account is new on the path and the path is short enough.
            elif nxt not in path and len(path) < 4 and nxt != "CASH":
                stack.append((nxt, path + [nxt]))
    # Accounts escalated before this alert (no peeking at the future).
    esc = store.escalated_accounts(as_of or start)
    # Escalated accounts among the 1-hop neighbours, then among the 2-hop ones.
    near = sorted([{"account_id": a, "hops": 1} for a in nbrs & esc], key=lambda d: d["account_id"]) + \
           sorted([{"account_id": a, "hops": 2} for a in two & esc], key=lambda d: d["account_id"])
    # Number of different senders and recipients.
    in_deg = len({f for (f, t) in edges if t == account_id})
    out_deg = len({t for (f, t) in edges if f == account_id})
    # Turn the edges into a plain list, sorted so the output is always in the same order.
    edge_list = [{"from": f, "to": t, "usd": round(v[0], 2), "count": v[1], "txn_ids": sorted(v[2])}
                 for (f, t), v in sorted(edges.items())]
    # Return the summary.
    return {"account_id": account_id, "start": str(start), "end": str(end), "in_degree": in_deg, "out_degree": out_deg,
            "one_hop": sorted(nbrs), "two_hop_count": len(two), "edges": edge_list,
            "cycles": cycles[:10], "escalated_nearby": near[:20]}


def kyc_profile(store, account_id):
    """The customer's profile from account opening."""
    # Say so plainly if there is no profile.
    if account_id not in store.kyc.index:
        return {"account_id": account_id, "found": False}
    # Turn the profile row into a dictionary.
    r = store.kyc.loc[account_id].to_dict()
    # Add the name and bank, and mark it as found.
    r.update({"account_id": account_id, "found": True,
              "entity_name": store.accounts.loc[account_id, "entity_name"],
              "bank_id": store.accounts.loc[account_id, "bank_id"]})
    return r


def adverse_media(store, account_id):
    """News hits about the account holder."""
    # The holder's entity ID is the account number with E instead of A.
    ent = "E" + account_id[1:]
    # Every news record for that entity.
    hits = store.media[store.media.entity_id == ent].to_dict("records")
    return {"account_id": account_id, "hits": hits}


def prior_alerts(store, account_id, before):
    """Earlier alerts on this account that had been decided by this date."""
    # Only alerts decided at least a week earlier count.
    cutoff = pd.Timestamp(before) - pd.Timedelta(days=C.DISPOSITION_LAG_DAYS)
    a = store.alerts
    # This account's earlier alerts.
    prev = a[(a.subject_account == account_id) & (a.we <= cutoff)]
    # Return each one with its outcome.
    return {"account_id": account_id, "before": str(before),
            "alerts": [{"alert_id": r.alert_id, "rule_id": r.rule_id, "window_start": r.window_start,
                        "disposition": "escalated" if r.label else "closed"} for r in prev.itertuples()]}


# A name-to-function lookup, so tools can be called by name (which is how an LLM asks for them).
TOOLS = {"account_history": account_history, "counterparty_graph": counterparty_graph,
         "kyc_profile": kyc_profile, "adverse_media": adverse_media, "prior_alerts": prior_alerts}

# Descriptions of each tool in the format Claude expects. Used on Day 6, when Claude plans the investigation.
TOOL_SCHEMAS = [
    {"name": "account_history", "description": "Transactions for one account between two dates (end exclusive).",
     "input_schema": {"type": "object", "properties": {"account_id": {"type": "string"}, "start": {"type": "string"},
                                                       "end": {"type": "string"}}, "required": ["account_id", "start", "end"]}},
    {"name": "counterparty_graph", "description": "Who the account traded with (1 and 2 hops), short cycles, and nearby previously escalated accounts.",
     "input_schema": {"type": "object", "properties": {"account_id": {"type": "string"}, "start": {"type": "string"},
                                                       "end": {"type": "string"}, "hops": {"type": "integer"}},
                      "required": ["account_id", "start", "end"]}},
    {"name": "kyc_profile", "description": "Customer profile: type, sector, expected monthly volume, risk rating.",
     "input_schema": {"type": "object", "properties": {"account_id": {"type": "string"}}, "required": ["account_id"]}},
    {"name": "adverse_media", "description": "News hits about the account holder.",
     "input_schema": {"type": "object", "properties": {"account_id": {"type": "string"}}, "required": ["account_id"]}},
    {"name": "prior_alerts", "description": "Earlier alerts on this account and their outcomes.",
     "input_schema": {"type": "object", "properties": {"account_id": {"type": "string"}, "before": {"type": "string"}},
                      "required": ["account_id", "before"]}},
]


class ToolRunner:
    """Runs tools for one investigation: enforces a budget, logs every call, keeps every result."""

    def __init__(self, store, audit, run_id, budget=12):
        # The data, the audit log, the run's ID, and the maximum number of tool calls.
        self.store, self.audit, self.run_id, self.budget = store, audit, run_id, budget
        # Every call made so far.
        self.calls = []

    def call(self, name, **args):
        # Refuse once the budget is used up, so an agent can never loop forever.
        if len(self.calls) >= self.budget:
            raise RuntimeError("tool budget exhausted")
        # Refuse unknown tool names.
        if name not in TOOLS:
            raise ValueError(f"unknown tool {name}")
        # Run the tool.
        result = TOOLS[name](self.store, **args)
        # Store the full result once and get its hash.
        h = self.audit.put_blob(result)
        # Log the call: which tool, which arguments, and the hash of what it returned.
        self.audit.log(self.run_id, "tool_call", {"seq": len(self.calls) + 1, "tool": name, "args": args, "result_hash": h})
        # Keep the call and its result for building the evidence bundle.
        self.calls.append({"tool": name, "args": args, "result": result, "result_hash": h})
        # Hand the result back.
        return result