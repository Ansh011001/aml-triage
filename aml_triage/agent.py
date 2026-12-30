"""Investigation agent.

Two planners share the same tools, budget and logging:
  * PlaybookPlanner: a fixed playbook per rule with follow-ups. Default, no network needed.
  * ClaudePlanner: Claude chooses the tools in a loop. Used when AML_PLANNER=claude.

Either way the output is the same: an evidence bundle built from the tool results.
The bundle, not the model's text, feeds the scorer and the writer.
"""
# For turning data into text for Claude.
import json
# For reading settings such as AML_PLANNER from the environment.
import os

# For date maths.
import pandas as pd

# Shared settings, the tool descriptions, and the ToolRunner.
from . import config as C
from .tools import TOOL_SCHEMAS, ToolRunner


def _d(ts, days=0):
    """Helper: a date moved by some number of days, as text like '2026-03-02'."""
    return (pd.Timestamp(ts) + pd.Timedelta(days=days)).strftime("%Y-%m-%d")


class PlaybookPlanner:
    """A fixed investigation checklist, plus follow-ups that react to the evidence."""
    # The planner's name and version, written into the audit log.
    name = "playbook"
    version = "playbook_v1"

    def investigate(self, alert, runner):
        # Unpack the alert: the account and its 7-day window.
        a, ws, we = alert["subject_account"], alert["window_start"], alert["window_end"]
        # 1. History for the alert week plus the 4 weeks before it (the "normal" baseline).
        runner.call("account_history", account_id=a, start=_d(ws, -C.HISTORY_DAYS), end=we)
        # 2. The customer's profile.
        runner.call("kyc_profile", account_id=a)
        # 3. The network around the account during the alert week, with no peeking past its start.
        g = runner.call("counterparty_graph", account_id=a, start=ws, end=we, hops=2, as_of=ws)
        # 4. Earlier alerts and news.
        runner.call("prior_alerts", account_id=a, before=ws)
        runner.call("adverse_media", account_id=a)
        # Follow-up A: money loops back, so check who else is in the loop (up to 2 accounts).
        if g["cycles"]:
            for m in sorted({n for c in g["cycles"][:2] for n in c} - {a})[:2]:
                runner.call("kyc_profile", account_id=m)
        # Find the two biggest recipients of the account's money this week.
        biggest = sorted([e for e in g["edges"] if e["from"] == a and e["to"] != "CASH"], key=lambda e: -e["usd"])[:2]
        # Follow-up B: for these rules, check where the money went.
        if alert["rule_id"].startswith(("rapid", "fan_in", "structuring", "new_cp_ach_in")):
            for e in biggest:
                # Leave room in the budget for the last follow-up.
                if len(runner.calls) < runner.budget - 1:
                    runner.call("kyc_profile", account_id=e["to"])
        # Follow-up C: an escalated account is nearby, so pull its activity this week.
        if g["escalated_nearby"] and len(runner.calls) < runner.budget:
            runner.call("account_history", account_id=g["escalated_nearby"][0]["account_id"], start=ws, end=we)
        # Say how the investigation ended, for the audit log.
        return {"planner": self.name, "stop_reason": "playbook_complete"}


class ClaudePlanner:
    """Claude decides which tools to call. Same tools, budget and logging as the playbook."""
    name = "claude"
    version = "claude_planner_v1"

    def __init__(self, model=None):
        # Imported here, so the project still runs for people without the anthropic package.
        import anthropic
        # The client reads ANTHROPIC_API_KEY from the environment (loaded from .env by config.py).
        self.client = anthropic.Anthropic()
        # Haiku by default: cheap for testing. Sonnet for the showcase.
        self.model = model or os.environ.get("AML_CLAUDE_MODEL", "claude-haiku-5-5")
        # The playbook instructions.
        self.system = (C.ROOT / "prompts" / "playbook_v1.md").read_text()
        # Running total of tokens used, for the cost report.
        self.usage = {"input": 0, "output": 0}

    def investigate(self, alert, runner):
        # Only the alert facts Claude needs.
        msg = {k: alert[k] for k in ["alert_id", "rule_id", "subject_account", "window_start", "window_end", "metric", "threshold"]}
        # The conversation starts with the task.
        messages = [{"role": "user", "content": "Investigate this alert. Call tools to gather evidence, then reply DONE "
                                                f"with a one-line summary.\n{json.dumps(msg)}"}]
        # Keep going while there is budget left.
        while len(runner.calls) < runner.budget:
            # Ask Claude what to do next.
            resp = self.client.messages.create(model=self.model, max_tokens=4000, system=self.system,
                                               tools=TOOL_SCHEMAS, messages=messages)
            # Count the tokens this call used.
            self.usage["input"] += resp.usage.input_tokens
            self.usage["output"] += resp.usage.output_tokens
            # Add Claude's reply to the conversation.
            messages.append({"role": "assistant", "content": resp.content})
            # No tool request means Claude has finished.
            if resp.stop_reason != "tool_use":
                return {"planner": self.name, "model": self.model, "stop_reason": resp.stop_reason}
            results = []
            for block in resp.content:
                if block.type == "tool_use":
                    try:
                        # Copy the arguments Claude chose.
                        args = dict(block.input)
                        # SAFETY: never let Claude look past the alert window, whatever it asked for.
                        if "end" in args and str(args["end"]) > alert["window_end"]:
                            args["end"] = alert["window_end"]
                        if block.name == "prior_alerts":
                            args["before"] = alert["window_start"]
                        if block.name == "counterparty_graph":
                            args["as_of"] = alert["window_start"]
                        # Run it through the ToolRunner, so it is budgeted and logged.
                        out = runner.call(block.name, **args)
                        # Send back the result, cut to 20,000 characters to control cost.
                        content = json.dumps(out, default=str)[:20000]
                    except Exception as exc:
                        # A failed tool goes back to Claude as a message, so it can correct itself.
                        content = f"ERROR: {exc}"
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": content})
            # Send the results back.
            messages.append({"role": "user", "content": results})
        # Out of budget.
        return {"planner": self.name, "model": self.model, "stop_reason": "budget"}


def get_planner():
    """Pick the planner: Claude if AML_PLANNER=claude is set, otherwise the playbook."""
    if os.environ.get("AML_PLANNER") == "claude":
        return ClaudePlanner()
    return PlaybookPlanner()


def build_bundle(alert, calls):
    """Collect every record the agent saw into one evidence bundle, keyed by ID."""
    # Empty containers for each kind of evidence.
    txns, kyc, media, prior, graph = {}, {}, [], [], None
    # Go through every tool call and its result.
    for c in calls:
        r = c["result"]
        # Transactions, keyed by their ID (duplicates from overlapping calls merge automatically).
        if c["tool"] == "account_history":
            for t in r["transactions"]:
                txns[t["txn_id"]] = t
        # Profiles that were found, keyed by their KYC ID.
        elif c["tool"] == "kyc_profile" and r.get("found"):
            kyc[r["kyc_id"]] = r
        # News hits.
        elif c["tool"] == "adverse_media":
            media.extend(r["hits"])
        # Earlier alerts.
        elif c["tool"] == "prior_alerts":
            prior.extend(r["alerts"])
        # The subject's own network (the first graph call about the subject).
        elif c["tool"] == "counterparty_graph" and r["account_id"] == alert["subject_account"] and graph is None:
            graph = r
    # Return the bundle, with the basic alert facts and the subject's KYC ID for easy lookup.
    return {"alert": {k: alert[k] for k in ["alert_id", "rule_id", "subject_account", "window_start", "window_end",
                                            "metric", "threshold"]},
            "txns": txns, "kyc": kyc, "media": media, "prior_alerts": prior, "graph": graph,
            "subject_kyc_id": "K" + alert["subject_account"][1:]}


def investigate(alert, store, audit, run_id, planner=None, budget=12):
    """Investigate one alert end to end. Returns the bundle, the tool calls, and the bundle's hash."""
    # Use the chosen planner, or the default.
    planner = planner or get_planner()
    # A fresh ToolRunner for this investigation, with its own budget.
    runner = ToolRunner(store, audit, run_id, budget)
    # Let the planner do the investigation.
    meta = planner.investigate(alert, runner)
    # Pack everything it saw.
    bundle = build_bundle(alert, runner.calls)
    # Store the bundle once and get its hash.
    bundle_hash = audit.put_blob(bundle)
    # Log the bundle: its hash, its size, and how the investigation ended.
    audit.log(run_id, "evidence_bundle", {"bundle_hash": bundle_hash, "n_txns": len(bundle["txns"]),
                                          "n_tool_calls": len(runner.calls), **meta})
    # Hand everything back.
    return bundle, runner.calls, bundle_hash