"""Day 6: run Claude as investigator and writer on a sample of test alerts, and compare with the playbook.

Run:  python -m aml_triage.claude_compare --n 5            (Haiku, quick check)
      python -m aml_triage.claude_compare --n 200          (Haiku, main comparison)
      python -m aml_triage.claude_compare --n 15 --model claude-sonnet-5-5
"""
# argparse reads the options typed after the command.
import argparse
import hashlib
import json
import sqlite3
import time

import pandas as pd

from . import config as C
from .agent import ClaudePlanner, PlaybookPlanner
from .audit import AuditLog
from .decide import decide
from .narrative import ClaudeWriter, TemplateWriter
from .replay import replay
from .scoring import load
from .tools import LedgerStore

# Price per million tokens (input, output), from the Claude pricing page. Check it before relying on the totals.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}


def cost(usage, model):
    """Turn token counts into dollars."""
    p_in, p_out = PRICES.get(model, (2.00, 10.00))
    return usage["input"] / 1e6 * p_in + usage["output"] / 1e6 * p_out


def main():
    # Read the options: how many alerts, which model, and the spending limit.
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--max-usd", type=float, default=1.0)
    # Which random sample to draw. Use a new seed for the final run, so it is not the alerts the prompt was tuned on.
    ap.add_argument("--seed", type=int, default=7)
    opt = ap.parse_args()

    # The frozen model and threshold, exactly as in the final run.
    store = LedgerStore()
    path = C.MODELS / "scorer_v1.joblib"
    art = load(path)
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    thr = json.loads((C.MODELS / "threshold_v1.json").read_text())["threshold"]
    # A balanced sample of test alerts: half laundering, half false alarms, so the comparison covers both.
    test = pd.read_sql("SELECT * FROM alerts WHERE split = 'test'", sqlite3.connect(C.LEDGER_DB))
    k = opt.n // 2
    sample = pd.concat([test[test.label == 1].sample(k, random_state=opt.seed),
                        test[test.label == 0].sample(opt.n - k, random_state=opt.seed)]).sample(frac=1, random_state=opt.seed)

    # A separate audit log for the Claude runs, so the final run's log is untouched.
    audit = AuditLog(C.DATA / "audit_claude.db", fresh=True)
    planner, writer = ClaudePlanner(opt.model), ClaudeWriter(opt.model)
    rows = []
    for i, r in enumerate(sample.to_dict("records")):
        # The playbook result for the same alert (free), logged under run2.
        pb = decide(r, store, audit, art, path, h, thr, PlaybookPlanner(), TemplateWriter(), run_suffix="playbook")
        # The Claude result, logged under run "claude".
        t = time.time()
        try:
            cl = decide(r, store, audit, art, path, h, thr, planner, writer, run_suffix="claude")
        except Exception as exc:
            # If Claude fails on an alert (for example bad JSON), record it and carry on.
            print(f"  {r['alert_id']}: Claude failed: {str(exc)[:120]}")
            continue
        secs = time.time() - t
        # Claude's narrative check results.
        facts = [res for c, res in zip(cl["draft"].claims, cl["checks"]) if not c.framing]
        rows.append({"alert_id": r["alert_id"], "label": r["label"],
                     "playbook_rec": pb["recommendation"], "claude_rec": cl["recommendation"],
                     "playbook_score": pb["score"], "claude_score": cl["score"],
                     "playbook_tools": sum(1 for e in audit.entries(pb["run_id"]) if e["kind"] == "tool_call"),
                     "claude_tools": sum(1 for e in audit.entries(cl["run_id"]) if e["kind"] == "tool_call"),
                     "claims": len(facts), "claims_passed": sum(1 for x in facts if not x["errors"]),
                     "replay_ok": replay(cl["run_id"], audit, store)[0], "seconds": secs})
        audit.commit()
        # The spend so far, and a safety stop.
        spent = cost(planner.usage, opt.model) + cost(writer.usage, opt.model)
        print(f"  {i + 1}/{len(sample)} {r['alert_id']}: playbook {pb['recommendation']}, claude {cl['recommendation']}, "
              f"{rows[-1]['claude_tools']} tools, claims {rows[-1]['claims_passed']}/{rows[-1]['claims']}, spent ${spent:.3f}")
        if spent > opt.max_usd:
            print(f"  stopping: estimated spend passed the ${opt.max_usd} limit")
            break

    # The comparison.
    R = pd.DataFrame(rows)
    # If every alert failed, there is nothing to compare: say so and stop cleanly.
    if R.empty:
        print("\nNo alert finished with Claude. Fix the error printed above, then run again.")
        return
    spent = cost(planner.usage, opt.model) + cost(writer.usage, opt.model)
    summary = {"model": opt.model, "alerts": len(R),
               "same_decision": float((R.playbook_rec == R.claude_rec).mean()),
               "claude_recall": float(((R.claude_rec == "review") & (R.label == 1)).sum() / max((R.label == 1).sum(), 1)),
               "playbook_recall": float(((R.playbook_rec == "review") & (R.label == 1)).sum() / max((R.label == 1).sum(), 1)),
               "avg_tools_playbook": float(R.playbook_tools.mean()), "avg_tools_claude": float(R.claude_tools.mean()),
               "claims_passed": int(R.claims_passed.sum()), "claims": int(R.claims.sum()),
               "replay_ok": int(R.replay_ok.sum()), "avg_seconds": float(R.seconds.mean()),
               "tokens": {"planner": planner.usage, "writer": writer.usage},
               "est_cost_usd": spent, "est_cost_per_alert": spent / max(len(R), 1)}
    out = C.DATA / f"claude_compare_{opt.model}.json"
    out.write_text(json.dumps({"summary": summary, "alerts": rows}, indent=2, default=str))
    print(f"\n{opt.model} on {len(R)} test alerts (half laundering):")
    print(f"  same decision as playbook: {summary['same_decision']:.0%}")
    print(f"  recall: Claude {summary['claude_recall']:.0%}, playbook {summary['playbook_recall']:.0%}")
    print(f"  tool calls per alert: Claude {summary['avg_tools_claude']:.1f}, playbook {summary['avg_tools_playbook']:.1f}")
    print(f"  narrative claims passed: {summary['claims_passed']}/{summary['claims']}")
    print(f"  replay of Claude's decisions: {summary['replay_ok']}/{len(R)} exact")
    print(f"  time per alert: {summary['avg_seconds']:.1f}s | estimated cost ${spent:.3f} (${summary['est_cost_per_alert']:.4f} per alert)")


if __name__ == "__main__":
    main()