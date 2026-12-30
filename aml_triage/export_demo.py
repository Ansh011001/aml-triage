"""Day 7: export a small, self-contained slice of the final run for the public demo page.

Run:  python -m aml_triage.export_demo
Out:  demo/demo_data.json  (read by app/streamlit_app.py, the live demo)

Only standard-library modules are used, so this runs anywhere Python does.
Nothing here reruns a model: every number is read from files the final run already wrote.
"""
# Read and write JSON.
import json
# Open the compressed evidence bundles.
import gzip
# Read the CSV of test scores.
import csv
# Pick alerts at random, repeatably.
import random
# Read the ledger and the audit logs.
import sqlite3

from . import config as C

# Where the demo app reads its data from.
DOCS = C.ROOT / "demo"
# How many alerts of each kind to show.
N_CAUGHT, N_CLEARED, N_FALSE_REVIEW, N_CLAUDE = 12, 10, 6, 8


def load_scores():
    """The final run's score for every test alert, from data/test_scores.csv."""
    with open(C.DATA / "test_scores.csv") as f:
        return [{"alert_id": r["alert_id"], "label": int(float(r["label"])), "score": float(r["score"])}
                for r in csv.DictReader(f)]


def typology_of(con, alert):
    """Which laundering pattern (if any) the subject account was part of in the alert's week. From the answer key."""
    row = con.execute(
        "SELECT k.typology, COUNT(*) n FROM answer_key k JOIN transactions t USING (txn_id) "
        "WHERE (t.from_account = ? OR t.to_account = ?) AND t.ts >= ? AND t.ts < ? "
        "GROUP BY k.typology ORDER BY n DESC LIMIT 1",
        (alert["subject_account"], alert["subject_account"], alert["window_start"], alert["window_end"])).fetchone()
    return row[0] if row else None


def trail(audit, run_id):
    """The audit entries for one run, shortened for display: what happened, and the hash links that chain them."""
    out = []
    for seq, kind, body, h, prev in audit.execute(
            "SELECT seq, kind, body, hash, prev_hash FROM log WHERE run_id = ? ORDER BY seq", (run_id,)):
        b = json.loads(body)
        # A tool call shows the tool, its arguments and the fingerprint of its result.
        if kind == "tool_call":
            detail = {"tool": b["tool"], "args": b["args"], "result_hash": b["result_hash"][:12]}
        elif kind == "run_header":
            detail = {"planner": b.get("planner"), "scorer_hash": str(b.get("scorer_hash", ""))[:16]}
        elif kind == "evidence_bundle":
            detail = {"n_tool_calls": b["n_tool_calls"], "n_txns": b["n_txns"], "bundle_hash": b["bundle_hash"][:12]}
        elif kind == "score":
            detail = {"score": round(b["score"], 4), "recommendation": b["recommendation"]}
        else:
            detail = {}
        out.append({"seq": seq, "kind": kind, "hash": h[:12], "prev": prev[:12], **detail})
    return out


def narrative_entry(audit, run_id):
    """The narrative draft plus the fact-checker's verdict on each claim, from the audit log."""
    row = audit.execute("SELECT body FROM log WHERE run_id = ? AND kind = 'narrative'", (run_id,)).fetchone()
    b = json.loads(row[0])
    claims = []
    for c, v in zip(b["draft"]["claims"], b["validator"]):
        claims.append({"text": c["text"], "cites": c["cites"], "framing": c.get("framing", False), "errors": v["errors"]})
    return {"kind": b["draft"]["kind"], "claims": claims}


def alert_record(con, audit, claude_audit, claude_row, alert_id, label, thr):
    """Everything the page shows for one alert."""
    # The saved output of the final run for this alert.
    d = json.load(gzip.open(C.DATA / "bundles" / f"{alert_id}.json.gz"))
    b = d["bundle"]
    a = b["alert"]
    nar = narrative_entry(audit, d["run_id"])
    # Only the transactions the narratives cite, so the file stays small.
    cited = {t for c in nar["claims"] for t in c["cites"]}
    rec = {
        "alert_id": alert_id, "rule_id": a["rule_id"], "subject": a["subject_account"],
        "window": [a["window_start"], a["window_end"]], "metric": a["metric"], "rule_threshold": a["threshold"],
        "label": label, "typology": typology_of(con, a) if label else None,
        "score": d["score"], "threshold": thr, "recommendation": d["recommendation"],
        "reasons": [{"label": r["label"], "value": r["value"], "delta": r["delta"]} for r in d["reasons"][:6]],
        "kyc": next((k for k in b["kyc"].values() if k.get("account_id") == a["subject_account"]), None),
        "graph": None if not b["graph"] else {
            "in_degree": b["graph"]["in_degree"], "out_degree": b["graph"]["out_degree"],
            "two_hop": b["graph"]["two_hop_count"], "cycles": b["graph"]["cycles"][:3],
            "escalated_nearby": b["graph"]["escalated_nearby"][:5] if isinstance(b["graph"]["escalated_nearby"], list)
            else b["graph"]["escalated_nearby"]},
        "prior_alerts": len(b["prior_alerts"]),
        "prior_escalated": sum(1 for p in b["prior_alerts"] if p.get("disposition") == "escalated"),
        "media": b["media"][:3], "n_txns": len(b["txns"]),
        "narrative": nar, "trail": trail(audit, d["run_id"]), "claude": None,
    }
    # If Claude also investigated this alert in the Day 6 comparison, add its run.
    if claude_row:
        cn = narrative_entry(claude_audit, f"{alert_id}-claude")
        cited |= {t for c in cn["claims"] for t in c["cites"]}
        rec["claude"] = {"recommendation": claude_row["claude_rec"], "seconds": round(claude_row["seconds"], 1),
                         "narrative": cn, "trail": trail(claude_audit, f"{alert_id}-claude")}
    # The cited transactions. Claude's citations can only resolve against this same bundle.
    rec["txns"] = {t: b["txns"][t] for t in sorted(cited) if t in b["txns"]}
    return rec


def amlworld_summary():
    """Day 8: results on IBM's AMLworld benchmark, rules v1 and v2, if those runs exist on this computer."""
    folder = C.ROOT / "data" / "amlworld"
    runs = {}
    for name, f in [("v1", "results_rules_v1.json"), ("v2", "results.json")]:
        if (folder / f).exists():
            r = json.loads((folder / f).read_text())
            # Keep only what the page shows; drop the local file path.
            thr = {k: r["threshold"][k] for k in ["threshold", "validation_positives", "validation_caught", "recall_lower_bound"]}
            runs[name] = {k: r[k] for k in ["test", "arms", "per_typology", "rule_recall", "end_to_end_recall",
                                            "narratives", "replay", "audit_chain", "score_histogram"]} | {"threshold": thr}
    if not runs:
        return None
    bank = None
    if (folder / "ledger.db").exists():
        con = sqlite3.connect(folder / "ledger.db")
        bank = {"transactions": con.execute("SELECT COUNT(*) FROM transactions").fetchone()[0],
                "laundering": con.execute("SELECT COUNT(*) FROM transactions WHERE is_laundering = 1").fetchone()[0],
                "typologies": dict(con.execute("SELECT typology, COUNT(*) FROM answer_key GROUP BY typology").fetchall())}
        con.close()
    return {"bank": bank, "runs": runs}


def main():
    rng = random.Random(7)
    con = sqlite3.connect(C.LEDGER_DB)
    audit = sqlite3.connect(C.AUDIT_DB)
    claude_audit = sqlite3.connect(C.DATA / "audit_claude.db")
    results = json.loads((C.DATA / "results.json").read_text())
    compare = json.loads((C.DATA / "claude_compare_claude-haiku-5-5.json").read_text())
    thr = results["threshold"]["threshold"] if isinstance(results["threshold"], dict) else results["threshold"]
    # The page is public: drop the local file path, which would show the folder layout of this computer.
    if isinstance(results["threshold"], dict):
        results["threshold"].pop("scorer_path", None)

    # Sort the test alerts into the four outcomes.
    scores = load_scores()
    caught = [s for s in scores if s["label"] == 1 and s["score"] >= thr]
    missed = [s for s in scores if s["label"] == 1 and s["score"] < thr]
    cleared = [s for s in scores if s["label"] == 0 and s["score"] < thr]
    false_review = sorted([s for s in scores if s["label"] == 0 and s["score"] >= thr], key=lambda s: s["score"])

    # Claude alerts: prefer ones where the fact-checker removed something, since that is the interesting story.
    claude_rows = {r["alert_id"]: r for r in compare["alerts"]}
    with_drops = [r for r in compare["alerts"] if r["claims_passed"] < r["claims"]]
    clean = [r for r in compare["alerts"] if r["claims_passed"] == r["claims"]]
    pick_claude = [r["alert_id"] for r in rng.sample(with_drops, min(5, len(with_drops)))] + \
                  [r["alert_id"] for r in rng.sample(clean, N_CLAUDE - min(5, len(with_drops)))]

    chosen = (rng.sample(caught, N_CAUGHT) + missed + rng.sample(cleared, N_CLEARED)
              # False alarms sent to review: some just above the threshold, some far above it.
              + false_review[:N_FALSE_REVIEW // 2] + rng.sample(false_review[N_FALSE_REVIEW // 2:], N_FALSE_REVIEW // 2))
    ids = {s["alert_id"]: s["label"] for s in chosen}
    label_of = {s["alert_id"]: s["label"] for s in scores}
    for a in pick_claude:
        ids.setdefault(a, label_of[a])

    alerts = [alert_record(con, audit, claude_audit, claude_rows.get(a), a, lab, thr) for a, lab in ids.items()]
    alerts.sort(key=lambda r: -r["score"])

    # Size of the synthetic bank, for the page header.
    bank = {"transactions": con.execute("SELECT COUNT(*) FROM transactions").fetchone()[0],
            "laundering": con.execute("SELECT COUNT(*) FROM transactions WHERE is_laundering = 1").fetchone()[0],
            "accounts": con.execute("SELECT COUNT(*) FROM accounts").fetchone()[0],
            "alerts": con.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]}

    out = {"bank": bank, "results": results, "claude": compare["summary"], "alerts": alerts,
           "amlworld": amlworld_summary()}
    DOCS.mkdir(exist_ok=True)
    path = DOCS / "demo_data.json"
    path.write_text(json.dumps(out, default=str, separators=(",", ":")))
    n_claude = sum(1 for r in alerts if r["claude"])
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB): {len(alerts)} alerts "
          f"({len(missed)} missed, {n_claude} with a Claude run)")


if __name__ == "__main__":
    main()
