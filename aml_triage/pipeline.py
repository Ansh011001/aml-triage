"""Day 6: the final audited run on the untouched test weeks, and the evaluation.

Nothing is retrained or re-tuned: the model and threshold frozen on Day 4 are loaded,
every test alert goes through decide() with the full audit trail, and the results are
written to data/results.json.

Run:  python -m aml_triage.pipeline
"""
# gzip compresses saved files; hashlib fingerprints the model; json and time for results and timing.
import gzip
import hashlib
import json
import sqlite3
import time

# numpy and pandas for arrays and tables; two ranking metrics.
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

# Everything built on Days 1 to 5.
from . import config as C
from .agent import PlaybookPlanner
from .audit import AuditLog
from .decide import decide
from .features import FEATURES, RULE_ONLY
from .narrative import TemplateWriter
from .replay import replay
from .rules import rule_recall
from .scoring import load, pick_threshold, recall_interval, recall_lower_bound, train
from .tools import LedgerStore


def arm(name, s_val, y_val, s_test, y_test):
    """Evaluate one approach: threshold set on validation, then applied unchanged to test."""
    # The threshold is chosen on validation only.
    t = pick_threshold(s_val, y_val)
    # At least 1, so a sample with no laundering never divides by zero.
    pos, neg = max(int((y_test == 1).sum()), 1), max(int((y_test == 0).sum()), 1)
    # Test true cases at or above the threshold, and test false alarms below it.
    caught = int(((s_test >= t) & (y_test == 1)).sum())
    cleared = int(((s_test < t) & (y_test == 0)).sum())
    return {"arm": name, "threshold": float(t), "test_recall": caught / pos, "recall_ci95": list(recall_interval(caught, pos)),
            "benign_cleared": cleared / neg, "pr_auc": float(average_precision_score(y_test, s_test)),
            "roc_auc": float(roc_auc_score(y_test, s_test))}


def main(limit=None):
    # Start the timer.
    t0 = time.time()
    # The read-only ledger and the database.
    store = LedgerStore()
    con = sqlite3.connect(C.LEDGER_DB)

    # ---------- load the frozen model and threshold, and check they belong together ----------
    frozen = json.loads((C.MODELS / "threshold_v1.json").read_text())
    path = C.MODELS / "scorer_v1.joblib"
    art = load(path)
    model_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    # Stop if the model file is not the exact one the threshold was set for.
    assert model_hash == frozen["scorer_hash"], "model file changed since the threshold was frozen"
    thr = frozen["threshold"]
    print(f"[1/4] frozen model {model_hash[:16]} and threshold {thr:.4f} loaded and matched")

    # ---------- the final audited run on the test weeks ----------
    test = pd.read_sql("SELECT * FROM alerts WHERE split = 'test'", con)
    if limit:
        test = test.sample(limit, random_state=0)
    print(f"[2/4] deciding {len(test):,} test alerts with the full audit trail ...")
    # A fresh audit log for this run.
    audit = AuditLog(fresh=True)
    planner, writer = PlaybookPlanner(), TemplateWriter()
    # A folder for each alert's evidence and narrative, used by the demo.
    (C.DATA / "bundles").mkdir(exist_ok=True)
    rows = []
    stats = {"claims": 0, "passed": 0, "ids": 0, "ids_resolved": 0}
    for i, r in enumerate(test.to_dict("records")):
        # Investigate, score, explain and fact-check, logging every step.
        out = decide(r, store, audit, art, path, model_hash, thr, planner, writer)
        b = out["bundle"]
        # Every ID that exists in this alert's evidence.
        known = set(b["txns"]) | set(b["kyc"]) | {m["media_id"] for m in b["media"]} | {p["alert_id"] for p in b["prior_alerts"]}
        # Count claims that passed, and cited IDs that resolve.
        for c, res in zip(out["draft"].claims, out["checks"]):
            if c.framing:
                continue
            stats["claims"] += 1
            stats["passed"] += int(not res["errors"])
            stats["ids"] += len(c.cites)
            stats["ids_resolved"] += sum(1 for x in c.cites if x in known)
        # Save the evidence and the checked narrative for the demo.
        with gzip.open(C.DATA / "bundles" / f"{r['alert_id']}.json.gz", "wt") as fh:
            json.dump({"bundle": b, "narrative": out["narrative"].model_dump(), "reasons": out["reasons"][:8],
                       "score": out["score"], "recommendation": out["recommendation"], "run_id": out["run_id"]}, fh, default=str)
        # One row per alert: features, label, score, decision.
        rows.append({**out["features"], "alert_id": r["alert_id"], "wk": r["wk"], "subject_account": r["subject_account"],
                     "label": r["label"], "score": out["score"], "recommendation": out["recommendation"]})
        # Save to disk every 1,000 alerts, and show progress.
        if (i + 1) % 1000 == 0:
            audit.commit()
            print(f"      {i + 1:,} / {len(test):,}")
    audit.commit()
    T = pd.DataFrame(rows)
    T.to_csv(C.DATA / "test_scores.csv", index=False)

    # ---------- evaluation ----------
    print("[3/4] evaluating ...")
    y = T.label.values
    pos, neg = max(int(y.sum()), 1), max(int((1 - y).sum()), 1)
    caught = int(((T.score >= thr) & (T.label == 1)).sum())
    cleared = int(((T.score < thr) & (T.label == 0)).sum())
    # Baselines: each threshold set on the validation features saved on Day 4, then applied to test.
    F = pd.read_csv(C.DATA / "features_dev.csv")
    tr, va = F[F.split == "train"], F[F.split == "valid"]
    rule_model = train(tr[RULE_ONLY].values, tr.label.values)
    rng = np.random.default_rng(0)
    arms = [
        arm("Rules only, queue in arrival order", rng.random(len(va)), va.label.values, rng.random(len(T)), y),
        arm("Rank by amount moved", np.log1p(va.window_in_usd + va.window_out_usd).values, va.label.values,
            np.log1p(T.window_in_usd + T.window_out_usd).values, y),
        arm("Scorer on rule features only", rule_model.predict_proba(va[RULE_ONLY].values)[:, 1], va.label.values,
            rule_model.predict_proba(T[RULE_ONLY].values)[:, 1], y),
        arm(f"Full scorer ({len(FEATURES)} features)", art["model"].predict_proba(va[FEATURES].values)[:, 1], va.label.values, T.score.values, y),
    ]
    # Recall per laundering pattern, using the answer key (evaluation only).
    key = pd.read_sql("SELECT k.typology, t.ts, t.from_account, t.to_account FROM answer_key k JOIN transactions t USING (txn_id)", con)
    key["wk"] = (pd.to_datetime(key.ts) - pd.Timestamp(C.START)).dt.days // C.WINDOW_DAYS
    typ = pd.concat([key[["from_account", "wk", "typology"]].rename(columns={"from_account": "acct"}),
                     key[["to_account", "wk", "typology"]].rename(columns={"to_account": "acct"})]).drop_duplicates()
    tp = T[T.label == 1].merge(typ, left_on=["subject_account", "wk"], right_on=["acct", "wk"])
    per_typ = []
    for name, g in tp.groupby("typology"):
        g = g.drop_duplicates("alert_id")
        per_typ.append({"typology": name, "alerts": len(g), "caught": int((g.score >= thr).sum()),
                        "recall": float((g.score >= thr).mean())})
    # How much laundering the rules flagged at all.
    all_alerts = pd.read_sql("SELECT triggering_txn_ids FROM alerts", con)
    rr = rule_recall(con, all_alerts)

    # ---------- integrity: replay 200 random decisions, then verify the whole chain ----------
    print("[4/4] replaying 200 random decisions and verifying the audit chain ...")
    sample = T.sample(min(200, len(T)), random_state=1).alert_id
    replays = [replay(f"{a}-run1", audit, store)[0] for a in sample]
    chain_ok, bad = audit.verify_chain()
    entries = audit.db.execute("SELECT COUNT(*) FROM log").fetchone()[0]

    # ---------- write and print the results ----------
    results = {
        "test": {"alerts": len(T), "laundering": pos, "caught": caught, "recall": caught / pos,
                 "recall_ci95": list(recall_interval(caught, pos)), "recall_lower_bound": recall_lower_bound(caught, pos),
                 "false_alarms": neg, "cleared": cleared, "cleared_share": cleared / neg,
                 "review_queue": int((T.score >= thr).sum())},
        "threshold": frozen, "arms": arms, "per_typology": per_typ,
        "rule_recall": rr, "end_to_end_recall": rr * caught / pos,
        "narratives": {**stats, "pass_rate": stats["passed"] / max(stats["claims"], 1),
                       "id_resolution": stats["ids_resolved"] / max(stats["ids"], 1)},
        "replay": {"sampled": len(replays), "matched": int(sum(replays))},
        "audit_chain": {"verified": bool(chain_ok), "entries": int(entries)},
        "score_histogram": {"benign": np.histogram(T.score[T.label == 0], bins=40, range=(0, 1))[0].tolist(),
                            "laundering": np.histogram(T.score[T.label == 1], bins=40, range=(0, 1))[0].tolist()},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (C.DATA / "results.json").write_text(json.dumps(results, indent=2))
    t_ = results["test"]
    print(f"\nTEST WEEKS: kept {caught}/{pos} laundering alerts = {t_['recall']:.1%} "
          f"(95% CI {t_['recall_ci95'][0]:.1%} to {t_['recall_ci95'][1]:.1%})")
    print(f"            cleared {cleared:,}/{neg:,} false alarms = {t_['cleared_share']:.1%}; review queue {t_['review_queue']:,} of {len(T):,}")
    print(f"            end-to-end recall (rules x scorer) {results['end_to_end_recall']:.1%}")
    print(f"\n{'approach':<38}{'recall':>8}{'cleared':>9}{'PR-AUC':>8}")
    for a in arms:
        print(f"{a['arm']:<38}{a['test_recall']:>8.1%}{a['benign_cleared']:>9.1%}{a['pr_auc']:>8.2f}")
    print("\nrecall by pattern:", ", ".join(f"{p['typology']} {p['caught']}/{p['alerts']}" for p in per_typ))
    n = results["narratives"]
    print(f"narratives: {n['passed']:,}/{n['claims']:,} claims passed ({n['pass_rate']:.2%}), {n['id_resolution']:.1%} of cited IDs resolve")
    print(f"replay: {results['replay']['matched']}/{results['replay']['sampled']} exact | audit chain: {entries:,} entries, verified {chain_ok}")
    print(f"done in {results['runtime_seconds']:.0f}s")


# Run main() when started with: python -m aml_triage.pipeline
if __name__ == "__main__":
    main()