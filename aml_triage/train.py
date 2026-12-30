"""Day 4: investigate train and validation alerts, compute features, train the scorer,
set and freeze the 98% recall threshold, and compare against baselines on validation.

Run:  python -m aml_triage.train
"""
# json saves the frozen threshold; sqlite3 reads alerts; time measures run time.
import json
import sqlite3
import time

# numpy and pandas for arrays and tables.
import numpy as np
import pandas as pd
# Two ways to score a model: PR-AUC (average precision) and ROC-AUC.
from sklearn.metrics import average_precision_score, roc_auc_score

# Everything we built on Days 3 and 4.
from . import config as C
from .agent import PlaybookPlanner, investigate
from .audit import NullAudit
from .features import FEATURES, RULE_ONLY, compute
from .scoring import contributions, pick_threshold, recall_lower_bound, save, train
from .tools import LedgerStore


def build_features(alerts, store):
    """Investigate each alert with the playbook and compute its 32 features."""
    # Rows of features, a do-nothing audit log, and the playbook planner.
    rows, nul, planner = [], NullAudit(), PlaybookPlanner()
    # Go through every alert.
    for i, r in enumerate(alerts.to_dict("records")):
        # Investigate it and get the evidence bundle.
        bundle, _, _ = investigate(r, store, nul, "offline", planner)
        # Turn the bundle into features and remember which alert they belong to.
        f = compute(bundle)
        f["alert_id"] = r["alert_id"]
        rows.append(f)
        # Show progress every 5,000 alerts.
        if (i + 1) % 5000 == 0:
            print(f"      {i + 1:,} / {len(alerts):,}")
    # One row per alert, one column per feature.
    return pd.DataFrame(rows)


def benign_cleared(scores, labels, t):
    """Share of false alarms that score below the threshold, so they would be recommended for closure."""
    return float(((scores < t) & (labels == 0)).sum() / max((labels == 0).sum(), 1))


def main():
    # Start a timer for the whole run.
    t0 = time.time()
    # Load the read-only ledger and open the database.
    store = LedgerStore()
    con = sqlite3.connect(C.LEDGER_DB)
    # Only the training and validation weeks. The test weeks stay untouched until Day 6.
    dev = pd.read_sql("SELECT * FROM alerts WHERE split IN ('train', 'valid')", con)

    # 1. Features for every train and validation alert.
    print(f"[1/5] investigating {len(dev):,} train + validation alerts ...")
    F = build_features(dev, store).merge(dev[["alert_id", "label", "split"]], on="alert_id")
    # Save them, so we can explore them later without rerunning.
    F.to_csv(C.DATA / "features_dev.csv", index=False)
    # Separate the two sets.
    tr, va = F[F.split == "train"], F[F.split == "valid"]
    # Validation labels as a plain array.
    y = va.label.values

    # 2. Train on the training weeks only.
    print("[2/5] training the scorer ...")
    model = train(tr[FEATURES].values, tr.label.values)
    # Typical value of each feature in training, used for the reasons.
    medians = tr[FEATURES].median().values
    # Save the model and fingerprint the file.
    path, model_hash = save(model, FEATURES, medians)
    # Everything the reasons function needs, in one place.
    art = {"model": model, "cols": FEATURES, "medians": medians}

    # 3. Set the threshold on the validation weeks.
    print("[3/5] setting the 98% recall threshold on validation ...")
    # Score every validation alert.
    s_va = model.predict_proba(va[FEATURES].values)[:, 1]
    # The highest threshold whose recall lower bound is still at least 98%.
    thr = pick_threshold(s_va, y)
    # How many validation true cases there are, and how many score at or above the threshold.
    pos = int(y.sum())
    caught = int(((s_va >= thr) & (y == 1)).sum())
    # The worst plausible recall.
    lb = recall_lower_bound(caught, pos)
    print(f"      threshold {thr:.4f}: kept {caught}/{pos} true cases, recall lower bound {lb:.2%}, "
          f"false alarms cleared {benign_cleared(s_va, y, thr):.1%}")
    # Freeze the threshold in a file, with what it was based on.
    frozen = {"threshold": thr, "version": C.THRESHOLD_VERSION, "validation_positives": pos,
              "validation_caught": caught, "recall_lower_bound": lb, "target": C.RECALL_TARGET,
              "confidence": C.CONFIDENCE, "scorer_path": str(path), "scorer_hash": model_hash}
    (C.MODELS / "threshold_v1.json").write_text(json.dumps(frozen, indent=2))

    # 4. Compare against simpler approaches, each with its own threshold set the same way.
    print("[4/5] comparing against baselines (validation weeks) ...")
    # A model trained on rule features only: what did the rest of the system add?
    rule_model = train(tr[RULE_ONLY].values, tr.label.values)
    # A random score: the same as working the queue in arrival order.
    rng = np.random.default_rng(0)
    arms = {
        "Rules only, queue in arrival order": rng.random(len(va)),
        "Rank by amount moved": np.log1p(va.window_in_usd + va.window_out_usd).values,
        "Scorer on rule features only": rule_model.predict_proba(va[RULE_ONLY].values)[:, 1],
        f"Full scorer ({len(FEATURES)} features)": s_va,
    }
    # For each approach: its threshold, recall, false alarms cleared, PR-AUC and ROC-AUC.
    print(f"      {'approach':<38}{'recall':>8}{'cleared':>9}{'PR-AUC':>8}{'ROC-AUC':>9}")
    for name, s in arms.items():
        t = pick_threshold(s, y)
        rec = ((s >= t) & (y == 1)).sum() / pos
        print(f"      {name:<38}{rec:>8.1%}{benign_cleared(s, y, t):>9.1%}"
              f"{average_precision_score(y, s):>8.2f}{roc_auc_score(y, s):>9.2f}")

    # 5. Leakage check: can the synthetic profile and news fields alone predict laundering?
    print("[5/5] leakage check and top reasons ...")
    SYN = ["kyc_risk", "account_age_days", "is_business", "media_hits"]
    syn_model = train(tr[SYN].values, tr.label.values)
    syn_auc = roc_auc_score(y, syn_model.predict_proba(va[SYN].values)[:, 1])
    print(f"      synthetic fields alone: ROC-AUC {syn_auc:.2f} (well below the full scorer means no leak)")

    # Which features drive scores most, averaged over 300 validation alerts.
    sample = va.sample(min(300, len(va)), random_state=0)
    impact = pd.Series(0.0, index=FEATURES)
    for x in sample[FEATURES].values:
        for c in contributions(art, x.astype(float)):
            impact[c["feature"]] += abs(c["delta"]) / len(sample)
    print("      features that move scores most:")
    for f_name, v in impact.sort_values(ascending=False).head(6).items():
        print(f"        {f_name:<24} {v:.3f}")
    print(f"done in {time.time() - t0:.0f}s. Model hash {model_hash[:16]}, threshold frozen in models/threshold_v1.json")


# Run main() when started with: python -m aml_triage.train
if __name__ == "__main__":
    main()