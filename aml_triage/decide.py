"""Process one alert end to end with a full audit trail.

Order of the log entries for each alert:
  run_header -> tool_call x N -> evidence_bundle -> score -> narrative
"""
# numpy for the feature array.
import numpy as np

# Settings and everything built so far.
from . import config as C
from .agent import get_planner, investigate
from .features import compute
from .narrative import get_writer, validate
from .scoring import contributions


def decide(alert, store, audit, art, scorer_path, scorer_hash, threshold, planner=None, writer=None, run_suffix="run1"):
    """Investigate, score, explain and fact-check one alert, logging every step. Returns everything produced."""
    # One run ID per alert, like AL-21345-run1.
    run_id = f"{alert['alert_id']}-{run_suffix}"
    # The planner and writer to use (playbook and template unless told otherwise).
    planner = planner or get_planner()
    writer = writer or get_writer()
    # 1. The run header: every version and fingerprint needed to replay this decision later.
    audit.log(run_id, "run_header", {
        "alert": {k: alert[k] for k in ["alert_id", "rule_id", "subject_account", "window_start", "window_end",
                                        "metric", "threshold"]},
        "snapshot_id": store.snapshot_id, "rule_version": C.RULE_VERSION,
        "planner": planner.name, "planner_version": planner.version, "features_version": C.FEATURES_VERSION,
        "scorer_path": str(scorer_path), "scorer_hash": scorer_hash,
        "threshold": threshold, "threshold_version": C.THRESHOLD_VERSION, "writer": writer.name})
    # 2. Investigate (this logs each tool call and the evidence bundle).
    bundle, calls, bundle_hash = investigate(alert, store, audit, run_id, planner)
    # 3. Features in the exact order the model was trained on.
    f = compute(bundle)
    x = np.array([f[c] for c in art["cols"]], dtype=float)
    # The score, and the reasons behind it.
    score = float(art["model"].predict_proba(x.reshape(1, -1))[0, 1])
    reasons = contributions(art, x)
    # The recommendation from the frozen threshold.
    rec = "review" if score >= threshold else "close_recommended"
    # Log the score, the features and the top 5 reasons.
    audit.log(run_id, "score", {"score": score, "threshold": threshold, "recommendation": rec,
                                "features": f, "top_reasons": reasons[:5]})
    # 4. Write the narrative and fact-check every claim.
    draft = writer.write(bundle, score, threshold, reasons)
    kept, results = validate(draft, bundle)
    # Log the full draft, every check result, and how many claims were dropped.
    audit.log(run_id, "narrative", {"draft": draft.model_dump(), "validator": results,
                                    "dropped": sum(1 for r in results if r["errors"])})
    # Hand back everything, for the demo and the evaluation.
    return {"run_id": run_id, "bundle": bundle, "features": f, "score": score, "recommendation": rec,
            "reasons": reasons, "narrative": kept, "draft": draft, "checks": results}