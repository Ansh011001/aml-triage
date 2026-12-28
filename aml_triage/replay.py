"""Rebuild a logged decision from the audit log and check that every step matches."""
# For fingerprinting the model file, and reading log entries.
import hashlib
import json

# numpy for the feature array.
import numpy as np

# The pieces needed to rebuild a decision.
from .agent import build_bundle
from .audit import canonical, sha256
from .features import compute
from .scoring import load
from .tools import TOOLS

# Models already loaded, so replaying many alerts does not reload the file every time.
_models = {}


def replay(run_id, audit, store):
    """Replay one run. Returns (True or False, a dictionary saying which checks passed)."""
    # Group this run's log entries by kind: run_header, tool_call, evidence_bundle, score, narrative.
    by_kind = {}
    for e in audit.entries(run_id):
        by_kind.setdefault(e["kind"], []).append(json.loads(e["body"]))
    # The header holds the alert, the versions and the fingerprints.
    header = by_kind["run_header"][0]
    checks = {}

    # 1. Rerun every logged tool call and compare each result's fingerprint.
    calls = []
    checks["tool_results_match"] = True
    for b in by_kind.get("tool_call", []):
        result = TOOLS[b["tool"]](store, **b["args"])
        calls.append({"tool": b["tool"], "args": b["args"], "result": result})
        checks["tool_results_match"] &= sha256(canonical(result)) == b["result_hash"]

    # 2. Rebuild the evidence bundle and compare its fingerprint.
    bundle = build_bundle(header["alert"], calls)
    checks["bundle_match"] = sha256(canonical(bundle)) == by_kind["evidence_bundle"][0]["bundle_hash"]

    # 3. Check the model file is exactly the one that made the decision.
    path = header["scorer_path"]
    if path not in _models:
        _models[path] = (load(path), hashlib.sha256(open(path, "rb").read()).hexdigest())
    art, file_hash = _models[path]
    checks["model_match"] = file_hash == header["scorer_hash"]

    # 4. Recompute the features and the score, and compare with the logged score.
    f = compute(bundle)
    x = np.array([[f[c] for c in art["cols"]]], dtype=float)
    score = float(art["model"].predict_proba(x)[0, 1])
    logged = by_kind["score"][0]
    checks["score_match"] = abs(score - logged["score"]) < 1e-12

    # 5. Recompute the recommendation from the logged threshold.
    rec = "review" if score >= header["threshold"] else "close_recommended"
    checks["recommendation_match"] = rec == logged["recommendation"]

    # The decision is proven only if every check passed.
    return all(checks.values()), checks