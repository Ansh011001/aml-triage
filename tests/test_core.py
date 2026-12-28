"""Automated tests for the AML triage project. Run with:  python -m pytest -q"""
# json for reading the threshold file; sqlite3 to try writing to the read-only database.
import json
import sqlite3

# numpy for fake score data; pytest is the test runner.
import numpy as np
import pytest

# The parts of the project we test.
from aml_triage import config as C
from aml_triage.audit import AuditLog
from aml_triage.narrative import Claim, Narrative, validate, validate_claim
from aml_triage.scoring import pick_threshold, recall_lower_bound


# ---------- a tiny hand-made evidence bundle, so the fact-checker tests need no real data ----------
def small_bundle():
    # Four transactions: two payments into A1, one out of A1, and one from an earlier week.
    tx = {
        "T1": {"txn_id": "T1", "ts": "2026-03-02T10:00:00", "from_account": "A2", "to_account": "A1", "amount_usd": 5000.0,
               "currency": "US Dollar", "payment_format": "ACH"},
        "T2": {"txn_id": "T2", "ts": "2026-03-03T10:00:00", "from_account": "A3", "to_account": "A1", "amount_usd": 3000.0,
               "currency": "US Dollar", "payment_format": "ACH"},
        "T3": {"txn_id": "T3", "ts": "2026-03-04T10:00:00", "from_account": "A1", "to_account": "A9", "amount_usd": 7600.0,
               "currency": "US Dollar", "payment_format": "Wire"},
        "T4": {"txn_id": "T4", "ts": "2026-02-20T10:00:00", "from_account": "A1", "to_account": "A9", "amount_usd": 10.0,
               "currency": "US Dollar", "payment_format": "Wire"},
    }
    # The bundle: the alert, the transactions, one KYC profile, and nothing else.
    return {"alert": {"alert_id": "AL-1", "subject_account": "A1", "window_start": "2026-03-02", "window_end": "2026-03-09"},
            "txns": tx, "kyc": {"K1": {"kyc_id": "K1"}}, "media": [], "prior_alerts": [], "graph": None, "subject_kyc_id": "K1"}


# ---------- fact-checker ----------
def test_correct_claim_passes():
    # T1 + T2 = $8,000 from 2 senders, both inside the week: every fact is right.
    c = Claim(text="received", cites=["T1", "T2"], amount_usd=8000.0, count=2, distinct_counterparties=2,
              window=["2026-03-02", "2026-03-09"])
    # No errors expected.
    assert validate_claim(c, small_bundle()) == []


# The same test, run once for each kind of mistake: (the wrong claim, words the error must contain).
@pytest.mark.parametrize("claim, expected", [
    (Claim(text="x", cites=["T1", "T2"], amount_usd=9000.0), "amount mismatch"),
    (Claim(text="x", cites=["T1", "T999"], amount_usd=5000.0), "not in evidence bundle"),
    (Claim(text="x", cites=[]), "no citation"),
    (Claim(text="x", cites=["T1", "T2"], count=3), "count mismatch"),
    (Claim(text="x", cites=["T1", "T2"], distinct_counterparties=1), "counterparty mismatch"),
    (Claim(text="x", cites=["T1", "T2", "T3"], ratio_out_in=0.5), "ratio mismatch"),
    (Claim(text="x", cites=["T1", "T4"], window=["2026-03-02", "2026-03-09"]), "outside the stated window"),
])
def test_fact_checker_catches_each_kind_of_error(claim, expected):
    # Check the claim.
    errors = validate_claim(claim, small_bundle())
    # There must be an error, and it must be the right kind.
    assert errors and any(expected in e for e in errors)


def test_failed_claims_are_dropped():
    # One good claim, one with a wrong amount, and one framing sentence.
    n = Narrative(kind="closure_rationale", alert_id="AL-1", claims=[
        Claim(text="good", cites=["T1"], amount_usd=5000.0),
        Claim(text="bad", cites=["T1"], amount_usd=1.0),
        Claim(text="framing", framing=True)])
    # Validate the narrative.
    kept, _ = validate(n, small_bundle())
    # Only the bad claim is removed.
    assert [c.text for c in kept.claims] == ["good", "framing"]


# ---------- statistics ----------
def test_recall_bound_matches_the_149_rule():
    # 149 of 149 proves 98%, 148 of 148 does not.
    assert recall_lower_bound(149, 149) >= 0.98 > recall_lower_bound(148, 148)
    # With one miss, 236 cases are needed.
    assert recall_lower_bound(235, 236) >= 0.98


def test_threshold_always_keeps_the_target():
    # Fake scores: 400 true cases scoring high, 4,000 false alarms scoring low.
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(400), np.zeros(4000)].astype(int)
    s = np.r_[rng.beta(5, 2, 400), rng.beta(2, 5, 4000)]
    # Pick the threshold.
    t = pick_threshold(s, y)
    # Count the true cases at or above it.
    caught = int(((s >= t) & (y == 1)).sum())
    # The worst plausible recall must still be at least 98%.
    assert recall_lower_bound(caught, 400) >= 0.98


# ---------- audit log ----------
def test_audit_chain_detects_an_edit(tmp_path):
    # A fresh log in a throwaway folder, with 5 entries.
    log = AuditLog(tmp_path / "a.db", fresh=True)
    for i in range(5):
        log.log("run", "event", {"i": i})
    log.commit()
    # Untouched: the chain verifies.
    assert log.verify_chain() == (True, None)
    # Secretly edit entry 3.
    log.db.execute("UPDATE log SET body = ? WHERE seq = 3", (json.dumps({"i": 99}),))
    log.commit()
    # The chain must break exactly at entry 3.
    assert log.verify_chain() == (False, 3)


# ---------- tests that need the real data and the trained model ----------
# Skip these if the database or the model does not exist yet (for example on a fresh clone).
needs_data = pytest.mark.skipif(not (C.LEDGER_DB.exists() and (C.MODELS / "scorer_v1.joblib").exists()),
                                reason="run generate, rules and train first")


@pytest.fixture(scope="module")
def store():
    # Load the ledger once and share it with every test in this file that asks for it.
    from aml_triage.tools import LedgerStore
    return LedgerStore()


@needs_data
def test_tools_never_expose_the_label(store):
    from aml_triage.tools import TOOLS
    # The label column was never loaded.
    assert "is_laundering" not in store.tx.columns
    # And it never appears in tool output.
    a = store.tx.from_account.iloc[100]
    out = json.dumps([TOOLS["account_history"](store, a, "2026-01-05", "2026-04-06"),
                      TOOLS["counterparty_graph"](store, a, "2026-02-02", "2026-02-09", as_of="2026-02-02")], default=str)
    assert "is_laundering" not in out


@needs_data
def test_database_is_opened_read_only():
    # Open the database the same way the tools do.
    con = sqlite3.connect(f"file:{C.LEDGER_DB}?mode=ro", uri=True)
    # Any write must be refused.
    with pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM transactions WHERE 1 = 0")


@needs_data
def test_features_are_deterministic(store):
    import pandas as pd
    from aml_triage.agent import investigate
    from aml_triage.audit import NullAudit
    from aml_triage.features import FEATURES, compute
    # Take one alert.
    r = pd.read_sql("SELECT * FROM alerts LIMIT 1", sqlite3.connect(C.LEDGER_DB)).iloc[0].to_dict()
    # Investigate it twice and compute features each time.
    f1 = compute(investigate(r, store, NullAudit(), "a")[0])
    f2 = compute(investigate(r, store, NullAudit(), "b")[0])
    # Identical results, and exactly 32 features.
    assert f1 == f2 and len(FEATURES) == 32


@needs_data
def test_split_runs_forward_in_time():
    import pandas as pd
    # The weeks in each split.
    a = pd.read_sql("SELECT split, wk FROM alerts", sqlite3.connect(C.LEDGER_DB))
    w = a.groupby("split").wk.agg(["min", "max"])
    # All training weeks come before validation, and validation before test.
    assert w.loc["train", "max"] < w.loc["valid", "min"] and w.loc["valid", "max"] < w.loc["test", "min"]


@needs_data
def test_a_logged_decision_replays_exactly(store, tmp_path):
    import hashlib
    import pandas as pd
    from aml_triage.decide import decide
    from aml_triage.replay import replay
    from aml_triage.scoring import load
    # The trained model, its fingerprint, and the frozen threshold.
    path = C.MODELS / "scorer_v1.joblib"
    art, h = load(path), hashlib.sha256(path.read_bytes()).hexdigest()
    thr = json.loads((C.MODELS / "threshold_v1.json").read_text())["threshold"]
    # A throwaway audit log and one validation alert.
    log = AuditLog(tmp_path / "audit.db", fresh=True)
    r = pd.read_sql("SELECT * FROM alerts WHERE split = 'valid' LIMIT 1", sqlite3.connect(C.LEDGER_DB)).iloc[0].to_dict()
    # Decide it with full logging, then replay it.
    out = decide(r, store, log, art, path, h, thr)
    log.commit()
    ok, checks = replay(out["run_id"], log, store)
    # Every check must pass.
    assert ok, checks


def test_no_code_files_a_sar():
    import pathlib
    # Read every Python file in the package.
    src = " ".join(p.read_text().lower() for p in pathlib.Path(C.ROOT / "aml_triage").glob("*.py"))
    # None of them may contain code that submits a report to the authorities.
    for forbidden in ["fincen", "submit_sar", "file_sar", "bsa e-filing"]:
        assert forbidden not in src