"""Narrative writer and validator.

The writer produces structured claims: a sentence, the IDs it cites, and the facts it
asserts. The validator recomputes every fact from the cited records in the evidence
bundle. A claim that fails is dropped and flagged, so nothing unchecked reaches the analyst.

Writers:
  * TemplateWriter: fixed templates, used by default.
  * ClaudeWriter: asks Claude for the same JSON structure (optional, same validator).
"""
# json for talking to Claude; os for reading settings.
import json
import os
# Optional means "this field may be empty".
from typing import Optional

# pandas for dates and tables.
import pandas as pd
# Pydantic checks that data has the right shape.
from pydantic import BaseModel, Field


class Claim(BaseModel):
    """One statement in a narrative, with its evidence and the facts it asserts."""
    # The sentence the analyst reads.
    text: str
    # IDs of the records it relies on (transactions, KYC profiles, news, earlier alerts).
    cites: list[str] = Field(default_factory=list)
    # Stated total of the cited transactions, if the sentence gives one.
    amount_usd: Optional[float] = None
    # Stated number of cited transactions.
    count: Optional[int] = None
    # Stated number of different senders or recipients.
    distinct_counterparties: Optional[int] = None
    # Stated money out divided by money in.
    ratio_out_in: Optional[float] = None
    # Stated date range: every cited transaction must fall inside [start, end).
    window: Optional[list[str]] = None
    # True for framing sentences (like the score line), which state no data facts and need no citation.
    framing: bool = False


class Narrative(BaseModel):
    """A whole narrative: its kind, the alert it explains, and its claims."""
    # "closure_rationale" for alerts recommended for closing, "sar_draft" for alerts sent to review.
    kind: str
    alert_id: str
    claims: list[Claim]


def money(x):
    """Format a number as dollars, like $83,410."""
    return f"${x:,.0f}"


def _ids(df):
    """Sorted transaction IDs from a table, so the order is always the same."""
    return sorted(df.txn_id.tolist())


class TemplateWriter:
    """Writes claims from fixed sentence templates. Free, fast, and identical every run."""
    name = "template"

    def write(self, bundle, score, threshold, contributions):
        # The alert's facts.
        al = bundle["alert"]
        a, ws, we, rule = al["subject_account"], al["window_start"], al["window_end"], al["rule_id"]
        # All bundle transactions as a table, with real timestamps.
        tx = pd.DataFrame(list(bundle["txns"].values()))
        tx["t"] = pd.to_datetime(tx.ts)
        # The subject's own transactions inside the alert week.
        win = tx[(tx.t >= pd.Timestamp(ws)) & (tx.t < pd.Timestamp(we)) & ((tx.from_account == a) | (tx.to_account == a))]
        # Money in and money out.
        inn, out = win[win.to_account == a], win[win.from_account == a]
        # The claims we will build.
        claims = []
        # "Between 2026-02-02 and 2026-02-08" (the last day is the day before window_end).
        span = f"Between {ws} and {pd.Timestamp(we) - pd.Timedelta(days=1):%Y-%m-%d}"

        # Fan-in: who paid in.
        if rule == "fan_in_v1" and len(inn):
            m = inn.from_account.nunique()
            claims.append(Claim(text=f"{span}, {a} received {len(inn)} payments from {m} distinct senders totalling {money(inn.amount_usd.sum())}.",
                                cites=_ids(inn), amount_usd=round(inn.amount_usd.sum(), 2), count=len(inn),
                                distinct_counterparties=m, window=[ws, we]))
        # Fan-out: who was paid.
        if rule == "fan_out_v1" and len(out):
            m = out.to_account.nunique()
            claims.append(Claim(text=f"{span}, {a} sent {len(out)} payments to {m} distinct recipients totalling {money(out.amount_usd.sum())}.",
                                cites=_ids(out), amount_usd=round(out.amount_usd.sum(), 2), count=len(out),
                                distinct_counterparties=m, window=[ws, we]))
        # New-counterparty ACH (AMLworld rules v2): the ACH payments in or out during the window.
        if rule in ("new_cp_ach_in_v2", "new_cp_ach_out_v2"):
            side = inn if rule == "new_cp_ach_in_v2" else out
            ach = side[side.payment_format == "ACH"]
            if len(ach) and len(ach) <= 400:
                who = "from_account" if rule == "new_cp_ach_in_v2" else "to_account"
                verb, role = ("received", "senders") if rule == "new_cp_ach_in_v2" else ("sent", "recipients")
                m = ach[who].nunique()
                claims.append(Claim(text=f"{span}, {a} {verb} {len(ach)} ACH payments, {'from' if verb == 'received' else 'to'} "
                                         f"{m} distinct {role}, totalling {money(ach.amount_usd.sum())}.",
                                    cites=_ids(ach), amount_usd=round(ach.amount_usd.sum(), 2), count=len(ach),
                                    distinct_counterparties=m, window=[ws, we]))
        # Structuring: deposits just under $10,000.
        if rule == "structuring_v1":
            dep = inn[inn.payment_format.isin(["Cash", "Cheque"]) & (inn.amount_usd >= 8000) & (inn.amount_usd < 10000)]
            if len(dep):
                claims.append(Claim(text=f"{span}, {a} made {len(dep)} cash or cheque deposits between $8,000 and $10,000, "
                                         f"totalling {money(dep.amount_usd.sum())}.",
                                    cites=_ids(dep), amount_usd=round(dep.amount_usd.sum(), 2), count=len(dep), window=[ws, we]))
        # Pass-through: for rapid movement, or whenever most of the money went straight back out.
        if rule == "rapid_movement_v1" or (len(inn) and len(out) and out.amount_usd.sum() >= 0.8 * inn.amount_usd.sum()):
            # Skip very busy accounts, where the claim would cite hundreds of IDs.
            if len(inn) and len(out) and len(inn) + len(out) <= 400:
                r = out.amount_usd.sum() / inn.amount_usd.sum()
                claims.append(Claim(text=f"{span}, {a} received {money(inn.amount_usd.sum())} and sent out {money(out.amount_usd.sum())} "
                                         f"({r:.0%} of the inflow) in the same week.",
                                    cites=_ids(pd.concat([inn, out])), ratio_out_in=round(r, 4), window=[ws, we]))
        # Profile: what the customer declared vs what happened.
        k = bundle["kyc"].get(bundle["subject_kyc_id"])
        if k:
            vol = inn.amount_usd.sum() + out.amount_usd.sum()
            claims.append(Claim(text=f"The KYC profile ({k['customer_type']}, {k['occupation_or_sector']}, risk {k['risk_rating']}) "
                                     f"declares expected monthly activity of {money(k['expected_monthly_usd'])}; "
                                     f"this week's activity was {money(vol)}.",
                                cites=[k["kyc_id"]] + _ids(pd.concat([inn, out])), amount_usd=round(vol, 2)))
        # A money loop, citing the subject's own payments into and out of the loop.
        g = bundle["graph"] or {}
        for cyc in g.get("cycles", [])[:1]:
            first = [e for e in g["edges"] if e["from"] == a and e["to"] == cyc[1]]
            last = [e for e in g["edges"] if e["from"] == cyc[-2] and e["to"] == a]
            ids = sorted((first[0]["txn_ids"] if first else []) + (last[0]["txn_ids"] if last else []))
            if ids:
                claims.append(Claim(text="Funds moved in a loop through the account: " + " → ".join(cyc) + ".", cites=ids, window=[ws, we]))
        # A directly connected account that was escalated before.
        for n in g.get("escalated_nearby", [])[:1]:
            if n["hops"] == 1:
                rel = win[(win.from_account == n["account_id"]) | (win.to_account == n["account_id"])]
                if len(rel):
                    claims.append(Claim(text=f"Counterparty {n['account_id']}, which was escalated in an earlier alert, transacted "
                                             f"{money(rel.amount_usd.sum())} with {a} in this window.",
                                        cites=_ids(rel), amount_usd=round(rel.amount_usd.sum(), 2), distinct_counterparties=1))
        # Earlier alerts on this account.
        if bundle["prior_alerts"]:
            esc = [p for p in bundle["prior_alerts"] if p["disposition"] == "escalated"]
            claims.append(Claim(text=f"The account has {len(bundle['prior_alerts'])} earlier alert(s), {len(esc)} of them escalated.",
                                cites=[p["alert_id"] for p in bundle["prior_alerts"]], count=len(bundle["prior_alerts"])))
        # News hits (at most two).
        for m in bundle["media"][:2]:
            claims.append(Claim(text=f"Adverse media: {m['source']} ({m['published']}) reports the holder was {m['headline']}.",
                                cites=[m["media_id"]]))
        # The framing sentence: the score, the decision and the top reasons that pushed the score up.
        drivers = ", ".join(c["label"].lower() for c in contributions[:3] if c["delta"] > 0)
        review = score >= threshold
        verdict = (f"Risk score {score:.3f} is at or above the review threshold {threshold:.3f}; recommended for analyst review"
                   if review else f"Risk score {score:.3f} is below the closure threshold {threshold:.3f}; recommended for closure, pending analyst approval")
        claims.append(Claim(text=verdict + (f". Main drivers: {drivers}." if drivers else "."), framing=True))
        # A SAR draft for review cases, a closure rationale otherwise.
        return Narrative(kind="sar_draft" if review else "closure_rationale", alert_id=al["alert_id"], claims=claims)


class ClaudeWriter:
    """Claude writes the same claim structure. Its output must pass the same validator."""
    name = "claude"

    def __init__(self, model=None):
        # Imported here, so the project runs without the anthropic package.
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("AML_CLAUDE_MODEL", "claude-haiku-5-5")
        # Running total of tokens used.
        self.usage = {"input": 0, "output": 0}

    def write(self, bundle, score, threshold, contributions):
        # The exact JSON shape we require.
        schema = Narrative.model_json_schema()
        # A slimmer copy of the evidence, to keep the request small and cheap.
        slim = {"alert": bundle["alert"], "txns": list(bundle["txns"].values())[:300], "kyc": bundle["kyc"],
                "media": bundle["media"], "prior_alerts": bundle["prior_alerts"],
                "graph": {k: v for k, v in (bundle["graph"] or {}).items() if k != "edges"}}
        # The instructions.
        prompt = (f"Write a {'SAR draft' if score >= threshold else 'closure rationale'} for alert {bundle['alert']['alert_id']} "
                  f"as JSON matching this schema:\n{json.dumps(schema)}\n"
                  "Rules: every factual claim must cite record IDs from the evidence; amount_usd must equal the sum of the cited "
                  "transactions; count must equal the number of cited transactions; only the final sentence about the score may "
                  "have framing=true and no citations. "
                  "You may cite ONLY these ID types: transaction IDs (keys of txns), KYC profile IDs (keys of kyc, like K00991), "
                  "media_id values, and alert_id values listed in prior_alerts. Never cite the alert's own ID, and never cite "
                  "an account ID (cite the KYC profile ID instead). A sentence about the graph or the alert itself has no citable "
                  "record, so leave it out. If you set window=[start, end], every cited transaction must have start <= ts < end "
                  "(end is excluded). ratio_out_in is (sum of cited transactions sent by the subject) divided by (sum of cited "
                  "transactions received by the subject), so cite both sides. "
                  f"Score {score:.3f}, threshold {threshold:.3f}.\n"
                  f"Evidence:\n{json.dumps(slim, default=str)}\nReturn only the JSON, no other text.")
        resp = self.client.messages.create(model=self.model, max_tokens=8000,
                                           messages=[{"role": "user", "content": prompt}])
        # Count the tokens.
        self.usage["input"] += resp.usage.input_tokens
        self.usage["output"] += resp.usage.output_tokens
        # The reply text.
        # The reply can start with a "thinking" block; keep only the text blocks.
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        # Models sometimes wrap JSON in ```json ... ``` fences: remove them.
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        # Pydantic rejects anything that does not match the shape.
        narr = Narrative.model_validate_json(text)
        # The kind of document follows from the score, so code sets it, not the model.
        # (On Day 6, Claude labelled 69 of 100 narratives with the wrong kind.)
        want = "sar_draft" if score >= threshold else "closure_rationale"
        if narr.kind != want:
            self.kind_fixes = getattr(self, "kind_fixes", 0) + 1
            narr = narr.model_copy(update={"kind": want})
        return narr


def get_writer():
    """Claude if AML_WRITER=claude is set, otherwise the template writer."""
    return ClaudeWriter() if os.environ.get("AML_WRITER") == "claude" else TemplateWriter()


def validate_claim(claim: Claim, bundle: dict) -> list[str]:
    """Recompute every fact in one claim from its cited records. Returns a list of problems (empty means it passed)."""
    errors = []
    # Framing sentences must not cite anything, and need no other checks.
    if claim.framing:
        return [] if not claim.cites else ["framing sentence must not cite"]
    # A factual claim with no evidence fails at once.
    if not claim.cites:
        return ["no citation"]
    # The subject account.
    a = bundle["alert"]["subject_account"]
    # Every ID that exists in the bundle: transactions, profiles, news, earlier alerts.
    known = set(bundle["txns"]) | set(bundle["kyc"]) | {m["media_id"] for m in bundle["media"]} | \
            {p["alert_id"] for p in bundle["prior_alerts"]}
    # Any cited ID that is not in the bundle means the claim relies on something the agent never saw.
    missing = [c for c in claim.cites if c not in known]
    if missing:
        return [f"cited ID not in evidence bundle: {missing[:3]}"]
    # The cited transactions themselves.
    recs = [bundle["txns"][c] for c in claim.cites if c in bundle["txns"]]
    # Check the total (allowing a tiny rounding difference).
    if claim.amount_usd is not None:
        total = sum(r["amount_usd"] for r in recs)
        if abs(total - claim.amount_usd) > max(0.01, 0.001 * abs(total)):
            errors.append(f"amount mismatch: claim {claim.amount_usd:,.2f}, records {total:,.2f}")
    # Check the count (transactions if any were cited, otherwise all cited IDs, such as earlier alerts).
    if claim.count is not None:
        n = len(recs) if recs else len(claim.cites)
        if n != claim.count:
            errors.append(f"count mismatch: claim {claim.count}, records {n}")
    # Check the number of different counterparties.
    if claim.distinct_counterparties is not None:
        cps = {r["to_account"] if r["from_account"] == a else r["from_account"] for r in recs}
        if len(cps) != claim.distinct_counterparties:
            errors.append(f"counterparty mismatch: claim {claim.distinct_counterparties}, records {len(cps)}")
    # Check money out divided by money in.
    if claim.ratio_out_in is not None:
        tin = sum(r["amount_usd"] for r in recs if r["to_account"] == a)
        tout = sum(r["amount_usd"] for r in recs if r["from_account"] == a)
        if tin == 0 or abs(tout / tin - claim.ratio_out_in) > 0.001:
            errors.append("ratio mismatch")
    # Check every cited transaction is inside the stated dates.
    if claim.window:
        s, e = pd.Timestamp(claim.window[0]), pd.Timestamp(claim.window[1])
        if any(not (s <= pd.Timestamp(r["ts"]) < e) for r in recs):
            errors.append("cited transaction outside the stated window")
    return errors


def validate(narr: Narrative, bundle: dict):
    """Check every claim. Returns the narrative with failed claims removed, plus the check results."""
    # One result per claim.
    results = [{"claim": i, "errors": validate_claim(c, bundle)} for i, c in enumerate(narr.claims)]
    # Keep only the claims with no errors.
    kept = Narrative(kind=narr.kind, alert_id=narr.alert_id,
                     claims=[c for c, r in zip(narr.claims, results) if not r["errors"]])
    return kept, results