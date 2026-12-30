"""Live demo of the AML alert triage system, built with Streamlit.

Run locally (from the project folder):   streamlit run app/streamlit_app.py
Hosted on Streamlit Community Cloud, which runs the same command from the repository root.

The app reads demo/demo_data.json, written by `python -m aml_triage.export_demo`.
It reruns nothing: every number comes from the frozen final run.
"""
# json reads the exported data file.
import json
# Path builds file locations that work on any computer.
from pathlib import Path

# pandas holds the tables, altair draws the charts, streamlit builds the page.
import altair as alt
import pandas as pd
import streamlit as st

# Colours: blue for false alarms and "lowers risk", orange for laundering and "raises risk".
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9a9a96"
# The data file sits in demo/, next to this app's folder.
DATA = Path(__file__).resolve().parent.parent / "demo" / "demo_data.json"

st.set_page_config(page_title="AML Alert Triage", page_icon="🔎", layout="wide")


@st.cache_data
def load():
    """Read the exported run once; Streamlit keeps it in memory between clicks."""
    return json.loads(DATA.read_text())


D = load()
R, T, B, C = D["results"], D["results"]["test"], D["bank"], D["claude"]
THR = R["threshold"]["threshold"]


def pct(x, d=1):
    """0.8408 -> '84.1%'."""
    return f"{x * 100:.{d}f}%"


def card(col, label, value, detail, help=None):
    """A bordered number card: the headline value, with the detail as small grey text underneath."""
    with col.container(border=True):
        st.metric(label, value, help=help)
        st.caption(detail)


def outcome(a):
    """Which of the four outcomes an alert had, judged against the hidden answer key."""
    if a["label"] and a["recommendation"] == "review":
        return "Laundering, kept for review"
    if a["label"]:
        return "Laundering, missed"
    return "False alarm, sent to review" if a["recommendation"] == "review" else "False alarm, cleared"


# ---------------------------------------------------------------- header
st.title("An AI investigator that clears false alarms and can prove every decision")
st.markdown(
    "Bank monitoring rules flag thousands of accounts a week, and around 90% are false alarms. "
    "This system investigates each alert with read-only tools, scores it with a validated model, writes a "
    "fact-checked explanation, and logs every step in a tamper-evident audit trail. "
    "**It recommends; a human decides. It never files a report on its own.**")
st.caption("Portfolio project by Ansh Datir · [Code on GitHub](https://github.com/Ansh011001/aml-triage) · "
           "Python, SQL, scikit-learn, Pydantic, Claude API · all data synthetic")

# Five headline numbers from the held-out test weeks.
k = st.columns(5)
card(k[0], "Laundering kept for review", pct(T["recall"]), f"{T['caught']:,} of {T['laundering']:,}",
            help=f"95% confidence interval {pct(T['recall_ci95'][0])} to 100%")
card(k[1], "False alarms safely cleared", pct(T["cleared_share"]), f"{T['cleared']:,} of {T['false_alarms']:,}")
card(k[2], "Smaller analyst queue", pct(1 - T["review_queue"] / T["alerts"], 0),
            f"{T['alerts']:,} → {T['review_queue']:,} alerts")
card(k[3], "Narrative claims verified", pct(R["narratives"]["pass_rate"], 0),
            f"{R['narratives']['passed']:,} of {R['narratives']['claims']:,}")
card(k[4], "Decisions replayed exactly", f"{R['replay']['matched']}/{R['replay']['sampled']}",
            f"{R['audit_chain']['entries']:,} audit entries, chain intact")
st.caption(f"Synthetic bank: {B['transactions']:,} payments, {B['accounts']:,} accounts, {B['laundering']:,} laundering "
           f"payments ({pct(B['laundering'] / B['transactions'])}). The rules raised {B['alerts']:,} alerts in 13 weeks. "
           f"Results below are from 3 test weeks ({T['alerts']:,} alerts) the model never saw.")

tab_res, tab_exp, tab_claude, tab_ibm, tab_how = st.tabs(["Results", "Alert explorer", "Claude vs playbook", "IBM benchmark", "How it works"])

# ---------------------------------------------------------------- results
with tab_res:
    st.markdown("Every approach is held to the same rule: **keep at least 98% of laundering alerts**. "
                "The model and threshold were frozen on earlier weeks, then run once on the test weeks.")
    left, right = st.columns(2)

    with left:
        st.subheader("False alarms safely cleared")
        arms = pd.DataFrame([{"Approach": a["arm"].replace("Rules only, queue in arrival order", "Rules only (arrival order)"),
                              "Cleared": a["benign_cleared"], "Recall": a["test_recall"], "PR-AUC": a["pr_auc"],
                              "Full": a is R["arms"][-1]} for a in R["arms"]])
        bars = alt.Chart(arms).mark_bar(cornerRadiusEnd=4, height=26).encode(
            x=alt.X("Cleared:Q", axis=alt.Axis(format="%", title=None), scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Approach:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.condition("datum.Full", alt.value(ORANGE), alt.value(BLUE)),
            tooltip=["Approach", alt.Tooltip("Cleared:Q", format=".1%"), alt.Tooltip("Recall:Q", format=".1%"),
                     alt.Tooltip("PR-AUC:Q", format=".2f")])
        labels = bars.mark_text(align="left", dx=5).encode(text=alt.Text("Cleared:Q", format=".1%"), color=alt.value("#666"))
        st.altair_chart((bars + labels).properties(height=240), width="stretch")
        best = arms.Cleared.iloc[-1] / arms.Cleared.iloc[:-1].max()
        st.caption(f"The full scorer clears **{best:.1f}×** more false alarms than the best baseline at the same recall target.")

    with right:
        st.subheader("Risk scores of test alerts")
        n = len(R["score_histogram"]["benign"])
        # Each score bin is split in two side by side: false alarms on the left half, laundering on the right.
        hist = pd.DataFrame([{"x0": (i + off) / n, "x1": (i + off + 0.5) / n, "Alerts": c, "base": 0.8, "Type": t,
                              "Score range": f"{i / n:.3f} to {(i + 1) / n:.3f}"}
                             for t, key, off in [("False alarm", "benign", 0), ("Laundering", "laundering", 0.5)]
                             for i, c in enumerate(R["score_histogram"][key]) if c > 0])
        h = alt.Chart(hist).mark_bar(opacity=0.9).encode(
            x=alt.X("x0:Q", title="risk score", scale=alt.Scale(domain=[0, 1])), x2="x1:Q",
            y=alt.Y("Alerts:Q", scale=alt.Scale(type="log", domainMin=0.8), title="alerts (log scale)"), y2="base:Q",
            color=alt.Color("Type:N", scale=alt.Scale(domain=["False alarm", "Laundering"], range=[BLUE, ORANGE]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Type", "Score range", "Alerts"])
        rule = alt.Chart(pd.DataFrame({"t": [THR]})).mark_rule(color="#444", strokeWidth=2).encode(x="t:Q")
        st.altair_chart((h + rule).properties(height=240), width="stretch")
        st.caption(f"The black line is the review threshold ({THR:.3f}). Alerts to its left are recommended for closure.")

    left, right = st.columns(2)
    with left:
        st.subheader("Recall by laundering pattern")
        typ = pd.DataFrame(R["per_typology"]).rename(columns={"typology": "Pattern", "alerts": "Alerts",
                                                              "caught": "Kept for review", "recall": "Recall"})
        typ["Pattern"] = typ.Pattern.str.replace("_", "-")
        st.dataframe(typ, hide_index=True, width="stretch",
                     column_config={"Recall": st.column_config.NumberColumn(format="percent")})
        st.caption(f"Rules catch {pct(R['rule_recall'])} of all laundering; end to end the system keeps "
                   f"{pct(R['end_to_end_recall'])}. One account can be in two schemes in a week, so counts overlap.")
    with right:
        st.subheader("Can every decision be trusted and replayed?")
        trust = pd.DataFrame([
            ("Narrative claims recomputed from cited records", f"{R['narratives']['passed']:,} / {R['narratives']['claims']:,}"),
            ("Cited IDs that resolve to real records", pct(R["narratives"]["id_resolution"])),
            ("Random decisions replayed from the log, exact", f"{R['replay']['matched']} / {R['replay']['sampled']}"),
            ("Audit entries in the hash chain", f"{R['audit_chain']['entries']:,}"),
            ("Hash chain verified end to end", "✓ intact" if R["audit_chain"]["verified"] else "broken"),
            ("Scorer fingerprint (frozen before testing)", R["threshold"]["scorer_hash"][:16]),
            ("Reports filed automatically", "0, by design"),
        ], columns=["Check", "Result"])
        st.dataframe(trust, hide_index=True, width="stretch")

# ---------------------------------------------------------------- explorer
with tab_exp:
    A = D["alerts"]
    st.markdown(f"{len(A)} real alerts from the test run: caught laundering, **the one miss**, cleared false alarms, "
                "false alarms sent to review, and alerts Claude also investigated.")
    f1, f2 = st.columns([2, 3])
    kinds = ["All", "Laundering, kept for review", "Laundering, missed", "False alarm, cleared",
             "False alarm, sent to review", "Claude also investigated"]
    pick = f1.selectbox("Show", kinds)
    shown = [a for a in A if pick == "All" or (a["claude"] if pick == "Claude also investigated" else outcome(a) == pick)]
    by_id = {x["alert_id"]: x for x in A}
    chosen = f2.selectbox("Alert", [x["alert_id"] for x in shown],
                          format_func=lambda i: f"{i} · {by_id[i]['rule_id'].replace('_v1', '')} · score {by_id[i]['score']:.3f}")
    a = by_id[chosen]

    st.divider()
    st.subheader(a["alert_id"])
    oc = outcome(a)
    rec_badge = ":orange-badge[Recommend: send to analyst]" if a["recommendation"] == "review" else ":gray-badge[Recommend: close]"
    key_col = "red" if "missed" in oc else "green" if ("kept" in oc or "cleared" in oc) else "gray"
    st.markdown(f"{rec_badge} :{key_col}-badge[Answer key: {oc}" + (f" ({a['typology'].replace('_', '-')})" if a["typology"] else "") + "]")
    st.markdown(f"Rule **{a['rule_id']}** on account `{a['subject']}`, week of {a['window'][0]} "
                f"(metric {a['metric']:.1f} vs rule limit {a['rule_threshold']:.1f}). "
                f"Risk score **{a['score']:.3f}** against a review threshold of {THR:.3f}.")
    st.progress(min(max(a["score"], 0.005), 1.0))
    if oc == "Laundering, missed":
        st.error(f"This is the one laundering alert in {T['laundering']} that the scorer missed. Its earlier alerts were "
                 "all closed, which pulled the score down: a history of false alarms helped hide a real case.")

    st.markdown("**What moved the score.** Orange raises risk, blue lowers it. Each value is how much the score changes "
                "when that feature is reset to a typical account's value.")
    rs = pd.DataFrame(a["reasons"])
    rs["Feature"] = [f"{r['label']} = {r['value']:,.2f}" for r in a["reasons"]]
    st.altair_chart(alt.Chart(rs).mark_bar(cornerRadiusEnd=3, height=16).encode(
        x=alt.X("delta:Q", title="change in score", axis=alt.Axis(tickCount=6)), y=alt.Y("Feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=420)),
        color=alt.condition("datum.delta >= 0", alt.value(ORANGE), alt.value(BLUE)),
        tooltip=["Feature", alt.Tooltip("delta:Q", format="+.4f")]).properties(height=30 * len(rs) + 20),
        width="stretch")

    def show_claims(nar, rec=None, key=""):
        """Each claim with its citations; failed claims are shown struck through with the checker's reason."""
        want = ("sar_draft" if rec == "review" else "closure_rationale") if rec else nar["kind"]
        if rec and nar["kind"] != want:
            st.error(f"**Label error:** Claude called this a {nar['kind'].replace('_', ' ')}, but the score says "
                     f"{'send to an analyst' if rec == 'review' else 'close'}. It did this on 69 of 100 alerts, so the code "
                     "now sets the label from the score instead of trusting the model.")
        failed = sum(1 for c in nar["claims"] if c["errors"])
        st.caption(("Draft for a human to review, never filed automatically. " if want == "sar_draft" else "Closure rationale. ")
                   + f"{len(nar['claims']) - failed} of {len(nar['claims'])} claims passed the fact-checker"
                   + (f"; {failed} removed." if failed else "."))
        for c in nar["claims"]:
            with st.container(border=True):
                if c["errors"]:
                    st.markdown(f"~~{c['text']}~~")
                    st.markdown(f":red[**Removed by the fact-checker:** {'; '.join(c['errors'])}]")
                else:
                    st.markdown(c["text"])
                st.caption("framing sentence, no facts to check" if c["framing"] else
                           " ".join(f"`{t}`" for t in c["cites"][:14]) + (f" +{len(c['cites']) - 14} more" if len(c["cites"]) > 14 else ""))
        cited = sorted({t for c in nar["claims"] for t in c["cites"] if t in a["txns"]})
        if cited:
            t = st.selectbox("Inspect a cited transaction", cited, key=f"txn{key}")
            st.dataframe(pd.DataFrame([a["txns"][t]]), hide_index=True, width="stretch")

    def show_trail(tr):
        """The audit entries, with a check that each one points at the hash of the one before."""
        rows, ok = [], True
        for i, e in enumerate(tr):
            link = i == 0 or e["prev"] == tr[i - 1]["hash"]
            ok &= link
            what = (f"{e['tool']}({', '.join(f'{k}={v}' for k, v in e['args'].items())}) → result {e['result_hash']}"
                    if e["kind"] == "tool_call" else
                    f"planner {e.get('planner')}, scorer {e.get('scorer_hash')}" if e["kind"] == "run_header" else
                    f"{e['n_tool_calls']} tool calls, {e['n_txns']} transactions, bundle {e['bundle_hash']}" if e["kind"] == "evidence_bundle" else
                    f"score {e['score']} → {e['recommendation']}" if e["kind"] == "score" else "narrative draft and fact-check results")
            rows.append({"#": e["seq"], "Step": e["kind"].replace("_", " "), "What was recorded": what,
                         "Hash": e["hash"], "Previous hash": e["prev"], "Link": "✓" if link else "✗"})
        (st.success if ok else st.error)("Every entry stores the hash of the one before it, and every link in this run matches. "
                                         "Replay reruns these exact tool calls and checks that every result, the evidence and "
                                         "the score come out identical." if ok else "A link in this run does not match.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    t1, t2, t3, t4 = st.tabs(["Narrative", "Evidence", "Audit trail", "Claude run" if a["claude"] else "Claude run (none)"])
    with t1:
        show_claims(a["narrative"], key="p")
    with t2:
        kyc, g = a["kyc"] or {}, a["graph"] or {}
        e = st.columns(3)
        e[0].metric("Customer", f"{kyc.get('customer_type', '?')}, {kyc.get('occupation_or_sector', '?')}")
        e[1].metric("Declared monthly volume", f"${kyc['expected_monthly_usd']:,.0f}" if kyc.get("expected_monthly_usd") else "n/a")
        card(e[2], "KYC risk rating", kyc.get("risk_rating", "n/a"), f"onboarded {kyc.get('onboarded_on', '?')}")
        e = st.columns(3)
        e[0].metric("Counterparties in / out", f"{g.get('in_degree', '?')} / {g.get('out_degree', '?')}")
        e[1].metric("Accounts within 2 hops", f"{g.get('two_hop', 0):,}")
        card(e[2], "Earlier alerts", a["prior_alerts"], f"{a['prior_escalated']} escalated")
        st.markdown("**Money loops found (up to 4 steps):** " +
                    (", ".join(f"`{' → '.join(c)}`" for c in g.get("cycles", [])) or "none"))
        near = g.get("escalated_nearby") or []
        st.markdown("**Escalated accounts nearby:** " + (", ".join(
            f"`{x['account_id']}` ({x['hops']} hop{'s' if x['hops'] > 1 else ''})" for x in near) if isinstance(near, list) and near else "none"))
        st.markdown("**Adverse news:** " + ("; ".join(m.get("headline", m.get("media_id")) for m in a["media"]) or "none"))
        st.caption(f"The investigator gathered {a['n_txns']:,} transactions. Tools are read-only and cannot see the answer key.")
    with t3:
        show_trail(a["trail"])
    with t4:
        if not a["claude"]:
            st.info("Claude did not investigate this alert. Choose “Claude also investigated” above to see the ones it did.")
        else:
            cl = a["claude"]
            tools = [e["tool"] for e in cl["trail"] if e["kind"] == "tool_call"]
            st.markdown(f"Claude also recommended **{'review' if cl['recommendation'] == 'review' else 'close'}**, with the same score "
                        f"as the playbook, because the frozen scorer decides. {len(tools)} tool calls, {cl['seconds']} s.")
            st.markdown("**Tools Claude chose, in order:** " + " → ".join(f"`{x}`" for x in tools))
            st.markdown("**Claude's narrative after fact-checking**")
            show_claims(cl["narrative"], rec=cl["recommendation"], key="c")
            st.markdown("**Claude's audit trail**")
            show_trail(cl["trail"])

# ---------------------------------------------------------------- claude
with tab_claude:
    st.markdown("Claude (Haiku) replaced the fixed playbook as investigator and writer on 100 held-out alerts, half "
                "laundering, that the prompt was never tuned on. **The decision stays with the frozen scorer, so changing "
                "the language model cannot change recall.** What changes is the investigation and the narrative.")
    st.dataframe(pd.DataFrame([
        ("Same recommendation", pct(C["same_decision"], 0), "n/a"),
        ("Laundering kept for review", pct(C["claude_recall"], 0), pct(C["playbook_recall"], 0)),
        ("Tool calls per alert", f"{C['avg_tools_claude']:.1f}", f"{C['avg_tools_playbook']:.1f}"),
        ("Narrative claims that passed the fact-checker", f"{C['claims_passed']} / {C['claims']} ({pct(C['claims_passed'] / C['claims'])})", "100% (templates)"),
        ("Decisions replayed exactly from the log", f"{C['replay_ok']} / {C['alerts']}", "200 / 200"),
        ("Time per alert", f"{C['avg_seconds']:.1f} s", "≈ 0.01 s"),
        ("Cost per alert", f"${C['est_cost_per_alert']:.4f}", "$0"),
    ], columns=["", "Claude (Haiku)", "Fixed playbook"]), hide_index=True, width="stretch")
    st.markdown("- Failed claims were mostly **arithmetic** (ratios, counterparty counts). The validator removed every one "
                "before an analyst would see it.\n"
                "- Claude labelled **69 of 100** narratives with the wrong document type, so the code now sets the label from the score.\n"
                "- Replay matched on all 100, even though Claude would not answer the same way twice, because what it did is logged.")

# ---------------------------------------------------------------- IBM AMLworld
with tab_ibm:
    W = D.get("amlworld")
    if not W or "v1" not in W["runs"] or "v2" not in W["runs"]:
        st.info("The IBM AMLworld results are not in this export.")
    else:
        v1, v2, wb = W["runs"]["v1"], W["runs"]["v2"], W["bank"] or {}
        t1, t2 = v1["test"], v2["test"]
        st.markdown(
            "To check that the results above are not an artifact of my own synthetic bank, I ran **the same frozen code** on "
            f"IBM's public **AMLworld** benchmark (HI-Small): {wb.get('transactions', 0):,} transactions, "
            f"{wb.get('laundering', 0):,} laundering, eight laundering patterns (three of them new to this system), "
            "and no customer profiles or news. The last 3 of its 10 days were held out as test days.")
        st.markdown(
            "**Rules v1** were my original rules, unchanged. They flagged only a quarter of IBM's laundering. "
            "**Rules v2** were redesigned on IBM's training days only: three quarters of training-day laundering went by "
            "ACH to a counterparty the account had never paid before, so a noisy rule (rapid movement) was replaced "
            "with two rules on that pattern.")
        k = st.columns(4)
        card(k[0], "Laundering caught end to end", pct(v2["end_to_end_recall"]), f"was {pct(v1['end_to_end_recall'])} with rules v1")
        card(k[1], "Analyst review queue", f"{t2['review_queue']:,}", f"was {t1['review_queue']:,} (test days)")
        card(k[2], "False alarms cleared", pct(t2["cleared_share"]), f"was {pct(t1['cleared_share'])}")
        card(k[3], "Laundering alerts kept", pct(t2["recall"]), f"{t2['caught']} of {t2['laundering']}; 95% CI {pct(t2['recall_ci95'][0])} to {pct(t2['recall_ci95'][1])}")

        left, right = st.columns(2)
        with left:
            st.subheader("Rules v1 against rules v2 (test days)")
            st.dataframe(pd.DataFrame([
                ("Alerts raised", f"{t1['alerts']:,}", f"{t2['alerts']:,}"),
                ("Laundering alerts among them", f"{t1['laundering']:,}", f"{t2['laundering']:,}"),
                ("Rules flag this share of all laundering", pct(v1["rule_recall"]), pct(v2["rule_recall"])),
                ("Scorer keeps for review", f"{t1['caught']} of {t1['laundering']} ({pct(t1['recall'])})", f"{t2['caught']} of {t2['laundering']} ({pct(t2['recall'])})"),
                ("False alarms cleared", pct(t1["cleared_share"]), pct(t2["cleared_share"])),
                ("Alerts left for analysts", f"{t1['review_queue']:,}", f"{t2['review_queue']:,}"),
                ("Laundering caught end to end", pct(v1["end_to_end_recall"]), pct(v2["end_to_end_recall"])),
                ("PR-AUC of the full scorer", f"{v1['arms'][-1]['pr_auc']:.2f}", f"{v2['arms'][-1]['pr_auc']:.2f}"),
                ("Validation cases behind the 98% threshold", f"{v1['threshold']['validation_positives']}", f"{v2['threshold']['validation_positives']}"),
                ("Narrative claims verified", f"{v1['narratives']['passed']:,} / {v1['narratives']['claims']:,}", f"{v2['narratives']['passed']:,} / {v2['narratives']['claims']:,}"),
                ("Decisions replayed exactly", f"{v1['replay']['matched']} / {v1['replay']['sampled']}", f"{v2['replay']['matched']} / {v2['replay']['sampled']}"),
            ], columns=["", "Rules v1", "Rules v2"]), hide_index=True, width="stretch", height=430)
        with right:
            st.subheader("Laundering caught and work left")
            cmp = pd.DataFrame([
                {"Measure": "Laundering caught end to end", "Rules": "v1", "Value": v1["end_to_end_recall"]},
                {"Measure": "Laundering caught end to end", "Rules": "v2", "Value": v2["end_to_end_recall"]},
                {"Measure": "Alerts left for analysts (share of v1)", "Rules": "v1", "Value": 1.0},
                {"Measure": "Alerts left for analysts (share of v1)", "Rules": "v2", "Value": t2["review_queue"] / t1["review_queue"]}])
            ch = alt.Chart(cmp).mark_bar(cornerRadiusEnd=4, height=22).encode(
                x=alt.X("Value:Q", axis=alt.Axis(format="%", title=None), scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("Rules:N", title=None),
                row=alt.Row("Measure:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left", labelFontWeight="bold")),
                color=alt.Color("Rules:N", scale=alt.Scale(domain=["v1", "v2"], range=[BLUE, ORANGE]), legend=None),
                tooltip=["Measure", "Rules", alt.Tooltip("Value:Q", format=".1%")]).properties(height=60)
            st.altair_chart(ch, width="stretch")
            st.caption("Rules v2 catch 2.4 times more laundering while leaving analysts 45% fewer alerts.")

        st.subheader("Recall by laundering pattern (test days)")
        p1 = {p["typology"]: p for p in v1["per_typology"]}
        st.dataframe(pd.DataFrame([{
            "Pattern": p["typology"].replace("_", "-"),
            "Rules v1: kept / flagged": f"{p1[p['typology']]['caught']} / {p1[p['typology']]['alerts']}" if p["typology"] in p1 else "",
            "Rules v2: kept / flagged": f"{p['caught']} / {p['alerts']}",
            "v2 recall": p["recall"]} for p in v2["per_typology"]]),
            hide_index=True, width="stretch", column_config={"v2 recall": st.column_config.NumberColumn(format="percent")})
        st.caption("Bipartite, stack and random are patterns this system was never designed around. "
                   "Rules v2 flag about three times more laundering alerts in every pattern; the few misses are in stack and fan-in.")

        st.markdown(f"""
**What this shows**
- **The safety machinery transfers.** Every narrative claim was verified, every sampled decision replayed exactly, and the audit chain
  ({v2['audit_chain']['entries']:,} entries) verified, on a dataset 6.5 times larger and with no customer profiles.
- **Rules are the ceiling.** The scorer can only rank what the rules flag. Redesigning two rules moved end-to-end recall from
  {pct(v1['end_to_end_recall'])} to {pct(v2['end_to_end_recall'])}; no model change could have done that.
- **Evidence limits automation.** With rules v1, validation had only {v1['threshold']['validation_positives']} laundering alerts, the bare
  minimum to prove 98% recall, so almost nothing could be cleared. Rules v2 gave {v2['threshold']['validation_positives']}, and clearing rose to {pct(t2['cleared_share'])}.
- **An honest caveat.** Test recall was {pct(t2['recall'])}, above the 98% target, but its 95% interval reaches down to {pct(t2['recall_ci95'][0])}.
  The threshold sits close to the edge because it is the highest one that proves 98% on validation; a bank would add a safety margin.
""")

# ---------------------------------------------------------------- how
with tab_how:
    steps = [("1 · SQL rules", "Four weekly monitoring rules raise alerts: fan-in, fan-out, structuring under $10k, rapid movement."),
             ("2 · Investigator", "Calls read-only tools: account history, KYC profile, 2-hop counterparty graph, prior alerts, "
                                  "news. Budget of 12 calls, each logged before its result is used."),
             ("3 · Risk scorer", "Gradient-boosted model on 32 features. The threshold is set so a 95% confidence bound on "
                                 "recall stays above 98%."),
             ("4 · Fact-checked narrative", "Every sentence cites records. Code recomputes each amount, count, ratio and date "
                                            "from those records and drops any claim that fails."),
             ("5 · Human decides", "Closures are recommendations. High scores become a draft for a person. Nothing is filed automatically.")]
    for col, (h, txt) in zip(st.columns(5), steps):
        with col.container(border=True):
            st.markdown(f"**{h}**")
            st.caption(txt)
    st.markdown("""
**Design decisions**
- **The LLM never makes the decision.** It gathers evidence and writes; a frozen, validated model decides, and a person confirms.
- **Safety rules live in code, not prompts.** Dates are clamped to the alert window, the tool budget is enforced, and the document type follows the score.
- **Reproducible without a deterministic model.** Every tool call and a fingerprint of its result are logged, so any decision can be replayed.
- **Recall is guaranteed with a confidence bound**, not a point estimate (Clopper-Pearson, 671 validation positives).
- **Honest evaluation.** Time-based splits, a model frozen and checked by hash before testing, and baselines held to the same recall target.

**Limitations.** The data is synthetic. Some of the strongest features are an account's alert history; without them the scorer
still clears 66% of false alarms at 99% recall. Rules are weekly SQL aggregates rather than rolling windows.
""")
