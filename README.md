# AML Alert Triage: an auditable AI investigator

**[Live demo](https://aml-triage.streamlit.app)** · Python · SQL · scikit-learn · Pydantic · Claude API

Bank monitoring rules flag thousands of accounts a week, and around 90% of those alerts are false alarms. Analysts spend most of their day closing them. This project builds a system that investigates each alert with read-only tools, scores it with a validated model, writes an explanation where every fact is checked against the records it cites, and logs every step in a tamper-evident audit trail. It was built on a synthetic bank and then validated on IBM's public AMLworld benchmark ([results](#external-validation-on-ibm-amlworld)).

It **recommends**. A human decides. **It never files a Suspicious Activity Report on its own**, and a test enforces that no code path can.

## Results on held-out test weeks (synthetic bank)

The model and threshold were frozen on earlier weeks, then run once on three weeks they had never seen (6,148 alerts).

| Metric | Result |
| --- | --- |
| Laundering alerts kept for review | **588 / 589 = 99.8%** (95% CI 99.1% to 100%) |
| False alarms safely cleared | **4,674 / 5,559 = 84.1%** |
| Analyst queue | **6,148 → 1,473 alerts (76% smaller)** |
| Narrative claims verified against cited records | **27,313 / 27,313** |
| Decisions replayed exactly from the audit log | **200 / 200** |
| Audit entries in the hash chain | **73,959, verified** |

Every approach is held to the same target: keep at least 98% of laundering alerts.

| Approach | False alarms cleared | PR-AUC |
| --- | --- | --- |
| Rules only, work the queue in arrival order | 1.1% | 0.09 |
| Rank by amount moved | 17.6% | 0.13 |
| Scorer on rule features only | 5.1% | 0.22 |
| **Full scorer (32 features)** | **84.1%** | **0.95** |

The full scorer clears **4.8× more false alarms** than the best baseline. Validation cleared 83.4% and test cleared 84.1%, so the frozen model generalises to new weeks. Recall by pattern: cycles 91/91, fan-in 307/307, fan-out 162/163, rapid movement 55/55, scatter-gather 130/130, structuring 69/69.

## How it works

```
 synthetic ledger ──► 1. SQL rules ──► alert
 (685k payments,                          │
  hidden schemes)                          ▼
                          2. investigator (playbook or Claude)
                             read-only tools, budget of 12 calls ──► every call logged
                                          │
                                          ▼
                          3. risk scorer (gradient boosting, 32 features)
                             threshold set by a 95% confidence bound on recall
                                          │
                                          ▼
                          4. narrative writer ──► fact-checker drops any claim
                                                 its cited records don't support
                                          │
                                          ▼
                          5. analyst queue: close recommended, or review
                             (high scores get a draft; nothing is filed)
```

| Part | File | What it does |
| --- | --- | --- |
| Synthetic bank | `aml_triage/generate.py` | 9,000 accounts, 91 days, six laundering patterns, plus legitimate look-alikes (payroll, marketplaces) so the problem is not trivially easy |
| Monitoring rules | `aml_triage/rules.sql`, `rules.py` | Fan-in, fan-out, structuring under $10k, rapid movement. 27,740 alerts, about 90% false alarms. Split by whole weeks into train, validation and test |
| Audit log | `aml_triage/audit.py` | Append-only SQLite log. Each entry stores the SHA-256 of the previous one, so editing any past entry breaks the chain |
| Tools | `aml_triage/tools.py` | Account history, KYC profile, 2-hop counterparty graph with loop detection, prior alerts (with a 7-day disposition lag), adverse media. Read-only; the answer key is never loaded |
| Investigator | `aml_triage/agent.py` | A fixed playbook, or Claude choosing tools itself. Code clamps every date to the alert window, whatever the model asks for |
| Scorer | `features.py`, `scoring.py`, `train.py` | 32 behaviour, graph, timing and rule features. Threshold is the highest one whose Clopper-Pearson 95% lower bound on validation recall is at least 98% |
| Narratives | `aml_triage/narrative.py` | Pydantic-typed claims with citations. The validator recomputes every amount, count, counterparty number, ratio and date window from the cited records |
| Decision and replay | `decide.py`, `replay.py`, `pipeline.py` | One audited run per alert; replay reruns the logged tool calls and checks results, evidence and score match exactly |
| Claude comparison | `aml_triage/claude_compare.py` | Claude as investigator and writer on 100 held-out alerts, with token counting and a hard spending stop |
| Demo | `aml_triage/export_demo.py`, `app/streamlit_app.py` | Streamlit app on Streamlit Community Cloud, reading a 350 KB export of the final run |

## Claude as the investigator

On 100 held-out alerts (half laundering) the prompt was never tuned on, Claude Haiku replaced the fixed playbook:

| | Claude (Haiku) | Playbook |
| --- | --- | --- |
| Same recommendation | 100% | n/a |
| Tool calls per alert | 10.1 | 7.7 |
| Narrative claims that passed the fact-checker | 392 / 412 (95.1%) | 100% (templates) |
| Decisions replayed exactly | 100 / 100 | 200 / 200 |
| Cost per alert | $0.0084 | $0 |

The recommendation matched every time **by design**: the decision comes from the frozen scorer, so swapping the language model cannot change recall. What Claude changes is the investigation and the narrative. Its failed claims were mostly arithmetic (ratios, counterparty counts), and the validator removed them before an analyst would see them. Claude also labelled 69 of 100 narratives with the wrong document type, so the code now sets that label from the score.

## External validation on IBM AMLworld

To check the results above were not an artifact of my own synthetic bank, I ran the same frozen code on IBM's public [AMLworld](https://arxiv.org/abs/2306.16424) benchmark (HI-Small): 4,486,418 transactions after cleaning, 4,514 laundering, eight laundering patterns (bipartite, stack and random were new to this system), and no customer profiles or news. Days 1 to 4 were used for training, 5 to 7 for validation and 8 to 10 as untouched test days.

**Loading it** (`aml_triage/amlworld.py`) meant dropping the last few days (99.98% of transactions fall in September 1 to 10 and the tail is mostly laundering, a date shortcut), dropping 590,819 self-transfers, and measuring exchange rates from the data's own currency conversions. My first load measured rates after removing self-transfers, which held almost all conversions, and silently lost 61% of the rows; the loader now stops if any currency has no rate.

**Rules v1** (my original rules, unchanged) flagged only 25% of IBM's laundering. Profiling the **training days only** showed that 75% of laundering went by ACH to a counterparty the account had never paid before, at 13 times the normal rate, while the rapid-movement rule raised 4,300 alerts a day at 0.4% precision. **Rules v2** (`aml_triage/rules_amlworld_v2.sql`) drop rapid movement and add two rules on first-time ACH counterparties.

| Test days | Rules v1 | Rules v2 |
| --- | --- | --- |
| Alerts raised | 9,072 | 5,695 |
| Rules flag this share of all laundering | 25.4% | **61.1%** |
| Laundering alerts kept for review | 196 / 197 (99.5%) | 589 / 598 (98.5%, 95% CI 97.2% to 99.3%) |
| False alarms cleared | 2.0% | **14.9%** |
| Alerts left for analysts | 8,890 | **4,928** (45% fewer) |
| **Laundering caught end to end** | 25.3% | **60.2%** (2.4 times more) |
| PR-AUC, full scorer | 0.30 | 0.47 |
| Narrative claims verified / replays exact | 19,072 of 19,072 / 200 of 200 | 7,680 of 7,680 / 200 of 200 |

What it shows:
- **The safety machinery transfers**: claims verified, replays exact and the audit chain intact on a dataset 6.5 times larger.
- **Rules are the ceiling.** The scorer only ranks what the rules flag; changing two rules did more than any model change could.
- **Evidence limits automation.** Rules v1 left 150 validation laundering alerts, the bare minimum to prove 98% recall, so the threshold had to keep all of them and cleared 2%. Rules v2 gave 564, and clearing rose to 15%. Without KYC and news, laundering and busy business accounts look alike, so clearing stays well below the 84% on the synthetic bank.
- **Honest caveat**: test recall was 98.5%, but its 95% interval reaches 97.2%. The threshold is the highest that proves 98% on validation, so it sits near the edge; a bank would add a safety margin.

Run it (after placing the three HI-Small files from Kaggle in `data/amlworld/raw/`):

```bash
export AML_DATASET=amlworld          # AML_RULES=v1 reruns the original rules
python -m aml_triage.amlworld && python -m aml_triage.rules && python -m aml_triage.train && python -m aml_triage.pipeline
```

## Design decisions

- **The LLM never makes the decision.** It gathers evidence and writes. A frozen, validated model decides close or review, and a human confirms.
- **Safety rules live in code, not prompts.** Date windows are clamped, the tool budget is enforced, and the document type follows the score.
- **Reproducible without a deterministic model.** Every tool call and its result fingerprint are logged before use, so a decision can be replayed even though Claude would not answer the same way twice.
- **Recall is guaranteed with a confidence bound**, not a point estimate: with 671 validation positives, the threshold keeps the 95% lower bound above 98%.
- **Honest evaluation.** Time-based splits, a frozen model checked by hash before testing, baselines held to the same recall target, and a leakage check on synthetic-only fields.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m aml_triage.generate        # synthetic bank, about 1 minute
python -m aml_triage.rules           # alerts and splits
python -m aml_triage.train           # features, scorer, frozen threshold
python -m aml_triage.pipeline        # final audited run on the test weeks
python -m aml_triage.export_demo     # data for the demo app
streamlit run app/streamlit_app.py   # the demo, at http://localhost:8501
pytest -q                            # 18 tests
```

Claude mode needs an API key in a `.env` file (`ANTHROPIC_API_KEY=...`, ignored by git):

```bash
python -m aml_triage.claude_compare --n 5
```

## Limitations

- Both datasets are synthetic (my bank and IBM's AMLworld). Real alert populations, typologies and analyst dispositions are messier, and the scorer would need retraining and revalidation on them.
- On AMLworld, with no customer profiles or news, the scorer clears 15% of false alarms at the 98% target, against 84% on the synthetic bank. Transaction data alone separates laundering from busy business accounts much less well.
- Some of the strongest features are an account's alert history and escalated neighbours. Without them the scorer still clears 66% of false alarms at 99% recall, but a new bank with no history would start closer to that.
- Rules are weekly SQL aggregates. A production system would use rolling windows and streaming.
- 589 test positives give a tight interval on recall, but rare patterns have fewer examples, so per-pattern recall is less certain.

All data is generated (my synthetic bank and IBM's public AMLworld); no real customer information is used.
