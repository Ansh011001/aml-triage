"""Day 8: load IBM's public AMLworld benchmark (HI-Small) into the same ledger format as our synthetic bank.

Download the three HI-Small files from Kaggle (dataset ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
into data/amlworld/raw/:
    HI-Small_Trans.csv   HI-Small_accounts.csv   HI-Small_Patterns.txt

Run:  AML_DATASET=amlworld python -m aml_triage.amlworld

After this, every other step (rules, train, pipeline) runs unchanged with AML_DATASET=amlworld.
"""
# hashlib makes stable transaction IDs.
import hashlib
# sqlite3 writes the ledger database.
import sqlite3
# time measures how long the load takes.
import time

import numpy as np
import pandas as pd

from . import config as C

RAW = C.DATA / "raw"
# AMLworld's columns. The file has two columns both called "Account" (sender, then receiver);
# we give them our own names on load so nothing depends on how pandas renames duplicates.
COLS = ["ts", "from_bank", "from_acct", "to_bank", "to_acct", "amount_received", "receiving_currency",
        "amount_paid", "payment_currency", "payment_format", "is_laundering"]
# Keep only the first 10 days. 99.98% of transactions fall in September 1-10; the few rows after that are
# mostly laundering, so keeping them would let a model learn "a late date means laundering".
CUTOFF = "2022-09-11"


def account_id(bank, acct):
    """One ID per account, in the same 'A...' style as our synthetic bank, so every tool works unchanged."""
    return "A" + bank.astype(str).str.lstrip("0").replace("", "0") + "-" + acct.astype(str)


def usd_rates(df):
    """Exchange rates to US dollars, measured from the data itself.

    AMLworld records both the amount paid and the amount received, often in different currencies.
    Where one side is in dollars, received / paid is the exchange rate. The median ignores odd rows.
    """
    rates = {"US Dollar": 1.0}
    for ccy in df.payment_currency.unique():
        if ccy == "US Dollar":
            continue
        # Paid in this currency, received in dollars: dollars per unit = received / paid.
        a = df[(df.payment_currency == ccy) & (df.receiving_currency == "US Dollar") & (df.amount_paid > 0)]
        # Paid in dollars, received in this currency: dollars per unit = paid / received.
        b = df[(df.receiving_currency == ccy) & (df.payment_currency == "US Dollar") & (df.amount_received > 0)]
        ratios = pd.concat([a.amount_received / a.amount_paid, b.amount_paid / b.amount_received])
        rates[ccy] = float(ratios.median()) if len(ratios) else np.nan
    return rates


def load_patterns(path, key_to_id):
    """Read the pattern file: blocks of laundering transactions, each labelled with its typology."""
    rows, typology, scheme = [], None, 0
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("BEGIN LAUNDERING ATTEMPT"):
            # "BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 16-degree Fan-Out" -> "fan_out"
            typology = line.split("-", 1)[1].split(":")[0].strip().lower().replace("-", "_")
            scheme += 1
        elif line.startswith("END LAUNDERING ATTEMPT"):
            typology = None
        elif typology and line:
            p = line.split(",")
            ts = pd.Timestamp(p[0].replace("/", "-")).strftime("%Y-%m-%dT%H:%M:%S")
            frm = account_id(pd.Series([p[1]]), pd.Series([p[2]]))[0]
            to = account_id(pd.Series([p[3]]), pd.Series([p[4]]))[0]
            tid = key_to_id.get((ts, frm, to, round(float(p[7]), 2), p[8], p[9]))
            if tid:
                rows.append({"txn_id": tid, "scheme_id": f"S{scheme:05d}", "typology": typology})
    return pd.DataFrame(rows).drop_duplicates("txn_id")


def main():
    t0 = time.time()
    print("[1/5] reading HI-Small_Trans.csv ...")
    df = pd.read_csv(RAW / "HI-Small_Trans.csv", header=0, names=COLS,
                     dtype={"from_bank": str, "from_acct": str, "to_bank": str, "to_acct": str})
    n_raw = len(df)
    # Timestamps like "2022/09/01 00:20" become "2022-09-01T00:20:00", the format the rest of the code uses.
    df["ts"] = pd.to_datetime(df.ts, format="%Y/%m/%d %H:%M").dt.strftime("%Y-%m-%dT%H:%M:%S")
    tail = df[df.ts >= CUTOFF]
    df = df[df.ts < CUTOFF].copy()
    df["from_account"] = account_id(df.from_bank, df.from_acct)
    df["to_account"] = account_id(df.to_bank, df.to_acct)

    print("[2/5] converting to US dollars with rates measured from the data ...")
    # Measure rates BEFORE dropping self-transfers: most currency conversions are an account converting
    # its own money, so those rows hold almost all the exchange-rate evidence.
    rates = usd_rates(df)
    for k, v in sorted(rates.items()):
        print(f"      {k:<20} {v:,.4f}")
    missing = [k for k, v in rates.items() if not np.isfinite(v)]
    # Never drop rows silently: stop if any currency has no measurable rate.
    if missing:
        raise SystemExit(f"no exchange rate could be measured for: {missing}")
    df["amount_usd"] = (df.amount_paid * df.payment_currency.map(rates)).round(2)
    df["currency"] = df.payment_currency
    # Self-transfers (mostly "Reinvestment") move no money between parties, and would trip the rapid-movement
    # rule on their own (the same money counts as both in and out). Count them, then drop them.
    self_loop = df.from_account == df.to_account
    print(f"      {n_raw:,} rows; dropped {len(tail):,} after {CUTOFF} ({tail.is_laundering.mean():.0%} laundering) "
          f"and {self_loop.sum():,} self-transfers ({int(df[self_loop].is_laundering.sum())} laundering)")
    df = df[~self_loop].reset_index(drop=True)


    print("[3/5] making stable transaction IDs ...")
    # 16 hex characters (64 bits): with 5 million rows, 12 characters would risk a collision.
    df["txn_id"] = ["T" + hashlib.sha256(f"{i}|{t}|{f}|{o}|{a}".encode()).hexdigest()[:16]
                    for i, t, f, o, a in zip(df.index, df.ts, df.from_account, df.to_account, df.amount_paid)]
    assert df.txn_id.is_unique

    print("[4/5] reading accounts and laundering patterns (the answer key) ...")
    acc = pd.read_csv(RAW / "HI-Small_accounts.csv", dtype=str)
    acc.columns = ["bank_name", "bank_id", "account_number", "entity_id", "entity_name"]
    accounts = pd.DataFrame({"account_id": account_id(acc.bank_id, acc.account_number), "bank_id": acc.bank_id,
                             "entity_id": acc.entity_id, "entity_name": acc.entity_name}).drop_duplicates("account_id")
    key_to_id = dict(zip(zip(df.ts, df.from_account, df.to_account, df.amount_paid.round(2),
                             df.payment_currency, df.payment_format), df.txn_id))
    key = load_patterns(RAW / "HI-Small_Patterns.txt", key_to_id)
    # Laundering transactions that are not part of a listed pattern still count; their typology is "unlisted".
    rest = df[(df.is_laundering == 1) & ~df.txn_id.isin(key.txn_id)]
    key = pd.concat([key, pd.DataFrame({"txn_id": rest.txn_id, "scheme_id": None, "typology": "unlisted"})])

    print("[5/5] writing the ledger ...")
    C.DATA.mkdir(parents=True, exist_ok=True)
    if C.LEDGER_DB.exists():
        C.LEDGER_DB.unlink()
    con = sqlite3.connect(C.LEDGER_DB)
    df[["txn_id", "ts", "from_account", "to_account", "amount_paid", "currency", "amount_usd",
        "payment_format", "is_laundering"]].to_sql("transactions", con, index=False, chunksize=200_000)
    key.to_sql("answer_key", con, index=False)
    accounts.to_sql("accounts", con, index=False)
    # AMLworld has no customer profiles or news. Empty tables keep the tools working: they answer "not found".
    pd.DataFrame(columns=["account_id", "entity_id", "kyc_id", "customer_type", "occupation_or_sector",
                          "expected_monthly_usd", "onboarded_on", "risk_rating"]).to_sql("kyc_profiles", con, index=False)
    pd.DataFrame(columns=["media_id", "entity_id", "entity_name", "source", "published", "headline"]).to_sql(
        "adverse_media", con, index=False)
    con.execute("CREATE INDEX ix_from ON transactions(from_account, ts)")
    con.execute("CREATE INDEX ix_to ON transactions(to_account, ts)")
    con.commit()
    con.close()
    lab = key.typology.value_counts()
    print(f"\ntransactions: {len(df):,}  laundering: {int(df.is_laundering.sum()):,} ({df.is_laundering.mean():.3%})  "
          f"accounts: {pd.concat([df.from_account, df.to_account]).nunique():,}")
    print("laundering by pattern:", ", ".join(f"{k} {v:,}" for k, v in lab.items()))
    print(f"days: {df.ts.str[:10].min()} to {df.ts.str[:10].max()}  |  done in {time.time() - t0:.0f}s -> {C.LEDGER_DB}")


if __name__ == "__main__":
    main()
