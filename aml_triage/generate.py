"""Synthetic ledger generator.

Builds a fake bank modelled on IBM AMLworld: ordinary customers, innocent
look-alikes that trip the rules, and hidden laundering schemes. Only scheme
transactions get is_laundering = 1.

Run:  python -m aml_triage.generate
"""
import hashlib
import sqlite3

import numpy as np
import pandas as pd

from . import config as C

# Name lists, so accounts look realistic in the demo
FIRST = ["Ana", "Ben", "Carla", "Dev", "Elif", "Femi", "Grace", "Hugo", "Ines", "Jon", "Kemi", "Liam",
         "Mara", "Nils", "Omar", "Priya", "Quinn", "Rosa", "Sam", "Tara", "Uma", "Victor", "Wen", "Yusuf", "Zoe"]
LAST = ["Abara", "Brandt", "Costa", "Dubois", "Eriksen", "Fofana", "Garcia", "Haddad", "Ivanova", "Jensen",
        "Kowalski", "Lopez", "Moreau", "Nakamura", "Okafor", "Patel", "Quiroga", "Rossi", "Silva", "Tanaka"]
BIZ_A = ["North", "Blue", "Granite", "Harbor", "Summit", "Cedar", "Atlas", "Pioneer", "Lumen", "Keystone"]
BIZ_B = {"business": ["Consulting", "Logistics", "Imports", "Studio", "Supply", "Holdings"],
         "merchant": ["Cafe", "Market", "Boutique", "Pharmacy", "Bakery", "Hardware"],
         "payroll": ["Manufacturing", "Staffing", "Construction", "Healthcare", "Foods"],
         "processor": ["Payments", "Pay Services", "Remit", "Settlement"],
         "cash_business": ["Car Wash", "Laundromat", "Diner", "Grocery", "Salon"]}
SECTOR = {"business": "professional services", "merchant": "retail", "payroll": "employer",
          "processor": "payment services", "cash_business": "cash-intensive retail"}
OCCUPATIONS = ["teacher", "nurse", "engineer", "driver", "student", "retired", "sales", "chef", "clerk"]

# Share of each customer type
KIND_P = {"individual": 0.70, "business": 0.13, "merchant": 0.06, "payroll": 0.03,
          "processor": 0.02, "cash_business": 0.06}
# Ordinary behaviour: payments sent per day, and the typical amount (log-mean, log-spread)
OUT_RATE = {"individual": 0.35, "business": 1.0, "merchant": 0.5, "payroll": 0.4,
            "processor": 0.0, "cash_business": 0.7}
AMOUNT = {"individual": (4.8, 1.0), "business": (7.8, 1.0), "merchant": (7.2, 0.8),
          "payroll": (8.0, 0.9), "processor": (9.0, 0.8), "cash_business": (7.3, 0.8)}


class Ledger:
    """Collects transactions as lists, then becomes one table at the end."""

    def __init__(self, rng, start):
        self.rng, self.start = rng, pd.Timestamp(start)
        self.rows = {k: [] for k in ["ts", "from_account", "to_account", "amount_usd", "currency",
                                     "payment_format", "is_laundering", "scheme_id", "typology"]}

    def add(self, ts, src, dst, usd, fmt, currency="US Dollar", laundering=0, scheme=None, typology=None):
        n = len(ts)
        many = lambda v: v if isinstance(v, (list, np.ndarray)) else [v] * n   # one value -> repeat it n times
        r = self.rows
        r["ts"].extend(ts)
        r["from_account"].extend(many(src))
        r["to_account"].extend(many(dst))
        r["amount_usd"].extend(np.round(usd, 2))
        r["currency"].extend(many(currency))
        r["payment_format"].extend(many(fmt))
        r["is_laundering"].extend([laundering] * n)
        r["scheme_id"].extend([scheme] * n)
        r["typology"].extend([typology] * n)

    def times(self, days):
        """Turn day numbers into timestamps. Ordinary activity happens in business hours."""
        days = np.asarray(days, dtype=float)
        hours = np.clip(self.rng.normal(13, 3, len(days)), 6, 22)   # mostly around 1pm
        return [self.start + pd.Timedelta(days=float(np.floor(d)), hours=float(h))
                for d, h in zip(days, hours)]


def build(seed=C.SEED, n_accounts=9000):
    rng = np.random.default_rng(seed)
    L = Ledger(rng, C.START)
    D = C.DAYS

    # ---------------- accounts ----------------
    kinds = rng.choice(list(KIND_P), n_accounts, p=list(KIND_P.values()))
    ids = np.array([f"A{i:05d}" for i in range(1, n_accounts + 1)])          # A00001, A00002, ...
    banks = rng.choice([f"B{b:03d}" for b in range(1, 21)], n_accounts)      # 20 banks
    names = [f"{rng.choice(FIRST)} {rng.choice(LAST)}" if k == "individual"
             else f"{rng.choice(BIZ_A)} {rng.choice(BIZ_B[k])}" for k in kinds]
    accounts = pd.DataFrame({"account_id": ids, "bank_id": banks, "entity_id": [f"E{i[1:]}" for i in ids],
                             "entity_name": names, "kind": kinds})
    by_kind = {k: ids[kinds == k] for k in KIND_P}
    indiv = by_kind["individual"]
    biz = np.concatenate([by_kind["business"], by_kind["payroll"], by_kind["cash_business"]])

    # Hidden criminal network. Schemes only use these accounts, so innocent customers are never labelled.
    mules = np.concatenate([rng.choice(indiv, 700, replace=False),
                            rng.choice(by_kind["business"], 250, replace=False)])     # some mules are front companies
    crooks = rng.choice(np.setdiff1d(np.concatenate([indiv, by_kind["business"]]), mules), 350, replace=False)
    role = dict.fromkeys(ids, "none")
    role.update(dict.fromkeys(mules, "mule"))
    role.update(dict.fromkeys(crooks, "crook"))

        # ---------------- ordinary activity ----------------

    # Go through every account one by one. "a" is the account ID, "k" is its type.
    for a, k in zip(ids, kinds):
        # Start from the normal payment rate for this type, then make this account a bit busier or quieter at random.
        rate = OUT_RATE[k] * rng.lognormal(0, 0.4)
        # Decide how many payments this account sends over the 91 days.
        n = rng.poisson(rate * D)
        # Only continue if the account sends at least one payment.
        if n:
            # Pick 3 to 8 regular people or businesses this account usually pays (like a landlord or a grocery store).
            pool = rng.choice(np.concatenate([indiv, biz]), rng.integers(3, 9))
            # For each payment, flip a weighted coin: 80% of payments go to a regular, 20% go to anyone.
            regular = rng.random(n) < 0.8
            # Choose the receiver: a regular if the coin said so, otherwise a random account.
            dst = np.where(regular, rng.choice(pool, n), rng.choice(ids, n))
            # If an account accidentally picked itself, send that payment to a random business instead.
            dst = np.where(dst == a, rng.choice(biz, n), dst)
            # Look up the typical amount size for this account type.
            mu, sd = AMOUNT[k]
            # Choose how each payment is made. ACH is most common, cheques are rare.
            fmt = rng.choice(["ACH", "Credit Card", "Wire", "Cheque"], n, p=[0.5, 0.3, 0.12, 0.08])
            # Choose the currency. 88% are in US dollars, the rest are foreign.
            cur = rng.choice(list(C.RATES_TO_USD), n, p=[0.88, 0.05, 0.03, 0.02, 0.02])
            # Add the payments: random days, from this account, to the chosen receivers, with random amounts.
            L.add(L.times(rng.uniform(0, D, n)), a, dst, rng.lognormal(mu, sd, n), fmt, cur)
        # About 15% of individuals also make a cash deposit now and then.
        if k == "individual" and rng.random() < 0.15:
            # Decide how many cash deposits (usually about 2).
            m = rng.poisson(2)
            # Only add them if there is at least one.
            if m:
                # Cash deposits come "from CASH" into the person's account, usually around $1,100.
                L.add(L.times(rng.uniform(0, D, m)), "CASH", a, rng.lognormal(7.0, 0.8, m), "Cash")

    # ---------------- merchants: look like FAN-IN, but are innocent ----------------

    # Go through every shop or cafe.
    for a in by_kind["merchant"]:
        # Decide how many customer payments it gets. On average about 1.8 a day, some shops are busier.
        n = rng.poisson(rng.lognormal(np.log(1.8), 0.5) * D)
        # Add card payments from random people to the shop, each around $60.
        L.add(L.times(rng.uniform(0, D, n)), rng.choice(indiv, n), a, rng.lognormal(4.1, 0.8, n), "Credit Card")

    # ---------------- payroll: looks like FAN-OUT, but is innocent ----------------

    # Go through every employer.
    for a in by_kind["payroll"]:
        # Pick the company's staff: between 6 and 39 people.
        staff = rng.choice(indiv, rng.integers(6, 40), replace=False)
        # Give each employee a fixed salary per pay day, around $2,200.
        salary = rng.lognormal(7.7, 0.3, len(staff))
        # Walk through every day of the 91 days.
        for d in range(D):
            # Work out the calendar date of this day.
            day = L.start + pd.Timedelta(days=d)
            # Pay day is the 1st and the 15th of each month.
            if day.day in (1, 15):
                # Pay every employee their salary, changed by up to 3% so it is not perfectly identical.
                L.add(L.times(np.full(len(staff), d)), a, staff, salary * rng.uniform(0.97, 1.03, len(staff)), "ACH")
        # Decide how many payments the company receives from its own customers.
        n = rng.poisson(1.2 * D)
        # Add that incoming revenue from random businesses, each around $3,600.
        L.add(L.times(rng.uniform(0, D, n)), rng.choice(biz, n), a, rng.lognormal(8.2, 0.8, n), "Wire")

    # ---------------- payment processors: look like RAPID MOVEMENT, but are innocent ----------------

    # Go through every payment company.
    for a in by_kind["processor"]:
        # Decide how many incoming payments it handles (between half and one and a half per day).
        n = rng.poisson(rng.uniform(0.5, 1.5) * D)
        # Only continue if there is at least one payment.
        if n:
            # Choose the size of each incoming payment, around $12,000.
            amt = rng.lognormal(9.4, 0.7, n)
            # Add the money coming in from random businesses.
            L.add(L.times(rng.uniform(0, D - 1, n)), rng.choice(biz, n), a, amt, "Wire")
            # Grab the timestamps of the payments we just added (the last n in the list).
            t_in = L.rows["ts"][-n:]
            # For each one, pick a time 2 to 30 hours later to send the money on.
            t_out = [t + pd.Timedelta(hours=float(h)) for t, h in zip(t_in, rng.uniform(2, 30, n))]
            # Send the money out to random businesses, keeping a small fee of 1 to 7 percent.
            L.add(t_out, a, rng.choice(biz, n), amt * rng.uniform(0.93, 0.99, n), "Wire")

    # ---------------- cash businesses: look like STRUCTURING, but are innocent ----------------

    # Go through every car wash, diner and similar business.
    for a in by_kind["cash_business"]:
        # Decide how many cash deposits it makes (about 0.6 a day).
        n = rng.poisson(0.6 * D)
        # 30% of these businesses habitually deposit just under $10,000.
        if rng.random() < 0.3:
            # Their deposits cluster around $8,600, kept between $1,000 and $30,000.
            amt = np.clip(rng.lognormal(np.log(8600), 0.12, n), 1000, 30000)
        # The other 70% deposit ordinary amounts.
        else:
            # Their deposits are around $3,000 with a wide spread.
            amt = rng.lognormal(np.log(3000), 0.6, n)
        # Add the cash deposits into the business account.
        L.add(L.times(rng.uniform(0, D, n)), "CASH", a, amt, "Cash")

    # ---------------- innocent individuals who look suspicious ----------------

    # 2.5% of people sold a house, then used the money to buy another (looks like RAPID MOVEMENT).
    for a in rng.choice(indiv, int(0.025 * len(indiv)), replace=False):
        # Pick the day the sale money arrives, leaving room for the purchase afterwards.
        d = rng.uniform(0, D - 6)
        # Pick the sale amount, between $40,000 and $300,000.
        amt = rng.uniform(40000, 300000)
        # Add the sale money coming in from a business (like a title company).
        L.add(L.times([d]), rng.choice(biz), a, [amt], "Wire")
        # Decide whether the money goes out in 1 or 2 payments.
        j = rng.integers(1, 3)
        # Send 85 to 100 percent of it out within half a day to 5 days.
        L.add(L.times(d + rng.uniform(0.5, 5, j)), a, rng.choice(biz, j), np.full(j, amt * rng.uniform(0.85, 1.0) / j), "Wire")

    # 4% of people collected money from friends for a group trip or gift (looks like FAN-IN).
    for a in rng.choice(indiv, int(0.04 * len(indiv)), replace=False):
        # Pick the day it starts and how many friends pay (10 to 30).
        d, k = rng.uniform(0, D - 4), rng.integers(10, 31)
        # Each friend pays between $20 and $400 within 3 days.
        L.add(L.times(d + rng.uniform(0, 3, k)), rng.choice(indiv, k, replace=False), a, rng.uniform(20, 400, k), "ACH")
        # 60% of them then pay for the trip or gift in one go.
        if rng.random() < 0.6:
            # That single payment goes to a business, between $500 and $8,000.
            L.add(L.times([d + rng.uniform(2, 6)]), a, rng.choice(biz), [rng.uniform(500, 8000)], "Credit Card")

    # 2.5% of people sell things online and get many small payments (looks like FAN-IN).
    for a in rng.choice(indiv, int(0.025 * len(indiv)), replace=False):
        # Decide how many sales, 1 to 3 a day.
        n = rng.poisson(rng.uniform(1, 3) * D)
        # Each buyer pays around $45 by card.
        L.add(L.times(rng.uniform(0, D, n)), rng.choice(indiv, n), a, rng.lognormal(3.8, 0.7, n), "Credit Card")

    # 1.2% of people paid many vendors at once, for example for a wedding (looks like FAN-OUT).
    for a in rng.choice(indiv, int(0.012 * len(indiv)), replace=False):
        # Pick the day and how many vendors (10 to 17).
        d, k = rng.uniform(0, D - 3), rng.integers(10, 18)
        # Pay each vendor $150 to $4,000 within 2 days, by ACH or card.
        L.add(L.times(d + rng.uniform(0, 2, k)), a, rng.choice(np.concatenate([indiv, biz]), k, replace=False),
              rng.uniform(150, 4000, k), rng.choice(["ACH", "Credit Card"], k))

    # 1.2% of people are paid in cash and deposit amounts near $10,000 (looks like STRUCTURING).
    for a in rng.choice(indiv, int(0.012 * len(indiv)), replace=False):
        # This happens 1 to 3 times for each of them.
        for _ in range(rng.integers(1, 4)):
            # Pick the starting day and how many deposits (3 or 4).
            d, k = rng.uniform(0, D - 7), rng.integers(3, 5)
            # Each deposit is between $7,500 and $9,950, spread over 6 days.
            L.add(L.times(d + rng.uniform(0, 6, k)), "CASH", a, rng.uniform(7500, 9950, k), "Cash")

        # ---------------- laundering schemes ----------------

    # A counter so each scheme gets its own ID like S0001.
    sid = 0

    # Helper that turns "hours after the start" into real timestamps for a scheme.
    def scheme_ts(d0, offsets_h):
        # How many timestamps we need.
        n = len(offsets_h)
        # 70% start in business hours (around noon), 30% at any hour of the day or night.
        start_h = np.where(rng.random(n) < 0.7, np.clip(rng.normal(12, 3, n), 6, 20), rng.uniform(0, 24, n))
        # Combine the scheme's start day, the start hour and the offset into one timestamp each.
        return [L.start + pd.Timedelta(days=float(np.floor(d0)), hours=float(h) + float(o)) for h, o in zip(start_h, offsets_h)]

    # How many schemes of each type to hide in the data.
    plan = [("fan_in", 260), ("fan_out", 170), ("structuring", 200), ("cycle", 120),
            ("scatter_gather", 130), ("rapid", 170)]

    # Go through each scheme type and how many of it to create.
    for typ, count in plan:
        # Create that many schemes of this type.
        for _ in range(count):
            # Give the scheme a new ID.
            sid += 1
            s = f"S{sid:04d}"
            # Pick the day the scheme starts, leaving room at the end so it finishes inside the 91 days.
            d0 = rng.uniform(2, D - 5)

            if typ == "fan_in":
                # Pick the mule who collects the money.
                mule = rng.choice(mules)
                # Decide how many accounts pay in (7 to 22).
                k = rng.integers(7, 23)
                # Pick the paying accounts from the criminal network.
                srcs = rng.choice(np.concatenate([mules, crooks]), k, replace=False)
                # Each pays between $1,500 and $9,500.
                amt = rng.uniform(1500, 9500, k)
                # Spread the payments over 3 days (72 hours), in time order.
                off = np.sort(rng.uniform(0, 72, k))
                # Work out the timestamps of the incoming payments.
                ts = scheme_ts(d0, off)
                # Pick how each one is paid.
                fmt = rng.choice(["ACH", "Wire", "Credit Card"], k)
                # Add the incoming payments, marked as laundering.
                L.add(ts, srcs, mule, amt, fmt, laundering=1, scheme=s, typology=typ)
                # The mule forwards 85 to 97 percent of the total, in 1 to 3 transfers.
                total, j = amt.sum() * rng.uniform(0.85, 0.97), rng.integers(1, 4)
                # Send it 6 to 40 hours after the last payment arrived.
                when = off[-1] + rng.uniform(6, 40, j)
                ts = scheme_ts(d0, when)
                # Choose which crooks receive it.
                to = rng.choice(crooks, j)
                # Add the outgoing transfers, split evenly.
                L.add(ts, mule, to, np.full(j, total / j), "Wire", laundering=1, scheme=s, typology=typ)

            elif typ == "fan_out":
                # Pick the crook who sends the money.
                src = rng.choice(crooks)
                # Decide how many mules receive it (8 to 20).
                k = rng.integers(8, 21)
                # Spread the payments over 2 days.
                ts = scheme_ts(d0, np.sort(rng.uniform(0, 48, k)))
                # Pick the receiving mules, all different.
                to = rng.choice(mules, k, replace=False)
                # Each payment is $2,000 to $9,000.
                amt = rng.uniform(2000, 9000, k)
                # Paid by ACH or wire.
                fmt = rng.choice(["ACH", "Wire"], k)
                # Add the payments, marked as laundering.
                L.add(ts, src, to, amt, fmt, laundering=1, scheme=s, typology=typ)

            elif typ == "structuring":
                # Pick who makes the deposits.
                who = rng.choice(np.concatenate([mules, crooks]))
                # Decide how many deposits (3 to 6).
                k = rng.integers(3, 7)
                # Each deposit is just under the $10,000 reporting limit.
                amt = rng.uniform(8000, 9900, k)
                # Spread them over 2 to about 7 days.
                off = np.sort(rng.uniform(0, rng.uniform(48, 160), k))
                # Work out the timestamps.
                ts = scheme_ts(d0, off)
                # Mostly cash, sometimes cheques.
                fmt = rng.choice(["Cash", "Cash", "Cheque"], k)
                # Add the deposits, marked as laundering.
                L.add(ts, "CASH", who, amt, fmt, laundering=1, scheme=s, typology=typ)
                # 60% of the time the money is then wired on to a crook.
                if rng.random() < 0.6:
                    ts = scheme_ts(d0, [off[-1] + rng.uniform(12, 72)])
                    L.add(ts, who, rng.choice(crooks), [amt.sum() * 0.95], "Wire", laundering=1, scheme=s, typology=typ)

            elif typ == "cycle":
                # Decide how many accounts are in the loop (3 to 5).
                n = rng.integers(3, 6)
                # Pick the accounts in the loop, all different.
                ring = rng.choice(np.concatenate([crooks, mules]), n, replace=False)
                # The starting amount is $20,000 to $120,000.
                amt = rng.uniform(20000, 120000)
                # Hours since the start of the scheme.
                t = 0.0
                # Move the money one step around the loop at a time.
                for i in range(n):
                    # Each step happens 6 to 60 hours after the last one.
                    t += rng.uniform(6, 60)
                    # A little is kept at each step (1 to 8 percent).
                    amt *= rng.uniform(0.92, 0.99)
                    # Pay the next account; after the last one, the money returns to the first ("% n" wraps around).
                    L.add(scheme_ts(d0, [t]), ring[i], ring[(i + 1) % n], [amt], "Wire", laundering=1, scheme=s, typology=typ)

            elif typ == "scatter_gather":
                # Pick the crook who starts it and the crook who ends up with the money.
                src, sink = rng.choice(crooks, 2, replace=False)
                # Decide how many mules are in the middle (6 to 14).
                m = rng.integers(6, 15)
                # Pick those mules.
                mids = rng.choice(mules, m, replace=False)
                # Each mule gets $3,000 to $9,500.
                amt = rng.uniform(3000, 9500, m)
                # Spread over the first day.
                off = rng.uniform(0, 24, m)
                # Scatter: the source pays every mule.
                L.add(scheme_ts(d0, off), src, mids, amt, "ACH", laundering=1, scheme=s, typology=typ)
                # Each mule forwards it 20 to 70 hours later.
                ts = scheme_ts(d0, off + rng.uniform(20, 70, m))
                # Gather: every mule pays the sink, keeping 2 to 10 percent.
                L.add(ts, mids, sink, amt * rng.uniform(0.9, 0.98, m), "ACH", laundering=1, scheme=s, typology=typ)

            elif typ == "rapid":
                # Pick the mule.
                mule = rng.choice(mules)
                # One big incoming wire of $25,000 to $150,000.
                amt = rng.uniform(25000, 150000)
                # Often in a foreign currency.
                cur = rng.choice(["Euro", "Mexican Peso", "US Dollar", "UK Pound"])
                # Work out its timestamp, then add it from a crook.
                ts = scheme_ts(d0, [0.0])
                L.add(ts, rng.choice(crooks), mule, [amt], "Wire", cur, laundering=1, scheme=s, typology=typ)
                # Send it straight out in 1 to 3 transfers, 2 to 30 hours later.
                j = rng.integers(1, 4)
                ts = scheme_ts(d0, rng.uniform(2, 30, j))
                to = rng.choice(crooks, j)
                # Keep 2 to 12 percent and split the rest evenly.
                L.add(ts, mule, to, np.full(j, amt * rng.uniform(0.88, 0.98) / j), "Wire", laundering=1, scheme=s, typology=typ)

    # ---------------- turn everything into one clean table ----------------

    # Turn the collected lists into a table.
    tx = pd.DataFrame(L.rows)
    # Drop anything that spilled past the 91 days.
    tx = tx[(tx.ts >= L.start) & (tx.ts < L.start + pd.Timedelta(days=D))]
    # Work out the amount in the original currency (we generated everything in US dollars).
    tx["amount_paid"] = (tx.amount_usd / tx.currency.map(C.RATES_TO_USD)).round(2)
    # Sort by time so the order is always the same.
    tx = tx.sort_values(["ts", "from_account", "to_account", "amount_paid"], kind="mergesort").reset_index(drop=True)
    # Store time as plain text, rounded to whole seconds.
    tx["ts"] = tx.ts.dt.strftime("%Y-%m-%dT%H:%M:%S")
    # Give every transaction a stable ID: a short fingerprint of its row number and contents.
    tx["txn_id"] = ["T" + hashlib.sha256(f"{i}|{r.ts}|{r.from_account}|{r.to_account}|{r.amount_paid}".encode()).hexdigest()[:12]
                    for i, r in enumerate(tx.itertuples())]
    # Stop with an error if any two transactions got the same ID.
    assert tx.txn_id.is_unique

    # ---------------- KYC profiles (from account type only, never from the answer key) ----------------

    # Expected monthly activity for each type: payments per day x typical amount x 30 days.
    exp = {k: OUT_RATE[k] * np.exp(AMOUNT[k][0] + AMOUNT[k][1] ** 2 / 2) * 30 for k in KIND_P}
    # Merchants also expect their customer card payments.
    exp["merchant"] += 1.8 * np.exp(4.1 + 0.32) * 30
    # Processors expect large flows in and out.
    exp["processor"] = 1.0 * np.exp(9.4 + 0.245) * 30 * 2
    # Cash businesses expect their deposits.
    exp["cash_business"] = 0.6 * 4500 * 30
    # Employers expect two payrolls a month.
    exp["payroll"] += 20 * 2300 * 2
    # Start the KYC table from the account list.
    kyc = accounts[["account_id", "entity_id"]].copy()
    # Each profile gets an ID like K00001.
    kyc["kyc_id"] = ["K" + a[1:] for a in kyc.account_id]
    # Person or business.
    kyc["customer_type"] = np.where(accounts.kind == "individual", "individual", "business")
    # A job for people, a sector for businesses.
    kyc["occupation_or_sector"] = [rng.choice(OCCUPATIONS) if k == "individual" else SECTOR[k] for k in accounts.kind]
    # Declared monthly volume, made noisy on purpose, and 10% are out of date (only a quarter of the real amount).
    kyc["expected_monthly_usd"] = [round(exp[k] * rng.lognormal(0, 0.6) * (0.25 if rng.random() < 0.1 else 1.0), -2)
                                   for k in accounts.kind]
    # Decide which accounts are new: 40% of mules (realistic), 15% of everyone else.
    new_acct = np.array([rng.random() < (0.4 if role[a] == "mule" else 0.15) for a in accounts.account_id])
    # New accounts opened 20 to 400 days ago; older ones up to 10 years ago (days before the start).
    onboard = np.where(new_acct, rng.uniform(-400, -20, len(kyc)), rng.uniform(-3650, -60, len(kyc)))
    # Turn those day counts into dates.
    kyc["onboarded_on"] = [(L.start + pd.Timedelta(days=float(d))).strftime("%Y-%m-%d") for d in onboard]
    # Risk rating: processors and cash businesses are rated riskier, as banks do.
    kyc["risk_rating"] = [rng.choice(["low", "medium", "high"],
                                     p=[0.55, 0.35, 0.10] if k in ("processor", "cash_business") else [0.75, 0.21, 0.04])
                          for k in accounts.kind]

    # ---------------- adverse media (fake news hits, only weakly linked to crime) ----------------

    # Start an empty list of news hits.
    media = []
    # Go through every account with its name.
    for a, n in zip(accounts.account_id, accounts.entity_name):
        # Chance of a news hit: crooks 12%, mules 4%, innocent customers 2.5%. Noisy on purpose.
        p = 0.12 if role[a] == "crook" else 0.04 if role[a] == "mule" else 0.025
        # Roll the dice.
        if rng.random() < p:
            # Create one news record.
            media.append({"media_id": f"M{a[1:]}", "entity_id": "E" + a[1:], "entity_name": n,
                          "source": rng.choice(["Local Tribune", "Business Wire Daily", "Metro Courier", "Regional Ledger"]),
                          "published": (L.start - pd.Timedelta(days=int(rng.integers(10, 900)))).strftime("%Y-%m-%d"),
                          "headline": rng.choice(["named in civil dispute with former partner",
                                                  "linked to company under tax inquiry",
                                                  "mentioned in report on online marketplace fraud",
                                                  "subject of consumer complaints",
                                                  "listed as director of dissolved firm"])})
    # Turn the list into a table.
    media = pd.DataFrame(media)
    # Hand back the four tables. The "kind" column is dropped: the system must not know who is a merchant or mule.
    return tx, accounts.drop(columns=["kind"]), kyc, media


def main():
    # Make sure the data folder exists.
    C.DATA.mkdir(exist_ok=True)
    # Build the whole fake bank.
    tx, accounts, kyc, media = build()
    # Delete any old database so we start fresh.
    if C.LEDGER_DB.exists():
        C.LEDGER_DB.unlink()
    # Open (create) the database file.
    con = sqlite3.connect(C.LEDGER_DB)
    # Save the transactions the system is allowed to see, plus the label column for grading later.
    tx[["txn_id", "ts", "from_account", "to_account", "amount_paid", "currency", "amount_usd",
        "payment_format", "is_laundering"]].to_sql("transactions", con, index=False)
    # Save which scheme each laundering transaction belongs to, kept apart, for grading only.
    tx[["txn_id", "scheme_id", "typology"]].dropna().to_sql("answer_key", con, index=False)
    # Save accounts, KYC profiles and news hits.
    accounts.to_sql("accounts", con, index=False)
    kyc.to_sql("kyc_profiles", con, index=False)
    media.to_sql("adverse_media", con, index=False)
    # Add indexes so looking up an account's transactions is fast (like a book's index).
    con.execute("CREATE INDEX ix_from ON transactions(from_account, ts)")
    con.execute("CREATE INDEX ix_to ON transactions(to_account, ts)")
    # Write everything to disk and close.
    con.commit()
    con.close()
    # Print a summary.
    print(f"transactions: {len(tx):,}  laundering: {tx.is_laundering.sum():,} ({tx.is_laundering.mean():.2%})  "
          f"accounts: {len(accounts):,}  media hits: {len(media)}")


# Run main() when started with: python -m aml_triage.generate
if __name__ == "__main__":
    main()