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

    # Part 2C continues here: laundering schemes, KYC profiles, saving to the database
    # For now, hand back everything we built so we can check it.
    return L, accounts, role, by_kind


# This part only runs when you start the file with: python -m aml_triage.generate
if __name__ == "__main__":
    # Build the fake bank and all its transactions.
    L, accounts, role, by_kind = build()
    # Turn the collected lists into one table.
    tx = pd.DataFrame(L.rows)
    # Show how many transactions were created, with commas for readability.
    print(f"transactions: {len(tx):,}")
    # Show how many of each payment type there are.
    print(tx.payment_format.value_counts())
    # Show the 3 biggest payments, to check the house sales and processor wires look right.
    print(tx.sort_values("amount_usd", ascending=False).head(3)[["ts", "from_account", "to_account", "amount_usd"]])