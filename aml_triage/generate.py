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

    # Part 2B continues here: ordinary activity and innocent look-alikes
    return accounts, role, by_kind


if __name__ == "__main__":
    accounts, role, by_kind = build()
    print(accounts.head())
    print(accounts.kind.value_counts())
    print(pd.Series(role).value_counts())