"""
Shared settings. Every version string here is written into the audit log.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent # the aml-triage folder
DATA  = ROOT / "data"
MODELS = ROOT / "models"
LEDGER_DB = DATA / "ledger.db" #transactions, accounts, alerts
AUDIT_DB = DATA / "audit.db" #the tamper-proof audit log

START = "2026-01-05" #first day of our fake ledger(a Monday)
DAYS = 91 # 13 weeks of data, 3 months
SEED = 7 # same seed = same fake data every time

RATES_TO_USD = {
    "US Dollar": 1.0,
    "Euro": 1.08,
    "UK Pound": 1.27,
    "Canadian Dollar": 0.73,
    "Mexican Peso": 0.055}

RULE_VERSION = "rules_v1"
FEATURES_VERSION = "features_v1"
THRESHOLD_VERSION = "threshold_v1"

RECALL_TARGET = 0.98 #we want to recall at least this fraction of the alerts that are actually suspicious
CONFIDENCE = 0.95 #we want to be 95% sure that true recall is at least RECALL_TARGET
DISPOSITION_LAG_DAYS = 7 # a past alert counts as "escalated" only a week after it was created, to give the human investigators time to review it

# Load secrets from the .env file (which git ignores) into the environment, so the Claude client can find the key.
import os
# The .env file in the project folder.
_env = ROOT / ".env"
# Only if the file exists.
if _env.exists():
    # Read it line by line.
    for _line in _env.read_text().splitlines():
        # Skip blank lines and comments; keep lines like NAME=value.
        if "=" in _line and not _line.strip().startswith("#"):
            # Split at the first = sign.
            _k, _v = _line.split("=", 1)
            # Set it, unless it is already set in the terminal.
            os.environ.setdefault(_k.strip(), _v.strip())