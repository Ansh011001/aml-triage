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
RULES_FILE = "rules.sql"  # the SQL file with the monitoring rules
# The rule names, in the order the scorer sees them as yes/no features.
RULE_IDS = ["fan_in_v1", "fan_out_v1", "rapid_movement_v1", "structuring_v1"]
SPLIT_WINDOWS = None  # None: split by alert share (60/20/20). A dict pins windows to train/valid/test.
FEATURES_VERSION = "features_v1"
THRESHOLD_VERSION = "threshold_v1"

RECALL_TARGET = 0.98 #we want to recall at least this fraction of the alerts that are actually suspicious
CONFIDENCE = 0.95 #we want to be 95% sure that true recall is at least RECALL_TARGET
DISPOSITION_LAG_DAYS = 7 # a past alert counts as "escalated" only a week after it was created, to give the human investigators time to review it
WINDOW_DAYS = 7 # each alert covers one week
HISTORY_DAYS = 28 # the investigator looks back 4 weeks for the account's normal behaviour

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

# Which dataset to use. Default: our synthetic bank. Set AML_DATASET=amlworld to run everything on IBM's
# public AMLworld benchmark instead. Its files, model and results live in their own folders, so the two never mix.
DATASET = os.environ.get("AML_DATASET", "synthetic")
if DATASET == "amlworld":
    DATA = ROOT / "data" / "amlworld"
    MODELS = ROOT / "models" / "amlworld"
    LEDGER_DB = DATA / "ledger.db"
    AUDIT_DB = DATA / "audit.db"
    START = "2022-09-01"  # AMLworld HI-Small covers September 1 to 10, 2022
    DAYS = 10
    WINDOW_DAYS = 1  # only 10 days of data, so alerts cover one day each
    HISTORY_DAYS = 3  # look back 3 days for the account's normal behaviour
    DISPOSITION_LAG_DAYS = 1  # an earlier alert's outcome is known one day after its window ends
    # Pin the split to days, so rule versions with different alert volumes are compared on the same days.
    SPLIT_WINDOWS = {"train": [0, 1, 2, 3], "valid": [4, 5, 6], "test": [7, 8, 9]}
    # AML_RULES=v1 reruns the original rules; the default is the redesigned v2.
    if os.environ.get("AML_RULES", "v2") == "v2":
        RULE_VERSION = "rules_amlworld_v2"
        RULES_FILE = "rules_amlworld_v2.sql"
        RULE_IDS = ["fan_in_v1", "fan_out_v1", "structuring_v1", "new_cp_ach_in_v2", "new_cp_ach_out_v2"]
elif DATASET != "synthetic":
    raise ValueError(f"unknown AML_DATASET {DATASET!r}: use synthetic or amlworld")
