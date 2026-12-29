"""Day 8: how much work the scorer could save at different recall guarantees, on the validation days.

Run:  AML_DATASET=amlworld python -m aml_triage.tradeoff

The frozen 98% threshold is not changed. This only shows the trade-off a bank could choose instead,
and how many validation cases each guarantee needs.
"""
import numpy as np
import pandas as pd

from . import config as C
from .features import FEATURES
from .scoring import load, pick_threshold, recall_lower_bound


def main():
    F = pd.read_csv(C.DATA / "features_dev.csv")
    va = F[F.split == "valid"]
    y = va.label.values
    art = load(C.MODELS / "scorer_v1.joblib")
    s = art["model"].predict_proba(va[FEATURES].values)[:, 1]
    pos = int(y.sum())
    print(f"validation: {len(va):,} alerts, {pos} laundering\n")
    print(f"{'recall target':<15}{'threshold':>10}{'kept':>10}{'lower bound':>13}{'false alarms cleared':>23}")
    for target in [0.98, 0.95, 0.90, 0.80]:
        t = pick_threshold(s, y, target=target)
        caught = int(((s >= t) & (y == 1)).sum())
        cleared = float(((s < t) & (y == 0)).sum() / max((y == 0).sum(), 1))
        print(f"{target:<15.0%}{t:>10.4f}{f'{caught}/{pos}':>10}{recall_lower_bound(caught, pos):>13.2%}{cleared:>23.1%}")
    # Without any guarantee: what the scores alone would do if we only needed to keep this share on this sample.
    print("\nobserved recall only (no confidence bound), for comparison:")
    order = np.sort(s[y == 1])
    for keep in [0.98, 0.95, 0.90]:
        t = order[int(np.floor((1 - keep) * pos))]
        print(f"  keep {keep:.0%} of these {pos}: false alarms cleared {float(((s < t) & (y == 0)).sum() / (y == 0).sum()):.1%}")
    # How many validation cases each guarantee needs at minimum (all caught).
    print("\nminimum laundering cases needed to prove each target with 95% confidence (if every one is caught):")
    for target in [0.98, 0.95, 0.90]:
        n = next(n for n in range(1, 5000) if recall_lower_bound(n, n) >= target)
        print(f"  {target:.0%}: {n}")


if __name__ == "__main__":
    main()
