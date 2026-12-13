"""
rate_selection.py: five-seed learning-rate selection (paper, Appendix "Rate selection on five seeds").

Reads seed_floor_lr*.json written by script17_seed_floor.py (one file per shared learning rate)
and prints, for each arm, the selection-split AUROC after the third update (incident cohorts,
mean over both targets) as mean +- SD over the five seeds, the rate with the highest mean,
and how often each rate is best when the seeds are taken one at a time.

Usage:  python rate_selection.py [DIR]      (DIR holds seed_floor_lr*.json; default: .)
        python rate_selection.py results/main   reproduces the paper's numbers from the saved results
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

RATES = ["1e-4", "3e-4", "1e-3", "3e-3", "1e-2"]


def main(d: Path) -> None:
    runs = {r: json.loads((d / f"seed_floor_lr{r}.json").read_text())
            for r in RATES if (d / f"seed_floor_lr{r}.json").exists()}
    if not runs:
        raise SystemExit(f"no seed_floor_lr*.json in {d}")
    print(f"selection metric: {next(iter(runs.values()))['selection_metric']}")
    for arm in ["B", "C"]:
        print(f"\narm {arm}")
        means = {}
        for r, res in runs.items():
            v = np.array(list(res["sel_auc"][arm].values()), dtype=float)
            means[r] = v.mean()
            print(f"  {r:>5}: {v.mean():.3f} +- {v.std(ddof=1):.3f}  (n={len(v)})")
        print(f"  best mean: {max(means, key=means.get)}")
        seeds = list(next(iter(runs.values()))["sel_auc"][arm].keys())
        per_seed = Counter(max(runs, key=lambda r: runs[r]["sel_auc"][arm][s]) for s in seeds)
        print("  best rate per seed: " + ", ".join(f"{r} x{n}" for r, n in per_seed.most_common()))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("."))
