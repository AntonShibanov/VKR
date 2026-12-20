# experiments/diagnose_offline_log.py
"""How many ROW/COL observations does the offline bandit log give GBM? (cheap check)

Run from the project root: python -m experiments.diagnose_offline_log
"""
from __future__ import annotations

import numpy as np

from experiments.run_experiment import CFG
from src.offline_logs import build_bandit_log
from src.workload import WorkloadGenerator

N_SEEDS = 5
ROW, COL = 0, 1


def main() -> None:
    """Print per-seed action counts and median latency of the offline log."""
    for seed in range(CFG["seed0"], CFG["seed0"] + N_SEEDS):
        queries, _ = WorkloadGenerator(
            CFG["offline"]["n_offline_queries"], seed=seed, drift_enabled=False
        ).generate()
        _, actions, latencies = build_bandit_log(
            queries, seed=seed, env_kwargs=CFG["nodes"], bandit_alpha=CFG["bandit"]["alpha"]
        )
        print(f"seed={seed} ROW={int((actions == ROW).sum())} COL={int((actions == COL).sum())} "
              f"median_latency_ms={float(np.median(latencies)):.2f}")


if __name__ == "__main__":
    main()
