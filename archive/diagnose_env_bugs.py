# experiments/diagnose_env_bugs.py
"""Diagnostics for suspected simulator/baseline issues (v2).

Run from the project root, on the commit that produced the reported results:
    python -m experiments.diagnose_env_bugs

Checks:
  1. which cost-load reference step() reads, and which reward weights are live;
  2. share of analytic queries at the queue-load cap (reference 5 vs 16, cost_scale 1 vs 3);
  3. health_factor ratchet on nodes without scheduled events;
  4. RNG coupling between routers (paired-design check);
  5. LinTS context mismatch (features at route() vs at update());
  6. anatomy of >2000 ms events under the cost-threshold router.
"""
from __future__ import annotations

import inspect

import numpy as np
from scipy import stats

from experiments.run_experiment import CFG, _make_env
from src.bandit import LinTSRouter
from src.baselines import CostThresholdRouter, RoundRobinRouter
from src.environment import COL, STATE_DIM, HybridDBEnv
from src.workload import Query, WorkloadGenerator

SEED = 1000
N_STEPS = 60_000
N_RNG_STEPS = 20_000
N_BANDIT_STEPS = 3_000
N_MC = 1_000_000
CATASTROPHIC_MS = 2000.0
FEATURES = ["qtype", "log1p_cost", "strict", "row_min_queue", "row_healthy_frac",
            "col_min_queue", "col_healthy_frac", "col_cache_warmth", "col_repl_lag",
            "row_avg_health", "col_avg_health"]


def make_queries(n: int, seed: int) -> list[Query]:
    """Generate the workload exactly as run_experiment does."""
    wl = CFG["workload"]
    gen = WorkloadGenerator(
        n, seed=seed,
        drift_enabled=bool(wl.get("drift_enabled", 1)),
        phases=wl.get("phases"),
        cost_distributions=wl.get("cost_distributions"),
    )
    queries, _ = gen.generate()
    return queries


def check_static() -> None:
    """Which reference does step() read, and which reward weights are live."""
    src = inspect.getsource(HybridDBEnv.step)
    env = _make_env(SEED, CFG)
    print("== 1. static checks ==")
    print("step() reads self.cost_load_reference (per type):", "self.cost_load_reference" in src)
    print("step() reads self.COST_LOAD_REFERENCE (class const):", "self.COST_LOAD_REFERENCE" in src)
    print("effective reward weights:", env.reward_weights)


def check_cap_share() -> None:
    """Share of analytic queries at max_arrival_load for reference 5 vs 16."""
    a = CFG["workload"]["cost_distributions"]["analytic"]
    mu, sigma = a["mu"], a["sigma"]
    mult = CFG["nodes"].get("max_arrival_load_mult", HybridDBEnv.MAX_ARRIVAL_LOAD_MULT)
    rng = np.random.default_rng(0)
    base_cost = rng.lognormal(mu, sigma, N_MC)
    print("== 2. share of analytic queries at queue-load cap ==")
    for scale in (1.0, 3.0):
        for ref in (5.0, 16.0):
            mc = float(np.mean(base_cost * scale / ref >= mult))
            an = float(stats.norm.sf((np.log(mult * ref / scale) - mu) / sigma))
            print(f"cost_scale={scale:.0f} ref={ref:>4.1f}  MC={mc:.4f}  analytic={an:.4f}")


def run_trace(router, n_steps: int, seed: int):
    """Run one router; return per-step health_factor, flicker counters, node ids."""
    env = _make_env(seed, CFG)
    nodes = env.row_nodes + env.col_nodes
    health, flick = [], []
    for q in make_queries(n_steps, seed):
        action = router.route(q, env, env.valid_actions(q))
        env.step(q, action)
        health.append([n.health_factor for n in nodes])
        flick.append([n._flicker_remaining for n in nodes])
    return np.array(health), np.array(flick), [n.node_id for n in nodes]


def check_ratchet() -> None:
    """Is health_factor monotone non-decreasing on nodes without scheduled events?"""
    events = [CFG["degradation"]] + list(CFG["degradation"].get("extra", []))
    scheduled = {f"{ev['engine']}_{ev['node_idx']}" for ev in events}
    health, _, ids = run_trace(CostThresholdRouter(), N_STEPS, SEED)
    marks = [m for m in (999, 4_999, 19_999, N_STEPS - 1) if m < len(health)]
    print("== 3. health_factor ratchet ==")
    print("node      sched  " + "  ".join(f"h@{m + 1}" for m in marks) + "  monotone_non_decreasing")
    for j, nid in enumerate(ids):
        mono = bool(np.all(np.diff(health[:, j]) >= -1e-12))
        vals = "  ".join(f"{health[m, j]:6.2f}" for m in marks)
        print(f"{nid:<8}  {str(nid in scheduled):<5}  {vals}  {mono}")


def check_rng_coupling() -> None:
    """Do two routers on the same seed see the same flicker schedule?"""
    _, f_rr1, _ = run_trace(RoundRobinRouter(), N_RNG_STEPS, SEED)
    _, f_rr2, _ = run_trace(RoundRobinRouter(), N_RNG_STEPS, SEED)
    _, f_ct, _ = run_trace(CostThresholdRouter(), N_RNG_STEPS, SEED)
    diff = (f_rr1 != f_ct).any(axis=1)
    print("== 4. RNG coupling ==")
    print("same router twice -> identical flicker schedule:", bool(np.array_equal(f_rr1, f_rr2)))
    print("RR vs CostThreshold -> share of steps with different flicker state:", round(float(diff.mean()), 4))
    print("first differing step:", int(np.argmax(diff)) if diff.any() else None)


def check_bandit_context() -> None:
    """How different are features at update() time (run_episode order) from route() time?"""
    env = _make_env(SEED, CFG)
    bandit = LinTSRouter(dim=STATE_DIM, alpha=CFG["bandit"]["alpha"], seed=SEED)
    diffs = []
    for q in make_queries(N_BANDIT_STEPS, SEED):
        action = bandit.route(q, env, env.valid_actions(q))
        x_before = env.state_vector(q)
        _, reward, _, _ = env.step(q, action)
        x_after = env.state_vector(q)                       # what the ORIGINAL update() sees
        bandit.update(q, env, action, reward)
        diffs.append(np.abs(x_after - x_before))
    d = np.array(diffs)
    print("== 5. LinTS context mismatch (mean |x_after - x_before|, share of steps differing) ==")
    for k, name in enumerate(FEATURES):
        print(f"{name:<18} mean_abs={d[:, k].mean():.4f}  share_diff={float((d[:, k] > 1e-9).mean()):.3f}")


def check_catastrophe_anatomy() -> None:
    """Where do >2000 ms events come from under the cost-threshold router?"""
    env = _make_env(SEED, CFG)
    router = CostThresholdRouter()
    warm = int(CFG["workload"].get("warmup_queries", 0))
    nodes = {n.node_id: n for n in env.row_nodes + env.col_nodes}
    lat, qtype, on_col, health, lower = [], [], [], [], []
    for i, q in enumerate(make_queries(int(CFG["workload"]["n_queries"]), SEED)):
        action = router.route(q, env, env.valid_actions(q))
        latency, _, _, info = env.step(q, action)
        if i < warm:
            continue
        node = nodes.get(info["node_id"])
        lat.append(latency)
        qtype.append(q.qtype)
        on_col.append(action == COL)
        health.append(node.health_factor if node is not None else np.nan)
        base = min(env.SERVICE_BASE[(q.qtype, a)] for a in env.valid_actions(q))
        ratio = q.cost / env.cost_scaling_reference[q.qtype]
        lower.append(base * ratio ** env.cost_scaling_exponent)   # noise-free, healthy, queue-free bound
    lat_a, qt, col_a = np.array(lat), np.array(qtype), np.array(on_col)
    h, lb = np.array(health), np.array(lower)
    cat = lat_a > CATASTROPHIC_MS
    print("== 6. anatomy of >2000 ms events (cost-threshold, measured window) ==")
    print(f"n={len(lat_a)}  share>2000ms={cat.mean():.4f}")
    print(f"noise-free healthy queue-free lower bound > 2000ms: {(lb > CATASTROPHIC_MS).mean():.4f}")
    if cat.any():
        print(f"share of events that are analytic: {(qt[cat] == 'analytic').mean():.3f}")
        print(f"share of events routed to COL: {col_a[cat].mean():.3f}")
        print(f"median health of serving node: events={np.nanmedian(h[cat]):.2f}  all={np.nanmedian(h):.2f}")
        print(f"share of events with serving-node health>=4: {np.nanmean(h[cat] >= 4):.3f}")


def main() -> None:
    """Single entry point."""
    check_static()
    check_cap_share()
    check_ratchet()
    check_rng_coupling()
    check_bandit_context()
    check_catastrophe_anatomy()


if __name__ == "__main__":
    main()