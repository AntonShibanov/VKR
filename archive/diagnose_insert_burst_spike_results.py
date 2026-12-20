"""
diagnose_cost_tail_misrouting.py

Проверяет гипотезу, возникшую после точечной диагностики всплеска около
step_abs~166091: что rl_dqn систематически (а не в единственном эпизоде)
чаще, чем cost_threshold, направляет запросы из ХВОСТА распределения cost
(особенно qtype=analytic) в ROW вместо COL, и что именно эти редкие
промахи дают непропорционально большой вклад в средний reward/latency.

Прогоняет ПОЛНЫЙ эпизод (все n_queries шагов, без обрезки окном) для
rl_dqn и cost_threshold на одном и том же seed (один и тот же поток
запросов благодаря одинаковому seed в WorkloadGenerator), логируя по
каждому измеряемому шагу: qtype, cost, requested_action, reward, latency,
log_cost (как его видит state_vector).

Не модифицирует src/environment.py и src/dqn_agent.py.
"""
import numpy as np
import pandas as pd

from src.workload import WorkloadGenerator
from src.environment import ROW, COL
from src.offline_logs import build_oracle_log, build_bandit_log
from experiments.run_experiment import CFG, _make_env, build_reference_thresholds, make_routers

# --- ПРЕДПОЛОЖЕНИЕ, ТРЕБУЮЩЕЕ ПРОВЕРКИ ПЕРЕД ЗАПУСКОМ ---
# Схема сидов по прогонам здесь не копирует точно main() -- используется
# seed0 + run_id. Если в вашем main() сиды для run_id=1..4 генерируются
# иначе, замените SEEDS на реальный список/логику, иначе вывод будет
# обоснован только для run_id=0.
N_RUNS_TO_CHECK = 1  # поставьте 5 (или свой n_runs), чтобы охватить все прогоны
SEEDS = [CFG["seed0"] + i for i in range(N_RUNS_TO_CHECK)]

PROGRESS_EVERY = 40000


def run_full_episode_logged(router, seed, cfg, online_learn, label):
    """Прогнать ПОЛНЫЙ эпизод (весь warmup + вся измеряемая часть) и
    вернуть построчный DataFrame ТОЛЬКО по измеряемой части (i >= warmup),
    без ограничения каким-либо окном -- нужен весь диапазон перцентилей
    cost, а не только окрестность уже найденного случая."""
    env = _make_env(seed, cfg)
    reference_thresholds = build_reference_thresholds(seed, cfg)
    env.set_external_thresholds(reference_thresholds)
    warmup_queries = cfg["workload"].get("warmup_queries", 0)

    queries, phase_names = WorkloadGenerator(
        cfg["workload"]["n_queries"], seed=seed,
        drift_enabled=bool(cfg["workload"].get("drift_enabled", 1)),
        phases=cfg["workload"].get("phases"),
        cost_distributions=cfg["workload"].get("cost_distributions"),
    ).generate()
    total = len(queries)

    rows = []
    for i, q in enumerate(queries):
        if PROGRESS_EVERY and i % PROGRESS_EVERY == 0:
            print(f"  [{label} seed={seed}] шаг {i}/{total}")
        valid = env.valid_actions(q)
        state_before = env.state_vector(q)
        a = router.route(q, env, valid)
        lat, r, imb, info = env.step(q, a)
        if online_learn:
            next_q = queries[i + 1] if i + 1 < total else q
            if hasattr(router, "update"):
                router.update(q, env, a, r)
            if hasattr(router, "observe"):
                router.observe(a, r, lat, next_q, env)
        if i >= warmup_queries:
            rows.append(dict(
                seed=seed, step_abs=i, qtype=q.qtype, cost=float(q.cost),
                requested_action=int(a), reward=float(r), latency_ms=float(lat),
                log_cost_state=float(state_before[1]),  # поле log_cost из state_vector
            ))
    return pd.DataFrame(rows)


def main():
    all_frames = {"rl_dqn": [], "cost_threshold": []}

    for seed in SEEDS:
        offline_q, _ = WorkloadGenerator(
            CFG["offline"]["n_offline_queries"], seed=seed, drift_enabled=False
        ).generate()
        offline_transitions = (
            build_oracle_log(offline_q, seed=seed, env_kwargs=CFG["nodes"])
            if bool(CFG["dqn"].get("pretrain_enabled", True)) else []
        )
        bandit_log = build_bandit_log(
            offline_q, seed=seed, env_kwargs=CFG["nodes"], bandit_alpha=CFG["bandit"]["alpha"]
        )
        routers = make_routers(CFG, offline_transitions, bandit_log, seed)

        for label, online in [("rl_dqn", True), ("cost_threshold", False)]:
            print(f"\n=== {label}, seed={seed} ===")
            df = run_full_episode_logged(routers[label], seed, CFG, online, label)
            all_frames[label].append(df)

    rl = pd.concat(all_frames["rl_dqn"], ignore_index=True)
    ct = pd.concat(all_frames["cost_threshold"], ignore_index=True)

    rl.to_csv("results/diagnose_cost_tail_rl_dqn_full.csv", index=False)
    ct.to_csv("results/diagnose_cost_tail_cost_threshold_full.csv", index=False)
    print(f"\nПолные логи сохранены: {len(rl)} строк (rl_dqn), {len(ct)} строк (cost_threshold)")

    # --- Сопоставление по (seed, step_abs) -- один и тот же запрос ---
    merged = rl.merge(ct, on=["seed", "step_abs"], suffixes=("_rl", "_ct"))
    assert (merged.qtype_rl == merged.qtype_ct).all(), "расхождение потока запросов между методами!"
    assert np.allclose(merged.cost_rl, merged.cost_ct), "расхождение cost между методами!"
    merged = merged.rename(columns={"qtype_rl": "qtype", "cost_rl": "cost"})
    merged["agree"] = merged.requested_action_rl == merged.requested_action_ct

    print("\n" + "=" * 80)
    print("ОБЩАЯ СТАТИСТИКА ПО ВСЕМУ ЭПИЗОДУ (измеряемая часть, проверенные сиды)")
    print("=" * 80)
    print(f"Всего запросов: {len(merged)}")
    print(f"Доля совпадения действий rl_dqn vs cost_threshold: {merged.agree.mean():.3%}")

    # --- Для analytic-запросов: разбивка по перцентилям cost ---
    an = merged[merged.qtype == "analytic"].copy()
    an["cost_pct"] = an.cost.rank(pct=True)
    bins = [0, 0.5, 0.9, 0.99, 0.999, 1.0001]
    labels = ["0-50%", "50-90%", "90-99%", "99-99.9%", "top 0.1%"]
    an["bucket"] = pd.cut(an.cost_pct, bins=bins, labels=labels, include_lowest=True)

    print("\n--- analytic-запросы: доля выбора COL по перцентилю cost ---")
    summary = an.groupby("bucket", observed=True).agg(
        n=("cost", "size"),
        frac_col_rl=("requested_action_rl", "mean"),
        frac_col_ct=("requested_action_ct", "mean"),
        agree_rate=("agree", "mean"),
        mean_reward_rl=("reward_rl", "mean"),
        mean_reward_ct=("reward_ct", "mean"),
        min_reward_rl=("reward_rl", "min"),
        min_reward_ct=("reward_ct", "min"),
    )
    print(summary)

    # --- Вклад хвоста (top 0.1%) в суммарный reward ---
    print("\n--- Вклад top-0.1% analytic-запросов в суммарный reward (только analytic) ---")
    tail = an[an.bucket == "top 0.1%"]
    rest = an[an.bucket != "top 0.1%"]
    for name, frame in [("rl_dqn", "rl"), ("cost_threshold", "ct")]:
        col = f"reward_{frame}"
        total_mean = an[col].mean()
        rest_mean = rest[col].mean()
        tail_sum = tail[col].sum()
        n_total, n_tail = len(an), len(tail)
        print(f"{name}: mean(все)={total_mean:.4f}, mean(без top 0.1%, n={len(rest)})={rest_mean:.4f}, "
              f"вклад top-0.1% (n={n_tail}) в сумму: {tail_sum:.1f} "
              f"({100*abs(tail_sum)/abs(an[col].sum()):.1f}% от |суммы всех| "
              f"при доле запросов {100*n_tail/n_total:.3f}%)")

    # --- Случаи разногласия именно в хвосте: кто прав? ---
    disagree_tail = an[(an.bucket.isin(["99-99.9%", "top 0.1%"])) & (~an.agree)]
    print(f"\nРазногласий в хвосте (выше 99-го перцентиля): {len(disagree_tail)}")
    if len(disagree_tail):
        print(disagree_tail[["seed", "step_abs", "cost", "requested_action_rl",
                              "requested_action_ct", "reward_rl", "reward_ct",
                              "log_cost_state_rl"]]
              .sort_values("cost", ascending=False).head(20).to_string(index=False))
        rl_better = (disagree_tail.reward_rl > disagree_tail.reward_ct).mean()
        print(f"\nВ разногласиях хвоста rl_dqn даёт лучший reward в {rl_better:.1%} случаев "
              f"(т.е. в {1-rl_better:.1%} случаев прав cost_threshold, а rl_dqn ошибается)")

    # --- Проверка насыщения log_cost при экстремальных cost ---
    print("\n--- log_cost при самых больших cost (хвост analytic) -- проверка насыщения признака ---")
    tail_sorted = an.sort_values("cost", ascending=False).head(15)
    print(tail_sorted[["cost", "log_cost_state_rl"]].to_string(index=False))


if __name__ == "__main__":
    main()