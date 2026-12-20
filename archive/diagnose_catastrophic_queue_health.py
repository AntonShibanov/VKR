"""
diagnose_catastrophic_queue_health.py

Проверяет гипотезу: rl_dqn даёт более высокий catastrophic_rate (доля
запросов с latency > 10x медианы ТОГО ЖЕ метода, В ТОМ ЖЕ прогоне --
то же определение, что в src/metrics.py::compute_metrics), чем
bandit_lints, НЕ из-за ошибок в оценке cost (это уже расследовано и
устранено tail shield'ом в diagnose_cost_tail_misrouting.py), а из-за
того, что RL иногда выбирает ROW именно в моменты, когда ROW-кластер уже
деградировал/перегружен (высокий health_factor = хуже, большая очередь),
в отличие от почти всегда-COL бандита, который такие моменты обходит
просто по своей структурно иной (COL-heavy) стратегии.

Прогоняет ПОЛНЫЙ эпизод (все n_queries шагов) для rl_dqn, cost_threshold
И bandit_lints НА ОДНОМ И ТОМ ЖЕ seed (общий поток запросов благодаря
одинаковому seed в WorkloadGenerator), сопоставляя их решения и
результаты по каждому (seed, step_abs). Состояние кластеров читается
НАПРЯМУЮ из env.state_vector(query) ДО вызова router.route() -- то есть
именно то состояние, которое "видела" политика при принятии решения
(см. environment.py::state_vector(), индексы 3,4,5,6,9,10).

Не модифицирует src/environment.py и src/dqn_agent.py.
"""
import numpy as np
import pandas as pd

from src.workload import WorkloadGenerator
from src.environment import ROW, COL
from src.offline_logs import build_oracle_log, build_bandit_log
from experiments.run_experiment import CFG, _make_env, build_reference_thresholds, make_routers
from src.metrics import CATASTROPHIC_ABS_THRESHOLD_MS  # единый порог для проверки гипотезы об артефакте порога

# --- ПРЕДПОЛОЖЕНИЕ, ТРЕБУЮЩЕЕ ПРОВЕРКИ ПЕРЕД ЗАПУСКОМ (схема сидов) ---
# seed = seed0 + run_id, как и в diagnose_cost_tail_misrouting.py. Если
# реальная схема в main() иная -- поправьте SEEDS.
N_RUNS_TO_CHECK = 5  # все 5 прогонов -- вопрос именно о СИСТЕМНОЙ, а не
                      # единичной (как было с cost-хвостом) проблеме
SEEDS = [CFG["seed0"] + i for i in range(N_RUNS_TO_CHECK)]

METHODS_ONLINE = {"rl_dqn": True, "cost_threshold": False, "bandit_lints": True}
PROGRESS_EVERY = 40000

# Индексы нужных полей внутри state_vector() -- см. пояснение выше.
IDX_ROW_QUEUE, IDX_ROW_HEALTHY_FRAC = 3, 4
IDX_COL_QUEUE, IDX_COL_HEALTHY_FRAC = 5, 6
IDX_ROW_AVG_HEALTH_FACTOR, IDX_COL_AVG_HEALTH_FACTOR = 9, 10


def run_full_episode_logged(router, seed, cfg, online_learn, label):
    """Прогнать ПОЛНЫЙ эпизод (warmup + измеряемая часть) и вернуть
    построчный DataFrame ТОЛЬКО по измеряемой части (i >= warmup), с
    состоянием кластеров ДО решения (то, что видела политика)."""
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
        # состояние кластеров ДО решения -- ровно то, что видит router.route()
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
                seed=seed, step_abs=i, phase=phase_names[i], qtype=q.qtype,
                cost=float(q.cost), requested_action=int(a), reward=float(r),
                latency_ms=float(lat),
                row_queue=float(state_before[IDX_ROW_QUEUE]),
                row_healthy_frac=float(state_before[IDX_ROW_HEALTHY_FRAC]),
                row_avg_health_factor=float(state_before[IDX_ROW_AVG_HEALTH_FACTOR]),
                col_queue=float(state_before[IDX_COL_QUEUE]),
                col_healthy_frac=float(state_before[IDX_COL_HEALTHY_FRAC]),
                col_avg_health_factor=float(state_before[IDX_COL_AVG_HEALTH_FACTOR]),
            ))
    return pd.DataFrame(rows)


def main():
    all_frames = {m: [] for m in METHODS_ONLINE}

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

        for label, online in METHODS_ONLINE.items():
            print(f"\n=== {label}, seed={seed} ===")
            df = run_full_episode_logged(routers[label], seed, CFG, online, label)
            all_frames[label].append(df)

    frames = {m: pd.concat(all_frames[m], ignore_index=True) for m in METHODS_ONLINE}
    for m, df in frames.items():
        df.to_csv(f"results/diagnose_catastrophic_{m}_full.csv", index=False)
        print(f"Сохранено: results/diagnose_catastrophic_{m}_full.csv ({len(df)} строк)")

        # --- Флаг catastrophic ПО ТОМУ ЖЕ ОПРЕДЕЛЕНИЮ, что в src/metrics.py:
    # latency > 10 * median(latency ТОГО ЖЕ метода, В ТОМ ЖЕ прогоне/seed) ---
    # --- НОВОЕ: параллельно считаем is_catastrophic_abs -- ЕДИНЫЙ для всех
    # методов порог (CATASTROPHIC_ABS_THRESHOLD_MS из src/metrics.py) --
    # чтобы напрямую проверить гипотезу: разрыв rl_dqn/bandit_lints по
    # относительному catastrophic_rate объясняется разной ТИПИЧНОЙ (median)
    # latency методов (самоотносительный порог "плавает" вместе с ней), а
    # не разным качеством обработки экстремальных запросов.
    print("\n" + "=" * 80)
    print("АБСОЛЮТНЫЕ МЕДИАНЫ И ЭФФЕКТИВНЫЕ ПОРОГИ 'КАТАСТРОФЫ' ПО МЕТОДАМ")
    print("=" * 80)
    for m, df in frames.items():
        df["is_catastrophic"] = False
        # --- НОВОЕ: абсолютный флаг, порог один и тот же для всех методов ---
        df["is_catastrophic_abs"] = df["latency_ms"] > CATASTROPHIC_ABS_THRESHOLD_MS
        medians_by_seed = []
        for seed, idx in df.groupby("seed").groups.items():
            med = df.loc[idx, "latency_ms"].median()
            medians_by_seed.append(med)
            df.loc[idx, "is_catastrophic"] = df.loc[idx, "latency_ms"] > 10 * med
        medians_by_seed = np.array(medians_by_seed)
        # --- НОВОЕ: сводка в одну строку на метод -- типичная (median)
        # latency, её "плавающий" эффективный порог 10x, относительная
        # (самоотносительная) и абсолютная (единая) catastrophic_rate рядом,
        # для прямого визуального сравнения ---
        print(f"  {m:16s}: median={medians_by_seed.mean():7.2f} мс "
              f"(эфф. порог 10x-median={10*medians_by_seed.mean():8.2f} мс) | "
              f"catastrophic_rate(относ.)={df.is_catastrophic.mean():.4%}  "
              f"catastrophic_rate_abs(порог={CATASTROPHIC_ABS_THRESHOLD_MS:.0f}мс)="
              f"{df.is_catastrophic_abs.mean():.4%}  "
              f"(n_catastrophic_отн.={df.is_catastrophic.sum()}, "
              f"n_catastrophic_абс.={df.is_catastrophic_abs.sum()} из {len(df)})")

    # --- Сопоставление по (seed, step_abs) для трёх методов сразу ---
    merged = frames["rl_dqn"].merge(
        frames["cost_threshold"], on=["seed", "step_abs"], suffixes=("_rl", "_ct")
    ).merge(
        frames["bandit_lints"].add_suffix("_bl").rename(
            columns={"seed_bl": "seed", "step_abs_bl": "step_abs"}),
        on=["seed", "step_abs"]
    )
    assert (merged.qtype_rl == merged.qtype_ct).all(), "расхождение потока запросов rl/ct!"
    assert (merged.qtype_rl == merged.qtype_bl).all(), "расхождение потока запросов rl/bl!"
    assert np.allclose(merged.cost_rl, merged.cost_ct), "расхождение cost rl/ct!"
    merged = merged.rename(columns={"qtype_rl": "qtype", "cost_rl": "cost", "phase_rl": "phase"})

    cat_rl = merged[merged.is_catastrophic_rl]
    print(f"\nCatastrophic-событий у rl_dqn (во всех {N_RUNS_TO_CHECK} прогонах): {len(cat_rl)}")

    # --- Разбивка catastrophic-событий RL по фазе нагрузки ---
    print("\n--- Распределение catastrophic-событий rl_dqn по фазе нагрузки ---")
    phase_frac_cat = cat_rl.phase.value_counts(normalize=True)
    phase_frac_overall = merged.phase.value_counts(normalize=True)
    phase_table = pd.DataFrame({
        "n_catastrophic": cat_rl.phase.value_counts(),
        "доля_в_catastrophic": phase_frac_cat,
        "доля_в_общем_трафике": phase_frac_overall,
    })
    phase_table["over_representation"] = (
        phase_table["доля_в_catastrophic"] / phase_table["доля_в_общем_трафике"])
    print(phase_table)

    # --- Разбивка по qtype ---
    print("\n--- Распределение catastrophic-событий rl_dqn по qtype ---")
    print(cat_rl.qtype.value_counts(normalize=True))
    print("\n(для сравнения, доля qtype в общем трафике):")
    print(merged.qtype.value_counts(normalize=True))

    # --- Что выбрал RL в catastrophic-моменты ---
    print("\n--- Выбранное действие (requested_action_rl) в catastrophic-моменты rl_dqn ---")
    print(cat_rl.requested_action_rl.value_counts(normalize=True))

    # --- Ключевая проверка: состояние кластеров ПЕРЕД catastrophic-шагом RL,
    # отдельно для тех случаев, когда RL выбрал ROW ---
    cat_rl_row = cat_rl[cat_rl.requested_action_rl == ROW]
    print(f"\n--- Состояние кластеров ПЕРЕД catastrophic-шагом rl_dqn, когда он выбрал ROW "
          f"(n={len(cat_rl_row)}) ---")
    cols_state = ["row_queue_rl", "row_healthy_frac_rl", "row_avg_health_factor_rl",
                  "col_queue_rl", "col_healthy_frac_rl", "col_avg_health_factor_rl"]
    print(cat_rl_row[cols_state].describe())

    print("\n--- Для сравнения: то же состояние по ВСЕМ решениям rl_dqn в пользу ROW "
          "(не только catastrophic) ---")
    print(merged[merged.requested_action_rl == ROW][cols_state].describe())

    # --- Что в ЭТИ ЖЕ моменты (когда RL катастрофичен и выбрал ROW) выбрали
    # cost_threshold и bandit_lints, и были ли они тоже катастрофичны ---
    print("\n--- Что выбрали cost_threshold и bandit_lints В ТЕ ЖЕ САМЫЕ моменты, "
          "когда rl_dqn катастрофичен и выбрал ROW ---")
    print("cost_threshold action:")
    print(cat_rl_row.requested_action_ct.value_counts(normalize=True))
    print("bandit_lints action:")
    print(cat_rl_row.requested_action_bl.value_counts(normalize=True))
    print(f"\nДоля также катастрофичных у cost_threshold: {cat_rl_row.is_catastrophic_ct.mean():.2%}")
    print(f"Доля также катастрофичных у bandit_lints:    {cat_rl_row.is_catastrophic_bl.mean():.2%}")
    print("(низкие значения здесь = проблема именно в РЕШЕНИИ rl_dqn, а не в самой нагрузке)")

    # --- Обратная проверка: единичные catastrophic-случаи bandit_lints ---
    cat_bl = merged[merged.is_catastrophic_bl]
    print(f"\nCatastrophic-событий у bandit_lints: {len(cat_bl)}")
    if len(cat_bl):
        print("Выбранное действие bandit_lints в его catastrophic-моменты:")
        print(cat_bl.requested_action_bl.value_counts(normalize=True))
        print("Что в ЭТИ ЖЕ моменты выбрал rl_dqn:")
        print(cat_bl.requested_action_rl.value_counts(normalize=True))
        print(f"Доля также катастрофичных у rl_dqn в эти моменты: {cat_bl.is_catastrophic_rl.mean():.2%}")

    # --- Попытка найти естественный порог для health/queue-щита: квантили
    # row_avg_health_factor и row_queue ИМЕННО в момент catastrophic+ROW-решений
    # RL, в сравнении с квантилями по ВСЕМ ROW-решениям ---
    print("\n--- Квантили row_avg_health_factor / row_queue: catastrophic+ROW vs все ROW-решения rl_dqn ---")
    all_row = merged[merged.requested_action_rl == ROW]
    for col in ["row_avg_health_factor_rl", "row_queue_rl"]:
        q_cat = cat_rl_row[col].quantile([0.1, 0.5, 0.9])
        q_all = all_row[col].quantile([0.1, 0.5, 0.9])
        print(f"{col}: catastrophic+ROW quantiles(0.1/0.5/0.9) = {q_cat.values}, "
              f"все ROW-решения quantiles = {q_all.values}")

    # --- Топ-20 худших catastrophic-событий rl_dqn для ручного разбора ---
    print("\n--- Топ-20 худших catastrophic-событий rl_dqn ---")
    cols = ["seed", "step_abs", "phase", "qtype", "cost", "latency_ms_rl",
            "requested_action_rl", "requested_action_ct", "requested_action_bl",
            "row_queue_rl", "row_avg_health_factor_rl",
            "col_queue_rl", "col_avg_health_factor_rl"]
    print(cat_rl.sort_values("latency_ms_rl", ascending=False)[cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()