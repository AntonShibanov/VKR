"""
diagnose_insert_burst_spike.py
Точечная диагностика всплеска задержки/просадки reward у RL (DQN) в районе
абсолютного номера запроса ~168000 (= warmup_queries + ~118000 в измеряемой
части эпизода), который виден на графике trace_latency_rl_dqn.npy /
trace_reward_rl_dqn.npy для run_id=0 (seed=CFG["seed0"]) — единственного
прогона, для которого сохраняются трассы.

НЕ модифицирует src/environment.py и src/dqn_agent.py — использует только их
публичные интерфейсы (state_vector(), step()->info, поля Query). Переиспользует
_make_env/build_reference_thresholds/make_routers из run_experiment.py, чтобы
гарантированно воспроизвести ТЕ ЖЕ гиперпараметры/протокол, что и в основном
эксперименте (а не дублировать и случайно рассинхронизировать логику).

Гипотеза, которую проверяет скрипт: DQN-агент в окне insert_burst начинает
колебаться между ROW и COL (приводя к частым failover-переключениям и/или
admission-reroute), тогда как cost_threshold (детерминированный, без
обучения) ведёт себя стабильно в том же самом потоке запросов.

Важно: обе симуляции (rl_dqn и cost_threshold) прогоняются ПОЛНОСТЬЮ, от
шага 0 до последнего (включая весь warmup) — сокращать прогон нельзя, иначе
нарушится путь обучения DQN и путь эволюции очередей/кэша/лага репликации.
Логирование (запись в CSV и в консоль) ограничено только узким окном вокруг
интересующего места — чтобы не плодить тяжёлые построчные файлы на весь
эпизод, как это было раньше.
"""
import numpy as np
import pandas as pd

from src.workload import WorkloadGenerator
from src.environment import ROW, COL
from src.offline_logs import build_oracle_log, build_bandit_log
from experiments.run_experiment import CFG, _make_env, build_reference_thresholds, make_routers

# --- Параметры окна диагностики ---
# Абсолютный номер запроса, вокруг которого центрируем лог (168000 =
# warmup_queries(50000) + ~118000 измеряемого индекса с графика).
WINDOW_CENTER_ABS = 100000
WINDOW_HALF_WIDTH = 50000           # логируем [center-half, center+half]
PROGRESS_EVERY = 25000             # как часто печатать индикатор прогресса


def _parse_state(x):
    """Разобрать 11-мерный вектор state_vector() в именованный словарь —
    строго по порядку полей, задокументированному в environment.py::state_vector()."""
    return dict(
        qtype_code=float(x[0]), log_cost=float(x[1]), strict=float(x[2]),
        row_min_queue=float(x[3]), row_healthy_frac=float(x[4]),
        col_min_queue=float(x[5]), col_healthy_frac=float(x[6]),
        col_cache_warmth=float(x[7]), col_repl_lag=float(x[8]),
        row_avg_health=float(x[9]), col_avg_health=float(x[10]),
    )


def _used_action_from_node_id(node_id):
    """Определить, какой кластер РЕАЛЬНО обслужил запрос, по node_id из info.
    Возвращает ROW/COL, либо None для timeout/admission_rejected (тогда
    запрос не был обслужен ни одним движком вообще)."""
    if node_id.startswith("row"):
        return ROW
    if node_id.startswith("col"):
        return COL
    return None  # "timeout" или "admission_rejected"


def run_instrumented_episode(router, seed, cfg, online_learn, label):
    """Прогнать ОДИН полный эпизод (весь warmup + вся измеряемая часть, как
    в run_experiment.run_episode) для одной стратегии, собирая построчный
    лог ТОЛЬКО в узком окне вокруг WINDOW_CENTER_ABS. Возвращает:
      - rows: список словарей-строк лога ТОЛЬКО для окна;
      - full_reward: вектор reward по ВСЕМ шагам измеряемой части (для
        сравнения "средний reward в окне" vs "средний reward по всему
        эпизоду" без доп. прогонов);
      - warmup_queries: сколько шагов было burn-in (для справки в выводе)."""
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

    win_lo = max(0, WINDOW_CENTER_ABS - WINDOW_HALF_WIDTH)
    win_hi = min(len(queries), WINDOW_CENTER_ABS + WINDOW_HALF_WIDTH)

    rows = []
    full_reward = []  # reward только по измеряемой части (i >= warmup_queries)
    total = len(queries)

    for i, q in enumerate(queries):
        if PROGRESS_EVERY and i % PROGRESS_EVERY == 0:
            tag = "warmup" if i < warmup_queries else "measured"
            print(f"  [{label}] шаг {i}/{total} ({tag})")

        valid = env.valid_actions(q)
        # состояние, которое ВИДИТ политика ПЕРЕД принятием решения на этом шаге
        state_before = _parse_state(env.state_vector(q))
        a = router.route(q, env, valid)
        current_eps = getattr(router, "last_eps", np.nan)

        lat, r, imb, info = env.step(q, a)

        if i >= warmup_queries:
            full_reward.append(r)

        if online_learn:
            next_q = queries[i + 1] if i + 1 < total else q
            if hasattr(router, "update"):
                router.update(q, env, a, r)
            if hasattr(router, "observe"):
                router.observe(a, r, lat, next_q, env)

        if win_lo <= i < win_hi:
            used_action = _used_action_from_node_id(info["node_id"])
            rows.append(dict(
                method=label, step_abs=i,
                step_measured=(i - warmup_queries) if i >= warmup_queries else None,
                phase=phase_names[i], qtype=q.qtype, cost=float(q.cost),
                strict_consistency=bool(q.strict_consistency),
                requested_action=int(a),
                used_action=(int(used_action) if used_action is not None else -1),
                is_failover=bool(used_action is not None and used_action != a),
                admission_rejected=bool(info.get("admission_rejected", False)),
                node_id=info["node_id"],
                row_min_queue_before=state_before["row_min_queue"],
                col_min_queue_before=state_before["col_min_queue"],
                row_avg_health_before=state_before["row_avg_health"],
                col_avg_health_before=state_before["col_avg_health"],
                row_healthy_frac_before=state_before["row_healthy_frac"],
                col_healthy_frac_before=state_before["col_healthy_frac"],
                latency_ms=float(lat), reward=float(r), epsilon=float(current_eps)
                if current_eps == current_eps else None,  # NaN -> None для читаемости
            ))

    return rows, np.array(full_reward), warmup_queries


def main():
    RUN_ID_TO_DIAGNOSE = 4
    seed = CFG["seed0"] + RUN_ID_TO_DIAGNOSE


    # --- Строим офлайн-логи и роутеры ТОЧНО так же, как run_experiment.main() ---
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

    targets = {
        "rl_dqn": (routers["rl_dqn"], True),
        "cost_threshold": (routers["cost_threshold"], False),
    }

    all_rows = []
    full_reward_by_method = {}
    warmup_queries = None

    for label, (router, online) in targets.items():
        print(f"\n=== Прогон {label} (seed={seed}) ===")
        rows, full_reward, warmup_queries = run_instrumented_episode(
            router, seed, CFG, online_learn=online, label=label)
        all_rows.extend(rows)
        full_reward_by_method[label] = full_reward

    df = pd.DataFrame(all_rows)
    out_path = "results/diagnose_insert_burst_window.csv"
    df.to_csv(out_path, index=False)
    print(f"\nПострочный лог окна сохранён в {out_path} "
          f"({len(df)} строк — только окно, НЕ весь эпизод)")

    # --- Агрегированная сводка прямо в консоль (без необходимости открывать CSV) ---
    print("\n" + "=" * 80)
    print(f"СВОДКА ПО ОКНУ [abs {WINDOW_CENTER_ABS - WINDOW_HALF_WIDTH}; "
          f"{WINDOW_CENTER_ABS + WINDOW_HALF_WIDTH}] "
          f"(warmup_queries={warmup_queries}, т.е. измеряемый индекс "
          f"[{WINDOW_CENTER_ABS - WINDOW_HALF_WIDTH - warmup_queries}; "
          f"{WINDOW_CENTER_ABS + WINDOW_HALF_WIDTH - warmup_queries}])")
    print("=" * 80)

    for label in targets:
        sub = df[df.method == label]
        n = len(sub)
        if n == 0:
            continue
        n_failover = int(sub.is_failover.sum())
        n_rejected = int(sub.admission_rejected.sum())
        mean_reward_window = sub.reward.mean()
        mean_lat_window = sub.latency_ms.mean()

        # средний reward по ВСЕЙ измеряемой части эпизода (для сравнения с окном)
        fr = full_reward_by_method[label]
        mean_reward_full = fr.mean() if len(fr) else float("nan")

        print(f"\n--- {label} ---")
        print(f"  Запросов в окне: {n}")
        print(f"  Failover-переключений (used_action != requested_action): "
              f"{n_failover} ({100 * n_failover / n:.2f}%)")
        print(f"  Отклонено admission control: {n_rejected} ({100 * n_rejected / n:.2f}%)")
        print(f"  Средняя latency в окне: {mean_lat_window:.2f} мс")
        print(f"  Средний reward в окне: {mean_reward_window:.4f}")
        print(f"  Средний reward по ВСЕЙ измеряемой части эпизода: {mean_reward_full:.4f}")
        print(f"  Разница (окно - весь эпизод): {mean_reward_window - mean_reward_full:+.4f}")

        # Доля решений в COL до/после момента пикового провала reward внутри окна
        worst_idx = sub.reward.idxmin()
        worst_row = sub.loc[worst_idx]
        print(f"  Худший reward в окне: {worst_row.reward:.3f} на step_abs={worst_row.step_abs} "
              f"(qtype={worst_row.qtype}, cost={worst_row.cost:.1f}, "
              f"requested={worst_row.requested_action}, used={worst_row.used_action}, "
              f"row_health={worst_row.row_avg_health_before:.2f}, "
              f"col_health={worst_row.col_avg_health_before:.2f}, "
              f"row_queue={worst_row.row_min_queue_before:.2f}, "
              f"col_queue={worst_row.col_min_queue_before:.2f})")

        # Для rl_dqn: частота переключений между requested ROW/COL подряд
        # (признак "дребезга" решения даже без failover)
        if label == "rl_dqn":
            switches = (sub.requested_action.diff().fillna(0) != 0).sum()
            print(f"  Число смен requested_action между соседними шагами окна: "
                  f"{switches} из {n - 1} переходов ({100 * switches / max(n - 1, 1):.1f}%)")


if __name__ == "__main__":
    main()