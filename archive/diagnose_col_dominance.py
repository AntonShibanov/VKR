"""
diagnose_col_dominance.py
Диагностика: почему LinTS-бандит после интенсификации сценария
(нелинейная очередь + стохастическая деградация) направляет в COL ~90%
трафика. Проверяет две гипотезы:
  (1) "Почти всегда COL" — это нетривиальная, но рациональная реакция
      бандита на реальную асимметрию риска между кластерами;
  (2) "Почти всегда COL" — вырожденная политика, совпадающая с тривиальным
      правилом AllColRouter и не различающая типы запросов по существу.
Не модифицирует bandit.py/environment.py — использует только существующие
публичные интерфейсы (route/step) без изменения логики среды.
"""
import numpy as np
import pandas as pd
import yaml

from src.workload import WorkloadGenerator
from src.environment import HybridDBEnv, ROW, COL
from src.bandit import LinTSRouter
from src.baselines import CostThresholdRouter, AllColRouter
from src.dqn_agent import DQNRouter

CFG = yaml.safe_load(open("configs/config.yaml", encoding="utf-8"))


def _make_env(seed, cfg):
    """Копия логики _make_env из run_experiment.py (без импорта приватной
    функции, чтобы не тянуть лишние зависимости)."""
    env = HybridDBEnv(seed=seed, reward_weights=cfg.get("reward"), **cfg["nodes"])
    d = cfg["degradation"]
    if d["enabled"]:
        events = [d] + list(d.get("extra", []))
        for ev in events:
            engine = ROW if ev["engine"] == "row" else COL
            env.schedule_degradation(engine, ev["node_idx"], ev["start_query"], ev["end_query"],
                                      health_factor=ev.get("health_factor", 1.0),
                                      is_down=ev.get("is_down", False),
                                      ramp_queries=ev.get("ramp_queries", 0))
    return env


def run_with_breakdown(router, seed, cfg, online_learn):
    """Прогнать один эпизод и вернуть DataFrame с разбивкой решений по
    (qtype, action, row_degraded_now, col_degraded_now, latency)."""
    env = _make_env(seed, cfg)
    queries, _ = WorkloadGenerator(
        cfg["workload"]["n_queries"], seed=seed,
        drift_enabled=bool(cfg["workload"].get("drift_enabled", 1)),
        phases=cfg["workload"].get("phases"),
        cost_distributions=cfg["workload"].get("cost_distributions"),
    ).generate()

    rows = []
    for i, q in enumerate(queries):
        valid = env.valid_actions(q)
        a = router.route(q, env, valid)
        # health_factor кластеров ДО step() — то состояние, которое "видела" политика
        row_health_before = float(np.mean([n.health_factor for n in env.row_nodes if not n.is_down])) \
            if any(not n.is_down for n in env.row_nodes) else 1.0
        col_health_before = float(np.mean([n.health_factor for n in env.col_nodes if not n.is_down])) \
            if any(not n.is_down for n in env.col_nodes) else 1.0
        lat, r, imb, info = env.step(q, a)
        if online_learn:
            if hasattr(router, "update"):
                next_q = queries[i + 1] if i + 1 < len(queries) else q
                router.update(q, env, a, r)
            if hasattr(router, "observe"):
                next_q = queries[i + 1] if i + 1 < len(queries) else q
                router.observe(a, r, lat, next_q, env)
        rows.append(dict(
            step=i, qtype=q.qtype, cost=q.cost, strict=q.strict_consistency,
            requested_action=a, used_action=ROW if info["node_id"].startswith("row") else
            (COL if info["node_id"].startswith("col") else -1),
            row_health_before=row_health_before, col_health_before=col_health_before,
            latency=lat, reward=r,
        ))
    return pd.DataFrame(rows)


def main():
    seed = CFG["seed0"]
    methods = {
        "cost_threshold": (CostThresholdRouter(), False),
        "all_col": (AllColRouter(), False),
        "bandit_lints": (LinTSRouter(dim=11, alpha=CFG["bandit"]["alpha"], seed=seed), True),
    }
    for name, (router, online) in methods.items():
        df = run_with_breakdown(router, seed, CFG, online_learn=online)

        print(f"\n=== {name} ===")
        # Разбивка доли COL по типу запроса (ключевой вопрос: различает ли
        # политика insert/analytic, или COL-доминирование одинаково для всех типов)
        breakdown = df.groupby("qtype")["used_action"].apply(
            lambda s: (s == COL).mean())
        print("Доля COL по типу запроса:")
        print(breakdown.to_string())

        # Для bandit_lints дополнительно: доля COL отдельно в ситуациях,
        # когда ROW-кластер в момент решения был деградирован сильнее COL,
        # и когда наоборот — показывает, РЕАГИРУЕТ ли политика на состояние
        # вообще, или COL-доля одинакова независимо от него
        if name == "bandit_lints":
            df["row_worse"] = df.row_health_before > df.col_health_before + 0.05
            df["col_worse"] = df.col_health_before > df.row_health_before + 0.05
            df["neutral"] = ~df.row_worse & ~df.col_worse
            for cond, label in [("row_worse", "ROW хуже COL"),
                                 ("col_worse", "COL хуже ROW"),
                                 ("neutral", "состояния близки")]:
                sub = df[df[cond]]
                if len(sub) > 0:
                    col_share = (sub.used_action == COL).mean()
                    print(f"  Доля COL при '{label}' (n={len(sub)}): {col_share:.3f}")

        # Сохраняем для дальнейшего сравнения AllColRouter vs bandit_lints
        df.to_csv(f"results/diagnose_{name}_breakdown.csv", index=False)


if __name__ == "__main__":
    main()