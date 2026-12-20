# experiments/power_analysis.py
"""
Пилотная оценка требуемого числа прогонов (n_runs) для обнаружения эффекта RL против каждого бейзлайна.

Запуск из корня проекта: python -m experiments.power_analysis [--n-pilot 8] [--seed0 6000]

Что делает: прогоняет пилотные seed ТЕМ ЖЕ путём, что основной эксперимент (общий профиль порога награды,
офлайн-лог бандита для GBM, прогрев), считает парный размер эффекта d = mean(base - RL) / sd(base - RL)
и требуемое n для мощности 0.8, alpha 0.05, односторонний парный t-критерий (statsmodels TTestPower).
Результат пишется в results/power_analysis.csv. КОНФИГ НЕ ИЗМЕНЯЕТСЯ (раньше скрипт перезаписывал config.yaml
и стирал комментарии). Если d <= 0 (эффект не в пользу RL) или SD разностей равна 0, n не определено (NaN).
Ограничение: d, оценённое по 8 парам, очень неточно; результат - ориентир, а не обоснование n_runs.
Пилот стоит столько же, сколько n_pilot прогонов основного эксперимента.
"""
from __future__ import annotations

# параметры командной строки
import argparse
import logging                                                   # журнал
import os                                                        # пути

import numpy as np                                               # статистика
import pandas as pd                                              # таблицы
from statsmodels.stats.power import TTestPower                   # расчёт мощности

from experiments.run_experiment import (ONLINE_METHODS, CFG, _make_workload, build_reference_thresholds,
                                        make_routers, run_episode)
from src.metrics import compute_metrics                          # метрики эпизода
# лог бандита для GBM
from src.offline_logs import build_bandit_log

log = logging.getLogger(__name__)
BASELINES = ["round_robin", "hash", "cost_threshold",
             "gbm_static", "bandit_lints"]  # бейзлайны
RL = "rl_dqn"                                                    # метод RL
# метрики пилота
METRICS = ["mean_latency_ms", "catastrophic_rate_abs"]
# целевая мощность и уровень значимости
POWER, ALPHA = 0.8, 0.05


def pilot_runs(cfg, seeds):
    """Пилотные прогоны: строки (seed, метод, метрики)."""
    rows = []
    warm = cfg["workload"].get("warmup_queries", 0)
    for seed in seeds:
        # общий профиль порога награды
        ref = build_reference_thresholds(seed, cfg)
        offline_q, _ = _make_workload(
            cfg["offline"]["n_offline_queries"], seed, cfg, drift_enabled=False)
        bandit_log = build_bandit_log(
            offline_q, seed=seed, env_kwargs=cfg["nodes"], bandit_alpha=cfg["bandit"]["alpha"])
        routers = make_routers(cfg, [], bandit_log, seed, BASELINES + [RL])
        for name, router in routers.items():
            lat = run_episode(router, seed, cfg, online_learn=name in ONLINE_METHODS, external_thresholds=ref,
                              warmup_queries=warm, progress_every=0)[0]
            m = compute_metrics(lat, cfg["sla_ms"])
            rows.append({"seed": seed, "method": name,
                        **{k: m[k] for k in METRICS}})
        log.info("пилотный seed %d готов", seed)
    return pd.DataFrame(rows)


def effect_and_n(a, b):
    """Парный d для разностей (бейзлайн - RL) и требуемое n; NaN, если не определено."""
    diff = b - a                                                 # положительная разность = RL лучше
    sd = diff.std(ddof=1)
    # нулевой разброс разностей
    if sd == 0 or not np.isfinite(sd):
        return float("nan"), float("nan")
    d = float(diff.mean() / sd)
    if d <= 0:                                                   # эффект не в пользу RL
        return d, float("nan")
    n = TTestPower().solve_power(effect_size=d, alpha=ALPHA,
                                 power=POWER, alternative="larger")
    return d, float(np.ceil(n))


def main():
    """Единая точка входа."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-pilot", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=6000,
                    help="не должен пересекаться с оценочными и tuning-сидами")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    seeds = list(range(args.seed0, args.seed0 + args.n_pilot))
    # пилот не должен использовать оценочные сиды
    if set(seeds) & set(range(2000, 2030)):
        raise ValueError("Пилотные seed пересекаются с оценочными 2000-2029")
    runs = pilot_runs(CFG, seeds)
    rows = []
    for metric in METRICS:
        piv = runs.pivot(index="seed", columns="method", values=metric)
        for base in BASELINES:
            d, n = effect_and_n(piv[RL].to_numpy(), piv[base].to_numpy())
            rows.append({"metric": metric, "baseline": base,
                        "n_pilot": len(piv), "paired_d": d, "required_n": n})
    out = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    runs.to_csv(os.path.join(
        args.out_dir, "power_pilot_runs.csv"), index=False)
    out.to_csv(os.path.join(args.out_dir, "power_analysis.csv"), index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(out.to_string(index=False))
    print("NaN в required_n: эффект не в пользу RL или не определён. Значения d по 8 парам очень неточны.")


if __name__ == "__main__":
    main()
