# experiments/tune_cost_threshold.py
"""
Подбор порога CostThresholdRouter на отдельных tuning-сидах (не пересекаются с 2000-2029).

Запуск из корня проекта:
    python -m experiments.tune_cost_threshold --tag final
    python -m experiments.tune_cost_threshold --thresholds 0 1 2 5 20 --seeds 100 101 --workers 4
    python -m experiments.tune_cost_threshold --tag mult1 --set nodes.load_multiplier=1.0

Что делает: для каждого порога из сетки прогоняет ТОЛЬКО cost-threshold (без обучения, без RL)
на каждом tuning-сиде; все пороги на одном сиде видят один и тот же поток запросов (парное сравнение).
Порог 0 эквивалентен политике "всё нестрогое на COL" (all_col).
Критерий выбора: минимум средней задержки (mean_latency_ms) по сидам - та же метрика, что в гипотезе.
Награда (reward) на маршрутизацию cost-threshold не влияет, поэтому профиль порога reward не нужен.
--set путь=значение временно переопределяет параметр конфига (например nodes.load_multiplier=1.0);
переопределения передаются в рабочие процессы. --tag добавляется к именам файлов результатов.
Если лучший порог оказывается на краю сетки, сетку нужно расширить.
Результат: results/tune_threshold[_tag]_runs.csv (по сидам) и ..._summary.csv (по порогам).
"""
from __future__ import annotations

import argparse                                                  # разбор аргументов командной строки
import copy                                                      # глубокая копия конфига
import logging                                                   # журнал вместо print
import os                                                        # создание папки результатов, число ядер
from concurrent.futures import ProcessPoolExecutor               # параллельный запуск эпизодов

import numpy as np                                               # бутстрэп и статистика
import pandas as pd                                              # таблицы результатов
import yaml                                                      # разбор значений --set

from experiments.run_experiment import CFG, run_episode          # конфиг и функция прогона эпизода
from src.baselines import CostThresholdRouter                    # маршрутизатор по порогу стоимости
from src.metrics import compute_metrics                          # расчёт метрик по задержкам

log = logging.getLogger(__name__)

DEFAULT_THRESHOLDS = [0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0, 40.0, 60.0, 80.0, 120.0]  # сетка
DEFAULT_SEEDS = list(range(100, 110))                            # tuning-сиды
N_BOOT = 10_000                                                  # число бутстрэп-повторов
BOOT_SEED = 20_260_201                                           # seed бутстрэпа


def apply_overrides(cfg, overrides):
    """Записать значения по путям вида 'nodes.load_multiplier' (список строк 'путь=значение')."""
    for item in overrides:
        path, sep, raw = item.partition("=")                     # делим 'путь=значение'
        if not sep:
            raise ValueError(f"Ожидается путь=значение, получено: {item!r}")
        keys = path.split(".")
        node = cfg
        for k in keys[:-1]:                                      # спускаемся по вложенным словарям
            node = node.setdefault(k, {})
        node[keys[-1]] = yaml.safe_load(raw)                     # значение разбирается как YAML (число, bool, ...)
    return cfg


def _run_one(job):
    """Один эпизод: (порог, seed, n_queries, warmup, overrides) -> метрики измеряемой части."""
    threshold, seed, n_queries, warmup, overrides = job          # распаковываем задание
    cfg = apply_overrides(copy.deepcopy(CFG), overrides)         # не меняем глобальный конфиг; переопределения в процессе
    cfg["workload"]["n_queries"] = n_queries                     # длина эпизода
    router = CostThresholdRouter(threshold=threshold)            # маршрутизатор с проверяемым порогом
    latencies = run_episode(router, seed, cfg, online_learn=False, external_thresholds=None,
                            warmup_queries=warmup, progress_every=0)[0]  # первый элемент - задержки
    m = compute_metrics(latencies, cfg["sla_ms"])                # метрики эпизода
    return {"threshold": threshold, "seed": seed,
            "mean_latency_ms": m["mean_latency_ms"], "p95_latency_ms": m["p95_latency_ms"],
            "catastrophic_rate_abs": m["catastrophic_rate_abs"]}


def summarize(runs):
    """Сводка по порогам: среднее, SD и добавка к лучшему порогу (бутстрэп по сидам)."""
    wide = runs.pivot(index="seed", columns="threshold", values="mean_latency_ms")  # seed x порог
    if wide.isna().any().any():                                  # защита от неполных данных
        raise ValueError("Есть пропуски: не все пары (порог, seed) отработали")
    best = wide.mean().idxmin()                                  # порог с минимальной средней задержкой
    rng = np.random.default_rng(BOOT_SEED)                       # фиксированный генератор бутстрэпа
    idx = rng.integers(0, len(wide), size=(N_BOOT, len(wide)))   # одни индексы сидов для всех порогов
    rows = []
    for thr in wide.columns:                                     # по каждому порогу
        a, b = wide[thr].to_numpy(), wide[best].to_numpy()       # значения порога и лучшего порога по сидам
        ratio = a[idx].mean(axis=1) / b[idx].mean(axis=1) - 1.0  # относительная добавка к лучшему порогу
        lo, hi = np.percentile(ratio, [2.5, 97.5])               # 95 % процентильный интервал
        cat = runs[runs.threshold == thr]["catastrophic_rate_abs"]  # доля запросов > 2000 мс
        rows.append({"threshold": thr, "n_seeds": len(a), "mean_ms": a.mean(), "sd_ms": a.std(ddof=1),
                     "rel_to_best": a.mean() / b.mean() - 1.0, "ci_lo": lo, "ci_hi": hi,
                     "catastrophic_rate_abs": cat.mean(), "is_best": thr == best})
    return pd.DataFrame(rows)


def main():
    """Точка входа."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--thresholds", type=float, nargs="+", default=DEFAULT_THRESHOLDS)
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    p.add_argument("--n-queries", type=int, default=int(CFG["workload"]["n_queries"]))
    p.add_argument("--warmup", type=int, default=int(CFG["workload"].get("warmup_queries", 0)))
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--set", dest="overrides", nargs="*", default=[], help="путь=значение, например nodes.load_multiplier=1.0")
    p.add_argument("--tag", default="", help="суффикс имён файлов результатов")
    args = p.parse_args()
    clash = set(args.seeds) & set(range(2000, 2030))             # tuning-сиды не должны быть оценочными
    if clash:
        raise ValueError(f"tuning-сиды пересекаются с оценочными 2000-2029: {sorted(clash)}")
    apply_overrides(copy.deepcopy(CFG), args.overrides)          # ранняя проверка синтаксиса переопределений
    jobs = [(t, s, args.n_queries, args.warmup, args.overrides) for t in args.thresholds for s in args.seeds]
    log.info("эпизодов: %d, процессов: %d, переопределения: %s", len(jobs), args.workers, args.overrides)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:  # параллельный прогон
        runs = pd.DataFrame(list(pool.map(_run_one, jobs)))
    os.makedirs("results", exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    runs_path, summary_path = f"results/tune_threshold{suffix}_runs.csv", f"results/tune_threshold{suffix}_summary.csv"
    runs.to_csv(runs_path, index=False)
    summary = summarize(runs)
    summary.to_csv(summary_path, index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(summary.to_string(index=False))
    best = summary.loc[summary.is_best, "threshold"].iloc[0]
    edge = best in (min(args.thresholds), max(args.thresholds))
    log.info("лучший порог: %s%s", best, " (НА КРАЮ СЕТКИ - расширьте сетку)" if edge else "")
    log.info("сохранено: %s, %s", runs_path, summary_path)


if __name__ == "__main__":
    main()