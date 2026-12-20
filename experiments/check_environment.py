# experiments/check_environment.py
"""
Проверка невырожденности среды (НЕ метрика результата): есть ли в среде что выигрывать маршрутизацией.

Запуск из корня проекта:
    python -m experiments.check_environment
    python -m experiments.check_environment --no-oracle --workers 4
    python -m experiments.check_environment --fs 10 --mults 1.0 1.5 --n-queries 30000 --warmup 5000

Для каждой пары (F = col_fixed_overhead_ms, m = load_multiplier):
  1) на tuning-сидах подбирается порог cost-threshold по сетке (минимум средней задержки);
  2) на ОТДЕЛЬНЫХ eval-сидах считаются all_row, all_col, cost_threshold(лучший порог) и жадный оракул.
Критерии приёмки:
  C1: ни all_col, ни all_row не лучше настроенного cost_threshold одновременно по средней задержке
      и по доле запросов > 2000 мс (по средним по eval-сидам);
  C1b: лучший порог лежит внутри сетки (не 0 и не максимум): иначе cost_threshold вырождается в all_col/all_row;
  C2: оракул лучше лучшей статической политики по средней задержке;
  C3: запас оракула над лучшим одиночным движком, 1 - oracle / min(all_row, all_col), лежит в диапазоне 2-62 %
      (диапазон по Table 3 в AQD, PVLDB 19(7), 2026; свой пересчёт).
ОГРАНИЧЕНИЕ: оракул жадный (на каждом шаге выбирает движок с меньшей мгновенной задержкой на копиях среды,
будущее не учитывает) - это НИЖНЯЯ оценка запаса; провал C2/C3 не доказывает вырожденность среды.
Эпизоды укорочены: запланированные деградации масштабируются пропорционально длине эпизода.
Результаты: results_env_check/tune_runs.csv, eval_runs.csv, summary.csv.
оракул - самая долгая часть (две копии среды на каждый шаг).
"""
from __future__ import annotations

import argparse                                                  # параметры командной строки
import copy                                                      # глубокие копии конфига и среды
import logging                                                   # журнал
import os                                                        # пути, число ядер
from concurrent.futures import ProcessPoolExecutor               # параллельный запуск эпизодов

import numpy as np                                               # статистика
import pandas as pd                                              # таблицы

from experiments.run_experiment import CFG, run_episode          # конфиг и прогон эпизода
from src.baselines import AllColRouter, AllRowRouter, CostThresholdRouter  # статические политики
from src.environment import COL, ROW                             # коды движков
from src.metrics import compute_metrics                          # метрики эпизода

log = logging.getLogger(__name__)
DEFAULT_FS = [5.0, 10.0, 18.4]                                   # серия F: пересечения на 26 / 38 / 50 % квантилях аналитики
DEFAULT_MULTS = [1.0, 1.25, 1.5, 2.0]                            # серия множителей интенсивности
DEFAULT_GRID = [0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0]           # сетка порогов cost-threshold
TUNE_SEEDS = [100, 101]                                          # сиды подбора порога
EVAL_SEEDS = [200, 201, 202]                                     # сиды оценки среды
OUT_DIR = "results_env_check"                                    # папка результатов
HEADROOM_RANGE = (0.02, 0.62)                                    # диапазон запаса оракула (AQD Table 3)


class OracleRouter:
    """Жадный оракул (только для проверки среды): сравнивает мгновенную задержку на копиях среды."""

    def route(self, query, env, valid_actions):
        if len(valid_actions) == 1:                              # выбор предопределён
            return valid_actions[0]
        probe_row, probe_col = copy.deepcopy(env), copy.deepcopy(env)  # копии вместе с состоянием генераторов
        lat_row = probe_row.step(query, ROW)[0]                  # гипотетическая задержка на ROW
        lat_col = probe_col.step(query, COL)[0]                  # гипотетическая задержка на COL (тот же шум)
        return ROW if lat_row <= lat_col else COL


def make_cfg(base, f_ms, mult, n_queries, warmup):
    """Копия конфига с заданными F и множителем и укороченным эпизодом (деградации масштабируются)."""
    cfg = copy.deepcopy(base)                                    # исходный конфиг не меняем
    cfg["nodes"]["col_fixed_overhead_ms"] = float(f_ms)          # фиксированная добавка COL
    cfg["nodes"]["load_multiplier"] = float(mult)                # множитель нагрузки
    scale = n_queries / base["workload"]["n_queries"]            # во сколько раз укорочен эпизод
    cfg["workload"]["n_queries"] = n_queries
    cfg["workload"]["warmup_queries"] = warmup
    d = cfg["degradation"]
    for ev in [d] + list(d.get("extra", [])):                    # масштабируем номера запросов событий
        for key in ("start_query", "end_query", "ramp_queries"):
            if key in ev:
                ev[key] = int(round(ev[key] * scale))
    return cfg


def _episode(job):
    """Один эпизод: (вид политики, параметр, F, множитель, seed, n_queries, warmup) -> метрики."""
    kind, param, f_ms, mult, seed, n_queries, warmup = job       # распаковываем задание
    cfg = make_cfg(CFG, f_ms, mult, n_queries, warmup)
    routers = {"ct": lambda: CostThresholdRouter(threshold=param), "all_col": AllColRouter,
               "all_row": AllRowRouter, "oracle": OracleRouter}
    lat = run_episode(routers[kind]() if kind != "ct" else routers[kind](), seed, cfg, online_learn=False,
                      external_thresholds=None, warmup_queries=warmup, progress_every=0)[0]
    m = compute_metrics(lat, cfg["sla_ms"])
    return {"kind": kind, "param": param, "F": f_ms, "mult": mult, "seed": seed,
            "mean_latency_ms": m["mean_latency_ms"], "median_latency_ms": m["median_latency_ms"],
            "catastrophic_rate_abs": m["catastrophic_rate_abs"]}


def best_thresholds(tune):
    """Лучший порог по средней задержке на tuning-сидах для каждой пары (F, mult)."""
    g = tune.groupby(["F", "mult", "param"])["mean_latency_ms"].mean().reset_index()
    idx = g.groupby(["F", "mult"])["mean_latency_ms"].idxmin()   # строка с минимумом в каждой паре
    return g.loc[idx, ["F", "mult", "param"]].rename(columns={"param": "best_threshold"})


def summarize(ev, best, grid):
    """Сводка по парам (F, mult) и проверка критериев C1, C1b, C2, C3."""
    rows = []
    for (f_ms, mult), g in ev.groupby(["F", "mult"]):
        mean = lambda kind: g[g.kind == kind]["mean_latency_ms"].mean() if (g.kind == kind).any() else np.nan
        cat = lambda kind: g[g.kind == kind]["catastrophic_rate_abs"].mean() if (g.kind == kind).any() else np.nan
        thr = float(best[(best.F == f_ms) & (best.mult == mult)]["best_threshold"].iloc[0])
        m_ct, c_ct = mean("ct"), cat("ct")
        c1 = not any(mean(k) < m_ct and cat(k) < c_ct for k in ("all_col", "all_row"))  # ни одна не лучше по обеим
        c1b = min(grid) < thr < max(grid)                        # порог внутри сетки
        statics = [mean("ct"), mean("all_col"), mean("all_row")]
        m_or = mean("oracle")
        c2 = bool(m_or < min(statics)) if not np.isnan(m_or) else np.nan
        headroom = 1.0 - m_or / min(mean("all_col"), mean("all_row")) if not np.isnan(m_or) else np.nan
        c3 = bool(HEADROOM_RANGE[0] <= headroom <= HEADROOM_RANGE[1]) if not np.isnan(headroom) else np.nan
        rows.append({"F": f_ms, "mult": mult, "best_threshold": thr,
                     "mean_ct": m_ct, "mean_all_col": mean("all_col"), "mean_all_row": mean("all_row"),
                     "mean_oracle": m_or, "cat_ct": c_ct, "cat_all_col": cat("all_col"),
                     "cat_all_row": cat("all_row"), "oracle_headroom": headroom,
                     "C1": c1, "C1b_interior": c1b, "C2": c2, "C3": c3})
    return pd.DataFrame(rows)


def main():
    """Единая точка входа."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fs", type=float, nargs="+", default=DEFAULT_FS)
    ap.add_argument("--mults", type=float, nargs="+", default=DEFAULT_MULTS)
    ap.add_argument("--grid", type=float, nargs="+", default=DEFAULT_GRID)
    ap.add_argument("--tune-seeds", type=int, nargs="+", default=TUNE_SEEDS)
    ap.add_argument("--eval-seeds", type=int, nargs="+", default=EVAL_SEEDS)
    ap.add_argument("--n-queries", type=int, default=60_000)
    ap.add_argument("--warmup", type=int, default=10_000)
    ap.add_argument("--no-oracle", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    used = set(args.tune_seeds) | set(args.eval_seeds)
    if set(args.tune_seeds) & set(args.eval_seeds) or used & set(range(2000, 2030)):
        raise ValueError("Сиды подбора и оценки не должны пересекаться друг с другом и с 2000-2029")
    os.makedirs(OUT_DIR, exist_ok=True)
    envs = [(f, m) for f in args.fs for m in args.mults]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tune_jobs = [("ct", t, f, m, s, args.n_queries, args.warmup)
                     for f, m in envs for t in args.grid for s in args.tune_seeds]
        log.info("подбор порога: %d эпизодов", len(tune_jobs))
        tune = pd.DataFrame(list(pool.map(_episode, tune_jobs)))
        tune.to_csv(os.path.join(OUT_DIR, "tune_runs.csv"), index=False)
        best = best_thresholds(tune)
        eval_jobs = []
        for f, m in envs:
            thr = float(best[(best.F == f) & (best.mult == m)]["best_threshold"].iloc[0])
            kinds = [("ct", thr), ("all_col", 0.0), ("all_row", 0.0)] + ([] if args.no_oracle else [("oracle", 0.0)])
            eval_jobs += [(k, p, f, m, s, args.n_queries, args.warmup) for k, p in kinds for s in args.eval_seeds]
        log.info("оценка: %d эпизодов", len(eval_jobs))
        ev = pd.DataFrame(list(pool.map(_episode, eval_jobs)))
    ev.to_csv(os.path.join(OUT_DIR, "eval_runs.csv"), index=False)
    summary = summarize(ev, best, args.grid)
    summary.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(summary.to_string(index=False))
    print("C1: ни all_col, ни all_row не лучше настроенного порога одновременно по среднему и по доле > 2000 мс;")
    print("C1b: лучший порог внутри сетки; C2: оракул лучше статических; C3: запас оракула в 2-62 %.")
    print("Оракул жадный: провал C2/C3 не доказывает вырожденность среды (нижняя оценка запаса).")


if __name__ == "__main__":
    main()