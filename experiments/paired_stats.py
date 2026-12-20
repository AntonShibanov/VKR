# experiments/paired_stats.py
"""
Парный анализ RL против каждого бейзлайна по прогонам (дополняет analyze_results.py).

Запуск из корня проекта: python -m experiments.paired_stats [--results-dir results]

Для каждой метрики и каждого бейзлайна считается:
  n, среднее +- SD обоих методов; снижение средних 1 - mean(RL)/mean(base) с процентильным 95 % ДИ
  (бутстрэп по прогонам, 10 000 повторов, фиксированный seed; тот же src.stats.bootstrap_reduction_ci);
  медиана парных относительных разностей; число прогонов, где RL лучше / равен / хуже;
  критерий Уилкоксона для парных разностей (двусторонний и односторонний H1: RL лучше);
  поправка Холма внутри метрики по всем бейзлайнам (сырые и скорректированные значения рядом).
Отдельно: бутстрэп-ДИ разности коэффициентов вариации CV(RL) - CV(бейзлайн) по mean_latency_ms.
Допущения: прогоны независимы (один seed на прогон); парность по run_id; метрика "меньше - лучше".
Нулевая доля катастроф у бейзлайна делает относительное снижение неопределённым (NaN) - это не ошибка.
"""
from __future__ import annotations

# путь к результатам
import argparse
import logging                                                   # журнал
import os                                                        # пути

import numpy as np                                               # массивы
import pandas as pd                                              # таблицы
# критерий Уилкоксона
from scipy import stats
from statsmodels.stats.multitest import multipletests            # поправка Холма

# бутстрэп снижения (единый путь расчёта)
from src.stats import bootstrap_reduction_ci

log = logging.getLogger(__name__)
RL = "rl_dqn"                                                    # метод RL
ORDER = ["round_robin", "hash", "cost_threshold", "all_col",
         "gbm_static", "bandit_lints"]  # порядок бейзлайнов
METRICS = ["mean_latency_ms", "catastrophic_rate_abs",
           "p95_latency_ms"]  # анализируемые метрики
# число бутстрэп-повторов
N_BOOT = 10_000
# seed бутстрэпа
SEED = 20_260_101
# уровень значимости
ALPHA = 0.05


def _aligned(summary, method, column):
    """Значения метрики метода по прогонам, индекс - run_id."""
    sub = summary[summary["method"] == method].set_index("run_id")[
        column].sort_index()
    if sub.empty:
        raise ValueError(f"Нет строк для метода '{method}'")
    if sub.isna().any():
        raise ValueError(f"NaN в колонке {column} у метода '{method}'")
    return sub


def _pair(summary, base, column):
    """Массивы (RL, бейзлайн), выровненные по run_id."""
    a, b = _aligned(summary, RL, column), _aligned(summary, base, column)
    if not a.index.equals(b.index):
        raise ValueError(f"Наборы run_id у {RL} и {base} различаются")
    if len(a) < 5:
        raise ValueError("Слишком мало прогонов для анализа")
    return a.to_numpy(float), b.to_numpy(float)


def _wilcoxon(d, alternative):
    """p-значение Уилкоксона для разностей d; при нулевых разностях везде p = 1."""
    if np.all(d == 0):
        return 1.0
    return float(stats.wilcoxon(d, alternative=alternative).pvalue)


def analyse_metric(summary, column, baselines):
    """Таблица сравнения RL с каждым бейзлайном по одной метрике (с поправкой Холма)."""
    rows = []
    for k, base in enumerate(baselines):                         # по бейзлайнам
        # RL и бейзлайн
        a, b = _pair(summary, base, column)
        ci = bootstrap_reduction_ci(
            a, b, threshold=0.0, n_boot=N_BOOT, seed=SEED + k, alpha=ALPHA)
        # относительная разность определена при b > 0
        pos = b > 0
        rel = (b[pos] - a[pos]) / b[pos]
        # положительная разность = RL лучше
        d = b - a
        rows.append({
            "metric": column, "baseline": base, "n": len(a),
            "rl_mean": a.mean(), "rl_sd": a.std(ddof=1), "base_mean": b.mean(), "base_sd": b.std(ddof=1),
            "reduction": ci["reduction_point"], "red_ci_lo": ci["ci_low"], "red_ci_hi": ci["ci_high"],
            "median_rel_diff": float(np.median(rel)) if rel.size else np.nan,
            "rl_better": int((a < b).sum()), "ties": int((a == b).sum()), "rl_worse": int((a > b).sum()),
            "wilcoxon_p_two_sided": _wilcoxon(d, "two-sided"),
            "wilcoxon_p_rl_better": _wilcoxon(d, "greater"),
        })
    out = pd.DataFrame(rows)
    # Холм внутри метрики по всем бейзлайнам
    for col in ("wilcoxon_p_two_sided", "wilcoxon_p_rl_better"):
        out[col + "_holm"] = multipletests(out[col],
                                           alpha=ALPHA, method="holm")[1]
    return out


def cv_difference(summary, baselines, column="mean_latency_ms"):
    """Бутстрэп-ДИ разности CV(RL) - CV(бейзлайн); прогоны ресемплируются совместно (парно)."""
    rng = np.random.default_rng(
        SEED + 1000)                     # отдельный генератор
    rows = []
    for base in baselines:
        a, b = _pair(summary, base, column)
        # одни индексы прогонов для обоих методов
        idx = rng.integers(0, len(a), size=(N_BOOT, len(a)))
        cv_a = a[idx].std(axis=1, ddof=1) / \
            a[idx].mean(axis=1)  # CV RL в каждой реплике
        cv_b = b[idx].std(axis=1, ddof=1) / b[idx].mean(axis=1)  # CV бейзлайна
        diff = cv_a - cv_b
        lo, hi = np.percentile(diff, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
        rows.append({"baseline": base, "cv_rl": a.std(ddof=1) / a.mean(), "cv_base": b.std(ddof=1) / b.mean(),
                     "cv_diff_ci_lo": lo, "cv_diff_ci_hi": hi})
    return pd.DataFrame(rows)


def main():
    """Единая точка входа."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()
    summary = pd.read_csv(os.path.join(
        args.results_dir, "episode_summary.csv"))
    # только присутствующие методы
    baselines = [m for m in ORDER if m in set(summary["method"])]
    out = pd.concat([analyse_metric(summary, c, baselines)
                    for c in METRICS], ignore_index=True)
    out_path = os.path.join(args.results_dir, "paired_stats.csv")
    out.to_csv(out_path, index=False)
    cv = cv_difference(summary, baselines)
    cv.to_csv(os.path.join(args.results_dir,
              "paired_stats_cv.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(out.to_string(index=False))
        print("\nРазность CV среднего времени отклика:")
        print(cv.to_string(index=False))
    log.info("сохранено: %s", out_path)


if __name__ == "__main__":
    main()
