# experiments/analyze_results.py
"""
Проверка формулировки гипотезы: условие (1) - снижение среднего времени отклика против всех пяти
бейзлайнов; условие (2) - снижение доли катастрофических решений против одношаговых адаптивных методов.

ИЗМЕНЕНИЕ ПРОТОКОЛА (зафиксировано явно): в первой версии условие (2) считалось по самоотносительной
метрике catastrophic_rate (> 10 x собственной медианы метода). Она признана некорректной для сравнения
методов (у метода с большей медианой порог мягче), поэтому условие (2) теперь считается по
catastrophic_rate_abs (> 2000 мс, один порог для всех). Старая метрика остаётся в таблице как диагностика.
Метод all_col (всё нестрогое на COL) - нулевой бейзлайн; в условия гипотезы не входит.

Запуск: python -m experiments.analyze_results [--results-dir results]
"""
from __future__ import annotations

# путь к результатам
import argparse
# журнал вместо print
import logging
import os                                                        # пути

import pandas as pd                                              # таблицы

from src.stats import bootstrap_reduction_ci                     # парный бутстрэп

log = logging.getLogger(__name__)
# ключ метода RL в CSV
RL = "rl_dqn"
# методы без учёта состояния системы
BLIND_BASELINES = ["round_robin", "hash"]
SMART_BASELINES = ["cost_threshold", "gbm_static",
                   "bandit_lints"]  # методы, выбирающие движок по стоимости или состоянию
# все базовые методы гипотезы
ALL_BASELINES = BLIND_BASELINES + SMART_BASELINES
# контрольная стратегия all_col (не входит в гипотезу)
ZERO_BASELINE = "all_col"
# порог практической значимости (10 %)
PRACTICAL_THRESHOLD = 0.10
# порог "эффект больше нуля"
SIGNIFICANCE_THRESHOLD = 0.0


def _series(summary, method, column):
    """run_id и значения колонки для метода, отсортированные по run_id."""
    sub = summary[summary.method == method].sort_values(
        "run_id")  # строки метода по прогонам
    if sub.empty:
        raise ValueError(f"В episode_summary.csv нет метода '{method}'")
    return sub["run_id"].to_numpy(), sub[column].to_numpy()


def _paired(summary, base, column):
    """Пара массивов (RL, бейзлайн), выровненных по run_id."""
    ids_rl, v_rl = _series(summary, RL, column)
    ids_b, v_b = _series(summary, base, column)
    # парность требует одинаковых прогонов
    if list(ids_rl) != list(ids_b):
        raise ValueError(f"Наборы run_id у {RL} и {base} различаются")
    return v_rl, v_b


def _add(rows, summary, metric, column, base, threshold, confirm):
    """Посчитать бутстрэп-интервал и добавить строку в итоговую таблицу."""
    rl, bl = _paired(summary, base, column)
    # ДИ снижения метрики RL против бейзлайна
    ci = bootstrap_reduction_ci(rl, bl, threshold=threshold)
    rows.append({"metric": metric, "baseline": base,
                 "reduction_mean": round(ci["reduction_mean"], 3),
                 "ci_low": round(ci["ci_low"], 3), "ci_high": round(ci["ci_high"], 3),
                 # доля бутстрэп-реплик, не p-значение
                 "threshold": threshold, "p_value": round(ci["p_value"], 4),
                 # NaN > порог = False
                 "confirmed": bool(ci["ci_low"] > threshold) if confirm else None})


def main():
    """Точка входа."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()
    summary = pd.read_csv(os.path.join(
        args.results_dir, "episode_summary.csv"))  # метрики по прогонам
    # строки итоговой таблицы
    rows = []

    # условие (1): среднее время отклика
    for base in ALL_BASELINES:
        thr = PRACTICAL_THRESHOLD if base in BLIND_BASELINES else SIGNIFICANCE_THRESHOLD
        _add(rows, summary, "mean_latency", "mean_latency_ms", base, thr, True)
    # условие (2): доля запросов > 2000 мс
    for base in SMART_BASELINES:
        _add(rows, summary, "catastrophic_rate_abs",
             "catastrophic_rate_abs", base, PRACTICAL_THRESHOLD, True)
    # диагностика: устаревшая самоотносительная метрика
    for base in SMART_BASELINES:
        _add(rows, summary, "catastrophic_rate_legacy_diagnostic", "catastrophic_rate", base,
             PRACTICAL_THRESHOLD, False)
    for base in ALL_BASELINES:                                   # диагностика: P95
        _add(rows, summary, "p95_latency_diagnostic",
             "p95_latency_ms", base, 0.0, False)
    # контрольная стратегия all_col, если он есть в прогоне
    if ZERO_BASELINE in set(summary.method):
        _add(rows, summary, "mean_latency_vs_all_col_diagnostic",
             "mean_latency_ms", ZERO_BASELINE, 0.0, False)
        _add(rows, summary, "catastrophic_rate_abs_vs_all_col_diagnostic", "catastrophic_rate_abs",
             ZERO_BASELINE, 0.0, False)
    else:
        log.warning(
            "Метод %s отсутствует в episode_summary.csv - диагностика пропущена", ZERO_BASELINE)

    # итоговая таблица
    out = pd.DataFrame(rows)
    out_path = os.path.join(args.results_dir, "hypothesis_test.csv")
    out.to_csv(out_path, index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(out.to_string(index=False))
    # условие (1) выполнено целиком?
    c1 = bool(out[out.metric == "mean_latency"]["confirmed"].all())
    c2 = bool(out[out.metric == "catastrophic_rate_abs"]
              ["confirmed"].all())  # условие (2) выполнено целиком?
    print(f"\nУсловие (1) выполнено полностью: {c1}")
    print(f"Условие (2) выполнено полностью: {c2}")
    print(f"Гипотеза подтверждена целиком: {c1 and c2}")
    print("Примечание: p_value - доля бутстрэп-реплик не выше порога, а не p-значение нулевой гипотезы.")
    log.info("сохранено: %s", out_path)


if __name__ == "__main__":
    main()
