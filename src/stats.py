# src/stats.py
"""
Статистическая проверка эффекта парным бутстрэпом по прогонам.
Единица анализа - прогон (seed); внутри прогона все методы работают на одном потоке запросов.
"""
import numpy as np                                               # бутстрэп и статистика


def bootstrap_reduction_ci(rl_values, baseline_values, threshold=0.0, n_boot=5000, seed=0, alpha=0.05):
    """Относительное снижение метрики RL против бейзлайна: 1 - mean(RL) / mean(baseline).

    Бутстрэп по прогонам (парный: одни и те же индексы прогонов для обоих методов), процентильный ДИ.
    Ключ p_value - это доля бутстрэп-реплик со снижением <= threshold (с поправкой +1), а НЕ p-значение
    при нулевой гипотезе. Используйте его как описательную величину; для проверки гипотез - paired_stats.py.
    Если среднее бейзлайна в реплике <= 0 (например, нулевая доля катастроф), снижение не определено (NaN).
    """
    rl, bl = np.asarray(rl_values, dtype=float), np.asarray(
        baseline_values, dtype=float)  # значения по прогонам
    if rl.shape != bl.shape or rl.ndim != 1:                     # длины должны совпадать
        raise ValueError(
            "rl_values и baseline_values должны быть одномерными массивами одной длины")
    # число прогонов
    n = len(rl)
    if n < 2:                                                    # для интервала нужно хотя бы 2 прогона
        raise ValueError("Нужно минимум 2 прогона")
    if not (np.isfinite(rl).all() and np.isfinite(bl).all()):    # NaN/inf недопустимы
        raise ValueError("В данных есть NaN или inf")
    # генератор бутстрэпа с фиксированным seed
    rng = np.random.default_rng(seed)
    # индексы ПРОГОНОВ с повторением, n_boot x n
    idx = rng.integers(0, n, size=(n_boot, n))
    rl_m, bl_m = rl[idx].mean(axis=1), bl[idx].mean(
        axis=1)      # средние по каждой реплике
    # деление на ноль даст NaN, обработаем явно
    with np.errstate(divide="ignore", invalid="ignore"):
        # снижение метрики в каждой реплике
        boot = np.where(bl_m > 0, 1.0 - rl_m / bl_m, np.nan)
    # снижение нигде не определено
    if np.isnan(boot).all():
        nan = float("nan")
        return {"reduction_mean": nan, "reduction_point": nan, "ci_low": nan, "ci_high": nan, "p_value": nan, "n": n}
    # реплики с определённым снижением
    valid = boot[~np.isnan(boot)]
    lo, hi = np.percentile(
        valid, [100 * alpha / 2, 100 * (1 - alpha / 2)])  # границы 95 % ДИ
    # точечная оценка по полной выборке
    point = float(1.0 - rl.mean() / bl.mean()
                  ) if bl.mean() > 0 else float("nan")
    p_boot = float((1 + np.sum(valid <= threshold)) /
                   (len(valid) + 1))  # доля реплик не выше порога
    return {"reduction_mean": float(valid.mean()), "reduction_point": point, "ci_low": float(lo),
            "ci_high": float(hi), "p_value": p_boot, "n": n}


def select_best_baseline(metric_by_baseline):
    """Бейзлайн с наименьшим средним значением метрики."""
    return min(metric_by_baseline, key=lambda name: np.mean(metric_by_baseline[name]))
