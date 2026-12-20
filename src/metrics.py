# src/metrics.py
"""Расчёт метрик производительности по журналу задержек одного прогона."""
import numpy as np                                               # массивы и статистика

# Абсолютный порог "катастрофы": ОДИН для всех методов (10 x SLA = 10 x 200 мс).
# Основная метрика сравнения методов - catastrophic_rate_abs. Самоотносительная catastrophic_rate
# (> 10 x СОБСТВЕННОЙ медианы метода) сохраняется в CSV как дополнительный показатель.
CATASTROPHIC_ABS_THRESHOLD_MS = 2000.0


def compute_metrics(latencies, sla_ms=200.0, catastrophic_abs_ms=None):
    """Метрики одного эпизода по массиву задержек (мс)."""
    lat = np.asarray(latencies, dtype=float)                     # список задержек -> numpy
    if lat.size == 0:                                            # пустой эпизод - ошибка данных
        raise ValueError("compute_metrics: пустой массив задержек")
    if not np.isfinite(lat).all():                               # NaN/inf в задержках недопустимы
        raise ValueError("compute_metrics: в задержках есть NaN или inf")
    median = np.median(lat)                                      # медиана - "типичная" задержка
    abs_threshold = (catastrophic_abs_ms if catastrophic_abs_ms is not None
                     else CATASTROPHIC_ABS_THRESHOLD_MS)         # абсолютный порог катастрофы
    return {
        "mean_latency_ms": float(lat.mean()),                    # среднее время отклика
        "p95_latency_ms": float(np.percentile(lat, 95)),         # 95-й перцентиль
        "p99_latency_ms": float(np.percentile(lat, 99)),         # 99-й перцентиль
        "pct_under_sla": float((lat <= sla_ms).mean()),          # доля запросов в пределах SLA
        "catastrophic_rate": float((lat > 10 * median).mean()),  # > 10 x собственной медианы
        "catastrophic_rate_abs": float((lat > abs_threshold).mean()),  # > 2000 мс для всех методов
        "median_latency_ms": float(median),                      # медиана задержки
        "n_requests": int(lat.size),                             # число запросов измеряемой части
    }


def extra_metrics(latencies, phases, queries, tail_threshold, catastrophic_abs_ms=None):
    """Метрики по фазам нагрузки и по хвосту аналитики (запросы, которые затрагивает защитное правило).

    latencies, phases, queries - измеряемая часть эпизода, одной длины и в одном порядке.
    tail_threshold - порог стоимости аналитики exp(mu + k * sigma).
    """
    lat = np.asarray(latencies, dtype=float)                     # задержки измеряемой части
    phases = np.asarray(phases)                                  # фаза каждого запроса
    if not (len(lat) == len(phases) == len(queries)):            # длины обязаны совпадать
        raise ValueError("extra_metrics: длины задержек, фаз и запросов различаются")
    thr = catastrophic_abs_ms if catastrophic_abs_ms is not None else CATASTROPHIC_ABS_THRESHOLD_MS
    out = {}
    for ph in np.unique(phases):                                 # по каждой фазе (в алфавитном порядке)
        x = lat[phases == ph]
        out[f"mean_{ph}"] = float(x.mean())                      # среднее в фазе
        out[f"p95_{ph}"] = float(np.percentile(x, 95))           # 95-й перцентиль в фазе
        out[f"cat_{ph}"] = float((x > thr).mean())               # доля > 2000 мс в фазе
    tail = np.array([q.qtype == "analytic" and q.cost > tail_threshold for q in queries])  # хвост аналитики
    cat = lat > thr                                              # катастрофические задержки
    n_cat = int(cat.sum())
    out["n_tail"] = int(tail.sum())                              # число запросов хвоста
    out["mean_tail_ms"] = float(lat[tail].mean()) if tail.any() else float("nan")  # средняя задержка хвоста
    out["share_tail_latency"] = float(lat[tail].sum() / lat.sum())  # доля хвоста в суммарном времени
    out["n_cat"] = n_cat                                         # число запросов > 2000 мс
    out["share_cat_from_tail"] = float((cat & tail).sum() / n_cat) if n_cat else 0.0  # доля катастроф из хвоста
    return out
