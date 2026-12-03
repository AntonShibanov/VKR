# src/metrics.py
"""Расчёт метрик производительности по журналу задержек одного прогона."""
import numpy as np                                               # массивы и статистика

# Абсолютный порог "катастрофы": ОДИН для всех методов (10 x SLA = 10 x 200 мс).
# Основная метрика сравнения методов - catastrophic_rate_abs. Самоотносительная catastrophic_rate
# (> 10 x СОБСТВЕННОЙ медианы метода) сохраняется в CSV только как устаревшая диагностика: у метода
# с большей медианой порог мягче, поэтому для сравнения методов она некорректна.
CATASTROPHIC_ABS_THRESHOLD_MS = 2000.0


def compute_metrics(latencies, sla_ms=200.0, catastrophic_abs_ms=None):
    """Метрики одного эпизода по массиву задержек (мс)."""
    lat = np.asarray(
        latencies, dtype=float)                     # список задержек -> numpy
    if lat.size == 0:                                            # пустой эпизод - ошибка данных
        raise ValueError("compute_metrics: пустой массив задержек")
    # NaN/inf в задержках недопустимы
    if not np.isfinite(lat).all():
        raise ValueError("compute_metrics: в задержках есть NaN или inf")
    # медиана - "типичная" задержка
    median = np.median(lat)
    abs_threshold = (catastrophic_abs_ms if catastrophic_abs_ms is not None
                     else CATASTROPHIC_ABS_THRESHOLD_MS)         # абсолютный порог катастрофы
    return {
        # среднее время отклика
        "mean_latency_ms": float(lat.mean()),
        # 95-й перцентиль
        "p95_latency_ms": float(np.percentile(lat, 95)),
        # 99-й перцентиль
        "p99_latency_ms": float(np.percentile(lat, 99)),
        # доля запросов в пределах SLA
        "pct_under_sla": float((lat <= sla_ms).mean()),
        # УСТАРЕВШАЯ: > 10 x собственной медианы
        "catastrophic_rate": float((lat > 10 * median).mean()),
        # ОСНОВНАЯ: > 2000 мс для всех методов
        "catastrophic_rate_abs": float((lat > abs_threshold).mean()),
        # медиана задержки
        "median_latency_ms": float(median),
        # число запросов измеряемой части
        "n_requests": int(lat.size),
    }
