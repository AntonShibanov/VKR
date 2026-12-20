"""
diagnose_metrics_from_csv.py
Быстрый расчёт агрегированных метрик (mean_latency, catastrophic_rate и т.д.)
по уже сохранённым CSV-файлам results/diagnose_*_breakdown.csv — без
повторного запуска симуляции.
"""
import pandas as pd
from src.metrics import compute_metrics

CFG_SLA_MS = 200.0  # то же значение, что и sla_ms в config.yaml

for name in ["cost_threshold", "all_col", "bandit_lints"]:
    df = pd.read_csv(f"results/diagnose_{name}_breakdown.csv")
    m = compute_metrics(df["latency"].values, sla_ms=CFG_SLA_MS)
    m["mean_reward"] = df["reward"].mean()
    m["col_share"] = (df["used_action"] == 1).mean()  # 1 == COL
    print(f"\n=== {name} ===")
    for k, v in m.items():
        print(f"  {k}: {v:.4f}")