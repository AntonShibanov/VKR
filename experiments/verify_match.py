# experiments/verify_match.py
"""
Проверка побитового совпадения двух episode_summary.csv по общим (метод, seed).

Запуск из корня проекта:
    python -m experiments.verify_match results_check/gamma0 results_ablation_old/gamma0
    python -m experiments.verify_match results results_ablation/main --method-map rl_dqn=rl_dqn
    python -m experiments.verify_match results results_ablation/bandit_shield \
        --method-map cost_threshold=cost_threshold+shield

Сравниваются все общие числовые колонки. Код возврата 0 - совпадение, 1 - есть различия.
"""
from __future__ import annotations

import argparse                                                  # аргументы
import os                                                        # пути
import sys                                                       # код возврата

import numpy as np                                               # сравнение массивов
import pandas as pd                                              # таблицы


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir_a")
    ap.add_argument("dir_b")
    ap.add_argument("--method-map", nargs="*", default=[],
                    help="метод_в_A=метод_в_B; по умолчанию сравниваются одноимённые методы")
    args = ap.parse_args()
    a = pd.read_csv(os.path.join(args.dir_a, "episode_summary.csv"))
    b = pd.read_csv(os.path.join(args.dir_b, "episode_summary.csv"))
    mapping = dict(item.split("=", 1) for item in args.method_map) or {
        m: m for m in sorted(set(a["method"]) & set(b["method"]))}
    if not mapping:
        print("Нет общих методов")
        sys.exit(1)
    skip = {"run_id", "seed", "ablation", "n_requests"}
    num = [c for c in a.columns if c in b.columns and c not in skip
           and pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])]
    bad = 0
    for ma, mb in mapping.items():
        sa = a[a["method"] == ma].set_index("seed")
        sb = b[b["method"] == mb].set_index("seed")
        common = sa.index.intersection(sb.index)
        if len(common) == 0:
            print(f"{ma} / {mb}: общих seed нет")
            bad += 1
            continue
        x, y = sa.loc[common, num].to_numpy(float), sb.loc[common, num].to_numpy(float)
        diff = ~((x == y) | (np.isnan(x) & np.isnan(y)))
        n_bad = int(diff.any(axis=1).sum())
        if n_bad:
            bad += 1
            worst = np.nanmax(np.abs(x - y) / np.maximum(np.abs(y), 1e-12))
            cols = [num[j] for j in np.where(diff.any(axis=0))[0]]
            print(f"{ma} / {mb}: РАЗЛИЧИЯ в {n_bad} из {len(common)} seed; "
                  f"макс. относит. разница {worst:.2e}; колонки {cols[:6]}")
        else:
            print(f"{ma} / {mb}: совпадают побитово на {len(common)} seed ({len(num)} колонок)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
