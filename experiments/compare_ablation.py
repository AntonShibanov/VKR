# experiments/compare_ablation.py
"""
Парное сравнение абляционных вариантов с основным прогоном по seed.

Запуск из корня проекта:
    python -m experiments.compare_ablation --main results --ablation-dir results_ablation \
        --variants main gamma0 gamma05 gamma099 no_tail_shield oracle_pretrain bandit_shield \
        --refs rl_dqn cost_threshold bandit_lints gbm_static

Для вариантов с методом rl_dqn пары строятся с каждым методом из --refs. Для методов с суффиксом
'+shield' пара (M+shield, M) берётся из основного прогона, плюс сравнение с rl_dqn.

Снижение = 1 - mean(вариант) / mean(референт); положительное значение - вариант лучше референта.
Для каждой пары: парный бутстрэп-ДИ (10 000 выборок), парный t-критерий, критерий Уилкоксона
(двусторонний), число повторений, где вариант лучше, и поправка Холма на множественные сравнения
внутри семейства «вариант агента x метрика против основного агента» (колонка holm_p).

Контроль целостности: если main и rl_dqn основного прогона или cost_threshold+shield и cost_threshold
совпадают побитово, это выводится в консоль отдельной строкой.
Результат: <ablation-dir>/compare.csv и таблица в консоли.
"""
from __future__ import annotations

import argparse                                                  # аргументы командной строки
import logging                                                   # журнал
import os                                                        # пути

import numpy as np                                               # массивы
import pandas as pd                                              # таблицы
from scipy import stats                                          # парный t и Уилкоксон

from src.stats import bootstrap_reduction_ci                     # единый путь расчёта ДИ

log = logging.getLogger(__name__)
METRICS = ["mean_latency_ms", "catastrophic_rate_abs", "p95_latency_ms"]  # основные метрики
DEFAULT_REFS = ["rl_dqn", "cost_threshold", "bandit_lints"]      # с чем сравниваем
RL = "rl_dqn"                                                    # метод RL
N_BOOT = 10_000                                                  # число бутстрэп-выборок
BOOT_SEED = 20_260_301                                           # seed бутстрэпа
ALPHA = 0.05                                                     # уровень значимости


def load_csv(path):
    """Прочитать CSV и проверить, что есть нужные колонки."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    missing = ({"method", "seed"} | set(METRICS)) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: нет колонок {sorted(missing)}")
    return df


def series(df, method, metric):
    """Значения метрики метода по seed (индекс - seed); None, если метода нет."""
    sub = df[df["method"] == method].set_index("seed")[metric].sort_index()
    if sub.empty:
        return None
    if sub.isna().any():
        raise ValueError(f"NaN в {metric} у метода {method}")
    return sub


def get_pairs(var_df, ref_df, user_refs):
    """Пары (метод варианта, метод основного прогона)."""
    ref_set = set(ref_df["method"])
    pairs = []
    for vm in sorted(set(var_df["method"])):
        if "+" in vm:                                            # M+shield -> естественная пара M
            base = vm.split("+")[0]
            if base in ref_set:
                pairs.append((vm, base))
            if RL in ref_set and RL != base:
                pairs.append((vm, RL))
        else:
            pairs += [(vm, r) for r in user_refs if r in ref_set]
    return pairs


def compare_one(variant, vm, var_df, rm, ref_df, metric):
    """Одна пара: метод варианта против метода основного прогона на общих seed."""
    a, b = series(var_df, vm, metric), series(ref_df, rm, metric)
    if a is None or b is None:
        return None
    common = a.index.intersection(b.index)
    if len(common) < len(a) or len(common) < len(b):
        log.warning("[%s %s vs %s] общих seed %d из %d и %d", variant, vm, rm, len(common), len(a), len(b))
    if len(common) < 5:
        log.warning("[%s %s vs %s] меньше 5 общих seed - пропущено", variant, vm, rm)
        return None
    v, r = a.loc[common].to_numpy(float), b.loc[common].to_numpy(float)
    ci = bootstrap_reduction_ci(v, r, threshold=0.0, n_boot=N_BOOT, seed=BOOT_SEED, alpha=ALPHA)
    d = r - v                                                    # положительные - вариант лучше
    identical = bool(np.all(d == 0))
    t_p = 1.0 if identical else float(stats.ttest_rel(r, v).pvalue)
    w_p = 1.0 if identical else float(stats.wilcoxon(d).pvalue)
    return {"variant": variant, "variant_method": vm, "reference": rm, "metric": metric,
            "n_pairs": len(common), "variant_mean": float(v.mean()), "reference_mean": float(r.mean()),
            "reduction": ci["reduction_point"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
            "variant_better": int((v < r).sum()), "ties": int((v == r).sum()),
            "variant_worse": int((v > r).sum()), "identical": identical,
            "paired_t_p": t_p, "wilcoxon_p": w_p}


def holm(pvalues):
    """Поправка Холма (step-down) для массива p-значений; NaN сохраняются."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.where(ok)[0]
    m = len(idx)
    if m == 0:
        return out
    order = idx[np.argsort(p[idx])]
    adj = np.minimum(1.0, (m - np.arange(m)) * p[order])
    out[order] = np.maximum.accumulate(adj)
    return out


def main():
    """Точка входа."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", default="results", help="папка основного прогона с episode_summary.csv")
    ap.add_argument("--ablation-dir", default="results_ablation", help="корень папок вариантов")
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--refs", nargs="+", default=DEFAULT_REFS, help="референты для вариантов с rl_dqn")
    ap.add_argument("--out", default=None, help="по умолчанию <ablation-dir>/compare.csv")
    args = ap.parse_args()
    out_path = args.out or os.path.join(args.ablation_dir, "compare.csv")
    ref_df = load_csv(os.path.join(args.main, "episode_summary.csv"))
    rows = []
    for variant in args.variants:
        var_df = load_csv(os.path.join(args.ablation_dir, variant, "episode_summary.csv"))
        pairs = get_pairs(var_df, ref_df, args.refs)
        if not pairs:
            log.warning("[%s] нет общих методов с основным прогоном - пропущено", variant)
            continue
        for vm, rm in pairs:
            for metric in METRICS:
                row = compare_one(variant, vm, var_df, rm, ref_df, metric)
                if row is not None:
                    rows.append(row)
    if not rows:
        raise SystemExit("Нечего сравнивать: нет общих методов между вариантами и основным прогоном")
    out = pd.DataFrame(rows)
    fam = ((out["variant_method"] == RL) & (out["reference"] == RL)
           & (out["variant"] != "main") & ~out["identical"])     # семейство: варианты агента против агента
    out["holm_p"] = np.nan
    out.loc[fam, "holm_p"] = holm(out.loc[fam, "paired_t_p"].to_numpy())
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    out.to_csv(out_path, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.4f}".format):
        print(out.drop(columns=["identical"]).to_string(index=False))
    same = out[out["identical"] & (out["metric"] == "mean_latency_ms")]
    for _, r in same.iterrows():
        print(f"Совпадают побитово: {r['variant']}/{r['variant_method']} и {r['reference']} основного прогона")
    print("\nСнижение > 0: вариант быстрее референта. holm_p - поправка Холма по t-критерию "
          "для сравнений вариантов с основным агентом.")
    log.info("сохранено: %s", out_path)


if __name__ == "__main__":
    main()
