# experiments/make_plots.py
"""
Построение PNG-графиков результатов с фильтрацией по подмножествам стратегий (plots.subsets в конфиге).

Запуск из корня проекта:
    python -m experiments.make_plots [--results-dir results] [--config configs/config.yaml]

ВАЖНО: ВСЕ графики строятся без метода all_col - он отстаёт на порядок и сжимает шкалу остальных
кривых. При этом all_col ОСТАЁТСЯ в episode_summary.csv, node_usage.csv и sla_counts.csv: он нужен
как доказательство, что маршрутизация вообще требуется (сравнение RL с all_col даёт ~60% по среднему,
см. строки *_vs_all_col_diagnostic в hypothesis_test.csv). Исключение задаётся константой
EXCLUDED_FROM_PLOTS, а не plots.subsets, чтобы не зависеть от содержимого конфига.

Столбцы показывают среднее по прогонам и 95 % ДИ по t-распределению; число прогонов указано в заголовке.
Оси столбчатых графиков начинаются с нуля. Зоны деградации на графиках по времени сдвинуты на длину
прогрева: start_query/end_query в конфиге - абсолютные номера запросов, а трассы содержат только
измеряемую часть.
"""
from __future__ import annotations

import argparse                                                  # параметры командной строки
import logging                                                   # журнал вместо print
import os                                                        # пути

import matplotlib                                                # бэкенд без окна (сервер)
matplotlib.use("Agg")
import matplotlib.patches as mpatches                            # заплатки для легенды фаз
import matplotlib.pyplot as plt                                  # рисование
import numpy as np                                               # массивы
import pandas as pd                                              # таблицы
import seaborn as sns                                            # палитры и боксплоты
import yaml                                                      # чтение конфига
from scipy import stats as sps                                   # t-распределение, асимметрия, норма

from src.workload import DEFAULT_PHASES                          # фазы по умолчанию

log = logging.getLogger(__name__)
DPI = 300                                                        # разрешение рисунков
METHOD_LABELS = {                                                # человекочитаемые названия методов
    "round_robin": "Round-Robin", "hash": "Hash", "cost_threshold": "Cost-threshold", "all_col": "All-COL",
    "gbm_static": "GBM (static)", "bandit_lints": "Bandit (LinTS)", "rl_dqn": "RL (DQN)",
}
_ORDER = list(METHOD_LABELS)                                     # все известные методы
EXCLUDED_FROM_PLOTS = frozenset({"all_col"})                     # что не рисуем ни на одном графике
PLOT_ORDER = [m for m in _ORDER if m not in EXCLUDED_FROM_PLOTS]  # методы для графиков "по всем"
COLORS = dict(zip(METHOD_LABELS.values(), sns.color_palette("tab10", len(METHOD_LABELS))))  # цвет на метод
MIN_PHASE_LABEL_FRACTION = 0.02                                  # минимальная доля эпизода для подписи фазы
OUTLIER_RUN_MULTIPLIER = 2.0                                     # прогон аномален, если > 2 x медианы своего метода


def _plottable(methods):
    """Оставить только известные, не исключённые методы, сохранив порядок."""
    keep = [m for m in methods if m in METHOD_LABELS and m not in EXCLUDED_FROM_PLOTS]
    skipped = [m for m in methods if m not in keep]               # что отбросили (для журнала)
    if skipped:
        log.info("Методы не рисуются: %s", skipped)
    return keep


def _resolve(summary, methods):
    """Методы подмножества, которые есть в данных и подлежат рисованию."""
    present = set(summary["method"])                             # методы, реально присутствующие в CSV
    keep = [m for m in _plottable(methods) if m in present]
    if not keep:
        log.warning("После фильтрации не осталось методов для графика")
    return keep


def _fname(base, subset):
    """Имя файла с суффиксом подмножества (для 'all' - без суффикса)."""
    return f"{base}.png" if subset == "all" else f"{base}__{subset}.png"


def _ci95(x):
    """Полуширина 95 % ДИ среднего по t-распределению."""
    n = len(x)                                                   # число прогонов
    if n < 2:                                                    # для интервала нужно минимум два значения
        return 0.0
    return float(sps.t.ppf(0.975, n - 1) * np.std(x, ddof=1) / np.sqrt(n))  # t * SE


def _build_phase_style(cfg):
    """Короткие коды, цвета и полные названия фаз нагрузки."""
    phases_cfg = cfg.get("workload", {}).get("phases") or DEFAULT_PHASES  # фазы из конфига либо дефолт
    palette = sns.color_palette("Set2", len(phases_cfg))         # палитра на число фаз
    codes = {p["name"]: f"Тип {i + 1}" for i, p in enumerate(phases_cfg)}  # короткий код фазы
    descriptions = {p["name"]: p.get("label_ru", p["name"]) for p in phases_cfg}  # полное название
    colors = {p["name"]: palette[i] for i, p in enumerate(phases_cfg)}  # цвет фазы
    return codes, colors, descriptions                           # три словаря


def _annotate_phase_zones(ax, phases, codes, colors):
    """Закрасить фон по фазам и подписать их кодами сверху."""
    change_points = np.where(phases[1:] != phases[:-1])[0] + 1   # индексы смены фазы
    bounds = [0] + list(change_points) + [len(phases)]           # границы зон
    total = len(phases)                                          # длина измеряемого окна
    for start, end in zip(bounds[:-1], bounds[1:]):              # по каждой зоне
        phase = phases[start]                                    # имя фазы в зоне
        ax.axvspan(start, end, color=colors.get(phase, "#EEEEEE"), alpha=0.18, zorder=0)  # фон зоны
        if (end - start) / total >= MIN_PHASE_LABEL_FRACTION:    # подпись только у длинных зон
            ax.text((start + end) / 2, 1.02, codes.get(phase, phase), transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8)
    for cp in change_points:                                     # границы фаз
        ax.axvline(cp, color="grey", ls="--", lw=0.7, zorder=1)  # пунктирная линия


def _add_phase_legend(ax, codes, descriptions, colors):
    """Легенда расшифровки кодов фаз под графиком."""
    handles = [mpatches.Patch(facecolor=colors[n], alpha=0.5, label=f"{codes[n]} - {descriptions[n]}")
               for n in codes]                                   # заплатка на каждую фазу
    ax.legend(handles=handles, title="Периоды нагрузки", loc="upper center", bbox_to_anchor=(0.5, -0.14),
              ncol=min(len(handles), 4), fontsize=8, title_fontsize=9, frameon=True)


def _degradation_windows(cfg):
    """Окна запланированной деградации в координатах ИЗМЕРЯЕМОГО окна (за вычетом прогрева)."""
    warm = int(cfg["workload"].get("warmup_queries", 0))         # длина прогрева
    n_meas = int(cfg["workload"]["n_queries"]) - warm            # длина измеряемой части
    d = cfg["degradation"]                                       # секция деградации
    if not d["enabled"]:                                         # сценарий выключен
        return []
    wins = []
    for ev in [d] + list(d.get("extra", [])):                    # основное и дополнительные события
        s, e = ev["start_query"] - warm, ev["end_query"] - warm  # перевод в координаты трассы
        if e <= 0 or s >= n_meas:                                # событие целиком вне измеряемого окна
            continue
        wins.append((max(s, 0), min(e, n_meas), f"Деградация узла {ev['engine']}#{ev['node_idx']}"))
    return wins


def _decorate_time_axis(ax, cfg, rdir, title, ylabel):
    """Оформление графиков по времени: фазы, окна деградации, легенды, сетка."""
    phases = np.load(os.path.join(rdir, "trace_phases.npy"), allow_pickle=True)  # трасса фаз (первое повторение (seed 2000))
    codes, colors, descriptions = _build_phase_style(cfg)         # стили фаз
    _annotate_phase_zones(ax, phases, codes, colors)              # фон по фазам
    for s, e, label in _degradation_windows(cfg):                 # красные окна деградации
        ax.axvspan(s, e, color="red", alpha=0.15, label=label, zorder=1)
    ax.set_title(title, pad=45)                                   # заголовок с отступом под подписи фаз
    ax.set_xlabel("Номер запроса в измеряемом окне")              # ось X
    ax.set_ylabel(ylabel)                                        # ось Y
    first = ax.legend(ncol=2, fontsize=9, loc="upper left")       # легенда методов
    ax.add_artist(first)                                          # закрепляем, чтобы вторая её не стёрла
    _add_phase_legend(ax, codes, descriptions, colors)            # легенда фаз
    ax.grid(True, zorder=0)                                       # сетка на фоне


def _bar_with_ci(summary, column, ylabel, title, path, methods, log_scale=False, scale=1.0):
    """Столбцы 'среднее по прогонам + 95 % ДИ' по стратегиям."""
    keys = _resolve(summary, methods)                             # какие методы рисовать
    if not keys:
        return
    n_runs = summary["run_id"].nunique()                          # число прогонов
    means, errs = [], []
    for k in keys:                                                # по каждому методу
        v = summary.loc[summary.method == k, column].to_numpy(float) * scale  # значения по прогонам
        means.append(v.mean())                                    # среднее
        errs.append(_ci95(v))                                     # полуширина ДИ
    labels = [METHOD_LABELS[k] for k in keys]                     # подписи
    plt.figure(figsize=(10, 6))                                   # новая фигура
    x = np.arange(len(keys))                                      # позиции столбцов
    plt.bar(x, means, yerr=errs, capsize=5, color=[COLORS[l] for l in labels])  # столбцы с усами
    plt.xticks(x, labels, rotation=45)                            # подписи оси X
    if log_scale:                                                 # логарифмическая шкала по запросу
        plt.yscale("log")
        plt.gca().yaxis.set_major_formatter(plt.ScalarFormatter())  # обычные числа вместо 10^x
        ylabel += " (лог. шкала)"
    plt.ylabel(ylabel)                                            # подпись оси Y
    plt.title(f"{title}\n(среднее по прогонам, 95% ДИ, n = {n_runs} прогонов)")  # заголовок с n
    plt.tight_layout()                                            # убрать лишние поля
    plt.savefig(path, dpi=DPI)                                    # сохранить
    plt.close()                                                   # освободить память


def plot_boxplot(summary, methods, path, log_scale=False):
    """Разброс среднего времени отклика по прогонам."""
    keys = _resolve(summary, methods)                             # методы для графика
    if not keys:
        return
    labels = [METHOD_LABELS[k] for k in keys]                     # подписи
    df = summary[summary["method"].isin(keys)].copy()             # только нужные строки
    df["strategy"] = df["method"].map(METHOD_LABELS)              # человекочитаемое имя
    plt.figure(figsize=(10, 6))                                   # фигура
    sns.boxplot(data=df, x="strategy", y="mean_latency_ms", order=labels, hue="strategy",
                palette=COLORS, legend=False)                     # боксплоты
    ylabel = "Среднее время отклика за прогон (мс)"               # подпись оси Y
    if log_scale:                                                 # логарифмическая шкала по запросу
        plt.yscale("log")
        plt.gca().yaxis.set_major_formatter(plt.ScalarFormatter())
        ylabel += " (лог. шкала)"
    plt.title(f"Разброс среднего времени отклика по прогонам (n = {summary['run_id'].nunique()})")
    plt.ylabel(ylabel)                                            # ось Y
    plt.xticks(rotation=45)                                       # наклон подписей
    plt.tight_layout()                                            # поля
    plt.savefig(path, dpi=DPI)                                    # сохранить
    plt.close()


def plot_sla_share(sla, methods, path):
    """Доля запросов в пределах SLA (суммарно по прогонам)."""
    keys = [m for m in _plottable(methods) if m in sla.index]      # методы, которые есть в счётах SLA
    if not keys:
        return
    labels = [METHOD_LABELS[k] for k in keys]                     # подписи
    shares = [sla.loc[k, "k_under_sla"] / sla.loc[k, "n_total"] for k in keys]  # доля успешных
    plt.figure(figsize=(10, 6))                                   # фигура
    plt.bar(np.arange(len(keys)), shares, color=[COLORS[l] for l in labels])  # столбцы
    plt.xticks(np.arange(len(keys)), labels, rotation=45)         # подписи
    plt.ylabel("Доля запросов в пределах SLA (200 мс)")           # ось Y
    plt.title("Соблюдение SLA по стратегиям (все прогоны вместе)")
    plt.tight_layout()
    plt.savefig(path, dpi=DPI)
    plt.close()


def plot_anomalous_runs(summary, methods, path):
    """Число аномальных прогонов (mean_latency > 2 x медианы метода) и CV среднего времени отклика."""
    keys = _resolve(summary, methods)                             # методы для графика
    if not keys:
        return
    labels = [METHOD_LABELS[k] for k in keys]                     # подписи
    counts, cvs = [], []
    for k in keys:                                                # по каждому методу
        v = summary.loc[summary.method == k, "mean_latency_ms"].to_numpy(float)  # значения по прогонам
        counts.append(int((v > OUTLIER_RUN_MULTIPLIER * np.median(v)).sum()))    # число выбросов
        cvs.append(100 * v.std(ddof=1) / v.mean())                # коэффициент вариации, %
    plt.figure(figsize=(10, 6))                                   # фигура
    bars = plt.bar(np.arange(len(keys)), counts, color=[COLORS[l] for l in labels])  # столбцы
    for bar, cv in zip(bars, cvs):                                # подпись CV над каждым столбцом
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2, f"CV={cv:.1f}%",
                 ha="center", va="bottom", fontsize=8)
    plt.xticks(np.arange(len(keys)), labels, rotation=45)         # подписи
    plt.ylabel(f"Число аномальных прогонов (> {OUTLIER_RUN_MULTIPLIER:.0f}x медианы метода), "
               f"из {summary['run_id'].nunique()}")               # ось Y
    plt.title("Устойчивость методов по прогонам")
    plt.tight_layout()
    plt.savefig(path, dpi=DPI)
    plt.close()


def plot_node_usage(node_usage, methods, path):
    """Доля запросов, направленных на каждый узел, по стратегиям."""
    present = set(node_usage["method"])                           # методы, которые есть в файле
    keys = [m for m in _plottable(methods) if m in present]        # методы для графика
    if not keys:
        return
    labels = [METHOD_LABELS[k] for k in keys]                     # подписи
    df = node_usage[node_usage["method"].isin(keys)].copy()       # только нужные строки
    df["strategy"] = df["method"].map(METHOD_LABELS)              # человекочитаемое имя
    pivot = df.pivot(index="strategy", columns="node_id", values="count").fillna(0).reindex(labels)
    shares = pivot.div(pivot.sum(axis=1), axis=0)                 # счётчики -> доли по строке

    def sort_key(c):
        """Ключ сортировки узлов: сначала кластер (row/col), затем номер."""
        parts = c.split("_")
        return (parts[0], int(parts[1])) if len(parts) > 1 and parts[1].isdigit() else ("zz", 0)

    cols = sorted(shares.columns, key=sort_key)                   # сортированный список узлов
    row_c = [c for c in cols if c.startswith("row_")]             # ROW-узлы
    col_c = [c for c in cols if c.startswith("col_")]             # COL-узлы
    other = [c for c in cols if c not in row_c and c not in col_c]  # прочие (timeout, admission_rejected)
    cmap = dict(list(zip(row_c, sns.color_palette("Blues", max(len(row_c), 1))[::-1]))
                + list(zip(col_c, sns.color_palette("Oranges", max(len(col_c), 1))[::-1]))
                + list(zip(other, sns.color_palette("Greys", max(len(other), 1)))))  # цвет на узел
    width = 0.8 / max(len(cols), 1)                               # ширина одного столбца
    plt.figure(figsize=(max(12, 1.1 * len(cols) + 6), 6))         # ширина фигуры зависит от числа узлов
    for j, nid in enumerate(cols):                                # по каждому узлу
        plt.bar(np.arange(len(labels)) + j * width, shares[nid].values, width=width, label=nid, color=cmap[nid])
    plt.xticks(np.arange(len(labels)) + width * (len(cols) - 1) / 2, labels, rotation=45)  # центрируем группы
    plt.ylabel("Доля запросов, направленных на узел")             # ось Y
    plt.title("Частота использования узлов (ROW - синие, COL - оранжевые)")
    plt.legend(title="Узел", ncol=min(len(cols), 6), bbox_to_anchor=(1.02, 1), loc="upper left")  # легенда справа
    plt.tight_layout()
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close()


def plot_rolling(cfg, rdir, prefix, methods, path, title, ylabel, window=500):
    """Скользящее среднее трассы (latency или reward) для выбранных методов."""
    keys = _plottable(methods)                                    # методы, которые можно рисовать
    fig, ax = plt.subplots(figsize=(14, 7))                       # фигура
    drawn = 0                                                     # сколько кривых нарисовано
    for key in keys:                                              # по каждому методу
        f = os.path.join(rdir, f"trace_{prefix}_{key}.npy")       # путь к трассе
        if not os.path.exists(f):                                 # трассы нет (метод не запускался в прогоне #0)
            log.warning("Нет трассы %s - метод пропущен", f)
            continue
        label = METHOD_LABELS[key]                                # подпись
        series = pd.Series(np.load(f)).rolling(window, min_periods=1).mean()  # скользящее среднее
        ax.plot(series.index, series, label=label, linewidth=2, color=COLORS[label], zorder=2)  # кривая
        drawn += 1
    if drawn:                                                    # если есть что показывать
        _decorate_time_axis(ax, cfg, rdir, f"{title} (окно {window} запросов, первое повторение (seed 2000))", ylabel)
        plt.tight_layout()
        plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close()


def plot_epsilon(cfg, rdir, path):
    """Динамика эпсилон RL-агента."""
    f = os.path.join(rdir, "trace_epsilon_rl_dqn.npy")            # трасса эпсилон
    if not os.path.exists(f):                                    # трассы нет
        log.warning("Нет трассы эпсилон")
        return
    fig, ax = plt.subplots(figsize=(14, 6))                       # фигура
    ax.plot(np.load(f), color=COLORS[METHOD_LABELS["rl_dqn"]], linewidth=1.5, label="epsilon (RL DQN)", zorder=2)
    _decorate_time_axis(ax, cfg, rdir, "Динамика интенсивности разведки (epsilon) RL-агента, первое повторение (seed 2000)", "epsilon")
    plt.tight_layout()
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close()


def plot_latency_distribution(rdir, methods, path, bins=80):
    """Эмпирическое распределение задержки (первое повторение (seed 2000)) против нормальной аппроксимации; линии P50/P95/P99."""
    keys = [m for m in _plottable(methods)
            if os.path.exists(os.path.join(rdir, f"trace_latency_{m}.npy"))]  # только методы с трассой
    if not keys:
        return
    ncols = min(3, len(keys))                                    # столбцов в сетке
    nrows = int(np.ceil(len(keys) / ncols))                      # строк в сетке
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows), squeeze=False)
    flat = axes.flatten()                                        # плоский список осей
    for ax, key in zip(flat, keys):                              # по каждой панели
        label = METHOD_LABELS[key]                               # подпись
        lat = np.load(os.path.join(rdir, f"trace_latency_{key}.npy"))  # трасса задержки
        mu, sigma = lat.mean(), lat.std(ddof=1)                  # моменты распределения
        p50, p95, p99, p999 = np.percentile(lat, [50, 95, 99, 99.9])  # квантили
        grid = np.linspace(0, p999, 400)                         # сетка для нормальной кривой
        ax.hist(lat[lat <= p999], bins=bins, density=True, color=COLORS[label], alpha=0.55,
                edgecolor="white", linewidth=0.3, label="Наблюдаемое распределение")  # гистограмма
        ax.plot(grid, sps.norm.pdf(grid, mu, sigma), color="black", ls="--", lw=1.5,
                label=f"Норм. аппроксимация N({mu:.1f}, {sigma:.1f}²)")  # нормальная кривая для сравнения
        for p, name, ls in [(p50, "P50", ":"), (p95, "P95", "--"), (p99, "P99", "-")]:  # линии квантилей
            ax.axvline(p, color="firebrick", ls=ls, lw=1.2)
            ax.text(p, ax.get_ylim()[1] * 0.95, name, color="firebrick", fontsize=8,
                    ha="left", va="top", rotation=90)
        ax.set_title(f"{label}\nасимметрия = {float(sps.skew(lat)):.2f} (0 = симметричное)", fontsize=10)
        ax.set_xlabel("Задержка, мс (ось обрезана на 99,9-м перцентиле)")  # ось X
        ax.set_ylabel("Плотность")                               # ось Y
        ax.legend(fontsize=7, loc="upper right")                 # легенда панели
    for ax in flat[len(keys):]:                                  # пустые ячейки сетки скрываем
        ax.axis("off")
    fig.suptitle("Распределение задержки (первое повторение (seed 2000)) и нормальная аппроксимация", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close()


def main():
    """Построить все графики для всех подмножеств стратегий из конфига."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()
    rdir = args.results_dir                                      # папка результатов
    out = os.path.join(rdir, "figures")                          # папка графиков
    os.makedirs(out, exist_ok=True)                              # создаём при необходимости
    with open(args.config, encoding="utf-8") as f:               # конфиг нужен для фаз и деградации
        cfg = yaml.safe_load(f)
    summary = pd.read_csv(os.path.join(rdir, "episode_summary.csv"))       # метрики по прогонам
    sla = pd.read_csv(os.path.join(rdir, "sla_counts.csv")).set_index("method")  # счётчики SLA
    usage = pd.read_csv(os.path.join(rdir, "node_usage.csv"))              # частота использования узлов
    subsets = cfg.get("plots", {}).get("subsets") or {"all": list(_ORDER)}  # подмножества из конфига

    for name, methods in subsets.items():                        # графики по подмножествам
        methods = _plottable(methods)                            # отбрасываем all_col и неизвестные методы
        if not methods:                                          # подмножество пусто после фильтрации
            log.warning("Подмножество '%s' пустое после фильтрации - пропущено", name)
            continue
        p = lambda base: os.path.join(out, _fname(base, name))   # путь с суффиксом подмножества
        _bar_with_ci(summary, "mean_latency_ms", "Среднее время отклика (мс)",
                     "Среднее время отклика по стратегиям", p("mean_latency"), methods)  # столбцы: среднее
        _bar_with_ci(summary, "catastrophic_rate_abs", "Доля запросов с задержкой > 2000 мс, %",
                     "Доля катастрофических решений (порог 2000 мс)",
                     p("catastrophic_rate_abs"), methods, scale=100.0)  # столбцы: доля > 2000 мс
        _bar_with_ci(summary, "mean_network_ms", "Средняя сетевая задержка (мс)",
                     "Сетевая задержка выбранного узла", p("network_latency"), methods)  # столбцы: сеть
        _bar_with_ci(summary, "mean_processing_ms", "Среднее время обработки на узле (мс)",
                     "Время обработки на узле без сети", p("processing_time"), methods)  # столбцы: обработка
        plot_boxplot(summary, methods, p("latency_boxplot"))     # боксплот по прогонам
        plot_node_usage(usage, methods, p("node_usage"))         # использование узлов
        plot_rolling(cfg, rdir, "latency", methods, p("drift_adaptation"),
                     "Динамика задержки при дрейфе нагрузки", "Задержка, мс (скользящее среднее)")
        plot_rolling(cfg, rdir, "reward", methods, p("reward_dynamics"),
                     "Динамика мгновенной награды", "Награда (скользящее среднее)")

    _bar_with_ci(summary, "mean_latency_ms", "Среднее время отклика (мс)", "Среднее время отклика по стратегиям",
                 os.path.join(out, "mean_latency_log.png"), PLOT_ORDER, log_scale=True)  # лог-версия по всем
    plot_boxplot(summary, PLOT_ORDER, os.path.join(out, "latency_boxplot_log.png"), log_scale=True)
    plot_sla_share(sla, PLOT_ORDER, os.path.join(out, "sla_share.png"))  # доля запросов в пределах SLA
    plot_anomalous_runs(summary, PLOT_ORDER, os.path.join(out, "anomalous_runs.png"))  # устойчивость
    plot_epsilon(cfg, rdir, os.path.join(out, "epsilon_curve.png"))  # динамика эпсилон
    plot_latency_distribution(rdir, PLOT_ORDER, os.path.join(out, "latency_distribution.png"))  # распределения
    log.info("Графики сохранены в %s (all_col в графики не включается)", out)


if __name__ == "__main__":
    main()