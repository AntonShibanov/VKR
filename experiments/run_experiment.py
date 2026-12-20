# experiments/run_experiment.py
"""
run_experiment.py
Главный скрипт эксперимента: строит среду и семь стратегий маршрутизации, прогоняет n_runs
независимых эпизодов и сохраняет метрики и трассы в <out-dir>/.

Прогоны (seed) выполняются параллельно в нескольких процессах (по умолчанию 4). В каждом процессе
torch и библиотеки линейной алгебры работают в один поток, поэтому результат не зависит от числа
процессов: --workers 1 и --workers 4 дают побитово одинаковые episode_summary.csv.

Каждый завершённый seed сохраняется в <out-dir>/_parts/seed_<seed>.json; итоговые CSV
пересобираются из этих файлов после каждого seed. При --resume уже посчитанные seed пропускаются
(конфиг в файле seed обязан совпадать с текущим).

Запуск из корня проекта:
    python -m experiments.run_experiment
    python -m experiments.run_experiment --out-dir results --workers 4
    python -m experiments.run_experiment --out-dir results --resume
    python -m experiments.run_experiment --n-runs 2 --seed0 2000 --out-dir results_check
    python -m experiments.run_experiment --methods cost_threshold rl_dqn
"""
from __future__ import annotations

import os                                                        # переменные окружения ДО импорта numpy

# Один поток для BLAS/OpenMP в этом процессе и во всех дочерних (spawn наследует окружение).
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse                                                  # параметры командной строки
import csv                                                       # запись таблиц результатов
import glob                                                      # поиск файлов готовых seed
import json                                                      # метаданные и файлы seed
import logging                                                   # журнал вместо print
import math                                                      # exp для порога защитного правила
import platform                                                  # версия Python
import sys                                                       # аргументы запуска
import time                                                      # длительность прогона seed
import traceback                                                 # текст ошибки из процесса
from concurrent.futures import ProcessPoolExecutor, as_completed  # параллельный запуск по seed
from importlib.metadata import version                           # версии библиотек

import numpy as np                                               # массивы и трассы
import yaml                                                      # чтение config.yaml

from src.bandit import LinTSRouter                               # контекстуальный бандит
from src.baselines import AllColRouter, CostThresholdRouter, HashRouter, RoundRobinRouter  # эвристики
from src.dqn_agent import DQNRouter                              # RL-агент
from src.environment import COL, ROW, STATE_DIM, HybridDBEnv     # среда
from src.gbm_router import GBMRouter                             # статическая ML-модель
from src.metrics import compute_metrics, extra_metrics           # метрики эпизода
from src.offline_logs import build_bandit_log, build_oracle_log  # офлайн-логи
from src.workload import WorkloadGenerator, intensity_profile    # генератор нагрузки и профиль интенсивности

log = logging.getLogger(__name__)
CONFIG_PATH = "configs/config.yaml"                              # путь к конфигу
DEFAULT_WORKERS = 4                                              # число процессов по умолчанию


def load_config(path=CONFIG_PATH):
    """Прочитать конфиг (файл закрывается сразу)."""
    with open(path, encoding="utf-8") as f:                      # открываем в utf-8
        return yaml.safe_load(f)


CFG = load_config()                                              # глобальный конфиг (его импортируют другие скрипты)
ONLINE_METHODS = {"bandit_lints", "rl_dqn"}                      # методы, которые дообучаются во время эпизода
ALL_METHODS = ["round_robin", "hash", "cost_threshold", "all_col", "gbm_static", "bandit_lints", "rl_dqn"]  # порядок методов


def set_single_thread():
    """Один поток torch в текущем процессе: результат не зависит от числа ядер и процессов."""
    import torch                                                 # импорт здесь: нужен и в дочерних процессах
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)                         # можно вызвать только один раз за процесс
    except RuntimeError:
        pass


def cost_threshold_value(cfg):
    """Порог cost-threshold из конфига (baselines.cost_threshold); без него - явная ошибка."""
    try:
        return float(cfg["baselines"]["cost_threshold"])         # порог стоимости
    except KeyError as e:
        raise KeyError("В конфиге нет baselines.cost_threshold") from e


def tail_shield_threshold(cfg):
    """Порог защитного правила exp(mu + k * sigma) для аналитики - та же формула, что у DQN."""
    p = cfg["workload"]["cost_distributions"]["analytic"]
    k = cfg["dqn"].get("tail_shield_sigma_mult", 2.5)
    return math.exp(p["mu"] + k * p["sigma"])


def offline_env_kwargs(cfg):
    """Параметры офлайн-среды: топология из конфига и ТЕ ЖЕ веса награды, что в онлайн-эпизоде."""
    return {**cfg["nodes"], "reward_weights": cfg.get("reward")}


class ShieldedRouter:
    """Защитное правило поверх любой стратегии: аналитика с cost выше порога -> COL.

    Внутренняя стратегия всегда вызывается (её route() запоминает контекст), а при обучении
    получает действие, которое реально исполнено, и наблюдённую награду - как RL-агент,
    у которого переходы правила тоже попадают в буфер.
    """

    def __init__(self, inner, threshold):
        self.inner = inner                                       # исходный маршрутизатор
        self.threshold = threshold                               # порог cost для аналитики

    def route(self, query, env, valid_actions):
        action = self.inner.route(query, env, valid_actions)     # решение внутренней стратегии
        if query.qtype == "analytic" and query.cost > self.threshold and COL in valid_actions:
            return COL                                           # правило перехватывает решение
        return action

    def __getattr__(self, name):                                 # update/observe/last_eps - у внутренней стратегии
        return getattr(self.inner, name)


def _make_workload(n_queries, seed, cfg, drift_enabled):
    """Поток запросов с фазами и распределениями стоимости из конфига."""
    wl = cfg["workload"]                                         # секция нагрузки
    return WorkloadGenerator(n_queries, seed=seed, drift_enabled=drift_enabled,
                             phases=wl.get("phases"),
                             cost_distributions=wl.get("cost_distributions")).generate()


def _make_env(seed, cfg):
    """Новая среда с топологией из конфига и всеми запланированными событиями деградации."""
    env = HybridDBEnv(seed=seed, reward_weights=cfg.get("reward"), **cfg["nodes"])  # среда
    d = cfg["degradation"]                                       # секция деградации
    if d["enabled"]:                                             # сценарий включён
        events = [d] + list(d.get("extra", []))                  # основное событие + дополнительные
        for ev in events:                                        # регистрируем каждое событие
            engine = ROW if ev["engine"] == "row" else COL       # имя движка -> код
            env.schedule_degradation(engine, ev["node_idx"], ev["start_query"], ev["end_query"],
                                     health_factor=ev.get("health_factor", 1.0),
                                     is_down=ev.get("is_down", False),
                                     ramp_queries=ev.get("ramp_queries", 0))
    return env


def run_episode(router, seed, cfg, online_learn=False, external_thresholds=None,
                warmup_queries=0, progress_every=20000, progress_label=""):
    """Прогнать один эпизод (n_queries запросов) для одной стратегии.

    Весь поток (прогрев + измеряемая часть) идёт через ОДНУ непрерывную среду; онлайн-методы
    обучаются на каждом шаге, включая прогрев. В метрики и трассы попадают только шаги после прогрева.
    """
    env = _make_env(seed, cfg)                                   # среда эпизода
    if external_thresholds is not None:                          # общий профиль порога награды
        env.set_external_thresholds(external_thresholds)
    queries, phases = _make_workload(cfg["workload"]["n_queries"], seed, cfg,
                                     bool(cfg["workload"].get("drift_enabled", 1)))  # единый поток запросов
    env.set_intensity_profile(intensity_profile(cfg["workload"].get("phases"), phases))  # интенсивность по фазам
    total = len(queries)                                         # длина эпизода
    latencies, imbalances, node_ids, network_ms, processing_ms = [], [], [], [], []  # накопители (измеряемая часть)
    rewards, epsilons = [], []                                   # награды и эпсилон (измеряемая часть)
    for i, q in enumerate(queries):                              # по всем запросам, включая прогрев
        if progress_every and (i % progress_every == 0):         # периодический индикатор
            log.info("[%s] шаг %d/%d (%s)", progress_label, i, total,
                     "warmup" if i < warmup_queries else "measured")
        valid = env.valid_actions(q)                             # допустимые действия
        a = router.route(q, env, valid)                          # решение маршрутизатора
        current_eps = getattr(router, "last_eps", np.nan)        # эпсилон до step() (если есть у метода)
        lat, r, imb, info = env.step(q, a)                       # шаг среды
        if i >= warmup_queries:                                  # запись только после прогрева
            latencies.append(lat)
            imbalances.append(imb)
            rewards.append(r)
            node_ids.append(info["node_id"])
            network_ms.append(info["network_ms"])
            processing_ms.append(info["processing_ms"])
            epsilons.append(current_eps)
        if online_learn:                                         # онлайн-обучение на каждом шаге
            next_q = queries[i + 1] if i + 1 < len(queries) else q  # следующий запрос
            if hasattr(router, "update"):                        # бандит
                router.update(q, env, a, r)
            if hasattr(router, "observe"):                       # RL-агент
                router.observe(a, r, lat, next_q, env)
    recorded_phases = phases[warmup_queries:] if warmup_queries > 0 else phases  # фазы только измеряемой части
    return latencies, recorded_phases, imbalances, node_ids, network_ms, processing_ms, rewards, epsilons


def make_routers(cfg, offline_transitions, bandit_log, seed, methods=None):
    """По одному экземпляру каждой стратегии для данного прогона (methods - подмножество или все)."""
    threshold = cost_threshold_value(cfg)                        # порог cost-threshold из конфига
    d = cfg["dqn"]                                               # гиперпараметры DQN
    bandit_X, bandit_actions, bandit_latencies = bandit_log      # офлайн-лог бандита
    gbm = GBMRouter()                                            # статическая модель
    gbm.fit(bandit_X, bandit_actions, bandit_latencies)          # обучаем на офлайн-логе
    dqn = DQNRouter(dim=STATE_DIM, gamma=d["gamma"], lr=d["lr"],
                    eps_base=d["eps_base"], eps_drift=d["eps_drift"], eps_start=d["eps_start"],
                    eps_decay_steps=d["eps_decay_steps"], target_sync_every=d["target_sync_every"],
                    buffer_size=d["buffer_size"], batch_size=d["batch_size"],
                    hidden_size=d["hidden_size"], n_hidden_layers=d["n_hidden_layers"],
                    safety_enabled=bool(d["safety_enabled"]),
                    drift_exploration_enabled=bool(d.get("drift_exploration_enabled", True)),
                    grad_steps_per_update=d["grad_steps_per_update"],
                    train_interval=d.get("train_interval", 5),
                    per_alpha=d["per_alpha"], per_beta_start=d["per_beta_start"],
                    per_beta_frames=d["per_beta_frames"], per_eps=d["per_eps"],
                    tail_shield_enabled=bool(d.get("tail_shield_enabled", True)),
                    tail_shield_sigma_mult=d.get("tail_shield_sigma_mult", 2.5),
                    cost_distributions=cfg["workload"]["cost_distributions"],
                    fallback=CostThresholdRouter(threshold=threshold),  # резерв с тем же порогом, что у бейзлайна
                    seed=seed)
    if bool(d.get("pretrain_enabled", False)):                   # офлайн-претрейн (по умолчанию выключен)
        dqn.pretrain(offline_transitions, grad_steps=d["pretrain_grad_steps"])
    routers = {
        "round_robin": RoundRobinRouter(),
        "hash": HashRouter(),
        "cost_threshold": CostThresholdRouter(threshold=threshold),
        "all_col": AllColRouter(),                               # контрольная стратегия: всё нестрогое на COL
        "gbm_static": gbm,
        "bandit_lints": LinTSRouter(dim=STATE_DIM, alpha=cfg["bandit"]["alpha"], seed=seed),
        "rl_dqn": dqn,
    }
    if methods is None:                                          # подмножество не задано - все методы
        return routers
    unknown = set(methods) - set(routers)                        # проверка опечаток
    if unknown:
        raise ValueError(f"Неизвестные методы: {sorted(unknown)}; доступны {list(routers)}")
    return {k: routers[k] for k in ALL_METHODS if k in methods}  # сохраняем порядок ALL_METHODS


def build_reference_thresholds(seed, cfg):
    """Общий профиль адаптивного порога награды по поведению cost-threshold на полном потоке.

    Длина профиля = n_queries (включая прогрев), чтобы совпадать с максимальным env._t.
    Среда настраивается так же, как в run_episode (включая профиль интенсивности).
    """
    ref_env = _make_env(seed, cfg)                               # отдельная среда
    ref_router = CostThresholdRouter(threshold=cost_threshold_value(cfg))  # нейтральная эвристика
    queries, phases = _make_workload(cfg["workload"]["n_queries"], seed, cfg,
                                     bool(cfg["workload"].get("drift_enabled", 1)))  # тот же поток (тот же seed)
    ref_env.set_intensity_profile(intensity_profile(cfg["workload"].get("phases"), phases))
    thresholds = []                                              # значения порога по шагам
    for q in queries:                                            # по всем запросам
        a = ref_router.route(q, ref_env, ref_env.valid_actions(q))
        _, _, _, info = ref_env.step(q, a)
        thresholds.append(info["adaptive_threshold_ms"])
    return np.array(thresholds)


def prepare_seed(seed, cfg, need_oracle):
    """Общие для всех стратегий данные seed: профиль порога награды, офлайн-логи, измеряемые запросы."""
    ref = build_reference_thresholds(seed, cfg)                  # ОДИН профиль порога награды на seed
    offline_q, _ = _make_workload(cfg["offline"]["n_offline_queries"], seed, cfg,
                                  drift_enabled=False)           # офлайн-поток: первая фаза, без дрейфа
    env_kwargs = offline_env_kwargs(cfg)                         # те же веса награды, что в онлайне
    oracle = build_oracle_log(offline_q, seed=seed, env_kwargs=env_kwargs) if need_oracle else []
    if need_oracle and len(oracle) != len(offline_q):            # проверка полноты оракульного лога
        raise RuntimeError(f"оракульных переходов {len(oracle)} вместо {len(offline_q)}")
    bandit_log = build_bandit_log(offline_q, seed=seed, env_kwargs=env_kwargs,
                                  bandit_alpha=cfg["bandit"]["alpha"])  # лог бандита для GBM
    queries, _ = _make_workload(cfg["workload"]["n_queries"], seed, cfg,
                                bool(cfg["workload"].get("drift_enabled", 1)))  # тот же поток, что в run_episode
    warmup = int(cfg["workload"].get("warmup_queries", 0))
    return ref, oracle, bandit_log, queries[warmup:]


def run_methods_on_seed(cfg, seed, run_id, methods, prepared, trace_dir=None,
                        wrap_shield=False, extra_fields=None, label=""):
    """Прогнать стратегии на одном seed. Возвращает (строки метрик, node_usage, sla_counts).

    prepared = результат prepare_seed. trace_dir - куда писать trace_*.npy (None - не писать).
    wrap_shield - добавить защитное правило поверх каждой стратегии (метка метода '<имя>+shield').
    """
    ref, oracle, bandit_log, measured_q = prepared
    warmup = int(cfg["workload"].get("warmup_queries", 0))
    tail_thr = tail_shield_threshold(cfg)                        # 6311 при sigma = 2,1
    routers = make_routers(cfg, oracle, bandit_log, seed, methods)
    rows, usage_all, sla_all = [], {}, {}
    for method, router in routers.items():                       # по каждой стратегии
        name = method
        if wrap_shield:                                          # правило поверх стратегии
            router, name = ShieldedRouter(router, tail_thr), f"{method}+shield"
        lat, phases, imb, node_ids, net_ms, proc_ms, rewards, eps = run_episode(
            router, seed, cfg, online_learn=method in ONLINE_METHODS,
            external_thresholds=ref, warmup_queries=warmup, progress_every=50000,
            progress_label=f"{label} seed {seed} | {name}")
        m = compute_metrics(lat, cfg["sla_ms"])                  # метрики только измеряемой части
        m.update(extra_metrics(lat, phases, measured_q, tail_thr))  # по фазам и по хвосту аналитики
        m.update({"method": name, "run_id": run_id, "seed": seed,
                  "mean_imbalance": float(np.mean(imb)),
                  "mean_network_ms": float(np.mean(net_ms)),
                  "mean_processing_ms": float(np.mean(proc_ms)),
                  "mean_reward": float(np.mean(rewards))})
        if extra_fields:                                         # например, имя абляции
            m.update(extra_fields)
        rows.append(m)
        sla_all[name] = [int((np.array(lat) <= cfg["sla_ms"]).sum()), len(lat)]  # счётчики SLA
        usage = usage_all.setdefault(name, {})                   # частота использования узлов
        for nid in node_ids:
            usage[nid] = usage.get(nid, 0) + 1
        if trace_dir is not None:                                # трассы (обычно только первый прогон)
            np.save(os.path.join(trace_dir, f"trace_latency_{name}.npy"), np.array(lat))
            np.save(os.path.join(trace_dir, f"trace_network_{name}.npy"), np.array(net_ms))
            np.save(os.path.join(trace_dir, f"trace_processing_{name}.npy"), np.array(proc_ms))
            np.save(os.path.join(trace_dir, f"trace_reward_{name}.npy"), np.array(rewards))
            if method == "rl_dqn":
                np.save(os.path.join(trace_dir, "trace_epsilon_rl_dqn.npy"), np.array(eps))
            np.save(os.path.join(trace_dir, "trace_phases.npy"), phases)
    return rows, usage_all, sla_all


# ---------------------------------------------------------------------------------------------
# Файлы готовых seed и итоговые CSV
# ---------------------------------------------------------------------------------------------

def _json_cfg(cfg):
    """Конфиг в каноническом JSON-виде (для сравнения при --resume)."""
    return json.loads(json.dumps(cfg, sort_keys=True, default=str))


def part_path(out_dir, seed):
    """Файл результатов одного seed."""
    return os.path.join(out_dir, "_parts", f"seed_{seed}.json")


def save_part(out_dir, seed, run_id, cfg, rows, usage, sla, elapsed_s):
    """Атомарно записать результаты одного seed (временный файл -> переименование)."""
    os.makedirs(os.path.join(out_dir, "_parts"), exist_ok=True)
    path = part_path(out_dir, seed)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "run_id": run_id, "config": _json_cfg(cfg), "rows": rows,
                   "usage": usage, "sla": sla, "elapsed_s": elapsed_s}, f, ensure_ascii=False)
    os.replace(tmp, path)                                        # файл либо целый, либо его нет


def load_parts(out_dir, seeds, cfg):
    """Прочитать готовые seed из диапазона; конфиг каждого обязан совпадать с текущим."""
    cur = _json_cfg(cfg)
    parts = {}
    for path in glob.glob(os.path.join(out_dir, "_parts", "seed_*.json")):
        with open(path, encoding="utf-8") as f:
            part = json.load(f)
        if part["seed"] not in seeds:                            # seed вне текущего диапазона
            continue
        if part["config"] != cur:                                # посчитан с другим конфигом
            raise SystemExit(f"{path}: конфиг отличается от текущего. Удалите папку _parts "
                             f"или запустите без --resume в новую папку.")
        parts[part["seed"]] = part
    return parts


def check_part_methods(parts, expected, where):
    """При --resume набор методов в каждом готовом seed обязан совпадать с текущим запуском."""
    expected = set(expected)
    for seed, part in parts.items():
        got = {r["method"] for r in part["rows"]}
        if got != expected:
            raise SystemExit(f"{where}: seed {seed} посчитан для методов {sorted(got)}, "
                             f"а сейчас заданы {sorted(expected)}. Используйте другую папку --out-dir.")


def method_order(name):
    """Порядок строк: как в ALL_METHODS, варианты '+shield' - сразу после исходного метода."""
    base = name.split("+")[0]
    idx = ALL_METHODS.index(base) if base in ALL_METHODS else len(ALL_METHODS)
    return idx, name


def aggregate_parts(parts):
    """Собрать строки, node_usage и sla_counts из файлов seed (в порядке run_id)."""
    rows, usage, sla = [], {}, {}
    for seed in sorted(parts, key=lambda s: parts[s]["run_id"]):
        part = parts[seed]
        rows.extend(sorted(part["rows"], key=lambda r: method_order(r["method"])))
        for m, u in part["usage"].items():                       # частота узлов
            dst = usage.setdefault(m, {})
            for nid, c in u.items():
                dst[nid] = dst.get(nid, 0) + c
        for m, (k, n) in part["sla"].items():                    # счётчики SLA
            dst = sla.setdefault(m, [0, 0])
            dst[0] += k
            dst[1] += n
    return rows, usage, sla


def _write_outputs(out_dir, summary_rows, sla_counts, node_usage):
    """Записать итоговые CSV (вызывается после каждого seed, чтобы сбой не терял результаты)."""
    fields = list(summary_rows[0].keys())                        # колонки: по первой строке ...
    for r in summary_rows:                                       # ... плюс все, что встретились дальше
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(os.path.join(out_dir, "episode_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary_rows)
    with open(os.path.join(out_dir, "sla_counts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "k_under_sla", "n_total"])
        for name, (k, n) in sla_counts.items():
            w.writerow([name, k, n])
    with open(os.path.join(out_dir, "node_usage.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "node_id", "count"])
        for name, usage in node_usage.items():
            for node_id, count in usage.items():
                w.writerow([name, node_id, count])


def library_versions():
    """Версии библиотек для метаданных."""
    libs = {}
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "torch", "PyYAML"):
        try:
            libs[pkg] = version(pkg)
        except Exception:                                        # пакет не найден по этому имени
            libs[pkg] = "unknown"
    return libs


def _write_meta(out_dir, cfg, n_runs, seed0, methods, workers):
    """Сохранить метаданные прогона: конфиг, сиды, версии библиотек, число процессов."""
    meta = {"argv": sys.argv, "python": platform.python_version(), "libraries": library_versions(),
            "n_runs": n_runs, "seed0": seed0, "methods": methods, "workers": workers,
            "threads_per_worker": 1, "config": cfg}
    with open(os.path.join(out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)


# ---------------------------------------------------------------------------------------------
# Процесс-исполнитель и точка входа
# ---------------------------------------------------------------------------------------------

def _run_seed_job(job):
    """Все стратегии на одном seed (верхний уровень модуля - нужно для spawn на Windows)."""
    run_id, seed, config_path, out_dir, methods = job
    set_single_thread()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    try:
        cfg = load_config(config_path)                           # конфиг читается в самом процессе
        need_oracle = bool(cfg["dqn"].get("pretrain_enabled", False))
        prepared = prepare_seed(seed, cfg, need_oracle)
        trace_dir = out_dir if run_id == 0 else None             # трассы только первого прогона
        rows, usage, sla = run_methods_on_seed(cfg, seed, run_id, methods, prepared,
                                               trace_dir=trace_dir, label=f"run {run_id + 1}")
        elapsed = time.time() - t0
        save_part(out_dir, seed, run_id, cfg, rows, usage, sla, elapsed)
        return seed, None, elapsed
    except Exception:
        return seed, traceback.format_exc(), time.time() - t0


def main():
    """Точка входа: n_runs прогонов x методы, сохранение метрик в CSV."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-runs", type=int, default=CFG["n_runs"])
    p.add_argument("--seed0", type=int, default=CFG["seed0"])
    p.add_argument("--out-dir", default="results")
    p.add_argument("--methods", nargs="+", default=None, help=f"подмножество из {ALL_METHODS}")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="процессов; 1 = последовательно")
    p.add_argument("--resume", action="store_true", help="пропустить seed, уже сохранённые в _parts")
    args = p.parse_args()
    if args.n_runs < 1 or args.workers < 1:
        raise SystemExit("n-runs и workers должны быть >= 1")
    methods = args.methods or ALL_METHODS
    unknown = set(methods) - set(ALL_METHODS)
    if unknown:
        raise SystemExit(f"Неизвестные методы: {sorted(unknown)}; доступны {ALL_METHODS}")
    set_single_thread()
    cfg, n_runs, seed0 = CFG, args.n_runs, args.seed0
    seeds = [seed0 + i for i in range(n_runs)]
    os.makedirs(args.out_dir, exist_ok=True)
    if not args.resume and glob.glob(os.path.join(args.out_dir, "_parts", "seed_*.json")):
        raise SystemExit(f"В {args.out_dir}/_parts уже есть результаты. Используйте --resume "
                         f"или другую папку --out-dir.")
    _write_meta(args.out_dir, cfg, n_runs, seed0, methods, args.workers)

    done = load_parts(args.out_dir, seeds, cfg) if args.resume else {}
    check_part_methods(done, methods, args.out_dir)
    jobs = [(i, s, CONFIG_PATH, args.out_dir, methods) for i, s in enumerate(seeds) if s not in done]
    log.info("Seed %d..%d: готово %d, к расчёту %d, процессов %d",
             seeds[0], seeds[-1], len(done), len(jobs), args.workers)

    failed = []

    def _absorb(seed, err, elapsed):
        """Учесть завершённый seed и пересобрать итоговые CSV."""
        if err:
            failed.append((seed, err))
            log.error("seed %d: ошибка\n%s", seed, err)
            return
        parts = load_parts(args.out_dir, seeds, cfg)
        rows, usage, sla = aggregate_parts(parts)
        _write_outputs(args.out_dir, rows, sla, usage)
        log.info("seed %d готов за %.1f мин; сохранено seed: %d из %d",
                 seed, elapsed / 60, len(parts), n_runs)

    if args.workers == 1:                                        # последовательный режим
        for job in jobs:
            _absorb(*_run_seed_job(job))
    else:                                                        # параллельный режим по seed
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_run_seed_job, job): job[1] for job in jobs}
            for fut in as_completed(futures):
                try:
                    _absorb(*fut.result())
                except Exception:                                # падение самого процесса
                    _absorb(futures[fut], traceback.format_exc(), 0.0)

    if done and not jobs:                                        # всё уже было посчитано
        rows, usage, sla = aggregate_parts(done)
        _write_outputs(args.out_dir, rows, sla, usage)
    if failed:
        print(f"\nОШИБКИ в {len(failed)} seed: {sorted(s for s, _ in failed)}. "
              f"Остальные сохранены; повторите запуск с --resume.")
        raise SystemExit(1)
    log.info("Готово: %d прогонов x %d методов -> %s", n_runs, len(methods), args.out_dir)


if __name__ == "__main__":
    main()
