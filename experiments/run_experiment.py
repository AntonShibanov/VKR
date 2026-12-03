# experiments/run_experiment.py
"""
run_experiment.py
Главный скрипт эксперимента: строит среду и семь стратегий маршрутизации, прогоняет n_runs
независимых эпизодов и сохраняет метрики и трассы в results/.

Запуск из корня проекта:
    python -m experiments.run_experiment
    python -m experiments.run_experiment --n-runs 5 --seed0 2000 --out-dir results_debug
    python -m experiments.run_experiment --methods cost_threshold rl_dqn
"""
from __future__ import annotations

import argparse                                                  # параметры командной строки
import csv                                                       # запись таблиц результатов
import json                                                      # метаданные прогона
import logging                                                   # журнал вместо print
import os                                                        # папка результатов
import platform                                                  # версия Python
import sys                                                       # аргументы запуска
from importlib.metadata import version                           # версии библиотек

import numpy as np                                               # массивы и трассы
import yaml                                                      # чтение config.yaml

from src.bandit import LinTSRouter                               # контекстуальный бандит
from src.baselines import AllColRouter, CostThresholdRouter, HashRouter, RoundRobinRouter  # эвристики
from src.dqn_agent import DQNRouter                              # RL-агент
from src.environment import COL, ROW, STATE_DIM, HybridDBEnv     # среда
from src.gbm_router import GBMRouter                             # статическая ML-модель
from src.metrics import compute_metrics                          # метрики эпизода
from src.offline_logs import build_bandit_log, build_oracle_log  # офлайн-логи
from src.workload import WorkloadGenerator, intensity_profile    # генератор нагрузки и профиль интенсивности

log = logging.getLogger(__name__)
CONFIG_PATH = "configs/config.yaml"                              # путь к конфигу


def load_config(path=CONFIG_PATH):
    """Прочитать конфиг (файл закрывается сразу)."""
    with open(path, encoding="utf-8") as f:                      # открываем в utf-8
        return yaml.safe_load(f)


CFG = load_config()                                              # глобальный конфиг (его импортируют другие скрипты)
ONLINE_METHODS = {"bandit_lints", "rl_dqn"}                      # методы, которые дообучаются во время эпизода
ALL_METHODS = ["round_robin", "hash", "cost_threshold", "all_col", "gbm_static", "bandit_lints", "rl_dqn"]  # порядок методов


def cost_threshold_value(cfg):
    """Порог cost-threshold из конфига (baselines.cost_threshold); без него - явная ошибка."""
    try:
        return float(cfg["baselines"]["cost_threshold"])         # порог стоимости
    except KeyError as e:
        raise KeyError("В конфиге нет baselines.cost_threshold") from e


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
        "all_col": AllColRouter(),                               # нулевой бейзлайн: всё нестрогое на COL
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


def _write_outputs(out_dir, summary_rows, sla_counts, node_usage):
    """Записать итоговые CSV (вызывается после каждого прогона, чтобы сбой не терял результаты)."""
    with open(os.path.join(out_dir, "episode_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summary_rows[0].keys())  # колонки по первой строке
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


def _write_meta(out_dir, cfg, n_runs, seed0, methods):
    """Сохранить метаданные прогона: конфиг, сиды, версии библиотек."""
    libs = {}                                                    # версии библиотек
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "torch", "PyYAML"):
        try:
            libs[pkg] = version(pkg)
        except Exception:                                        # пакет не найден по этому имени
            libs[pkg] = "unknown"
    meta = {"argv": sys.argv, "python": platform.python_version(), "libraries": libs,
            "n_runs": n_runs, "seed0": seed0, "methods": methods, "config": cfg}
    with open(os.path.join(out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)


def main():
    """Точка входа: n_runs прогонов x методы, сохранение метрик в CSV."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)             # аргументы командной строки
    p.add_argument("--n-runs", type=int, default=CFG["n_runs"])
    p.add_argument("--seed0", type=int, default=CFG["seed0"])
    p.add_argument("--out-dir", default="results")
    p.add_argument("--methods", nargs="+", default=None, help=f"подмножество из {ALL_METHODS}")
    args = p.parse_args()
    cfg, n_runs, seed0 = CFG, args.n_runs, args.seed0            # конфиг, число прогонов, базовый seed
    warmup_queries = cfg["workload"].get("warmup_queries", 0)    # длина прогрева
    os.makedirs(args.out_dir, exist_ok=True)                     # папка результатов
    _write_meta(args.out_dir, cfg, n_runs, seed0, args.methods or ALL_METHODS)
    summary_rows, sla_counts, node_usage = [], {}, {}            # накопители итоговых данных
    for run_id in range(n_runs):                                 # цикл по прогонам
        seed = seed0 + run_id                                    # уникальный seed прогона
        reference_thresholds = build_reference_thresholds(seed, cfg)  # общий профиль порога награды
        offline_q, _ = _make_workload(cfg["offline"]["n_offline_queries"], seed, cfg,
                                      drift_enabled=False)       # офлайн-поток: первая фаза, phases и sigma из конфига
        offline_transitions = (build_oracle_log(offline_q, seed=seed, env_kwargs=cfg["nodes"])
                               if bool(cfg["dqn"].get("pretrain_enabled", False)) else [])  # оракул (если включён)
        bandit_log = build_bandit_log(offline_q, seed=seed, env_kwargs=cfg["nodes"],
                                      bandit_alpha=cfg["bandit"]["alpha"])  # лог бандита для GBM
        routers = make_routers(cfg, offline_transitions, bandit_log, seed, args.methods)  # стратегии
        for name, router in routers.items():                     # по каждой стратегии
            lat, phases, imb, node_ids, net_ms, proc_ms, rewards, eps = run_episode(
                router, seed, cfg, online_learn=name in ONLINE_METHODS,
                external_thresholds=reference_thresholds, warmup_queries=warmup_queries,
                progress_label=f"run {run_id + 1}/{n_runs} | {name}")
            m = compute_metrics(lat, cfg["sla_ms"])              # метрики только измеряемой части
            m.update({"method": name, "run_id": run_id, "seed": seed,
                      "mean_imbalance": float(np.mean(imb)),
                      "mean_network_ms": float(np.mean(net_ms)),
                      "mean_processing_ms": float(np.mean(proc_ms)),
                      "mean_reward": float(np.mean(rewards))})
            summary_rows.append(m)
            k = int((np.array(lat) <= cfg["sla_ms"]).sum())      # запросов в пределах SLA
            acc = sla_counts.setdefault(name, [0, 0])
            acc[0] += k
            acc[1] += len(lat)
            usage = node_usage.setdefault(name, {})              # частота использования узлов
            for nid in node_ids:
                usage[nid] = usage.get(nid, 0) + 1
            if run_id == 0:                                      # трассы только для первого прогона
                np.save(os.path.join(args.out_dir, f"trace_latency_{name}.npy"), np.array(lat))
                np.save(os.path.join(args.out_dir, f"trace_network_{name}.npy"), np.array(net_ms))
                np.save(os.path.join(args.out_dir, f"trace_processing_{name}.npy"), np.array(proc_ms))
                np.save(os.path.join(args.out_dir, f"trace_reward_{name}.npy"), np.array(rewards))
                if name == "rl_dqn":
                    np.save(os.path.join(args.out_dir, "trace_epsilon_rl_dqn.npy"), np.array(eps))
                np.save(os.path.join(args.out_dir, "trace_phases.npy"), phases)
        _write_outputs(args.out_dir, summary_rows, sla_counts, node_usage)  # сохраняем после каждого прогона
        log.info("Прогон %d/%d завершён (seed=%d)", run_id + 1, n_runs, seed)
    log.info("Готово: %d прогонов x %d методов -> %s (прогрев=%d, измеряемых запросов=%d)",
             n_runs, len(routers), args.out_dir, warmup_queries, cfg["workload"]["n_queries"] - warmup_queries)


if __name__ == "__main__":
    main()