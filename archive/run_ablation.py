# experiments/run_ablation.py
"""
Абляции и проверки чувствительности. Все варианты идут на тех же seed, что основной эксперимент,
поэтому сравнение с основным прогоном парное (по seed). Запускает только указанные методы.

Запуск из корня проекта:
    python -m experiments.run_ablation --list
    python -m experiments.run_ablation --variants rl_gamma0 rl_no_shield --n-runs 30
    python -m experiments.run_ablation --variants sens_mult_1.0 --set baselines.cost_threshold=3
    python -m experiments.run_ablation --variants all --out-dir results_ablation

Варианты ablation (DQN-гиперпараметры, среда как в основном прогоне):
  rl_gamma0              - DQN с gamma = 0 (последовательность отключена): проверяет вклад "дальновидности";
  rl_no_shield           - DQN без защитного щита;
  rl_no_safety           - DQN без отката к эвристике;
  rl_no_shield_no_safety - DQN без щита и без отката;
  shield_on_baselines    - щит (те же правила, что у RL) добавлен к cost_threshold, bandit_lints, gbm_static.
Варианты sens_* (проверки чувствительности среды; методы cost_threshold, all_col, rl_dqn по умолчанию):
  sens_mult_*  - множитель нагрузки load_multiplier (основное значение в конфиге);
  sens_F_*     - фиксированная добавка COL col_fixed_overhead_ms (F = 0 убирает пересечение кривых ROW/COL);
  sens_row_analytic_40, sens_sigma_*, sens_service_* - параметры из прежних версий среды.
ВНИМАНИЕ: порог cost_threshold берётся из конфига, а он зависит от среды. Для sens_mult_1.0 задан порог 3
(лучший на 10 tune-seed при load_multiplier = 1.0, F = 10). Для остальных вариантов перепроверьте порог
(tune_cost_threshold.py --set ... --tag ...) и передайте --set baselines.cost_threshold=...,
иначе cost_threshold в изменённой среде может быть неоптимален (невыгодно для него).
--set путь=значение применяется ко всем вариантам ПОСЛЕ патча варианта (CLI приоритетнее).
Результат каждого варианта: <out-dir>/<variant>/episode_summary.csv.
"""
from __future__ import annotations

# параметры командной строки
import argparse
# глубокая копия конфига
import copy
import csv                                                       # запись CSV
import logging                                                   # журнал
# exp для порога щита
import math
import os                                                        # пути

# разбор значений --set
import yaml

from experiments.run_experiment import (ALL_METHODS, CFG, ONLINE_METHODS, _make_workload,
                                        build_reference_thresholds, make_routers, run_episode)
# код колоночного движка
from src.environment import COL
from src.metrics import compute_metrics                          # метрики эпизода
# лог бандита для GBM
from src.offline_logs import build_bandit_log

log = logging.getLogger(__name__)
# методы для проверок чувствительности среды
ENV_METHODS = ["cost_threshold", "all_col", "rl_dqn"]

VARIANTS = {                                                     # имя -> {methods, patch, wrap_shield}
    "rl_gamma0": {"methods": ["rl_dqn"], "patch": {"dqn.gamma": 0.0}},
    "rl_no_shield": {"methods": ["rl_dqn"], "patch": {"dqn.tail_shield_enabled": 0}},
    "rl_no_safety": {"methods": ["rl_dqn"], "patch": {"dqn.safety_enabled": 0}},
    "rl_no_shield_no_safety": {"methods": ["rl_dqn"],
                               "patch": {"dqn.tail_shield_enabled": 0, "dqn.safety_enabled": 0}},
    "shield_on_baselines": {"methods": ["cost_threshold", "bandit_lints", "gbm_static"], "wrap_shield": True},
    "sens_mult_1.0": {"methods": ENV_METHODS,                    # порог 3 - лучший на 10 tune-seed при mult 1.0, F = 10
                      "patch": {"nodes.load_multiplier": 1.0, "baselines.cost_threshold": 3.0}},
    "sens_mult_1.25": {"methods": ENV_METHODS, "patch": {"nodes.load_multiplier": 1.25}},
    "sens_mult_2.0": {"methods": ENV_METHODS, "patch": {"nodes.load_multiplier": 2.0}},
    "sens_F_0": {"methods": ENV_METHODS, "patch": {"nodes.col_fixed_overhead_ms": 0.0}},
    "sens_F_5": {"methods": ENV_METHODS, "patch": {"nodes.col_fixed_overhead_ms": 5.0}},
    "sens_F_18.4": {"methods": ENV_METHODS, "patch": {"nodes.col_fixed_overhead_ms": 18.4}},
    "sens_row_analytic_40": {"methods": ENV_METHODS, "patch": {"nodes.service_base.analytic_row": 40.0}},
    "sens_sigma_analytic_2296": {"methods": ENV_METHODS,
                                 "patch": {"workload.cost_distributions.analytic.sigma": 2.296}},
    "sens_sigma_transactional_0073": {"methods": ENV_METHODS,
                                      "patch": {"workload.cost_distributions.transactional.sigma": 0.073}},
    "sens_service_x0.5": {"methods": ENV_METHODS, "patch": {      # время insert/transactional на обоих движках x0.5
        "nodes.service_base.insert_row": 1.0, "nodes.service_base.insert_col": 3.0,
        "nodes.service_base.transactional_row": 1.5, "nodes.service_base.transactional_col": 12.5}},
    "sens_service_x2": {"methods": ENV_METHODS, "patch": {        # то же x2
        "nodes.service_base.insert_row": 4.0, "nodes.service_base.insert_col": 12.0,
        "nodes.service_base.transactional_row": 6.0, "nodes.service_base.transactional_col": 50.0}},
}


class ShieldedRouter:
    """Обёртка: те же правила щита, что у RL (аналитика с cost выше порога -> COL), поверх любого метода."""

    def __init__(self, inner, threshold):
        # исходный маршрутизатор
        self.inner = inner
        # порог cost для аналитики
        self.threshold = threshold

    def route(self, query, env, valid_actions):
        # внутренний метод ВСЕГДА видит запрос (для update/observe)
        action = self.inner.route(query, env, valid_actions)
        if query.qtype == "analytic" and query.cost > self.threshold and COL in valid_actions:
            return COL                                           # щит перехватывает решение
        return action

    # update/observe/last_eps берутся у внутреннего метода
    def __getattr__(self, name):
        return getattr(self.inner, name)


def _set_path(cfg, path, value):
    """Записать значение по пути вида 'nodes.service_base.analytic_row' (ключи создаются при необходимости)."""
    keys = path.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def parse_overrides(items):
    """Список строк 'путь=значение' -> словарь {путь: значение}; значение разбирается как YAML."""
    out = {}
    for item in items or []:
        path, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"Ожидается путь=значение, получено: {item!r}")
        out[path] = yaml.safe_load(raw)
    return out


def shield_threshold(cfg):
    """Порог щита exp(mu + k*sigma) для analytic - та же формула, что у DQN."""
    p = cfg["workload"]["cost_distributions"]["analytic"]
    k = cfg["dqn"].get("tail_shield_sigma_mult", 2.5)
    return math.exp(p["mu"] + k * p["sigma"])


def run_variant(name, spec, base_cfg, seeds, out_dir, overrides):
    """Прогнать один вариант на всех seed и записать episode_summary.csv."""
    cfg = copy.deepcopy(
        base_cfg)                                # исходный конфиг не меняем
    # патч варианта, затем CLI (приоритетнее)
    for path, value in {**spec.get("patch", {}), **overrides}.items():
        _set_path(cfg, path, value)
    log.info("[%s] load_multiplier=%s, F=%s, порог cost_threshold=%s", name, cfg["nodes"].get("load_multiplier"),
             cfg["nodes"].get("col_fixed_overhead_ms"), cfg["baselines"]["cost_threshold"])
    warm = cfg["workload"].get("warmup_queries", 0)
    rows = []
    os.makedirs(os.path.join(out_dir, name), exist_ok=True)
    for run_id, seed in enumerate(seeds):
        # общий профиль порога награды
        ref = build_reference_thresholds(seed, cfg)
        offline_q, _ = _make_workload(
            cfg["offline"]["n_offline_queries"], seed, cfg, drift_enabled=False)
        bandit_log = build_bandit_log(
            offline_q, seed=seed, env_kwargs=cfg["nodes"], bandit_alpha=cfg["bandit"]["alpha"])
        routers = make_routers(cfg, [], bandit_log, seed, spec["methods"])
        for method, router in routers.items():
            label = method
            if spec.get("wrap_shield"):                          # щит поверх метода
                router, label = ShieldedRouter(
                    router, shield_threshold(cfg)), f"{method}+shield"
            lat = run_episode(router, seed, cfg, online_learn=method in ONLINE_METHODS, external_thresholds=ref,
                              warmup_queries=warm, progress_every=0)[0]
            m = compute_metrics(lat, cfg["sla_ms"])
            m.update({"method": label, "run_id": run_id,
                     "seed": seed, "variant": name})
            rows.append(m)
        with open(os.path.join(out_dir, name, "episode_summary.csv"), "w", newline="", encoding="utf-8") as f:
            # запись после каждого seed, чтобы не терять результаты
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        log.info("[%s] seed %d (%d/%d) готов",
                 name, seed, run_id + 1, len(seeds))


def main():
    """Единая точка входа."""
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variants", nargs="+", default=None,
                    help="имена вариантов или 'all'")
    ap.add_argument("--list", action="store_true",
                    help="показать варианты и выйти")
    ap.add_argument("--n-runs", type=int, default=CFG["n_runs"])
    ap.add_argument("--seed0", type=int, default=CFG["seed0"])
    ap.add_argument("--methods", nargs="+", default=None,
                    help=f"переопределить методы варианта; из {ALL_METHODS}")
    ap.add_argument("--set", dest="overrides", nargs="*", default=[],
                    help="путь=значение, например baselines.cost_threshold=3")
    ap.add_argument("--out-dir", default="results_ablation")
    args = ap.parse_args()
    if args.list or not args.variants:
        for k, v in VARIANTS.items():
            print(f"{k:32s} методы: {v['methods']}")
        return
    names = list(VARIANTS) if args.variants == ["all"] else args.variants
    unknown = set(names) - set(VARIANTS)
    if unknown:
        raise ValueError(f"Неизвестные варианты: {sorted(unknown)}")
    overrides = parse_overrides(args.overrides)
    seeds = [args.seed0 + i for i in range(args.n_runs)]
    for name in names:
        spec = dict(VARIANTS[name])
        if args.methods:
            spec["methods"] = args.methods
        run_variant(name, spec, CFG, seeds, args.out_dir, overrides)


if __name__ == "__main__":
    main()
