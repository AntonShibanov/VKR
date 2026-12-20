# experiments/run_rl_ablations.py
"""
Абляции RL-агента (и защитное правило у бандита) при неизменных прочих параметрах основного эксперимента.

Запуск из корня проекта:
    python -m experiments.run_rl_ablations --ablations main gamma05 gamma099 bandit_shield
    python -m experiments.run_rl_ablations --ablations main gamma0 --n-runs 2 --out-dir results_check
    python -m experiments.run_rl_ablations --ablations main gamma05 --resume
    python -m experiments.run_rl_ablations --list

Варианты (патч меняет только ключи секции dqn; среда и поток запросов - как в основном эксперименте):
  main             патча нет: основной агент, посчитанный тем же путём, что и абляции
  oracle_pretrain  dqn.pretrain_enabled = 1 (предобучение на решениях жадного оракула)
  no_tail_shield   dqn.tail_shield_enabled = 0 (без защитного правила)
  gamma0           dqn.gamma = 0.0
  gamma05          dqn.gamma = 0.5
  gamma099         dqn.gamma = 0.99
  bandit_shield    патча нет; защитное правило поверх bandit_lints и cost_threshold.
                   cost_threshold+shield - контроль: при пороге 10 < 6311 правило ничего не меняет,
                   результат обязан побитово совпасть с cost_threshold основного прогона.

Параллельность: одна задача = (вариант, seed); по умолчанию 4 процесса, в каждом процессе torch и
BLAS работают в один поток. Поэтому результат не зависит от числа процессов.

Каждая готовая задача сохраняется в <out-dir>/<variant>/_parts/seed_<seed>.json, итоговые CSV
варианта пересобираются после каждой задачи. --resume пропускает уже сохранённые задачи.

Выход: <out-dir>/<variant>/episode_summary.csv, node_usage.csv, sla_counts.csv, run_meta.json
и trace_*.npy первого прогона. Формат совпадает с run_experiment.
"""
from __future__ import annotations

import os                                                        # переменные окружения ДО импорта numpy

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")                             # один поток BLAS здесь и в дочерних процессах

import argparse                                                  # разбор аргументов командной строки
import copy                                                      # независимая копия конфига на вариант
import glob                                                      # поиск готовых задач
import json                                                      # метаданные
import logging                                                   # журнал вместо print
import platform                                                  # версия Python в метаданных
import sys                                                       # аргументы запуска в метаданных
import time                                                      # длительность задачи
import traceback                                                 # текст ошибки из процесса
from concurrent.futures import ProcessPoolExecutor, as_completed  # параллельный запуск

import numpy as np                                               # сводка в консоли

from experiments.run_experiment import (                         # общий код с основным экспериментом
    DEFAULT_WORKERS, _write_outputs, aggregate_parts, check_part_methods, library_versions,
    load_config, load_parts, prepare_seed, run_methods_on_seed, save_part, set_single_thread,
)

log = logging.getLogger(__name__)
CONFIG_PATH = "configs/config.yaml"                              # единственный источник параметров

# Спецификации: патч конфига, нужен ли оракульный лог, методы варианта, защитное правило поверх методов.
ABLATIONS = {
    "main": {"patch": {}, "pretrain": False},
    "oracle_pretrain": {"patch": {"dqn.pretrain_enabled": 1}, "pretrain": True},
    "no_tail_shield": {"patch": {"dqn.tail_shield_enabled": 0}, "pretrain": False},
    "gamma0": {"patch": {"dqn.gamma": 0.0}, "pretrain": False},
    "gamma05": {"patch": {"dqn.gamma": 0.5}, "pretrain": False},
    "gamma099": {"patch": {"dqn.gamma": 0.99}, "pretrain": False},
    "bandit_shield": {"patch": {}, "pretrain": False, "wrap_shield": True,
                      "methods": ["cost_threshold", "bandit_lints"]},
}
DEFAULT_METHODS = ["rl_dqn"]                                     # методы варианта, если не заданы в спецификации


def _set_path(cfg, path, value):
    """Записать значение по пути 'dqn.gamma'. Промежуточные секции и ключ обязаны существовать."""
    keys = path.split(".")
    node = cfg
    for k in keys[:-1]:
        if not isinstance(node.get(k), dict):                    # опечатка в имени секции
            raise KeyError(f"Нет секции {k!r} в пути {path!r}")
        node = node[k]
    if keys[-1] not in node:                                     # опечатка в имени ключа
        raise KeyError(f"Нет ключа {keys[-1]!r} в пути {path!r}")
    node[keys[-1]] = value


def _flatten(cfg, prefix=""):
    """Плоское представление конфига: {'dqn.gamma': 0.9, ...}."""
    out = {}
    for k, v in cfg.items():
        p = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, p + "."))
        else:
            out[p] = v
    return out


def variant_config(base_cfg, name):
    """Конфиг варианта; отличие от базового обязано совпасть с объявленным патчем внутри секции dqn."""
    spec = ABLATIONS[name]
    cfg = copy.deepcopy(base_cfg)
    for path, value in spec["patch"].items():
        _set_path(cfg, path, value)
    fb, fv = _flatten(base_cfg), _flatten(cfg)
    diff = ({p for p in fb if p in fv and fb[p] != fv[p]} | (set(fv) - set(fb)) | (set(fb) - set(fv)))
    expected = {p for p, v in spec["patch"].items() if fb.get(p) != v}  # патч, реально меняющий значение
    if diff != expected:
        raise RuntimeError(f"[{name}] отличие конфига {sorted(diff)} не совпадает с патчем {sorted(expected)}")
    outside = {p for p in diff if not p.startswith("dqn.")}
    if outside:
        raise RuntimeError(f"[{name}] патч затрагивает не только dqn: {sorted(outside)}")
    return cfg


def variant_methods(name, cli_methods):
    """Методы варианта: из спецификации либо из --methods."""
    return ABLATIONS[name].get("methods", cli_methods)


def _write_meta(vdir, cfg, name, seed0, n_runs, methods, workers):
    """run_meta.json варианта: патч, сиды, версии библиотек, полный конфиг."""
    spec = ABLATIONS[name]
    meta = {"argv": sys.argv, "python": platform.python_version(), "libraries": library_versions(),
            "ablation": name, "patch": spec["patch"], "oracle_pretrain": spec["pretrain"],
            "wrap_shield": bool(spec.get("wrap_shield")), "seed0": seed0, "n_runs": n_runs,
            "methods": methods, "workers": workers, "threads_per_worker": 1, "config": cfg}
    with open(os.path.join(vdir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)


def _run_job(job):
    """Один вариант на одном seed (верхний уровень модуля - нужно для spawn на Windows)."""
    name, run_id, seed, config_path, out_root, methods = job
    set_single_thread()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    try:
        base_cfg = load_config(config_path)                      # конфиг читается в самом процессе
        cfg = variant_config(base_cfg, name)
        spec = ABLATIONS[name]
        vdir = os.path.join(out_root, name)
        os.makedirs(vdir, exist_ok=True)
        prepared = prepare_seed(seed, cfg, need_oracle=spec["pretrain"])
        rows, usage, sla = run_methods_on_seed(
            cfg, seed, run_id, methods, prepared,
            trace_dir=vdir if run_id == 0 else None,
            wrap_shield=bool(spec.get("wrap_shield")),
            extra_fields={"ablation": name}, label=name)
        elapsed = time.time() - t0
        save_part(vdir, seed, run_id, cfg, rows, usage, sla, elapsed)
        return name, seed, None, elapsed
    except Exception:
        return name, seed, traceback.format_exc(), time.time() - t0


def main():
    """Точка входа."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ablations", nargs="+", default=None, help=f"варианты из {list(ABLATIONS)}")
    ap.add_argument("--list", action="store_true", help="показать варианты и выйти")
    ap.add_argument("--n-runs", type=int, default=None, help="по умолчанию n_runs из конфига")
    ap.add_argument("--seed0", type=int, default=None, help="по умолчанию seed0 из конфига")
    ap.add_argument("--out-dir", default="results_ablation", help="корень; вариант пишется в подпапку")
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS,
                    help="методы для вариантов без собственного списка (по умолчанию rl_dqn)")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="процессов; 1 = последовательно")
    ap.add_argument("--resume", action="store_true", help="пропустить уже сохранённые задачи")
    args = ap.parse_args()

    if args.list or not args.ablations:
        for name, spec in ABLATIONS.items():
            print(f"  {name:16s} патч {spec['patch']}  методы {variant_methods(name, args.methods)}"
                  f"{'  + защитное правило' if spec.get('wrap_shield') else ''}")
        if not args.ablations:
            print("\nУкажите варианты: --ablations main gamma05 ...")
        return
    unknown = set(args.ablations) - set(ABLATIONS)
    if unknown:
        raise SystemExit(f"Неизвестные варианты: {sorted(unknown)}; доступны {list(ABLATIONS)}")
    set_single_thread()
    base_cfg = load_config(CONFIG_PATH)
    n_runs = int(args.n_runs if args.n_runs is not None else base_cfg["n_runs"])
    seed0 = int(args.seed0 if args.seed0 is not None else base_cfg["seed0"])
    if n_runs < 1 or args.workers < 1:
        raise SystemExit("n-runs и workers должны быть >= 1")
    seeds = [seed0 + i for i in range(n_runs)]

    cfgs, methods, done = {}, {}, {}
    jobs = []
    for name in args.ablations:                                  # проверка конфигов ДО запуска процессов
        cfgs[name] = variant_config(base_cfg, name)
        methods[name] = variant_methods(name, args.methods)
        vdir = os.path.join(args.out_dir, name)
        os.makedirs(vdir, exist_ok=True)
        has_parts = bool(glob.glob(os.path.join(vdir, "_parts", "seed_*.json")))
        if has_parts and not args.resume:
            raise SystemExit(f"В {vdir}/_parts уже есть результаты. Используйте --resume или другую --out-dir.")
        done[name] = load_parts(vdir, seeds, cfgs[name]) if args.resume else {}
        labels = [f"{m}+shield" if ABLATIONS[name].get("wrap_shield") else m for m in methods[name]]
        check_part_methods(done[name], labels, vdir)
        _write_meta(vdir, cfgs[name], name, seed0, n_runs, methods[name], args.workers)
        jobs += [(name, i, s, CONFIG_PATH, args.out_dir, methods[name])
                 for i, s in enumerate(seeds) if s not in done[name]]

    print("Варианты:")
    for name in args.ablations:
        spec = ABLATIONS[name]
        print(f"  {name:16s} патч {spec['patch']}  методы {methods[name]}"
              f"{'  + защитное правило' if spec.get('wrap_shield') else ''}  готово {len(done[name])}/{n_runs}")
    print(f"Seed {seeds[0]}..{seeds[-1]}; задач к расчёту {len(jobs)}; процессов {args.workers}")

    failed = []

    def _absorb(name, seed, err, elapsed):
        """Учесть задачу и пересобрать CSV её варианта."""
        if err:
            failed.append((name, seed, err))
            log.error("[%s] seed %d: ошибка\n%s", name, seed, err)
            return
        vdir = os.path.join(args.out_dir, name)
        rows, usage, sla = aggregate_parts(load_parts(vdir, seeds, cfgs[name]))
        _write_outputs(vdir, rows, sla, usage)
        log.info("[%s] seed %d готов за %.1f мин", name, seed, elapsed / 60)

    # Сначала все варианты первого seed, затем второго и т. д.: частичные результаты сопоставимы.
    jobs.sort(key=lambda j: (j[1], args.ablations.index(j[0])))
    if args.workers == 1:
        for job in jobs:
            _absorb(*_run_job(job))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_run_job, job): job for job in jobs}
            for fut in as_completed(futures):
                try:
                    _absorb(*fut.result())
                except Exception:                                # падение самого процесса
                    job = futures[fut]
                    _absorb(job[0], job[2], traceback.format_exc(), 0.0)

    print("\nСводка по вариантам (средние по прогонам):")
    print(f"{'вариант':16s}{'метод':24s}{'n':>4s}{'среднее, мс':>13s}{'SD':>8s}{'>2000 мс':>10s}{'P95, мс':>10s}")
    for name in args.ablations:
        vdir = os.path.join(args.out_dir, name)
        rows, usage, sla = aggregate_parts(load_parts(vdir, seeds, cfgs[name]))
        if rows:                                                 # итоговые CSV по всем готовым seed
            _write_outputs(vdir, rows, sla, usage)
        for m in dict.fromkeys(r["method"] for r in rows):
            sub = [r for r in rows if r["method"] == m]
            mean = np.array([r["mean_latency_ms"] for r in sub])
            cat = np.array([r["catastrophic_rate_abs"] for r in sub])
            p95 = np.array([r["p95_latency_ms"] for r in sub])
            sd = mean.std(ddof=1) if len(mean) > 1 else float("nan")
            print(f"{name:16s}{m:24s}{len(sub):4d}{mean.mean():13.2f}{sd:8.2f}"
                  f"{100 * cat.mean():9.3f}%{p95.mean():10.1f}")

    if failed:
        print(f"\nОШИБКИ в {len(failed)} задачах: {sorted((n, s) for n, s, _ in failed)}. "
              f"Остальные сохранены; повторите запуск с --resume.")
        raise SystemExit(1)
    print(f"\nГотово. Результаты: {args.out_dir}/<variant>/episode_summary.csv")


if __name__ == "__main__":
    main()
