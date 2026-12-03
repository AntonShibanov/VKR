# src/offline_logs.py
"""
Построение офлайн-логов: build_oracle_log (тёплый старт RL; клонирует среду - допустимо только офлайн)
и build_bandit_log (реалистичный лог для GBM без клонирования, собранный контекстуальным бандитом).
"""
import copy                                                      # независимые копии среды для оракула

# массивы результатов
import numpy as np

# логирующий бандит
from src.bandit import LinTSRouter
# эвристика для устаревшего лога
from src.baselines import CostThresholdRouter
from src.environment import COL, ROW, STATE_DIM, HybridDBEnv     # среда и коды движков


def build_trajectory_log(queries, seed=0, env_kwargs=None, threshold=20.0):
    """Устаревший лог на основе cost-threshold (оставлен для совместимости); порог задаётся явно."""
    env = HybridDBEnv(seed=seed, **(env_kwargs or {})
                      )           # среда с заданной топологией
    # логирующая политика
    router = CostThresholdRouter(threshold=threshold)
    # собранные переходы
    transitions = []
    for i, q in enumerate(queries):                              # по офлайн-запросам
        # допустимые действия
        valid = env.valid_actions(q)
        # текущее состояние
        x = env.state_vector(q)
        # действие эвристики
        a = router.route(q, env, valid)
        # шаг среды, награда
        _, r, _, _ = env.step(q, a)
        # следующий запрос (или тот же, если последний)
        next_q = queries[i + 1] if i + 1 < len(queries) else q
        # переход (s,a,r,s')
        transitions.append((x, a, r, env.state_vector(next_q)))
    return transitions


def build_bandit_log(queries, seed=0, env_kwargs=None, bandit_alpha=1.0):
    """Реалистичный лог для GBM: поток маршрутизирует бандит, обучаясь параллельно."""
    env = HybridDBEnv(seed=seed, **(env_kwargs or {}))           # среда
    bandit = LinTSRouter(dim=STATE_DIM, alpha=bandit_alpha,
                         seed=seed)  # логирующий бандит
    # три параллельных списка результатов
    X, actions, latencies = [], [], []
    for q in queries:                                            # по офлайн-запросам
        # допустимые действия
        valid = env.valid_actions(q)
        # состояние ДО шага
        x = env.state_vector(q)
        # действие бандита (контекст запоминается в route)
        a = bandit.route(q, env, valid)
        # шаг среды: задержка и награда
        lat, r, _, _ = env.step(q, a)
        # обучение на контексте момента решения
        bandit.update(q, env, a, r)
        X.append(x)
        actions.append(a)
        latencies.append(lat)    # сохраняем признаки, действие, задержку
    # numpy-массивы
    return np.array(X), np.array(actions), np.array(latencies)


def build_oracle_log(queries, seed=0, env_kwargs=None):
    """Оракульный лог для тёплого старта RL: сравнение исходов ROW/COL на клонах среды."""
    env_kwargs = env_kwargs or {}                                # параметры среды
    # основная среда, которая реально эволюционирует
    oracle_env = HybridDBEnv(seed=seed, **env_kwargs)
    # собранные переходы
    transitions = []
    for i, q in enumerate(queries):                              # по офлайн-запросам
        # допустимые действия
        valid = oracle_env.valid_actions(q)
        # текущее состояние
        x = oracle_env.state_vector(q)
        if len(valid) == 1:                                      # выбор предопределён
            a = valid[0]
        else:
            probe_row, probe_col = copy.deepcopy(oracle_env), copy.deepcopy(
                oracle_env)  # две копии (с состоянием генераторов)
            # гипотетический исход при ROW
            lat_row, _, _, _ = probe_row.step(q, ROW)
            # гипотетический исход при COL (тот же шум)
            lat_col, _, _, _ = probe_col.step(q, COL)
            # выбираем действие с меньшей задержкой
            a = ROW if lat_row <= lat_col else COL
        # применяем действие к РЕАЛЬНОЙ среде
        _, r, _, _ = oracle_env.step(q, a)
        next_q = queries[i + 1] if i + \
            1 < len(queries) else q   # следующий запрос
        # переход (s,a,r,s')
        transitions.append((x, a, r, oracle_env.state_vector(next_q)))
    return transitions
