# src/environment.py
"""
environment.py
Симулятор гибридной БД с явной топологией узлов (ROW/COL), очередями,
деградацией и admission control. Определяет, что "видит" любая политика
маршрутизации (state_vector) и как считается задержка/награда (step).
"""
from collections import deque                      # очередь фиксированной длины для истории задержек
from dataclasses import dataclass                  # автогенерация __init__/__repr__ для узла

import numpy as np                                 # числовые операции и генераторы случайных чисел

ROW, COL = 0, 1                                    # коды движков: 0 = строчный, 1 = колоночный
STATE_DIM = 11                                     # размерность вектора состояния (см. state_vector)
_WEIGHT_SUFFIX = "_weight"                         # суффикс ключей весов reward в config.yaml
_ENGINE_BY_NAME = {"row": ROW, "col": COL}         # имя движка в ключах service_base -> код движка
_QTYPES = ("insert", "analytic", "transactional")  # допустимые типы запросов


@dataclass
class Node:
    """Один физический узел (сервер) внутри кластера ROW или COL."""
    engine: int                                    # тип движка узла: ROW или COL
    service_rate: float                            # пропускная способность: сколько очереди узел обслуживает за шаг
    base_rtt_ms: float                             # базовая сетевая задержка до узла, мс
    node_id: str = ""                              # человекочитаемый идентификатор, например "row_0"
    health_factor: float = 1.0                     # коэффициент замедления: 1.0 = норма, >1.0 = деградация
    is_down: bool = False                          # True = узел полностью недоступен (отказ)
    queue: float = 0.0                             # текущая длина очереди узла (условные единицы нагрузки)
    max_queue: float = float("inf")                # предел очереди (admission control); по умолчанию без ограничения
    _flicker_remaining: int = 0                    # сколько шагов ещё длится случайный эпизод замедления (0 = нет)
    _flicker_health_factor: float = 1.0            # целевой health_factor на время случайного эпизода замедления


class HybridDBEnv:
    """Среда: состояние обоих кластеров и логика одного шага симуляции.

    Источники случайности разделены (SeedSequence.spawn), чтобы все методы в одном
    прогоне видели одинаковые шумы и одинаковое расписание случайных замедлений:
      _rng_noise - шум задержки, сетевой джиттер, задержка отказа (3 числа на шаг, всегда);
      _rng_degr  - случайные замедления узлов (зависит только от номера шага, не от действий);
      _rng_node  - разрешение ничьих при выборе узла (1 число на шаг, всегда).

    Механизмы, делающие выбор движка нетривиальным:
      col_fixed_overhead_ms - фиксированная добавка ко времени любого запроса на COL (запуск, сеть, холодный
        кэш); добавляется ПОСЛЕ масштабирования стоимостью, поэтому у ROW и COL появляется пересечение
        кривых времени по стоимости: мелкие запросы быстрее на ROW, крупные на COL;
      load_multiplier - множитель на вклад запроса в очередь (общая интенсивность нагрузки);
      разгрузка очереди узла = service_rate / (health_factor * intensity): замедленный узел копит очередь,
        интенсивность фазы (всплески потока) уменьшает разгрузку при том же потоке запросов.
    """

    # Базовое время обслуживания (мс) по паре (тип запроса, движок). Это "физика" модели, дизайн-параметры.
    # Значения по умолчанию можно переопределить из config.yaml (nodes.service_base, ключи вида analytic_row).
    SERVICE_BASE = {
        ("insert", ROW): 2.0, ("insert", COL): 6.0,               # вставка быстрее на ROW
        ("analytic", ROW): 40.0, ("analytic", COL): 4.0,          # из конфига (analytic_row = 22,4)
        ("transactional", ROW): 3.0, ("transactional", COL): 25.0,  # транзакция быстрее на ROW
    }
    # Референс стоимости для нормировки cost_scaling_exponent: exp(mu) каждого типа.
    DEFAULT_COST_SCALING_REFERENCE = {
        "insert": 2.718281828459045,               # exp(1.0)
        "analytic": 33.11545195869231,             # exp(3.5)
        "transactional": 4.481689070338065,        # exp(1.5)
    }
    # Референс стоимости для вклада запроса в очередь, раздельный по типам запросов.
    DEFAULT_COST_LOAD_REFERENCE = {
        "insert": 2.718281828459045,               # exp(1.0)
        "analytic": 16.0,                          # подобран под тяжёлый хвост аналитики (см. config.yaml)
        "transactional": 4.481689070338065,        # exp(1.5)
    }
    ARRIVAL_LOAD = 0.35                            # вклад одного запроса в очередь узла по умолчанию
    COST_LOAD_REFERENCE = 5.0                      # запасной референс для неизвестного типа запроса
    MAX_ARRIVAL_LOAD_MULT = 10.0                   # потолок вклада запроса в очередь (в разах от ARRIVAL_LOAD)
    TIMEOUT_MS = 5000.0                            # задержка при полном отказе обоих кластеров
    LAT_WINDOW = 200                               # размер окна истории задержек для адаптивного порога reward
    LAT_FLOOR_MS = 5.0                             # нижняя граница адаптивного порога reward
    INITIAL_THRESHOLD_MS = 50.0                    # порог reward до накопления истории
    # Верхняя граница загрузки rho = queue / capacity в формуле ожидания W = base * rho / (1 - rho).
    # Без ограничения при rho -> 1 ожидание уходит в бесконечность. При 0.95 множитель rho / (1 - rho)
    # не превышает 19, т.е. ожидание в очереди не больше 19 базовых времён обслуживания узла.
    # Это ДИЗАЙН-РЕШЕНИЕ, а не измеренная величина: от него зависит, насколько почти полная очередь
    # опаснее наполовину заполненной (а значит, и ценность признаков очередей в state_vector).
    # Чувствительность результатов к этому значению не проверялась.
    QUEUE_RHO_CAP = 0.95                           # степень заполнения очереди; эвристика, по форме аналогичная ожиданию в M/M/1
    QUEUE_RHO_REFERENCE = 10.0                     # условная ёмкость очереди, если max_queue не ограничена
    # Веса reward по умолчанию (используются, только если веса не переданы из конфига).
    DEFAULT_REWARD_WEIGHTS = dict(
        imbalance=0.3, congestion=0.0, sla_violation=0.5, failover=1.0)

    def __init__(self, seed=0, n_row_nodes=2, n_col_nodes=2,
                 row_service_rate=0.5, col_service_rate=0.35,
                 row_rtt_ms=0.3, col_rtt_ms=2.0, reward_weights=None,
                 load_scales_with_cost=False, cost_load_reference=None,
                 admission_control_enabled=False, max_queue_row=float("inf"),
                 max_queue_col=float("inf"), reject_timeout_ms=600.0,
                 admission_reroute_penalty_ms=8.0, cost_scaling_exponent=0.3,
                 arrival_load=None, max_arrival_load_mult=None,
                 cost_scaling_reference=None, network_cost_scaling_exponent=0.0,
                 queue_nonlinear_enabled=False, queue_rho_cap=None,
                 queue_rho_reference=None,
                 stochastic_degradation_enabled=False,
                 stochastic_degradation_prob=0.0008,
                 stochastic_degradation_duration_range=(50, 300),
                 stochastic_degradation_health_range=(2.0, 6.0),
                 service_base=None,
                 col_fixed_overhead_ms=0.0, load_multiplier=1.0):
        if n_row_nodes < 1 or n_col_nodes < 1:                       # кластер без узлов делает среду бессмысленной
            raise ValueError("В каждом кластере должен быть хотя бы один узел")
        if col_fixed_overhead_ms < 0:                                # отрицательная добавка не имеет смысла
            raise ValueError("col_fixed_overhead_ms должен быть >= 0")
        if load_multiplier <= 0:                                     # нулевая нагрузка не имеет смысла
            raise ValueError("load_multiplier должен быть > 0")
        s_noise, s_degr, s_node = np.random.SeedSequence(seed).spawn(3)  # три независимых дочерних семени
        self._rng_noise = np.random.default_rng(s_noise)             # поток для шума задержки и джиттера
        self._rng_degr = np.random.default_rng(s_degr)               # поток для случайных замедлений узлов
        self._rng_node = np.random.default_rng(s_node)               # поток для разрешения ничьих при выборе узла

        # Таблица времён обслуживания: умолчания + переопределения из конфига (после разбора ключей).
        self.service_base = {**self.SERVICE_BASE, **self.parse_service_base(service_base)}
        self.col_fixed_overhead_ms = float(col_fixed_overhead_ms)    # фиксированная добавка времени на COL, мс
        self.load_multiplier = float(load_multiplier)                # множитель вклада запроса в очередь
        # Узлы ROW-кластера с идентификаторами row_0, row_1, ...
        self.row_nodes = [Node(ROW, row_service_rate, row_rtt_ms, node_id=f"row_{i}",
                               max_queue=max_queue_row) for i in range(n_row_nodes)]
        # Узлы COL-кластера с идентификаторами col_0, col_1, ...
        self.col_nodes = [Node(COL, col_service_rate, col_rtt_ms, node_id=f"col_{i}",
                               max_queue=max_queue_col) for i in range(n_col_nodes)]
        self.admission_control_enabled = bool(admission_control_enabled)  # включена ли защита от перегрузки очереди
        self.reject_timeout_ms = reject_timeout_ms                   # задержка отклонённого запроса, мс
        self.admission_reroute_penalty_ms = admission_reroute_penalty_ms  # штраф за принудительное перенаправление
        self.col_cache_warmth = 0.3                                  # прогретость кэша COL (0..1)
        self.col_repl_lag = 0.0                                      # лаг репликации ROW -> COL (0..1)
        self._t = 0                                                  # счётчик шагов (номер текущего запроса)
        self._degradation_events = []                                # список запланированных событий деградации
        self._lat_history = deque(maxlen=self.LAT_WINDOW)            # скользящее окно последних задержек
        self._external_thresholds = None                             # общий профиль порога reward (если задан)
        self._intensity = None                                       # профиль интенсивности по шагам (если задан)
        self.reward_weights = self.normalize_reward_weights(reward_weights)  # веса из конфига имеют приоритет
        self.load_scales_with_cost = bool(load_scales_with_cost)     # масштабируется ли вклад в очередь стоимостью

        if cost_load_reference is None:                              # референс не задан -> значения по умолчанию
            self.cost_load_reference = dict(self.DEFAULT_COST_LOAD_REFERENCE)
        elif isinstance(cost_load_reference, dict):                  # словарь -> референс по типам запросов
            self.cost_load_reference = {**self.DEFAULT_COST_LOAD_REFERENCE, **cost_load_reference}
        else:                                                        # одно число -> один референс для всех типов
            self.cost_load_reference = {
                k: float(cost_load_reference) for k in self.DEFAULT_COST_LOAD_REFERENCE}
        if any(v <= 0 for v in self.cost_load_reference.values()):   # деление на неположительный референс недопустимо
            raise ValueError("cost_load_reference должен быть положительным")

        # Вклад одного запроса в очередь: из аргумента либо константа класса.
        self.arrival_load = arrival_load if arrival_load is not None else self.ARRIVAL_LOAD
        # Потолок множителя вклада: из аргумента либо константа класса.
        self.max_arrival_load_mult = (max_arrival_load_mult if max_arrival_load_mult is not None
                                      else self.MAX_ARRIVAL_LOAD_MULT)
        self.max_arrival_load = self.arrival_load * self.max_arrival_load_mult  # абсолютный потолок вклада
        self.cost_scaling_exponent = cost_scaling_exponent           # эластичность задержки обработки от стоимости
        self.cost_scaling_reference = {                              # референсы нормировки стоимости по типам
            **self.DEFAULT_COST_SCALING_REFERENCE, **(cost_scaling_reference or {})}
        self.network_cost_scaling_exponent = network_cost_scaling_exponent  # эластичность сетевой компоненты
        self.queue_nonlinear_enabled = bool(queue_nonlinear_enabled)  # нелинейная (M/M/1) задержка очереди
        self.queue_rho_cap = queue_rho_cap if queue_rho_cap is not None else self.QUEUE_RHO_CAP
        self.queue_rho_reference = (queue_rho_reference if queue_rho_reference is not None
                                    else self.QUEUE_RHO_REFERENCE)
        self.stochastic_degradation_enabled = bool(stochastic_degradation_enabled)  # включены ли случайные замедления
        self.stochastic_degradation_prob = float(stochastic_degradation_prob)  # вероятность старта замедления за шаг
        self.stochastic_degradation_duration_range = tuple(stochastic_degradation_duration_range)  # длительность, шагов
        self.stochastic_degradation_health_range = tuple(stochastic_degradation_health_range)  # диапазон health_factor

    @staticmethod
    def parse_service_base(raw):
        """Разобрать service_base из конфига в словарь {(тип, движок): время_мс}.

        Принимает ключи-строки вида 'analytic_row' / 'insert_col' (формат config.yaml)
        и готовые ключи-кортежи (тип, движок). Неизвестный тип/движок или неположительное
        время - ошибка.
        """
        parsed = {}                                                  # результат разбора
        for key, value in (raw or {}).items():                       # перебираем переданные значения
            if isinstance(key, tuple):                               # ключ уже в виде (тип, движок)
                qtype, engine = key
            else:                                                    # ключ-строка '<тип>_<движок>'
                qtype, _, engine_name = str(key).rpartition("_")     # делим по последнему '_'
                engine = _ENGINE_BY_NAME.get(engine_name)            # имя движка -> код движка
            if qtype not in _QTYPES or engine not in (ROW, COL):     # допустимы только известные типы и движки
                raise ValueError(
                    f"Неизвестный ключ service_base: {key!r}. Ожидается '<тип>_<row|col>', "
                    f"тип из {list(_QTYPES)}")
            if float(value) <= 0:                                    # время обслуживания должно быть положительным
                raise ValueError(f"service_base[{key!r}] должен быть > 0, получено {value}")
            parsed[(qtype, engine)] = float(value)                   # сохраняем в формате (тип, движок)
        return parsed                                                # словарь для переопределения умолчаний

    @classmethod
    def normalize_reward_weights(cls, raw):
        """Привести веса из конфига к внутренним ключам (допускается суффикс `_weight`).

        Неизвестный ключ - ошибка: раньше такие ключи молча игнорировались.
        """
        weights = dict(cls.DEFAULT_REWARD_WEIGHTS)                   # старт с весов по умолчанию
        for key, value in (raw or {}).items():                       # перебираем переданные веса
            name = key[:-len(_WEIGHT_SUFFIX)] if key.endswith(_WEIGHT_SUFFIX) else key  # убираем суффикс
            if name not in cls.DEFAULT_REWARD_WEIGHTS:               # опечатка или лишний ключ
                raise ValueError(
                    f"Неизвестный ключ веса reward: '{key}'. "
                    f"Допустимо: {sorted(cls.DEFAULT_REWARD_WEIGHTS)}")
            weights[name] = float(value)                             # значение из конфига перекрывает умолчание
        return weights                                               # итоговые веса

    def set_external_thresholds(self, thresholds):
        """Подключить общий профиль адаптивного порога reward (одинаковый для всех методов)."""
        self._external_thresholds = np.asarray(thresholds)           # сохраняем как numpy-массив для индексации

    def set_intensity_profile(self, profile):
        """Подключить профиль интенсивности по шагам (значение > 0 на каждый шаг; 1.0 = базовая нагрузка)."""
        arr = np.asarray(profile, dtype=float)                       # профиль в numpy
        if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all() or (arr <= 0).any():
            raise ValueError("Профиль интенсивности: одномерный непустой массив положительных чисел")
        self._intensity = arr                                        # сохраняем профиль

    def _intensity_at(self, t):
        """Интенсивность на шаге t (нумерация с 1); без профиля - 1.0, за концом профиля - последнее значение."""
        if self._intensity is None:
            return 1.0
        return float(self._intensity[min(t - 1, len(self._intensity) - 1)])

    @staticmethod
    def _drain(node, intensity):
        """Сколько очереди узел разгружает за шаг: service_rate / (health_factor * intensity)."""
        return node.service_rate / (node.health_factor * intensity)  # замедленный узел и всплеск потока разгружают меньше

    def schedule_degradation(self, engine, node_idx, start_q, end_q,
                             health_factor=1.0, is_down=False, ramp_queries=0):
        """Зарегистрировать запланированную деградацию узла на интервале [start_q, end_q)."""
        ramp_queries = min(ramp_queries, max(0, (end_q - start_q) // 2))  # рампа не длиннее половины окна
        self._degradation_events.append(dict(                        # сохраняем параметры события
            engine=engine, node_idx=node_idx, start=start_q, end=end_q,
            health_factor=health_factor, is_down=is_down, ramp_queries=ramp_queries))

    def _all_nodes(self):
        """Все узлы: сначала ROW, затем COL."""
        return self.row_nodes + self.col_nodes                       # конкатенация списков узлов

    def _reset_nodes_health(self):
        """Вернуть все узлы в норму перед наложением деградаций текущего шага.

        Состояние шага собирается заново: норма -> расписание -> случайные замедления.
        Благодаря этому узел возвращается к health_factor = 1.0 сразу после окончания любого замедления.
        """
        for node in self._all_nodes():                               # проходим по всем узлам
            node.health_factor = 1.0                                 # норма
            node.is_down = False                                     # узел доступен

    def _scheduled_health(self, ev):
        """health_factor запланированного события в момент self._t (с линейной рампой)."""
        t, start, end, ramp = self._t, ev["start"], ev["end"], ev["ramp_queries"]  # текущий шаг и параметры
        target = ev["health_factor"]                                 # целевое замедление в пике
        if t < start or t >= end:                                    # вне окна события
            return 1.0                                               # узел здоров
        if ramp <= 0:                                                # рампа не задана
            return target                                            # мгновенный скачок до цели
        if t < start + ramp:                                         # фаза нарастания
            return 1.0 + (t - start) / ramp * (target - 1.0)         # линейный подъём от 1.0 к цели
        if t < end - ramp:                                           # фаза плато
            return target                                            # держим цель
        return 1.0 + (end - t) / ramp * (target - 1.0)               # фаза спада к 1.0

    def _apply_scheduled_degradation(self):
        """Наложить запланированные события; несколько событий на одном узле объединяются."""
        for ev in self._degradation_events:                          # проходим по всем событиям
            nodes = self.row_nodes if ev["engine"] == ROW else self.col_nodes  # кластер события
            node = nodes[ev["node_idx"]]                             # целевой узел
            active = ev["start"] <= self._t < ev["end"]              # активно ли событие сейчас
            node.is_down = node.is_down or (bool(ev["is_down"]) and active)  # полный отказ: если любое событие требует
            node.health_factor = max(node.health_factor, self._scheduled_health(ev))  # берём сильнейшее замедление

    def _apply_stochastic_degradation(self):
        """Наложить случайные кратковременные ("мерцающие") замедления узлов.

        ЦЕЛЬ. Запланированные события (секция degradation) занимают лишь часть эпизода. Случайные замедления
        создают отклонения состояния кластеров от нормы РАВНОМЕРНО по всему эпизоду, независимо от расписания.
        Замысел: признаки row_degradation / col_degradation в state_vector и очереди, растущие на замедленном узле,
        дают сигнал, доступный политикам, которые читают состояние (бандит, GBM, RL), но не правилу по стоимости.
        ОГРАНИЧЕНИЕ. Политика выбирает только движок; узел внутри кластера выбирается по минимальной очереди
        (_select_node). Благодаря разгрузке, зависящей от health_factor, замедленный узел копит очередь и
        выбирается реже, но политика этим не управляет. Параметры не калиброваны по внешним данным (дизайн).
        После окончания эпизода замедления узел возвращается в норму (см. _reset_nodes_health).
        """
        if not self.stochastic_degradation_enabled:                  # функция выключена в конфиге
            return                                                   # ничего не делаем
        lo_dur, hi_dur = self.stochastic_degradation_duration_range  # границы длительности эпизода
        lo_h, hi_h = self.stochastic_degradation_health_range        # границы health_factor эпизода
        for node in self._all_nodes():                               # по всем узлам
            if node.is_down:                                         # на отказавший узел замедление не накладываем
                continue                                             # следующий узел
            if node._flicker_remaining > 0:                          # эпизод замедления уже идёт
                node._flicker_remaining -= 1                         # один шаг эпизода прошёл
                node.health_factor = max(node.health_factor, node._flicker_health_factor)  # поддерживаем замедление
                if node._flicker_remaining == 0:                     # эпизод закончился
                    node._flicker_health_factor = 1.0                # сбрасываем целевое значение
            elif self._rng_degr.random() < self.stochastic_degradation_prob:  # с малой вероятностью стартует новый эпизод
                node._flicker_remaining = int(self._rng_degr.integers(lo_dur, hi_dur + 1))  # длительность эпизода
                node._flicker_health_factor = float(self._rng_degr.uniform(lo_h, hi_h))  # сила замедления
                node.health_factor = max(node.health_factor, node._flicker_health_factor)  # применяем сразу

    @staticmethod
    def _select_node(healthy, u):
        """Выбрать наименее загруженный узел; ничьи разрешаются числом u из [0, 1)."""
        min_q = min(n.queue for n in healthy)                        # минимальная длина очереди среди кандидатов
        candidates = [n for n in healthy if n.queue - min_q < 1e-6]  # все узлы с (почти) минимальной очередью
        return candidates[min(int(u * len(candidates)), len(candidates) - 1)]  # выбор среди равных по u

    def _nodes_with_capacity(self, nodes):
        """Живые узлы, у которых (при включённом admission control) есть запас очереди."""
        healthy = [n for n in nodes if not n.is_down]                # отбрасываем отказавшие узлы
        if not self.admission_control_enabled:                       # защита выключена
            return healthy                                           # проверка очереди не нужна
        return [n for n in healthy if n.queue < n.max_queue]         # оставляем узлы с запасом ёмкости

    def valid_actions(self, query):
        """Допустимые движки: запросы со строгой согласованностью - только ROW."""
        return [ROW] if query.strict_consistency else [ROW, COL]    # COL недоступен для строгих транзакций

    @staticmethod
    def _cluster_features(nodes):
        """Мин. очередь, доля работоспособных узлов и средний health_factor кластера."""
        healthy = [n for n in nodes if not n.is_down]                # живые узлы кластера
        healthy_frac = len(healthy) / len(nodes)                     # доля работоспособных узлов
        min_queue = min((n.queue for n in healthy), default=50.0)    # минимальная очередь; 50 = "все мертвы"
        avg_health = float(np.mean([n.health_factor for n in healthy])) if healthy else 1.0  # средняя деградация
        return min_queue, healthy_frac, avg_health                   # три агрегированных признака

    def state_vector(self, query):
        """11-мерный вектор состояния: то, что видит любая политика."""
        qcode = {"insert": 0, "analytic": 1, "transactional": 2}[query.qtype]  # числовой код типа запроса
        row_q, row_health, row_degradation = self._cluster_features(self.row_nodes)  # признаки ROW
        col_q, col_health, col_degradation = self._cluster_features(self.col_nodes)  # признаки COL
        return np.array([
            qcode,                                  # тип запроса (0/1/2)
            np.log1p(query.cost),                   # логарифм стоимости запроса
            float(query.strict_consistency),        # требуется ли строгая согласованность
            row_q, row_health,                      # мин. очередь и доля работоспособных узлов ROW
            col_q, col_health,                      # то же для COL
            self.col_cache_warmth,                  # прогретость кэша COL
            self.col_repl_lag,                      # лаг репликации
            row_degradation, col_degradation,       # средний health_factor кластеров
        ], dtype=np.float32)                        # float32 для совместимости с PyTorch

    def step(self, query, action):
        """Обработать один запрос выбранным движком; вернуть (latency, reward, imbalance, info)."""
        self._t += 1                                                 # номер текущего запроса
        z_net, z_noise, z_rej = self._rng_noise.standard_normal(3)   # всегда 3 числа шума, независимо от действия
        u_sel = float(self._rng_node.random())                       # всегда 1 число для разрешения ничьих
        intensity = self._intensity_at(self._t)                      # интенсивность потока на этом шаге

        self._reset_nodes_health()                                   # 1) все узлы в норму
        self._apply_scheduled_degradation()                          # 2) запланированные деградации
        self._apply_stochastic_degradation()                         # 3) случайные замедления

        nodes = self.row_nodes if action == ROW else self.col_nodes  # кластер выбранного движка
        healthy = [n for n in nodes if not n.is_down]                # его живые узлы
        used_action, failover_penalty = action, 0.0                  # реально используемый движок и штраф failover

        if not healthy:                                              # случай 1: кластер полностью недоступен
            if query.strict_consistency:                             # строгим запросам запасного варианта нет
                info = dict(node_id="timeout", network_ms=0.0, processing_ms=self.TIMEOUT_MS)
                return self.TIMEOUT_MS, -10.0, 1.0, info             # таймаут с большим штрафом
            alt = self.col_nodes if action == ROW else self.row_nodes  # альтернативный кластер
            if not [n for n in alt if not n.is_down]:                # и он недоступен
                info = dict(node_id="timeout", network_ms=0.0, processing_ms=self.TIMEOUT_MS)
                return self.TIMEOUT_MS, -10.0, 1.0, info             # оба кластера недоступны
            used_action, failover_penalty = (COL if action == ROW else ROW), 15.0  # переключаемся с штрафом
            available = self._nodes_with_capacity(                   # узлы альтернативы с запасом очереди
                self.row_nodes if used_action == ROW else self.col_nodes)
        else:                                                        # запрошенный кластер жив
            available = self._nodes_with_capacity(nodes)             # узлы с запасом очереди

        if not available:                                            # случай 2: узлы живы, очередь заполнена
            alt_nodes = self.col_nodes if used_action == ROW else self.row_nodes  # альтернативный кластер
            alt_available = ([] if query.strict_consistency          # строгим запросам на COL нельзя
                             else self._nodes_with_capacity(alt_nodes))
            if alt_available:                                        # в альтернативе есть место
                used_action = COL if used_action == ROW else ROW     # перенаправляем запрос
                available = alt_available                            # работаем с узлами альтернативы
                failover_penalty = max(failover_penalty, self.admission_reroute_penalty_ms)  # штраф перенаправления
            else:                                                    # места нет нигде: запрос отклоняется
                reject_latency = self.reject_timeout_ms * float(np.exp(0.15 * z_rej))  # lognormal(0, 0.15)
                info = dict(node_id="admission_rejected", network_ms=0.0,
                            processing_ms=float(reject_latency), admission_rejected=True)
                reward = (-(reject_latency / max(self.INITIAL_THRESHOLD_MS, 1.0))  # штраф пропорционален задержке
                          - self.reward_weights["sla_violation"])    # плюс штраф за нарушение SLA
                return reject_latency, reward, 0.0, info             # результат отклонённого запроса

        node = self._select_node(available, u_sel)                   # наименее загруженный доступный узел
        base = self.service_base[(query.qtype, used_action)] * node.health_factor  # базовое время с учётом деградации
        cache_penalty = ((1.0 - self.col_cache_warmth) * 15.0        # штраф за холодный кэш COL
                         if used_action == COL and query.qtype == "analytic" else 0.0)
        lag_penalty = self.col_repl_lag * 10.0 if used_action == COL else 0.0  # штраф за лаг репликации (только COL)

        if self.queue_nonlinear_enabled:                             # нелинейное (M/M/1-подобное) ожидание
            capacity = node.max_queue if node.max_queue < float("inf") else self.queue_rho_reference  # ёмкость узла
            rho = min(node.queue / capacity, self.queue_rho_cap) if capacity > 0 else 0.0  # загрузка с потолком
            queue_wait = base * (rho / (1.0 - rho))                  # W_q ~ base * rho / (1 - rho)
        else:                                                        # прежнее линейное ожидание
            queue_wait = node.queue * base * 0.5

        network = node.base_rtt_ms + abs(z_net) * (node.base_rtt_ms * 0.2 + 1e-6)  # RTT + положительный джиттер
        noise = float(np.exp(0.25 * z_noise))                        # мультипликативный шум lognormal(0, 0.25)

        cost_ratio = query.cost / self.cost_scaling_reference.get(   # стоимость относительно типичной для типа
            query.qtype, self.COST_LOAD_REFERENCE)
        scale_processing = noise * (cost_ratio ** self.cost_scaling_exponent)  # масштаб времени обработки
        scale_network = noise * (cost_ratio ** self.network_cost_scaling_exponent)  # масштаб сетевой компоненты
        fixed_col = self.col_fixed_overhead_ms if used_action == COL else 0.0  # фиксированная добавка COL (не зависит от cost)
        processing_ms = ((base + cache_penalty + lag_penalty + queue_wait  # время обработки на узле
                          + failover_penalty) * scale_processing + fixed_col)  # добавка ПОСЛЕ масштабирования стоимостью
        network_ms = network * scale_network                         # сетевая компонента
        latency = processing_ms + network_ms                         # итоговая задержка запроса

        if self.load_scales_with_cost:                               # вклад запроса в очередь зависит от стоимости
            ref = self.cost_load_reference.get(query.qtype, self.COST_LOAD_REFERENCE)  # референс ПО ТИПУ запроса
            arrival_load = min(self.arrival_load * (query.cost / ref), self.max_arrival_load)  # с потолком
        else:                                                        # фиксированный вклад
            arrival_load = self.arrival_load
        arrival_load *= self.load_multiplier                         # общий множитель интенсивности нагрузки
        used_cluster = self.row_nodes if used_action == ROW else self.col_nodes  # кластер, обслуживший запрос
        for n in used_cluster:                                       # обновляем очереди этого кластера
            n.queue = max(0.0, n.queue - self._drain(n, intensity)) + (arrival_load if n is node else 0.0)  # обслужили + новая нагрузка
            n.queue = min(n.queue, n.max_queue)                      # очередь не выше предела
        other_cluster = self.col_nodes if used_action == ROW else self.row_nodes  # второй кластер
        for n in other_cluster:                                      # там нагрузка не добавляется
            n.queue = max(0.0, n.queue - self._drain(n, intensity))  # только обслуживание

        if used_action == COL and query.qtype == "analytic":         # аналитика на COL
            self.col_cache_warmth = min(1.0, self.col_cache_warmth + 0.05)  # кэш разогревается
        else:                                                        # иначе
            self.col_cache_warmth = max(0.0, self.col_cache_warmth - 0.02)  # кэш остывает
        if query.qtype in ("insert", "transactional") and used_action == ROW:  # запись на ROW
            self.col_repl_lag = min(1.0, self.col_repl_lag + 0.03)   # лаг репликации растёт
        else:                                                        # иначе
            self.col_repl_lag = max(0.0, self.col_repl_lag - 0.05)   # лаг снижается

        imbalance = abs(np.mean([n.queue for n in self.row_nodes])   # дисбаланс средних очередей ROW и COL
                        - np.mean([n.queue for n in self.col_nodes]))
        congestion_penalty = node.queue                              # очередь выбранного узла после шага

        if self._external_thresholds is not None:                    # общий профиль порога задан
            idx = min(self._t - 1, len(self._external_thresholds) - 1)  # индекс шага в профиле
            adaptive_threshold = float(self._external_thresholds[idx])  # порог из профиля
        elif len(self._lat_history) >= 20:                           # достаточно собственной истории
            adaptive_threshold = max(self.LAT_FLOOR_MS,              # скользящий p95 с нижней границей
                                     float(np.percentile(self._lat_history, 95)))
        else:                                                        # истории мало
            adaptive_threshold = self.INITIAL_THRESHOLD_MS           # начальный порог
        self._lat_history.append(latency)                            # пополняем историю задержек

        sla_violation = float(latency > adaptive_threshold)          # превышен ли адаптивный порог
        w = self.reward_weights                                      # короткая ссылка на веса
        reward = (-(latency / adaptive_threshold) - w["imbalance"] * imbalance  # нормированная задержка и дисбаланс
                  - w["congestion"] * congestion_penalty - w["sla_violation"] * sla_violation  #  превышение адаптивного порога
                  - w["failover"] * (1.0 if failover_penalty else 0.0))  # штраф за failover
        info = dict(node_id=node.node_id, network_ms=float(network_ms),  # диагностическая информация шага
                    processing_ms=float(processing_ms),
                    adaptive_threshold_ms=float(adaptive_threshold),
                    admission_rejected=False)
        return latency, reward, imbalance, info                      # всё, что нужно вызывающему коду