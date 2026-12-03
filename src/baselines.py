# src/baselines.py
"""Эвристические бейзлайны: Round-Robin, хеширование, стоимостной порог, all-COL и all-ROW (нулевые бейзлайны)."""
import hashlib                                              # md5 для детерминированного хеширования номера запроса

from src.environment import ROW, COL                        # коды движков: 0 = строчный, 1 = колоночный


class RoundRobinRouter:
    """Циклический выбор движка из допустимых; состояние системы не использует."""

    def __init__(self):
        self._i = 0                                         # счётчик обработанных запросов

    def route(self, query, env, valid_actions):
        a = valid_actions[self._i % len(valid_actions)]     # по кругу берём следующий допустимый движок
        self._i += 1                                        # сдвигаем счётчик для следующего запроса
        return a


class HashRouter:
    """Выбор движка по md5 от номера запроса; состояние системы не использует."""

    def __init__(self):
        self._i = 0                                         # порядковый номер запроса

    def route(self, query, env, valid_actions):
        self._i += 1                                        # увеличиваем номер запроса
        h = int(hashlib.md5(str(self._i).encode()).hexdigest(), 16)  # хеш номера как большое целое
        return valid_actions[h % len(valid_actions)]        # остаток от деления выбирает движок


class CostThresholdRouter:
    """Дорогие запросы (cost > threshold) уходят на COL, остальные на ROW.

    Порог зависит от среды и подбирается experiments/tune_cost_threshold.py на tuning-сидах;
    значение хранится в config.yaml -> baselines.cost_threshold.
    """

    def __init__(self, threshold=10.0):
        if threshold < 0:                                   # отрицательный порог бессмыслен (cost > 0 всегда)
            raise ValueError(f"threshold должен быть >= 0, получено {threshold}")
        self.threshold = threshold                          # порог стоимости, разделяющий ROW и COL

    def route(self, query, env, valid_actions):
        if COL not in valid_actions:                        # строгая согласованность: COL недопустим
            return ROW
        return COL if query.cost > self.threshold else ROW  # дорогие -> COL, дешёвые -> ROW


class AllColRouter:
    """Нулевой бейзлайн: всегда COL, если допустимо, иначе ROW.

    Отвечает на вопрос "нужен ли вообще маршрутизатор": если лучший порог cost-threshold сливается
    с этим бейзлайном, содержательной маршрутизации в среде нет.
    """

    def route(self, query, env, valid_actions):
        return COL if COL in valid_actions else ROW         # всё нестрогое на COL, строгое на ROW


class AllRowRouter:
    """Диагностический бейзлайн для проверки среды: всегда ROW. В сравнение методов не входит."""

    def route(self, query, env, valid_actions):
        return ROW                                          # всё на ROW (допустим всегда)