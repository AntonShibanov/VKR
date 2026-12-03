# src/workload.py
"""
workload.py
Генератор потока запросов с фазами дрейфа нагрузки. Длина фазы, микс типов и интенсивность задаются в
config.yaml -> workload.phases; множитель cost_scale масштабирует стоимость ТОЛЬКО аналитических запросов
(insert и transactional им не затрагиваются). Интенсивность (intensity) поток запросов не меняет: она
передаётся в среду как профиль по шагам (см. intensity_profile) и влияет на скорость разгрузки очередей.
"""
from dataclasses import dataclass                  # автогенерация __init__/__repr__ для запроса

import numpy as np                                 # генератор случайных чисел и массивы

QTYPES = ("insert", "analytic", "transactional")   # порядок типов в mix: [insert, analytic, transactional]

# Дефолтный набор фаз - используется, если список фаз не задан в конфиге.
DEFAULT_PHASES = [
    dict(name="steady", length=6000, mix=(0.70, 0.20, 0.10), cost_scale=1.0, intensity=1.0,
         label_ru="Стабильный режим"),
    dict(name="insert_burst", length=6000, mix=(0.92, 0.05, 0.03), cost_scale=1.0, intensity=1.0,
         label_ru="Всплеск вставок"),
    dict(name="analytic_saturation", length=6000, mix=(0.40, 0.55, 0.05), cost_scale=1.0, intensity=1.0,
         label_ru="Насыщение аналитикой"),
    dict(name="scale_shift", length=6000, mix=(0.55, 0.30, 0.15), cost_scale=3.0, intensity=1.0,
         label_ru="Рост масштаба данных"),
]

# Дефолтные синтетические параметры логнормальной стоимости (используются, если в конфиге их нет).
DEFAULT_COST_DISTRIBUTIONS = {
    "insert": {"mu": 1.0, "sigma": 0.3},
    "analytic": {"mu": 3.5, "sigma": 0.6},
    "transactional": {"mu": 1.5, "sigma": 0.4},
}


@dataclass
class Query:
    qtype: str                    # тип запроса: 'insert' | 'analytic' | 'transactional'
    cost: float                   # условная "стоимость" (объём/сложность) запроса
    strict_consistency: bool      # требует ли запрос строгой согласованности (нельзя на COL)


def intensity_profile(phases_cfg, phase_names):
    """Профиль интенсивности по шагам: для каждого запроса - intensity его фазы (по умолчанию 1.0).

    phases_cfg - список фаз из конфига (None -> DEFAULT_PHASES); phase_names - массив названий фаз по запросам.
    """
    phases = phases_cfg if phases_cfg is not None else DEFAULT_PHASES           # источник описаний фаз
    by_name = {p["name"]: float(p.get("intensity", 1.0)) for p in phases}       # название фазы -> интенсивность
    unknown = set(np.unique(phase_names)) - set(by_name)                        # фазы потока, которых нет в конфиге
    if unknown:
        raise ValueError(f"Неизвестные фазы в потоке: {sorted(unknown)}")
    if any(v <= 0 for v in by_name.values()):                                   # нулевая/отрицательная интенсивность бессмысленна
        raise ValueError("intensity фазы должна быть > 0")
    return np.array([by_name[n] for n in phase_names], dtype=float)             # массив по шагам


class WorkloadGenerator:
    """Детерминированный (по seed) генератор потока запросов с дрейфом нагрузки."""

    def __init__(self, n_queries=1500, phase_len=None, seed=0, drift_enabled=True,
                 phases=None, cost_distributions=None):
        if n_queries < 1:                                            # пустой поток не имеет смысла
            raise ValueError("n_queries должен быть >= 1")
        self.n_queries = n_queries                                   # общее число запросов в эпизоде
        self.rng = np.random.default_rng(seed)                       # генератор случайных чисел потока
        self.drift_enabled = drift_enabled                           # включён ли переход между фазами
        self.phases = phases if phases is not None else self._phases_from_legacy(phase_len)  # список фаз
        self.cost_distributions = cost_distributions                 # параметры логнормальных распределений
        self._validate()                                             # ранний отказ при некорректной конфигурации

    def _validate(self):
        """Проверить фазы и параметры распределений; при ошибке - ValueError с понятным текстом."""
        for p in self.phases:                                        # по каждой фазе
            if p["length"] < 1:                                      # длина фазы должна быть положительной
                raise ValueError(f"Фаза '{p['name']}': length должен быть >= 1")
            mix = p["mix"]                                           # доли типов запросов
            if len(mix) != 3 or min(mix) < 0 or abs(sum(mix) - 1.0) > 1e-9:  # три неотрицательные доли, сумма = 1
                raise ValueError(f"Фаза '{p['name']}': mix должен содержать 3 неотрицательные доли с суммой 1")
            if p.get("cost_scale", 1.0) <= 0:                        # множитель стоимости должен быть положительным
                raise ValueError(f"Фаза '{p['name']}': cost_scale должен быть > 0")
            if p.get("intensity", 1.0) <= 0:                         # интенсивность должна быть положительной
                raise ValueError(f"Фаза '{p['name']}': intensity должна быть > 0")
        cd = self.cost_distributions                                 # параметры распределений (могут быть None)
        if cd is not None:                                           # если заданы - проверяем полноту и знак sigma
            for t in QTYPES:
                if t not in cd or cd[t]["sigma"] < 0:
                    raise ValueError(f"cost_distributions['{t}']: нужны mu и sigma >= 0")

    @staticmethod
    def _phases_from_legacy(phase_len):
        """Обратная совместимость: DEFAULT_PHASES с единой длиной phase_len (если указана)."""
        if phase_len is None:                                        # длина не задана
            return DEFAULT_PHASES                                    # берём дефолтные фазы как есть
        return [{**p, "length": phase_len} for p in DEFAULT_PHASES]  # одинаковая длина для всех фаз

    def _phase_for(self, i):
        """Определить, к какой фазе относится i-й запрос."""
        if not self.drift_enabled:                                   # дрейф выключен
            return self.phases[0]                                    # всегда первая фаза
        total = sum(p["length"] for p in self.phases)                # длина полного цикла фаз
        pos = i % total                                              # позиция внутри текущего цикла
        acc = 0                                                      # накопленная длина пройденных фаз
        for p in self.phases:                                        # ищем фазу, в которую попала позиция
            acc += p["length"]
            if pos < acc:
                return p
        return self.phases[-1]                                       # защита от погрешности округления

    def generate(self):
        """Сгенерировать список запросов и параллельный массив названий фаз."""
        cd = self.cost_distributions or DEFAULT_COST_DISTRIBUTIONS   # параметры конфига либо синтетические дефолты
        queries, phase_names = [], []                                # результирующие списки
        for i in range(self.n_queries):                              # запросы генерируются по одному
            phase = self._phase_for(i)                               # текущая фаза нагрузки
            p_ins, p_an, p_tx = phase["mix"]                         # доли типов запросов в этой фазе
            qtype = self.rng.choice(list(QTYPES), p=[p_ins, p_an, p_tx])  # случайный тип запроса
            if qtype == "insert":                                    # вставка
                cost = self.rng.lognormal(cd["insert"]["mu"], cd["insert"]["sigma"])
                strict = False                                       # вставку можно слать на любой движок
            elif qtype == "analytic":                                # аналитика
                cost = (self.rng.lognormal(cd["analytic"]["mu"], cd["analytic"]["sigma"])
                        * phase.get("cost_scale", 1.0))              # cost_scale масштабирует только аналитику
                strict = False
            else:                                                    # транзакция
                cost = self.rng.lognormal(cd["transactional"]["mu"], cd["transactional"]["sigma"])
                strict = True                                        # строгая согласованность: только ROW
            queries.append(Query(str(qtype), float(cost), strict))   # добавляем сформированный запрос
            phase_names.append(phase["name"])                        # запоминаем фазу для этого запроса
        return queries, np.array(phase_names)                        # запросы и массив названий фаз