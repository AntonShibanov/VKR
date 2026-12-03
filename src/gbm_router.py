# src/gbm_router.py
"""
Статическая ML-модель: два независимых регрессора задержки (ROW и COL), обученные ОДИН раз
на офлайн-логе, собранном бандитом. После fit() не дообучается.
"""
import logging                                                   # журнал вместо print

import numpy as np                                               # массивы
# градиентный бустинг sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

from src.environment import COL, ROW                             # коды движков

log = logging.getLogger(__name__)
# минимум наблюдений движка для обучения его регрессора
MIN_SAMPLES_PER_ENGINE = 10


class GBMRouter:
    """Выбирает движок с минимальной предсказанной задержкой."""

    def __init__(self):
        self.models = {                                          # по регрессору на движок
            ROW: HistGradientBoostingRegressor(max_depth=4, max_iter=100, random_state=0),
            COL: HistGradientBoostingRegressor(max_depth=4, max_iter=100, random_state=1),
        }
        # обучен ли регрессор каждого движка
        self._fitted = {ROW: False, COL: False}
        # сколько наблюдений получил каждый движок
        self.n_obs = {ROW: 0, COL: 0}

    def fit(self, X, actions, latencies):
        """Обучить регрессор каждого движка на тех строках лога, где выбирался этот движок."""
        X, actions, latencies = np.asarray(X), np.asarray(
            actions), np.asarray(latencies)  # в numpy
        if len(X) == 0:                                          # пустой лог - нечего обучать
            raise ValueError("Пустой офлайн-лог для GBM")
        # по каждому движку отдельно
        for engine in (ROW, COL):
            # строки лога с этим движком
            mask = actions == engine
            # запоминаем число наблюдений
            self.n_obs[engine] = int(mask.sum())
            if mask.sum() >= MIN_SAMPLES_PER_ENGINE:             # данных достаточно
                self.models[engine].fit(
                    X[mask], latencies[mask])  # обучаем регрессор
                # отмечаем обученным
                self._fitted[engine] = True
            else:
                log.warning(
                    "GBM: для движка %s только %d наблюдений - регрессор не обучен", engine, int(mask.sum()))

    def route(self, query, env, valid_actions):
        """Выбрать движок с минимальной предсказанной задержкой среди допустимых и обученных."""
        if len(valid_actions) == 1:                              # выбор предопределён (строгая согласованность)
            return valid_actions[0]
        # признаки в формате sklearn
        x = env.state_vector(query).reshape(1, -1)
        preds = {a: self.models[a].predict(
            x)[0] for a in valid_actions if self._fitted[a]}  # предсказания
        if not preds:                                            # ни один регрессор не обучен
            # безопасный дефолт (ROW)
            return valid_actions[0]
        # движок с минимальной предсказанной задержкой
        return min(preds, key=preds.get)
