# src/dqn_agent.py
"""
RL-агент (DQN) для маршрутизации запросов: Q-сеть, приоритизированный
replay-буфер на sum-tree, эпсилон-разведка с расписанием, safety-откат,
Double DQN, target-сеть, защитное правило для хвоста стоимости аналитики.
"""
import math                                                      # exp для порога защитного правила
# скользящее окно задержек
from collections import deque

# массивы и генераторы случайных чисел
import numpy as np
# тензоры и обучение
import torch
# слои нейросети
import torch.nn as nn

# код колоночного движка (действие защитного правила по умолчанию)
from src.environment import COL


class QNet(nn.Module):
    """Полносвязная нейросеть, аппроксимирующая Q(s,a) - ценность действия a в состоянии s."""

    def __init__(self, dim, n_actions=2, hidden_size=32, n_hidden_layers=2):
        # инициализация базового класса nn.Module
        super().__init__()
        # список слоёв и текущая входная размерность
        layers, in_dim = [], dim
        # строим n_hidden_layers скрытых слоёв
        for _ in range(n_hidden_layers):
            # линейный слой + нелинейность ReLU
            layers += [nn.Linear(in_dim, hidden_size), nn.ReLU()]
            # следующий слой принимает hidden_size входов
            in_dim = hidden_size
        # выходной слой: по одному значению на каждое действие
        layers.append(nn.Linear(in_dim, n_actions))
        # собираем все слои в единый последовательный модуль
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # прямой проход: состояние -> вектор Q-значений
        return self.net(x)


class SumTree:
    """Дерево отрезков для хранения приоритетов PER - сэмплирование и обновление за O(log n)."""

    def __init__(self, capacity):
        # максимальное число листьев (= размер буфера)
        self.capacity = capacity
        # массив узлов дерева (внутренние + листья)
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        # позиция записи следующего перехода (кольцо)
        self.write = 0
        # число реально записанных переходов
        self.n_entries = 0

    def total(self):
        # сумма всех приоритетов = значение в корне
        return self.tree[0]

    def add(self, priority):
        """Записать новый приоритет в следующий слот по кольцу; вернуть индекс слота."""
        slot = self.write                                        # текущая позиция записи
        # индекс соответствующего листа в массиве tree
        leaf_idx = slot + self.capacity - 1
        # записываем приоритет и обновляем родителей
        self.update(leaf_idx, priority)
        # сдвигаем указатель записи по кольцу
        self.write = (self.write + 1) % self.capacity
        # счётчик заполненности не выше capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)
        # индекс слота нужен для хранилища данных
        return slot

    def update(self, leaf_idx, priority):
        """Изменить приоритет листа и распространить изменение вверх по дереву."""
        change = priority - \
            self.tree[leaf_idx]                  # разница между новым и старым приоритетом
        # записываем новое значение в лист
        self.tree[leaf_idx] = priority
        # начинаем подъём с этого листа
        idx = leaf_idx
        while idx != 0:                                          # пока не дошли до корня
            # переходим к родителю
            idx = (idx - 1) // 2
            # прибавляем разницу к сумме родителя
            self.tree[idx] += change

    def get(self, s):
        """Найти лист, соответствующий случайному числу s из диапазона [0, total()]."""
        idx = 0                                                  # начинаем поиск с корня
        while True:
            left = 2 * idx + 1                                   # индекс левого потомка
            right = left + 1                                     # индекс правого потомка
            # потомков нет - дошли до листа
            if left >= len(self.tree):
                break
            # s попадает в левое поддерево
            if s <= self.tree[left]:
                idx = left                                       # спускаемся влево
            else:
                # вычитаем сумму левого поддерева
                s -= self.tree[left]
                idx = right                                      # спускаемся вправо
        # индекс листа -> индекс данных буфера
        data_idx = idx - self.capacity + 1
        # лист, его приоритет, индекс данных
        return idx, self.tree[idx], data_idx


class PrioritizedReplayBuffer:
    """Приоритизированный replay-буфер: переходы (s,a,r,s') в numpy-массивах + приоритеты в sum-tree."""

    def __init__(self, capacity, state_dim, alpha=0.6, beta_start=0.4, beta_frames=20000,
                 eps=1e-3, seed=0):
        # ёмкость буфера и размерность состояния
        self.capacity, self.state_dim = capacity, state_dim
        self.alpha, self.beta_start, self.beta_frames, self.eps = alpha, beta_start, beta_frames, eps  # параметры PER
        # локальный генератор случайных чисел
        self.rng = np.random.default_rng(seed)
        # структура для хранения и сэмплирования приоритетов
        self.tree = SumTree(capacity)
        # максимальный "сырой" приоритет (для новых переходов)
        self.max_priority = 1.0
        # счётчик вызовов sample() (для расписания beta)
        self._frame = 0
        self.states = np.zeros((capacity, state_dim),
                               dtype=np.float32)       # массив состояний s
        # массив следующих состояний s'
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        # массив выбранных действий a
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(
            capacity, dtype=np.float32)      # массив наград r

    def __len__(self):
        # текущее число сохранённых переходов
        return self.tree.n_entries

    def add(self, state, action, reward, next_state):
        """Добавить переход с максимальным текущим приоритетом (чтобы он был выбран хотя бы раз)."""
        slot = self.tree.add(
            self.max_priority ** self.alpha)    # регистрируем приоритет, получаем слот записи
        # записываем состояние
        self.states[slot] = state
        # записываем действие
        self.actions[slot] = action
        # записываем награду
        self.rewards[slot] = reward
        # записываем следующее состояние
        self.next_states[slot] = next_state

    def _beta(self):
        """Коэффициент коррекции смещения importance-sampling: линейный рост от beta_start до 1.0."""
        self._frame += 1                                         # увеличиваем счётчик кадров
        # доля пройденного пути роста beta
        frac = min(1.0, self._frame / self.beta_frames)
        # текущее значение beta
        return self.beta_start + frac * (1.0 - self.beta_start)

    def sample(self, batch_size):
        """Сэмплировать батч переходов пропорционально приоритетам (PER)."""
        n = len(
            self)                                            # число переходов в буфере
        total = self.tree.total()                                # суммарный приоритет
        # длина одного стратифицированного сегмента
        segment = total / batch_size
        # индексы листьев дерева
        leaf_idx = np.empty(batch_size, dtype=np.int64)
        # индексы данных в буфере
        data_idx = np.empty(batch_size, dtype=np.int64)
        # приоритеты выбранных переходов
        priorities = np.empty(batch_size, dtype=np.float64)
        # для каждого элемента батча
        for i in range(batch_size):
            # границы i-го сегмента
            lo, hi = segment * i, segment * (i + 1)
            # случайная точка внутри сегмента
            s = min(self.rng.uniform(lo, hi), total - 1e-6)
            # находим соответствующий лист
            li, p, di = self.tree.get(s)
            # сохраняем найденные индексы
            leaf_idx[i], priorities[i], data_idx[i] = li, p, di
        # вероятности выбора переходов
        probs = priorities / total
        # веса importance-sampling
        weights = (n * probs) ** (-self._beta())
        # нормировка весов (максимум = 1)
        weights /= weights.max()
        batch = {                                                # одна векторизованная выборка + тензоры PyTorch
            "states": torch.from_numpy(self.states[data_idx]),
            "actions": torch.from_numpy(self.actions[data_idx]),
            "rewards": torch.from_numpy(self.rewards[data_idx]),
            "next_states": torch.from_numpy(self.next_states[data_idx]),
        }
        # батч, индексы для обновления приоритетов, веса
        return batch, leaf_idx, weights

    def update_priorities(self, idx, td_errors):
        """Обновить приоритеты переходов по TD-ошибкам после шага обучения."""
        raw_priorities = np.abs(
            td_errors) + self.eps            # приоритет = |TD-ошибка| + eps
        # для каждого перехода в батче
        for leaf_idx, raw_p in zip(idx, raw_priorities):
            # обновляем приоритет в дереве
            self.tree.update(leaf_idx, float(raw_p) ** self.alpha)
        self.max_priority = max(self.max_priority, float(
            raw_priorities.max()))  # обновляем максимум


class DQNRouter:
    """Маршрутизатор на основе DQN: выбирает движок для запроса и обучается на собственном опыте."""

    def __init__(self, dim, gamma=0.9, lr=1e-3, buffer_size=10000, batch_size=256,
                 eps_base=0.05, eps_drift=0.25, eps_start=0.9, eps_decay_steps=5000,
                 target_sync_every=100, hidden_size=32, n_hidden_layers=2,
                 safety_enabled=True, drift_exploration_enabled=True, grad_steps_per_update=1,
                 train_interval=5,
                 per_alpha=0.6, per_beta_start=0.4, per_beta_frames=20000, per_eps=1e-3,
                 fallback=None, seed=0,
                 tail_shield_enabled=True,
                 tail_shield_qtypes=("analytic",),
                 tail_shield_cost_threshold=None,
                 tail_shield_action=COL,
                 cost_distributions=None,
                 tail_shield_sigma_mult=2.5):
        # защитное правило (tail shield): для запросов из tail_shield_qtypes со стоимостью выше порога решение
        # принудительно принимается правилом (по умолчанию - уход на COL), а не Q-сетью и не eps-разведкой.
        # Сеть при этом ВСЁ РАВНО обучается на таких переходах (observe/_train_step выполняются как обычно).
        # Порог = exp(mu + k * sigma) по параметрам workload.cost_distributions (k = tail_shield_sigma_mult),
        # либо задаётся явно словарём tail_shield_cost_threshold = {qtype: порог}.
        # Множитель 2,5 выбран по предварительным прогонам с seed 1000 и 1004, не входящим в оценочный набор 2000–2029
        # откат к эвристике невозможен без самой эвристики
        if safety_enabled and fallback is None:
            raise ValueError(
                "safety_enabled=True требует fallback (маршрутизатор-эвристику)")
        # фиксируем seed PyTorch для воспроизводимости весов
        torch.manual_seed(seed)
        self.q = QNet(dim, hidden_size=hidden_size,
                      n_hidden_layers=n_hidden_layers)         # основная Q-сеть
        self.q_target = QNet(dim, hidden_size=hidden_size,
                             n_hidden_layers=n_hidden_layers)  # целевая сеть
        # изначально веса target = веса основной сети
        self.q_target.load_state_dict(self.q.state_dict())
        # оптимизатор Adam для основной сети
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        # коэффициент дисконтирования и размер батча
        self.gamma, self.batch_size = gamma, batch_size
        self.buffer = PrioritizedReplayBuffer(buffer_size, dim, alpha=per_alpha, beta_start=per_beta_start,
                                              beta_frames=per_beta_frames, eps=per_eps, seed=seed)  # PER-буфер
        # градиентных шагов на один обучающий вызов
        self.grad_steps_per_update = grad_steps_per_update
        # раз в сколько шагов среды запускать обучение
        self.train_interval = max(1, train_interval)
        # базовый эпсилон и эпсилон при дрейфе
        self.eps_base, self.eps_drift = eps_base, eps_drift
        # начальный эпсилон и длина затухания
        self.eps_start, self.eps_decay_steps = eps_start, eps_decay_steps
        # период синхронизации target-сети
        self.target_sync_every = target_sync_every
        # включён ли откат к эвристике при аномалиях
        self.safety_enabled = bool(safety_enabled)
        # включён ли всплеск разведки при дрейфе
        self.drift_exploration_enabled = bool(drift_exploration_enabled)
        self.fallback = fallback                                 # эвристика-резерв
        # генератор случайных чисел для разведки
        self.rng = np.random.default_rng(seed)
        # скользящее окно последних 50 задержек
        self._hist = deque(maxlen=50)
        # число оставшихся шагов режима "откат к эвристике"
        self._cooldown = 0
        self._online_steps = 0                                   # счётчик онлайн-шагов
        # последнее использованное значение эпсилон
        self.last_eps = eps_start

        self.tail_shield_enabled = bool(
            tail_shield_enabled)     # глобальный флаг защитного правила
        # типы запросов под защитой
        self.tail_shield_qtypes = set(tail_shield_qtypes)
        # действие, которое принудительно выбирает защитное правило
        self.tail_shield_action = tail_shield_action
        self.tail_shield_cost_threshold = (                      # пороги защитного правилао по типам запросов
            self._build_shield_thresholds(tail_shield_cost_threshold, cost_distributions,
                                          tail_shield_sigma_mult, tail_shield_qtypes)
            if self.tail_shield_enabled else {})
        # решение последнего шага принято защитным правилом?
        self._last_shielded = False
        # вектор состояния последнего решения (для observe)
        self._last_x = None

    @staticmethod
    def _build_shield_thresholds(explicit, cost_distributions, sigma_mult, qtypes):
        """Пороги защитного правила: явные, либо exp(mu + k*sigma) по cost_distributions. Иначе - ошибка."""
        if explicit is not None:                                 # пороги заданы явно
            return dict(explicit)
        if cost_distributions is None:                           # не из чего считать - не угадываем молча
            raise ValueError(
                "Для tail_shield нужен tail_shield_cost_threshold или cost_distributions")
        # итоговые пороги по типам
        thresholds = {}
        for qtype in qtypes:                                     # по каждому защищаемому типу
            if qtype not in cost_distributions:                  # для типа нет параметров распределения
                raise ValueError(f"В cost_distributions нет типа '{qtype}'")
            # параметры логнормального распределения
            p = cost_distributions[qtype]
            # порог = exp(mu + k*sigma)
            thresholds[qtype] = math.exp(p["mu"] + sigma_mult * p["sigma"])
        return thresholds

    def _drift_detected(self):
        """Эвристика дрейфа: среднее последних 10 задержек против предыдущих 40."""
        if len(self._hist) < 50:                                 # недостаточно данных
            return False
        # история в numpy-массив
        a = np.array(self._hist)
        # последние 10 заметно хуже предыдущих
        return a[-10:].mean() > 1.5 * a[:-10].mean() + 1e-6

    def _current_eps(self):
        """Текущий эпсилон: линейное затухание + возможный всплеск при дрейфе."""
        if self._online_steps < self.eps_decay_steps:            # фаза затухания ещё идёт
            frac = self._online_steps / \
                max(self.eps_decay_steps, 1)  # доля пройденного пути
            base = self.eps_start + frac * \
                (self.eps_base - self.eps_start)  # линейная интерполяция
        else:
            # после затухания - базовое значение
            base = self.eps_base
        # достигнут ли минимум эпсилон
        at_minimum = base <= self.eps_base + 1e-9
        if self.drift_exploration_enabled and at_minimum and self._drift_detected():  # всплеск только на минимуме
            return self.eps_drift
        return base

    def _tail_shield_action(self, query, valid_actions):
        """Принудительное действие защитного правила для этого запроса либо None, если защитное правило не применяется.

        Условия: защитное правило включёно; тип запроса защищён; cost строго выше порога; действие защитного правила допустимо сейчас.
        """
        if not self.tail_shield_enabled or query.qtype not in self.tail_shield_qtypes:
            # защитное правило к этому запросу не применяется
            return None
        limit = self.tail_shield_cost_threshold.get(
            query.qtype)  # порог для этого типа
        if limit is None or query.cost <= limit:                 # запрос не попадает в защищаемый хвост
            return None
        if self.tail_shield_action not in valid_actions:         # нужный движок сейчас недоступен
            return None
        # защитное правило перехватывает решение
        return self.tail_shield_action

    def route(self, query, env, valid_actions):
        """Выбрать действие (движок) для текущего запроса."""
        self._last_x = env.state_vector(
            query)                   # запоминаем состояние для observe()
        self.last_eps = self._current_eps()                      # эпсилон для графиков
        shielded_action = self._tail_shield_action(
            query, valid_actions)  # защитное правило проверяется ПЕРВЫМ
        if shielded_action is not None:
            self.last_eps = 0.0                                  # это не разведка
            self._last_shielded = True                           # решение принято защитным правилом
            return shielded_action
        self._last_shielded = False                              # обычный путь решения
        if self.safety_enabled and self._cooldown > 0:           # активен режим "откат к эвристике"
            self._cooldown -= 1                                  # уменьшаем остаток отката
            # решает эвристика
            return self.fallback.route(query, env, valid_actions)
        if self.rng.random() < self.last_eps:                    # с вероятностью эпсилон - случайное действие
            return int(self.rng.choice(valid_actions))
        with torch.no_grad():                                    # инференс без градиентов
            qv = self.q(torch.from_numpy(self._last_x)
                        ).numpy()  # Q-значения действий
        # действие с максимальным Q среди допустимых
        return max(valid_actions, key=lambda a: qv[a])

    def observe(self, action, reward, latency, next_query, next_env):
        """Обработать результат шага: сохранить переход и (возможно) обучиться."""
        self._hist.append(
            latency)                               # задержку в скользящее окно
        if self.safety_enabled and len(self._hist) >= 10 and latency > 10 * np.median(self._hist):
            # аномалия -> 20 шагов решает эвристика
            self._cooldown = 20
        # состояние для СЛЕДУЮЩЕГО запроса
        next_x = next_env.state_vector(next_query)
        # переход сохраняется всегда, в том числе после защитного правила
        self.buffer.add(self._last_x, action, reward, next_x)
        self._online_steps += 1                                  # счётчик онлайн-шагов
        if len(self.buffer) >= self.batch_size and self._online_steps % self.train_interval == 0:
            # несколько градиентных шагов
            for _ in range(self.grad_steps_per_update):
                self._train_step()
        if self._online_steps % self.target_sync_every == 0:     # периодическая синхронизация target-сети
            self.q_target.load_state_dict(self.q.state_dict())

    def _train_step(self):
        """Один шаг обучения на батче из PER-буфера (Double DQN)."""
        batch, idx, is_weights = self.buffer.sample(
            self.batch_size)  # батч + индексы + веса IS
        # текущие и следующие состояния
        xs, next_xs = batch["states"], batch["next_states"]
        # действия и награды
        actions, rewards = batch["actions"], batch["rewards"]
        weights = torch.from_numpy(is_weights.astype(
            np.float32))  # веса IS как тензор
        q_pred = self.q(xs).gather(1, actions.unsqueeze(1)
                                   ).squeeze(1)  # Q выбранных действий
        with torch.no_grad():                                    # цель считается без градиентов
            # Double DQN: действие выбирает основная сеть
            next_actions = self.q(next_xs).argmax(dim=1)
            q_next = self.q_target(next_xs).gather(
                # оценка - target-сеть
                1, next_actions.unsqueeze(1)).squeeze(1)
        target = rewards + self.gamma * q_next                   # цель Беллмана
        # TD-ошибки для приоритетов PER
        td_errors = (target - q_pred).detach().numpy()
        # взвешенная MSE-потеря
        loss = (weights * (q_pred - target) ** 2).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()   # обратный проход и шаг оптимизации
        # обновляем приоритеты переходов батча
        self.buffer.update_priorities(idx, td_errors)

    def pretrain(self, transitions, grad_steps=20):
        """Офлайн-претрейн: заполнить буфер историческими переходами и сделать несколько шагов обучения."""
        for x, a, r, nx in transitions:                          # по переходам из офлайн-лога
            # добавляем в буфер
            self.buffer.add(x, a, r, nx)
        # заданное число шагов обучения
        for _ in range(grad_steps):
            if len(self.buffer) >= self.batch_size:              # только если данных достаточно
                self._train_step()
        # синхронизируем target после претрейна
        self.q_target.load_state_dict(self.q.state_dict())
