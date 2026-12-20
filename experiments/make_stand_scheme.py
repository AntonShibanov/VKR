"""
make_stand_scheme.py
Схема экспериментального стенда для рисунка 2.1 главы 2.
Запуск: python make_stand_scheme.py  ->  stand_scheme.png (300 dpi)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FS = 9  # базовый размер шрифта


def box(ax, x, y, w, h, text, fc="white", ls="-", fs=FS):
    """Прямоугольник со скругленными углами и текстом по центру."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec="black", lw=1.1, ls=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, start, end, color="black", ls="-", rad=0.0):
    """Стрелка из точки start в точку end."""
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color=color, ls=ls,
                                connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


def cluster(ax, x, y, w, h, title, prefix, n_nodes, fc, note):
    """Кластер с узлами в один ряд."""
    box(ax, x, y, w, h, "", fc=fc)
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center", fontsize=FS, weight="bold")
    node_w, gap = 0.48, 0.1
    x0 = x + (w - (n_nodes * node_w + (n_nodes - 1) * gap)) / 2
    for i in range(n_nodes):
        box(ax, x0 + i * (node_w + gap), y + 0.62, node_w, 0.55, f"{prefix}_{i}", fs=7)
    ax.text(x + w / 2, y + 0.3, note, ha="center", va="center", fontsize=7.5)


fig, ax = plt.subplots(figsize=(14.5, 8))
ax.set_xlim(0, 14.4)
ax.set_ylim(0, 8)
ax.axis("off")

# Генератор нагрузки, промежуточный слой, контроль допуска
box(ax, 0.3, 3.4, 2.6, 1.4, "Генератор\nIoT-нагрузки\n(4 фазы дрейфа)", fc="#EAF2E3")
box(ax, 3.6, 2.9, 3.2, 2.4,
    "Промежуточный слой\nмаршрутизации\n\nRound-Robin, хеширование,\nправило по стоимости,\n"
    "статическая ML-модель,\nконтекстуальный бандит,\nRL-агент", fc="#FFF4D6", fs=8.5)
box(ax, 7.5, 3.4, 2.0, 1.4, "Контроль допуска\n(очередь узла <= 10,\nперенаправление,\nотказ)",
    fc="#F2F2F2", fs=8)

# Кластеры
cluster(ax, 10.2, 4.7, 3.6, 2.0, "Кластер ROW (строчный)", "row", 6, "#DCE9F7",
        "v = 0,3 ед./шаг на узел, RTT 0,3 мс")
cluster(ax, 10.2, 1.1, 3.6, 2.0, "Кластер COL (колоночный)", "col", 4, "#FBE3D0",
        "v = 0,25 ед./шаг на узел, RTT 2,0 мс, F = 10 мс")

# Деградация
box(ax, 10.2, 7.15, 3.6, 0.6, "Деградация: col_0 x5, row_1 x4,\nслучайные замедления узлов",
    fc="#FCE4E4", ls="--", fs=8)
arrow(ax, (12.0, 7.15), (12.0, 6.72), color="firebrick", ls="--")
arrow(ax, (13.95, 7.45), (13.85, 2.4), color="firebrick", ls="--")

# Прямой путь запроса
arrow(ax, (2.9, 4.1), (3.6, 4.1))
ax.text(3.25, 4.25, "запрос:\nтип, c,\nстрогость", ha="center", va="bottom", fontsize=7.5)
arrow(ax, (6.8, 4.1), (7.5, 4.1))
ax.text(7.15, 4.25, "движок", ha="center", va="bottom", fontsize=7.5)
arrow(ax, (9.5, 4.5), (10.2, 5.5))
ax.text(9.7, 5.15, "ROW", ha="center", fontsize=8)
arrow(ax, (9.5, 3.7), (10.2, 2.3))
ax.text(9.7, 2.85, "COL", ha="center", fontsize=8)

# Репликация и кэш
arrow(ax, (11.2, 4.7), (11.2, 3.1), color="#555555")
ax.text(11.3, 3.9, "репликация ROW -> COL\n(лаг L)", ha="left", va="center", fontsize=7.5,
        color="#555555")
ax.text(12.0, 0.8, "прогретость кэша COL (w)", ha="center", fontsize=7.5, color="#555555")

# Обратная связь: состояние, задержка, награда
arrow(ax, (10.2, 6.3), (5.2, 5.3), color="#1F4E79", rad=0.2)
ax.text(7.4, 6.6, "вектор состояния (11 признаков): очереди, доля работоспособных узлов,\n"
        "замедление кластеров, кэш, лаг", ha="center", fontsize=8, color="#1F4E79")
box(ax, 3.6, 0.5, 3.2, 1.3, "Задержка запроса, награда,\nметрики измеряемого окна",
    fc="#EFEFEF", fs=8.5)
arrow(ax, (10.2, 1.6), (6.8, 1.15), color="#444444", rad=-0.1)
arrow(ax, (5.2, 1.8), (5.2, 2.9), color="#444444")
ax.text(5.3, 2.35, "награда\n(онлайн-методы)", ha="left", va="center", fontsize=7.5,
        color="#444444")

plt.savefig("stand_scheme.png", dpi=300, bbox_inches="tight")
print("Сохранено: stand_scheme.png")