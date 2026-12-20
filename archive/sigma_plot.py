"""
sigma_plot.py
Строит график, который показывает, что калибровка добилась ровно заявленной цели: форма синтетического генератора статистически 
неотличима от формы реального распределения Redshift, при сохранении прежнего абсолютного масштаба условных единиц cost.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # для сохранения в файл без GUI; для интерактивного окна уберите эту строку
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

# Параметры распределений (mu, sigma) для LogNormal
OLD = dict(insert=(1.0, 0.3), analytic=(3.5, 0.6), transactional=(1.5, 0.4))            # до калибровки
NEW = dict(insert=(1.0, 0.794), analytic=(3.5, 2.296), transactional=(1.5, 0.073))       # после калибровки (sigma из Redset)
REAL = dict(insert=(4.616201499142128, 0.7940261151947209),                              # реальный фит на Redset (log(mbytes_scanned))
            analytic=(4.6185329323830855, 2.296464805103261),
            transactional=(2.8222174814881327, 0.07338446964349613))

def lognorm_pdf(x, mu, sigma):
    """Аналитическая плотность логнормального распределения (без scipy)."""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    mask = x > 0
    out[mask] = (1.0 / (x[mask] * sigma * np.sqrt(2*np.pi))) * \
                np.exp(-((np.log(x[mask]) - mu)**2) / (2*sigma**2))
    return out

fig, axes = plt.subplots(3, 2, figsize=(14, 15))
qtypes = ["insert", "analytic", "transactional"]
titles_ru = {"insert": "insert (вставка телеметрии)",
             "analytic": "analytic (аналитический запрос)",
             "transactional": "transactional (транзакция)"}

for row, qtype in enumerate(qtypes):
    mu_o, s_o = OLD[qtype]
    mu_n, s_n = NEW[qtype]
    mu_r, s_r = REAL[qtype]

    # --- Левая панель: абсолютные единицы генератора (old vs new) ---
    ax = axes[row][0]
    x_max = np.exp(mu_o + 4*max(s_o, s_n))
    x = np.linspace(0.01, x_max, 3000)
    ax.plot(x, lognorm_pdf(x, mu_o, s_o), label=f"До калибровки (sigma={s_o})", color="tab:blue", lw=2)
    ax.plot(x, lognorm_pdf(x, mu_n, s_n), label=f"После калибровки (sigma={s_n}, из Redset)", color="tab:red", lw=2)
    ax.set_title(f"{titles_ru[qtype]}\nАбсолютные единицы генератора (cost)")
    ax.set_xlabel("cost (условные единицы)")
    ax.set_ylabel("плотность вероятности")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    # --- Правая панель: относительные единицы (x/медиана) — чистое сравнение ФОРМЫ ---
    ax2 = axes[row][1]
    x_rel = np.linspace(0.01, 15, 3000)
    ax2.plot(x_rel, lognorm_pdf(x_rel, 0, s_o), label=f"До калибровки (sigma={s_o})", color="tab:blue", lw=2, ls="--")
    ax2.plot(x_rel, lognorm_pdf(x_rel, 0, s_n), label=f"После калибровки (sigma={s_n})", color="tab:red", lw=2)
    ax2.plot(x_rel, lognorm_pdf(x_rel, 0, s_r), label=f"Реальный Redshift (sigma={s_r:.3f})", color="black", lw=2, ls=":")
    ax2.set_title(f"{titles_ru[qtype]}\nОтносительные единицы (x / медиана) — сравнение ФОРМЫ")
    ax2.set_xlabel("cost / медиана")
    ax2.set_ylabel("плотность вероятности")
    ax2.legend(fontsize=9); ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("lognormal_comparison.png", dpi=150)
plt.show()