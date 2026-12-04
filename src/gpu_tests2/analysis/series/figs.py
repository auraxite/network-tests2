"""Рисунки по out/series_flags.csv (сначала probe.py, потом summary.py)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle

HERE = Path(__file__).resolve().parent
R = HERE.parents[1] / "results"
OUT = HERE / "out"
C1, C2, GRID, INK = "#257de0", "#f47230", "#e3e3e3", "#5c5c5c"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "figure.dpi": 130})

d = pd.read_csv(OUT / "series_flags.csv", dtype={"src": str, "dst": str})


def raw(row):
    return np.loadtxt(R / row.job / "raw" / row.file, ndmin=2, comments="#")[:, -1]


def seg_line(ax, row, color=C1):
    b = list(map(int, row.bounds.split(";")))
    lv = list(map(float, row.levels.split(";")))
    for k in range(len(lv)):
        ax.plot([b[k], b[k + 1]], [lv[k], lv[k]], color=color, lw=2.2, solid_capstyle="round")
    for x in b[1:-1]:
        ax.axvline(x, color=color, lw=0.8, ls="--")


def ylim_robust(ax, x):
    lo, hi = np.percentile(x, [0.5, 98])
    ax.set_ylim(lo * 0.97, hi * 1.03)


# 1. Начальный участок в custom (по методике) и его отсутствие в host
m = d[d.job == "hyp_12266"]
ex = m[(m.env == "custom") & (m.bytes == 32768) & (m.n_cp_big > 0)
       & (m.first_cp.between(60, 120)) & (m.first_vs_rest > 0.05)].sort_values("max_jump").iloc[len(m) // 1000]
exh = m[(m.env == "host") & (m.bytes == 32768) & (m.src == ex.src) & (m.dst == ex.dst)].iloc[0]
fig, axs = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
for ax, row, col in [(axs[0], ex, C1), (axs[1], exh, C2)]:
    x = raw(row)
    ax.plot(x, ".", ms=2, color="#9c9c9c")
    seg_line(ax, row, col)
    ylim_robust(ax, x)
    ax.set_title(f"{row.env}, {row.bytes} Б, пара {row.src}→{row.dst}", loc="left")
    ax.set_xlabel("номер измеренной итерации (после прогрева 100)")
axs[0].set_ylabel("задержка, мкс")
bins = np.arange(0, 1001, 50)
for env, col in [("custom", C1), ("host", C2)]:
    s = m[(m.env == env) & (m.n_cp_big > 0)]
    w = np.full(len(s), 100 / (m.env == env).sum())
    axs[2].hist(s.first_cp, bins=bins, weights=w, color=col, alpha=0.85, label=env,
                histtype="stepfilled" if env == "custom" else "step", lw=2)
axs[2].set_title("где первая смена уровня ≥5%", loc="left")
axs[2].set_xlabel("номер итерации")
axs[2].set_ylabel("% серий среды")
axs[2].legend(frameon=False)
fig.suptitle("hyp_12266 (main, все варианты): начальный участок — custom, пары по NVLink (уже известен, раздел 11.2)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig1_initial.png")

# 2. Период 8 итераций: host, 16000 Б, UCX 1.15
h = d[d.job.isin(["hyp_11013", "hyp_11065"]) & (d.env == "host") & (d.bytes == 16000)
      & d.sig & ((1 / d.ls_freq).round() == 8)].head(30)
fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
x = raw(h.iloc[0])
axs[0].plot(np.arange(200), x[:200], "-", lw=1, color=C2)
axs[0].plot(np.arange(200), x[:200], ".", ms=4, color=C2)
axs[0].set_title(f"host, 16000 Б, первые 200 итераций ({h.iloc[0].job})", loc="left")
axs[0].set_xlabel("номер итерации")
axs[0].set_ylabel("задержка, мкс")
ylim_robust(axs[0], x)
r = np.log(x) - np.log(np.median(x))
f, p = LombScargle(np.arange(len(r), dtype=float), r).autopower(
    minimum_frequency=2 / len(r), maximum_frequency=0.5, samples_per_peak=5)
axs[1].plot(1 / f, p, color=C2, lw=1)
axs[1].set_xscale("log")
axs[1].set_xlabel("период, итераций")
axs[1].set_ylabel("мощность Ломба — Скаргла")
axs[1].set_title("периодограмма той же серии", loc="left")
P = []
for row in h.itertuples():
    y = raw(row)
    y = y[: len(y) // 8 * 8].reshape(-1, 8)
    pr = np.median(y, 0)
    pr = np.roll(pr, -int(np.argmax(pr)))     # выравниваем фазу: максимум в позицию 0
    P.append(pr / np.median(pr) * 100 - 100)
P = np.array(P)
for pr in P:
    axs[2].plot(range(8), pr, color=C2, alpha=0.25, lw=1)
axs[2].plot(range(8), np.median(P, 0), color=C2, lw=2.5, marker="o", ms=8)
axs[2].set_xlabel("позиция в цикле из 8 итераций (фаза выровнена)")
axs[2].set_ylabel("отклонение медианы, %")
axs[2].set_title(f"профиль цикла, {len(P)} серий", loc="left")
fig.suptitle("UCX 1.15, host, 16000 Б: каждая 8-я итерация медленнее (78% таких серий)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig2_period8.png")

# 3. Длинные серии: смены уровня
fig, axs = plt.subplots(2, 1, figsize=(14, 6.5))
for ax, row in zip(axs, [d[d.job == "hyp_12013"].sort_values("n_cp").iloc[-1],
                         d[(d.job == "hyp_11013") & (d.n == 20000) & (d.n_cp_big > 0)]
                         .sort_values("max_jump").iloc[-1]]):
    x = raw(row)
    ax.plot(x, ".", ms=1, color="#9c9c9c")
    seg_line(ax, row)
    ylim_robust(ax, x)
    ax.set_title(f"{row.job}: {row.env}, {row.bytes} Б, {row.src}→{row.dst}, "
                 f"смен уровня ≥3%: {row.n_cp}, наибольшая {row.max_jump*100:.0f}%", loc="left")
    ax.set_ylabel("задержка, мкс")
axs[1].set_xlabel("номер итерации")
fig.tight_layout()
fig.savefig(OUT / "fig3_long.png")

# 4. Сводка: доля серий со сменой уровня ≥5%
s = (d.assign(cp=d.n_cp_big > 0).groupby(["job", "env"]).cp.mean() * 100).unstack()
s = s[[c for c in ["custom", "host", "default"] if c in s]]
fig, ax = plt.subplots(figsize=(9, 3.6))
xs = np.arange(len(s))
wdt = 0.38
for i, (env, col) in enumerate([("custom", C1), ("host", C2)]):
    ax.bar(xs + (i - 0.5) * wdt, s[env].fillna(0), width=wdt - 0.03, color=col, label=env)
ax.set_xticks(xs, s.index)
ax.set_ylabel("% серий со сменой ≥5%")
ax.legend(frameon=False)
ax.set_title("Доля серий со сменой уровня ≥5% (PELT)", loc="left")
fig.tight_layout()
fig.savefig(OUT / "fig4_share.png")
# 5. Частоты значимых пиков Ломба — Скаргла: гребёнка кратных 1 кГц
fig, axs = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
for ax, jobs, col, name in [(axs[0], ["hyp_11065", "hyp_11404"], C2, "UCX 1.15 (hyp_11065, hyp_11404)"),
                            (axs[1], ["hyp_12030", "hyp_12266"], C1, "UCX 1.22 (hyp_12030, hyp_12266)")]:
    x = d[d.by_time & d.sig & d.job.isin(jobs) & d.ls_freq.between(500, 6000)]
    ax.hist(x.ls_freq, bins=np.arange(500, 6001, 25), color=col)
    for k in range(1, 7):
        ax.axvline(1000 * k, color=INK, lw=0.6, ls=":")
    ax.set_title(f"{name}: главный пик серии, {len(x)} серий с FAP < 1e-3", loc="left")
    ax.set_ylabel("серий")
axs[1].set_xlabel("частота, Гц (пунктир — кратные 1 кГц)")
fig.tight_layout()
fig.savefig(OUT / "fig5_khz.png")
print("готово:", *sorted(p.name for p in OUT.glob("fig*.png")))
