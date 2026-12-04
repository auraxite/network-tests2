"""Пробный анализ структуры серий: точки разладки (PELT) и периодограмма Ломба — Скаргла.

Папка structure_probe самостоятельная: её можно удалить целиком.
Запуск:  .venv/Scripts/python probe.py   (результаты в out/)

Для каждой серии .raw:
  1. x = log(задержка); медианы по блокам из b итераций (подавляют одиночные выбросы);
  2. PELT (ruptures, стоимость l2) по медианам блоков; штраф = C * sigma^2 * log(m),
     sigma — устойчивая оценка шума по разностям соседних блоков (MAD);
  3. уровень каждого сегмента — медиана задержки в нём; скачок между сегментами в %;
  4. остаток r = log(задержка) - уровень сегмента; Ломб — Скаргл по r
     (по времени, если в .raw есть отметки времени, иначе по номеру итерации);
     вероятность ложной тревоги (FAP, метод Баулева) у наибольшего пика.
"""
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import ruptures as rpt
from astropy.timeseries import LombScargle

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
OUT = HERE / "out"

JOBS = {
    # задание: (описание, блок b для PELT)
    "hyp_11013": ("длинные серии 20000, без методики, UCX 1.15", 10),
    "hyp_11065": ("длинные серии 20000, host, UCX 1.15", 10),
    "hyp_11404": ("серии 10000, UCX 1.15", 10),
    "hyp_12013": ("серии 10000 с отметками времени, UCX 1.22", 10),
    "hyp_12030": ("main 1000, предварительная методика", 5),
    "hyp_12266": ("main 1000, варианты full/noprespin/old/seq/noprobe", 5),
}
PEN_C = 3.0          # множитель штрафа PELT (больше — меньше точек)
MIN_BLOCKS = 5       # минимальная длина сегмента в блоках
JUMP_REPORT = 0.03   # скачки меньше 3% не считаем сменой уровня
JUMP_BIG = 0.05      # «существенный» скачок: 5% (как допуск ±5% в методике)
FAP_SIG = 1e-3

NAME_RE = re.compile(
    r"_(?P<env>auto|custom|host|default)_(?P<mode>one_to_one|one_to_all|all_to_one|all_to_all)"
    r"(?:_v2)?_b(?P<bytes>\d+)_w(?P<w>\d+)_i(?P<i>\d+)_src(?P<src>[\d.]+)_dst(?P<dst>[\d.]+)\.raw$")
REP_RE = re.compile(r"_rep(\d+)_")
VAR_RE = re.compile(r"g5500-_[\d-]+_([A-Za-z]+)_rep")


def load(path):
    d = np.loadtxt(path, ndmin=2, comments="#")
    if d.size == 0:
        return None, None
    if d.shape[1] >= 2:
        return d[:, 0] - d[0, 0], d[:, 1]
    ts = path.with_suffix(".ts")          # старые данные: время итераций в отдельном файле
    if ts.exists() and ts.stat().st_size > 0:
        t = np.loadtxt(ts, ndmin=1, comments="#")
        if len(t) == len(d):
            return t - t[0], d[:, 0]
    return None, d[:, 0]


def segments(lat, b):
    """PELT по медианам блоков log(lat). Возвращает границы сегментов в итерациях."""
    x = np.log(lat)
    m = len(x) // b
    if m < 2 * MIN_BLOCKS:
        return [0, len(x)]
    blk = np.median(x[: m * b].reshape(m, b), axis=1)
    d = np.diff(blk)
    sigma = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    sigma = max(sigma, 1e-4)
    pen = PEN_C * sigma ** 2 * np.log(m)
    bk = rpt.Pelt(model="l2", min_size=MIN_BLOCKS, jump=1).fit(blk).predict(pen=pen)
    bounds = [0] + [k * b for k in bk[:-1]] + [len(x)]
    # склеиваем соседние сегменты, если уровни различаются меньше JUMP_REPORT
    merged = [bounds[0]]
    for k in range(1, len(bounds) - 1):
        a = np.median(lat[merged[-1]:bounds[k]])
        c = np.median(lat[bounds[k]:bounds[k + 1]])
        if abs(c / a - 1) >= JUMP_REPORT:
            merged.append(bounds[k])
    merged.append(len(x))
    return merged


def analyse(args):
    job, path, b = args
    mt = NAME_RE.search(path.name)
    t, lat = load(path)
    if lat is None or len(lat) < 50 or mt is None:
        return None
    lat = np.clip(lat, 1e-3, None)
    bounds = segments(lat, b)
    levels = [float(np.median(lat[bounds[k]:bounds[k + 1]])) for k in range(len(bounds) - 1)]
    jumps = [levels[k + 1] / levels[k] - 1 for k in range(len(levels) - 1)]
    n = len(lat)
    med = float(np.median(lat))

    # остаток относительно уровней сегментов
    lvl = np.empty(n)
    for k in range(len(bounds) - 1):
        lvl[bounds[k]:bounds[k + 1]] = np.log(levels[k])
    r = np.log(lat) - lvl
    by_time = t is not None and t[-1] > 0
    tt = t if by_time else np.arange(n, dtype=float)
    span = tt[-1] - tt[0]
    dt = np.median(np.diff(tt)) if by_time else 1.0
    fmin, fmax = 2.0 / span, 0.5 / dt
    ls = LombScargle(tt, r)
    freq, power = ls.autopower(minimum_frequency=fmin, maximum_frequency=fmax, samples_per_peak=5)
    i = int(np.argmax(power))
    fap = float(ls.false_alarm_probability(power[i], minimum_frequency=fmin,
                                           maximum_frequency=fmax, method="baluev"))
    src, dst = mt["src"], mt["dst"]
    rep = REP_RE.search(path.name)
    return dict(
        job=job, file=path.name, variant=(VAR_RE.search(path.name) or [None, "?"])[1], env=mt["env"].replace("auto", "custom"), mode=mt["mode"],
        bytes=int(mt["bytes"]), rep=int(rep.group(1)) if rep else 1, src=src, dst=dst,
        same_node=src.split(".")[0] == dst.split(".")[0],
        n=n, span=span, by_time=by_time, median=med,
        n_cp=len(jumps), n_cp_big=sum(abs(j) >= JUMP_BIG for j in jumps),
        max_jump=max((abs(j) for j in jumps), default=0.0),
        first_cp=bounds[1] if len(bounds) > 2 else np.nan,
        first_vs_rest=levels[0] / np.median(lat[bounds[1]:]) - 1 if len(bounds) > 2 else 0.0,
        levels=";".join(f"{v:.3f}" for v in levels),
        bounds=";".join(map(str, bounds)),
        ls_freq=float(freq[i]), ls_power=float(power[i]), ls_fap=fap,
    )


def main():
    OUT.mkdir(exist_ok=True)
    tasks = []
    for job, (_, b) in JOBS.items():
        for p in sorted((RESULTS / job / "raw").glob("*.raw")):
            tasks.append((job, p, b))
    print(f"серий: {len(tasks)}", file=sys.stderr)
    with ProcessPoolExecutor() as ex:
        rows = [r for r in ex.map(analyse, tasks, chunksize=64) if r]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "series.csv", index=False)
    print(f"обработано: {len(df)} -> {OUT / 'series.csv'}", file=sys.stderr)


if __name__ == "__main__":
    main()
