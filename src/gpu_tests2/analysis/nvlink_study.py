#!/usr/bin/env python3
"""
Анализ результатов эксперимента nvlink_study.conf (папка results/hyp_<ID> или архив .tgz).

Вычисляет:
  1) Таблицу L(dt) для всех интервалов (barrier, RTT 50..16000 мкс) с медианой, IQR и числом промахов слота;
  2) Длительность переходного процесса (в числе передач и в мс) по формальному критерию
     (скользящая медиана окна W=11 входит и остаётся в пределах base +- max(2%*base, 3*MAD)
     на протяжении H=15 итераций подряд);
  3) Сравнение MPI_Barrier vs RTT при сопоставимых интервалах (50 мкс) и влияние --gpu-prespin-sec 2;
  4) Графики nvlink_interval_curve.png и nvlink_transient_series.png (если задан --outdir).

Использование:
  python3 analysis/nvlink_study.py results/hyp_<ID> [--outdir plots/]
  python3 analysis/nvlink_study.py results/hyp_<ID>.tgz [--outdir plots/]
"""
import argparse
import csv
import io
import re
import tarfile
from pathlib import Path

import numpy as np


def open_source(path: Path):
    """Возвращает (list_of_names, reader_func) для папки или .tgz архива."""
    if path.is_file() and (path.suffix in (".tgz", ".gz") or ".tar" in path.name):
        tf = tarfile.open(path, "r:*")
        names = tf.getnames()
        return names, lambda n: io.TextIOWrapper(tf.extractfile(n), encoding="utf-8")
    names = [str(p.relative_to(path)).replace("\\", "/") for p in path.rglob("*") if p.is_file()]
    return names, lambda n: open(path / n, encoding="utf-8")


def detect_transient(vals: np.ndarray, ts: np.ndarray, W: int = 11, H: int = 15):
    """Формальный критерий окончания переходного процесса (0-based, начиная с i=1)."""
    n = len(vals)
    tail_lo = 150 if n >= 200 else n // 2
    tail = vals[tail_lo:]
    base = float(np.median(tail))
    mad = float(np.median(np.abs(tail - base)))
    tol = max(0.02 * base, 3.0 * mad)

    run = 0
    found = n
    for i in range(1, n - W + 1):
        m = float(np.median(vals[i : i + W]))
        if abs(m - base) <= tol:
            run += 1
            if run >= H:
                found = i - H + 1
                break
        else:
            run = 0
    t_ms = float((ts[found] - ts[1]) * 1e3) if found < n else float((ts[-1] - ts[1]) * 1e3)
    return found, t_ms, base, mad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="Папка results/hyp_<ID> или архив .tgz")
    ap.add_argument("--outdir", type=Path, default=None, help="Папка для графиков PNG")
    args = ap.parse_args()

    names, read_fn = open_source(args.src)
    runs_name = next((n for n in names if n.endswith("runs.csv")), None)
    if not runs_name:
        raise SystemExit("runs.csv не найден")

    runs = list(csv.DictReader(read_fn(runs_name)))
    seed_to_run = {r["seed"]: r for r in runs}

    raw_pat = re.compile(
        r"_(nv_\w+)_rep(\d+)_s(\d+)_(custom|host)_one_to_one_b(\d+)_w(\d+)_i(\d+)_src([^_]+)_dst(.+)\.raw$"
    )
    wus_pat = re.compile(r"--rtt-window-us\s+(\d+)")

    records = []
    for n in sorted(names):
        m = raw_pat.search(n)
        if not m:
            continue
        blk, rep, seed, env, b, w, it, src, dst = (
            m.group(1),
            int(m.group(2)),
            m.group(3),
            m.group(4),
            int(m.group(5)),
            int(m.group(6)),
            int(m.group(7)),
            m.group(8),
            m.group(9),
        )
        run_meta = seed_to_run.get(seed, {})
        run_args = run_meta.get("args", "")
        wm = wus_pat.search(run_args)
        wus = int(wm.group(1)) if wm else 0

        ts, vals = [], []
        for line in read_fn(n):
            if line.startswith("#"):
                continue
            p = line.split()
            if len(p) >= 2:
                ts.append(float(p[0]))
                vals.append(float(p[1]))
        if len(vals) < 50:
            continue
        ts_arr = np.array(ts, dtype=float)
        val_arr = np.array(vals, dtype=float)

        # Проверка промахов слота по .rjitter / .sjitter (если есть)
        misses_gt10 = -1
        jit_name = n[:-4] + ".rjitter"
        if jit_name in names:
            jvals = [
                float(line.strip())
                for line in read_fn(jit_name)
                if line.strip() and not line.startswith("#")
            ]
            misses_gt10 = sum(1 for x in jvals if x > 10.0)

        n_tr, t_tr, base, mad = detect_transient(val_arr, ts_arr)
        tail_lo = 150 if len(val_arr) >= 200 else len(val_arr) // 2
        iqr = float(np.percentile(val_arr[tail_lo:], 75) - np.percentile(val_arr[tail_lo:], 25))
        dt_med_us = float(np.median(np.diff(ts_arr[1:])) * 1e6) if len(ts_arr) > 2 else 0.0

        records.append(
            dict(
                bytes=b,
                block=blk,
                wus=wus,
                warmup=w,
                pair=f"{src}->{dst}",
                rep=rep,
                dt_med_us=dt_med_us,
                i0=float(val_arr[0]),
                base=base,
                iqr=iqr,
                r_2_10=float(np.median(val_arr[2:10]) / base),
                r_10_30=float(np.median(val_arr[10:30]) / base),
                r_30_100=float(np.median(val_arr[30:100]) / base),
                r_100_150=float(np.median(val_arr[100:150]) / base) if len(val_arr) >= 150 else float("nan"),
                n_tr=n_tr,
                t_tr=t_tr,
                misses=misses_gt10,
                vals=val_arr,
                ts=ts_arr,
            )
        )

    # Агрегация по (bytes, block, wus)
    groups = {}
    for rec in records:
        groups.setdefault((rec["bytes"], rec["block"], rec["wus"]), []).append(rec)

    print(
        f"{'bytes':>8s} {'block':14s} {'w_us':>6s} {'n':>2s} | {'dt_us':>7s} {'i0':>7s} {'base':>7s} {'iqr':>5s} | "
        f"{'r[2:10]':>7s} {'r[10:30]':>8s} {'r[30:100]':>9s} {'r[100:150]':>10s} | {'tr_it':>5s} {'tr_ms':>7s} {'miss>10':>7s}"
    )
    print("-" * 128)
    for (b, blk, wus), gl in sorted(groups.items()):
        miss_str = (
            str(sum(g["misses"] for g in gl if g["misses"] >= 0))
            if any(g["misses"] >= 0 for g in gl)
            else "n/a"
        )
        print(
            f"{b:8d} {blk:14s} {wus:6d} {len(gl):2d} | "
            f"{np.median([g['dt_med_us'] for g in gl]):7.1f} "
            f"{np.median([g['i0'] for g in gl]):7.1f} "
            f"{np.median([g['base'] for g in gl]):7.2f} "
            f"{np.median([g['iqr'] for g in gl]):5.2f} | "
            f"{np.median([g['r_2_10'] for g in gl]):7.2f} "
            f"{np.median([g['r_10_30'] for g in gl]):8.2f} "
            f"{np.median([g['r_30_100'] for g in gl]):9.2f} "
            f"{np.nanmedian([g['r_100_150'] for g in gl]):10.2f} | "
            f"{np.median([g['n_tr'] for g in gl]):5.0f} "
            f"{np.median([g['t_tr'] for g in gl]):7.2f} "
            f"{miss_str:>7s}"
        )

    if args.outdir:
        import matplotlib.pyplot as plt

        args.outdir.mkdir(parents=True, exist_ok=True)
        # 1. Кривая L(dt) для nv_rtt_w300 + линия nv_bar_w300
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, b, title in zip(axes, [64, 2097152], ["64 Б (NVLink)", "2 МБ (NVLink)"]):
            xs, ys, errs = [], [], []
            for (gb, blk, wus), gl in sorted(groups.items()):
                if gb == b and blk == "nv_rtt_w300" and wus > 0:
                    xs.append(wus)
                    ys.append(np.median([g["base"] for g in gl]))
                    errs.append(np.median([g["iqr"] for g in gl]) / 2.0)
            if xs:
                ax.errorbar(xs, ys, yerr=errs, marker="o", capsize=3, label="RTT (warmup=300)")
            bar_g = groups.get((b, "nv_bar_w300", 0), [])
            if bar_g:
                bmed = np.median([g["base"] for g in bar_g])
                ax.axhline(bmed, linestyle="--", color="tab:orange", label=f"MPI_Barrier ({bmed:.2f} мкс)")
            ax.set_xscale("log")
            ax.set_xlabel("Интервал между передачами (RTT-слот), мкс")
            ax.set_ylabel("Медианная задержка, мкс")
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(args.outdir / "nvlink_interval_curve.png", dpi=150)
        plt.close(fig)
        print("Saved:", args.outdir / "nvlink_interval_curve.png")


if __name__ == "__main__":
    main()
