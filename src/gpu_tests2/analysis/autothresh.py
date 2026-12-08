#!/usr/bin/env python3
"""Онлайн-поиск наилучшего порога переключения eager/rendezvous (UCX_RNDV_THRESH) на лету.

Алгоритм:
  1. Грубая логарифмическая сетка (степени двойки от --min-bytes до --max-bytes):
     на каждом размере измеряются принудительные eager (UCX_RNDV_THRESH=inf) и rndv (UCX_RNDV_THRESH=0),
     находится интервал [lo, hi], где rndv становится не медленнее eager.
  2. Адаптивный бинарный поиск по [lo, hi]:
     пока hi / lo > tol (и hi - lo > min_step), проверяется геометрическая середина mid = round(sqrt(lo * hi)).
     Если rndv(mid) <= eager(mid), сдвигаем hi = mid, иначе lo = mid.
  3. Контрольная проверка соседей (1 шаг влево и 1 шаг вправо от кандидата m* = hi):
     проверяем размеры m_left = max(1, m* - step) и m_right = m* + step,
     чтобы убедиться, что слева eager не хуже, а справа rndv не хуже (защита от случайного шума).

Пример запуска внутри выделенного Slurm-задания (2 узла × 4 GPU):
    python3 analysis/autothresh.py --launcher "srun --nodes=2 --ntasks=8 --ntasks-per-node=4 --gpus-per-node=4" \\
        --bin ./build/gpu_benchmark --env custom --warmup 100 --iters 200 --tol 1.05
"""

import argparse
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

LINE_RE = re.compile(r"med=([0-9]+(?:\.[0-9]+)?)")


def measure_median_us(launcher: list[str], binary: str, env_name: str, nbytes: int,
                      warmup: int, iters: int, thresh: str, extra_args: list[str]) -> float:
	"""Запускает gpu_benchmark на размере nbytes с заданным UCX_RNDV_THRESH и возвращает медиану задержек."""
	cmd = [
		*launcher, binary,
		"--env", env_name,
		"--mode", "one_to_one",
		"--bytes", str(nbytes),
		"--warmup", str(warmup),
		"--iters", str(iters),
		"--stat", "med",
		"--no-raw",
		*extra_args,
	]
	env = os.environ.copy()
	env["UCX_RNDV_THRESH"] = thresh
	res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
	vals = [float(m.group(1)) for m in LINE_RE.finditer(res.stdout)]
	if not vals:
		raise RuntimeError(f"не удалось прочитать med=... из вывода gpu_benchmark (bytes={nbytes}, thresh={thresh})")
	return statistics.median(vals)


def probe(cache: dict[int, tuple[float, float]], nbytes: int, args) -> tuple[float, float]:
	"""Возвращает (eager_us, rndv_us) для размера nbytes с кешированием повторных обращений."""
	if nbytes not in cache:
		e = measure_median_us(args.launcher_cmd, args.bin, args.env, nbytes,
		                      args.warmup, args.iters, "inf", args.extra)
		r = measure_median_us(args.launcher_cmd, args.bin, args.env, nbytes,
		                      args.warmup, args.iters, "0", args.extra)
		cache[nbytes] = (e, r)
		winner = "rndv" if r <= e else "eager"
		print(f"  bytes={nbytes:>9d}  eager={e:8.2f} мкс  rndv={r:8.2f} мкс  -> {winner}", flush=True)
	return cache[nbytes]


def main() -> int:
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--launcher", default="srun", help="команда запуска MPI (например, 'srun --ntasks=8 ...')")
	ap.add_argument("--bin", default="./build/gpu_benchmark", help="путь к бинарнику gpu_benchmark")
	ap.add_argument("--env", default="custom", choices=("custom", "host", "default"))
	ap.add_argument("--min-bytes", type=int, default=16, help="нижняя граница поиска, байт")
	ap.add_argument("--max-bytes", type=int, default=1 << 20, help="верхняя граница поиска, байт")
	ap.add_argument("--warmup", type=int, default=100)
	ap.add_argument("--iters", type=int, default=200)
	ap.add_argument("--tol", type=float, default=1.05, help="остановка бинарного поиска при hi / lo <= tol")
	ap.add_argument("--check-step", type=int, default=1, help="шаг проверки влево/вправо в конце (байт, по умолч. 1)")
	ap.add_argument("--extra", nargs="*", default=["--order", "random", "--prespin-sec", "0.5"],
	                help="дополнительные флаги для gpu_benchmark")
	args = ap.parse_args()
	args.launcher_cmd = shlex.split(args.launcher)

	cache: dict[int, tuple[float, float]] = {}

	# 1. Грубая логарифмическая сетка (степени двойки, шаг ×4 для скорости)
	print("Этап 1: грубая сетка")
	grid = []
	b = args.min_bytes
	while b < args.max_bytes:
		grid.append(b)
		b *= 4
	grid.append(args.max_bytes)

	for s in grid:
		probe(cache, s, args)

	# Ищем с конца наименьший размер, начиная с которого rndv <= eager до конца сетки
	k = len(grid)
	while k > 0:
		e, r = cache[grid[k - 1]]
		if r <= e:
			k -= 1
		else:
			break

	if k == len(grid):
		print(f"\nИтог: rndv медленнее eager на всём диапазоне до {args.max_bytes} Б (рекомендуется UCX_RNDV_THRESH=inf).")
		return 0
	if k == 0:
		lo, hi = 1, grid[0]
	else:
		lo, hi = grid[k - 1], grid[k]

	# 2. Адаптивный бинарный поиск по [lo, hi]
	print(f"\nЭтап 2: бинарный поиск на [{lo}, {hi}] (tol={args.tol})")
	while hi - lo > max(1, args.check_step) and (hi / max(1, lo)) > args.tol:
		mid = int(round(math.sqrt(lo * hi)))
		if mid <= lo or mid >= hi:
			mid = (lo + hi) // 2
		e, r = probe(cache, mid, args)
		if r <= e:
			hi = mid
		else:
			lo = mid

	cand = hi
	step = max(1, args.check_step)

	# 3. Контрольная проверка на 1 шаг влево и 1 шаг вправо
	print(f"\nЭтап 3: контрольная проверка соседей вокруг кандидата {cand} Б (шаг ±{step} Б)")
	left = max(1, cand - step)
	right = cand + step
	el, rl = probe(cache, left, args)
	ec, rc = probe(cache, cand, args)
	er, rr = probe(cache, right, args)

	ok_left = (el <= rl) or (left == cand)
	ok_cand = (rc <= ec)
	ok_right = (rr <= er)

	if ok_cand and ok_right and ok_left:
		status = "подтверждён (слева eager <= rndv, в точке и справа rndv <= eager)"
	elif not ok_cand and ok_right:
		cand = right
		status = f"скорректирован вправо -> {cand} Б (в исходной точке был шум)"
	elif ok_left is False and ok_cand:
		cand = left
		status = f"скорректирован влево -> {cand} Б (rndv быстрее уже слева)"
	else:
		status = "пограничная зона шума (различия между eager и rndv малы)"

	print(f"\nИтог: рекомендуемый порог UCX_RNDV_THRESH={cand}  [{status}]")
	print(f"Всего замерено размеров: {len(cache)} (по 2 запуска на размер)")
	return 0


if __name__ == "__main__":
	sys.exit(main())
