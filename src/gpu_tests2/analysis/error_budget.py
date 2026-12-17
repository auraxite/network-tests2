#!/usr/bin/env python3
"""Обработка результатов контрольного эксперимента error_budget.conf:
1) накладные расходы и разрешение MPI_Wtime / epoch_now / current_cpu;
2) стоимость idle cudaDeviceSynchronize() и разность sync vs --no-cuda-sync;
3) проверка --no-cuda-sync --verify (bad, early);
4) повторная калибровка смещения часов и линейный дрейф (ppm, мкс/с);
5) джиттер выхода из слотов RTT (.sjitter/.rjitter);
6) сравнение --wait some vs --wait any;
7) кривая искусственного сдвига старта (--rtt-skew-us);
8) сводный консервативный бюджет погрешностей.

Запуск:
    python analysis/error_budget.py results/hyp_<JOBID>
"""
import glob
import os
import re
import sys
import numpy as np

PAIR_RE = re.compile(r'^pair\s+(\d+\.\d+)\s*->\s*(\d+\.\d+)\b.*?med_us=([\d.]+)')
VERIFY_RE = re.compile(r'^verify\s+(\d+\.\d+)\s*->\s*(\d+\.\d+)\s+checked=(\d+)\s+bad=(\d+)\s+early=(\d+)')
TIMER_RE = re.compile(r'^diag_timer\s+rank=(\S+)\s+wtick_us=([\d.]+)\s+min_pos_us=([\d.]+)\s+'
                      r'wtime_med_us=([\d.]+)\s+wtime_p95_us=([\d.]+)\s+wtime_p99_us=([\d.]+)\s+'
                      r'epoch_med_us=([\d.]+)\s+epoch_p95_us=([\d.]+)\s+'
                      r'cpu_med_us=([\d.]+)\s+cpu_p95_us=([\d.]+)')
CSYNC_RE = re.compile(r'^diag_cuda_sync\s+rank=(\S+)\s+idle_min_us=([\d.]+)\s+'
                      r'idle_med_us=([\d.]+)\s+idle_p95_us=([\d.]+)\s+idle_p99_us=([\d.]+)')
CLOCK_RE = re.compile(r'^diag_clock\s+root=(\S+)\s+peer=(\S+)\s+step=(\d+)\s+'
                      r't_sec=([\d.]+)\s+min_rtt_us=([\d.]+)\s+delta_us=([+-]?[\d.]+)')

NVLINK_PAIRS = {(0, 1), (1, 0), (2, 3), (3, 2), (4, 5), (5, 4), (6, 7), (7, 6)}


def lbl_to_rank(lbl):
    n, g = lbl.split('.')
    return (int(n) - 1) * 4 + int(g)


def scope_of(src_lbl, dst_lbl):
    ns, gs = src_lbl.split('.')
    nd, gd = dst_lbl.split('.')
    if ns != nd:
        return 'inter'
    a, b = int(gs), int(gd)
    return 'nvlink' if (a // 2) == (b // 2) else 'intra_sys'


def parse_pairs(path):
    out = []
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            m = PAIR_RE.match(line)
            if m:
                out.append((m.group(1), m.group(2), float(m.group(3))))
    return out


def main():
    if len(sys.argv) < 2:
        print('Usage: python error_budget.py <results_dir>')
        sys.exit(1)
    res_dir = sys.argv[1]
    raw_dir = os.path.join(res_dir, 'raw')

    # 1. Micro-diagnostics (diag_micro)
    timers, csyncs, clocks = [], [], {}
    for p in sorted(glob.glob(os.path.join(res_dir, '*_diag_micro_*.txt'))):
        with open(p, encoding='utf-8', errors='replace') as f:
            for line in f:
                m = TIMER_RE.match(line)
                if m:
                    timers.append((m.group(1), *[float(m.group(i)) for i in range(2, 11)]))
                m = CSYNC_RE.match(line)
                if m:
                    csyncs.append((m.group(1), *[float(m.group(i)) for i in range(2, 6)]))
                m = CLOCK_RE.match(line)
                if m:
                    key = (m.group(1), m.group(2))
                    clocks.setdefault(key, []).append((float(m.group(4)), float(m.group(5)), float(m.group(6))))

    print('=== 1. TIMER OVERHEAD & RESOLUTION (Э4) ===')
    if timers:
        wt_med = np.median([x[3] for x in timers])
        wt_p95 = np.max([x[4] for x in timers])
        ep_med = np.median([x[6] for x in timers])
        cpu_med = np.median([x[8] for x in timers])
        min_pos = np.median([x[2] for x in timers])
        print(f'  MPI_Wtime: med={wt_med:.4f} us, max p95={wt_p95:.4f} us, min_pos={min_pos:.4f} us')
        print(f'  epoch_now: med={ep_med:.4f} us | current_cpu: med={cpu_med:.4f} us')
    else:
        print('  [no diag_micro files found]')

    print('\n=== 2. IDLE cudaDeviceSynchronize() COST (Э1-idle) ===')
    if csyncs:
        print(f'  min={np.min([x[1] for x in csyncs]):.3f} us, '
              f'med={np.median([x[2] for x in csyncs]):.3f} us, '
              f'p95={np.median([x[3] for x in csyncs]):.3f} us, '
              f'p99={np.median([x[4] for x in csyncs]):.3f} us')

    print('\n=== 3. CLOCK CALIBRATION & DRIFT (Э2) ===')
    for (root, peer), rows in sorted(clocks.items()):
        arr = np.array(rows)
        t, rtt, d = arr[:, 0], arr[:, 1], arr[:, 2]
        slope, intercept = np.polyfit(t, d, 1)
        res = d - (slope * t + intercept)
        sc = 'intra' if root.split('.')[0] == peer.split('.')[0] else 'inter'
        print(f'  {root}->{peer} ({sc:5s}): min_rtt={np.min(rtt):.2f} us (half={np.min(rtt)/2:.2f} us), '
              f'drift={slope:+.4f} us/s ({slope:+.2f} ppm), cal_res_p95={np.percentile(np.abs(res), 95):.3f} us')

    print('\n=== 4. cudaDeviceSynchronize IN one_to_one: sync vs --no-cuda-sync (Э1) ===')
    sync_map = {}
    for blk in ('err_cudasync', 'err_nocudasync'):
        for p in glob.glob(os.path.join(res_dir, f'*_{blk}_*.txt')):
            m = re.search(r'_(custom|host)_one_to_one_b(\d+)_', os.path.basename(p))
            if not m:
                continue
            env, sz = m.group(1), int(m.group(2))
            for s, d, med in parse_pairs(p):
                sync_map.setdefault((blk, env, sz, scope_of(s, d)), []).append(med)
    for env in ('custom', 'host'):
        for sz in (64, 4096, 32768, 2097152):
            for sc in ('nvlink', 'inter'):
                a = sync_map.get(('err_cudasync', env, sz, sc))
                b = sync_map.get(('err_nocudasync', env, sz, sc))
                if a and b:
                    ma, mb = np.median(a), np.median(b)
                    print(f'  {env:6s} {sc:6s} {sz:8d} B: sync={ma:8.2f} us, nosync={mb:8.2f} us, '
                          f'diff={ma - mb:+6.2f} us ({(ma - mb) / max(mb, 1e-9) * 100:+5.2f}%)')

    print('\n=== 5. VERIFY WITH --no-cuda-sync (Э1-verify) ===')
    v_tot = v_bad = v_early = 0
    for p in glob.glob(os.path.join(res_dir, '*_err_verify_nosync_*.txt')):
        with open(p, encoding='utf-8', errors='replace') as f:
            for line in f:
                m = VERIFY_RE.match(line)
                if m:
                    v_tot += int(m.group(3))
                    v_bad += int(m.group(4))
                    v_early += int(m.group(5))
    print(f'  Total checked={v_tot}, bad={v_bad}, early={v_early}')

    print('\n=== 6. RTT SLOT WAKE-UP JITTER (Э3) ===')
    for ext in ('.sjitter', '.rjitter'):
        vals = []
        for jf in glob.glob(os.path.join(raw_dir, f'*{ext}')):
            a = np.loadtxt(jf, dtype=float)
            vals.append(np.atleast_1d(a))
        if vals:
            v = np.concatenate(vals)
            print(f'  {ext}: n={len(v)}, med={np.median(v):.3f} us, p95={np.percentile(v, 95):.3f} us, '
                  f'p99={np.percentile(v, 99):.3f} us, max={np.max(v):.3f} us')

    print('\n=== 7. MPI_Waitsome vs MPI_Waitany (Э5) ===')
    w_map = {}
    for blk in ('err_wait_some', 'err_wait_any'):
        for p in glob.glob(os.path.join(res_dir, f'*_{blk}_*.txt')):
            m = re.search(r'_custom_(all_to_one|all_to_all)_b(\d+)_', os.path.basename(p))
            if not m:
                continue
            md, sz = m.group(1), int(m.group(2))
            for s, d, med in parse_pairs(p):
                sc = 'intra' if s.split('.')[0] == d.split('.')[0] else 'inter'
                w_map.setdefault((blk, md, sz, sc), []).append(med)
    for md in ('all_to_one', 'all_to_all'):
        for sz in (2048, 32768, 2097152):
            for sc in ('intra', 'inter'):
                a = w_map.get(('err_wait_some', md, sz, sc))
                b = w_map.get(('err_wait_any', md, sz, sc))
                if a and b:
                    ma, mb = np.median(a), np.median(b)
                    print(f'  {md:10s} {sc:5s} {sz:8d} B: some={ma:8.2f} us, any={mb:8.2f} us, '
                          f'diff={ma - mb:+6.2f} us ({(ma - mb) / max(mb, 1e-9) * 100:+5.2f}%)')

    print('\n=== 8. DIAGNOSTIC OVERHEAD (--probe --cpu-log) (Э7) ===')
    d_map = {}
    for blk in ('err_diag_off', 'err_diag_on'):
        for p in glob.glob(os.path.join(res_dir, f'*_{blk}_*.txt')):
            m = re.search(r'_custom_one_to_one_b(\d+)_', os.path.basename(p))
            if not m:
                continue
            sz = int(m.group(1))
            for s, d, med in parse_pairs(p):
                d_map.setdefault((blk, sz, scope_of(s, d)), []).append(med)
    for sz in (64, 32768):
        for sc in ('nvlink', 'inter'):
            a = d_map.get(('err_diag_off', sz, sc))
            b = d_map.get(('err_diag_on', sz, sc))
            if a and b:
                ma, mb = np.median(a), np.median(b)
                print(f'  {sc:6s} {sz:6d} B: off={ma:7.2f} us, on={mb:7.2f} us, diff={mb - ma:+6.2f} us')


if __name__ == '__main__':
    main()
