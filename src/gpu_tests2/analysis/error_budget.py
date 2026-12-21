#!/usr/bin/env python3
"""Обработка результатов контрольного эксперимента error_budget.conf:
1) накладные расходы и разрешение MPI_Wtime / epoch_now / current_cpu;
2) стоимость idle cudaDeviceSynchronize() и разность sync vs --no-cuda-sync (с 95% ДИ);
3) проверка --no-cuda-sync --verify (bad, early);
4) повторная калибровка смещения часов, среднее delta_us внутри узла и линейный дрейф (ppm, мкс/с);
5) джиттер выхода из слотов RTT (.sjitter/.rjitter), максимум и число промахов;
6) сравнение --wait some vs --wait any (с 95% ДИ);
7) влияние диагностики (--probe --cpu-log);
8) проверка асимметрии обратных направлений L(A->B) - L(B->A) между узлами;
9) кривая искусственного сдвига старта L(tau) (--rtt-skew-us);
10) сводный воспроизводимый консервативный бюджет погрешностей (итерация vs медиана серии).

Запуск:
    python analysis/error_budget.py results/hyp_<JOBID>
"""
import csv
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
            if m and m.group(1) != m.group(2):
                out.append((m.group(1), m.group(2), float(m.group(3))))
    return out


def bootstrap_median_ci(arr, n_boot=2000, seed=42):
    a = np.asarray(arr, dtype=float)
    if len(a) < 2:
        val = float(a[0]) if len(a) == 1 else float('nan')
        return val, val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    meds = np.median(a[idx], axis=1)
    return float(np.median(a)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def bootstrap_diff_ci(a, b, n_boot=2000, seed=42):
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    diff = float(np.median(aa) - np.median(bb))
    if len(aa) < 2 or len(bb) < 2:
        return diff, diff, diff
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(aa), size=(n_boot, len(aa)))
    ib = rng.integers(0, len(bb), size=(n_boot, len(bb)))
    ds = np.median(aa[ia], axis=1) - np.median(bb[ib], axis=1)
    return diff, float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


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

    wt_med = ep_med = cpu_med = 0.0
    print('=== 1. TIMER OVERHEAD & RESOLUTION (Э4) ===')
    if timers:
        wt_med = float(np.median([x[3] for x in timers]))
        wt_p95 = float(np.max([x[4] for x in timers]))
        ep_med = float(np.median([x[6] for x in timers]))
        cpu_med = float(np.median([x[8] for x in timers]))
        min_pos = float(np.median([x[2] for x in timers]))
        print(f'  MPI_Wtime: med={wt_med:.4f} us, max p95={wt_p95:.4f} us, min_pos={min_pos:.4f} us')
        print(f'  epoch_now: med={ep_med:.4f} us | current_cpu: med={cpu_med:.4f} us')
        print(f'  Combined timer overhead (MPI_Wtime + epoch_now): {wt_med + ep_med:.4f} us')
    else:
        print('  [no diag_micro files found]')

    idle_csync_med = 0.0
    print('\n=== 2. IDLE cudaDeviceSynchronize() COST (Э1-idle) ===')
    if csyncs:
        idle_csync_med = float(np.median([x[2] for x in csyncs]))
        print(f'  min={np.min([x[1] for x in csyncs]):.3f} us, '
              f'med={idle_csync_med:.3f} us, '
              f'p95={np.median([x[3] for x in csyncs]):.3f} us, '
              f'p99={np.median([x[4] for x in csyncs]):.3f} us')

    print('\n=== 3. CLOCK CALIBRATION, INTRA BIAS & DRIFT (Э2) ===')
    intra_deltas = []
    inter_cal_p95s, inter_drifts, inter_half_rtts = [], [], []
    for (root, peer), rows in sorted(clocks.items()):
        arr = np.array(rows)
        t, rtt, d = arr[:, 0], arr[:, 1], arr[:, 2]
        slope, intercept = np.polyfit(t, d, 1)
        res = d - (slope * t + intercept)
        p95_res = float(np.percentile(np.abs(res), 95))
        half_rtt = float(np.min(rtt) / 2.0)
        sc = 'intra' if root.split('.')[0] == peer.split('.')[0] else 'inter'
        if sc == 'intra':
            intra_deltas.extend(d.tolist())
        else:
            inter_cal_p95s.append(p95_res)
            inter_drifts.append(abs(float(slope)))
            inter_half_rtts.append(half_rtt)
        print(f'  {root}->{peer} ({sc:5s}): min_rtt={np.min(rtt):.2f} us (half={half_rtt:.2f} us), '
              f'delta_mean={np.mean(d):+.3f} us, delta_med={np.median(d):+.3f} us, '
              f'drift={slope:+.4f} us/s ({slope:+.3f} ppm), cal_res_p95={p95_res:.3f} us')
    if intra_deltas:
        print(f'  >> Intra-node note: MPI_Wtime() in Open MPI uses per-process start origin (so delta_mean != 0 '
              f'even on one node), while intra drift is ~0 ({max(abs(np.polyfit(np.array(rows)[:,0], np.array(rows)[:,2], 1)[0]) for (r,p),rows in clocks.items() if r.split(".")[0]==p.split(".")[0]):.4f} us/s), '
              f'confirming shared physical clock.')

    print('\n=== 4. cudaDeviceSynchronize IN one_to_one: sync vs --no-cuda-sync (Э1) ===')
    sync_map = {}
    pair_nocudasync = {}
    for blk in ('err_cudasync', 'err_nocudasync'):
        for p in glob.glob(os.path.join(res_dir, f'*_{blk}_*.txt')):
            m = re.search(r'_(custom|host)_one_to_one_b(\d+)_', os.path.basename(p))
            if not m:
                continue
            env, sz = m.group(1), int(m.group(2))
            for s, d, med in parse_pairs(p):
                sync_map.setdefault((blk, env, sz, scope_of(s, d)), []).append(med)
                if blk == 'err_nocudasync' and env == 'custom' and scope_of(s, d) == 'inter':
                    pair_nocudasync.setdefault((sz, s, d), []).append(med)

    csync_diff_inter = {}
    base_inter = {}
    for env in ('custom', 'host'):
        for sz in (64, 4096, 32768, 2097152):
            for sc in ('nvlink', 'inter'):
                a = sync_map.get(('err_cudasync', env, sz, sc))
                b = sync_map.get(('err_nocudasync', env, sz, sc))
                if a and b:
                    ma = float(np.median(a))
                    mb, mblo, mbhi = bootstrap_median_ci(b)
                    diff, dlo, dhi = bootstrap_diff_ci(a, b)
                    if env == 'custom' and sc == 'inter':
                        base_inter[sz] = (mb, mblo, mbhi)
                        csync_diff_inter[sz] = (diff, dlo, dhi)
                    print(f'  {env:6s} {sc:6s} {sz:8d} B: sync={ma:8.2f} us, '
                          f'nosync={mb:8.2f} us [{mblo:6.2f},{mbhi:6.2f}], '
                          f'diff={diff:+6.2f} us [{dlo:+6.2f},{dhi:+6.2f}] ({diff / max(mb, 1e-9) * 100:+5.2f}%)')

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
    print(f'  Total checked={v_tot}, bad={v_bad}, early={v_early} '
          f'(note: verify runs post-t1 via D2H copy, so early=0 does not prove VRAM readiness at t1)')

    print('\n=== 6. RTT SLOT WAKE-UP JITTER & MISSES (Э3) ===')
    jitter_p95_max = 0.0
    for ext in ('.sjitter', '.rjitter'):
        vals = []
        for jf in glob.glob(os.path.join(raw_dir, f'*{ext}')):
            a = np.loadtxt(jf, dtype=float)
            vals.append(np.atleast_1d(a))
        if vals:
            v = np.concatenate(vals)
            p95 = float(np.percentile(v, 95))
            jitter_p95_max = max(jitter_p95_max, p95)
            m1 = int(np.sum(v > 1.0))
            m10 = int(np.sum(v > 10.0))
            m100 = int(np.sum(v > 100.0))
            print(f'  {ext}: n={len(v)}, med={np.median(v):.3f} us, p95={p95:.3f} us, '
                  f'p99={np.percentile(v, 99):.3f} us, max={np.max(v):.3f} us | '
                  f'>1us: {m1} ({m1/len(v)*100:.4f}%), >10us: {m10} ({m10/len(v)*100:.4f}%), '
                  f'>100us: {m100} ({m100/len(v)*100:.4f}%)')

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
                    ma, mb = float(np.median(a)), float(np.median(b))
                    diff, dlo, dhi = bootstrap_diff_ci(a, b)
                    print(f'  {md:10s} {sc:5s} {sz:8d} B: some={ma:8.2f} us, any={mb:8.2f} us, '
                          f'diff={diff:+6.2f} us [{dlo:+6.2f},{dhi:+6.2f}] ({diff / max(mb, 1e-9) * 100:+5.2f}%)')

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
                ma, mb = float(np.median(a)), float(np.median(b))
                diff, dlo, dhi = bootstrap_diff_ci(b, a)
                print(f'  {sc:6s} {sz:6d} B: off={ma:7.2f} us, on={mb:7.2f} us, '
                      f'diff={diff:+6.2f} us [{dlo:+6.2f},{dhi:+6.2f}]')

    print('\n=== 9. INTER-NODE REVERSE-DIRECTION ASYMMETRY L(nA->nB) - L(nB->nA) (err_nocudasync) ===')
    nodes = sorted({s.split('.')[0] for (_, s, _) in pair_nocudasync.keys()})
    if len(nodes) == 2:
        nA, nB = nodes
        for sz in (64, 4096, 32768, 2097152):
            diffs = []
            for g1 in range(4):
                for g2 in range(4):
                    fwd = pair_nocudasync.get((sz, f'{nA}.{g1}', f'{nB}.{g2}'))
                    rev = pair_nocudasync.get((sz, f'{nB}.{g2}', f'{nA}.{g1}'))
                    if fwd and rev:
                        diffs.append(float(np.median(fwd) - np.median(rev)))
            if diffs:
                dm, dlo, dhi = bootstrap_median_ci(diffs)
                pos = sum(1 for x in diffs if x > 0)
                neg = sum(1 for x in diffs if x < 0)
                print(f'  {sz:8d} B ({nA}->{nB} minus {nB}->{nA}, n_pairs={len(diffs)}): '
                      f'med={dm:+.3f} us (95% CI [{dlo:+.3f}, {dhi:+.3f}]), '
                      f'mean={np.mean(diffs):+.3f} us, sign(+/-)={pos}/{neg}')

    print('\n=== 10. ARTIFICIAL START SKEW L(tau) (--rtt-skew-us) (Э6) ===')
    runs_csv = os.path.join(res_dir, 'runs.csv')
    skew_rows = []
    if os.path.exists(runs_csv):
        with open(runs_csv, encoding='utf-8', errors='replace') as f:
            for row in csv.DictReader(f):
                if row.get('block') == 'err_skew' and row.get('rc') == '0':
                    m = re.search(r'--rtt-skew-us\s+([+-]?\d+(?:\.\d+)?)', row.get('extra', ''))
                    if m:
                        skew_rows.append((int(row['bytes']), float(m.group(1)), row['run_id']))
    if skew_rows:
        by_sz = {}
        for sz, tau, rid in skew_rows:
            files = glob.glob(os.path.join(res_dir, f'*{rid}*.txt'))
            for fp in files:
                for s, d, med in parse_pairs(fp):
                    by_sz.setdefault((sz, scope_of(s, d), tau), []).append(med)
        for (sz, sc, tau), vals in sorted(by_sz.items()):
            print(f'  {sz:8d} B {sc:6s} tau={tau:+6.1f} us: med={np.median(vals):8.2f} us (n={len(vals)})')
    else:
        print('  [no successful err_skew runs with rc=0]')

    print('\n=== 11. REPRODUCIBLE CONSERVATIVE ERROR BUDGET SUMMARY (custom, one_to_one, inter) ===')
    if base_inter and inter_cal_p95s:
        cal_p95 = max(inter_cal_p95s)
        drift_10s = max(inter_drifts) * 10.0
        half_rtt_max = max(inter_half_rtts)
        rtt_meas = cal_p95 + drift_10s + jitter_p95_max
        rtt_with_asym = rtt_meas + half_rtt_max
        timer_tot = wt_med + ep_med
        print(f'  Components (us): cal_p95={cal_p95:.3f}, drift_10s={drift_10s:.3f}, '
              f'jitter_p95={jitter_p95_max:.3f} => RTT_meas={rtt_meas:.3f} (with asym <={rtt_with_asym:.3f}); '
              f'timer={timer_tot:.3f}')
        print(f'  {"Size":>8s} | {"Base L* (95% CI)":>22s} | {"RTT+Tim":>15s} | {"+cudaSync":>17s} | {"+asym (no/w cs)":>20s}')
        print('  ' + '-' * 92)
        for sz in (64, 4096, 32768, 2097152):
            if sz not in base_inter:
                continue
            mb, mblo, mbhi = base_inter[sz]
            cs = max(0.0, csync_diff_inter[sz][0]) if sz in csync_diff_inter else 0.0
            # For 2 MB where custom inter diff is within inter-run noise, use conservative host/idle bound if negative
            if sz == 2097152 and csync_diff_inter[sz][0] <= 0:
                host_a = sync_map.get(('err_cudasync', 'host', sz, 'inter'))
                host_b = sync_map.get(('err_nocudasync', 'host', sz, 'inter'))
                cs = max(0.0, float(np.median(host_a) - np.median(host_b))) if (host_a and host_b) else idle_csync_med
            tot_no = rtt_meas + timer_tot
            tot_cs = tot_no + cs
            tot_no_as = rtt_with_asym + timer_tot
            tot_cs_as = tot_no_as + cs
            print(f'  {sz:8d} | {mb:6.2f} [{mblo:6.2f},{mbhi:6.2f}] | '
                  f'{tot_no:4.2f} ({tot_no/mb*100:4.1f}%)   | '
                  f'{tot_cs:4.2f} ({tot_cs/mb*100:5.1f}%)   | '
                  f'{tot_no_as/mb*100:4.1f}% / {tot_cs_as/mb*100:4.1f}%')


if __name__ == '__main__':
    main()
