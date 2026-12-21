/*
 * nvlink_cuda_probe2.cu — расширенный чистый CUDA-тест (без MPI и UCX) для
 * разделения эффектов «медленного начала» и зависимости задержки от интервала
 * между передачами на парах GPU с NVLink.
 *
 * Эксперименты:
 *   A) Зависимость L(dt) от интервала между передачами (busy-wait, warmup=300):
 *      dt = 0, 50, 100, 200, 500, 1000, 2000, 4000, 8000, 16000 мкс.
 *   B) Сравнение busy-wait vs nanosleep при dt = 2000 и 8000 мкс (отделяем сон CPU от простоя GPU/NVLink).
 *   C) Холодный старт (warmup=0) при dt = 0, 50, 500, 8000 мкс (проверка хвоста 150–200 передач).
 *   D) Пауза после прогрева (warmup=300) длительностью 10, 100, 500, 2000 мс (busy-wait и sleep),
 *      затем 300 передач вплотную — оценка длительности переходного процесса в передачах и мс.
 *
 * Сборка и запуск на 1 узле с 2 GPU (~30 секунд):
 *   srun -p intel-a100-pci5 -N 1 -n 1 --gpus-per-node=2 --time=00:05:00 bash -c '
 *     gcc -O2 -x c -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 \
 *       experiments/nvlink_cuda_probe2.cu -lcudart -o nvlink_cuda_probe2 && ./nvlink_cuda_probe2
 *   '
 */
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define CHECK(call) do {                                                        \
    cudaError_t _e = (call);                                                    \
    if (_e != cudaSuccess) {                                                    \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
                cudaGetErrorString(_e));                                        \
        exit(1);                                                                \
    }                                                                           \
} while (0)

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void wait_us(double us, int use_sleep) {
    if (us <= 0.0) return;
    if (use_sleep) {
        struct timespec ts;
        ts.tv_sec  = (time_t)(us / 1e6);
        ts.tv_nsec = (long)((us - (double)ts.tv_sec * 1e6) * 1e3);
        nanosleep(&ts, NULL);
    } else {
        double end = now_us() + us;
        while (now_us() < end) {}
    }
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double pct_slice(const double *arr, int lo, int hi, double p) {
    int n = hi - lo;
    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) tmp[i] = arr[lo + i];
    qsort(tmp, (size_t)n, sizeof(double), cmp_d);
    double idx = p * (double)(n - 1);
    int i0 = (int)idx, i1 = i0 + 1 < n ? i0 + 1 : i0;
    double v = tmp[i0] + (idx - (double)i0) * (tmp[i1] - tmp[i0]);
    free(tmp);
    return v;
}

/* Оценка момента окончания переходного процесса:
   скользящая медиана окна W=11 остаётся в пределах base + max(2% * base, 3 * MAD)
   на протяжении H=15 подряд идущих итераций (начиная с i=1). */
static void detect_transient(const double *us, const double *ts_ms, int n,
                             int *n_trans_out, double *t_trans_ms_out) {
    int tail_lo = n >= 200 ? 150 : n / 2;
    double base = pct_slice(us, tail_lo, n, 0.50);
    double *dev = (double *)malloc((size_t)(n - tail_lo) * sizeof(double));
    for (int i = tail_lo; i < n; ++i) dev[i - tail_lo] = fabs(us[i] - base);
    qsort(dev, (size_t)(n - tail_lo), sizeof(double), cmp_d);
    double mad = dev[(n - tail_lo) / 2];
    free(dev);

    double tol = 0.02 * base;
    if (3.0 * mad > tol) tol = 3.0 * mad;

    const int W = 11, H = 15;
    int run = 0, found = n;
    for (int i = 1; i + W <= n; ++i) {
        double m = pct_slice(us, i, i + W, 0.50);
        if (fabs(m - base) <= tol) {
            if (++run >= H) {
                found = i - H + 1;
                break;
            }
        } else {
            run = 0;
        }
    }
    *n_trans_out = found;
    *t_trans_ms_out = (found < n) ? (ts_ms[found] - ts_ms[1]) : (ts_ms[n - 1] - ts_ms[1]);
}

static void run_case(const char *tag, int src, int dst, size_t bytes,
                     int warmup, double pause_ms, int pause_sleep,
                     double gap_us, int gap_sleep, int iters) {
    void *d_src = NULL, *d_dst = NULL;
    cudaStream_t st = NULL;
    CHECK(cudaSetDevice(src));
    CHECK(cudaMalloc(&d_src, bytes));
    CHECK(cudaMemset(d_src, 0xAA, bytes));
    CHECK(cudaStreamCreate(&st));
    CHECK(cudaSetDevice(dst));
    CHECK(cudaMalloc(&d_dst, bytes));
    CHECK(cudaMemset(d_dst, 0x00, bytes));
    CHECK(cudaSetDevice(src));
    CHECK(cudaDeviceSynchronize());

    for (int i = 0; i < warmup; ++i) {
        CHECK(cudaMemcpyPeerAsync(d_dst, dst, d_src, src, bytes, st));
        CHECK(cudaStreamSynchronize(st));
    }
    if (pause_ms > 0.0) wait_us(pause_ms * 1e3, pause_sleep);

    double *us    = (double *)malloc((size_t)iters * sizeof(double));
    double *ts_ms = (double *)malloc((size_t)iters * sizeof(double));
    double t_start = now_us();

    for (int i = 0; i < iters; ++i) {
        if (i > 0 && gap_us > 0.0) wait_us(gap_us, gap_sleep);
        double t0 = now_us();
        ts_ms[i] = (t0 - t_start) * 1e-3;
        CHECK(cudaMemcpyPeerAsync(d_dst, dst, d_src, src, bytes, st));
        CHECK(cudaStreamSynchronize(st));
        us[i] = now_us() - t0;
    }

    int tail_lo = iters >= 200 ? 150 : iters / 2;
    double med_all  = pct_slice(us, 1, iters, 0.50);
    double med_tail = pct_slice(us, tail_lo, iters, 0.50);
    double iqr_tail = pct_slice(us, tail_lo, iters, 0.75) - pct_slice(us, tail_lo, iters, 0.25);
    int n_tr = 0;
    double t_tr = 0.0;
    detect_transient(us, ts_ms, iters, &n_tr, &t_tr);

    printf("%-24s %d->%d %7zuB w=%3d pause=%5.0fms(%c) gap=%6.0fus(%c) | "
           "i0=%6.1f med=%6.2f tail=%6.2f(iqr=%4.2f) | r[2..10]=%.2f r[10..30]=%.2f r[30..100]=%.2f | tr=%3dit/%.2fms\n",
           tag, src, dst, bytes, warmup, pause_ms, pause_sleep ? 'S' : 'B',
           gap_us, gap_sleep ? 'S' : 'B',
           us[0], med_all, med_tail, iqr_tail,
           pct_slice(us, 2, 10, 0.50) / med_tail,
           pct_slice(us, 10, 30, 0.50) / med_tail,
           pct_slice(us, 30, 100, 0.50) / med_tail,
           n_tr, t_tr);
    fflush(stdout);

    free(us);
    free(ts_ms);
    CHECK(cudaSetDevice(src));
    CHECK(cudaStreamDestroy(st));
    CHECK(cudaFree(d_src));
    CHECK(cudaSetDevice(dst));
    CHECK(cudaFree(d_dst));
}

int main(void) {
    int ndev = 0;
    CHECK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) { fprintf(stderr, "Need >=2 GPUs\n"); return 1; }
    int can01 = 0, can10 = 0;
    CHECK(cudaDeviceCanAccessPeer(&can01, 0, 1));
    CHECK(cudaDeviceCanAccessPeer(&can10, 1, 0));
    if (can01) { CHECK(cudaSetDevice(0)); CHECK(cudaDeviceEnablePeerAccess(1, 0)); }
    if (can10) { CHECK(cudaSetDevice(1)); CHECK(cudaDeviceEnablePeerAccess(0, 0)); }
    printf("GPUs=%d PeerAccess 0->1=%d 1->0=%d (B=busy-wait, S=nanosleep)\n\n", ndev, can01, can10);

    size_t sizes[] = {64, 2 * 1024 * 1024};

    printf("=== EXP A: Interval sweep L(dt), warmup=300, busy-wait ===\n");
    double gaps[] = {0, 50, 100, 200, 500, 1000, 2000, 4000, 8000, 16000};
    for (int si = 0; si < 2; ++si) {
        for (int gi = 0; gi < 10; ++gi) {
            int it = gaps[gi] >= 8000 ? 120 : 200;
            run_case("A_gap_busy", 0, 1, sizes[si], 300, 0, 0, gaps[gi], 0, it);
        }
    }

    printf("\n=== EXP B: busy-wait vs nanosleep at 2ms and 8ms ===\n");
    for (int si = 0; si < 2; ++si) {
        run_case("B_gap_2ms_busy",  0, 1, sizes[si], 300, 0, 0, 2000, 0, 150);
        run_case("B_gap_2ms_sleep", 0, 1, sizes[si], 300, 0, 0, 2000, 1, 150);
        run_case("B_gap_8ms_busy",  0, 1, sizes[si], 300, 0, 0, 8000, 0, 120);
        run_case("B_gap_8ms_sleep", 0, 1, sizes[si], 300, 0, 0, 8000, 1, 120);
    }

    printf("\n=== EXP C: Cold start (warmup=0) at different gaps ===\n");
    double cgaps[] = {0, 50, 500, 8000};
    for (int si = 0; si < 2; ++si) {
        for (int gi = 0; gi < 4; ++gi) {
            int it = cgaps[gi] >= 8000 ? 150 : 300;
            run_case("C_cold_w0", 0, 1, sizes[si], 0, 0, 0, cgaps[gi], 0, it);
        }
    }

    printf("\n=== EXP D: Pause after warmup=300 (busy-wait vs sleep), then back-to-back ===\n");
    double pauses[] = {10, 100, 500, 2000};
    for (int si = 0; si < 2; ++si) {
        for (int pi = 0; pi < 4; ++pi) {
            run_case("D_pause_busy",  0, 1, sizes[si], 300, pauses[pi], 0, 0, 0, 300);
            run_case("D_pause_sleep", 0, 1, sizes[si], 300, pauses[pi], 1, 0, 0, 300);
        }
    }
    return 0;
}
