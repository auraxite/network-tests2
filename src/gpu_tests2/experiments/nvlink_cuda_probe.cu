/*
 * nvlink_cuda_probe.cu — чистый CUDA-тест без MPI и UCX для проверки
 * природы «медленного начала» (~150–200 передач) на паре GPU0 <-> GPU1 (NVLink).
 *
 * Проверяет гипотезы:
 *   1) Есть ли хвост 150–200 передач в чистой CUDA (cudaMemcpyPeerAsync) без MPI/UCX;
 *   2) Повторяется ли он на обратном направлении (GPU1 -> GPU0) сразу после GPU0 -> GPU1;
 *   3) Возвращается ли он после паузы sleep(2) (энергосбережение vs одноразовый прогрев).
 *
 * Сборка и запуск на 1 узле с 2 GPU:
 *   nvcc -O2 -o nvlink_cuda_probe experiments/nvlink_cuda_probe.cu
 *   srun -p intel-a100-pci5 -N 1 -n 1 --gpus-per-node=2 --time=00:05:00 ./nvlink_cuda_probe
 */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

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

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double med_slice(const double *arr, int lo, int hi) {
    int n = hi - lo;
    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) tmp[i] = arr[lo + i];
    qsort(tmp, (size_t)n, sizeof(double), cmp_d);
    double m = (n % 2) ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
    free(tmp);
    return m;
}

static void run_case(const char *label, int src, int dst, size_t bytes,
                     int warmup, int sleep_after_warmup_sec, int iters) {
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
    if (sleep_after_warmup_sec > 0) sleep((unsigned)sleep_after_warmup_sec);

    double *us = (double *)malloc((size_t)iters * sizeof(double));
    for (int i = 0; i < iters; ++i) {
        double t0 = now_us();
        CHECK(cudaMemcpyPeerAsync(d_dst, dst, d_src, src, bytes, st));
        CHECK(cudaStreamSynchronize(st));
        us[i] = now_us() - t0;
    }

    double base = med_slice(us, 150, iters);
    int wins[][2] = {{1, 2}, {2, 5}, {5, 10}, {10, 30}, {30, 60}, {60, 100}, {100, 150}, {150, iters}};
    printf("%-28s %d->%d %7zuB  i0=%7.1fus  base(150..300)=%6.2fus |",
           label, src, dst, bytes, us[0], base);
    for (int w = 0; w < 8; ++w) {
        double r = med_slice(us, wins[w][0], wins[w][1]) / base;
        printf(" %.2f", r);
    }
    printf("\n");

    free(us);
    CHECK(cudaSetDevice(src));
    CHECK(cudaStreamDestroy(st));
    CHECK(cudaFree(d_src));
    CHECK(cudaSetDevice(dst));
    CHECK(cudaFree(d_dst));
}

int main(void) {
    int ndev = 0;
    CHECK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        fprintf(stderr, "Need >= 2 GPUs, found %d\n", ndev);
        return 1;
    }
    int can01 = 0, can10 = 0;
    CHECK(cudaDeviceCanAccessPeer(&can01, 0, 1));
    CHECK(cudaDeviceCanAccessPeer(&can10, 1, 0));
    if (can01) { CHECK(cudaSetDevice(0)); CHECK(cudaDeviceEnablePeerAccess(1, 0)); }
    if (can10) { CHECK(cudaSetDevice(1)); CHECK(cudaDeviceEnablePeerAccess(0, 0)); }

    printf("PeerAccess 0->1=%d 1->0=%d\n", can01, can10);
    printf("Windows (ratio to 150..300): [1..2] [2..5] [5..10] [10..30] [30..60] [60..100] [100..150] [150..300]\n");

    size_t sizes[] = {64, 2 * 1024 * 1024};
    for (int si = 0; si < 2; ++si) {
        size_t B = sizes[si];
        run_case("cold_w0",        0, 1, B,   0, 0, 300);
        run_case("cold_w0_rev",    1, 0, B,   0, 0, 300);
        run_case("warm_w300",      0, 1, B, 300, 0, 300);
        run_case("warm_w300_slp2", 0, 1, B, 300, 2, 300);
    }
    return 0;
}
