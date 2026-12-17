#define _GNU_SOURCE   /* sched_getcpu, pthread_setaffinity_np, CPU_* */

#include "gpu_common.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#if defined(OPEN_MPI) && OPEN_MPI
#include "mpi-ext.h"
#endif

void cuda_ok(cudaError_t e, const char *msg) {
	if (e != cudaSuccess) {
		fprintf(stderr, "%s: %s\n", msg, cudaGetErrorString(e));
		abort();
	}
}

void mpi_ok(int err, const char *msg) {
	if (err == MPI_SUCCESS)
		return;
	char buf[MPI_MAX_ERROR_STRING];
	int  len = 0;
	if (MPI_Error_string(err, buf, &len) == MPI_SUCCESS && len > 0)
		fprintf(stderr, "%s: %s\n", msg, buf);
	else
		fprintf(stderr, "%s: MPI error code %d\n", msg, err);
	MPI_Abort(MPI_COMM_WORLD, 1);
}

int mpi_cuda_aware(void) {
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
	return MPIX_Query_cuda_support() == 1;
#else
	return 0;
#endif
}

void *xmalloc(size_t n) {
	void *p = malloc(n ? n : 1);
	if (!p) {
		fprintf(stderr, "out of memory (%zu bytes)\n", n);
		abort();
	}
	return p;
}

void *xcalloc(size_t n, size_t size) {
	void *p = calloc(n ? n : 1, size ? size : 1);
	if (!p) {
		fprintf(stderr, "out of memory (%zu x %zu bytes)\n", n, size);
		abort();
	}
	return p;
}

/* ------------------------------------------------------------------ */
/* Аргументы командной строки                                          */
/* ------------------------------------------------------------------ */

void help(int rank) {
	if (rank != 0)
		return;
	printf(
		"gpu2 — GPU pair latency (one_to_one | all_to_all | one_to_all | all_to_one), C version\n"
		"  --bytes N       message size in bytes (default 4 MB)\n"
		"  --warmup N      warmup iterations per pair\n"
		"  --iters N       measured iterations per pair\n"
		"  --env E         custom | host | default (auto = custom, old name)\n"
		"                  host: buffers in VRAM are given to MPI, UCX copies through RAM itself\n"
		"                  (no cuda_ipc, no GPUDirect RDMA, pipeline fragments in RAM)\n"
		"                  default: only UCX_TLS=^tcp, no adapter choice; Open MPI\n"
		"                  and UCX pick the path themselves\n"
		"  --gpus L        GPU for local ranks in order, e.g. 0,2 (default: local rank)\n"
		"  --sys-via-host  pairs of GPUs of different CPUs on one node go via RAM\n"
		"                  (shared RAM buffer in one_to_one, pinned RAM + MPI in simultaneous modes);\n"
		"                  other pairs as the env says. On by default for --env custom; --no-sys-via-host turns it off\n"
		"  --mode M        one_to_one | all_to_all | one_to_all | all_to_one (default one_to_one)\n"
		"  --order O       seq | random (default seq): one_to_one — order of pairs, other modes — order of rounds\n"
		"  --send-order O  random | seq (default random): simultaneous modes — order of MPI_Isend calls per iter\n"
		"                  (send positions 0..N-1 are saved to raw/*.spos)\n"
		"  --wait W        some | any (default some): simultaneous modes — MPI_Waitsome or MPI_Waitany\n"
		"  --seed N        seed for --order random and --send-order random (default: random per run)\n"
		"  --cpu-log       CPU of sender/receiver per iteration (raw/*.scpu, *.rcpu)\n"
		"  --prespin-sec S busy-spin S seconds on every rank before the first pair (round)\n"
		"  --gpu-prespin-sec S  GPU D2D memory/DMA warmup for S seconds before the first pair (round)\n"
		"  --pin-main K    pin the main thread to the K-th CPU (from 0) of its mask after init\n"
		"  --p2p P         one_to_one: blocking (MPI_Send/MPI_Recv, default) |\n"
		"                  nonblocking (MPI_Isend/MPI_Irecv + MPI_Wait)\n"
		"  --probe         core and L3 latency probes before/after each pair (round in other modes)\n"
		"                  (raw/*.sprobe, *.rprobe: core_ns l3_ns before, then after)\n"
		"  --verify        new pattern in every message, receiver checks length and content outside\n"
		"                  the timed interval; lines \"verify src -> dst checked= bad= early=\"\n"
		"  --sync S        rtt (default) | barrier\n"
		"  --rtt-window-us U  RTT slot step in us (0 = auto)\n"
		"  --rtt-skew-us S artificial sender start skew in us (one_to_one, RTT only)\n"
		"  --rtt-jitter-log save RTT slot wake-up deviations in us (raw/*.sjitter, *.rjitter)\n"
		"  --no-cuda-sync  one_to_one: skip cudaDeviceSynchronize inside [t0, t1] (for error/verify tests)\n"
		"  --diag-errors   run timer, idle cudaDeviceSynchronize and RTT clock-drift microbenchmarks\n"
		"  --stat S        all | avg | med | min | max | var | std\n"
		"  --out FILE, -o FILE  write output to FILE (rank 0 only)\n"
		"  --debug, -d     verbose debug logs to stderr\n"
		"\n"
		"UCX variables are set before MPI_Init with overwrite=0 (an explicit export wins):\n"
		"  custom: UCX_TLS=cuda_copy,cuda_ipc,<ib>,cma,sm,self UCX_IB_GPU_DIRECT_RDMA=y\n"
		"          UCX_RNDV_SCHEME=auto UCX_NET_DEVICES=<IB adapter closest to the GPU>\n"
		"  host:   UCX_TLS=cuda_copy,<ib>,cma,sm,self UCX_IB_GPU_DIRECT_RDMA=n\n"
		"          UCX_RNDV_SCHEME=auto <fragment memory type>=host UCX_NET_DEVICES=<closest IB>\n"
		"  default: UCX_TLS=^tcp\n");
}

static void bad_arg(int rank, const char *fmt, ...) __attribute__((noreturn, format(printf, 2, 3)));
static void bad_arg(int rank, const char *fmt, ...) {
	if (rank == 0) {
		va_list ap;
		va_start(ap, fmt);
		vfprintf(stderr, fmt, ap);
		va_end(ap);
		fputc('\n', stderr);
	}
	MPI_Abort(MPI_COMM_WORLD, 1);
	exit(1);
}

static Mode parse_mode(const char *s, int rank) {
	if (!strcmp(s, "one_to_one") || !strcmp(s, "sequential") || !strcmp(s, "1to1") ||
	    !strcmp(s, "one_to_one_v2"))
		return MODE_ONE_TO_ONE;
	if (!strcmp(s, "all_to_all") || !strcmp(s, "alltoall") || !strcmp(s, "parallel"))
		return MODE_ALL_TO_ALL;
	if (!strcmp(s, "one_to_all")) return MODE_ONE_TO_ALL;
	if (!strcmp(s, "all_to_one")) return MODE_ALL_TO_ONE;
	bad_arg(rank, "unknown --mode: %s (use one_to_one|all_to_all|one_to_all|all_to_one)", s);
}

const char *mode_to_string(Mode mode) {
	switch (mode) {
	case MODE_ALL_TO_ALL: return "all_to_all";
	case MODE_ONE_TO_ALL: return "one_to_all";
	case MODE_ALL_TO_ONE: return "all_to_one";
	default:              return "one_to_one";
	}
}

static Env parse_env(const char *s, int rank) {
	if (!strcmp(s, "custom") || !strcmp(s, "auto")) return ENV_CUSTOM;   /* auto — прежнее имя */
	if (!strcmp(s, "host")) return ENV_HOST;
	if (!strcmp(s, "default")) return ENV_DEFAULT;
	bad_arg(rank, "unknown --env: %s (use custom|host|default)", s);
}

const char *env_to_string(Env env) {
	switch (env) {
	case ENV_HOST:    return "host";
	case ENV_DEFAULT: return "default";
	default:          return "custom";
	}
}

static StatOut parse_stat_out(const char *s, int rank) {
	if (!strcmp(s, "all")) return STAT_ALL;
	if (!strcmp(s, "avg")) return STAT_AVG;
	if (!strcmp(s, "med")) return STAT_MED;
	if (!strcmp(s, "min")) return STAT_MIN;
	if (!strcmp(s, "max")) return STAT_MAX;
	if (!strcmp(s, "var")) return STAT_VAR;
	if (!strcmp(s, "std")) return STAT_STD;
	bad_arg(rank, "unknown --stat: %s (use all|avg|med|min|max|var|std)", s);
}

int parse_gpu_list(const char *s, int *out, int max) {
	int n = 0;
	const char *p = s;
	if (!s || !*s) return 0;
	for (;;) {
		const char *q = p;
		while (*q && *q != ',') {
			if (!isdigit((unsigned char)*q)) return 0;
			++q;
		}
		if (q == p || n >= max) return 0;
		out[n++] = atoi(p);
		if (!*q) break;
		p = q + 1;
	}
	return n;
}

static const char *next_arg(int argc, char **argv, int *i, const char *name, int rank) {
	if (*i + 1 >= argc)
		bad_arg(rank, "missing value for %s", name);
	return argv[++*i];
}

Args parse_args(int argc, char **argv, int rank) {
	int  sys_flag = -1;   /* --sys-via-host: 1, --no-sys-via-host: 0, не задано: -1 */
	int  seed_set = 0;
	Args a;
	memset(&a, 0, sizeof(a));
	a.nbytes           = 4u * 1000u * 1000u;
	a.warmup           = 10;
	a.iters            = 50;
	a.env              = ENV_CUSTOM;
	a.stat_out         = STAT_ALL;
	a.mode             = MODE_ONE_TO_ONE;
	a.save_raw_samples = 1;
	a.seed             = 0;
	a.pin_main         = -1;
	a.sync_mode        = SYNC_RTT;   /* по умолчанию синхронизация по времени с калибровкой RTT */
	a.random_send_order = 1;         /* по умолчанию случайный порядок MPI_Isend на итерацию */
	a.wait_some        = 1;          /* по умолчанию MPI_Waitsome */
	{
		const char *env_sync = getenv("GPU_SYNC");
		if (env_sync && !strcmp(env_sync, "barrier")) a.sync_mode = SYNC_BARRIER;
		else if (env_sync && !strcmp(env_sync, "rtt")) a.sync_mode = SYNC_RTT;
		const char *env_win = getenv("GPU_RTT_WINDOW_US");
		if (env_win && *env_win) a.rtt_window_us = atof(env_win);
	}

	for (int i = 1; i < argc; ++i) {
		const char *s = argv[i];
		if (!strcmp(s, "--bytes"))
			a.nbytes = (size_t)strtoull(next_arg(argc, argv, &i, s, rank), NULL, 10);
		else if (!strcmp(s, "--warmup"))
			a.warmup = atoi(next_arg(argc, argv, &i, s, rank));
		else if (!strcmp(s, "--iters"))
			a.iters = atoi(next_arg(argc, argv, &i, s, rank));
		else if (!strcmp(s, "--env"))
			a.env = parse_env(next_arg(argc, argv, &i, s, rank), rank);
		else if (!strcmp(s, "--mode"))
			a.mode = parse_mode(next_arg(argc, argv, &i, s, rank), rank);
		else if (!strcmp(s, "--stat"))
			a.stat_out = parse_stat_out(next_arg(argc, argv, &i, s, rank), rank);
		else if (!strcmp(s, "--out") || !strcmp(s, "-o"))
			a.out_path = next_arg(argc, argv, &i, "--out", rank);
		else if (!strcmp(s, "--debug") || !strcmp(s, "-d"))
			a.debug = 1;
		else if (!strcmp(s, "--order")) {
			const char *o = next_arg(argc, argv, &i, s, rank);
			if (!strcmp(o, "random")) a.random_order = 1;
			else if (!strcmp(o, "seq")) a.random_order = 0;
			else bad_arg(rank, "unknown --order: %s (use seq|random)", o);
		} else if (!strcmp(s, "--send-order")) {
			const char *o = next_arg(argc, argv, &i, s, rank);
			if (!strcmp(o, "random")) a.random_send_order = 1;
			else if (!strcmp(o, "seq")) a.random_send_order = 0;
			else bad_arg(rank, "unknown --send-order: %s (use random|seq)", o);
		} else if (!strcmp(s, "--wait")) {
			const char *w = next_arg(argc, argv, &i, s, rank);
			if (!strcmp(w, "some")) a.wait_some = 1;
			else if (!strcmp(w, "any")) a.wait_some = 0;
			else bad_arg(rank, "unknown --wait: %s (use some|any)", w);
		} else if (!strcmp(s, "--seed")) {
			a.seed = (unsigned)strtoul(next_arg(argc, argv, &i, s, rank), NULL, 10);
			seed_set = 1;
		} else if (!strcmp(s, "--cpu-log"))
			a.cpu_log = 1;
		else if (!strcmp(s, "--prespin-sec"))
			a.prespin_sec = atof(next_arg(argc, argv, &i, s, rank));
		else if (!strcmp(s, "--gpu-prespin-sec"))
			a.gpu_prespin_sec = atof(next_arg(argc, argv, &i, s, rank));
		else if (!strcmp(s, "--pin-main"))
			a.pin_main = atoi(next_arg(argc, argv, &i, s, rank));
		else if (!strcmp(s, "--probe"))
			a.probe = 1;
		else if (!strcmp(s, "--verify"))
			a.verify = 1;
		else if (!strcmp(s, "--p2p")) {
			const char *o = next_arg(argc, argv, &i, s, rank);
			if (!strcmp(o, "nonblocking")) a.p2p_nonblocking = 1;
			else if (!strcmp(o, "blocking")) a.p2p_nonblocking = 0;
			else bad_arg(rank, "unknown --p2p: %s (use blocking|nonblocking)", o);
		} else if (!strcmp(s, "--sys-via-host"))
			sys_flag = 1;
		else if (!strcmp(s, "--no-sys-via-host"))
			sys_flag = 0;
		else if (!strcmp(s, "--gpus")) {
			a.n_gpus = parse_gpu_list(next_arg(argc, argv, &i, s, rank), a.gpus, MAX_GPUS_ARG);
			if (a.n_gpus == 0)
				bad_arg(rank, "--gpus: список номеров через запятую, например 0,2");
		} else if (!strcmp(s, "--sync")) {
			const char *v = next_arg(argc, argv, &i, s, rank);
			if (!strcmp(v, "barrier")) a.sync_mode = SYNC_BARRIER;
			else if (!strcmp(v, "rtt")) a.sync_mode = SYNC_RTT;
			else bad_arg(rank, "unknown --sync: %s (use barrier|rtt)", v);
		} else if (!strcmp(s, "--rtt-window-us")) {
			a.rtt_window_us = atof(next_arg(argc, argv, &i, s, rank));
			if (a.rtt_window_us < 0.0) bad_arg(rank, "--rtt-window-us must be >= 0");
		} else if (!strcmp(s, "--rtt-skew-us")) {
			a.rtt_skew_us = atof(next_arg(argc, argv, &i, s, rank));
		} else if (!strcmp(s, "--rtt-jitter-log")) {
			a.rtt_jitter_log = 1;
		} else if (!strcmp(s, "--no-cuda-sync")) {
			a.no_cuda_sync = 1;
		} else if (!strcmp(s, "--diag-errors")) {
			a.diag_errors = 1;
		} else if (!strcmp(s, "--help") || !strcmp(s, "-h")) {
			help(rank);
			mpi_ok(MPI_Finalize(), "MPI_Finalize");
			exit(0);
		} else
			bad_arg(rank, "unknown arg: %s", s);
	}
	if (a.warmup < 0) bad_arg(rank, "--warmup must be >= 0");
	if (a.prespin_sec < 0 || a.gpu_prespin_sec < 0)
		bad_arg(rank, "--prespin-sec / --gpu-prespin-sec must be >= 0");
	if (a.iters <= 0) bad_arg(rank, "--iters must be > 0");
	if (a.nbytes == 0) bad_arg(rank, "--bytes must be > 0");
	if (a.nbytes > (size_t)0x7fffffff) bad_arg(rank, "--bytes must fit in int (MPI count)");
	/* custom по умолчанию обходит прямой путь между GPU разных процессоров во всех режимах */
	if (a.p2p_nonblocking && a.mode != MODE_ONE_TO_ONE)
		bad_arg(rank, "--p2p nonblocking только для --mode one_to_one (остальные режимы и так неблокирующие)");
	if (sys_flag == -1) {
		a.sys_via_host     = a.env == ENV_CUSTOM;
		a.sys_via_host_def = a.sys_via_host;
	} else {
		a.sys_via_host = sys_flag == 1;
	}
	if (!seed_set) {
		if (rank == 0) {
			struct timespec ts;
			clock_gettime(CLOCK_REALTIME, &ts);
			a.seed = (unsigned)ts.tv_sec ^ (unsigned)ts.tv_nsec ^ ((unsigned)getpid() * 2654435761u);
			if (a.seed == 0) a.seed = 1;
		}
		mpi_ok(MPI_Bcast(&a.seed, 1, MPI_UNSIGNED, 0, MPI_COMM_WORLD), "MPI_Bcast(seed)");
	}
	return a;
}

/* ------------------------------------------------------------------ */
/* Вывод                                                               */
/* ------------------------------------------------------------------ */

static int   g_out_rank = -1;
static FILE *g_out_file = NULL;

void out_open(int rank, const char *path) {
	g_out_rank = rank;
	if (rank != 0 || !path) return;
	g_out_file = fopen(path, "w");
	if (!g_out_file) {
		fprintf(stderr, "gpu2: cannot open --out %s\n", path);
		MPI_Abort(MPI_COMM_WORLD, 1);
	}
}

void out_printf(const char *fmt, ...) {
	if (g_out_rank != 0) return;
	va_list ap;
	va_start(ap, fmt);
	vprintf(fmt, ap);
	va_end(ap);
	if (g_out_file) {
		va_start(ap, fmt);
		vfprintf(g_out_file, fmt, ap);
		va_end(ap);
	}
}

void out_close(void) {
	fflush(stdout);
	if (g_out_file) fclose(g_out_file);
	g_out_file = NULL;
}

/* ------------------------------------------------------------------ */
/* Метки, статистики                                                   */
/* ------------------------------------------------------------------ */

char **build_rank_labels(const char *hosts_recv, int nproc, int host_len) {
	char **labels = xcalloc((size_t)nproc, sizeof(char *));
	char  (*seen)[MPI_MAX_PROCESSOR_NAME] = xcalloc((size_t)nproc, MPI_MAX_PROCESSOR_NAME);
	int   *counts = xcalloc((size_t)nproc, sizeof(int));
	int    n_seen = 0;

	for (int r = 0; r < nproc; ++r) {
		char host[MPI_MAX_PROCESSOR_NAME];
		snprintf(host, sizeof(host), "%s", hosts_recv + (size_t)r * (size_t)host_len);
		char *dot = strchr(host, '.');                       /* короткое имя узла */
		if (dot) *dot = '\0';

		int k = 0;
		while (k < n_seen && strcmp(seen[k], host) != 0) ++k;
		if (k == n_seen) {
			snprintf(seen[n_seen], MPI_MAX_PROCESSOR_NAME, "%s", host);
			counts[n_seen++] = 0;
		}
		const int local_idx = counts[k]++;

		size_t pos = strlen(host);                           /* цифры в конце имени */
		while (pos > 0 && isdigit((unsigned char)host[pos - 1])) --pos;
		const char *token = host[pos] ? host + pos : host;

		labels[r] = xmalloc(LABEL_LEN);
		snprintf(labels[r], LABEL_LEN, "%.*s.%d", LABEL_LEN - 16, token, local_idx);
	}
	free(seen);
	free(counts);
	return labels;
}

void free_rank_labels(char **labels, int nproc) {
	if (!labels) return;
	for (int r = 0; r < nproc; ++r) free(labels[r]);
	free(labels);
}

static int cmp_double(const void *a, const void *b) {
	const double x = *(const double *)a, y = *(const double *)b;
	return (x > y) - (x < y);
}

void fill_ack(const double *samples, size_t n, double *ack) {
	for (int i = 0; i < ACK_FIELDS; ++i) ack[i] = 0.0;
	if (n == 0) return;

	double sum = 0.0, mn = samples[0], mx = samples[0];
	for (size_t i = 0; i < n; ++i) {
		sum += samples[i];
		if (samples[i] < mn) mn = samples[i];
		if (samples[i] > mx) mx = samples[i];
	}
	const double avg = sum / (double)n;

	double *sorted = xmalloc(n * sizeof(double));
	memcpy(sorted, samples, n * sizeof(double));
	qsort(sorted, n, sizeof(double), cmp_double);
	const size_t m   = n / 2;
	const double med = n % 2 == 0 ? (sorted[m - 1] + sorted[m]) * 0.5 : sorted[m];
	free(sorted);

	double var = 0.0;
	if (n > 1) {
		for (size_t i = 0; i < n; ++i) var += (samples[i] - avg) * (samples[i] - avg);
		var /= (double)(n - 1);
	}

	ack[ACK_AVG]   = avg;
	ack[ACK_MED]   = med;
	ack[ACK_MIN]   = mn;
	ack[ACK_MAX]   = mx;
	ack[ACK_VAR]   = var;
	ack[ACK_STD]   = sqrt(var);
	ack[ACK_VALID] = 1.0;
}

void print_verify_line(const char *src_label, const char *dst_label, const double *ack) {
	out_printf("verify %s -> %s checked=%.0f bad=%.0f early=%.0f\n", src_label, dst_label,
	           ack[ACK_V_CHECKED], ack[ACK_V_BAD], ack[ACK_V_EARLY]);
}

void print_pair_line(const char *line_name, const char *src_label, const char *dst_label,
                     const double *ack, StatOut stat) {
	const int d = REPORT_DIGITS;
	out_printf("%s %s -> %s ", line_name, src_label, dst_label);
	switch (stat) {
	case STAT_ALL:
		out_printf("avg_us=%.*f med_us=%.*f min_us=%.*f max_us=%.*f var_us=%.*f std_us=%.*f",
		           d, ack[ACK_AVG], d, ack[ACK_MED], d, ack[ACK_MIN], d, ack[ACK_MAX],
		           d, ack[ACK_VAR], d, ack[ACK_STD]);
		break;
	case STAT_AVG: out_printf("avg_us=%.*f", d, ack[ACK_AVG]); break;
	case STAT_MED: out_printf("med_us=%.*f", d, ack[ACK_MED]); break;
	case STAT_MIN: out_printf("min_us=%.*f", d, ack[ACK_MIN]); break;
	case STAT_MAX: out_printf("max_us=%.*f", d, ack[ACK_MAX]); break;
	case STAT_VAR: out_printf("var_us=%.*f", d, ack[ACK_VAR]); break;
	case STAT_STD: out_printf("std_us=%.*f", d, ack[ACK_STD]); break;
	}
	out_printf("\n");
}

/* ------------------------------------------------------------------ */
/* --verify                                                            */
/* ------------------------------------------------------------------ */

unsigned verify_tag(long it, int src, int dst) {
	const unsigned long h = (unsigned long)it * 37ul + (unsigned long)src * 11ul +
	                        (unsigned long)dst * 5ul;
	return 1u + (unsigned)(h % 255ul);   /* 37 не кратно 255: соседние итерации различны */
}

static inline unsigned char verify_byte(size_t k, unsigned tag) {
	return (unsigned char)((((uint32_t)k * 2654435761u) >> 24) ^ tag);
}

static unsigned char *verify_scratch(size_t n) {
	static unsigned char *h = NULL;
	static size_t         cap = 0;
	if (cap < n) {
		free(h);
		h   = xmalloc(n);
		cap = n;
	}
	return h;
}

static int verify_range(const unsigned char *h, size_t first, size_t len, unsigned tag) {
	for (size_t k = 0; k < len; ++k)
		if (h[k] != verify_byte(first + k, tag)) return 0;
	return 1;
}

void verify_fill(void *dev, size_t n, unsigned tag) {
	unsigned char *h = verify_scratch(n);
	for (size_t k = 0; k < n; ++k) h[k] = verify_byte(k, tag);
	cuda_ok(cudaMemcpy(dev, h, n, cudaMemcpyHostToDevice), "verify_fill");
}

int verify_ok(const void *dev, size_t n, unsigned tag) {
	unsigned char *h = verify_scratch(n);
	cuda_ok(cudaMemcpy(h, dev, n, cudaMemcpyDeviceToHost), "verify_ok");
	return verify_range(h, 0, n, tag);
}

int verify_edges_ok(const void *dev, size_t n, unsigned tag, cudaStream_t stream) {
	static unsigned char *h = NULL;
	if (!h) cuda_ok(cudaMallocHost((void **)&h, 2 * VERIFY_EDGE), "cudaMallocHost(verify edges)");
	const char  *d        = (const char *)dev;
	const size_t head     = n < VERIFY_EDGE ? n : VERIFY_EDGE;
	size_t       tail_off = n;
	if (n > VERIFY_EDGE) tail_off = n - VERIFY_EDGE > head ? n - VERIFY_EDGE : head;
	const size_t tail = n - tail_off;
	cuda_ok(cudaMemcpyAsync(h, d, head, cudaMemcpyDeviceToHost, stream), "verify_edges head");
	if (tail)
		cuda_ok(cudaMemcpyAsync(h + VERIFY_EDGE, d + tail_off, tail, cudaMemcpyDeviceToHost, stream),
		        "verify_edges tail");
	cuda_ok(cudaStreamSynchronize(stream), "verify_edges sync");
	return verify_range(h, 0, head, tag) && verify_range(h + VERIFY_EDGE, tail_off, tail, tag);
}

/* ------------------------------------------------------------------ */
/* CPU: привязка, время, генератор, --probe                            */
/* ------------------------------------------------------------------ */

int pin_thread_to_mask_cpu(int k) {
	cpu_set_t mask;
	CPU_ZERO(&mask);
	if (sched_getaffinity(0, sizeof(mask), &mask) != 0) return -1;
	for (int c = 0; c < CPU_SETSIZE; ++c) {
		if (!CPU_ISSET(c, &mask) || k-- > 0) continue;
		cpu_set_t one;
		CPU_ZERO(&one);
		CPU_SET(c, &one);
		return pthread_setaffinity_np(pthread_self(), sizeof(one), &one) == 0 ? c : -1;
	}
	return -1;
}

int current_cpu(void) { return sched_getcpu(); }

double epoch_now(void) {
	struct timespec ts;
	clock_gettime(CLOCK_REALTIME, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double mono_ns(void) {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

void rng_seed(Rng *r, unsigned long long seed) { r->s = seed; }

unsigned long long rng_next(Rng *r) {   /* splitmix64 */
	unsigned long long z = (r->s += 0x9E3779B97F4A7C15ull);
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
	return z ^ (z >> 31);
}

size_t rng_below(Rng *r, size_t n) {   /* без смещения: отбрасываем хвост */
	const unsigned long long lim = ~0ull - (~0ull % n);
	unsigned long long x;
	do x = rng_next(r); while (x >= lim);
	return (size_t)(x % n);
}

void shuffle_ints(int *a, size_t n, Rng *r) {
	for (size_t i = n; i > 1; --i) {
		const size_t j = rng_below(r, i);
		const int t = a[i - 1];
		a[i - 1] = a[j];
		a[j] = t;
	}
}

/* Строка кэша с номером следующей строки: один переход — один промах L2. */
typedef struct {
	uint32_t next;
	char     pad[60];
} __attribute__((aligned(64))) ProbeLine;

#define PROBE_LINES ((8u << 20) / sizeof(ProbeLine))

/* Случайный цикл по всем строкам (алгоритм Саттоло): аппаратная предвыборка
   не угадывает следующий адрес. Строится один раз. */
static const ProbeLine *probe_lines(void) {
	static ProbeLine *lines = NULL;
	if (lines) return lines;
	uint32_t *order = xmalloc(PROBE_LINES * sizeof(uint32_t));
	for (size_t i = 0; i < PROBE_LINES; ++i) order[i] = (uint32_t)i;
	Rng r;
	rng_seed(&r, 12345);
	for (size_t i = PROBE_LINES - 1; i > 0; --i) {
		const size_t j = rng_below(&r, i);   /* j в [0, i): цикл Саттоло */
		const uint32_t t = order[i];
		order[i] = order[j];
		order[j] = t;
	}
	if (posix_memalign((void **)&lines, 64, PROBE_LINES * sizeof(ProbeLine)) != 0) {
		fprintf(stderr, "probe: out of memory\n");
		abort();
	}
	for (size_t i = 0; i < PROBE_LINES; ++i)
		lines[order[i]].next = order[(i + 1) % PROBE_LINES];
	free(order);
	return lines;
}

static volatile uint64_t g_probe_sink = 0;
/* Константы читаются из volatile, чтобы компилятор не свернул цепочку в формулу. */
static volatile uint64_t g_probe_mul = 6364136223846793005ull;
static volatile uint64_t g_probe_add = 1442695040888963407ull;

ProbeResult cpu_probe(void) {
	const ProbeLine *lines = probe_lines();
	ProbeResult r = {0.0, 0.0};

	enum { CORE_STEPS = 200000, CHASE_STEPS = 50000 };
	uint64_t x = g_probe_sink | 1;
	const uint64_t mul = g_probe_mul, add = g_probe_add;
	double t0 = mono_ns();
	for (int i = 0; i < CORE_STEPS; ++i)
		x = x * mul + add;
	double t1 = mono_ns();
	r.core_ns = (t1 - t0) / CORE_STEPS;

	uint32_t p = (uint32_t)(x % PROBE_LINES);
	for (int i = 0; i < 2000; ++i) p = lines[p].next;   /* разогрев TLB и кэша */
	t0 = mono_ns();
	for (int i = 0; i < CHASE_STEPS; ++i) p = lines[p].next;
	t1 = mono_ns();
	r.l3_ns = (t1 - t0) / CHASE_STEPS;

	g_probe_sink = x + p;
	return r;
}

/* ------------------------------------------------------------------ */
/* Файлы raw/                                                          */
/* ------------------------------------------------------------------ */

static void sanitize(const char *lab, char *out, size_t cap) {
	size_t n = 0;
	for (const unsigned char *c = (const unsigned char *)lab; *c && n + 1 < cap; ++c)
		out[n++] = (isalnum(*c) || *c == '.' || *c == '-' || *c == '_') ? (char)*c : '_';
	out[n] = '\0';
	if (n == 0) snprintf(out, cap, "nolabel");
}

/* Открыть на дозапись raw/<base>_src<src>_dst<dst><ext> рядом с --out и записать
   строку-заголовок. NULL — писать не нужно или не получилось. */
static FILE *open_raw_file(const Args *args, const char *src_label, const char *dst_label,
                           const char *ext) {
	if (!args->save_raw_samples || !args->out_path || !*args->out_path)
		return NULL;

	char dir[4096], base[4096];
	const char *slash = strrchr(args->out_path, '/');
	if (slash) {
		snprintf(dir, sizeof(dir), "%.*s", (int)(slash - args->out_path), args->out_path);
		snprintf(base, sizeof(base), "%s", slash + 1);
	} else {
		snprintf(dir, sizeof(dir), ".");
		snprintf(base, sizeof(base), "%s", args->out_path);
	}
	const size_t bl = strlen(base);
	if (bl >= 4 && strcmp(base + bl - 4, ".txt") == 0) base[bl - 4] = '\0';

	char raw_dir[4200];
	snprintf(raw_dir, sizeof(raw_dir), "%s/raw", dir);
	if (mkdir(raw_dir, 0775) != 0 && errno != EEXIST) return NULL;

	char s[LABEL_LEN + 8], d[LABEL_LEN + 8], path[8400];
	sanitize(src_label, s, sizeof(s));
	sanitize(dst_label, d, sizeof(d));
	snprintf(path, sizeof(path), "%s/%s_src%s_dst%s%s", raw_dir, base, s, d, ext);
	FILE *f = fopen(path, "a");
	if (!f) return NULL;
	fprintf(f, "# src=%s dst=%s\n", src_label, dst_label);
	return f;
}

void append_raw_samples(const Args *args, const char *src_label, const char *dst_label,
                        const double *samples_us, size_t n, const double *start_times) {
	if (n == 0) return;
	FILE *f = open_raw_file(args, src_label, dst_label, ".raw");
	if (!f) return;
	/* Два столбца — время начала итерации (с, системные часы) и задержка (мкс);
	   без времени — только задержка, как в прежнем формате. */
	for (size_t i = 0; i < n; ++i) {
		if (start_times) fprintf(f, "%.6f ", start_times[i]);
		fprintf(f, "%.*f\n", REPORT_DIGITS, samples_us[i]);
	}
	fclose(f);
}

void append_raw_series(const Args *args, const char *src_label, const char *dst_label,
                       const double *values, size_t n, const char *ext, int digits) {
	if (n == 0) return;
	FILE *f = open_raw_file(args, src_label, dst_label, ext);
	if (!f) return;
	for (size_t i = 0; i < n; ++i) fprintf(f, "%.*f\n", digits, values[i]);
	fclose(f);
}

/* ------------------------------------------------------------------ */
/* Окно общей оперативной памяти узла                                  */
/* ------------------------------------------------------------------ */

void shared_window_create(SharedHostWindow *w, MPI_Comm node_comm, size_t my_bytes, int rank,
                          const Args *args) {
	memset(w, 0, sizeof(*w));
	w->win   = MPI_WIN_NULL;
	w->rank  = rank;
	w->debug = args->debug;
	void *base = NULL;
	mpi_ok(MPI_Win_allocate_shared((MPI_Aint)my_bytes, sizeof(char), MPI_INFO_NULL, node_comm,
	                               &base, &w->win),
	       "MPI_Win_allocate_shared");
}

char *shared_window_segment(SharedHostWindow *w, int local_rank, size_t need) {
	MPI_Aint size = 0;
	int      disp_unit = 0;
	void    *base = NULL;
	mpi_ok(MPI_Win_shared_query(w->win, local_rank, &size, &disp_unit, &base),
	       "MPI_Win_shared_query");
	char *p = (char *)base;
	if (!p || size < (MPI_Aint)need)
		return NULL;

	const cudaError_t reg = cudaHostRegister(p, need, cudaHostRegisterPortable);
	if ((reg == cudaSuccess || reg == cudaErrorHostMemoryAlreadyRegistered) &&
	    w->n_registered < MAX_GPUS_ARG) {
		w->registered[w->n_registered++] = p;
	} else if (w->debug) {
		fprintf(stderr, "[DBG r%d] shared host register skipped (local rank %d): %s\n", w->rank,
		        local_rank, cudaGetErrorString(reg));
	}
	if (reg != cudaSuccess)
		cudaGetLastError();   /* сбросить ошибку CUDA, чтобы она не всплыла позже */
	return p;
}

void shared_window_sync(const SharedHostWindow *w) {
	if (w->win != MPI_WIN_NULL) mpi_ok(MPI_Win_sync(w->win), "MPI_Win_sync");
}

void shared_window_free(SharedHostWindow *w) {
	for (int i = 0; i < w->n_registered; ++i)
		cuda_ok(cudaHostUnregister(w->registered[i]), "cudaHostUnregister");
	w->n_registered = 0;
	if (w->win != MPI_WIN_NULL)
		mpi_ok(MPI_Win_free(&w->win), "MPI_Win_free");
}

/* ------------------------------------------------------------------ */
/* Синхронизация по расписанию с калибровкой смещения часов через RTT  */
/* ------------------------------------------------------------------ */

#define RTT_CAL_ITERS 200
#define RTT_CAL_TAG   7701

double rtt_window_sec(const Args *args) {
	if (args->rtt_window_us > 0.0)
		return args->rtt_window_us * 1e-6;
	if (args->nbytes <= 65536u)
		return 500e-6;    /* 500 мкс для малых и средних сообщений */
	if (args->nbytes <= 524288u)
		return 2000e-6;   /* 2 мс */
	return 8000e-6;       /* 8 мс для крупных сообщений */
}

void rtt_sync_init(RttSync *rs, MPI_Comm comm, double window_s) {
	int cr = 0, cs = 0;
	mpi_ok(MPI_Comm_rank(comm, &cr), "rtt: MPI_Comm_rank");
	mpi_ok(MPI_Comm_size(comm, &cs), "rtt: MPI_Comm_size");
	memset(rs, 0, sizeof(*rs));
	rs->window = window_s;

	if (cr == 0) {
		rs->delta = 0.0;
		for (int p = 1; p < cs; ++p) {
			double min_rtt = 1e30, best_delta = 0.0;
			for (int k = 0; k < RTT_CAL_ITERS; ++k) {
				const double t_send = MPI_Wtime();
				double t_peer = 0.0;
				mpi_ok(MPI_Send(&t_send, 1, MPI_DOUBLE, p, RTT_CAL_TAG, comm), "rtt: Send");
				mpi_ok(MPI_Recv(&t_peer, 1, MPI_DOUBLE, p, RTT_CAL_TAG, comm, MPI_STATUS_IGNORE),
				       "rtt: Recv");
				const double t_recv = MPI_Wtime();
				const double rtt = t_recv - t_send;
				if (rtt < min_rtt) {
					min_rtt = rtt;
					best_delta = t_peer - (t_send + 0.5 * rtt);
				}
			}
			mpi_ok(MPI_Send(&best_delta, 1, MPI_DOUBLE, p, RTT_CAL_TAG + 1, comm), "rtt: Send delta");
		}
	} else {
		for (int k = 0; k < RTT_CAL_ITERS; ++k) {
			double dummy = 0.0;
			mpi_ok(MPI_Recv(&dummy, 1, MPI_DOUBLE, 0, RTT_CAL_TAG, comm, MPI_STATUS_IGNORE),
			       "rtt: Recv");
			const double t_now = MPI_Wtime();
			mpi_ok(MPI_Send(&t_now, 1, MPI_DOUBLE, 0, RTT_CAL_TAG, comm), "rtt: Send");
		}
		mpi_ok(MPI_Recv(&rs->delta, 1, MPI_DOUBLE, 0, RTT_CAL_TAG + 1, comm, MPI_STATUS_IGNORE),
		       "rtt: Recv delta");
	}

	mpi_ok(MPI_Barrier(comm), "rtt: MPI_Barrier(start)");
	double t0 = 0.0;
	if (cr == 0) t0 = MPI_Wtime() + 0.005;   /* 5 мс запас на рассылку Bcast */
	mpi_ok(MPI_Bcast(&t0, 1, MPI_DOUBLE, 0, comm), "rtt: MPI_Bcast(t0)");
	rs->t0 = t0;
}

void rtt_sync_rebase(RttSync *rs, MPI_Comm comm, int next_iter) {
	int cr = 0;
	mpi_ok(MPI_Comm_rank(comm, &cr), "rtt: MPI_Comm_rank(rebase)");
	mpi_ok(MPI_Barrier(comm), "rtt: MPI_Barrier(rebase)");
	double t_next = 0.0;
	if (cr == 0) t_next = MPI_Wtime() + 0.005;
	mpi_ok(MPI_Bcast(&t_next, 1, MPI_DOUBLE, 0, comm), "rtt: MPI_Bcast(rebase)");
	rs->t0 = t_next - (double)next_iter * rs->window;
}

double rtt_sync_wait_offset(RttSync *rs, int iter, double offset_s) {
	const double target = rs->t0 + (double)iter * rs->window + offset_s;
	double now = MPI_Wtime() - rs->delta;
	if (now > target) {
		++rs->misses;
		return (now - target) * 1e6;
	}
	while ((now = MPI_Wtime() - rs->delta) < target) {}
	return (now - target) * 1e6;
}

void rtt_sync_wait(RttSync *rs, int iter) {
	(void)rtt_sync_wait_offset(rs, iter, 0.0);
}

static double pct_sorted(const double *sorted, size_t n, double p) {
	if (n == 0) return 0.0;
	size_t idx = (size_t)(p * (double)(n - 1));
	if (idx >= n) idx = n - 1;
	return sorted[idx];
}

/* Контрольные микробенчмарки погрешностей (--diag-errors). */
void run_error_diagnostics(int rank, int nproc, char **rank_labels) {
	/* 1. Накладные расходы и разрешение MPI_Wtime, epoch_now, current_cpu */
	enum { N_TIMER = 100000, N_CUDA = 10000, N_DRIFT_STEPS = 30 };
	double *dt = xmalloc((size_t)N_TIMER * sizeof(double));
	double  min_pos = 1e30;
	for (int i = 0; i < N_TIMER; ++i) {
		const double t0 = MPI_Wtime();
		const double t1 = MPI_Wtime();
		const double d  = (t1 - t0) * 1e6;
		dt[i] = d;
		if (d > 0.0 && d < min_pos) min_pos = d;
	}
	qsort(dt, (size_t)N_TIMER, sizeof(double), cmp_double);
	const double wtick_us = MPI_Wtick() * 1e6;
	const double wt_med = pct_sorted(dt, N_TIMER, 0.50);
	const double wt_p95 = pct_sorted(dt, N_TIMER, 0.95);
	const double wt_p99 = pct_sorted(dt, N_TIMER, 0.99);

	/* epoch_now() overhead */
	volatile double sink_d = 0.0;
	for (int i = 0; i < N_TIMER; ++i) {
		const double t0 = MPI_Wtime();
		sink_d += epoch_now();
		const double t1 = MPI_Wtime();
		dt[i] = (t1 - t0) * 1e6;
	}
	qsort(dt, (size_t)N_TIMER, sizeof(double), cmp_double);
	const double ep_med = pct_sorted(dt, N_TIMER, 0.50);
	const double ep_p95 = pct_sorted(dt, N_TIMER, 0.95);

	/* current_cpu() overhead */
	volatile int sink_i = 0;
	for (int i = 0; i < N_TIMER; ++i) {
		const double t0 = MPI_Wtime();
		sink_i += current_cpu();
		const double t1 = MPI_Wtime();
		dt[i] = (t1 - t0) * 1e6;
	}
	qsort(dt, (size_t)N_TIMER, sizeof(double), cmp_double);
	const double cpu_med = pct_sorted(dt, N_TIMER, 0.50);
	const double cpu_p95 = pct_sorted(dt, N_TIMER, 0.95);
	(void)sink_d; (void)sink_i;

	/* 2. Стоимость cudaDeviceSynchronize() на простаивающем GPU */
	cuda_ok(cudaDeviceSynchronize(), "diag: warm cudaDeviceSynchronize");
	for (int i = 0; i < N_CUDA; ++i) {
		const double t0 = MPI_Wtime();
		cuda_ok(cudaDeviceSynchronize(), "diag: idle cudaDeviceSynchronize");
		const double t1 = MPI_Wtime();
		dt[i] = (t1 - t0) * 1e6;
	}
	qsort(dt, (size_t)N_CUDA, sizeof(double), cmp_double);
	const double cs_min = dt[0];
	const double cs_med = pct_sorted(dt, N_CUDA, 0.50);
	const double cs_p95 = pct_sorted(dt, N_CUDA, 0.95);
	const double cs_p99 = pct_sorted(dt, N_CUDA, 0.99);
	free(dt);

	/* Собираем сводку на ранг 0 */
	double local_stats[12] = {
		wtick_us, min_pos < 1e29 ? min_pos : 0.0, wt_med, wt_p95, wt_p99,
		ep_med, ep_p95, cpu_med, cpu_p95,
		cs_min, cs_med, cs_p95
	};
	double local_cs_p99 = cs_p99;
	double *all_stats  = rank == 0 ? xmalloc((size_t)nproc * 12 * sizeof(double)) : NULL;
	double *all_cs_p99 = rank == 0 ? xmalloc((size_t)nproc * sizeof(double)) : NULL;
	mpi_ok(MPI_Gather(local_stats, 12, MPI_DOUBLE, all_stats, 12, MPI_DOUBLE, 0, MPI_COMM_WORLD),
	       "diag: MPI_Gather stats");
	mpi_ok(MPI_Gather(&local_cs_p99, 1, MPI_DOUBLE, all_cs_p99, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD),
	       "diag: MPI_Gather cs_p99");
	if (rank == 0) {
		for (int r = 0; r < nproc; ++r) {
			const double *s = all_stats + (size_t)r * 12;
			out_printf("diag_timer rank=%s wtick_us=%.6f min_pos_us=%.6f wtime_med_us=%.4f "
			           "wtime_p95_us=%.4f wtime_p99_us=%.4f epoch_med_us=%.4f epoch_p95_us=%.4f "
			           "cpu_med_us=%.4f cpu_p95_us=%.4f\n",
			           rank_labels[r], s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8]);
			out_printf("diag_cuda_sync rank=%s idle_min_us=%.4f idle_med_us=%.4f "
			           "idle_p95_us=%.4f idle_p99_us=%.4f\n",
			           rank_labels[r], s[9], s[10], s[11], all_cs_p99[r]);
		}
	}
	free(all_stats);
	free(all_cs_p99);

	/* 3. Повторная калибровка смещения часов и оценка дрейфа (30 шагов по ~1 с) */
	mpi_ok(MPI_Barrier(MPI_COMM_WORLD), "diag: barrier before clock drift");
	const double t_start = MPI_Wtime();
	for (int step = 0; step < N_DRIFT_STEPS; ++step) {
		if (step > 0) {
			struct timespec ts = {1, 0};
			nanosleep(&ts, NULL);
		}
		mpi_ok(MPI_Barrier(MPI_COMM_WORLD), "diag: barrier step");
		const double t_rel = MPI_Wtime() - t_start;
		if (rank == 0) {
			for (int p = 1; p < nproc; ++p) {
				double min_rtt = 1e30, best_delta = 0.0;
				for (int k = 0; k < RTT_CAL_ITERS; ++k) {
					const double t_send = MPI_Wtime();
					double t_peer = 0.0;
					mpi_ok(MPI_Send(&t_send, 1, MPI_DOUBLE, p, RTT_CAL_TAG, MPI_COMM_WORLD),
					       "diag: Send");
					mpi_ok(MPI_Recv(&t_peer, 1, MPI_DOUBLE, p, RTT_CAL_TAG, MPI_COMM_WORLD,
					                MPI_STATUS_IGNORE), "diag: Recv");
					const double t_recv = MPI_Wtime();
					const double rtt = t_recv - t_send;
					if (rtt < min_rtt) {
						min_rtt = rtt;
						best_delta = t_peer - (t_send + 0.5 * rtt);
					}
				}
				out_printf("diag_clock root=%s peer=%s step=%d t_sec=%.3f min_rtt_us=%.4f "
				           "delta_us=%.4f\n",
				           rank_labels[0], rank_labels[p], step, t_rel, min_rtt * 1e6,
				           best_delta * 1e6);
			}
		} else {
			for (int k = 0; k < RTT_CAL_ITERS; ++k) {
				double dummy = 0.0;
				mpi_ok(MPI_Recv(&dummy, 1, MPI_DOUBLE, 0, RTT_CAL_TAG, MPI_COMM_WORLD,
				                MPI_STATUS_IGNORE), "diag: Recv peer");
				const double t_now = MPI_Wtime();
				mpi_ok(MPI_Send(&t_now, 1, MPI_DOUBLE, 0, RTT_CAL_TAG, MPI_COMM_WORLD),
				       "diag: Send peer");
			}
		}
	}
}

void gpu_prespin_run(double sec) {
	if (sec <= 0.0) return;
	const size_t bytes = 16u * 1024u * 1024u;
	void *d_a = NULL, *d_b = NULL;
	cuda_ok(cudaMalloc(&d_a, bytes), "gpu_prespin: cudaMalloc a");
	cuda_ok(cudaMalloc(&d_b, bytes), "gpu_prespin: cudaMalloc b");
	cuda_ok(cudaMemset(d_a, 0x5A, bytes), "gpu_prespin: cudaMemset");
	const double t0 = MPI_Wtime();
	while (MPI_Wtime() - t0 < sec) {
		cuda_ok(cudaMemcpyAsync(d_b, d_a, bytes, cudaMemcpyDeviceToDevice, 0),
		        "gpu_prespin: cudaMemcpyAsync");
		cuda_ok(cudaDeviceSynchronize(), "gpu_prespin: cudaDeviceSynchronize");
	}
	cuda_ok(cudaFree(d_a), "gpu_prespin: cudaFree a");
	cuda_ok(cudaFree(d_b), "gpu_prespin: cudaFree b");
	mpi_ok(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(gpu_prespin)");
}
