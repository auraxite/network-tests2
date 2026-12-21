#include "gpu_simultaneous.h"

#include <stdlib.h>
#include <string.h>

static int pair_tag(int src, int dst, int nproc) { return src * nproc + dst; }

/* Идёт ли передача src -> dst в раунде с корнем root (в all_to_all root не важен). */
static int active(Mode mode, int root, int src, int dst) {
	if (src == dst) return 0;
	if (mode == MODE_ONE_TO_ALL) return src == root;
	if (mode == MODE_ALL_TO_ONE) return dst == root;
	return 1;
}

typedef struct {
	int          rank, nproc;
	const Args  *args;
	const int   *on_my_node;
	const int   *gpu_numa;
	char        *d_send, *d_recv;
	char        *h_send;         /* --sys-via-host: закреплённый буфер отправки в RAM */
	char       **recv_dev;       /* буфер приёма в памяти GPU на каждого соседа */
	char       **recv_host;      /* --sys-via-host: закреплённый буфер приёма в RAM для sys-пар */
	double     **samples;        /* samples[src][i] */
	double     **times;          /* times[src][i]: системное время начала итерации */
	double     **rcpu;           /* --cpu-log: CPU получателя на каждой итерации */
	double     **scpu;           /* --cpu-log: CPU отправителя на каждой итерации */
	double     **rjitter;        /* --rtt-jitter-log: отклонение старта получателя (мкс) */
	double     **sjitter;        /* --rtt-jitter-log: отклонение старта отправителя (мкс) */
	double     **spos;           /* позиция отправки MPI_Isend (0..N-1) на каждой итерации */
	size_t      *n_samples;
	size_t      *n_scpu;
	size_t      *n_sjitter;
	size_t      *n_spos;
	long        *v_checked, *v_bad, *v_early;
	cudaStream_t v_stream;
	long         iteration;      /* общий счётчик итераций: одинаков на всех рангах */
	MPI_Request *recv, *send;
	int         *got;
	int         *send_order;     /* перестановка получателей для MPI_Isend */
	int         *wait_idx;       /* индексы завершённых запросов для MPI_Waitsome */
	MPI_Status  *wait_st;        /* статусы для MPI_Waitsome (при --verify) */
	Rng          send_rng;       /* ГПСЧ порядка отправок MPI_Isend */
} State;

static int is_sys_pair(const State *s, int src, int dst) {
	if (!s->args->sys_via_host) return 0;
	if (!s->on_my_node[src] || !s->on_my_node[dst]) return 0;
	const int a = s->gpu_numa[src], b = s->gpu_numa[dst];
	return a >= 0 && b >= 0 && a != b;
}

static void one_iteration(State *s, int root, int measure, RttSync *rs, int iter) {
	const Args *args  = s->args;
	const int   nproc = s->nproc, rank = s->rank;
	const int   count = (int)args->nbytes;
	const long  it    = s->iteration++;
	const int   check = args->verify && measure;

	if (check) {
		/* Новый шаблон в свой буфер отправки, нули в буферы приёма. До выставления приёмов
		   и до барьера, поэтому в замер не попадает. */
		int sends = 0;
		for (int dst = 0; dst < nproc; ++dst) sends = sends || active(args->mode, root, rank, dst);
		if (sends) verify_fill(s->d_send, args->nbytes, verify_tag(it, rank, 0));
		cuda_ok(cudaMemset(s->d_recv, 0, args->nbytes), "verify: cudaMemset(d_recv)");
		for (int src = 0; src < nproc; ++src)
			if (active(args->mode, root, src, rank)) {
				cuda_ok(cudaMemset(s->recv_dev[src], 0, args->nbytes), "verify: cudaMemset(recv)");
				if (s->recv_host[src]) memset(s->recv_host[src], 0, args->nbytes);
			}
	}
	for (int i = 0; i < nproc; ++i) {
		s->recv[i] = MPI_REQUEST_NULL;
		s->send[i] = MPI_REQUEST_NULL;
		s->got[i]  = -1;
	}

	int expected = 0;
	for (int src = 0; src < nproc; ++src) {
		if (!active(args->mode, root, src, rank)) continue;
		++expected;
		void *rbuf = s->recv_host[src] ? (void *)s->recv_host[src] : (void *)s->recv_dev[src];
		mpi_ok(MPI_Irecv(rbuf, count, MPI_BYTE, src, pair_tag(src, rank, nproc),
		                 MPI_COMM_WORLD, &s->recv[src]), "MPI_Irecv");
	}

	/* Порядок отправок MPI_Isend готовим до синхронизации и замера t0:
	   сначала не-sys получатели (из VRAM), затем sys-получатели (после D2H). */
	int n_dev = 0, n_sys = 0;
	for (int dst = 0; dst < nproc; ++dst) {
		if (!active(args->mode, root, rank, dst)) continue;
		if (!is_sys_pair(s, rank, dst)) s->send_order[n_dev++] = dst;
	}
	for (int dst = 0; dst < nproc; ++dst) {
		if (!active(args->mode, root, rank, dst)) continue;
		if (is_sys_pair(s, rank, dst)) s->send_order[n_dev + n_sys++] = dst;
	}
	if (args->random_send_order) {
		if (n_dev > 1) shuffle_ints(s->send_order, (size_t)n_dev, &s->send_rng);
		if (n_sys > 1) shuffle_ints(s->send_order + n_dev, (size_t)n_sys, &s->send_rng);
	}
	if (measure) {
		const int n_send = n_dev + n_sys;
		for (int pos = 0; pos < n_send; ++pos) {
			const int dst = s->send_order[pos];
			s->spos[dst][s->n_spos[dst]++] = (double)pos;
		}
	}

	/* Общий старт итерации. Приёмы уже выставлены, поэтому синхронизация не задерживает передачу. */
	double j_us = 0.0;
	if (measure && rs)
		j_us = rtt_sync_wait_offset(rs, iter, 0.0);
	else
		mpi_ok(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(iteration)");
	if (measure) {
		const double ts  = epoch_now();
		const double cpu = args->cpu_log ? current_cpu() : 0.0;
		for (int src = 0; src < nproc; ++src) {
			if (!active(args->mode, root, src, rank)) continue;
			const size_t idx = s->n_samples[src];
			s->times[src][idx] = ts;
			if (s->rcpu) s->rcpu[src][idx] = cpu;
			if (s->rjitter) s->rjitter[src][idx] = j_us;
		}
		if (s->scpu || s->sjitter)
			for (int dst = 0; dst < nproc; ++dst)
				if (active(args->mode, root, rank, dst)) {
					if (s->scpu) s->scpu[dst][s->n_scpu[dst]++] = cpu;
					if (s->sjitter) s->sjitter[dst][s->n_sjitter[dst]++] = j_us;
				}
	}
	const double t0 = measure ? MPI_Wtime() : 0.0;

	/* Сначала запускаем не-sys отправки (из VRAM), чтобы они не ждали копию D2H для sys-пар. */
	for (int j = 0; j < n_dev; ++j) {
		const int dst = s->send_order[j];
		mpi_ok(MPI_Isend(s->d_send, count, MPI_BYTE, dst, pair_tag(rank, dst, nproc),
		                 MPI_COMM_WORLD, &s->send[dst]), "MPI_Isend device");
	}
	if (n_sys > 0) {
		cuda_ok(cudaMemcpy(s->h_send, s->d_send, args->nbytes, cudaMemcpyDeviceToHost),
		        "D2H(sys-via-host)");
		for (int j = 0; j < n_sys; ++j) {
			const int dst = s->send_order[n_dev + j];
			mpi_ok(MPI_Isend(s->h_send, count, MPI_BYTE, dst, pair_tag(rank, dst, nproc),
			                 MPI_COMM_WORLD, &s->send[dst]), "MPI_Isend host(sys)");
		}
	}

	if (args->wait_some) {
		int done = 0;
		while (done < expected) {
			int outcount = 0;
			mpi_ok(MPI_Waitsome(nproc, s->recv, &outcount, s->wait_idx,
			                    check ? s->wait_st : MPI_STATUSES_IGNORE),
			       "MPI_Waitsome");
			if (outcount == MPI_UNDEFINED || outcount <= 0) break;
			const double t_done = measure ? (MPI_Wtime() - t0) * 1e6 : 0.0;
			done += outcount;
			/* Сначала фиксируем время всем не-sys приёмам, чтобы H2D для sys не задерживал их отметку. */
			for (int k = 0; k < outcount; ++k) {
				const int src = s->wait_idx[k];
				if (check) mpi_ok(MPI_Get_count(&s->wait_st[k], MPI_BYTE, &s->got[src]), "MPI_Get_count");
				if (!s->recv_host[src] && measure)
					s->samples[src][s->n_samples[src]++] = t_done;
			}
			for (int k = 0; k < outcount; ++k) {
				const int src = s->wait_idx[k];
				if (s->recv_host[src]) {
					cuda_ok(cudaMemcpy(s->recv_dev[src], s->recv_host[src], args->nbytes,
					                   cudaMemcpyHostToDevice), "H2D(sys-via-host)");
					if (measure)
						s->samples[src][s->n_samples[src]++] = (MPI_Wtime() - t0) * 1e6;
				}
				if (check &&
				    !verify_edges_ok(s->recv_dev[src], args->nbytes, verify_tag(it, src, 0), s->v_stream))
					++s->v_early[src];
			}
		}
	} else {
		for (int done = 0; done < expected; ++done) {
			int        idx = MPI_UNDEFINED;
			MPI_Status st;
			mpi_ok(MPI_Waitany(nproc, s->recv, &idx, check ? &st : MPI_STATUS_IGNORE), "MPI_Waitany");
			if (idx == MPI_UNDEFINED) break;
			const int src = idx;
			if (check) mpi_ok(MPI_Get_count(&st, MPI_BYTE, &s->got[src]), "MPI_Get_count");
			if (s->recv_host[src])
				cuda_ok(cudaMemcpy(s->recv_dev[src], s->recv_host[src], args->nbytes,
				                   cudaMemcpyHostToDevice), "H2D(sys-via-host)");
			/* Данные уже в recv_dev[src]; синхронизация устройства здесь намеренно не делается:
			   она ждала бы и чужие передачи (NOTES.md gpu_tests). */
			if (measure)
				s->samples[src][s->n_samples[src]++] = (MPI_Wtime() - t0) * 1e6;
			if (check &&
			    !verify_edges_ok(s->recv_dev[src], args->nbytes, verify_tag(it, src, 0), s->v_stream))
				++s->v_early[src];   /* к моменту отметки времени края сообщения ещё не те */
		}
	}

	if (check) {
		cuda_ok(cudaDeviceSynchronize(), "verify: cudaDeviceSynchronize");
		for (int src = 0; src < nproc; ++src) {
			if (!active(args->mode, root, src, rank)) continue;
			++s->v_checked[src];
			if (s->got[src] != count ||
			    !verify_ok(s->recv_dev[src], args->nbytes, verify_tag(it, src, 0)))
				++s->v_bad[src];
		}
	}
	mpi_ok(MPI_Waitall(nproc, s->send, MPI_STATUSES_IGNORE), "MPI_Waitall sends");
}

/* Замеры на этом ранге как на получателе. row (nproc * ACK_FIELDS): элемент src — статистики
   пары (src, rank), свой элемент помечен valid = 1. */
static void run_simultaneous(int rank, int nproc, const Args *args, const int *on_my_node,
                             char **rank_labels, const int *gpu_numa, double *row) {
	DBG_LOG(rank, args, "%s RUN_BEGIN bytes=%zu env=%s", mode_to_string(args->mode), args->nbytes,
	        env_to_string(args->env));

	State s;
	memset(&s, 0, sizeof(s));
	s.rank = rank;
	s.nproc = nproc;
	s.args = args;
	s.on_my_node = on_my_node;
	s.gpu_numa = gpu_numa;
	cuda_ok(cudaMalloc((void **)&s.d_send, args->nbytes), "cudaMalloc(d_send)");
	cuda_ok(cudaMalloc((void **)&s.d_recv, args->nbytes), "cudaMalloc(d_recv)");
	cuda_ok(cudaMemset(s.d_send, 0xAA, args->nbytes), "cudaMemset");
	s.recv_dev  = xcalloc((size_t)nproc, sizeof(char *));
	s.recv_host = xcalloc((size_t)nproc, sizeof(char *));
	s.samples   = xcalloc((size_t)nproc, sizeof(double *));
	s.times     = xcalloc((size_t)nproc, sizeof(double *));
	s.rcpu      = args->cpu_log ? xcalloc((size_t)nproc, sizeof(double *)) : NULL;
	s.scpu      = args->cpu_log ? xcalloc((size_t)nproc, sizeof(double *)) : NULL;
	s.rjitter   = (args->rtt_jitter_log && args->sync_mode == SYNC_RTT)
	                  ? xcalloc((size_t)nproc, sizeof(double *))
	                  : NULL;
	s.sjitter   = (args->rtt_jitter_log && args->sync_mode == SYNC_RTT)
	                  ? xcalloc((size_t)nproc, sizeof(double *))
	                  : NULL;
	s.spos      = xcalloc((size_t)nproc, sizeof(double *));
	s.n_samples = xcalloc((size_t)nproc, sizeof(size_t));
	s.n_scpu    = xcalloc((size_t)nproc, sizeof(size_t));
	s.n_sjitter = xcalloc((size_t)nproc, sizeof(size_t));
	s.n_spos    = xcalloc((size_t)nproc, sizeof(size_t));
	s.v_checked = xcalloc((size_t)nproc, sizeof(long));
	s.v_bad     = xcalloc((size_t)nproc, sizeof(long));
	s.v_early   = xcalloc((size_t)nproc, sizeof(long));
	s.recv      = xcalloc((size_t)nproc, sizeof(MPI_Request));
	s.send      = xcalloc((size_t)nproc, sizeof(MPI_Request));
	s.got       = xcalloc((size_t)nproc, sizeof(int));
	s.send_order = xcalloc((size_t)nproc, sizeof(int));
	s.wait_idx   = xcalloc((size_t)nproc, sizeof(int));
	s.wait_st    = args->verify ? xcalloc((size_t)nproc, sizeof(MPI_Status)) : NULL;
	rng_seed(&s.send_rng, args->seed ^ (unsigned)((unsigned)rank * 2654435761u + 1u));
	int any_sys = 0;
	for (int peer = 0; peer < nproc; ++peer) {
		if (peer == rank) continue;
		cuda_ok(cudaMalloc((void **)&s.recv_dev[peer], args->nbytes), "cudaMalloc(recv_dev)");
		if (is_sys_pair(&s, peer, rank)) {
			cuda_ok(cudaMallocHost((void **)&s.recv_host[peer], args->nbytes), "cudaMallocHost(recv_host)");
			any_sys = 1;
		}
		if (is_sys_pair(&s, rank, peer)) any_sys = 1;
		s.samples[peer] = xmalloc((size_t)args->iters * sizeof(double));
		s.times[peer]   = xmalloc((size_t)args->iters * sizeof(double));
		s.spos[peer]    = xmalloc((size_t)args->iters * sizeof(double));
		if (s.rcpu) s.rcpu[peer] = xmalloc((size_t)args->iters * sizeof(double));
		if (s.scpu) s.scpu[peer] = xmalloc((size_t)args->iters * sizeof(double));
		if (s.rjitter) s.rjitter[peer] = xmalloc((size_t)args->iters * sizeof(double));
		if (s.sjitter) s.sjitter[peer] = xmalloc((size_t)args->iters * sizeof(double));
	}
	if (any_sys)
		cuda_ok(cudaMallocHost((void **)&s.h_send, args->nbytes), "cudaMallocHost(h_send)");
	/* --verify: свой неблокирующий поток для чтения краёв сообщения в момент отметки времени */
	if (args->verify)
		cuda_ok(cudaStreamCreateWithFlags(&s.v_stream, cudaStreamNonBlocking), "verify stream");

	/* Методика (шаги 1–3), как в one_to_one:
	   1) --prespin-sec: нагрузка CPU на всех рангах перед первым раундом;
	   2) --order random: раунды (корни) в случайном порядке, зерно --seed одинаково на всех
	      рангах, поэтому порядок совпадает без обмена; в all_to_all раунд один;
	   3) --probe: тесты ядра и L3 на каждом ранге до и после раунда (.sprobe как отправитель,
	      .rprobe как получатель). */
	if (args->prespin_sec > 0) {
		const double t_spin = MPI_Wtime();
		while (MPI_Wtime() - t_spin < args->prespin_sec) {}
		mpi_ok(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(prespin)");
	}
	gpu_prespin_run(args->gpu_prespin_sec);
	/* Раунд на каждый корень. Каждая пара активна ровно в одном раунде. */
	const int rounds = args->mode == MODE_ALL_TO_ALL ? 1 : nproc;
	int *order = xmalloc((size_t)rounds * sizeof(int));
	for (int r = 0; r < rounds; ++r) order[r] = r;
	if (args->random_order) {
		Rng g;
		rng_seed(&g, args->seed);
		shuffle_ints(order, (size_t)rounds, &g);
	}
	for (int ri = 0; ri < rounds; ++ri) {
		const int root = order[ri];
		ProbeResult before = {0.0, 0.0};
		if (args->probe) before = cpu_probe();
		for (int i = 0; i < args->warmup; ++i) one_iteration(&s, root, 0, NULL, i);
		RttSync rs;
		RttSync *rs_ptr = NULL;
		if (args->sync_mode == SYNC_RTT) {
			rtt_sync_init(&rs, MPI_COMM_WORLD, rtt_window_sec(args));
			rs_ptr = &rs;
		} else {
			mpi_ok(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(iters)");
		}
		for (int i = 0; i < args->iters; ++i) {
			one_iteration(&s, root, 1, rs_ptr, i);
			if (rs_ptr && args->warmup == 0 && i == 0 && args->iters > 1)
				rtt_sync_rebase(rs_ptr, MPI_COMM_WORLD, 1);
		}
		if (rs_ptr && rs.misses > 0)
			DBG_LOG(rank, args, "RTT_MISSES round=%d misses=%ld/%d", ri, rs.misses, args->iters);
		if (args->probe) {
			const ProbeResult after = cpu_probe();
			const double v[4] = {before.core_ns, before.l3_ns, after.core_ns, after.l3_ns};
			for (int peer = 0; peer < nproc; ++peer) {
				if (active(args->mode, root, rank, peer))
					append_raw_series(args, rank_labels[rank], rank_labels[peer], v, 4, ".sprobe", 4);
				if (active(args->mode, root, peer, rank))
					append_raw_series(args, rank_labels[peer], rank_labels[rank], v, 4, ".rprobe", 4);
			}
		}
	}
	if (rank == 0 && args->debug) {
		fprintf(stderr, "[DBG r0] ROUND_ORDER");
		for (int r = 0; r < rounds; ++r) fprintf(stderr, " %d", order[r]);
		fputc('\n', stderr);
	}

	for (int src = 0; src < nproc; ++src) {
		double *ack = row + (size_t)src * ACK_FIELDS;
		for (int i = 0; i < ACK_FIELDS; ++i) ack[i] = 0.0;
		if (src == rank) {
			ack[ACK_VALID] = 1.0;
			continue;
		}
		append_raw_samples(args, rank_labels[src], rank_labels[rank], s.samples[src],
		                   s.n_samples[src], s.times[src]);
		if (s.rcpu)
			append_raw_series(args, rank_labels[src], rank_labels[rank], s.rcpu[src],
			                  s.n_samples[src], ".rcpu", 0);
		if (s.scpu)
			append_raw_series(args, rank_labels[rank], rank_labels[src], s.scpu[src],
			                  s.n_scpu[src], ".scpu", 0);
		if (s.rjitter)
			append_raw_series(args, rank_labels[src], rank_labels[rank], s.rjitter[src],
			                  s.n_samples[src], ".rjitter", 3);
		if (s.sjitter)
			append_raw_series(args, rank_labels[rank], rank_labels[src], s.sjitter[src],
			                  s.n_sjitter[src], ".sjitter", 3);
		if (s.n_spos[src] > 0)
			append_raw_series(args, rank_labels[rank], rank_labels[src], s.spos[src],
			                  s.n_spos[src], ".spos", 0);
		fill_ack(s.samples[src], s.n_samples[src], ack);
		ack[ACK_V_CHECKED] = (double)s.v_checked[src];
		ack[ACK_V_BAD]     = (double)s.v_bad[src];
		ack[ACK_V_EARLY]   = (double)s.v_early[src];
	}

	if (s.v_stream) cudaStreamDestroy(s.v_stream);
	for (int peer = 0; peer < nproc; ++peer) {
		if (s.recv_host[peer]) cudaFreeHost(s.recv_host[peer]);
		if (s.recv_dev[peer]) cudaFree(s.recv_dev[peer]);
		free(s.samples[peer]);
		free(s.times[peer]);
		free(s.spos[peer]);
		if (s.rcpu) free(s.rcpu[peer]);
		if (s.scpu) free(s.scpu[peer]);
		if (s.rjitter) free(s.rjitter[peer]);
		if (s.sjitter) free(s.sjitter[peer]);
	}
	if (s.h_send) cudaFreeHost(s.h_send);
	cudaFree(s.d_send);
	cudaFree(s.d_recv);
	free(s.recv_host); free(s.recv_dev); free(s.samples); free(s.times); free(s.spos);
	free(s.rcpu); free(s.scpu); free(s.rjitter); free(s.sjitter);
	free(s.n_samples); free(s.n_scpu); free(s.n_sjitter); free(s.n_spos);
	free(s.v_checked); free(s.v_bad); free(s.v_early);
	free(s.recv); free(s.send); free(s.got);
	free(s.send_order); free(s.wait_idx); free(s.wait_st);
	free(order);
	DBG_LOG(rank, args, "%s RUN_DONE", mode_to_string(args->mode));
}

void schedule_simultaneous(int rank, int nproc, const Args *args, const int *on_my_node,
                           char **rank_labels, const int *gpu_numa) {
	if (rank == 0)
		out_printf("Order: %s seed=%u prespin_sec=%g probe=%d verify=%d send_order=%s wait=%s\n",
		           args->random_order ? "random" : "seq", args->seed, args->prespin_sec,
		           args->probe ? 1 : 0, args->verify ? 1 : 0,
		           args->random_send_order ? "random" : "seq",
		           args->wait_some ? "some" : "any");
	const double t0 = MPI_Wtime();
	const size_t row_len = (size_t)nproc * ACK_FIELDS;
	double *row = xmalloc(row_len * sizeof(double));
	run_simultaneous(rank, nproc, args, on_my_node, rank_labels, gpu_numa, row);

	/* Сбор после всех замеров: строка ранга dst — его статистики по источникам. */
	double *all = rank == 0 ? xmalloc((size_t)nproc * row_len * sizeof(double)) : NULL;
	mpi_ok(MPI_Gather(row, (int)row_len, MPI_DOUBLE, all, (int)row_len, MPI_DOUBLE, 0,
	                  MPI_COMM_WORLD), "MPI_Gather results");
	free(row);
	if (rank != 0) return;

	for (int src = 0; src < nproc; ++src)
		for (int dst = 0; dst < nproc; ++dst)
			print_pair_line("pair", rank_labels[src], rank_labels[dst],
			                all + ((size_t)dst * nproc + src) * ACK_FIELDS, args->stat_out);
	if (args->verify)
		for (int src = 0; src < nproc; ++src)
			for (int dst = 0; dst < nproc; ++dst) {
				const double *ack = all + ((size_t)dst * nproc + src) * ACK_FIELDS;
				if (src != dst && ack[ACK_V_CHECKED] > 0)
					print_verify_line(rank_labels[src], rank_labels[dst], ack);
			}

	out_printf("TotalTimeSec: %.*f\n", TOTAL_TIME_DIGITS, MPI_Wtime() - t0);
	free(all);
}
