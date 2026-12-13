/*
 * qwen3_engine.c
 *
 * A high-performance minimal runtime for Qwen 3 models (<= 4B), written from
 * scratch in pure C11. Zero external dependencies beyond libc, libm, pthreads,
 * and cJSON.
 *
 * Key CPU optimizations:
 *   - 4-row-pair-interleaved Q4_0 weights (FP16 scales, 64B aligned) for layers
 *     and 4-row-interleaved Q8_0 for tied embeddings / LM head
 *   - ARMv8.2+ NEON DotProd (vdotq_s32) GEMV for decode and ARMv8.6 I8MM
 *     (vmmlaq_s32) 4x8 tiled GEMM for batched prefill (with portable fallbacks)
 *   - Persistent work-stealing pthread pool with hybrid spin/sleep barriers and
 *     heterogeneous-core-aware decode vs prefill thread counts
 *   - Fused QKV projection, fused Up+Gate+SwiGLU, fused O/Down residual adds
 *   - Contiguous FP16 KV cache [num_kv, max_tokens, head_dim] with GQA-grouped
 *     NEON attention (4x KV cache reuse) and precomputed RoPE cos/sin tables
 *   - Zero-copy mmap + parallel BF16->Q4/Q8 safetensors loader
 *   - Single-pass top-k sampler and per-turn TTFT / TPOT / token speed display
 */

#include <stdio.h>
#include <string.h>
#include <ctype.h>
#include <stdint.h>
#include <stdlib.h>
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <float.h>
#include <time.h>
#include <errno.h>
#include <signal.h>
#include <stdatomic.h>

#include <unistd.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <termios.h>
#include <sys/stat.h>

#ifdef __APPLE__
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "cJSON.h"

#define CONFIG_FILENAME "config.json"
#define MODEL_FILENAME "model.safetensors"
#define INDEX_FILENAME "model.safetensors.index.json"
#define TOKENIZER_FILENAME "tokenizer.json"

#define Q_GROUP_SIZE 32
#define PREFILL_CHUNK 64
#define INPUT_BUFFER_SIZE 1048576

#define C(a) ((a) & ~64)

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
typedef __fp16 q_fp16_t;
#define HAVE_NATIVE_FP16 1
#else
typedef float q_fp16_t;
#define HAVE_NATIVE_FP16 0
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#define HAVE_NEON_DOTPROD 1
#else
#define HAVE_NEON_DOTPROD 0
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
#define HAVE_NEON_I8MM 1
#else
#define HAVE_NEON_I8MM 0
#endif

typedef struct thread_pool thread_pool;
typedef struct q4_matrix q4_matrix;
typedef struct q8_matrix q8_matrix;
typedef struct model_layer model_layer;
typedef struct model model;
typedef struct inf_workspace inf_workspace;

int my_errno = 0;

/*
================================================================================
                                 Utility functions
================================================================================
*/

static inline double now_sec(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void* xaligned_alloc(size_t alignment, size_t size)
{
	if (size == 0) {
		size = alignment;
	}
	size_t padded = (size + alignment - 1) & ~(alignment - 1);
	void* ptr = NULL;
	if (posix_memalign(&ptr, alignment, padded) != 0) {
		return NULL;
	}
	return ptr;
}

static void* xaligned_calloc(size_t alignment, size_t size)
{
	void* ptr = xaligned_alloc(alignment, size);
	if (ptr != NULL) {
		memset(ptr, 0, size);
	}
	return ptr;
}

static char* astrocat(const char* str1, const char* str2)
{
	char* newstr = (char*)malloc(strlen(str1) + strlen(str2) + 1);
	if (newstr == NULL) {
		return NULL;
	}
	strcpy(newstr, str1);
	strcat(newstr, str2);
	return newstr;
}

static off_t get_filesize(const char* filename)
{
	struct stat st;
	if (stat(filename, &st) != 0) {
		return -1;
	}
	return st.st_size;
}

static inline uint64_t xorshift64(uint64_t* state)
{
	uint64_t x = *state;
	x ^= x << 13;
	x ^= x >> 7;
	x ^= x << 17;
	*state = x;
	return x;
}

static inline float bf16tof(uint16_t bf)
{
	uint32_t u = ((uint32_t)bf) << 16;
	float f;
	memcpy(&f, &u, sizeof(f));
	return f;
}

static inline float swish(float x)
{
	return x / (1.0f + expf(-x));
}

/*
================================================================================
                       Persistent Work-Stealing Thread Pool
================================================================================
*/

typedef void (*pool_fn_t)(void* ctx, int start, int end, int tid);

typedef struct __attribute__((aligned(64))) {
	atomic_uint gen;
	atomic_int sleeping;
	int wid;
	thread_pool* pool;
	pthread_t thread;
} pool_worker_slot;

struct thread_pool {
	int max_threads;     /* Total threads including main thread */
	int decode_threads;  /* Optimal active thread count for memory-bound GEMV */
	int prefill_threads; /* Optimal active thread count for compute-bound GEMM */

	pool_worker_slot* workers; /* max_threads - 1 worker slots */

	pthread_mutex_t sleep_mtx;
	pthread_cond_t sleep_cv;
	atomic_int stop;

	/* Current dispatched job */
	pool_fn_t fn;
	void* ctx;
	int total_items;
	int chunk_size;
	atomic_int next_item;
	atomic_int done_count;
};

static void detect_cpu_topology(int* out_ncpu, int* out_pcores)
{
	int ncpu = 1;
	int pcores = 0;

#ifdef __APPLE__
	size_t sz = sizeof(ncpu);
	if (sysctlbyname("hw.ncpu", &ncpu, &sz, NULL, 0) != 0 || ncpu < 1) {
		ncpu = 1;
	}
	sz = sizeof(pcores);
	if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, NULL, 0) != 0 || pcores < 1) {
		pcores = ncpu;
	}
#else
	long n = sysconf(_SC_NPROCESSORS_ONLN);
	ncpu = (n > 0) ? (int)n : 1;
	pcores = ncpu;
#endif

	*out_ncpu = ncpu;
	*out_pcores = pcores;
}

static void* pool_worker_main(void* arg)
{
	pool_worker_slot* slot = (pool_worker_slot*)arg;
	thread_pool* pl = slot->pool;
	const int tid = slot->wid + 1;

#ifdef __APPLE__
	pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif

	unsigned int my_gen = 0;
	while (1) {
		unsigned int g;
		int spins = 0;
		while ((g = atomic_load_explicit(&slot->gen, memory_order_acquire)) == my_gen) {
			if (atomic_load_explicit(&pl->stop, memory_order_acquire)) {
				return NULL;
			}
			if (atomic_load_explicit(&slot->sleeping, memory_order_acquire)) {
				pthread_mutex_lock(&pl->sleep_mtx);
				while (atomic_load_explicit(&slot->gen, memory_order_acquire)
					       == my_gen
				       && atomic_load_explicit(&slot->sleeping,
							       memory_order_acquire)
				       && !atomic_load_explicit(&pl->stop, memory_order_acquire)) {
					pthread_cond_wait(&pl->sleep_cv, &pl->sleep_mtx);
				}
				pthread_mutex_unlock(&pl->sleep_mtx);
			} else {
				if (++spins < 4096) {
#if defined(__aarch64__)
					__builtin_arm_yield();
#endif
				} else {
					sched_yield();
					spins = 0;
				}
			}
		}

		my_gen = g;
		const int total = pl->total_items;
		const int chunk = pl->chunk_size;
		pool_fn_t fn = pl->fn;
		void* ctx = pl->ctx;

		while (1) {
			int s = atomic_fetch_add_explicit(&pl->next_item, chunk,
							  memory_order_relaxed);
			if (s >= total) {
				break;
			}
			int e = s + chunk;
			if (e > total) {
				e = total;
			}
			fn(ctx, s, e, tid);
		}

		atomic_fetch_add_explicit(&pl->done_count, 1, memory_order_release);
	}
}

static thread_pool* pool_create(int user_threads)
{
	int ncpu = 1, pcores = 1;
	detect_cpu_topology(&ncpu, &pcores);

	thread_pool* pl = (thread_pool*)xaligned_calloc(64, sizeof(thread_pool));
	if (pl == NULL) {
		return NULL;
	}

	if (user_threads > 0) {
		pl->max_threads = user_threads;
		pl->decode_threads = user_threads;
		pl->prefill_threads = user_threads;
	} else {
#ifdef __APPLE__
		/* On Apple Silicon (e.g., M4 4P+6E):
		 *   P+2 threads (6 on M4) saturates unified memory bandwidth (~95 GB/s)
		 *   and maximizes both GEMV decode and GEMM prefill without oversubscribing
		 *   E-cores or causing spin-barrier preemption tails. */
		if (pcores < ncpu) {
			int opt = pcores + 2;
			if (opt > ncpu) {
				opt = ncpu;
			}
			pl->max_threads = opt;
			pl->decode_threads = opt;
			pl->prefill_threads = opt;
		} else {
			pl->max_threads = ncpu;
			pl->decode_threads = ncpu;
			pl->prefill_threads = ncpu;
		}
#else
		pl->max_threads = ncpu;
		pl->decode_threads = ncpu;
		pl->prefill_threads = ncpu;
#endif
	}

	if (pl->max_threads < 1) {
		pl->max_threads = 1;
	}
	if (pl->max_threads > 64) {
		pl->max_threads = 64;
	}
	if (pl->decode_threads > pl->max_threads) {
		pl->decode_threads = pl->max_threads;
	}
	if (pl->prefill_threads > pl->max_threads) {
		pl->prefill_threads = pl->max_threads;
	}

	pthread_mutex_init(&pl->sleep_mtx, NULL);
	pthread_cond_init(&pl->sleep_cv, NULL);
	atomic_store(&pl->stop, 0);

	int nworkers = pl->max_threads - 1;
	if (nworkers > 0) {
		pl->workers =
			(pool_worker_slot*)xaligned_calloc(64, sizeof(pool_worker_slot) * nworkers);
		if (pl->workers == NULL) {
			free(pl);
			return NULL;
		}
		for (int i = 0; i < nworkers; i++) {
			atomic_store(&pl->workers[i].gen, 0);
			atomic_store(&pl->workers[i].sleeping, 1);
			pl->workers[i].wid = i;
			pl->workers[i].pool = pl;
			if (pthread_create(&pl->workers[i].thread, NULL, pool_worker_main,
					   &pl->workers[i])
			    != 0) {
				pl->max_threads = i + 1;
				if (pl->decode_threads > pl->max_threads) {
					pl->decode_threads = pl->max_threads;
				}
				if (pl->prefill_threads > pl->max_threads) {
					pl->prefill_threads = pl->max_threads;
				}
				break;
			}
		}
	}

#ifdef __APPLE__
	pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif

	return pl;
}

static void pool_set_active_spin(thread_pool* pl, int n_threads)
{
	int nworkers = pl->max_threads - 1;
	if (nworkers <= 0) {
		return;
	}
	int active_w = n_threads - 1;
	if (active_w < 0) {
		active_w = 0;
	}
	if (active_w > nworkers) {
		active_w = nworkers;
	}
	pthread_mutex_lock(&pl->sleep_mtx);
	for (int i = 0; i < nworkers; i++) {
		atomic_store_explicit(&pl->workers[i].sleeping, (i < active_w) ? 0 : 1,
				      memory_order_release);
	}
	pthread_cond_broadcast(&pl->sleep_cv);
	pthread_mutex_unlock(&pl->sleep_mtx);
}

static void pool_sleep_all(thread_pool* pl)
{
	pool_set_active_spin(pl, 1);
}

static void pool_dispatch(thread_pool* pl, pool_fn_t fn, void* ctx, int total_items, int chunk_size,
			  int n_threads)
{
	if (total_items <= 0) {
		return;
	}
	if (chunk_size < 1) {
		chunk_size = 1;
	}
	if (n_threads > pl->max_threads) {
		n_threads = pl->max_threads;
	}
	if (n_threads < 1) {
		n_threads = 1;
	}

	int max_useful = (total_items + chunk_size - 1) / chunk_size;
	if (n_threads > max_useful) {
		n_threads = max_useful;
	}

	if (n_threads <= 1) {
		fn(ctx, 0, total_items, 0);
		return;
	}

	const int aw = n_threads - 1;
	pl->fn = fn;
	pl->ctx = ctx;
	pl->total_items = total_items;
	pl->chunk_size = chunk_size;
	atomic_store_explicit(&pl->next_item, 0, memory_order_relaxed);
	atomic_store_explicit(&pl->done_count, 0, memory_order_relaxed);

	int any_sleeping = 0;
	for (int i = 0; i < aw; i++) {
		if (atomic_load_explicit(&pl->workers[i].sleeping, memory_order_relaxed)) {
			any_sleeping = 1;
		}
		atomic_fetch_add_explicit(&pl->workers[i].gen, 1, memory_order_release);
	}
	if (any_sleeping) {
		pthread_mutex_lock(&pl->sleep_mtx);
		pthread_cond_broadcast(&pl->sleep_cv);
		pthread_mutex_unlock(&pl->sleep_mtx);
	}

	/* Main thread participates as tid = 0 */
	while (1) {
		int s = atomic_fetch_add_explicit(&pl->next_item, chunk_size, memory_order_relaxed);
		if (s >= total_items) {
			break;
		}
		int e = s + chunk_size;
		if (e > total_items) {
			e = total_items;
		}
		fn(ctx, s, e, 0);
	}

	int spins = 0;
	while (atomic_load_explicit(&pl->done_count, memory_order_acquire) < aw) {
		if (++spins < 4096) {
#if defined(__aarch64__)
			__builtin_arm_yield();
#endif
		} else {
			sched_yield();
			spins = 0;
		}
	}
}

static void pool_destroy(thread_pool* pl)
{
	if (pl == NULL) {
		return;
	}
	int nworkers = pl->max_threads - 1;
	pthread_mutex_lock(&pl->sleep_mtx);
	atomic_store_explicit(&pl->stop, 1, memory_order_release);
	pthread_cond_broadcast(&pl->sleep_cv);
	pthread_mutex_unlock(&pl->sleep_mtx);

	for (int i = 0; i < nworkers; i++) {
		pthread_join(pl->workers[i].thread, NULL);
	}
	free(pl->workers);
	pthread_cond_destroy(&pl->sleep_cv);
	pthread_mutex_destroy(&pl->sleep_mtx);
	free(pl);
}

/*
================================================================================
                       Quantized Matrix Layouts & Kernels
================================================================================
*/

/*
 * 4-row-pair-interleaved Q4_0 matrix:
 *   Group size = 32, rows padded to multiple of 4, cols padded to multiple of 32.
 *   For each quad q = row/4 and block b = col/32:
 *     ds[(q * nb + b) * 4 + 0..3] = 4 FP16 scales for rows 4q..4q+3
 *     qs[(q * nb + b) * 64 + ...] = 64 bytes (1 cache line), packed for zero-shuffle
 *       SDOT GEMV and I8MM GEMM:
 *         [0..7]   lo: r0[0..7],   hi: r0[16..23]
 *         [8..15]  lo: r1[0..7],   hi: r1[16..23]
 *         [16..23] lo: r0[8..15],  hi: r0[24..31]
 *         [24..31] lo: r1[8..15],  hi: r1[24..31]
 *         [32..39] lo: r2[0..7],   hi: r2[16..23]
 *         [40..47] lo: r3[0..7],   hi: r3[16..23]
 *         [48..55] lo: r2[8..15],  hi: r2[24..31]
 *         [56..63] lo: r3[8..15],  hi: r3[24..31]
 *   Each nibble u in [0, 15] represents signed (u - 8) in [-8, +7].
 */
struct q4_matrix {
	int rows;
	int cols;
	int n_quads;
	int nb;
	uint8_t* qs;
	q_fp16_t* ds;
};

/*
 * 4-row-interleaved Q8_0 matrix (for tied embeddings / LM head):
 *   For each quad q = row/4 and block b = col/32:
 *     ds[(q * nb + b) * 4 + 0..3] = 4 FP16 scales
 *     qs[(q * nb + b) * 128 + k*32 + 0..31] = 32 int8 weights for row 4q+k
 */
struct q8_matrix {
	int rows;
	int cols;
	int n_quads;
	int nb;
	int8_t* qs;
	q_fp16_t* ds;
};

/* Quantized activation block for single-token decode (M=1) */
typedef struct __attribute__((aligned(16))) {
	float d;
	int8_t qs[32];
} block_q8_0;

/* Pre-duplicated Q8_0 block for zero-shuffle Q4_0 SDOT GEMV:
 * qs[0..15]=[0..7,0..7], qs[16..31]=[8..15,8..15],
 * qs[32..47]=[16..23,16..23], qs[48..63]=[24..31,24..31] */
typedef struct __attribute__((aligned(16))) {
	float d;
	int8_t qs[64];
} block_q8_dup;

/* Quantized activation pair block for batched prefill I8MM GEMM (2 tokens packed) */
typedef struct __attribute__((aligned(16))) {
	float d0;
	float d1;
	int8_t qs[64]; /* [0..15]=[t0[0..7],t1[0..7]], [16..31]=[t0[8..15],t1[8..15]], ... */
} block_q8_pair;

static void destroy_q4_matrix(q4_matrix* m)
{
	if (m == NULL) {
		return;
	}
	free(m->qs);
	free(m->ds);
	free(m);
}

static void destroy_q8_matrix(q8_matrix* m)
{
	if (m == NULL) {
		return;
	}
	free(m->qs);
	free(m->ds);
	free(m);
}

/* Parallel BF16 -> Q4_0 quantizer (supports row-chunked streaming into quad range) */
typedef struct {
	const uint16_t* bf16;
	q4_matrix* dst;
	int base_row;
	int chunk_rows;
} q4_quant_ctx;

static void quantize_q4_bf16_worker(void* arg, int lq0, int lq1, int tid)
{
	(void)tid;
	q4_quant_ctx* c = (q4_quant_ctx*)arg;
	const uint16_t* bf16 = c->bf16;
	q4_matrix* m = c->dst;
	const int base_row = c->base_row;
	const int chunk_rows = c->chunk_rows;
	const int cols = m->cols;
	const int nb = m->nb;
	const int base_q = base_row / 4;

	for (int lq = lq0; lq < lq1; lq++) {
		const int q = base_q + lq;
		uint8_t* qptr = m->qs + (size_t)q * nb * 64;
		q_fp16_t* dptr = m->ds + (size_t)q * nb * 4;

		for (int b = 0; b < nb; b++) {
			const int col0 = b * 32;
			const int col_lim = (col0 + 32 <= cols) ? 32 : (cols - col0);
			uint8_t u[4][32];

			for (int k = 0; k < 4; k++) {
				const int lr = lq * 4 + k;
				if (lr >= chunk_rows) {
					dptr[k] = (q_fp16_t)0.0f;
					memset(u[k], 8, 32);
					continue;
				}
				const uint16_t* src = bf16 + (size_t)lr * cols + col0;
				float vals[32];
				float amax = 0.0f;
				float maxv = 0.0f;

				for (int i = 0; i < col_lim; i++) {
					float v = bf16tof(src[i]);
					vals[i] = v;
					float av = fabsf(v);
					if (av > amax) {
						amax = av;
						maxv = v;
					}
				}
				for (int i = col_lim; i < 32; i++) {
					vals[i] = 0.0f;
				}

				const float d = maxv / -8.0f;
				const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
				dptr[k] = (q_fp16_t)d;

				for (int i = 0; i < 32; i++) {
					int xi = (int)(vals[i] * id + 8.5f);
					if (xi < 0) {
						xi = 0;
					} else if (xi > 15) {
						xi = 15;
					}
					u[k][i] = (uint8_t)xi;
				}
			}

			for (int i = 0; i < 8; i++) {
				qptr[0 + i] = (uint8_t)(u[0][i] | (u[0][i + 16] << 4));
				qptr[8 + i] = (uint8_t)(u[1][i] | (u[1][i + 16] << 4));
				qptr[16 + i] = (uint8_t)(u[0][i + 8] | (u[0][i + 24] << 4));
				qptr[24 + i] = (uint8_t)(u[1][i + 8] | (u[1][i + 24] << 4));
				qptr[32 + i] = (uint8_t)(u[2][i] | (u[2][i + 16] << 4));
				qptr[40 + i] = (uint8_t)(u[3][i] | (u[3][i + 16] << 4));
				qptr[48 + i] = (uint8_t)(u[2][i + 8] | (u[2][i + 24] << 4));
				qptr[56 + i] = (uint8_t)(u[3][i + 8] | (u[3][i + 24] << 4));
			}

			qptr += 64;
			dptr += 4;
		}
	}
}

static q4_matrix* alloc_q4_matrix(int rows, int cols)
{
	q4_matrix* m = (q4_matrix*)calloc(1, sizeof(q4_matrix));
	if (m == NULL) {
		return NULL;
	}
	m->rows = rows;
	m->cols = cols;
	m->n_quads = (rows + 3) / 4;
	m->nb = (cols + 31) / 32;

	m->qs = (uint8_t*)xaligned_alloc(64, (size_t)m->n_quads * m->nb * 64);
	m->ds = (q_fp16_t*)xaligned_alloc(64, (size_t)m->n_quads * m->nb * 4 * sizeof(q_fp16_t));
	if (m->qs == NULL || m->ds == NULL) {
		destroy_q4_matrix(m);
		return NULL;
	}
	return m;
}

/* Parallel BF16 -> Q8_0 quantizer (supports row-chunked streaming into quad range) */
typedef struct {
	const uint16_t* bf16;
	q8_matrix* dst;
	int base_row;
	int chunk_rows;
} q8_quant_ctx;

static void quantize_q8_bf16_worker(void* arg, int lq0, int lq1, int tid)
{
	(void)tid;
	q8_quant_ctx* c = (q8_quant_ctx*)arg;
	const uint16_t* bf16 = c->bf16;
	q8_matrix* m = c->dst;
	const int base_row = c->base_row;
	const int chunk_rows = c->chunk_rows;
	const int cols = m->cols;
	const int nb = m->nb;
	const int base_q = base_row / 4;

	for (int lq = lq0; lq < lq1; lq++) {
		const int q = base_q + lq;
		int8_t* qptr = m->qs + (size_t)q * nb * 128;
		q_fp16_t* dptr = m->ds + (size_t)q * nb * 4;

		for (int b = 0; b < nb; b++) {
			const int col0 = b * 32;
			const int col_lim = (col0 + 32 <= cols) ? 32 : (cols - col0);

			for (int k = 0; k < 4; k++) {
				const int lr = lq * 4 + k;
				int8_t* dst_row = qptr + k * 32;
				if (lr >= chunk_rows) {
					dptr[k] = (q_fp16_t)0.0f;
					memset(dst_row, 0, 32);
					continue;
				}
				const uint16_t* src = bf16 + (size_t)lr * cols + col0;
				float vals[32];
				float amax = 0.0f;
				for (int i = 0; i < col_lim; i++) {
					float v = bf16tof(src[i]);
					vals[i] = v;
					float av = fabsf(v);
					if (av > amax) {
						amax = av;
					}
				}
				for (int i = col_lim; i < 32; i++) {
					vals[i] = 0.0f;
				}
				const float d = amax / 127.0f;
				const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
				dptr[k] = (q_fp16_t)d;
				for (int i = 0; i < 32; i++) {
					int xi = (int)lrintf(vals[i] * id);
					if (xi > 127) {
						xi = 127;
					} else if (xi < -127) {
						xi = -127;
					}
					dst_row[i] = (int8_t)xi;
				}
			}

			qptr += 128;
			dptr += 4;
		}
	}
}

static q8_matrix* alloc_q8_matrix(int rows, int cols)
{
	q8_matrix* m = (q8_matrix*)calloc(1, sizeof(q8_matrix));
	if (m == NULL) {
		return NULL;
	}
	m->rows = rows;
	m->cols = cols;
	m->n_quads = (rows + 3) / 4;
	m->nb = (cols + 31) / 32;

	m->qs = (int8_t*)xaligned_alloc(64, (size_t)m->n_quads * m->nb * 128);
	m->ds = (q_fp16_t*)xaligned_alloc(64, (size_t)m->n_quads * m->nb * 4 * sizeof(q_fp16_t));
	if (m->qs == NULL || m->ds == NULL) {
		destroy_q8_matrix(m);
		return NULL;
	}
	return m;
}

static void q8_embedding_lookup(const q8_matrix* emb, int token, float* out)
{
	const int q = token >> 2;
	const int lane = token & 3;
	const int nb = emb->nb;
	const int cols = emb->cols;
	const int8_t* qbase = emb->qs + (size_t)q * nb * 128 + lane * 32;
	const q_fp16_t* dbase = emb->ds + (size_t)q * nb * 4 + lane;

	for (int b = 0; b < nb; b++) {
		const float d = (float)dbase[b * 4];
		const int8_t* src = qbase + (size_t)b * 128;
		const int col0 = b * 32;
		const int lim = (col0 + 32 <= cols) ? 32 : (cols - col0);
		for (int i = 0; i < lim; i++) {
			out[col0 + i] = (float)src[i] * d;
		}
	}
}

/* Online FP32 -> pre-duplicated Q8_0 activation quantizer for zero-shuffle Q4_0 SDOT */
static inline void quantize_32_f32_to_q8_dup(const float* __restrict__ p,
					     block_q8_dup* __restrict__ dst)
{
#if defined(__aarch64__)
	float32x4_t v0 = vld1q_f32(p + 0);
	float32x4_t v1 = vld1q_f32(p + 4);
	float32x4_t v2 = vld1q_f32(p + 8);
	float32x4_t v3 = vld1q_f32(p + 12);
	float32x4_t v4 = vld1q_f32(p + 16);
	float32x4_t v5 = vld1q_f32(p + 20);
	float32x4_t v6 = vld1q_f32(p + 24);
	float32x4_t v7 = vld1q_f32(p + 28);

	float32x4_t m0 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
	float32x4_t m1 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
	float32x4_t m2 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
	float32x4_t m3 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
	float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));

	const float d = amax / 127.0f;
	const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
	dst->d = d;

	int8x8_t q0 = vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v0, id))),
					      vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v1, id)))));
	int8x8_t q1 = vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v2, id))),
					      vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v3, id)))));
	int8x8_t q2 = vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v4, id))),
					      vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v5, id)))));
	int8x8_t q3 = vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v6, id))),
					      vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v7, id)))));

	vst1q_s8(dst->qs + 0, vcombine_s8(q0, q0));
	vst1q_s8(dst->qs + 16, vcombine_s8(q1, q1));
	vst1q_s8(dst->qs + 32, vcombine_s8(q2, q2));
	vst1q_s8(dst->qs + 48, vcombine_s8(q3, q3));
#else
	float amax = 0.0f;
	for (int i = 0; i < 32; i++) {
		float av = fabsf(p[i]);
		if (av > amax) {
			amax = av;
		}
	}
	const float d = amax / 127.0f;
	const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
	dst->d = d;
	int8_t q[32];
	for (int i = 0; i < 32; i++) {
		int xi = (int)lrintf(p[i] * id);
		if (xi > 127) {
			xi = 127;
		} else if (xi < -127) {
			xi = -127;
		}
		q[i] = (int8_t)xi;
	}
	for (int c = 0; c < 4; c++) {
		memcpy(dst->qs + c * 16, q + c * 8, 8);
		memcpy(dst->qs + c * 16 + 8, q + c * 8, 8);
	}
#endif
}

static void quantize_f32_to_q8_dup(const float* __restrict__ src, block_q8_dup* __restrict__ dst,
				   int cols)
{
	const int nb = (cols + 31) / 32;
	for (int b = 0; b < nb; b++) {
		const int col0 = b * 32;
		if (col0 + 32 <= cols) {
			quantize_32_f32_to_q8_dup(src + col0, &dst[b]);
		} else {
			float tmp[32] = {0};
			memcpy(tmp, src + col0, sizeof(float) * (size_t)(cols - col0));
			quantize_32_f32_to_q8_dup(tmp, &dst[b]);
		}
	}
}

/* Online FP32 -> Q8_0 activation quantizer (NEON accelerated) */
static void quantize_f32_to_q8_0(const float* __restrict__ src, block_q8_0* __restrict__ dst,
				 int cols)
{
	const int nb = (cols + 31) / 32;
	for (int b = 0; b < nb; b++) {
		const int col0 = b * 32;
#if defined(__aarch64__)
		if (col0 + 32 <= cols) {
			const float* p = src + col0;
			float32x4_t v0 = vld1q_f32(p + 0);
			float32x4_t v1 = vld1q_f32(p + 4);
			float32x4_t v2 = vld1q_f32(p + 8);
			float32x4_t v3 = vld1q_f32(p + 12);
			float32x4_t v4 = vld1q_f32(p + 16);
			float32x4_t v5 = vld1q_f32(p + 20);
			float32x4_t v6 = vld1q_f32(p + 24);
			float32x4_t v7 = vld1q_f32(p + 28);

			float32x4_t m0 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
			float32x4_t m1 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
			float32x4_t m2 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
			float32x4_t m3 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
			float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));

			const float d = amax / 127.0f;
			const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
			dst[b].d = d;

			int16x8_t q01 =
				vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v0, id))),
					     vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v1, id))));
			int16x8_t q23 =
				vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v2, id))),
					     vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v3, id))));
			int16x8_t q45 =
				vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v4, id))),
					     vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v5, id))));
			int16x8_t q67 =
				vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v6, id))),
					     vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v7, id))));

			vst1q_s8(dst[b].qs + 0, vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23)));
			vst1q_s8(dst[b].qs + 16, vcombine_s8(vqmovn_s16(q45), vqmovn_s16(q67)));
			continue;
		}
#endif
		const int lim = (col0 + 32 <= cols) ? 32 : (cols - col0);
		float amax = 0.0f;
		for (int i = 0; i < lim; i++) {
			float av = fabsf(src[col0 + i]);
			if (av > amax) {
				amax = av;
			}
		}
		const float d = amax / 127.0f;
		const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
		dst[b].d = d;
		for (int i = 0; i < lim; i++) {
			int xi = (int)lrintf(src[col0 + i] * id);
			if (xi > 127) {
				xi = 127;
			} else if (xi < -127) {
				xi = -127;
			}
			dst[b].qs[i] = (int8_t)xi;
		}
		for (int i = lim; i < 32; i++) {
			dst[b].qs[i] = 0;
		}
	}
}

/* Pack one token pair (2*tp, 2*tp+1) into I8MM-ready block_q8_pair row */
static void quantize_pair_to_q8_pair(const float* __restrict__ src, block_q8_pair* __restrict__ dst,
				     int B, int cols, int tp)
{
	const int nb = (cols + 31) / 32;
	const int t0 = tp * 2;
	const int t1 = t0 + 1;
	block_q8_0 tmp0[512];
	block_q8_0 tmp1[512];
	block_q8_0* q0 = (nb <= 512) ? tmp0 : (block_q8_0*)malloc(sizeof(block_q8_0) * nb);
	block_q8_0* q1 = (nb <= 512) ? tmp1 : (block_q8_0*)malloc(sizeof(block_q8_0) * nb);

	quantize_f32_to_q8_0(src + (size_t)t0 * cols, q0, cols);
	if (t1 < B) {
		quantize_f32_to_q8_0(src + (size_t)t1 * cols, q1, cols);
	}
	block_q8_pair* out = dst + (size_t)tp * nb;
	for (int b = 0; b < nb; b++) {
		out[b].d0 = q0[b].d;
		memcpy(out[b].qs + 0, q0[b].qs + 0, 8);
		memcpy(out[b].qs + 16, q0[b].qs + 8, 8);
		memcpy(out[b].qs + 32, q0[b].qs + 16, 8);
		memcpy(out[b].qs + 48, q0[b].qs + 24, 8);
		if (t1 < B) {
			out[b].d1 = q1[b].d;
			memcpy(out[b].qs + 8, q1[b].qs + 0, 8);
			memcpy(out[b].qs + 24, q1[b].qs + 8, 8);
			memcpy(out[b].qs + 40, q1[b].qs + 16, 8);
			memcpy(out[b].qs + 56, q1[b].qs + 24, 8);
		} else {
			out[b].d1 = 0.0f;
			memset(out[b].qs + 8, 0, 8);
			memset(out[b].qs + 24, 0, 8);
			memset(out[b].qs + 40, 0, 8);
			memset(out[b].qs + 56, 0, 8);
		}
	}

	if (nb > 512) {
		free(q0);
		free(q1);
	}
}

typedef struct {
	const float* src;
	float* norm_dst; /* Optional: if non-NULL, apply RMSNorm before quantizing */
	const float* norm_w;
	float eps;
	block_q8_pair* dst;
	int B;
	int cols;
} batch_quant_ctx;

static void rmsnorm_f32(float* __restrict__ dst, const float* __restrict__ src,
			const float* __restrict__ w, int n, float eps);

static void batch_quant_worker(void* arg, int s, int e, int tid)
{
	(void)tid;
	batch_quant_ctx* c = (batch_quant_ctx*)arg;
	for (int tp = s; tp < e; tp++) {
		if (c->norm_dst != NULL) {
			const int t0 = tp * 2;
			const int t1 = t0 + 1;
			rmsnorm_f32(c->norm_dst + (size_t)t0 * c->cols,
				    c->src + (size_t)t0 * c->cols, c->norm_w, c->cols, c->eps);
			if (t1 < c->B) {
				rmsnorm_f32(c->norm_dst + (size_t)t1 * c->cols,
					    c->src + (size_t)t1 * c->cols, c->norm_w, c->cols,
					    c->eps);
			}
			quantize_pair_to_q8_pair(c->norm_dst, c->dst, c->B, c->cols, tp);
		} else {
			quantize_pair_to_q8_pair(c->src, c->dst, c->B, c->cols, tp);
		}
	}
}

static void quantize_f32_batch_parallel(thread_pool* pl, const float* src, float* norm_dst,
					const float* norm_w, float eps, block_q8_pair* dst, int B,
					int cols, int nt)
{
	const int npairs = (B + 1) / 2;
	batch_quant_ctx ctx = {src, norm_dst, norm_w, eps, dst, B, cols};
	pool_dispatch(pl, batch_quant_worker, &ctx, npairs, 1, nt);
}

/* Compute dot product of 4 rows (1 quad) of q4_matrix with pre-duplicated block_q8_dup x (2x unrolled) */
static inline void q4_quad_dot_q8(const uint8_t* __restrict__ p, const q_fp16_t* __restrict__ dp,
				  const block_q8_dup* __restrict__ x, int nb, float out4[4])
{
#if HAVE_NEON_DOTPROD
	const uint8x16_t m4b = vdupq_n_u8(0x0F);
	const int8x16_t s8 = vdupq_n_s8(8);
	float32x4_t acc0 = vdupq_n_f32(0.0f);
	float32x4_t acc1 = vdupq_n_f32(0.0f);

	int b = 0;
	for (; b + 1 < nb; b += 2) {
		int8x16_t x0 = vld1q_s8(x[b].qs + 0);
		int8x16_t x1 = vld1q_s8(x[b].qs + 16);
		int8x16_t x2 = vld1q_s8(x[b].qs + 32);
		int8x16_t x3 = vld1q_s8(x[b].qs + 48);

		uint8x16_t v0 = vld1q_u8(p + 0);
		uint8x16_t v1 = vld1q_u8(p + 16);
		uint8x16_t v2 = vld1q_u8(p + 32);
		uint8x16_t v3 = vld1q_u8(p + 48);

		int32x4_t p01 = vdupq_n_s32(0);
		p01 = vdotq_s32(p01, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v0, m4b)), s8), x0);
		p01 = vdotq_s32(p01, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v0, 4)), s8), x2);
		p01 = vdotq_s32(p01, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v1, m4b)), s8), x1);
		p01 = vdotq_s32(p01, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v1, 4)), s8), x3);

		int32x4_t p23 = vdupq_n_s32(0);
		p23 = vdotq_s32(p23, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v2, m4b)), s8), x0);
		p23 = vdotq_s32(p23, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v2, 4)), s8), x2);
		p23 = vdotq_s32(p23, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v3, m4b)), s8), x1);
		p23 = vdotq_s32(p23, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v3, 4)), s8), x3);

		int32x4_t sums0 = vpaddq_s32(p01, p23);
#if HAVE_NATIVE_FP16
		float32x4_t wd0 = vcvt_f32_f16(vld1_f16(dp));
#else
		float32x4_t wd0 = vld1q_f32(dp);
#endif
		acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(sums0), vmulq_n_f32(wd0, x[b].d));

		/* Block b + 1 */
		int8x16_t y0 = vld1q_s8(x[b + 1].qs + 0);
		int8x16_t y1 = vld1q_s8(x[b + 1].qs + 16);
		int8x16_t y2 = vld1q_s8(x[b + 1].qs + 32);
		int8x16_t y3 = vld1q_s8(x[b + 1].qs + 48);

		uint8x16_t u0 = vld1q_u8(p + 64);
		uint8x16_t u1 = vld1q_u8(p + 80);
		uint8x16_t u2 = vld1q_u8(p + 96);
		uint8x16_t u3 = vld1q_u8(p + 112);

		int32x4_t q01 = vdupq_n_s32(0);
		q01 = vdotq_s32(q01, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(u0, m4b)), s8), y0);
		q01 = vdotq_s32(q01, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(u0, 4)), s8), y2);
		q01 = vdotq_s32(q01, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(u1, m4b)), s8), y1);
		q01 = vdotq_s32(q01, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(u1, 4)), s8), y3);

		int32x4_t q23 = vdupq_n_s32(0);
		q23 = vdotq_s32(q23, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(u2, m4b)), s8), y0);
		q23 = vdotq_s32(q23, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(u2, 4)), s8), y2);
		q23 = vdotq_s32(q23, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(u3, m4b)), s8), y1);
		q23 = vdotq_s32(q23, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(u3, 4)), s8), y3);

		int32x4_t sums1 = vpaddq_s32(q01, q23);
#if HAVE_NATIVE_FP16
		float32x4_t wd1 = vcvt_f32_f16(vld1_f16(dp + 4));
#else
		float32x4_t wd1 = vld1q_f32(dp + 4);
#endif
		acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(sums1), vmulq_n_f32(wd1, x[b + 1].d));

		p += 128;
		dp += 8;
	}
	for (; b < nb; b++) {
		int8x16_t x0 = vld1q_s8(x[b].qs + 0);
		int8x16_t x1 = vld1q_s8(x[b].qs + 16);
		int8x16_t x2 = vld1q_s8(x[b].qs + 32);
		int8x16_t x3 = vld1q_s8(x[b].qs + 48);

		uint8x16_t v0 = vld1q_u8(p + 0);
		uint8x16_t v1 = vld1q_u8(p + 16);
		uint8x16_t v2 = vld1q_u8(p + 32);
		uint8x16_t v3 = vld1q_u8(p + 48);
		p += 64;

		int32x4_t p01 = vdupq_n_s32(0);
		p01 = vdotq_s32(p01, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v0, m4b)), s8), x0);
		p01 = vdotq_s32(p01, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v0, 4)), s8), x2);
		p01 = vdotq_s32(p01, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v1, m4b)), s8), x1);
		p01 = vdotq_s32(p01, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v1, 4)), s8), x3);

		int32x4_t p23 = vdupq_n_s32(0);
		p23 = vdotq_s32(p23, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v2, m4b)), s8), x0);
		p23 = vdotq_s32(p23, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v2, 4)), s8), x2);
		p23 = vdotq_s32(p23, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v3, m4b)), s8), x1);
		p23 = vdotq_s32(p23, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v3, 4)), s8), x3);

		int32x4_t sums = vpaddq_s32(p01, p23);
#if HAVE_NATIVE_FP16
		float32x4_t wd = vcvt_f32_f16(vld1_f16(dp));
#else
		float32x4_t wd = vld1q_f32(dp);
#endif
		dp += 4;
		acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(sums), vmulq_n_f32(wd, x[b].d));
	}
	vst1q_f32(out4, vaddq_f32(acc0, acc1));
#else
	float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	for (int b = 0; b < nb; b++) {
		const int8_t* x0 = x[b].qs + 0;
		const int8_t* x1 = x[b].qs + 16;
		const int8_t* x2 = x[b].qs + 32;
		const int8_t* x3 = x[b].qs + 48;
		int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
		for (int i = 0; i < 8; i++) {
			uint8_t b0 = p[0 + i], b1 = p[8 + i], b2 = p[16 + i], b3 = p[24 + i];
			uint8_t b4 = p[32 + i], b5 = p[40 + i], b6 = p[48 + i], b7 = p[56 + i];
			s0 += ((int)(b0 & 0xF) - 8) * x0[i] + ((int)(b0 >> 4) - 8) * x2[i]
			      + ((int)(b2 & 0xF) - 8) * x1[i] + ((int)(b2 >> 4) - 8) * x3[i];
			s1 += ((int)(b1 & 0xF) - 8) * x0[i] + ((int)(b1 >> 4) - 8) * x2[i]
			      + ((int)(b3 & 0xF) - 8) * x1[i] + ((int)(b3 >> 4) - 8) * x3[i];
			s2 += ((int)(b4 & 0xF) - 8) * x0[i] + ((int)(b4 >> 4) - 8) * x2[i]
			      + ((int)(b6 & 0xF) - 8) * x1[i] + ((int)(b6 >> 4) - 8) * x3[i];
			s3 += ((int)(b5 & 0xF) - 8) * x0[i] + ((int)(b5 >> 4) - 8) * x2[i]
			      + ((int)(b7 & 0xF) - 8) * x1[i] + ((int)(b7 >> 4) - 8) * x3[i];
		}
		const float xd = x[b].d;
		acc[0] += (float)s0 * ((float)dp[0] * xd);
		acc[1] += (float)s1 * ((float)dp[1] * xd);
		acc[2] += (float)s2 * ((float)dp[2] * xd);
		acc[3] += (float)s3 * ((float)dp[3] * xd);
		p += 64;
		dp += 4;
	}
	out4[0] = acc[0];
	out4[1] = acc[1];
	out4[2] = acc[2];
	out4[3] = acc[3];
#endif
}

/* Dual-matrix Q4 dot product: computes up_proj AND gate_proj in ONE pass over x! */
static inline void
q4_quad_dot_q8_dual(const uint8_t* __restrict__ pu, const q_fp16_t* __restrict__ du,
		    const uint8_t* __restrict__ pg, const q_fp16_t* __restrict__ dg,
		    const block_q8_dup* __restrict__ x, int nb, float u4[4], float g4[4])
{
#if HAVE_NEON_DOTPROD
	const uint8x16_t m4b = vdupq_n_u8(0x0F);
	const int8x16_t s8 = vdupq_n_s8(8);
	float32x4_t acc_u = vdupq_n_f32(0.0f);
	float32x4_t acc_g = vdupq_n_f32(0.0f);

	for (int b = 0; b < nb; b++) {
		int8x16_t x0 = vld1q_s8(x[b].qs + 0);
		int8x16_t x1 = vld1q_s8(x[b].qs + 16);
		int8x16_t x2 = vld1q_s8(x[b].qs + 32);
		int8x16_t x3 = vld1q_s8(x[b].qs + 48);
		const float xd = x[b].d;

		uint8x16_t u0 = vld1q_u8(pu + 0);
		uint8x16_t u1 = vld1q_u8(pu + 16);
		uint8x16_t u2 = vld1q_u8(pu + 32);
		uint8x16_t u3 = vld1q_u8(pu + 48);
		pu += 64;

		int32x4_t up01 = vdupq_n_s32(0);
		up01 = vdotq_s32(up01, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(u0, m4b)), s8), x0);
		up01 = vdotq_s32(up01, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(u0, 4)), s8), x2);
		up01 = vdotq_s32(up01, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(u1, m4b)), s8), x1);
		up01 = vdotq_s32(up01, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(u1, 4)), s8), x3);

		int32x4_t up23 = vdupq_n_s32(0);
		up23 = vdotq_s32(up23, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(u2, m4b)), s8), x0);
		up23 = vdotq_s32(up23, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(u2, 4)), s8), x2);
		up23 = vdotq_s32(up23, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(u3, m4b)), s8), x1);
		up23 = vdotq_s32(up23, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(u3, 4)), s8), x3);

		uint8x16_t g0 = vld1q_u8(pg + 0);
		uint8x16_t g1 = vld1q_u8(pg + 16);
		uint8x16_t g2 = vld1q_u8(pg + 32);
		uint8x16_t g3 = vld1q_u8(pg + 48);
		pg += 64;

		int32x4_t gp01 = vdupq_n_s32(0);
		gp01 = vdotq_s32(gp01, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(g0, m4b)), s8), x0);
		gp01 = vdotq_s32(gp01, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(g0, 4)), s8), x2);
		gp01 = vdotq_s32(gp01, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(g1, m4b)), s8), x1);
		gp01 = vdotq_s32(gp01, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(g1, 4)), s8), x3);

		int32x4_t gp23 = vdupq_n_s32(0);
		gp23 = vdotq_s32(gp23, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(g2, m4b)), s8), x0);
		gp23 = vdotq_s32(gp23, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(g2, 4)), s8), x2);
		gp23 = vdotq_s32(gp23, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(g3, m4b)), s8), x1);
		gp23 = vdotq_s32(gp23, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(g3, 4)), s8), x3);

#if HAVE_NATIVE_FP16
		float32x4_t wdu = vcvt_f32_f16(vld1_f16(du));
		float32x4_t wdg = vcvt_f32_f16(vld1_f16(dg));
#else
		float32x4_t wdu = vld1q_f32(du);
		float32x4_t wdg = vld1q_f32(dg);
#endif
		du += 4;
		dg += 4;

		acc_u = vfmaq_f32(acc_u, vcvtq_f32_s32(vpaddq_s32(up01, up23)),
				  vmulq_n_f32(wdu, xd));
		acc_g = vfmaq_f32(acc_g, vcvtq_f32_s32(vpaddq_s32(gp01, gp23)),
				  vmulq_n_f32(wdg, xd));
	}
	vst1q_f32(u4, acc_u);
	vst1q_f32(g4, acc_g);
#else
	q4_quad_dot_q8(pu, du, x, nb, u4);
	q4_quad_dot_q8(pg, dg, x, nb, g4);
#endif
}

static inline void store_quad_f32(float* dst, int r, int rows, const float v[4], int accum)
{
	if (r + 4 <= rows) {
		if (accum) {
			dst[r + 0] += v[0];
			dst[r + 1] += v[1];
			dst[r + 2] += v[2];
			dst[r + 3] += v[3];
		} else {
			memcpy(dst + r, v, 4 * sizeof(float));
		}
	} else {
		for (int k = 0; k < rows - r; k++) {
			if (accum) {
				dst[r + k] += v[k];
			} else {
				dst[r + k] = v[k];
			}
		}
	}
}

/* Decode: Fused QKV GEMV (1 thread pool dispatch for Q, K, and V) */
typedef struct {
	const q4_matrix* wq;
	const q4_matrix* wk;
	const q4_matrix* wv;
	const block_q8_dup* x;
	float* out_q;
	float* out_k;
	float* out_v;
} gemv_qkv_ctx;

static void gemv_qkv_worker(void* arg, int s, int e, int tid)
{
	(void)tid;
	gemv_qkv_ctx* c = (gemv_qkv_ctx*)arg;
	const int nq = c->wq->n_quads;
	const int nk = c->wk->n_quads;
	const int nb = c->wq->nb;

	for (int idx = s; idx < e; idx++) {
		float v[4];
		if (idx < nq) {
			const int q = idx;
			q4_quad_dot_q8(c->wq->qs + (size_t)q * nb * 64,
				       c->wq->ds + (size_t)q * nb * 4, c->x, nb, v);
			store_quad_f32(c->out_q, q * 4, c->wq->rows, v, 0);
		} else if (idx < nq + nk) {
			const int q = idx - nq;
			q4_quad_dot_q8(c->wk->qs + (size_t)q * nb * 64,
				       c->wk->ds + (size_t)q * nb * 4, c->x, nb, v);
			store_quad_f32(c->out_k, q * 4, c->wk->rows, v, 0);
		} else {
			const int q = idx - nq - nk;
			q4_quad_dot_q8(c->wv->qs + (size_t)q * nb * 64,
				       c->wv->ds + (size_t)q * nb * 4, c->x, nb, v);
			store_quad_f32(c->out_v, q * 4, c->wv->rows, v, 0);
		}
	}
}

/* Decode: Single Q4 GEMV with optional residual accumulation */
typedef struct {
	const q4_matrix* w;
	const block_q8_dup* x;
	float* out;
	int accum;
} gemv_q4_ctx;

static void gemv_q4_worker(void* arg, int q0, int q1, int tid)
{
	(void)tid;
	gemv_q4_ctx* c = (gemv_q4_ctx*)arg;
	const q4_matrix* w = c->w;
	const int nb = w->nb;
	const int rows = w->rows;
	const int accum = c->accum;

	for (int q = q0; q < q1; q++) {
		float v[4];
		q4_quad_dot_q8(w->qs + (size_t)q * nb * 64, w->ds + (size_t)q * nb * 4, c->x, nb,
			       v);
		store_quad_f32(c->out, q * 4, rows, v, accum);
	}
}

/* Decode: Fused Dual-Read Up + Gate + SwiGLU + Online Q8_dup Quantization (per 32-elem block!) */
typedef struct {
	const q4_matrix* w_up;
	const q4_matrix* w_gate;
	const block_q8_dup* x;
	block_q8_dup* out_q8;
} gemv_swiglu_quant_ctx;

static void gemv_swiglu_quant_worker(void* arg, int b0, int b1, int tid)
{
	(void)tid;
	gemv_swiglu_quant_ctx* c = (gemv_swiglu_quant_ctx*)arg;
	const q4_matrix* wu = c->w_up;
	const q4_matrix* wg = c->w_gate;
	const int nb = wu->nb;
	const int rows = wu->rows;
	const int n_quads = wu->n_quads;

	for (int blk = b0; blk < b1; blk++) {
		float tmp[32];
		const int q_base = blk * 8;
		for (int jq = 0; jq < 8; jq++) {
			const int q = q_base + jq;
			if (q < n_quads) {
				float u[4], g[4];
				q4_quad_dot_q8_dual(wu->qs + (size_t)q * nb * 64,
						    wu->ds + (size_t)q * nb * 4,
						    wg->qs + (size_t)q * nb * 64,
						    wg->ds + (size_t)q * nb * 4, c->x, nb, u, g);
				const int r = q * 4;
				for (int k = 0; k < 4; k++) {
					tmp[jq * 4 + k] =
						(r + k < rows) ? (u[k] * swish(g[k])) : 0.0f;
				}
			} else {
				tmp[jq * 4 + 0] = 0.0f;
				tmp[jq * 4 + 1] = 0.0f;
				tmp[jq * 4 + 2] = 0.0f;
				tmp[jq * 4 + 3] = 0.0f;
			}
		}
		quantize_32_f32_to_q8_dup(tmp, &c->out_q8[blk]);
	}
}

/* Decode: Q8_0 x Q8_0 GEMV for LM Head (2x block unrolled) */
typedef struct {
	const q8_matrix* w;
	const block_q8_0* x;
	float* out;
} gemv_q8_ctx;

static void gemv_q8_worker(void* arg, int q0, int q1, int tid)
{
	(void)tid;
	gemv_q8_ctx* c = (gemv_q8_ctx*)arg;
	const q8_matrix* w = c->w;
	const block_q8_0* x = c->x;
	const int nb = w->nb;
	const int rows = w->rows;

	for (int q = q0; q < q1; q++) {
		const int8_t* p = w->qs + (size_t)q * nb * 128;
		const q_fp16_t* dp = w->ds + (size_t)q * nb * 4;
		float v[4];
#if HAVE_NEON_DOTPROD
		float32x4_t acc0 = vdupq_n_f32(0.0f);
		float32x4_t acc1 = vdupq_n_f32(0.0f);
		int b = 0;
		for (; b + 1 < nb; b += 2) {
			int8x16_t x0 = vld1q_s8(x[b].qs + 0);
			int8x16_t x1 = vld1q_s8(x[b].qs + 16);

			int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(p + 0), x0),
						 vld1q_s8(p + 16), x1);
			int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(p + 32), x0),
						 vld1q_s8(p + 48), x1);
			int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(p + 64), x0),
						 vld1q_s8(p + 80), x1);
			int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(p + 96), x0),
						 vld1q_s8(p + 112), x1);

			int32x4_t sums0 = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
#if HAVE_NATIVE_FP16
			float32x4_t wd0 = vcvt_f32_f16(vld1_f16(dp));
#else
			float32x4_t wd0 = vld1q_f32(dp);
#endif
			acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(sums0), vmulq_n_f32(wd0, x[b].d));

			int8x16_t y0 = vld1q_s8(x[b + 1].qs + 0);
			int8x16_t y1 = vld1q_s8(x[b + 1].qs + 16);

			int32x4_t q0v = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(p + 128), y0),
						  vld1q_s8(p + 144), y1);
			int32x4_t q1v = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(p + 160), y0),
						  vld1q_s8(p + 176), y1);
			int32x4_t q2v = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(p + 192), y0),
						  vld1q_s8(p + 208), y1);
			int32x4_t q3v = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(p + 224), y0),
						  vld1q_s8(p + 240), y1);

			int32x4_t sums1 = vpaddq_s32(vpaddq_s32(q0v, q1v), vpaddq_s32(q2v, q3v));
#if HAVE_NATIVE_FP16
			float32x4_t wd1 = vcvt_f32_f16(vld1_f16(dp + 4));
#else
			float32x4_t wd1 = vld1q_f32(dp + 4);
#endif
			acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(sums1), vmulq_n_f32(wd1, x[b + 1].d));

			p += 256;
			dp += 8;
		}
		for (; b < nb; b++) {
			int8x16_t x0 = vld1q_s8(x[b].qs + 0);
			int8x16_t x1 = vld1q_s8(x[b].qs + 16);

			int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(p + 0), x0),
						 vld1q_s8(p + 16), x1);
			int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(p + 32), x0),
						 vld1q_s8(p + 48), x1);
			int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(p + 64), x0),
						 vld1q_s8(p + 80), x1);
			int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(p + 96), x0),
						 vld1q_s8(p + 112), x1);
			p += 128;

			int32x4_t sums = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
#if HAVE_NATIVE_FP16
			float32x4_t wd = vcvt_f32_f16(vld1_f16(dp));
#else
			float32x4_t wd = vld1q_f32(dp);
#endif
			dp += 4;
			acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(sums), vmulq_n_f32(wd, x[b].d));
		}
		vst1q_f32(v, vaddq_f32(acc0, acc1));
#else
		v[0] = v[1] = v[2] = v[3] = 0.0f;
		for (int b = 0; b < nb; b++) {
			const int8_t* xq = x[b].qs;
			const float xd = x[b].d;
			for (int k = 0; k < 4; k++) {
				int s = 0;
				const int8_t* rp = p + k * 32;
				for (int i = 0; i < 32; i++) {
					s += (int)rp[i] * (int)xq[i];
				}
				v[k] += (float)s * ((float)dp[k] * xd);
			}
			p += 128;
			dp += 4;
		}
#endif
		store_quad_f32(c->out, q * 4, rows, v, 0);
	}
}

/*
 * Batched Prefill GEMM: computes 4 weight rows (1 quad) x B tokens
 * Writes to tile_out[t][0..3] for t in [0, B).
 * Uses ARMv8.6 I8MM (vmmlaq_s32) 4x8 microkernel when available!
 */
static void q4_quad_gemm_q8_pairs(const uint8_t* __restrict__ p_base,
				  const q_fp16_t* __restrict__ dp_base,
				  const block_q8_pair* __restrict__ xp, int nb, int B,
				  float tile_out[][4])
{
	const int npairs = (B + 1) / 2;

#if HAVE_NEON_I8MM
	const uint8x16_t m4b = vdupq_n_u8(0x0F);
	const int8x16_t s8 = vdupq_n_s8(8);

	int tp = 0;
	/* Process 4 token pairs (8 tokens) per pass over weight quad */
	for (; tp + 3 < npairs; tp += 4) {
		const block_q8_pair* xp0 = xp + (size_t)(tp + 0) * nb;
		const block_q8_pair* xp1 = xp + (size_t)(tp + 1) * nb;
		const block_q8_pair* xp2 = xp + (size_t)(tp + 2) * nb;
		const block_q8_pair* xp3 = xp + (size_t)(tp + 3) * nb;
		const uint8_t* p = p_base;
		const q_fp16_t* dp = dp_base;

		float32x4_t f00 = vdupq_n_f32(0.0f), f10 = vdupq_n_f32(0.0f);
		float32x4_t f01 = vdupq_n_f32(0.0f), f11 = vdupq_n_f32(0.0f);
		float32x4_t f02 = vdupq_n_f32(0.0f), f12 = vdupq_n_f32(0.0f);
		float32x4_t f03 = vdupq_n_f32(0.0f), f13 = vdupq_n_f32(0.0f);

		for (int b = 0; b < nb; b++) {
			uint8x16_t v0 = vld1q_u8(p + 0);
			uint8x16_t v1 = vld1q_u8(p + 16);
			uint8x16_t v2 = vld1q_u8(p + 32);
			uint8x16_t v3 = vld1q_u8(p + 48);
			p += 64;

			int8x16_t w00 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v0, m4b)), s8);
			int8x16_t w02 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v0, 4)), s8);
			int8x16_t w01 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v1, m4b)), s8);
			int8x16_t w03 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v1, 4)), s8);

			int8x16_t w10 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v2, m4b)), s8);
			int8x16_t w12 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v2, 4)), s8);
			int8x16_t w11 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v3, m4b)), s8);
			int8x16_t w13 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v3, 4)), s8);

#if HAVE_NATIVE_FP16
			float32x4_t wd = vcvt_f32_f16(vld1_f16(dp));
#else
			float32x4_t wd = vld1q_f32(dp);
#endif
			dp += 4;
			float32x4_t wd01 = vzip1q_f32(wd, wd);
			float32x4_t wd23 = vzip2q_f32(wd, wd);

#define I8MM_PAIR(xptr, fa, fb)                                                                    \
	do {                                                                                       \
		int8x16_t x0 = vld1q_s8((xptr)[b].qs + 0);                                         \
		int8x16_t x1 = vld1q_s8((xptr)[b].qs + 16);                                        \
		int8x16_t x2 = vld1q_s8((xptr)[b].qs + 32);                                        \
		int8x16_t x3 = vld1q_s8((xptr)[b].qs + 48);                                        \
		int32x4_t ia = vdupq_n_s32(0);                                                     \
		ia = vmmlaq_s32(ia, w00, x0);                                                      \
		ia = vmmlaq_s32(ia, w01, x1);                                                      \
		ia = vmmlaq_s32(ia, w02, x2);                                                      \
		ia = vmmlaq_s32(ia, w03, x3);                                                      \
		int32x4_t ib = vdupq_n_s32(0);                                                     \
		ib = vmmlaq_s32(ib, w10, x0);                                                      \
		ib = vmmlaq_s32(ib, w11, x1);                                                      \
		ib = vmmlaq_s32(ib, w12, x2);                                                      \
		ib = vmmlaq_s32(ib, w13, x3);                                                      \
		float32x4_t xdv = {(xptr)[b].d0, (xptr)[b].d1, (xptr)[b].d0, (xptr)[b].d1};        \
		fa = vfmaq_f32(fa, vcvtq_f32_s32(ia), vmulq_f32(wd01, xdv));                       \
		fb = vfmaq_f32(fb, vcvtq_f32_s32(ib), vmulq_f32(wd23, xdv));                       \
	} while (0)

			I8MM_PAIR(xp0, f00, f10);
			I8MM_PAIR(xp1, f01, f11);
			I8MM_PAIR(xp2, f02, f12);
			I8MM_PAIR(xp3, f03, f13);
		}

		const int t = tp * 2;
		vst1q_f32(tile_out[t + 0], vuzp1q_f32(f00, f10));
		vst1q_f32(tile_out[t + 1], vuzp2q_f32(f00, f10));
		vst1q_f32(tile_out[t + 2], vuzp1q_f32(f01, f11));
		vst1q_f32(tile_out[t + 3], vuzp2q_f32(f01, f11));
		vst1q_f32(tile_out[t + 4], vuzp1q_f32(f02, f12));
		vst1q_f32(tile_out[t + 5], vuzp2q_f32(f02, f12));
		vst1q_f32(tile_out[t + 6], vuzp1q_f32(f03, f13));
		if (t + 7 < B) {
			vst1q_f32(tile_out[t + 7], vuzp2q_f32(f03, f13));
		}
	}

	/* Remaining 1..3 pairs (2..6 tokens) in one pass over weight quad */
	if (tp < npairs) {
		const int rem = npairs - tp;
		const block_q8_pair* xp0 = xp + (size_t)(tp + 0) * nb;
		const block_q8_pair* xp1 = (rem > 1) ? (xp + (size_t)(tp + 1) * nb) : xp0;
		const block_q8_pair* xp2 = (rem > 2) ? (xp + (size_t)(tp + 2) * nb) : xp0;
		const uint8_t* p = p_base;
		const q_fp16_t* dp = dp_base;

		float32x4_t f00 = vdupq_n_f32(0.0f), f10 = vdupq_n_f32(0.0f);
		float32x4_t f01 = vdupq_n_f32(0.0f), f11 = vdupq_n_f32(0.0f);
		float32x4_t f02 = vdupq_n_f32(0.0f), f12 = vdupq_n_f32(0.0f);

		for (int b = 0; b < nb; b++) {
			uint8x16_t v0 = vld1q_u8(p + 0);
			uint8x16_t v1 = vld1q_u8(p + 16);
			uint8x16_t v2 = vld1q_u8(p + 32);
			uint8x16_t v3 = vld1q_u8(p + 48);
			p += 64;

			int8x16_t w00 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v0, m4b)), s8);
			int8x16_t w02 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v0, 4)), s8);
			int8x16_t w01 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v1, m4b)), s8);
			int8x16_t w03 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v1, 4)), s8);

			int8x16_t w10 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v2, m4b)), s8);
			int8x16_t w12 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v2, 4)), s8);
			int8x16_t w11 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v3, m4b)), s8);
			int8x16_t w13 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v3, 4)), s8);

#if HAVE_NATIVE_FP16
			float32x4_t wd = vcvt_f32_f16(vld1_f16(dp));
#else
			float32x4_t wd = vld1q_f32(dp);
#endif
			dp += 4;
			float32x4_t wd01 = vzip1q_f32(wd, wd);
			float32x4_t wd23 = vzip2q_f32(wd, wd);

			I8MM_PAIR(xp0, f00, f10);
			if (rem > 1) {
				I8MM_PAIR(xp1, f01, f11);
			}
			if (rem > 2) {
				I8MM_PAIR(xp2, f02, f12);
			}
		}

		const int t = tp * 2;
		vst1q_f32(tile_out[t + 0], vuzp1q_f32(f00, f10));
		if (t + 1 < B) {
			vst1q_f32(tile_out[t + 1], vuzp2q_f32(f00, f10));
		}
		if (rem > 1) {
			vst1q_f32(tile_out[t + 2], vuzp1q_f32(f01, f11));
			if (t + 3 < B) {
				vst1q_f32(tile_out[t + 3], vuzp2q_f32(f01, f11));
			}
		}
		if (rem > 2) {
			vst1q_f32(tile_out[t + 4], vuzp1q_f32(f02, f12));
			if (t + 5 < B) {
				vst1q_f32(tile_out[t + 5], vuzp2q_f32(f02, f12));
			}
		}
	}
#undef I8MM_PAIR
#else
	/* Portable fallback: unpack each token from block_q8_pair into block_q8_dup */
	block_q8_dup tmp0[512], tmp1[512];
	block_q8_dup* q0 = (nb <= 512) ? tmp0 : (block_q8_dup*)malloc(sizeof(block_q8_dup) * nb);
	block_q8_dup* q1 = (nb <= 512) ? tmp1 : (block_q8_dup*)malloc(sizeof(block_q8_dup) * nb);
	for (int tp = 0; tp < npairs; tp++) {
		const block_q8_pair* xpr = xp + (size_t)tp * nb;
		const int t0 = tp * 2;
		const int t1 = t0 + 1;
		for (int b = 0; b < nb; b++) {
			q0[b].d = xpr[b].d0;
			for (int c = 0; c < 4; c++) {
				memcpy(q0[b].qs + c * 16, xpr[b].qs + c * 16, 8);
				memcpy(q0[b].qs + c * 16 + 8, xpr[b].qs + c * 16, 8);
			}
			if (t1 < B) {
				q1[b].d = xpr[b].d1;
				for (int c = 0; c < 4; c++) {
					memcpy(q1[b].qs + c * 16, xpr[b].qs + c * 16 + 8, 8);
					memcpy(q1[b].qs + c * 16 + 8, xpr[b].qs + c * 16 + 8, 8);
				}
			}
		}
		q4_quad_dot_q8(p_base, dp_base, q0, nb, tile_out[t0]);
		if (t1 < B) {
			q4_quad_dot_q8(p_base, dp_base, q1, nb, tile_out[t1]);
		}
	}
	if (nb > 512) {
		free(q0);
		free(q1);
	}
#endif
}

/* Prefill: Fused QKV GEMM */
typedef struct {
	const q4_matrix* wq;
	const q4_matrix* wk;
	const q4_matrix* wv;
	const block_q8_pair* xp;
	float* out_q;
	float* out_k;
	float* out_v;
	int B;
} gemm_qkv_ctx;

static void gemm_qkv_worker(void* arg, int s, int e, int tid)
{
	(void)tid;
	gemm_qkv_ctx* c = (gemm_qkv_ctx*)arg;
	const int nq = c->wq->n_quads;
	const int nk = c->wk->n_quads;
	const int nb = c->wq->nb;
	const int B = c->B;
	float tile[PREFILL_CHUNK][4];

	for (int idx = s; idx < e; idx++) {
		const q4_matrix* w;
		float* out;
		int q;
		if (idx < nq) {
			w = c->wq;
			out = c->out_q;
			q = idx;
		} else if (idx < nq + nk) {
			w = c->wk;
			out = c->out_k;
			q = idx - nq;
		} else {
			w = c->wv;
			out = c->out_v;
			q = idx - nq - nk;
		}
		q4_quad_gemm_q8_pairs(w->qs + (size_t)q * nb * 64, w->ds + (size_t)q * nb * 4,
				      c->xp, nb, B, tile);
		const int R = w->rows;
		const int r = q * 4;
		for (int t = 0; t < B; t++) {
			store_quad_f32(out + (size_t)t * R, r, R, tile[t], 0);
		}
	}
}

/* Prefill: Single Q4 GEMM with optional residual add */
typedef struct {
	const q4_matrix* w;
	const block_q8_pair* xp;
	float* out;
	int B;
	int accum;
} gemm_q4_ctx;

static void gemm_q4_worker(void* arg, int q0, int q1, int tid)
{
	(void)tid;
	gemm_q4_ctx* c = (gemm_q4_ctx*)arg;
	const q4_matrix* w = c->w;
	const int nb = w->nb;
	const int R = w->rows;
	const int B = c->B;
	const int accum = c->accum;
	float tile[PREFILL_CHUNK][4];

	for (int q = q0; q < q1; q++) {
		q4_quad_gemm_q8_pairs(w->qs + (size_t)q * nb * 64, w->ds + (size_t)q * nb * 4,
				      c->xp, nb, B, tile);
		const int r = q * 4;
		for (int t = 0; t < B; t++) {
			store_quad_f32(c->out + (size_t)t * R, r, R, tile[t], accum);
		}
	}
}

/* Prefill: Fused Up + Gate + SwiGLU GEMM */
typedef struct {
	const q4_matrix* w_up;
	const q4_matrix* w_gate;
	const block_q8_pair* xp;
	float* out;
	int B;
} gemm_swiglu_ctx;

static void gemm_swiglu_worker(void* arg, int q0, int q1, int tid)
{
	(void)tid;
	gemm_swiglu_ctx* c = (gemm_swiglu_ctx*)arg;
	const q4_matrix* wu = c->w_up;
	const q4_matrix* wg = c->w_gate;
	const int nb = wu->nb;
	const int R = wu->rows;
	const int B = c->B;
	float u_tile[PREFILL_CHUNK][4];
	float g_tile[PREFILL_CHUNK][4];

	for (int q = q0; q < q1; q++) {
		q4_quad_gemm_q8_pairs(wu->qs + (size_t)q * nb * 64, wu->ds + (size_t)q * nb * 4,
				      c->xp, nb, B, u_tile);
		q4_quad_gemm_q8_pairs(wg->qs + (size_t)q * nb * 64, wg->ds + (size_t)q * nb * 4,
				      c->xp, nb, B, g_tile);
		const int r = q * 4;
		for (int t = 0; t < B; t++) {
			float res[4];
			res[0] = u_tile[t][0] * swish(g_tile[t][0]);
			res[1] = u_tile[t][1] * swish(g_tile[t][1]);
			res[2] = u_tile[t][2] * swish(g_tile[t][2]);
			res[3] = u_tile[t][3] * swish(g_tile[t][3]);
			store_quad_f32(c->out + (size_t)t * R, r, R, res, 0);
		}
	}
}

/*
================================================================================
                        Vector Math: RMSNorm, RoPE, Softmax
================================================================================
*/

static void rmsnorm_f32(float* __restrict__ dst, const float* __restrict__ src,
			const float* __restrict__ w, int n, float eps)
{
	double ss = 0.0;
#if defined(__aarch64__)
	float32x4_t acc0 = vdupq_n_f32(0.0f);
	float32x4_t acc1 = vdupq_n_f32(0.0f);
	int i = 0;
	for (; i + 7 < n; i += 8) {
		float32x4_t a = vld1q_f32(src + i);
		float32x4_t b = vld1q_f32(src + i + 4);
		acc0 = vfmaq_f32(acc0, a, a);
		acc1 = vfmaq_f32(acc1, b, b);
	}
	ss = (double)vaddvq_f32(vaddq_f32(acc0, acc1));
	for (; i < n; i++) {
		ss += (double)src[i] * (double)src[i];
	}
#else
	for (int i = 0; i < n; i++) {
		ss += (double)src[i] * (double)src[i];
	}
#endif
	const float inv = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
#if defined(__aarch64__)
	int j = 0;
	float32x4_t vinv = vdupq_n_f32(inv);
	for (; j + 7 < n; j += 8) {
		float32x4_t a = vld1q_f32(src + j);
		float32x4_t b = vld1q_f32(src + j + 4);
		float32x4_t wa = vld1q_f32(w + j);
		float32x4_t wb = vld1q_f32(w + j + 4);
		vst1q_f32(dst + j, vmulq_f32(vmulq_f32(a, vinv), wa));
		vst1q_f32(dst + j + 4, vmulq_f32(vmulq_f32(b, vinv), wb));
	}
	for (; j < n; j++) {
		dst[j] = src[j] * inv * w[j];
	}
#else
	for (int j = 0; j < n; j++) {
		dst[j] = src[j] * inv * w[j];
	}
#endif
}

/* Half-split Qwen3 RoPE using precomputed cos/sin rows */
static inline void apply_rope_head(float* __restrict__ v, const float* __restrict__ cos_row,
				   const float* __restrict__ sin_row, int head_dim)
{
	const int half = head_dim / 2;
#if defined(__aarch64__)
	int i = 0;
	for (; i + 3 < half; i += 4) {
		float32x4_t x = vld1q_f32(v + i);
		float32x4_t y = vld1q_f32(v + half + i);
		float32x4_t c = vld1q_f32(cos_row + i);
		float32x4_t s = vld1q_f32(sin_row + i);
		float32x4_t rx = vfmsq_f32(vmulq_f32(x, c), y, s);
		float32x4_t ry = vfmaq_f32(vmulq_f32(y, c), x, s);
		vst1q_f32(v + i, rx);
		vst1q_f32(v + half + i, ry);
	}
	for (; i < half; i++) {
		float x = v[i];
		float y = v[half + i];
		float c = cos_row[i];
		float s = sin_row[i];
		v[i] = x * c - y * s;
		v[half + i] = y * c + x * s;
	}
#else
	for (int i = 0; i < half; i++) {
		float x = v[i];
		float y = v[half + i];
		float c = cos_row[i];
		float s = sin_row[i];
		v[i] = x * c - y * s;
		v[half + i] = y * c + x * s;
	}
#endif
}

static inline void store_f32_to_kv(q_fp16_t* __restrict__ dst, const float* __restrict__ src, int n)
{
#if HAVE_NATIVE_FP16
	int i = 0;
	for (; i + 7 < n; i += 8) {
		float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
		float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
		vst1q_f16(dst + i, vcombine_f16(lo, hi));
	}
	for (; i < n; i++) {
		dst[i] = (q_fp16_t)src[i];
	}
#else
	memcpy(dst, src, sizeof(float) * n);
#endif
}

static void softmax_f32(float* __restrict__ x, int n)
{
	float maxv = -FLT_MAX;
	for (int i = 0; i < n; i++) {
		if (x[i] > maxv) {
			maxv = x[i];
		}
	}
	double sum = 0.0;
	for (int i = 0; i < n; i++) {
		float e = expf(x[i] - maxv);
		x[i] = e;
		sum += (double)e;
	}
	const float inv = (float)(1.0 / sum);
#if defined(__aarch64__)
	int i = 0;
	float32x4_t vinv = vdupq_n_f32(inv);
	for (; i + 3 < n; i += 4) {
		vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vinv));
	}
	for (; i < n; i++) {
		x[i] *= inv;
	}
#else
	for (int i = 0; i < n; i++) {
		x[i] *= inv;
	}
#endif
}

/*
 * GQA-grouped attention for one KV head serving `gqa` Q heads at position `seq_len - 1`:
 * Loads each K[kv_h, t] and V[kv_h, t] vector ONCE and reuses it across all `gqa` Q heads.
 */
static void attention_gqa_group(const float* __restrict__ q_group,   /* [gqa, head_dim] */
				const q_fp16_t* __restrict__ k_head, /* [max_tokens, head_dim] */
				const q_fp16_t* __restrict__ v_head, /* [max_tokens, head_dim] */
				float* __restrict__ out_group,	     /* [gqa, head_dim] */
				float* __restrict__ scores_buf,	     /* [gqa, seq_len] */
				int gqa, int seq_len, int head_dim, float scale)
{
	/* Fast specialized path for Qwen3's gqa == 4 (32 Q heads / 8 KV heads) */
	if (gqa == 4) {
		const float* q0 = q_group + 0 * head_dim;
		const float* q1 = q_group + 1 * head_dim;
		const float* q2 = q_group + 2 * head_dim;
		const float* q3 = q_group + 3 * head_dim;
		float* s0 = scores_buf + (size_t)0 * seq_len;
		float* s1 = scores_buf + (size_t)1 * seq_len;
		float* s2 = scores_buf + (size_t)2 * seq_len;
		float* s3 = scores_buf + (size_t)3 * seq_len;

		for (int t = 0; t < seq_len; t++) {
			const q_fp16_t* kt = k_head + (size_t)t * head_dim;
#if HAVE_NATIVE_FP16
			float32x4_t a0 = vdupq_n_f32(0.0f);
			float32x4_t a1 = vdupq_n_f32(0.0f);
			float32x4_t a2 = vdupq_n_f32(0.0f);
			float32x4_t a3 = vdupq_n_f32(0.0f);
			int d = 0;
			for (; d + 7 < head_dim; d += 8) {
				float16x8_t kh = vld1q_f16(kt + d);
				float32x4_t klo = vcvt_f32_f16(vget_low_f16(kh));
				float32x4_t khi = vcvt_f32_f16(vget_high_f16(kh));
				a0 = vfmaq_f32(vfmaq_f32(a0, vld1q_f32(q0 + d), klo),
					       vld1q_f32(q0 + d + 4), khi);
				a1 = vfmaq_f32(vfmaq_f32(a1, vld1q_f32(q1 + d), klo),
					       vld1q_f32(q1 + d + 4), khi);
				a2 = vfmaq_f32(vfmaq_f32(a2, vld1q_f32(q2 + d), klo),
					       vld1q_f32(q2 + d + 4), khi);
				a3 = vfmaq_f32(vfmaq_f32(a3, vld1q_f32(q3 + d), klo),
					       vld1q_f32(q3 + d + 4), khi);
			}
			float d0 = vaddvq_f32(a0), d1 = vaddvq_f32(a1);
			float d2 = vaddvq_f32(a2), d3 = vaddvq_f32(a3);
			for (; d < head_dim; d++) {
				float kv = (float)kt[d];
				d0 += q0[d] * kv;
				d1 += q1[d] * kv;
				d2 += q2[d] * kv;
				d3 += q3[d] * kv;
			}
			s0[t] = d0 * scale;
			s1[t] = d1 * scale;
			s2[t] = d2 * scale;
			s3[t] = d3 * scale;
#else
			float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
			for (int d = 0; d < head_dim; d++) {
				float kv = (float)kt[d];
				d0 += q0[d] * kv;
				d1 += q1[d] * kv;
				d2 += q2[d] * kv;
				d3 += q3[d] * kv;
			}
			s0[t] = d0 * scale;
			s1[t] = d1 * scale;
			s2[t] = d2 * scale;
			s3[t] = d3 * scale;
#endif
		}

		softmax_f32(s0, seq_len);
		softmax_f32(s1, seq_len);
		softmax_f32(s2, seq_len);
		softmax_f32(s3, seq_len);

		float* o0 = out_group + 0 * head_dim;
		float* o1 = out_group + 1 * head_dim;
		float* o2 = out_group + 2 * head_dim;
		float* o3 = out_group + 3 * head_dim;
		memset(out_group, 0, sizeof(float) * 4 * head_dim);

		for (int t = 0; t < seq_len; t++) {
			const q_fp16_t* vt = v_head + (size_t)t * head_dim;
			const float p0 = s0[t], p1 = s1[t], p2 = s2[t], p3 = s3[t];
#if HAVE_NATIVE_FP16
			int d = 0;
			for (; d + 7 < head_dim; d += 8) {
				float16x8_t vh = vld1q_f16(vt + d);
				float32x4_t vlo = vcvt_f32_f16(vget_low_f16(vh));
				float32x4_t vhi = vcvt_f32_f16(vget_high_f16(vh));
				vst1q_f32(o0 + d, vfmaq_n_f32(vld1q_f32(o0 + d), vlo, p0));
				vst1q_f32(o0 + d + 4, vfmaq_n_f32(vld1q_f32(o0 + d + 4), vhi, p0));
				vst1q_f32(o1 + d, vfmaq_n_f32(vld1q_f32(o1 + d), vlo, p1));
				vst1q_f32(o1 + d + 4, vfmaq_n_f32(vld1q_f32(o1 + d + 4), vhi, p1));
				vst1q_f32(o2 + d, vfmaq_n_f32(vld1q_f32(o2 + d), vlo, p2));
				vst1q_f32(o2 + d + 4, vfmaq_n_f32(vld1q_f32(o2 + d + 4), vhi, p2));
				vst1q_f32(o3 + d, vfmaq_n_f32(vld1q_f32(o3 + d), vlo, p3));
				vst1q_f32(o3 + d + 4, vfmaq_n_f32(vld1q_f32(o3 + d + 4), vhi, p3));
			}
			for (; d < head_dim; d++) {
				float vv = (float)vt[d];
				o0[d] += p0 * vv;
				o1[d] += p1 * vv;
				o2[d] += p2 * vv;
				o3[d] += p3 * vv;
			}
#else
			for (int d = 0; d < head_dim; d++) {
				float vv = (float)vt[d];
				o0[d] += p0 * vv;
				o1[d] += p1 * vv;
				o2[d] += p2 * vv;
				o3[d] += p3 * vv;
			}
#endif
		}
		return;
	}

	/* Generic GQA path for any num_q / num_kv ratio */
	for (int g = 0; g < gqa; g++) {
		const float* qg = q_group + (size_t)g * head_dim;
		float* sg = scores_buf + (size_t)g * seq_len;
		for (int t = 0; t < seq_len; t++) {
			const q_fp16_t* kt = k_head + (size_t)t * head_dim;
			float dot = 0.0f;
			for (int d = 0; d < head_dim; d++) {
				dot += qg[d] * (float)kt[d];
			}
			sg[t] = dot * scale;
		}
		softmax_f32(sg, seq_len);
		float* og = out_group + (size_t)g * head_dim;
		memset(og, 0, sizeof(float) * head_dim);
		for (int t = 0; t < seq_len; t++) {
			const q_fp16_t* vt = v_head + (size_t)t * head_dim;
			const float p = sg[t];
			for (int d = 0; d < head_dim; d++) {
				og[d] += p * (float)vt[d];
			}
		}
	}
}

/*
================================================================================
                                 BPE Tokenizer
================================================================================
*/

static int* create_byte_to_token_table(char** vocab_strings, int vocab_size)
{
	int byte_to_codepoint[256] = {0};

	for (int i = 33; i <= 126; i++) {
		byte_to_codepoint[i] = i;
	}
	for (int i = 161; i <= 172; i++) {
		byte_to_codepoint[i] = i;
	}
	for (int i = 174; i <= 255; i++) {
		byte_to_codepoint[i] = i;
	}

	int cur_codepoint = 256;
	for (int i = 0; i <= 255; i++) {
		if (byte_to_codepoint[i] == 0) {
			byte_to_codepoint[i] = cur_codepoint++;
		}
	}

	unsigned char byte_to_utf8[256][3] = {0};
	for (int i = 0; i <= 255; i++) {
		int codepoint = byte_to_codepoint[i];
		if (codepoint <= 127) {
			byte_to_utf8[i][0] = (unsigned char)codepoint;
			byte_to_utf8[i][1] = '\0';
		} else {
			byte_to_utf8[i][0] = (unsigned char)(((codepoint >> 6) & 0x1F) | 0xC0);
			byte_to_utf8[i][1] = (unsigned char)((codepoint & 0x3F) | 0x80);
			byte_to_utf8[i][2] = '\0';
		}
	}

	int* byte_to_token = (int*)calloc(256, sizeof(int));
	if (byte_to_token == NULL) {
		return NULL;
	}

	for (int i = 0; i <= 255; i++) {
		uint8_t found_token = 0;
		for (int j = 0; j < vocab_size; j++) {
			if (vocab_strings[j] != NULL) {
				if (strcmp((const char*)byte_to_utf8[i], vocab_strings[j]) == 0) {
					byte_to_token[i] = j;
					found_token = 1;
					break;
				}
			}
		}
		if (!found_token) {
			free(byte_to_token);
			return NULL;
		}
	}

	return byte_to_token;
}

struct merge_rules {
	int** rules;
	int* sizes;
	int size;
};

struct vocab_entry {
	int id;
	char* string;
};

static int compare_vocab_entry(const void* a, const void* b)
{
	const struct vocab_entry* c = (const struct vocab_entry*)a;
	const struct vocab_entry* d = (const struct vocab_entry*)b;
	if (c->string == NULL && d->string == NULL) {
		return 0;
	} else if (c->string == NULL) {
		return 1;
	} else if (d->string == NULL) {
		return -1;
	}
	return strcmp(c->string, d->string);
}

static struct merge_rules* create_merge_rules_struct(cJSON* merges, char** vocab_strings,
						     int num_strings)
{
	struct vocab_entry* vocab =
		(struct vocab_entry*)malloc(sizeof(struct vocab_entry) * num_strings);
	if (vocab == NULL) {
		return NULL;
	}
	for (int i = 0; i < num_strings; i++) {
		vocab[i].string = vocab_strings[i];
		vocab[i].id = i;
	}
	qsort(vocab, num_strings, sizeof(struct vocab_entry), compare_vocab_entry);

	int** merge_rules_by_token = (int**)calloc(num_strings, sizeof(int*));
	int* num_rules_per_token = (int*)calloc(num_strings, sizeof(int));
	int* cap_per_token = (int*)calloc(num_strings, sizeof(int));
	if (merge_rules_by_token == NULL || num_rules_per_token == NULL || cap_per_token == NULL) {
		free(merge_rules_by_token);
		free(num_rules_per_token);
		free(cap_per_token);
		free(vocab);
		return NULL;
	}

	cJSON* rule = NULL;
	int index = 0;
	cJSON_ArrayForEach(rule, merges)
	{
		char* str1 = rule->child->valuestring;
		char* str2 = rule->child->next->valuestring;
		size_t l1 = strlen(str1);
		size_t l2 = strlen(str2);
		char str3[l1 + l2 + 1];
		memcpy(str3, str1, l1);
		memcpy(str3 + l1, str2, l2 + 1);

		int tok1 = -1, tok2 = -1, tok3 = -1;
		char* strs[3] = {str1, str2, str3};
		int* toks[3] = {&tok1, &tok2, &tok3};
		for (int i = 0; i < 3; i++) {
			struct vocab_entry key;
			key.string = strs[i];
			struct vocab_entry* result = (struct vocab_entry*)bsearch(
				&key, vocab, num_strings, sizeof(struct vocab_entry),
				compare_vocab_entry);
			if (result != NULL) {
				*toks[i] = result->id;
			}
		}

		if (tok1 == -1 || tok2 == -1 || tok3 == -1) {
			for (int i = 0; i < num_strings; i++) {
				free(merge_rules_by_token[i]);
			}
			free(merge_rules_by_token);
			free(num_rules_per_token);
			free(cap_per_token);
			free(vocab);
			return NULL;
		}

		int cnt = num_rules_per_token[tok1];
		if (cnt >= cap_per_token[tok1]) {
			int new_cap = (cap_per_token[tok1] == 0) ? 4 : (cap_per_token[tok1] * 2);
			int* tmp = (int*)realloc(merge_rules_by_token[tok1],
						 sizeof(int) * (size_t)new_cap * 3);
			if (tmp == NULL) {
				for (int i = 0; i < num_strings; i++) {
					free(merge_rules_by_token[i]);
				}
				free(merge_rules_by_token);
				free(num_rules_per_token);
				free(cap_per_token);
				free(vocab);
				return NULL;
			}
			merge_rules_by_token[tok1] = tmp;
			cap_per_token[tok1] = new_cap;
		}

		merge_rules_by_token[tok1][cnt * 3 + 0] = tok2;
		merge_rules_by_token[tok1][cnt * 3 + 1] = tok3;
		merge_rules_by_token[tok1][cnt * 3 + 2] = index;
		num_rules_per_token[tok1] = cnt + 1;
		index++;
	}

	free(cap_per_token);
	free(vocab);

	struct merge_rules* rules_struct = (struct merge_rules*)malloc(sizeof(struct merge_rules));
	if (rules_struct == NULL) {
		for (int i = 0; i < num_strings; i++) {
			free(merge_rules_by_token[i]);
		}
		free(merge_rules_by_token);
		free(num_rules_per_token);
		return NULL;
	}

	rules_struct->rules = merge_rules_by_token;
	rules_struct->sizes = num_rules_per_token;
	rules_struct->size = num_strings;
	return rules_struct;
}

static int merge_tokens(int* tokens, int num_tokens, struct merge_rules* merge_struct)
{
	int** rules_per_token = merge_struct->rules;
	int* size_per_token = merge_struct->sizes;

	while (1) {
		if (num_tokens < 2) {
			return num_tokens;
		}

		int pair_rank[num_tokens - 1];
		int pair_tok3[num_tokens - 1];

		for (int i = 0; i < num_tokens - 1; i++) {
			int tok1 = tokens[i];
			int tok2 = tokens[i + 1];
			pair_tok3[i] = -1;
			pair_rank[i] = -1;

			if (rules_per_token[tok1] != NULL) {
				int sz = size_per_token[tok1];
				int* r = rules_per_token[tok1];
				for (int j = 0; j < sz; j++) {
					if (r[j * 3] == tok2) {
						pair_tok3[i] = r[j * 3 + 1];
						pair_rank[i] = r[j * 3 + 2];
						break;
					}
				}
			}
		}

		int lowest_rank = INT_MAX;
		for (int i = 0; i < num_tokens - 1; i++) {
			if (pair_rank[i] != -1 && pair_rank[i] < lowest_rank) {
				lowest_rank = pair_rank[i];
			}
		}
		if (lowest_rank == INT_MAX) {
			break;
		}

		for (int i = 0; i < num_tokens - 1; i++) {
			if (pair_rank[i] == lowest_rank) {
				tokens[i] = pair_tok3[i];
				tokens[i + 1] = -1;
				i++;
			}
		}

		int w = 0;
		for (int r = 0; r < num_tokens; r++) {
			if (tokens[r] != -1) {
				tokens[w++] = tokens[r];
			}
		}
		num_tokens = w;
	}

	return num_tokens;
}

static int* tokenize_string(const unsigned char* input_string, struct merge_rules* merges,
			    int* char_to_token)
{
	int num_tokens = (int)strlen((const char*)input_string);
	int* tokens = (int*)malloc(sizeof(int) * (size_t)(num_tokens + 1));
	if (tokens == NULL) {
		return NULL;
	}

	for (int i = 0; i < num_tokens; i++) {
		tokens[i] = char_to_token[input_string[i]];
	}

	num_tokens = merge_tokens(tokens, num_tokens, merges);
	tokens[num_tokens] = -1;

	int* temp = (int*)realloc(tokens, sizeof(int) * (size_t)(num_tokens + 1));
	if (temp != NULL) {
		tokens = temp;
	}
	return tokens;
}

static void print_vocab_string(const unsigned char* string)
{
	static int initialized = 0;
	static int codepoint_to_byte[512];

	if (!initialized) {
		int byte_to_codepoint[256] = {0};
		for (int i = 33; i <= 126; i++) {
			byte_to_codepoint[i] = i;
		}
		for (int i = 161; i <= 172; i++) {
			byte_to_codepoint[i] = i;
		}
		for (int i = 174; i <= 255; i++) {
			byte_to_codepoint[i] = i;
		}
		int cur_codepoint = 256;
		for (int i = 0; i <= 255; i++) {
			if (byte_to_codepoint[i] == 0) {
				byte_to_codepoint[i] = cur_codepoint++;
			}
		}
		for (int i = 0; i <= 255; i++) {
			codepoint_to_byte[byte_to_codepoint[i]] = i;
		}
		initialized = 1;
	}

	for (int i = 0; string[i] != '\0'; i++) {
		int c = string[i];
		int codepoint;
		if (c > 127) {
			i++;
			codepoint = ((c & 0x1F) << 6) | (string[i] & 0x3F);
		} else {
			codepoint = c;
		}
		putchar(codepoint_to_byte[codepoint]);
	}
}

/*
================================================================================
                                 Model Loader (mmap + Parallel Quant)
================================================================================
*/

struct model_layer {
	float* input_norm;

	q4_matrix* q;
	q4_matrix* k;
	q4_matrix* v;

	float* q_norm;
	float* k_norm;

	q4_matrix* o;

	float* post_attention_norm;

	q4_matrix* up_proj;
	q4_matrix* gate_proj;
	q4_matrix* down_proj;
};

struct model {
	int hidden_dim;
	int head_dim;
	int mlp_dim;
	int num_q;
	int num_kv;

	float rms_epsilon;
	float rope_theta;

	int stop_token;

	int num_layers;
	model_layer* layers;

	q8_matrix* embedding_vectors;
	float* final_norm;

	/* Sampling parameters */
	int top_k;
	float top_p;
	float min_p;
	float temperature;
	float rep_penalty;
	int penalty_window;

	int vocab_size;
	char** vocab_strings;
	struct merge_rules* merges;
};

static void init_model(struct model* m)
{
	memset(m, 0, sizeof(*m));
	m->top_k = -1;
	m->top_p = -1;
	m->min_p = -1;
	m->temperature = -1;
	m->rep_penalty = -1;
	m->penalty_window = -1;
}

static cJSON* parse_json_file(const char* filename)
{
	FILE* file = fopen(filename, "rb");
	if (file == NULL) {
		return NULL;
	}
	fseeko(file, 0, SEEK_END);
	off_t filesize = ftello(file);
	if (filesize < 1) {
		fclose(file);
		return NULL;
	}
	fseeko(file, 0, SEEK_SET);

	char* buffer = (char*)malloc((size_t)filesize);
	if (buffer == NULL) {
		fclose(file);
		return NULL;
	}
	if (fread(buffer, (size_t)filesize, 1, file) != 1) {
		free(buffer);
		fclose(file);
		return NULL;
	}
	fclose(file);

	cJSON* json = cJSON_ParseWithLength(buffer, (size_t)filesize);
	free(buffer);
	return json;
}

static uint8_t load_config_json(struct model* model, const char* filename)
{
	cJSON* json = parse_json_file(filename);
	if (json == NULL) {
		return 0;
	}

	int* model_ints[8] = {&model->hidden_dim, &model->head_dim,  &model->mlp_dim,
			      &model->num_q,	  &model->num_kv,    &model->vocab_size,
			      &model->num_layers, &model->stop_token};
	const char* model_int_keys[8] = {
		"hidden_size",	       "head_dim",   "intermediate_size", "num_attention_heads",
		"num_key_value_heads", "vocab_size", "num_hidden_layers", "eos_token_id"};

	float* model_floats[2] = {&model->rms_epsilon, &model->rope_theta};
	const char* model_float_keys[2] = {"rms_norm_eps", "rope_theta"};

	for (int i = 0; i < 8; i++) {
		cJSON* element = cJSON_GetObjectItemCaseSensitive(json, model_int_keys[i]);
		if (element == NULL) {
			cJSON_Delete(json);
			return 0;
		}
		*model_ints[i] = element->valueint;
	}

	for (int i = 0; i < 2; i++) {
		cJSON* element = cJSON_GetObjectItemCaseSensitive(json, model_float_keys[i]);
		if (element == NULL) {
			cJSON_Delete(json);
			return 0;
		}
		*model_floats[i] = (float)element->valuedouble;
	}

	cJSON_Delete(json);
	return 1;
}

#define ST_IO_BUF_BYTES (32ULL * 1024ULL * 1024ULL)

struct safetensors_data {
	int num_model_files;
	int* fds;
	size_t* file_sizes;
	uint64_t* header_sizes;
	cJSON* index;
	cJSON** headers;
	uint16_t* io_buf;
	size_t io_buf_bytes;
	uint8_t have_index;
};

static int pread_full(int fd, void* buf, size_t nbytes, off_t offset)
{
	uint8_t* p = (uint8_t*)buf;
	size_t done = 0;
	while (done < nbytes) {
		ssize_t r = pread(fd, p + done, nbytes - done, offset + (off_t)done);
		if (r <= 0) {
			if (r < 0 && errno == EINTR) {
				continue;
			}
			return 0;
		}
		done += (size_t)r;
	}
	return 1;
}

static int open_safetensors_file(const char* filepath, int* out_fd, size_t* out_sz,
				 uint64_t* out_hdr_sz, cJSON** out_hdr)
{
	int fd = open(filepath, O_RDONLY);
	if (fd < 0) {
		return 0;
	}
#ifdef F_NOCACHE
	/* Avoid flooding macOS Unified Buffer Cache with 7.5 GB of one-shot BF16 shards,
	 * keeping our 2.4 GB quantized weights uncompressed in physical RAM from Turn 1. */
	fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
	fcntl(fd, F_RDAHEAD, 1);
#endif
	struct stat st;
	if (fstat(fd, &st) != 0 || st.st_size < 16) {
		close(fd);
		return 0;
	}
	size_t sz = (size_t)st.st_size;

	uint64_t hdr_sz = 0;
	if (!pread_full(fd, &hdr_sz, sizeof(hdr_sz), 0) || hdr_sz == 0 || 8 + hdr_sz > sz) {
		close(fd);
		return 0;
	}

	char* hdr_buf = (char*)malloc((size_t)hdr_sz);
	if (hdr_buf == NULL) {
		close(fd);
		return 0;
	}
	if (!pread_full(fd, hdr_buf, (size_t)hdr_sz, 8)) {
		free(hdr_buf);
		close(fd);
		return 0;
	}

	cJSON* hdr = cJSON_ParseWithLength(hdr_buf, (size_t)hdr_sz);
	free(hdr_buf);
	if (hdr == NULL) {
		close(fd);
		return 0;
	}

	*out_fd = fd;
	*out_sz = sz;
	*out_hdr_sz = hdr_sz;
	*out_hdr = hdr;
	return 1;
}

static int locate_bf16_tensor_info(const struct safetensors_data* st, const char* name, int* out_fd,
				   off_t* out_offset, int* out_rows, int* out_cols)
{
	int file_num = 0;
	if (st->have_index) {
		cJSON* item = cJSON_GetObjectItemCaseSensitive(st->index, name);
		if (item == NULL) {
			return 0;
		}
		file_num = item->valueint;
	}

	cJSON* weight_def = cJSON_GetObjectItemCaseSensitive(st->headers[file_num], name);
	if (weight_def == NULL) {
		return 0;
	}

	cJSON* dtype = cJSON_GetObjectItemCaseSensitive(weight_def, "dtype");
	if (dtype == NULL || strcmp(dtype->valuestring, "BF16") != 0) {
		return 0;
	}

	cJSON* shape = cJSON_GetObjectItemCaseSensitive(weight_def, "shape");
	cJSON* data_offsets = cJSON_GetObjectItemCaseSensitive(weight_def, "data_offsets");
	int shape_len = cJSON_GetArraySize(shape);
	if (shape_len == 1) {
		*out_rows = shape->child->valueint;
		*out_cols = 1;
	} else if (shape_len == 2) {
		*out_rows = shape->child->valueint;
		*out_cols = shape->child->next->valueint;
	} else {
		return 0;
	}

	size_t start = (size_t)data_offsets->child->valuedouble + 8 + st->header_sizes[file_num];
	size_t end =
		(size_t)data_offsets->child->next->valuedouble + 8 + st->header_sizes[file_num];
	if (end > st->file_sizes[file_num] || end < start) {
		return 0;
	}

	*out_fd = st->fds[file_num];
	*out_offset = (off_t)start;
	return 1;
}

static float* load_f32_vec_from_st(const struct safetensors_data* st, const char* name)
{
	int fd = -1, rows = 0, cols = 0;
	off_t off = 0;
	if (!locate_bf16_tensor_info(st, name, &fd, &off, &rows, &cols)) {
		return NULL;
	}
	const int n = rows * cols;
	const size_t nbytes = (size_t)n * sizeof(uint16_t);
	uint16_t* raw = (nbytes <= st->io_buf_bytes) ? st->io_buf : (uint16_t*)malloc(nbytes);
	if (raw == NULL) {
		return NULL;
	}
	if (!pread_full(fd, raw, nbytes, off)) {
		if (raw != st->io_buf) {
			free(raw);
		}
		return NULL;
	}
	float* out = (float*)xaligned_alloc(64, sizeof(float) * (size_t)n);
	if (out != NULL) {
		for (int i = 0; i < n; i++) {
			out[i] = bf16tof(raw[i]);
		}
	}
	if (raw != st->io_buf) {
		free(raw);
	}
	return out;
}

static q4_matrix* load_q4_from_st(thread_pool* pl, const struct safetensors_data* st,
				  const char* name)
{
	int fd = -1, rows = 0, cols = 0;
	off_t off = 0;
	if (!locate_bf16_tensor_info(st, name, &fd, &off, &rows, &cols)) {
		return NULL;
	}
	q4_matrix* m = alloc_q4_matrix(rows, cols);
	if (m == NULL) {
		return NULL;
	}

	const size_t row_bytes = (size_t)cols * sizeof(uint16_t);
	int max_chunk_rows = (int)(st->io_buf_bytes / row_bytes);
	max_chunk_rows = (max_chunk_rows / 4) * 4;
	if (max_chunk_rows < 4) {
		max_chunk_rows = 4;
	}

	for (int r0 = 0; r0 < rows; r0 += max_chunk_rows) {
		int cr = rows - r0;
		if (cr > max_chunk_rows) {
			cr = max_chunk_rows;
		}
		const size_t nbytes = (size_t)cr * row_bytes;
		if (!pread_full(fd, st->io_buf, nbytes, off + (off_t)((size_t)r0 * row_bytes))) {
			destroy_q4_matrix(m);
			return NULL;
		}
		q4_quant_ctx ctx = {st->io_buf, m, r0, cr};
		pool_dispatch(pl, quantize_q4_bf16_worker, &ctx, (cr + 3) / 4, 16,
			      pl->prefill_threads);
	}
	return m;
}

static q8_matrix* load_q8_from_st(thread_pool* pl, const struct safetensors_data* st,
				  const char* name)
{
	int fd = -1, rows = 0, cols = 0;
	off_t off = 0;
	if (!locate_bf16_tensor_info(st, name, &fd, &off, &rows, &cols)) {
		return NULL;
	}
	q8_matrix* m = alloc_q8_matrix(rows, cols);
	if (m == NULL) {
		return NULL;
	}

	const size_t row_bytes = (size_t)cols * sizeof(uint16_t);
	int max_chunk_rows = (int)(st->io_buf_bytes / row_bytes);
	max_chunk_rows = (max_chunk_rows / 4) * 4;
	if (max_chunk_rows < 4) {
		max_chunk_rows = 4;
	}

	for (int r0 = 0; r0 < rows; r0 += max_chunk_rows) {
		int cr = rows - r0;
		if (cr > max_chunk_rows) {
			cr = max_chunk_rows;
		}
		const size_t nbytes = (size_t)cr * row_bytes;
		if (!pread_full(fd, st->io_buf, nbytes, off + (off_t)((size_t)r0 * row_bytes))) {
			destroy_q8_matrix(m);
			return NULL;
		}
		q8_quant_ctx ctx = {st->io_buf, m, r0, cr};
		pool_dispatch(pl, quantize_q8_bf16_worker, &ctx, (cr + 3) / 4, 64,
			      pl->prefill_threads);
	}
	return m;
}

static model* load_model_from_dir(const char* dirname, thread_pool* pl)
{
	my_errno = 0;
	uint8_t fail_flag = 0;

	char* config_filename = astrocat(dirname, CONFIG_FILENAME);
	char* model_filename = astrocat(dirname, MODEL_FILENAME);
	char* index_filename = astrocat(dirname, INDEX_FILENAME);
	if (config_filename == NULL || model_filename == NULL || index_filename == NULL) {
		free(config_filename);
		free(model_filename);
		free(index_filename);
		return NULL;
	}

	model* m = (model*)malloc(sizeof(struct model));
	if (m == NULL) {
		free(config_filename);
		free(model_filename);
		free(index_filename);
		return NULL;
	}
	init_model(m);

	if (!load_config_json(m, config_filename)) {
		my_errno = ENOENT;
		free(config_filename);
		free(model_filename);
		free(index_filename);
		free(m);
		return NULL;
	}

	m->layers = (model_layer*)calloc((size_t)m->num_layers, sizeof(model_layer));
	if (m->layers == NULL) {
		free(config_filename);
		free(model_filename);
		free(index_filename);
		free(m);
		return NULL;
	}

	struct safetensors_data st;
	memset(&st, 0, sizeof(st));

	off_t index_size = get_filesize(index_filename);
	off_t model_size = get_filesize(model_filename);
	if (model_size < 1 && index_size < 1) {
		my_errno = ENOENT;
		fail_flag = 1;
		goto fail;
	}

	st.have_index = (index_size > 0) ? 1 : 0;

	st.io_buf_bytes = ST_IO_BUF_BYTES;
	st.io_buf = (uint16_t*)xaligned_alloc(64, st.io_buf_bytes);
	if (st.io_buf == NULL) {
		fail_flag = 1;
		goto fail;
	}

	if (st.have_index) {
		cJSON* json = parse_json_file(index_filename);
		if (json == NULL) {
			fail_flag = 1;
			goto fail;
		}
		st.index = cJSON_DetachItemFromObjectCaseSensitive(json, "weight_map");
		cJSON_Delete(json);
		if (st.index == NULL) {
			fail_flag = 1;
			goto fail;
		}

		cJSON* item = st.index->child;
		while (item != NULL) {
			if (cJSON_IsString(item)) {
				int idx = st.num_model_files;
				int new_cnt = idx + 1;
				int* fds = (int*)realloc(st.fds, sizeof(int) * new_cnt);
				size_t* sizes =
					(size_t*)realloc(st.file_sizes, sizeof(size_t) * new_cnt);
				uint64_t* hsizes = (uint64_t*)realloc(st.header_sizes,
								      sizeof(uint64_t) * new_cnt);
				cJSON** hdrs =
					(cJSON**)realloc(st.headers, sizeof(cJSON*) * new_cnt);
				if (!fds || !sizes || !hsizes || !hdrs) {
					fail_flag = 1;
					goto fail;
				}
				st.fds = fds;
				st.file_sizes = sizes;
				st.header_sizes = hsizes;
				st.headers = hdrs;
				st.fds[idx] = -1;
				st.file_sizes[idx] = 0;
				st.header_sizes[idx] = 0;
				st.headers[idx] = NULL;
				st.num_model_files = new_cnt;

				char* filepath = astrocat(dirname, item->valuestring);
				int ok = (filepath != NULL)
					 && open_safetensors_file(
						 filepath, &st.fds[idx], &st.file_sizes[idx],
						 &st.header_sizes[idx], &st.headers[idx]);
				free(filepath);
				if (!ok) {
					fail_flag = 1;
					goto fail;
				}

				char* filename = strdup(item->valuestring);
				cJSON* cur = st.index->child;
				while (cur != NULL) {
					if (cJSON_IsString(cur)
					    && strcmp(filename, cur->valuestring) == 0) {
						char* key = strdup(cur->string);
						cJSON_ReplaceItemInObjectCaseSensitive(
							st.index, key, cJSON_CreateNumber(idx));
						free(key);
						cur = st.index->child;
						continue;
					}
					cur = cur->next;
				}
				free(filename);
				item = st.index->child;
				continue;
			}
			item = item->next;
		}
	} else {
		st.num_model_files = 1;
		st.fds = (int*)calloc(1, sizeof(int));
		st.file_sizes = (size_t*)calloc(1, sizeof(size_t));
		st.header_sizes = (uint64_t*)calloc(1, sizeof(uint64_t));
		st.headers = (cJSON**)calloc(1, sizeof(cJSON*));
		st.fds[0] = -1;
		if (!open_safetensors_file(model_filename, &st.fds[0], &st.file_sizes[0],
					   &st.header_sizes[0], &st.headers[0])) {
			fail_flag = 1;
			goto fail;
		}
	}

	/* Keep worker pool awake during parallel quantization */
	pool_set_active_spin(pl, pl->prefill_threads);

	m->embedding_vectors = load_q8_from_st(pl, &st, "model.embed_tokens.weight");
	m->final_norm = load_f32_vec_from_st(&st, "model.norm.weight");
	if (m->embedding_vectors == NULL || m->final_norm == NULL) {
		fail_flag = 1;
		goto fail;
	}

	for (int i = 0; i < m->num_layers; i++) {
		model_layer* layer = &m->layers[i];
		char name[128];

		snprintf(name, sizeof(name), "model.layers.%d.input_layernorm.weight", i);
		layer->input_norm = load_f32_vec_from_st(&st, name);
		snprintf(name, sizeof(name), "model.layers.%d.self_attn.q_proj.weight", i);
		layer->q = load_q4_from_st(pl, &st, name);
		snprintf(name, sizeof(name), "model.layers.%d.self_attn.k_proj.weight", i);
		layer->k = load_q4_from_st(pl, &st, name);
		snprintf(name, sizeof(name), "model.layers.%d.self_attn.v_proj.weight", i);
		layer->v = load_q4_from_st(pl, &st, name);
		snprintf(name, sizeof(name), "model.layers.%d.self_attn.q_norm.weight", i);
		layer->q_norm = load_f32_vec_from_st(&st, name);
		snprintf(name, sizeof(name), "model.layers.%d.self_attn.k_norm.weight", i);
		layer->k_norm = load_f32_vec_from_st(&st, name);
		snprintf(name, sizeof(name), "model.layers.%d.self_attn.o_proj.weight", i);
		layer->o = load_q4_from_st(pl, &st, name);
		snprintf(name, sizeof(name), "model.layers.%d.post_attention_layernorm.weight", i);
		layer->post_attention_norm = load_f32_vec_from_st(&st, name);
		snprintf(name, sizeof(name), "model.layers.%d.mlp.up_proj.weight", i);
		layer->up_proj = load_q4_from_st(pl, &st, name);
		snprintf(name, sizeof(name), "model.layers.%d.mlp.gate_proj.weight", i);
		layer->gate_proj = load_q4_from_st(pl, &st, name);
		snprintf(name, sizeof(name), "model.layers.%d.mlp.down_proj.weight", i);
		layer->down_proj = load_q4_from_st(pl, &st, name);

		printf(".");

		if (!layer->input_norm || !layer->q || !layer->k || !layer->v || !layer->q_norm
		    || !layer->k_norm || !layer->o || !layer->post_attention_norm || !layer->up_proj
		    || !layer->gate_proj || !layer->down_proj) {
			fail_flag = 1;
			goto fail;
		}
	}

fail:
	pool_sleep_all(pl);

	free(config_filename);
	free(model_filename);
	free(index_filename);

	for (int i = 0; i < st.num_model_files; i++) {
		if (st.fds && st.fds[i] >= 0) {
			close(st.fds[i]);
		}
		if (st.headers && st.headers[i] != NULL) {
			cJSON_Delete(st.headers[i]);
		}
	}
	free(st.io_buf);
	free(st.fds);
	free(st.file_sizes);
	free(st.header_sizes);
	free(st.headers);
	cJSON_Delete(st.index);

	if (fail_flag) {
		for (int i = 0; i < m->num_layers; i++) {
			model_layer* layer = &m->layers[i];
			free(layer->input_norm);
			destroy_q4_matrix(layer->q);
			destroy_q4_matrix(layer->k);
			destroy_q4_matrix(layer->v);
			free(layer->q_norm);
			free(layer->k_norm);
			destroy_q4_matrix(layer->o);
			free(layer->post_attention_norm);
			destroy_q4_matrix(layer->up_proj);
			destroy_q4_matrix(layer->gate_proj);
			destroy_q4_matrix(layer->down_proj);
		}
		free(m->layers);
		destroy_q8_matrix(m->embedding_vectors);
		free(m->final_norm);
		free(m);
		printf("fail!\n");
		return NULL;
	}

	return m;
}

/*
================================================================================
                                Inference Engine
================================================================================
*/

typedef struct {
	int id;
	float logit;
} logit_pair;

struct inf_workspace {
	int* token_buf;
	int num_tokens;
	int max_tokens;

	/* Single-token decode buffers */
	float* H;
	float* H_buf;
	float* Q;
	float* K_tmp;
	float* V_tmp;
	float* head_out_concat;
	float* logits;
	block_q8_0* x_q8;
	block_q8_dup* x_q8_dup;
	block_q8_dup* mlp_q8_dup;

	/* Batched prefill buffers (up to PREFILL_CHUNK tokens) */
	float* H_batch;
	float* H_norm_batch;
	float* Q_batch;
	float* K_batch;
	float* V_batch;
	float* attn_out_batch;
	float* mlp_batch;
	block_q8_pair* xp_batch;

	/* Per-thread attention score scratch: [max_threads * gqa * max_tokens] */
	float* attn_scores_scratch;

	/* Precomputed RoPE cos/sin tables: [max_tokens * (head_dim / 2)] */
	float* rope_cos;
	float* rope_sin;

	/* Contiguous FP16 KV cache per layer: [num_kv, max_tokens, head_dim] */
	q_fp16_t** k_cache;
	q_fp16_t** v_cache;

	logit_pair* logits_buffer;
	uint64_t xorshift_state;
	thread_pool* pool;
};

static inf_workspace* create_inference_workspace(model* m, int max_tokens, thread_pool* pl)
{
	const int hidden_dim = m->hidden_dim;
	const int head_dim = m->head_dim;
	const int num_q = m->num_q;
	const int num_kv = m->num_kv;
	const int mlp_dim = m->mlp_dim;
	const int num_layers = m->num_layers;
	const int q_dim = head_dim * num_q;
	const int kv_dim = head_dim * num_kv;
	const int gqa = num_q / num_kv;
	int max_k_dim = hidden_dim;
	if (q_dim > max_k_dim) {
		max_k_dim = q_dim;
	}
	if (mlp_dim > max_k_dim) {
		max_k_dim = mlp_dim;
	}
	const int max_nb = (max_k_dim + 31) / 32;

	inf_workspace* w = (inf_workspace*)calloc(1, sizeof(inf_workspace));
	if (w == NULL) {
		return NULL;
	}

	w->max_tokens = max_tokens;
	w->num_tokens = 0;
	w->xorshift_state = (uint64_t)time(NULL);
	w->pool = pl;

	w->token_buf = (int*)malloc(sizeof(int) * (size_t)max_tokens);
	w->H = (float*)xaligned_calloc(64, sizeof(float) * hidden_dim);
	w->H_buf = (float*)xaligned_calloc(64, sizeof(float) * hidden_dim);
	w->Q = (float*)xaligned_calloc(64, sizeof(float) * q_dim);
	w->K_tmp = (float*)xaligned_calloc(64, sizeof(float) * kv_dim);
	w->V_tmp = (float*)xaligned_calloc(64, sizeof(float) * kv_dim);
	w->head_out_concat = (float*)xaligned_calloc(64, sizeof(float) * q_dim);
	w->logits = (float*)xaligned_calloc(64, sizeof(float) * m->vocab_size);
	w->x_q8 = (block_q8_0*)xaligned_calloc(64, sizeof(block_q8_0) * max_nb);
	w->x_q8_dup = (block_q8_dup*)xaligned_calloc(64, sizeof(block_q8_dup) * max_nb);
	w->mlp_q8_dup = (block_q8_dup*)xaligned_calloc(64, sizeof(block_q8_dup) * max_nb);

	/* Pre-touch prefill scratch buffers with calloc to eliminate Turn-1 minor page faults */
	w->H_batch = (float*)xaligned_calloc(64, sizeof(float) * PREFILL_CHUNK * hidden_dim);
	w->H_norm_batch = (float*)xaligned_calloc(64, sizeof(float) * PREFILL_CHUNK * hidden_dim);
	w->Q_batch = (float*)xaligned_calloc(64, sizeof(float) * PREFILL_CHUNK * q_dim);
	w->K_batch = (float*)xaligned_calloc(64, sizeof(float) * PREFILL_CHUNK * kv_dim);
	w->V_batch = (float*)xaligned_calloc(64, sizeof(float) * PREFILL_CHUNK * kv_dim);
	w->attn_out_batch = (float*)xaligned_calloc(64, sizeof(float) * PREFILL_CHUNK * q_dim);
	w->mlp_batch = (float*)xaligned_calloc(64, sizeof(float) * PREFILL_CHUNK * mlp_dim);
	w->xp_batch = (block_q8_pair*)xaligned_calloc(64, sizeof(block_q8_pair)
								  * (PREFILL_CHUNK / 2) * max_nb);

	w->attn_scores_scratch = (float*)xaligned_calloc(64, sizeof(float) * (size_t)pl->max_threads
								     * gqa * max_tokens);

	const int half = head_dim / 2;
	w->rope_cos = (float*)xaligned_alloc(64, sizeof(float) * (size_t)max_tokens * half);
	w->rope_sin = (float*)xaligned_alloc(64, sizeof(float) * (size_t)max_tokens * half);

	w->logits_buffer = (logit_pair*)malloc(sizeof(logit_pair) * (size_t)m->vocab_size);

	w->k_cache = (q_fp16_t**)calloc((size_t)num_layers, sizeof(q_fp16_t*));
	w->v_cache = (q_fp16_t**)calloc((size_t)num_layers, sizeof(q_fp16_t*));

	if (!w->token_buf || !w->H || !w->H_buf || !w->Q || !w->K_tmp || !w->V_tmp
	    || !w->head_out_concat || !w->logits || !w->x_q8 || !w->x_q8_dup || !w->mlp_q8_dup
	    || !w->H_batch || !w->H_norm_batch || !w->Q_batch || !w->K_batch || !w->V_batch
	    || !w->attn_out_batch || !w->mlp_batch || !w->xp_batch || !w->attn_scores_scratch
	    || !w->rope_cos || !w->rope_sin || !w->logits_buffer || !w->k_cache || !w->v_cache) {
		return NULL;
	}

	const size_t kv_elems = (size_t)num_kv * (size_t)max_tokens * (size_t)head_dim;
	for (int i = 0; i < num_layers; i++) {
		w->k_cache[i] = (q_fp16_t*)xaligned_calloc(64, kv_elems * sizeof(q_fp16_t));
		w->v_cache[i] = (q_fp16_t*)xaligned_calloc(64, kv_elems * sizeof(q_fp16_t));
		if (w->k_cache[i] == NULL || w->v_cache[i] == NULL) {
			return NULL;
		}
	}

	/* Precompute RoPE frequencies and cos/sin tables once */
	float inv_freq[half];
	for (int i = 0; i < half; i++) {
		inv_freq[i] = powf(m->rope_theta, ((float)(-i * 2)) / (float)head_dim);
	}
	for (int pos = 0; pos < max_tokens; pos++) {
		float* cr = w->rope_cos + (size_t)pos * half;
		float* sr = w->rope_sin + (size_t)pos * half;
		for (int i = 0; i < half; i++) {
			float angle = (float)pos * inv_freq[i];
			cr[i] = cosf(angle);
			sr[i] = sinf(angle);
		}
	}

	return w;
}

/* Fused decode worker: QK-Norm + RoPE + FP16 KV store + GQA Attention + Online Q8_dup quant */
typedef struct {
	float* Q;
	float* K_tmp;
	const float* V_tmp;
	const float* q_norm;
	const float* k_norm;
	const float* cos_row;
	const float* sin_row;
	q_fp16_t* k_cache;
	q_fp16_t* v_cache;
	float* head_out;
	block_q8_dup* out_q8;
	float* scores_scratch;
	int num_kv;
	int gqa;
	int head_dim;
	int max_tokens;
	int pos;
	int seq_len;
	float eps;
	float scale;
	int direct_quant;
} decode_attn_ctx;

static void decode_attn_worker(void* arg, int s, int e, int tid)
{
	decode_attn_ctx* c = (decode_attn_ctx*)arg;
	const int gqa = c->gqa;
	const int head_dim = c->head_dim;
	const int max_tokens = c->max_tokens;
	const int group_dim = gqa * head_dim;
	float* scores = c->scores_scratch + (size_t)tid * gqa * max_tokens;

	for (int kv_h = s; kv_h < e; kv_h++) {
		const size_t kv_base = (size_t)kv_h * max_tokens * head_dim;
		const size_t q_off = (size_t)kv_h * group_dim;

		/* 1. QK-Norm + RoPE for this KV head and its GQA Q heads (hot in L1!) */
		float* kh = c->K_tmp + (size_t)kv_h * head_dim;
		rmsnorm_f32(kh, kh, c->k_norm, head_dim, c->eps);
		apply_rope_head(kh, c->cos_row, c->sin_row, head_dim);

		const size_t dst_off = kv_base + (size_t)c->pos * head_dim;
		store_f32_to_kv(c->k_cache + dst_off, kh, head_dim);
		store_f32_to_kv(c->v_cache + dst_off, c->V_tmp + (size_t)kv_h * head_dim, head_dim);

		for (int g = 0; g < gqa; g++) {
			float* qh = c->Q + q_off + (size_t)g * head_dim;
			rmsnorm_f32(qh, qh, c->q_norm, head_dim, c->eps);
			apply_rope_head(qh, c->cos_row, c->sin_row, head_dim);
		}

		/* 2. GQA attention */
		float* og = c->head_out + q_off;
		attention_gqa_group(c->Q + q_off, c->k_cache + kv_base, c->v_cache + kv_base, og,
				    scores, gqa, c->seq_len, head_dim, c->scale);

		/* 3. Online Q8_dup quantization in parallel while output is still in L1! */
		if (c->direct_quant) {
			quantize_f32_to_q8_dup(og, c->out_q8 + (size_t)kv_h * (group_dim / 32),
					       group_dim);
		}
	}
}

typedef struct {
	const float* Q_batch;
	const q_fp16_t* k_cache;
	const q_fp16_t* v_cache;
	float* attn_out_batch;
	float* scores_scratch;
	int B;
	int start_pos;
	int num_kv;
	int gqa;
	int head_dim;
	int q_dim;
	int max_tokens;
	float scale;
} prefill_attn_ctx;

static void prefill_attn_worker(void* arg, int s, int e, int tid)
{
	prefill_attn_ctx* c = (prefill_attn_ctx*)arg;
	const int num_kv = c->num_kv;
	const int gqa = c->gqa;
	const int head_dim = c->head_dim;
	const int max_tokens = c->max_tokens;
	const int q_dim = c->q_dim;
	float* scores = c->scores_scratch + (size_t)tid * gqa * max_tokens;

	for (int task = s; task < e; task++) {
		const int t = task / num_kv;
		const int kv_h = task % num_kv;
		const int seq_len = c->start_pos + t + 1;
		const size_t kv_off = (size_t)kv_h * max_tokens * head_dim;
		const size_t q_off = (size_t)t * q_dim + (size_t)kv_h * gqa * head_dim;
		attention_gqa_group(c->Q_batch + q_off, c->k_cache + kv_off, c->v_cache + kv_off,
				    c->attn_out_batch + q_off, scores, gqa, seq_len, head_dim,
				    c->scale);
	}
}

/* Prefill parallel QK-Norm + RoPE + KV Cache store */
typedef struct {
	float* Q_batch;
	float* K_batch;
	const float* V_batch;
	const float* q_norm;
	const float* k_norm;
	const float* rope_cos;
	const float* rope_sin;
	q_fp16_t* k_cache;
	q_fp16_t* v_cache;
	int start_pos;
	int num_q;
	int num_kv;
	int head_dim;
	int max_tokens;
	float eps;
} prefill_qk_ctx;

static void prefill_qk_worker(void* arg, int s, int e, int tid)
{
	(void)tid;
	prefill_qk_ctx* c = (prefill_qk_ctx*)arg;
	const int head_dim = c->head_dim;
	const int half = head_dim / 2;
	const int q_dim = c->num_q * head_dim;
	const int kv_dim = c->num_kv * head_dim;

	for (int t = s; t < e; t++) {
		const int pos = c->start_pos + t;
		const float* cos_row = c->rope_cos + (size_t)pos * half;
		const float* sin_row = c->rope_sin + (size_t)pos * half;
		float* qt = c->Q_batch + (size_t)t * q_dim;
		float* kt = c->K_batch + (size_t)t * kv_dim;
		const float* vt = c->V_batch + (size_t)t * kv_dim;

		for (int h = 0; h < c->num_q; h++) {
			float* qh = qt + (size_t)h * head_dim;
			rmsnorm_f32(qh, qh, c->q_norm, head_dim, c->eps);
			apply_rope_head(qh, cos_row, sin_row, head_dim);
		}
		for (int h = 0; h < c->num_kv; h++) {
			float* kh = kt + (size_t)h * head_dim;
			rmsnorm_f32(kh, kh, c->k_norm, head_dim, c->eps);
			apply_rope_head(kh, cos_row, sin_row, head_dim);

			const size_t dst_off = ((size_t)h * c->max_tokens + (size_t)pos) * head_dim;
			store_f32_to_kv(c->k_cache + dst_off, kh, head_dim);
			store_f32_to_kv(c->v_cache + dst_off, vt + (size_t)h * head_dim, head_dim);
		}
	}
}

/* Comparison for sorting top-k logits descending */
static int compare_logits(const void* p1, const void* p2)
{
	const logit_pair* a = (const logit_pair*)p1;
	const logit_pair* b = (const logit_pair*)p2;
	if (a->logit > b->logit) {
		return -1;
	}
	if (a->logit < b->logit) {
		return 1;
	}
	return 0;
}

/* Single-pass Top-K + Top-P + Min-P sampler */
static int sample_logits(model* m, inf_workspace* w, float* logits)
{
	const int n = m->vocab_size;

	/* Apply repetition penalty */
	int start_idx =
		(w->num_tokens > m->penalty_window) ? (w->num_tokens - m->penalty_window) : 0;
	for (int i = start_idx; i < w->num_tokens; i++) {
		float* l = &logits[w->token_buf[i]];
		if (*l > 0.0f) {
			*l /= m->rep_penalty;
		} else if (*l < 0.0f) {
			*l *= m->rep_penalty;
		}
	}

	/* Greedy argmax if temperature == 0 */
	if (m->temperature <= 0.0f) {
		int best = 0;
		float best_v = logits[0];
		for (int i = 1; i < n; i++) {
			if (logits[i] > best_v) {
				best_v = logits[i];
				best = i;
			}
		}
		return best;
	}

	const float inv_temp = 1.0f / m->temperature;
	int k = m->top_k;
	if (k > n) {
		k = n;
	}
	if (k < 1) {
		k = 1;
	}

	/* Single-pass top-k selection (scans vocab ONCE instead of k times) */
	logit_pair* top = w->logits_buffer;
	float min_v = FLT_MAX;
	int min_idx = 0;

	for (int i = 0; i < k; i++) {
		float v = logits[i] * inv_temp;
		top[i].id = i;
		top[i].logit = v;
		if (v < min_v) {
			min_v = v;
			min_idx = i;
		}
	}

	for (int i = k; i < n; i++) {
		float v = logits[i] * inv_temp;
		if (v > min_v) {
			top[min_idx].id = i;
			top[min_idx].logit = v;
			float new_min = top[0].logit;
			int new_idx = 0;
			for (int j = 1; j < k; j++) {
				if (top[j].logit < new_min) {
					new_min = top[j].logit;
					new_idx = j;
				}
			}
			min_v = new_min;
			min_idx = new_idx;
		}
	}

	qsort(top, (size_t)k, sizeof(logit_pair), compare_logits);

	/* Softmax over top-k */
	float probs[k];
	float max_l = top[0].logit;
	double sum = 0.0;
	for (int i = 0; i < k; i++) {
		probs[i] = expf(top[i].logit - max_l);
		sum += (double)probs[i];
	}
	float inv_sum = (float)(1.0 / sum);
	for (int i = 0; i < k; i++) {
		probs[i] *= inv_sum;
	}

	/* Top-p cutoff */
	double mass = 0.0;
	int kept = 0;
	for (kept = 0; kept < k && mass < (double)m->top_p; kept++) {
		mass += (double)probs[kept];
	}
	if (kept == 0) {
		kept = 1;
	}

	/* Renormalize */
	sum = 0.0;
	for (int i = 0; i < kept; i++) {
		sum += (double)probs[i];
	}
	inv_sum = (float)(1.0 / sum);
	for (int i = 0; i < kept; i++) {
		probs[i] *= inv_sum;
	}

	/* Min-p cutoff */
	double p_cut = (double)probs[0] * (double)m->min_p;
	int last = kept - 1;
	while (last > 0 && (double)probs[last] < p_cut) {
		last--;
	}
	kept = last + 1;

	/* Renormalize again */
	sum = 0.0;
	for (int i = 0; i < kept; i++) {
		sum += (double)probs[i];
	}
	inv_sum = (float)(1.0 / sum);
	for (int i = 0; i < kept; i++) {
		probs[i] *= inv_sum;
	}

	uint64_t random_int = xorshift64(&w->xorshift_state);
	double r = (double)random_int / (double)0xFFFFFFFFFFFFFFFFULL;
	if (r > 0.9999999999) {
		r = 0.9999999999;
	}
	if (r < 0.0000000001) {
		r = 0.0000000001;
	}

	mass = 0.0;
	int chosen = 0;
	while (chosen < kept && mass < r) {
		mass += (double)probs[chosen];
		chosen++;
	}
	if (chosen > 0) {
		chosen--;
	}
	return top[chosen].id;
}

/* Final RMSNorm + LM Head Q8_0 GEMV + Sampling */
static int compute_logits_and_sample(model* m, inf_workspace* w)
{
	thread_pool* pl = w->pool;
	rmsnorm_f32(w->H, w->H, m->final_norm, m->hidden_dim, m->rms_epsilon);
	quantize_f32_to_q8_0(w->H, w->x_q8, m->hidden_dim);

	gemv_q8_ctx lctx = {m->embedding_vectors, w->x_q8, w->logits};
	pool_dispatch(pl, gemv_q8_worker, &lctx, m->embedding_vectors->n_quads, 128,
		      pl->decode_threads);

	return sample_logits(m, w, w->logits);
}

/* Single-token decode forward pass */
static int decode_token(model* m, inf_workspace* w, int token, uint8_t generate_token)
{
	const int hidden_dim = m->hidden_dim;
	const int head_dim = m->head_dim;
	const int num_q = m->num_q;
	const int num_kv = m->num_kv;
	const int mlp_dim = m->mlp_dim;
	const int num_layers = m->num_layers;
	const int q_dim = head_dim * num_q;
	const int gqa = num_q / num_kv;
	const int direct_attn_quant = ((gqa * head_dim) % 32 == 0);
	const int mlp_blocks = (mlp_dim + 31) / 32;
	const float attn_scale = 1.0f / sqrtf((float)head_dim);
	thread_pool* pl = w->pool;
	const int nt = pl->decode_threads;

	if (w->num_tokens >= w->max_tokens) {
		return -1;
	}

	const int pos = w->num_tokens;
	w->token_buf[pos] = token;
	w->num_tokens = pos + 1;
	const int seq_len = w->num_tokens;

	q8_embedding_lookup(m->embedding_vectors, token, w->H);

	const int half = head_dim / 2;
	const float* cos_row = w->rope_cos + (size_t)pos * half;
	const float* sin_row = w->rope_sin + (size_t)pos * half;

	for (int l = 0; l < num_layers; l++) {
		model_layer* layer = &m->layers[l];

		/* 1. Pre-attn RMSNorm + Q8_dup activation quant */
		rmsnorm_f32(w->H_buf, w->H, layer->input_norm, hidden_dim, m->rms_epsilon);
		quantize_f32_to_q8_dup(w->H_buf, w->x_q8_dup, hidden_dim);

		/* 2. Fused QKV projection (1 dispatch) */
		gemv_qkv_ctx qkv_ctx = {layer->q, layer->k, layer->v, w->x_q8_dup,
					w->Q,	  w->K_tmp, w->V_tmp};
		const int total_qkv_quads =
			layer->q->n_quads + layer->k->n_quads + layer->v->n_quads;
		pool_dispatch(pl, gemv_qkv_worker, &qkv_ctx, total_qkv_quads, 16, nt);

		/* 3. Fused QK-Norm + RoPE + FP16 KV Store + GQA Attention + Online Q8_dup quant */
		decode_attn_ctx actx = {w->Q,
					w->K_tmp,
					w->V_tmp,
					layer->q_norm,
					layer->k_norm,
					cos_row,
					sin_row,
					w->k_cache[l],
					w->v_cache[l],
					w->head_out_concat,
					w->x_q8_dup,
					w->attn_scores_scratch,
					num_kv,
					gqa,
					head_dim,
					w->max_tokens,
					pos,
					seq_len,
					m->rms_epsilon,
					attn_scale,
					direct_attn_quant};
		pool_dispatch(pl, decode_attn_worker, &actx, num_kv, 1, nt);
		if (!direct_attn_quant) {
			quantize_f32_to_q8_dup(w->head_out_concat, w->x_q8_dup, q_dim);
		}

		/* 4. O-proj + fused residual add into H */
		gemv_q4_ctx octx = {layer->o, w->x_q8_dup, w->H, 1};
		pool_dispatch(pl, gemv_q4_worker, &octx, layer->o->n_quads, 16, nt);

		/* 5. Post-attn RMSNorm + fused dual-read Up/Gate/SwiGLU + Online Q8_dup quant */
		rmsnorm_f32(w->H_buf, w->H, layer->post_attention_norm, hidden_dim, m->rms_epsilon);
		quantize_f32_to_q8_dup(w->H_buf, w->x_q8_dup, hidden_dim);
		gemv_swiglu_quant_ctx sctx = {layer->up_proj, layer->gate_proj, w->x_q8_dup,
					      w->mlp_q8_dup};
		pool_dispatch(pl, gemv_swiglu_quant_worker, &sctx, mlp_blocks, 2, nt);

		/* 6. Down-proj + fused residual add into H */
		gemv_q4_ctx dctx = {layer->down_proj, w->mlp_q8_dup, w->H, 1};
		pool_dispatch(pl, gemv_q4_worker, &dctx, layer->down_proj->n_quads, 16, nt);
	}

	if (!generate_token) {
		return 0;
	}

	return compute_logits_and_sample(m, w);
}

/* Batched prefill for a chunk of B tokens (1 <= B <= PREFILL_CHUNK) */
static void prefill_chunk(model* m, inf_workspace* w, const int* tokens, int B)
{
	if (B == 1) {
		decode_token(m, w, tokens[0], 0);
		return;
	}

	const int hidden_dim = m->hidden_dim;
	const int head_dim = m->head_dim;
	const int num_q = m->num_q;
	const int num_kv = m->num_kv;
	const int mlp_dim = m->mlp_dim;
	const int num_layers = m->num_layers;
	const int q_dim = head_dim * num_q;
	const int gqa = num_q / num_kv;
	const float attn_scale = 1.0f / sqrtf((float)head_dim);
	thread_pool* pl = w->pool;
	const int nt = pl->prefill_threads;
	const int start_pos = w->num_tokens;

	for (int t = 0; t < B; t++) {
		w->token_buf[start_pos + t] = tokens[t];
		q8_embedding_lookup(m->embedding_vectors, tokens[t],
				    w->H_batch + (size_t)t * hidden_dim);
	}
	w->num_tokens = start_pos + B;

	for (int l = 0; l < num_layers; l++) {
		model_layer* layer = &m->layers[l];

		/* 1. Parallel Pre-attn RMSNorm + Q8_0 pair quantization */
		quantize_f32_batch_parallel(pl, w->H_batch, w->H_norm_batch, layer->input_norm,
					    m->rms_epsilon, w->xp_batch, B, hidden_dim, nt);

		/* 2. Fused QKV GEMM */
		gemm_qkv_ctx qkv_ctx = {layer->q,   layer->k,	layer->v,   w->xp_batch,
					w->Q_batch, w->K_batch, w->V_batch, B};
		const int total_qkv_quads =
			layer->q->n_quads + layer->k->n_quads + layer->v->n_quads;
		pool_dispatch(pl, gemm_qkv_worker, &qkv_ctx, total_qkv_quads, 8, nt);

		/* 3. Parallel QK-Norm + RoPE + KV Cache store */
		prefill_qk_ctx qk_ctx = {w->Q_batch,	w->K_batch,    w->V_batch,    layer->q_norm,
					 layer->k_norm, w->rope_cos,   w->rope_sin,   w->k_cache[l],
					 w->v_cache[l], start_pos,     num_q,	      num_kv,
					 head_dim,	w->max_tokens, m->rms_epsilon};
		pool_dispatch(pl, prefill_qk_worker, &qk_ctx, B, 2, nt);

		/* 4. Causal GQA-grouped attention across (B * num_kv) tasks */
		prefill_attn_ctx actx = {w->Q_batch,
					 w->k_cache[l],
					 w->v_cache[l],
					 w->attn_out_batch,
					 w->attn_scores_scratch,
					 B,
					 start_pos,
					 num_kv,
					 gqa,
					 head_dim,
					 q_dim,
					 w->max_tokens,
					 attn_scale};
		pool_dispatch(pl, prefill_attn_worker, &actx, B * num_kv, 1, nt);

		/* 5. Parallel O-proj activation quant + GEMM + residual add into H_batch */
		quantize_f32_batch_parallel(pl, w->attn_out_batch, NULL, NULL, 0.0f, w->xp_batch, B,
					    q_dim, nt);
		gemm_q4_ctx octx = {layer->o, w->xp_batch, w->H_batch, B, 1};
		pool_dispatch(pl, gemm_q4_worker, &octx, layer->o->n_quads, 8, nt);

		/* 6. Parallel Post-attn RMSNorm + quant + fused Up/Gate/SwiGLU GEMM */
		quantize_f32_batch_parallel(pl, w->H_batch, w->H_norm_batch,
					    layer->post_attention_norm, m->rms_epsilon, w->xp_batch,
					    B, hidden_dim, nt);
		gemm_swiglu_ctx sctx = {layer->up_proj, layer->gate_proj, w->xp_batch, w->mlp_batch,
					B};
		pool_dispatch(pl, gemm_swiglu_worker, &sctx, layer->up_proj->n_quads, 8, nt);

		/* 7. Parallel MLP quant + Down-proj GEMM + residual add into H_batch */
		quantize_f32_batch_parallel(pl, w->mlp_batch, NULL, NULL, 0.0f, w->xp_batch, B,
					    mlp_dim, nt);
		gemm_q4_ctx dctx = {layer->down_proj, w->xp_batch, w->H_batch, B, 1};
		pool_dispatch(pl, gemm_q4_worker, &dctx, layer->down_proj->n_quads, 8, nt);
	}

	/* Keep final token's hidden state in w->H for immediate LM head sampling */
	memcpy(w->H, w->H_batch + (size_t)(B - 1) * hidden_dim, sizeof(float) * hidden_dim);
}

/* Prefill all prompt tokens in chunks and sample the 1st output token (no redundant last pass!) */
static int prefill_and_sample(model* m, inf_workspace* w, const int* prompt_tokens, int n_tokens)
{
	if (n_tokens <= 0) {
		return -1;
	}
	if (w->num_tokens + n_tokens > w->max_tokens) {
		return -1;
	}

	thread_pool* pl = w->pool;
	if (n_tokens > 1) {
		pool_set_active_spin(pl, pl->prefill_threads);
	} else {
		pool_set_active_spin(pl, pl->decode_threads);
	}

	int done = 0;
	while (done < n_tokens) {
		int chunk = n_tokens - done;
		if (chunk > PREFILL_CHUNK) {
			chunk = PREFILL_CHUNK;
		}
		prefill_chunk(m, w, prompt_tokens + done, chunk);
		done += chunk;
		if (done < n_tokens) {
			printf("\e[2K\e[90mProcessing prompt tokens %d/%d\r\e[0m", done, n_tokens);
		}
	}

	/* Switch to optimal decode thread count for LM head & subsequent decode tokens */
	pool_set_active_spin(pl, pl->decode_threads);
	return compute_logits_and_sample(m, w);
}

/*
================================================================================
                               Terminal & CLI UI
================================================================================
*/

static struct termios termios_org;
static int termios_saved = 0;

static void reset_term(void)
{
	if (termios_saved) {
		tcsetattr(STDIN_FILENO, TCSAFLUSH, &termios_org);
	}
}

static void sigint_handler(int sig)
{
	(void)sig;
	reset_term();
	_exit(130);
}

static void term_rawmode(void)
{
	if (tcgetattr(STDIN_FILENO, &termios_org) == 0) {
		termios_saved = 1;
		struct termios termios_new = termios_org;
		termios_new.c_lflag &= ~(ECHO | ICANON | ISIG);
		tcsetattr(STDIN_FILENO, TCSAFLUSH, &termios_new);
		atexit(reset_term);
	}
	signal(SIGINT, sigint_handler);
}

static int handleCLI(char linebuf[], int lbsize, char* prompt, char** history, int histsize)
{
	int ptr = 0, chars_entered = 0, histptr = 0;

	fputs(prompt, stdout);
	linebuf[0] = '\0';
	while (1) {
		int ci = getchar();
		if (ci == EOF) {
			if (feof(stdin)) {
				return 0;
			}
			clearerr(stdin);
			continue;
		}
		char c = (char)ci;

		/* Ctrl-C: exit cleanly */
		if (c == 0x03) {
			reset_term();
			_exit(130);
		}

		/* Enter */
		if (c == '\n' || c == '\r') {
			putchar('\n');
			if (history != NULL && strlen(linebuf) > 0) {
				for (int i = histsize - 2; i >= 1; i--) {
					memcpy(history[i + 1], history[i], lbsize);
				}
				memcpy(history[1], linebuf, lbsize);
			}
			return 1;
		}

		/* Escape sequence (arrow keys) */
		else if (c == '\e') {
			int c2 = getchar();
			if (c2 == EOF) {
				continue;
			}
			if (c2 == '[') {
				int c3 = getchar();
				if (c3 == EOF) {
					continue;
				}
				switch (c3) {
					case 'C':
						if (linebuf[ptr] != '\0') {
							ptr++;
							printf("\e[C");
						}
						break;
					case 'D':
						if (ptr > 0) {
							ptr--;
							printf("\e[D");
						}
						break;
					case 'A':
						if (history == NULL) {
							break;
						}
						if (histptr < histsize - 1
						    && strlen(history[histptr + 1]) > 0) {
							if (histptr == 0) {
								memcpy(history[0], linebuf, lbsize);
							}
							histptr++;
							memcpy(linebuf, history[histptr], lbsize);
							printf("\e[2K\e[1G%s%s", prompt, linebuf);
							chars_entered = ptr = (int)strlen(linebuf);
						}
						break;
					case 'B':
						if (history == NULL) {
							break;
						}
						if (histptr > 0) {
							histptr--;
							memcpy(linebuf, history[histptr], lbsize);
							printf("\e[2K\e[1G%s%s", prompt, linebuf);
							chars_entered = ptr = (int)strlen(linebuf);
						}
						break;
				}
			} else {
				ungetc(c2, stdin);
			}
		}

		/* Printing character or UTF-8 multibyte character */
		else if ((isprint((unsigned char)c) || ((unsigned char)c >= 0x80))
			 && chars_entered < (lbsize - 1)) {
			for (int i = chars_entered + 1; i > ptr; i--) {
				linebuf[i] = linebuf[i - 1];
			}
			linebuf[ptr] = c;
			ptr++;
			chars_entered++;

			if (linebuf[ptr] == '\0') {
				fputc(c, stdout);
			} else {
				fputs("\e[K", stdout);
				int i = ptr - 1, numchars = 0;
				while (linebuf[i] != '\0') {
					fputc(linebuf[i++], stdout);
					numchars++;
				}
				numchars--;
				if (numchars > 0) {
					printf("\e[%dD", numchars);
				}
			}
		}

		/* Backspace */
		else if ((c == 127 || c == 8) && ptr > 0) {
			for (int i = ptr; i <= chars_entered; i++) {
				linebuf[i - 1] = linebuf[i];
			}
			ptr--;
			chars_entered--;

			fputs("\e[D\e[K", stdout);
			int i = ptr, numchars = 0;
			while (linebuf[i] != '\0') {
				fputc(linebuf[i++], stdout);
				numchars++;
			}
			if (numchars > 0) {
				printf("\e[%dD", numchars);
			}
		}
	}
}

static void print_help(char* progname)
{
	printf("Usage: %s [options] <model dir>\n", progname);
	printf("\nOptions must come before the model dir\n");
	printf("\nGeneral options:\n");
	printf("    -h  --help   - Show this text\n");
	printf("    -c <int>     - Set context length in tokens\n");
	printf("    -t <int>     - Set worker thread count (default: auto)\n");
	printf("\nSampler parameter overrides:\n");
	printf("    -T <float>   - Set temperature\n");
	printf("    -P <float>   - Set top-p\n");
	printf("    -p <float>   - Set min-p\n");
	printf("    -k <int>     - Set top-k\n");
	printf("    -r <float>   - Set repetition penalty multiplier\n");
	printf("    -w <int>     - Set repetition penalty window length\n");
	printf("    -s <int>     - Set RNG seed manually for reproducible outputs\n");
	printf("\nThe following commands are available from the chat prompt:\n");
	printf("/clear  - Clear the context and start over\n");
	printf("/free   - Show the remaining free space in the context\n");
	printf("/dumpcx - Dump all tokens currently in context (for testing/debugging)\n");
	printf("/params - Print the current sampler parameters\n");
}

static void print_sampler_parameters(model* m)
{
	printf("Sampler parameters:\n");
	printf("temp:   %f\n", m->temperature);
	printf("top-k:  %d\n", m->top_k);
	printf("top-p:  %f\n", m->top_p);
	printf("min-p:  %f\n", m->min_p);
	printf("rep-penalty:  %f\n", m->rep_penalty);
	printf("rep-window:   %d\n", m->penalty_window);
}

static uint8_t is_valid_float(char* str)
{
	int len = (int)strlen(str);
	if (len == 0) {
		return 0;
	}
	int ptr = 0;
	uint8_t have_decimal_point = 0;
	uint8_t have_minus_sign = 0;
	while (ptr < len) {
		char c = str[ptr];
		if (ptr == 0) {
			if ((c != '-' && !isdigit((unsigned char)c)) || (c == '-' && len == 1)) {
				return 0;
			}
			if (c == '-') {
				have_minus_sign = 1;
			}
		} else {
			if (c == '.') {
				if (have_decimal_point || ptr == (len - 1)
				    || (have_minus_sign && ptr == 1)) {
					return 0;
				}
				have_decimal_point = 1;
			} else if (!isdigit((unsigned char)c)) {
				return 0;
			}
		}
		ptr++;
	}
	return 1;
}

static uint8_t is_valid_int(char* str)
{
	int len = (int)strlen(str);
	if (len == 0) {
		return 0;
	}
	for (int ptr = 0; ptr < len; ptr++) {
		char c = str[ptr];
		if (ptr == 0) {
			if ((c != '-' && !isdigit((unsigned char)c)) || (c == '-' && len == 1)) {
				return 0;
			}
		} else if (!isdigit((unsigned char)c)) {
			return 0;
		}
	}
	return 1;
}

int main(int argc, char** argv)
{
	if (argc < 2) {
		print_help(argv[0]);
		return 0;
	}

	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--help") == 0) {
			print_help(argv[0]);
			return 0;
		}
	}

	float temperature = 0.7f;
	float top_p = 0.8f;
	float min_p = 0.0f;
	int top_k = 20;
	float rep_penalty = 1.1f;
	int penalty_window = 128;
	int context_length = 2000;
	int user_threads = 0;
	long int seed = -1;

	extern char* optarg;
	extern int optind;
	extern int optopt;
	extern int opterr;
	opterr = 0;
	int option;
	while ((option = getopt(argc, argv, "hT:P:p:k:r:w:s:c:t:")) != -1) {
		if (option == '?') {
			printf("Unknown option '-%c', please try --help\n", optopt);
			return 0;
		}
		if (option == 'h') {
			print_help(argv[0]);
			return 0;
		}
		if (strchr("TPpr", option) != NULL) {
			if (!is_valid_float(optarg)) {
				printf("-%c: '%s' is not a valid floating-point number!\n", option,
				       optarg);
				return 0;
			}
		}
		if (strchr("kwsct", option) != NULL) {
			if (!is_valid_int(optarg)) {
				printf("-%c: '%s' is not a valid integer!\n", option, optarg);
				return 0;
			}
		}

		switch (option) {
#define range_err                                                                                  \
	printf("-%c: value out of range!\n", option);                                              \
	return 0
			case 'T':
				temperature = (float)atof(optarg);
				if (temperature < 0.0f) {
					range_err;
				}
				break;
			case 'P':
				top_p = (float)atof(optarg);
				if (top_p < 0.0f || top_p > 1.0f) {
					range_err;
				}
				break;
			case 'p':
				min_p = (float)atof(optarg);
				if (min_p < 0.0f || min_p > 1.0f) {
					range_err;
				}
				break;
			case 'r':
				rep_penalty = (float)atof(optarg);
				if (rep_penalty <= 0.0f) {
					range_err;
				}
				break;
			case 'k':
				top_k = atoi(optarg);
				if (top_k < 1) {
					range_err;
				}
				break;
			case 'w':
				penalty_window = atoi(optarg);
				if (penalty_window < 1) {
					range_err;
				}
				break;
			case 's':
				seed = atol(optarg);
				if (seed < 1) {
					range_err;
				}
				break;
			case 'c':
				context_length = atoi(optarg);
				if (context_length < 5) {
					range_err;
				}
				break;
			case 't':
				user_threads = atoi(optarg);
				if (user_threads < 1) {
					range_err;
				}
				break;
#undef range_err
		}
	}

	if (argv[optind] == NULL) {
		printf("No model dir!\nTry --help\n");
		return 0;
	}

	term_rawmode();
	setbuf(stdout, NULL);

	char* model_dir = argv[optind];
	if (model_dir[strlen(model_dir) - 1] != '/') {
		model_dir = astrocat(model_dir, "/");
		if (model_dir == NULL) {
			printf("Malloc failed!\n");
			return 0;
		}
	}

	thread_pool* pl = pool_create(user_threads);
	if (pl == NULL) {
		printf("Failed to initialize thread pool!\n");
		return 1;
	}

	double t_load0 = now_sec();
	printf("Loading model weights...");
	model* m = load_model_from_dir(model_dir, pl);
	if (m == NULL) {
		printf("\nFailed to load model!\n");
		if (my_errno == ENOENT) {
			printf("There does not appear to be any model in the given dir\n");
		}
		pool_destroy(pl);
		return 0;
	}

	inf_workspace* w = create_inference_workspace(m, context_length, pl);
	if (w == NULL) {
		printf("Failed to allocate memory for context!\n");
		pool_destroy(pl);
		return 1;
	}

	m->temperature = temperature;
	m->top_p = top_p;
	m->min_p = min_p;
	m->top_k = top_k;
	m->rep_penalty = rep_penalty;
	m->penalty_window = penalty_window;

	if (seed != -1) {
		w->xorshift_state = (uint64_t)seed;
	}

	char* tokenizer_filename = astrocat(model_dir, TOKENIZER_FILENAME);
	if (tokenizer_filename == NULL) {
		printf("Malloc failed!\n");
		pool_destroy(pl);
		return 0;
	}

	cJSON* tokenizer_json = parse_json_file(tokenizer_filename);
	if (tokenizer_json == NULL) {
		printf("Unable to load tokenizer.json!\n");
		pool_destroy(pl);
		return 0;
	}

	cJSON* tokenizer_model_json = cJSON_GetObjectItemCaseSensitive(tokenizer_json, "model");
	cJSON* vocab_json = cJSON_GetObjectItemCaseSensitive(tokenizer_model_json, "vocab");

	char** vocab_strings = (char**)calloc((size_t)m->vocab_size, sizeof(char*));
	cJSON* vocab_element = NULL;
	cJSON_ArrayForEach(vocab_element, vocab_json)
	{
		if (vocab_element->valueint >= 0 && vocab_element->valueint < m->vocab_size) {
			vocab_strings[vocab_element->valueint] = vocab_element->string;
		}
	}

	int* byte_to_token = create_byte_to_token_table(vocab_strings, m->vocab_size);
	if (byte_to_token == NULL) {
		printf("Byte -> token table creation failed!\n");
		pool_destroy(pl);
		return 1;
	}

	struct merge_rules* merges = create_merge_rules_struct(
		cJSON_GetObjectItemCaseSensitive(tokenizer_model_json, "merges"), vocab_strings,
		m->vocab_size);
	if (merges == NULL) {
		printf("Merge load failed!\n");
		pool_destroy(pl);
		return 1;
	}

	double t_load1 = now_sec();
	printf("done! (%.2f s, threads: %d decode / %d prefill)\n", t_load1 - t_load0,
	       pl->decode_threads, pl->prefill_threads);

	print_sampler_parameters(m);

	char* linebuf = (char*)malloc(sizeof(char) * INPUT_BUFFER_SIZE);
	if (linebuf == NULL) {
		printf("Failed to allocate input buffer!\n");
		pool_destroy(pl);
		return 1;
	}

	int num_prompt_chunks = 4;
	int* prompt_chunks[4] = {NULL, NULL, NULL, NULL};

	int user_turn_start[] = {198, 151644, 872, 198, -1};
	int user_turn_end_and_assistant_turn_start[] = {151645, 198, 151644, 77091, 198, -1};
	int explicitly_disable_thinking[] = {151667, 271, 151668, 271, -1};

	int user_input_index = 1;
	prompt_chunks[0] = user_turn_start;
	prompt_chunks[1] = NULL;
	prompt_chunks[2] = user_turn_end_and_assistant_turn_start;
	prompt_chunks[3] = explicitly_disable_thinking;

	printf("\nUse Ctrl-K to stop generation, and Ctrl-C to exit\n\n");
	while (1) {
		if (!handleCLI(linebuf, INPUT_BUFFER_SIZE, ">>> ", NULL, 0)) {
			break;
		}

		if (strlen(linebuf) == 0) {
			continue;
		}

		if (strcmp(linebuf, "/clear") == 0) {
			w->num_tokens = 0;
			printf("Context cleared\n");
			continue;
		} else if (strcmp(linebuf, "/free") == 0) {
			printf("Context is %d/%d tokens full\n", w->num_tokens, w->max_tokens);
			continue;
		} else if (strcmp(linebuf, "/dumpcx") == 0) {
			if (w->num_tokens > 0) {
				for (int i = 0; i < w->num_tokens; i++) {
					int token = w->token_buf[i];
					if (vocab_strings[token] != NULL) {
						printf("%d: %s\n", token, vocab_strings[token]);
					} else {
						printf("%d: \e[90m<unprintable>\e[0m\n", token);
					}
				}
			} else {
				printf("Context empty\n");
			}
			continue;
		} else if (strcmp(linebuf, "/params") == 0) {
			print_sampler_parameters(m);
			continue;
		}

		/* Start timing for TTFT right before tokenization & prefill */
		double t_infer_start = now_sec();

		int* tokens = tokenize_string((const unsigned char*)linebuf, merges, byte_to_token);
		if (tokens == NULL) {
			printf("Failed to tokenize input string!\n");
			continue;
		}
		prompt_chunks[user_input_index] = tokens;

		int num_tokens_in_prompt = 0;
		for (int c_idx = 0; c_idx < num_prompt_chunks; c_idx++) {
			int* chunk = prompt_chunks[c_idx];
			if (chunk == NULL) {
				continue;
			}
			for (int i = 0; chunk[i] != -1; i++) {
				num_tokens_in_prompt++;
			}
		}

		if (w->num_tokens + num_tokens_in_prompt > w->max_tokens) {
			free(tokens);
			prompt_chunks[user_input_index] = NULL;
			printf("Context full!\n");
			continue;
		}

		int* flat_prompt = (int*)malloc(sizeof(int) * (size_t)num_tokens_in_prompt);
		if (flat_prompt == NULL) {
			free(tokens);
			prompt_chunks[user_input_index] = NULL;
			printf("Malloc failed!\n");
			continue;
		}
		int p_pos = 0;
		for (int c_idx = 0; c_idx < num_prompt_chunks; c_idx++) {
			int* chunk = prompt_chunks[c_idx];
			if (chunk == NULL) {
				continue;
			}
			for (int i = 0; chunk[i] != -1; i++) {
				flat_prompt[p_pos++] = chunk[i];
			}
		}

		printf("\e[2K\e[90mProcessing prompt (%d tokens)...\r\e[0m", num_tokens_in_prompt);

		/* Batched prefill + sample first generated token */
		int current_token = prefill_and_sample(m, w, flat_prompt, num_tokens_in_prompt);
		double t_first_token = now_sec();
		free(flat_prompt);

		printf("\e[2K\n");

		int old_stdin_flags = fcntl(STDIN_FILENO, F_GETFL, 0);
		fcntl(STDIN_FILENO, F_SETFL, old_stdin_flags | O_NONBLOCK);

		int output_tokens = 0;
		int decode_steps = 0;

		if (current_token != -1 && current_token != m->stop_token) {
			if (current_token >= 0 && current_token < m->vocab_size
			    && vocab_strings[current_token] != NULL) {
				print_vocab_string(
					(const unsigned char*)vocab_strings[current_token]);
			} else {
				printf("\e[90m<%d>\e[0m", current_token);
			}
			output_tokens = 1;

			while (1) {
				current_token = decode_token(m, w, current_token, 1);
				decode_steps++;

				int ci;
				while ((ci = getchar()) != EOF) {
					if (ci == C('K')) {
						current_token = m->stop_token;
					} else if (ci == 0x03) {
						fcntl(STDIN_FILENO, F_SETFL, old_stdin_flags);
						reset_term();
						_exit(130);
					}
				}
				clearerr(stdin);

				if (current_token == -1 || current_token == m->stop_token) {
					break;
				}

				output_tokens++;
				if (current_token >= 0 && current_token < m->vocab_size
				    && vocab_strings[current_token] != NULL) {
					print_vocab_string(
						(const unsigned char*)vocab_strings[current_token]);
				} else {
					printf("\e[90m<%d>\e[0m", current_token);
				}
			}
		}

		double t_gen_end = now_sec();

		/* Append stop token to KV cache for multi-turn consistency */
		if (current_token == m->stop_token) {
			decode_token(m, w, current_token, 0);
		}

		/* Put worker pool back to low-power sleep while waiting for next user input */
		pool_sleep_all(pl);

		fcntl(STDIN_FILENO, F_SETFL, old_stdin_flags);

		/* Compute and display TTFT, TPOT, and token speeds */
		double ttft_sec = t_first_token - t_infer_start;
		double ttft_ms = ttft_sec * 1000.0;
		double prefill_tps =
			(ttft_sec > 0.0) ? ((double)num_tokens_in_prompt / ttft_sec) : 0.0;
		double decode_sec = t_gen_end - t_first_token;
		double total_sec = t_gen_end - t_infer_start;

		if (decode_steps > 0 && decode_sec > 0.0) {
			double tpot_ms = (decode_sec * 1000.0) / (double)decode_steps;
			double decode_tps = (double)decode_steps / decode_sec;
			printf("\n\e[90m[Stats] TTFT: %.2f ms (Prefill: %.1f tok/s, %d tok) | "
			       "TPOT: %.2f ms/tok | Speed: %.2f tok/s (%d gen tok, total %.2f s)"
			       "\e[0m\n\n",
			       ttft_ms, prefill_tps, num_tokens_in_prompt, tpot_ms, decode_tps,
			       output_tokens, total_sec);
		} else {
			printf("\n\e[90m[Stats] TTFT: %.2f ms (Prefill: %.1f tok/s, %d tok) | "
			       "TPOT: N/A | Speed: N/A (%d gen tok, total %.2f s)\e[0m\n\n",
			       ttft_ms, prefill_tps, num_tokens_in_prompt, output_tokens,
			       total_sec);
		}

		if (current_token == -1) {
			printf("Context full!\n");
		}

		free(tokens);
		prompt_chunks[user_input_index] = NULL;
	}

	pool_destroy(pl);
	return 0;
}
