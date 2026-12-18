/* LD_PRELOAD shim: times each cudssExecute call by phase (analysis,
 * factorization, solve), synchronizing the context after it so the time is
 * the phase's own, and marks it with an NVTX range for Nsight Systems.
 * The FEBio GPU backend synchronizes right after each call anyway, so the
 * shim does not change when work runs. Totals are printed at exit to stderr
 * (and to $CUDSS_SHIM_OUT if set).
 * Build: gcc -O2 -shared -fPIC -I$CUDA_HOME/include cudss_phase_shim.c -o libcudss_shim.so -ldl
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <nvtx3/nvToolsExt.h>

typedef int (*exec_t)(void *, int, void *, void *, void *, void *, void *);
typedef int (*sync_t)(void);

static exec_t real_exec;
static sync_t ctx_sync;
static double t_tot[4], t_max[4];
static long n_calls[4];
static const char *names[4] = {"analysis", "factorization", "solve", "other"};

static double now(void) {
    struct timespec s;
    clock_gettime(CLOCK_MONOTONIC, &s);
    return s.tv_sec + 1e-9 * s.tv_nsec;
}

static int kind(int phase) {
    if (phase == 3) return 0;          /* CUDSS_PHASE_ANALYSIS */
    if (phase == 4 || phase == 8) return 1; /* FACTORIZATION, REFACTORIZATION */
    if (phase >= 16) return 2;          /* SOLVE phases */
    return 3;
}

int cudssExecute(void *h, int phase, void *cfg, void *data, void *A, void *x, void *b) {
    if (!real_exec) {
        real_exec = (exec_t)dlsym(RTLD_NEXT, "cudssExecute");
        if (!real_exec) { /* the plugin, and with it libcudss, is loaded RTLD_LOCAL */
            void *lib = dlopen("libcudss.so.0", RTLD_LAZY | RTLD_NOLOAD);
            if (!lib) lib = dlopen("libcudss.so.0", RTLD_LAZY);
            if (lib) real_exec = (exec_t)dlsym(lib, "cudssExecute");
        }
        if (!real_exec) { fprintf(stderr, "cudss shim: cudssExecute not found\n"); abort(); }
        void *cu = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (!cu) cu = dlopen("libcuda.so.1", RTLD_LAZY);
        if (cu) ctx_sync = (sync_t)dlsym(cu, "cuCtxSynchronize");
    }
    int k = kind(phase);
    nvtxRangePushA(names[k]);
    double t0 = now();
    int st = real_exec(h, phase, cfg, data, A, x, b);
    if (ctx_sync) ctx_sync();
    double dt = now() - t0;
    nvtxRangePop();
    t_tot[k] += dt;
    if (dt > t_max[k]) t_max[k] = dt;
    n_calls[k]++;
    return st;
}

__attribute__((destructor)) static void report(void) {
    /* other processes that inherit LD_PRELOAD (nsys, time) report nothing */
    if (!(n_calls[0] + n_calls[1] + n_calls[2] + n_calls[3])) return;
    FILE *f[2] = {stderr, NULL};
    const char *p = getenv("CUDSS_SHIM_OUT");
    if (p) f[1] = fopen(p, "w");
    for (int j = 0; j < 2; j++) {
        if (!f[j]) continue;
        fprintf(f[j], "cudss phase      calls    total_s   mean_ms    max_ms\n");
        for (int k = 0; k < 4; k++)
            if (n_calls[k])
                fprintf(f[j], "%-14s %7ld %10.3f %9.2f %9.2f\n", names[k], n_calls[k],
                        t_tot[k], 1e3 * t_tot[k] / n_calls[k], 1e3 * t_max[k]);
        if (j) fclose(f[j]);
    }
}
