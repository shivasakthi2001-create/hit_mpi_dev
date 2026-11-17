#ifndef HIT_TIMING_H
#define HIT_TIMING_H

#include <mpi.h>
#include <stddef.h>

enum hit_timing_region {
  HIT_TIMER_RUN_TOTAL = 0,
  HIT_TIMER_RK_STEP,
  HIT_TIMER_FORCING_DEALIAS,
  HIT_TIMER_DIAGNOSTICS,
  HIT_TIMER_RHS_TOTAL,
  HIT_TIMER_RK_UPDATE,
  HIT_TIMER_PROJECTION,
  HIT_TIMER_FFT_TOTAL,
  HIT_TIMER_FFT_LOCAL,
  HIT_TIMER_FFT_TRANSPOSE,
  HIT_TIMER_FFT_D2H,
  HIT_TIMER_FFT_MPI,
  HIT_TIMER_FFT_H2D,
  HIT_TIMER_MPI_COLLECTIVE,
  HIT_TIMER_MPI_POINT_TO_POINT,
  HIT_TIMER_MPI_WAIT,
  HIT_TIMER_CHECKPOINT_IO,
  HIT_TIMER_CHECKPOINT_CAPTURE,
  HIT_TIMER_CHECKPOINT_NETWORK,
  HIT_TIMER_CHECKPOINT_DISK,
  HIT_TIMER_FINAL_IO,
  // Plane-repair CPU wall regions separate orchestration, staging and MPI.
  HIT_TIMER_SYMMETRY_TOTAL,
  HIT_TIMER_SYMMETRY_D2H,
  HIT_TIMER_SYMMETRY_MPI,
  HIT_TIMER_SYMMETRY_H2D,
  // Status/scalar copies and their CPU visibility wait are reported separately.
  HIT_TIMER_FORCE_STATUS_D2H,
  HIT_TIMER_FORCE_STATUS_WAIT,
  HIT_TIMER_CORRELATION_TOTAL,
  HIT_TIMER_CORRELATION_MPI,
  HIT_TIMER_CORRELATION_WAIT,
  HIT_TIMER_CORRELATION_OUTPUT,
  HIT_TIMER_PDF_LAUNCH,
  HIT_TIMER_PDF_D2H,
  HIT_TIMER_PDF_WAIT,
  HIT_TIMER_PDF_MPI,
  HIT_TIMER_PDF_OUTPUT,
#ifdef HIT_ENABLE_GPU_TIMING
  HIT_TIMER_GPU_FORCING_STREAM,
  // CUDA-event intervals distinguish actual force/repair kernels from waits.
  // This enum block disappears completely in GPU-timing-disabled builds.
  HIT_TIMER_GPU_SYMMETRY,
  HIT_TIMER_GPU_FORCE_GENERATION,
  HIT_TIMER_GPU_FORCE_APPLICATION,
  HIT_TIMER_GPU_FORCE_PRODUCTION,
  HIT_TIMER_GPU_RHS_STREAM,
  HIT_TIMER_GPU_RK_UPDATE,
  HIT_TIMER_GPU_PROJECTION,
  HIT_TIMER_GPU_CORRELATION_REDUCE,
  HIT_TIMER_GPU_CORRELATION_IFFT,
  HIT_TIMER_GPU_CORRELATION_D2H,
  HIT_TIMER_GPU_CORRELATION_H2D,
  HIT_TIMER_GPU_PDF_HISTOGRAM,
  HIT_TIMER_GPU_PDF_D2H,
#endif
  HIT_TIMER_COUNT
};

#ifndef HIT_CONFIG_TIMING_ENABLED
#ifdef HIT_ENABLE_TIMING
#define HIT_CONFIG_TIMING_ENABLED 1
#else
#define HIT_CONFIG_TIMING_ENABLED 0
#endif
#endif

#ifndef HIT_CONFIG_GPU_TIMING_ENABLED
#ifdef HIT_ENABLE_GPU_TIMING
#define HIT_CONFIG_GPU_TIMING_ENABLED 1
#else
#define HIT_CONFIG_GPU_TIMING_ENABLED 0
#endif
#endif

#ifndef HIT_CONFIG_NVTX_ENABLED
#ifdef USE_NVTX
#define HIT_CONFIG_NVTX_ENABLED 1
#else
#define HIT_CONFIG_NVTX_ENABLED 0
#endif
#endif

#ifdef HIT_ENABLE_TIMING
double hit_timing_now(void);
void hit_timing_begin(void);
void hit_timing_finish(void);
int hit_timing_active(void);
int hit_timing_started(void);
void hit_timing_add(enum hit_timing_region region, double seconds,
                    unsigned long long bytes);
void hit_timing_set_mpi_detail(enum hit_timing_region region);
void hit_timing_clear_mpi_detail(void);
void hit_timing_write_csv(const char *filename, int rank, MPI_Comm communicator);
#else
static inline double hit_timing_now(void) { return 0.0; }
static inline void hit_timing_begin(void) {}
static inline void hit_timing_finish(void) {}
static inline int hit_timing_active(void) { return 0; }
static inline int hit_timing_started(void) { return 0; }
static inline void hit_timing_add(enum hit_timing_region region, double seconds,
                                  unsigned long long bytes) {
  (void)region; (void)seconds; (void)bytes;
}
static inline void hit_timing_set_mpi_detail(enum hit_timing_region region) {
  (void)region;
}
static inline void hit_timing_clear_mpi_detail(void) {}
static inline void hit_timing_write_csv(const char *filename, int rank,
                                        MPI_Comm communicator) {
  (void)filename; (void)rank; (void)communicator;
}
#endif

#ifdef HIT_ENABLE_GPU_TIMING
#include <cuda_runtime_api.h>
struct hit_gpu_timing_interval {
  cudaEvent_t start;
  cudaStream_t stream;
  enum hit_timing_region region;
  unsigned long long bytes;
};
void hit_gpu_timing_begin(enum hit_timing_region region, cudaStream_t stream);
void hit_gpu_timing_finish(enum hit_timing_region region, cudaStream_t stream);
void hit_gpu_interval_begin(struct hit_gpu_timing_interval *interval,
                            enum hit_timing_region region, cudaStream_t stream,
                            unsigned long long bytes);
void hit_gpu_interval_finish(struct hit_gpu_timing_interval *interval);
void hit_gpu_timing_flush(void);
#else
struct hit_gpu_timing_interval { int unused; };
#define hit_gpu_timing_begin(region, stream) ((void)0)
#define hit_gpu_timing_finish(region, stream) ((void)0)
#define hit_gpu_interval_begin(interval, region, stream, bytes) ((void)0)
#define hit_gpu_interval_finish(interval) ((void)0)
#define hit_gpu_timing_flush() ((void)0)
#endif

#endif
