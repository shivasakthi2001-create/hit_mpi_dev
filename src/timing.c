#include "timing.h"

#include <stdio.h>
#include <string.h>

#ifdef HIT_ENABLE_GPU_TIMING
#include <vector>
#endif

#ifdef HIT_ENABLE_TIMING
struct timing_value {
  double seconds;
  unsigned long long calls;
  unsigned long long bytes;
};

static timing_value values[HIT_TIMER_COUNT];
static int active = 0;
static int started = 0;
static double run_start = 0.0;
static int mpi_detail_region = -1;

static const char *region_names[HIT_TIMER_COUNT] = {
  "run_total",
  "rk_step",
  "forcing_dealias",
  "diagnostics",
  "rhs_total",
  "rk_update",
  "projection",
  "fft_total",
  "fft_local",
  "fft_transpose",
  "fft_d2h",
  "fft_mpi",
  "fft_h2d",
  "mpi_collective",
  "mpi_point_to_point",
  "mpi_wait",
  "checkpoint_io",
  "checkpoint_capture",
  "checkpoint_network",
  "checkpoint_disk",
  "final_io",
  // Keep this order aligned with hit_timing_region. Host waits/transfers are
  // distinct from the optional GPU-event intervals below and may overlap them.
  "symmetry_total",
  "symmetry_d2h",
  "symmetry_mpi",
  "symmetry_h2d",
  "force_status_d2h",
  "force_status_wait",
  "correlation_total",
  "correlation_mpi",
  "correlation_wait",
  "correlation_output",
  "pdf_launch",
  "pdf_d2h",
  "pdf_wait",
  "pdf_mpi",
  "pdf_output"
#ifdef HIT_ENABLE_GPU_TIMING
  ,"gpu_forcing_stream",
  "gpu_symmetry",
  // Enabled Alvelius uses one generation per accepted step, three applications
  // and sampled production: separate kernels, not additive whole-step costs.
  "gpu_force_generation",
  "gpu_force_application",
  "gpu_force_production",
  "gpu_rhs_stream",
  "gpu_rk_update",
  "gpu_projection",
  "gpu_correlation_reduce",
  "gpu_correlation_ifft",
  "gpu_correlation_d2h",
  "gpu_correlation_h2d",
  "gpu_pdf_histogram",
  "gpu_pdf_d2h"
#endif
};

#ifdef HIT_ENABLE_GPU_TIMING
static hit_gpu_timing_interval active_gpu_intervals[HIT_TIMER_COUNT];

struct pending_gpu_interval {
  cudaEvent_t start;
  cudaEvent_t stop;
  enum hit_timing_region region;
  unsigned long long bytes;
};

static std::vector<pending_gpu_interval> pending_gpu_intervals;
static std::vector<cudaEvent_t> free_gpu_events;

static void gpu_check(cudaError_t result, const char *operation) {
  if (result == cudaSuccess) return;
  fprintf(stderr, "GPU timing: %s failed: %s\n", operation,
          cudaGetErrorString(result));
  PMPI_Abort(MPI_COMM_WORLD, 1);
}

static cudaEvent_t acquire_gpu_event(void) {
  if (!free_gpu_events.empty()) {
    cudaEvent_t event = free_gpu_events.back();
    free_gpu_events.pop_back();
    return event;
  }
  cudaEvent_t event = NULL;
  gpu_check(cudaEventCreate(&event), "create interval event");
  return event;
}

static void collect_gpu_intervals(int wait_for_all) {
  size_t output = 0;
  for (size_t i = 0; i < pending_gpu_intervals.size(); ++i) {
    pending_gpu_interval interval = pending_gpu_intervals[i];
    cudaError_t ready = wait_for_all ? cudaEventSynchronize(interval.stop) :
                                      cudaEventQuery(interval.stop);
    if (ready == cudaErrorNotReady) {
      pending_gpu_intervals[output++] = interval;
      continue;
    }
    gpu_check(ready, "complete interval event");
    float milliseconds = 0.0f;
    gpu_check(cudaEventElapsedTime(&milliseconds, interval.start, interval.stop),
              "read interval elapsed time");
    hit_timing_add(interval.region, 0.001 * (double)milliseconds,
                   interval.bytes);
    free_gpu_events.push_back(interval.start);
    free_gpu_events.push_back(interval.stop);
  }
  pending_gpu_intervals.resize(output);
}

void hit_gpu_interval_begin(struct hit_gpu_timing_interval *interval,
                            enum hit_timing_region region, cudaStream_t stream,
                            unsigned long long bytes) {
  if (!active) {
    interval->start = NULL;
    return;
  }
  interval->start = acquire_gpu_event();
  interval->stream = stream;
  interval->region = region;
  interval->bytes = bytes;
  gpu_check(cudaEventRecord(interval->start, stream),
            "record interval start event");
}

void hit_gpu_interval_finish(struct hit_gpu_timing_interval *interval) {
  if (!active || !interval->start) return;
  pending_gpu_interval pending = {};
  pending.start = interval->start;
  pending.stop = acquire_gpu_event();
  pending.region = interval->region;
  pending.bytes = interval->bytes;
  gpu_check(cudaEventRecord(pending.stop, interval->stream),
            "record interval stop event");
  pending_gpu_intervals.push_back(pending);
  interval->start = NULL;
}

void hit_gpu_timing_flush(void) { collect_gpu_intervals(1); }

void hit_gpu_timing_begin(enum hit_timing_region region, cudaStream_t stream) {
  if (!active) return;
  hit_gpu_interval_begin(&active_gpu_intervals[region], region, stream, 0);
}

void hit_gpu_timing_finish(enum hit_timing_region region, cudaStream_t stream) {
  (void)stream;
  if (!active) return;
  hit_gpu_interval_finish(&active_gpu_intervals[region]);
  collect_gpu_intervals(0);
}

static void destroy_gpu_events(void) {
  collect_gpu_intervals(1);
  for (int i = 0; i < HIT_TIMER_COUNT; ++i) {
    if (active_gpu_intervals[i].start) {
      cudaEventDestroy(active_gpu_intervals[i].start);
      active_gpu_intervals[i].start = NULL;
    }
  }
  for (size_t i = 0; i < free_gpu_events.size(); ++i)
    cudaEventDestroy(free_gpu_events[i]);
  free_gpu_events.clear();
}
#endif

double hit_timing_now(void) { return MPI_Wtime(); }

void hit_timing_begin(void) {
#ifdef HIT_ENABLE_TIMING
  memset(values, 0, sizeof(values));
  started = 1;
  active = 1;
  run_start = MPI_Wtime();
#endif
}

void hit_timing_finish(void) {
#ifdef HIT_ENABLE_TIMING
  if (!active) return;
  const double elapsed = MPI_Wtime() - run_start;
  hit_timing_add(HIT_TIMER_RUN_TOTAL, elapsed, 0);
#ifdef HIT_ENABLE_GPU_TIMING
  destroy_gpu_events();
#endif
  active = 0;
#endif
}

int hit_timing_active(void) { return active; }
int hit_timing_started(void) { return started; }

void hit_timing_add(enum hit_timing_region region, double seconds,
                    unsigned long long bytes) {
#ifdef HIT_ENABLE_TIMING
  if (!active || region < 0 || region >= HIT_TIMER_COUNT) return;
  values[region].seconds += seconds;
  values[region].calls++;
  values[region].bytes += bytes;
#else
  (void)region; (void)seconds; (void)bytes;
#endif
}

void hit_timing_set_mpi_detail(enum hit_timing_region region) {
  mpi_detail_region = (int)region;
}

void hit_timing_clear_mpi_detail(void) { mpi_detail_region = -1; }

void hit_timing_write_csv(const char *filename, int rank, MPI_Comm communicator) {
#ifdef HIT_ENABLE_TIMING
  if (!started) return;

  double local[HIT_TIMER_COUNT], minimum[HIT_TIMER_COUNT];
  double maximum[HIT_TIMER_COUNT], sum[HIT_TIMER_COUNT];
  double local_call_ms[HIT_TIMER_COUNT], maximum_call_ms[HIT_TIMER_COUNT];
  struct max_location { double value; int rank; };
  max_location local_locations[HIT_TIMER_COUNT];
  max_location maximum_locations[HIT_TIMER_COUNT];
  unsigned long long calls[HIT_TIMER_COUNT], bytes[HIT_TIMER_COUNT];
  for (int i = 0; i < HIT_TIMER_COUNT; ++i) {
    local[i] = values[i].seconds;
    local_call_ms[i] = values[i].calls ?
        1000.0 * values[i].seconds / values[i].calls : 0.0;
    local_locations[i].value = values[i].seconds;
    local_locations[i].rank = rank;
  }

  PMPI_Reduce(local, minimum, HIT_TIMER_COUNT, MPI_DOUBLE, MPI_MIN, 0, communicator);
  PMPI_Reduce(local, maximum, HIT_TIMER_COUNT, MPI_DOUBLE, MPI_MAX, 0, communicator);
  PMPI_Reduce(local, sum, HIT_TIMER_COUNT, MPI_DOUBLE, MPI_SUM, 0, communicator);
  PMPI_Reduce(local_call_ms, maximum_call_ms, HIT_TIMER_COUNT, MPI_DOUBLE,
              MPI_MAX, 0, communicator);
  PMPI_Reduce(local_locations, maximum_locations, HIT_TIMER_COUNT,
              MPI_DOUBLE_INT, MPI_MAXLOC, 0, communicator);
  // Struct members are not contiguous arrays. Copy counters before reducing.
  unsigned long long local_calls[HIT_TIMER_COUNT], local_bytes[HIT_TIMER_COUNT];
  for (int i = 0; i < HIT_TIMER_COUNT; ++i) {
    local_calls[i] = values[i].calls;
    local_bytes[i] = values[i].bytes;
  }
  PMPI_Reduce(local_calls, calls, HIT_TIMER_COUNT, MPI_UNSIGNED_LONG_LONG, MPI_MAX, 0, communicator);
  PMPI_Reduce(local_bytes, bytes, HIT_TIMER_COUNT, MPI_UNSIGNED_LONG_LONG, MPI_MAX, 0, communicator);

  if (rank == 0) {
    int ranks = 1;
    PMPI_Comm_size(communicator, &ranks);
    FILE *file = fopen(filename, "w");
    if (!file) {
      fprintf(stderr, "Cannot open timing output '%s'\n", filename);
      PMPI_Abort(communicator, 1);
    }
    fprintf(file, "region,calls,rank_min_s,rank_mean_s,rank_max_s,max_rank,"
                  "mean_call_ms,max_call_ms,bytes\n");
    for (int i = 0; i < HIT_TIMER_COUNT; ++i) {
      const double mean = sum[i] / ranks;
      const double per_call_ms = calls[i] ? 1000.0 * mean / calls[i] : 0.0;
      fprintf(file, "%s,%llu,%.9g,%.9g,%.9g,%d,%.9g,%.9g,%llu\n",
              region_names[i], calls[i], minimum[i], mean, maximum[i],
              maximum_locations[i].rank, per_call_ms, maximum_call_ms[i],
              bytes[i]);
    }
    fclose(file);
  }
#else
  (void)filename; (void)rank; (void)communicator;
#endif
}

#ifdef HIT_ENABLE_TIMING
static unsigned long long payload_bytes(int count, MPI_Datatype datatype) {
  int datatype_size = 0;
  PMPI_Type_size(datatype, &datatype_size);
  return count > 0 && datatype_size > 0 ?
      (unsigned long long)count * (unsigned long long)datatype_size : 0;
}

static void add_mpi_timing(enum hit_timing_region generic_region,
                           double seconds, unsigned long long bytes) {
  hit_timing_add(generic_region, seconds, bytes);
  if (mpi_detail_region >= 0 && mpi_detail_region < HIT_TIMER_COUNT &&
      mpi_detail_region != (int)generic_region)
    hit_timing_add((enum hit_timing_region)mpi_detail_region, seconds, bytes);
}

extern "C" int MPI_Alltoall(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
                            void *recvbuf, int recvcount, MPI_Datatype recvtype,
                            MPI_Comm communicator) {
  int ranks = 1;
  PMPI_Comm_size(communicator, &ranks);
  const double start = MPI_Wtime();
  const int result = PMPI_Alltoall(sendbuf, sendcount, sendtype, recvbuf, recvcount,
                                   recvtype, communicator);
  add_mpi_timing(HIT_TIMER_MPI_COLLECTIVE, MPI_Wtime() - start,
                 payload_bytes(sendcount, sendtype) * (unsigned long long)ranks);
  return result;
}

extern "C" int MPI_Allreduce(const void *sendbuf, void *recvbuf, int count,
                             MPI_Datatype datatype, MPI_Op operation,
                             MPI_Comm communicator) {
  const double start = MPI_Wtime();
  const int result = PMPI_Allreduce(sendbuf, recvbuf, count, datatype, operation, communicator);
  add_mpi_timing(HIT_TIMER_MPI_COLLECTIVE, MPI_Wtime() - start,
                 payload_bytes(count, datatype));
  return result;
}

extern "C" int MPI_Reduce(const void *sendbuf, void *recvbuf, int count,
                          MPI_Datatype datatype, MPI_Op operation, int root,
                          MPI_Comm communicator) {
  const double start = MPI_Wtime();
  const int result = PMPI_Reduce(sendbuf, recvbuf, count, datatype, operation, root, communicator);
  add_mpi_timing(HIT_TIMER_MPI_COLLECTIVE, MPI_Wtime() - start,
                 payload_bytes(count, datatype));
  return result;
}

extern "C" int MPI_Bcast(void *buffer, int count, MPI_Datatype datatype, int root,
                         MPI_Comm communicator) {
  const double start = MPI_Wtime();
  const int result = PMPI_Bcast(buffer, count, datatype, root, communicator);
  add_mpi_timing(HIT_TIMER_MPI_COLLECTIVE, MPI_Wtime() - start,
                 payload_bytes(count, datatype));
  return result;
}

extern "C" int MPI_Barrier(MPI_Comm communicator) {
  const double start = MPI_Wtime();
  const int result = PMPI_Barrier(communicator);
  add_mpi_timing(HIT_TIMER_MPI_COLLECTIVE, MPI_Wtime() - start, 0);
  return result;
}

extern "C" int MPI_Send(const void *buffer, int count, MPI_Datatype datatype,
                        int destination, int tag, MPI_Comm communicator) {
  const double start = MPI_Wtime();
  const int result = PMPI_Send(buffer, count, datatype, destination, tag, communicator);
  add_mpi_timing(HIT_TIMER_MPI_POINT_TO_POINT, MPI_Wtime() - start,
                 payload_bytes(count, datatype));
  return result;
}

extern "C" int MPI_Recv(void *buffer, int count, MPI_Datatype datatype, int source,
                        int tag, MPI_Comm communicator, MPI_Status *status) {
  const double start = MPI_Wtime();
  const int result = PMPI_Recv(buffer, count, datatype, source, tag, communicator, status);
  add_mpi_timing(HIT_TIMER_MPI_POINT_TO_POINT, MPI_Wtime() - start, 0);
  return result;
}

extern "C" int MPI_Sendrecv(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
                            int destination, int sendtag, void *recvbuf, int recvcount,
                            MPI_Datatype recvtype, int source, int recvtag,
                            MPI_Comm communicator, MPI_Status *status) {
  const double start = MPI_Wtime();
  const int result = PMPI_Sendrecv(sendbuf, sendcount, sendtype, destination, sendtag,
                                   recvbuf, recvcount, recvtype, source, recvtag,
                                   communicator, status);
  add_mpi_timing(HIT_TIMER_MPI_POINT_TO_POINT, MPI_Wtime() - start,
                 payload_bytes(sendcount, sendtype));
  return result;
}

extern "C" int MPI_Isend(const void *buffer, int count, MPI_Datatype datatype,
                         int destination, int tag, MPI_Comm communicator,
                         MPI_Request *request) {
  const double start = MPI_Wtime();
  const int result = PMPI_Isend(buffer, count, datatype, destination, tag, communicator, request);
  add_mpi_timing(HIT_TIMER_MPI_POINT_TO_POINT, MPI_Wtime() - start,
                 payload_bytes(count, datatype));
  return result;
}

extern "C" int MPI_Irecv(void *buffer, int count, MPI_Datatype datatype, int source,
                         int tag, MPI_Comm communicator, MPI_Request *request) {
  const double start = MPI_Wtime();
  const int result = PMPI_Irecv(buffer, count, datatype, source, tag, communicator, request);
  add_mpi_timing(HIT_TIMER_MPI_POINT_TO_POINT, MPI_Wtime() - start, 0);
  return result;
}

extern "C" int MPI_Wait(MPI_Request *request, MPI_Status *status) {
  const double start = MPI_Wtime();
  const int result = PMPI_Wait(request, status);
  add_mpi_timing(HIT_TIMER_MPI_WAIT, MPI_Wtime() - start, 0);
  return result;
}

extern "C" int MPI_Waitall(int count, MPI_Request requests[], MPI_Status statuses[]) {
  const double start = MPI_Wtime();
  const int result = PMPI_Waitall(count, requests, statuses);
  add_mpi_timing(HIT_TIMER_MPI_WAIT, MPI_Wtime() - start, 0);
  return result;
}
#endif
#endif
