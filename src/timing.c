#include "timing.h"

#include <stdio.h>
#include <string.h>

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

static const char *region_names[HIT_TIMER_COUNT] = {
  "run_total",
  "rk_step",
  "forcing_dealias",
  "diagnostics",
  "rhs_total",
  "rk_update",
  "projection",
  "fft_total",
  "mpi_collective",
  "mpi_point_to_point",
  "mpi_wait",
  "checkpoint_io",
  "final_io"
#ifdef HIT_ENABLE_GPU_TIMING
  ,"gpu_forcing_stream",
  "gpu_rhs_stream",
  "gpu_rk_update",
  "gpu_projection"
#endif
};

#ifdef HIT_ENABLE_GPU_TIMING
static cudaEvent_t gpu_events[HIT_TIMER_COUNT][2];

static void gpu_check(cudaError_t result, const char *operation) {
  if (result == cudaSuccess) return;
  fprintf(stderr, "GPU timing: %s failed: %s\n", operation,
          cudaGetErrorString(result));
  PMPI_Abort(MPI_COMM_WORLD, 1);
}

void hit_gpu_timing_begin(enum hit_timing_region region, cudaStream_t stream) {
  if (!active) return;
  if (!gpu_events[region][0]) {
    gpu_check(cudaEventCreate(&gpu_events[region][0]), "create start event");
    gpu_check(cudaEventCreate(&gpu_events[region][1]), "create stop event");
  }
  gpu_check(cudaEventRecord(gpu_events[region][0], stream), "record start event");
}

void hit_gpu_timing_finish(enum hit_timing_region region, cudaStream_t stream) {
  if (!active) return;
  gpu_check(cudaEventRecord(gpu_events[region][1], stream), "record stop event");
  gpu_check(cudaEventSynchronize(gpu_events[region][1]), "synchronize stop event");
  float milliseconds = 0.0f;
  gpu_check(cudaEventElapsedTime(&milliseconds, gpu_events[region][0],
                                 gpu_events[region][1]), "read elapsed time");
  hit_timing_add(region, 0.001 * (double)milliseconds, 0);
}

static void destroy_gpu_events(void) {
  for (int i = 0; i < HIT_TIMER_COUNT; ++i) {
    if (gpu_events[i][0]) cudaEventDestroy(gpu_events[i][0]);
    if (gpu_events[i][1]) cudaEventDestroy(gpu_events[i][1]);
    gpu_events[i][0] = gpu_events[i][1] = NULL;
  }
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

void hit_timing_write_csv(const char *filename, int rank, MPI_Comm communicator) {
#ifdef HIT_ENABLE_TIMING
  if (!started) return;

  double local[HIT_TIMER_COUNT], minimum[HIT_TIMER_COUNT];
  double maximum[HIT_TIMER_COUNT], sum[HIT_TIMER_COUNT];
  unsigned long long calls[HIT_TIMER_COUNT], bytes[HIT_TIMER_COUNT];
  for (int i = 0; i < HIT_TIMER_COUNT; ++i) local[i] = values[i].seconds;

  PMPI_Reduce(local, minimum, HIT_TIMER_COUNT, MPI_DOUBLE, MPI_MIN, 0, communicator);
  PMPI_Reduce(local, maximum, HIT_TIMER_COUNT, MPI_DOUBLE, MPI_MAX, 0, communicator);
  PMPI_Reduce(local, sum, HIT_TIMER_COUNT, MPI_DOUBLE, MPI_SUM, 0, communicator);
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
    fprintf(file, "region,calls,rank_min_s,rank_mean_s,rank_max_s,mean_call_ms,bytes\n");
    for (int i = 0; i < HIT_TIMER_COUNT; ++i) {
      const double mean = sum[i] / ranks;
      const double per_call_ms = calls[i] ? 1000.0 * mean / calls[i] : 0.0;
      fprintf(file, "%s,%llu,%.9g,%.9g,%.9g,%.9g,%llu\n",
              region_names[i], calls[i], minimum[i], mean, maximum[i],
              per_call_ms, bytes[i]);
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

extern "C" int MPI_Alltoall(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
                            void *recvbuf, int recvcount, MPI_Datatype recvtype,
                            MPI_Comm communicator) {
  int ranks = 1;
  PMPI_Comm_size(communicator, &ranks);
  const double start = MPI_Wtime();
  const int result = PMPI_Alltoall(sendbuf, sendcount, sendtype, recvbuf, recvcount,
                                   recvtype, communicator);
  hit_timing_add(HIT_TIMER_MPI_COLLECTIVE, MPI_Wtime() - start,
                 payload_bytes(sendcount, sendtype) * (unsigned long long)ranks);
  return result;
}

extern "C" int MPI_Allreduce(const void *sendbuf, void *recvbuf, int count,
                             MPI_Datatype datatype, MPI_Op operation,
                             MPI_Comm communicator) {
  const double start = MPI_Wtime();
  const int result = PMPI_Allreduce(sendbuf, recvbuf, count, datatype, operation, communicator);
  hit_timing_add(HIT_TIMER_MPI_COLLECTIVE, MPI_Wtime() - start,
                 payload_bytes(count, datatype));
  return result;
}

extern "C" int MPI_Reduce(const void *sendbuf, void *recvbuf, int count,
                          MPI_Datatype datatype, MPI_Op operation, int root,
                          MPI_Comm communicator) {
  const double start = MPI_Wtime();
  const int result = PMPI_Reduce(sendbuf, recvbuf, count, datatype, operation, root, communicator);
  hit_timing_add(HIT_TIMER_MPI_COLLECTIVE, MPI_Wtime() - start,
                 payload_bytes(count, datatype));
  return result;
}

extern "C" int MPI_Bcast(void *buffer, int count, MPI_Datatype datatype, int root,
                         MPI_Comm communicator) {
  const double start = MPI_Wtime();
  const int result = PMPI_Bcast(buffer, count, datatype, root, communicator);
  hit_timing_add(HIT_TIMER_MPI_COLLECTIVE, MPI_Wtime() - start,
                 payload_bytes(count, datatype));
  return result;
}

extern "C" int MPI_Barrier(MPI_Comm communicator) {
  const double start = MPI_Wtime();
  const int result = PMPI_Barrier(communicator);
  hit_timing_add(HIT_TIMER_MPI_COLLECTIVE, MPI_Wtime() - start, 0);
  return result;
}

extern "C" int MPI_Send(const void *buffer, int count, MPI_Datatype datatype,
                        int destination, int tag, MPI_Comm communicator) {
  const double start = MPI_Wtime();
  const int result = PMPI_Send(buffer, count, datatype, destination, tag, communicator);
  hit_timing_add(HIT_TIMER_MPI_POINT_TO_POINT, MPI_Wtime() - start,
                 payload_bytes(count, datatype));
  return result;
}

extern "C" int MPI_Recv(void *buffer, int count, MPI_Datatype datatype, int source,
                        int tag, MPI_Comm communicator, MPI_Status *status) {
  const double start = MPI_Wtime();
  const int result = PMPI_Recv(buffer, count, datatype, source, tag, communicator, status);
  hit_timing_add(HIT_TIMER_MPI_POINT_TO_POINT, MPI_Wtime() - start, 0);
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
  hit_timing_add(HIT_TIMER_MPI_POINT_TO_POINT, MPI_Wtime() - start,
                 payload_bytes(sendcount, sendtype));
  return result;
}

extern "C" int MPI_Isend(const void *buffer, int count, MPI_Datatype datatype,
                         int destination, int tag, MPI_Comm communicator,
                         MPI_Request *request) {
  const double start = MPI_Wtime();
  const int result = PMPI_Isend(buffer, count, datatype, destination, tag, communicator, request);
  hit_timing_add(HIT_TIMER_MPI_POINT_TO_POINT, MPI_Wtime() - start,
                 payload_bytes(count, datatype));
  return result;
}

extern "C" int MPI_Irecv(void *buffer, int count, MPI_Datatype datatype, int source,
                         int tag, MPI_Comm communicator, MPI_Request *request) {
  const double start = MPI_Wtime();
  const int result = PMPI_Irecv(buffer, count, datatype, source, tag, communicator, request);
  hit_timing_add(HIT_TIMER_MPI_POINT_TO_POINT, MPI_Wtime() - start, 0);
  return result;
}

extern "C" int MPI_Wait(MPI_Request *request, MPI_Status *status) {
  const double start = MPI_Wtime();
  const int result = PMPI_Wait(request, status);
  hit_timing_add(HIT_TIMER_MPI_WAIT, MPI_Wtime() - start, 0);
  return result;
}

extern "C" int MPI_Waitall(int count, MPI_Request requests[], MPI_Status statuses[]) {
  const double start = MPI_Wtime();
  const int result = PMPI_Waitall(count, requests, statuses);
  hit_timing_add(HIT_TIMER_MPI_WAIT, MPI_Wtime() - start, 0);
  return result;
}
#endif
#endif
