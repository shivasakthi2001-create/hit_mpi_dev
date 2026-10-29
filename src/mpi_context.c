#include "mpi_context.h"

#include <limits.h>
#include <stdlib.h>

MPI_Comm COMPUTE_COMM = MPI_COMM_NULL;
MPI_Comm IO_COMM = MPI_COMM_NULL;
int HIT_WORLD_RANK = -1;
int HIT_WORLD_SIZE = 0;
int HIT_IO_RANKS = 0;

int initialize_compute_communicator(MPI_Comm parent) {
  if (COMPUTE_COMM != MPI_COMM_NULL || IO_COMM != MPI_COMM_NULL)
    return MPI_ERR_COMM;
  int result = MPI_Comm_rank(parent, &HIT_WORLD_RANK);
  if (result != MPI_SUCCESS) return result;
  result = MPI_Comm_size(parent, &HIT_WORLD_SIZE);
  if (result != MPI_SUCCESS) return result;

  const char *value = getenv("HIT_IO_RANKS");
  if (value) {
    char *end = NULL;
    const long requested = strtol(value, &end, 10);
    if (end == value || *end != '\0' || requested < 0 || requested > INT_MAX)
      return MPI_ERR_ARG;
    HIT_IO_RANKS = (int)requested;
  } else {
    HIT_IO_RANKS = 0;
  }
  if (HIT_IO_RANKS < 0 || HIT_IO_RANKS >= HIT_WORLD_SIZE)
    return MPI_ERR_ARG;
  const int compute_size = HIT_WORLD_SIZE - HIT_IO_RANKS;
  // One writer is shared by all compute ranks. Multiple writers are divided
  // evenly between compute ranks so each compute slab has the same number of
  // post-processing ranks.
  if (HIT_IO_RANKS > 1 && HIT_IO_RANKS % compute_size != 0)
    return MPI_ERR_ARG;
  const int compute_color = HIT_WORLD_RANK < compute_size ? 0 : MPI_UNDEFINED;
  const int io_color = HIT_WORLD_RANK >= compute_size ? 0 : MPI_UNDEFINED;
  result = MPI_Comm_split(parent, compute_color, HIT_WORLD_RANK, &COMPUTE_COMM);
  if (result != MPI_SUCCESS) return result;
  result = MPI_Comm_split(parent, io_color, HIT_WORLD_RANK, &IO_COMM);
  if (result != MPI_SUCCESS) return result;
  return MPI_SUCCESS;
}

int finalize_compute_communicator(void) {
  int result = MPI_SUCCESS;
  if (COMPUTE_COMM != MPI_COMM_NULL)
    result = MPI_Comm_free(&COMPUTE_COMM);
  if (IO_COMM != MPI_COMM_NULL) {
    const int io_result = MPI_Comm_free(&IO_COMM);
    if (result == MPI_SUCCESS) result = io_result;
  }
  return result;
}

int is_compute_rank(void) { return COMPUTE_COMM != MPI_COMM_NULL; }

int io_root_world_rank(void) {
  return HIT_IO_RANKS ? HIT_WORLD_SIZE - HIT_IO_RANKS : MPI_PROC_NULL;
}

int writers_per_compute(void) {
  const int compute_size = compute_world_size();
  if (HIT_IO_RANKS <= 0 || compute_size <= 0) return 0;
  if (HIT_IO_RANKS == 1) return 1;
  if (HIT_IO_RANKS % compute_size == 0)
    return HIT_IO_RANKS / compute_size;
  return 0;
}

int io_world_rank_for_compute(int compute_rank, int writer_index) {
  if (HIT_IO_RANKS <= 0) return MPI_PROC_NULL;
  if (HIT_IO_RANKS == 1)
    return writer_index == 0 ? io_root_world_rank() : MPI_PROC_NULL;
  const int count = writers_per_compute();
  if (compute_rank >= 0 && compute_rank < compute_world_size() &&
      writer_index >= 0 && writer_index < count)
    return compute_world_size() + compute_rank * count + writer_index;
  return MPI_PROC_NULL;
}

int compute_world_size(void) { return HIT_WORLD_SIZE - HIT_IO_RANKS; }
