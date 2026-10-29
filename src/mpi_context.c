#include "mpi_context.h"

MPI_Comm COMPUTE_COMM = MPI_COMM_NULL;

int initialize_compute_communicator(MPI_Comm parent) {
  if (COMPUTE_COMM != MPI_COMM_NULL) return MPI_ERR_COMM;
  return MPI_Comm_dup(parent, &COMPUTE_COMM);
}

int finalize_compute_communicator(void) {
  if (COMPUTE_COMM == MPI_COMM_NULL) return MPI_SUCCESS;
  return MPI_Comm_free(&COMPUTE_COMM);
}
