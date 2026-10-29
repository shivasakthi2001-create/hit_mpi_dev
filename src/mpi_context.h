#ifndef HIT_MPI_CONTEXT_H
#define HIT_MPI_CONTEXT_H

#include <mpi.h>

extern MPI_Comm COMPUTE_COMM;

int initialize_compute_communicator(MPI_Comm parent);
int finalize_compute_communicator(void);

#endif
