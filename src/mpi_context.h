#ifndef HIT_MPI_CONTEXT_H
#define HIT_MPI_CONTEXT_H

#include <mpi.h>

extern MPI_Comm COMPUTE_COMM;
extern MPI_Comm IO_COMM;
extern int HIT_WORLD_RANK;
extern int HIT_WORLD_SIZE;
extern int HIT_IO_RANKS;

int initialize_compute_communicator(MPI_Comm parent);
int finalize_compute_communicator(void);
int is_compute_rank(void);
int io_root_world_rank(void);
int writers_per_compute(void);
int io_world_rank_for_compute(int compute_rank, int writer_index);
int compute_world_size(void);

#endif
