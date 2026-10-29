
#include "turH.h"
#include "async_checkpoint.h"

//GLOBALS

int RANK;
int SIZE;

int IGLOBAL;
int NXSIZE;
int NYSIZE;

cudaError_t RET;

float2* AUX;

//CUDA FUNCTIONS

int main(int argc, char *argv[])
{ 

	//MPI initialize
	MPI_Init(NULL,NULL);
	if(initialize_compute_communicator(MPI_COMM_WORLD)!=MPI_SUCCESS) {
	  if(HIT_WORLD_RANK<=0)
	    fprintf(stderr,"Invalid MPI layout: HIT_IO_RANKS must be 0, 1, or a positive multiple of the number of compute ranks.\n");
	  MPI_Abort(MPI_COMM_WORLD,1);
	}
	H5open();

	if(is_compute_rank()) {
	  MPI_Comm_size(COMPUTE_COMM, &SIZE);
	  MPI_Comm_rank(COMPUTE_COMM, &RANK);

	  //ERROR
	  if(NX%SIZE!=0 || NY%SIZE!=0){
	    printf("\nError: no se puede partir dominio\n");
	    MPI_Abort(MPI_COMM_WORLD,1);
	  }

	  //Set sizes and positions
	  NXSIZE=NX/SIZE;
	  NYSIZE=NY/SIZE;
	  IGLOBAL=NXSIZE*RANK;

	  // CUDA setup follows configuration validation inside starSimulation().
	  starSimulation();
	  async_checkpoint_finish_compute();
	} else {
	  async_checkpoint_service();
	}
	
	H5close();
	if(finalize_compute_communicator()!=MPI_SUCCESS)
	  MPI_Abort(MPI_COMM_WORLD,1);
	MPI_Finalize();

return 0;

}


