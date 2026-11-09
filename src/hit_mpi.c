
#include "turH.h"
// Combined full/reduced velocity outputs also carry the forcing metadata needed
// to continue a recorded experiment; asynchronous writers use the same schema.
#include "forcing_runtime.h"

int chxyz2yzx(double *x, double *y, int Nx, int Ny, int Nz,
	      int rank, int size){
  int i,j,k,kk,n;
  int kblocksize, kblocks;
  int myNx, myNy;
  int MPIErr;
  int reg1, reg2, reg3, reg4, reg5, reg6;
  
  myNx = Nx/size;
  myNy = Ny/size;
  kblocksize = 64; // Constant to tune
  kblocks = Nz/kblocksize;
  
  /* First step. First transpose in memory */
  for (i=0; i<myNx; i++){
    for (kk=0; kk<kblocks; kk++){
      for (j=0; j<Ny; j++){
	reg1 = j*myNx*Nz + i*Nz;
	reg2 = i*Ny*Nz + j*Nz;
	for (k=kk*kblocksize; k<(kk+1)*kblocksize; k++){
	  y[reg1 + k] = x[reg2 + k];
	}
      }
    }
    for (j=0; j<Ny; j++){
      reg1 = j*myNx*Nz + i*Nz;
      reg2 = i*Ny*Nz + j*Nz;
      for (k=kblocks*kblocksize; k<Nz; k++){
	y[reg1 + k] = x[reg2 + k];
      }
    }
  }
  
  /* Second step. Alltoall */
  
  MPIErr = MPI_Alltoall(y,Nz*myNx*myNy,MPI_DOUBLE,
			x,Nz*myNx*myNy,MPI_DOUBLE,
			COMPUTE_COMM);

  /* Final step for forward. Transpose in memory */

  for (n=0; n<size; n++){
    reg1 = n*myNx;
    reg2 = n*myNy*myNx*Nz;
    for (j=0; j<myNy; j++){
      reg3 = j*Nz*size*myNx;
      reg4 = j*myNx*Nz;
      for (kk=0; kk<kblocks; kk++){
	for (i=0; i<myNx; i++){
	  reg5 = i*Nz;
	  for (k=kk*kblocksize; k<(kk+1)*kblocksize; k++){
	    reg6 = k*size*myNx;
	    y[reg3 + reg6 + reg1 + i] = x[reg2 + reg4 + reg5 + k];
	  }
	}
      }
      for (i=0; i<myNx; i++){
	reg5 = i*Nz;
	for (k=kblocks*kblocksize; k<Nz; k++){
	  reg6 = k*size*myNx;
	  y[reg3 + reg6 + reg1 + i] = x[reg2 + reg4 + reg5 + k];
	}
      }
    }
  }
  
  return MPIErr;
}

int chyzx2xyz(double *y, double *x, int Nx, int Ny, int Nz,
	      int rank, int size){
  int i,j,k,kk,n;
  int kblocksize, kblocks;
  int myNx, myNy;
  int MPIErr;
  int reg1, reg2, reg3, reg4, reg5, reg6;
  
  myNx = Nx/size;
  myNy = Ny/size;
  kblocksize = 64; // Constant to tune
  kblocks = Nz/kblocksize;

  for (n=0; n<size; n++){
    reg1 = n*myNy*myNx*Nz;
    reg2 = n*myNx;
    for (j=0; j<myNy; j++){
      reg3 = j*myNx*Nz;
      reg4 = j*Nz*size*myNx;
      for (kk=0; kk<kblocks; kk++){
	for (i=0; i<myNx; i++){
	  reg5 = i*Nz;
	  for (k=kk*kblocksize; k<(kk+1)*kblocksize; k++){
	    reg6 = k*size*myNx;
	    x[reg1 + reg3 + reg5 + k] = y[reg4 + reg6 + reg2 + i];
	  }
	}
      }
      for (i=0; i<myNx; i++){
	reg5 = i*Nz;
	for (k=kblocks*kblocksize; k<Nz; k++){
	  reg6 = k*size*myNx;
	  x[reg1 + reg3 + reg5 + k] = y[reg4 + reg6 + reg2 + i];
	}
      }
    }
  }

  /* Communications */
  MPIErr = MPI_Alltoall(x,Nz*myNx*myNy,MPI_DOUBLE,
			y,Nz*myNx*myNy,MPI_DOUBLE,
			COMPUTE_COMM);


  /* Fourth and final transpose */
  for (i=0; i<myNx; i++){
    for (kk=0; kk<kblocks; kk++){
      for (j=0; j<Ny; j++){
	reg1 = i*Ny*Nz + j*Nz;
	reg2 = j*myNx*Nz + i*Nz;
	for (k=kk*kblocksize; k<(kk+1)*kblocksize; k++){
	  x[reg1 + k] = y[reg2 + k];
	}
      }
    }
    for (j=0; j<Ny; j++){
      reg1 = i*Ny*Nz + j*Nz;
      reg2 = j*myNx*Nz + i*Nz;
      for (k=kblocks*kblocksize; k<Nz; k++){
	x[reg1 + k] = y[reg2 + k];
      }
    }  
  }
  return MPIErr;
}

int create_parallel_float(float *x, int NX, int NY, int NZ,
                          int rank, int size){
  int i,j,k;
  int MPIErr;
  float *aux;

  srand(time(NULL));
  int myNX = NX/size;
  aux = (float *) malloc(NY*NZ*sizeof(float));

  for (i=0; i<NX; i++){
    if (i/myNX == 0){
      if (rank == 0){
        for (j=0; j<NY; j++){
          for (k=0; k<NZ; k++){
            if (i == 0 && j == 0 && k == 0){
              aux[j*NZ + k] = 0.0f;
            }
            else{
              aux[j*NZ + k] = ((float) (rand()%10000) / 5000) - 1.0f;
            }
          }
        }
        for (j=0; j<NY; j++){
          for (k=0; k<NZ; k++){
            x[(i%myNX)*NY*NZ + j*NZ + k] = aux[j*NZ + k];
          }
        }
      }
    }
    else{
      if (i/myNX == rank){
        MPIErr = MPI_Recv(aux,NY*NZ,MPI_FLOAT,0,11,COMPUTE_COMM,
                          MPI_STATUS_IGNORE);
        for (j=0; j<NY; j++){
          for (k=0; k<NZ; k++){
            x[(i%myNX)*NY*NZ + j*NZ + k] = aux[j*NZ + k];
          }
        }
      }

      else if (rank == 0){
        MPIErr = MPI_Send(aux,NY*NZ,MPI_FLOAT,i/myNX,11,COMPUTE_COMM);
      }
    }
    MPIErr = MPI_Barrier(COMPUTE_COMM);
  }

  free(aux);
  return MPIErr;

}

int wrte_parallel_double(char *filename, double *x, int Nx, int Ny, int Nz,
			 int rank, int size){
  int i,j,k;
  int MPIErr;
  herr_t H5Err;
  hid_t fileid, dsetid, dspaceid, mspaceid;
  hsize_t sizem[3], sized[3], start[3], stride[3], count[3];
  double *aux;
  
  int myNx = Nx/size;

  aux = (double *) malloc(Ny*Nz*sizeof(double));

  if (rank == 0){
    fileid = H5Fcreate(filename, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    start[0] = 0; start[1] = 0; start[2] = 0;
    sized[0] = Nx; sized[1] = Ny; sized[2] = Nz;
    sizem[0] = 1; sizem[1] = Ny; sizem[2] = Nz;
    stride[0] = 1; stride[1] = Ny; stride[2] = Nz;
    count[0] = 1; count[1] = 1; count[2] = 1;
    dspaceid = H5Screate_simple(3,sized,sized);
    dsetid = H5Dcreate(fileid, "u", H5T_NATIVE_DOUBLE, dspaceid,
  		       H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  }
  
  for (i=0; i<Nx; i++){
    if (i/myNx == 0){
      if (rank == 0){
	for (j=0; j<Ny; j++){
	  for (k=0; k<Nz; k++){
	    aux[j*Nz + k] = x[(i%myNx)*Ny*Nz + j*Nz + k];
	  }
	}
	mspaceid = H5Screate_simple(3,sizem,sizem);
	start[0] = 0;
	H5Err = H5Sselect_hyperslab(mspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	start[0] = i;
	H5Err = H5Sselect_hyperslab(dspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	H5Err = H5Dwrite(dsetid,H5T_NATIVE_DOUBLE,mspaceid,dspaceid,
			 H5P_DEFAULT,aux);
	H5Err = H5Sclose(mspaceid);
      }
    }
    else{
      if (i/myNx == rank){
	for (j=0; j<Ny; j++){
	  for (k=0; k<Nz; k++){
	    aux[j*Nz + k] = x[(i%myNx)*Ny*Nz + j*Nz + k];
	  }
	}
	MPIErr = MPI_Send(aux,Ny*Nz,MPI_DOUBLE,0,11,COMPUTE_COMM);
      }
      
      else if (rank == 0){
	MPIErr = MPI_Recv(aux,Ny*Nz,MPI_DOUBLE,i/myNx,11,COMPUTE_COMM,
			  MPI_STATUS_IGNORE);
	mspaceid = H5Screate_simple(3,sizem,sizem);
	start[0] = 0;
	H5Err = H5Sselect_hyperslab(mspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	start[0] = i;
	H5Err = H5Sselect_hyperslab(dspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	H5Err = H5Dwrite(dsetid,H5T_NATIVE_DOUBLE,mspaceid,dspaceid,
			 H5P_DEFAULT,aux);
	H5Err = H5Sclose(mspaceid);
      }
    }
    MPIErr = MPI_Barrier(COMPUTE_COMM);
  }
  
  
  if (rank == 0){
    H5Err = H5Dclose(dsetid);
    H5Err = H5Sclose(dspaceid);
    H5Err = H5Fclose(fileid);
  }
  
  return MPIErr;
}

int read_parallel_double(char *filename, double *x, int Nx, int Ny, int Nz,
			 int rank, int size){
  int i,j,k;
  int MPIErr;
  herr_t H5Err;
  hid_t fileid, dsetid, dspaceid, mspaceid;
  hsize_t sizem[3], sized[3], start[3], stride[3], count[3];
  double *aux;
  
  int myNx = Nx/size;

  aux = (double *) malloc(Ny*Nz*sizeof(double));

  if (rank == 0){
    fileid = H5Fopen(filename, H5F_ACC_RDONLY, H5P_DEFAULT);
    start[0] = 0; start[1] = 0; start[2] = 0;
    sized[0] = Nx; sized[1] = Ny; sized[2] = Nz;
    sizem[0] = 1; sizem[1] = Ny; sizem[2] = Nz;
    stride[0] = 1; stride[1] = Ny; stride[2] = Nz;
    count[0] = 1; count[1] = 1; count[2] = 1;
    dsetid = H5Dopen(fileid, "u", H5P_DEFAULT);
    dspaceid = H5Dget_space(dsetid);
  }
  
  for (i=0; i<Nx; i++){
    if (i/myNx == 0){
      if (rank == 0){
	mspaceid = H5Screate_simple(3,sizem,sizem);
	start[0] = 0;
	H5Err = H5Sselect_hyperslab(mspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	start[0] = i;
	H5Err = H5Sselect_hyperslab(dspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	H5Err = H5Dread(dsetid,H5T_NATIVE_DOUBLE,mspaceid,dspaceid,
			H5P_DEFAULT,aux);
	H5Err = H5Sclose(mspaceid);
	for (j=0; j<Ny; j++){
	  for (k=0; k<Nz; k++){
	    x[(i%myNx)*Ny*Nz + j*Nz + k] = aux[j*Nz + k];
	  }
	}
      }
    }
    else{
      if (i/myNx == rank){
	MPIErr = MPI_Recv(aux,Ny*Nz,MPI_DOUBLE,0,11,COMPUTE_COMM,
			  MPI_STATUS_IGNORE); 
	for (j=0; j<Ny; j++){
	  for (k=0; k<Nz; k++){
	    x[(i%myNx)*Ny*Nz + j*Nz + k] = aux[j*Nz + k];
	  }
	}
      }
      
      else if (rank == 0){
	mspaceid = H5Screate_simple(3,sizem,sizem);
	start[0] = 0;
	H5Err = H5Sselect_hyperslab(mspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	start[0] = i;
	H5Err = H5Sselect_hyperslab(dspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	H5Err = H5Dread(dsetid,H5T_NATIVE_DOUBLE,mspaceid,dspaceid,
			H5P_DEFAULT,aux);
	H5Err = H5Sclose(mspaceid);
	MPIErr = MPI_Send(aux,Ny*Nz,MPI_DOUBLE,i/myNx,11,COMPUTE_COMM);
      }
    }
    MPIErr = MPI_Barrier(COMPUTE_COMM);
  }
  
  
  if (rank == 0){
    H5Err = H5Dclose(dsetid);
    H5Err = H5Sclose(dspaceid);
    H5Err = H5Fclose(fileid);
  }
  
  return MPIErr;
}

int wrte_parallel_float(char *filename, float *x, int NX, int NY, int NZ,
			 int rank, int size){
  int i,j,k;
  int MPIErr;
  herr_t H5Err;
  hid_t fileid, dsetid, dspaceid, mspaceid;
  hsize_t sizem[3], sized[3], start[3], stride[3], count[3];
  float *aux;
  
  int myNX = NX/size;

  aux = (float *) malloc(NY*NZ*sizeof(float));

  if (rank == 0){
    fileid = H5Fcreate(filename, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    start[0] = 0; start[1] = 0; start[2] = 0;
    sized[0] = NX; sized[1] = NY; sized[2] = NZ;
    sizem[0] = 1; sizem[1] = NY; sizem[2] = NZ;
    stride[0] = 1; stride[1] = NY; stride[2] = NZ;
    count[0] = 1; count[1] = 1; count[2] = 1;
    dspaceid = H5Screate_simple(3,sized,sized);
    dsetid = H5Dcreate(fileid, "u", H5T_NATIVE_FLOAT, dspaceid,
  		       H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  }
  
  for (i=0; i<NX; i++){
    if (i/myNX == 0){
      if (rank == 0){
	for (j=0; j<NY; j++){
	  for (k=0; k<NZ; k++){
	    aux[j*NZ + k] = x[(i%myNX)*NY*NZ + j*NZ + k];
	  }
	}
	mspaceid = H5Screate_simple(3,sizem,sizem);
	start[0] = 0;
	H5Err = H5Sselect_hyperslab(mspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	start[0] = i;
	H5Err = H5Sselect_hyperslab(dspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	H5Err = H5Dwrite(dsetid,H5T_NATIVE_FLOAT,mspaceid,dspaceid,
			 H5P_DEFAULT,aux);
	H5Err = H5Sclose(mspaceid);
      }
    }
    else{
      if (i/myNX == rank){
	for (j=0; j<NY; j++){
	  for (k=0; k<NZ; k++){
	    aux[j*NZ + k] = x[(i%myNX)*NY*NZ + j*NZ + k];
	  }
	}
	MPIErr = MPI_Send(aux,NY*NZ,MPI_FLOAT,0,11,COMPUTE_COMM);
      }
      
      else if (rank == 0){
	MPIErr = MPI_Recv(aux,NY*NZ,MPI_FLOAT,i/myNX,11,COMPUTE_COMM,
			  MPI_STATUS_IGNORE);
	mspaceid = H5Screate_simple(3,sizem,sizem);
	start[0] = 0;
	H5Err = H5Sselect_hyperslab(mspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	start[0] = i;
	H5Err = H5Sselect_hyperslab(dspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	H5Err = H5Dwrite(dsetid,H5T_NATIVE_FLOAT,mspaceid,dspaceid,
			 H5P_DEFAULT,aux);
	H5Err = H5Sclose(mspaceid);
      }
    }
    MPIErr = MPI_Barrier(COMPUTE_COMM);
  }
  
  
  if (rank == 0){
    H5Err = H5Dclose(dsetid);
    H5Err = H5Sclose(dspaceid);
    H5Err = H5Fclose(fileid);
  }

  free(aux);
  return MPIErr;
}

int read_parallel_float(char *filename, float *x, int NX, int NY, int NZ,
			 int rank, int size){
  int i,j,k;
  int MPIErr;
  herr_t H5Err;
  hid_t fileid, dsetid, dspaceid, mspaceid;
  hsize_t sizem[3], sized[3], start[3], stride[3], count[3];
  float *aux;
  
  int myNX = NX/size;

  aux = (float *) malloc(NY*NZ*sizeof(float));

  if (rank == 0){
    fileid = H5Fopen(filename, H5F_ACC_RDONLY, H5P_DEFAULT);
    start[0] = 0; start[1] = 0; start[2] = 0;
    sized[0] = NX; sized[1] = NY; sized[2] = NZ;
    sizem[0] = 1; sizem[1] = NY; sizem[2] = NZ;
    stride[0] = 1; stride[1] = NY; stride[2] = NZ;
    count[0] = 1; count[1] = 1; count[2] = 1;
    dsetid = H5Dopen(fileid, "u", H5P_DEFAULT);
    dspaceid = H5Dget_space(dsetid);
  }
  
  for (i=0; i<NX; i++){
    if (i/myNX == 0){
      if (rank == 0){
	mspaceid = H5Screate_simple(3,sizem,sizem);
	start[0] = 0;
	H5Err = H5Sselect_hyperslab(mspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	start[0] = i;
	H5Err = H5Sselect_hyperslab(dspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	H5Err = H5Dread(dsetid,H5T_NATIVE_FLOAT,mspaceid,dspaceid,
			H5P_DEFAULT,aux);
	H5Err = H5Sclose(mspaceid);
	for (j=0; j<NY; j++){
	  for (k=0; k<NZ; k++){
	    x[(i%myNX)*NY*NZ + j*NZ + k] = aux[j*NZ + k];
	  }
	}
      }
    }
    else{
      if (i/myNX == rank){
	MPIErr = MPI_Recv(aux,NY*NZ,MPI_FLOAT,0,11,COMPUTE_COMM,
			  MPI_STATUS_IGNORE); 
	for (j=0; j<NY; j++){
	  for (k=0; k<NZ; k++){
	    x[(i%myNX)*NY*NZ + j*NZ + k] = aux[j*NZ + k];
	  }
	}
      }
      
      else if (rank == 0){
	mspaceid = H5Screate_simple(3,sizem,sizem);
	start[0] = 0;
	H5Err = H5Sselect_hyperslab(mspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	start[0] = i;
	H5Err = H5Sselect_hyperslab(dspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	H5Err = H5Dread(dsetid,H5T_NATIVE_FLOAT,mspaceid,dspaceid,
			H5P_DEFAULT,aux);
	H5Err = H5Sclose(mspaceid);
	MPIErr = MPI_Send(aux,NY*NZ,MPI_FLOAT,i/myNX,11,COMPUTE_COMM);
      }
    }
    MPIErr = MPI_Barrier(COMPUTE_COMM);
  }
  
  
  if (rank == 0){
    H5Err = H5Dclose(dsetid);
    H5Err = H5Sclose(dspaceid);
    H5Err = H5Fclose(fileid);
  }

  free(aux);
  return MPIErr;
}

int wrte_parallel_float_plane(char *filename, float *x, int NY, int NZ,
       int rank, int size){
  int i,j,k;
  int MPIErr;
  herr_t H5Err;
  hid_t fileid, dsetid, dspaceid;
  hsize_t  sized[2];
  float *aux;
  
  int myNX = NX/size;


  if (rank == 0){

    aux = (float *) malloc(NY*NZ*sizeof(float));


    fileid = H5Fcreate(filename, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    sized[0] = NY; sized[1] = NZ;
    dspaceid = H5Screate_simple(2,sized,sized);
    dsetid = H5Dcreate(fileid, "u", H5T_NATIVE_FLOAT, dspaceid,
             H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
 

  int i=0;
  
  for (j=0; j<NY; j++){
    for (k=0; k<NZ; k++){
      aux[j*NZ + k] = x[(i%myNX)*NY*NZ + j*NZ + k];
    }
  }

  H5Err = H5Dwrite(dsetid,H5T_NATIVE_FLOAT,dspaceid,dspaceid,
       H5P_DEFAULT,aux);
  
   
   
    H5Err = H5Dclose(dsetid);
    H5Err = H5Sclose(dspaceid);
    H5Err = H5Fclose(fileid);
    
    free(aux);

    
  }

  return MPIErr;
}


//ALL to ALL reduce

void reduceMAX(float* u1,float* u2,float* u3){

	float* ux=(float*)malloc(sizeof(float));
	float* uy=(float*)malloc(sizeof(float));
	float* uz=(float*)malloc(sizeof(float));

	mpiCheck(MPI_Allreduce(u1,ux,1,MPI_FLOAT,MPI_MAX,COMPUTE_COMM),"caca");
	mpiCheck(MPI_Allreduce(u2,uy,1,MPI_FLOAT,MPI_MAX,COMPUTE_COMM),"caca");
	mpiCheck(MPI_Allreduce(u3,uz,1,MPI_FLOAT,MPI_MAX,COMPUTE_COMM),"caca");

	*u1=*ux;
	*u2=*uy;
	*u3=*uz;

	free(ux);
	free(uy);
	free(uz);

	return;

}


void reduceSUM(float* sum,float* sum_all){

	mpiCheck(MPI_Allreduce(sum,sum_all,1,MPI_FLOAT,MPI_SUM,COMPUTE_COMM),"caca");
	return;

}

static int wrte_parallel_float_state(char *filename, vectorField u, double time,double nu,unsigned int counter,int NX, int NY, int NZ,
			 int rank, int size, int reduced){
  int i,j,k;
  int MPIErr;
  herr_t H5Err;
  hid_t fileid,dspaceid,dspaceid_nu,dspaceid_t,dspaceid_c,dspaceid_u=-1,mspaceid, dsetid_u,dsetid_v,dsetid_w;
  hid_t dsetid_nu,dsetid_t,dsetid_c;
  hsize_t sizem[3], sized[3], start[3], stride[3], count[3];
  float *aux;
  float *x;
  
  int myNX = NX/size;

  aux = (float *) malloc(NY*NZ*sizeof(float));

  
  //Write V
  
  
  if (rank == 0){
  fileid = H5Fcreate(filename, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  start[0] = 0; start[1] = 0; start[2] = 0;
  sized[0] = NX; sized[1] = NY; sized[2] = NZ;
  sizem[0] = 1; sizem[1] = NY; sizem[2] = NZ;
  stride[0] = 1; stride[1] = NY; stride[2] = NZ;
  count[0] = 1; count[1] = 1; count[2] = 1;
  dspaceid = H5Screate_simple(3,sized,sized);
  }

  
  x=(float*)u.y;

  
  if (rank == 0){

    dsetid_v = H5Dcreate(fileid, "v", H5T_NATIVE_FLOAT, dspaceid,
  		       H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  }
  
  for (i=0; i<NX; i++){
    if (i/myNX == 0){
      if (rank == 0){
	for (j=0; j<NY; j++){
	  for (k=0; k<NZ; k++){
	    aux[j*NZ + k] = x[(i%myNX)*NY*NZ + j*NZ + k];
	  }
	}
	mspaceid = H5Screate_simple(3,sizem,sizem);
	start[0] = 0;
	H5Err = H5Sselect_hyperslab(mspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	start[0] = i;
	H5Err = H5Sselect_hyperslab(dspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	H5Err = H5Dwrite(dsetid_v,H5T_NATIVE_FLOAT,mspaceid,dspaceid,
			 H5P_DEFAULT,aux);
	H5Err = H5Sclose(mspaceid);
      }
    }
    else{
      if (i/myNX == rank){
	for (j=0; j<NY; j++){
	  for (k=0; k<NZ; k++){
	    aux[j*NZ + k] = x[(i%myNX)*NY*NZ + j*NZ + k];
	  }
	}
	MPIErr = MPI_Send(aux,NY*NZ,MPI_FLOAT,0,11,COMPUTE_COMM);
      }
      
      else if (rank == 0){
	MPIErr = MPI_Recv(aux,NY*NZ,MPI_FLOAT,i/myNX,11,COMPUTE_COMM,
			  MPI_STATUS_IGNORE);
	mspaceid = H5Screate_simple(3,sizem,sizem);
	start[0] = 0;
	H5Err = H5Sselect_hyperslab(mspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	start[0] = i;
	H5Err = H5Sselect_hyperslab(dspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	H5Err = H5Dwrite(dsetid_v,H5T_NATIVE_FLOAT,mspaceid,dspaceid,
			 H5P_DEFAULT,aux);
	H5Err = H5Sclose(mspaceid);
      }
    }
    MPIErr = MPI_Barrier(COMPUTE_COMM);
  }
  
  //Write W
  
  x=(float*)u.z;

  
   if (rank == 0){

    dsetid_w = H5Dcreate(fileid, "w", H5T_NATIVE_FLOAT, dspaceid,
  		       H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  }
  
  for (i=0; i<NX; i++){
    if (i/myNX == 0){
      if (rank == 0){
	for (j=0; j<NY; j++){
	  for (k=0; k<NZ; k++){
	    aux[j*NZ + k] = x[(i%myNX)*NY*NZ + j*NZ + k];
	  }
	}
	mspaceid = H5Screate_simple(3,sizem,sizem);
	start[0] = 0;
	H5Err = H5Sselect_hyperslab(mspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	start[0] = i;
	H5Err = H5Sselect_hyperslab(dspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	H5Err = H5Dwrite(dsetid_w,H5T_NATIVE_FLOAT,mspaceid,dspaceid,
			 H5P_DEFAULT,aux);
	H5Err = H5Sclose(mspaceid);
      }
    }
    else{
      if (i/myNX == rank){
	for (j=0; j<NY; j++){
	  for (k=0; k<NZ; k++){
	    aux[j*NZ + k] = x[(i%myNX)*NY*NZ + j*NZ + k];
	  }
	}
	MPIErr = MPI_Send(aux,NY*NZ,MPI_FLOAT,0,11,COMPUTE_COMM);
      }
      
      else if (rank == 0){
	MPIErr = MPI_Recv(aux,NY*NZ,MPI_FLOAT,i/myNX,11,COMPUTE_COMM,
			  MPI_STATUS_IGNORE);
	mspaceid = H5Screate_simple(3,sizem,sizem);
	start[0] = 0;
	H5Err = H5Sselect_hyperslab(mspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	start[0] = i;
	H5Err = H5Sselect_hyperslab(dspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	H5Err = H5Dwrite(dsetid_w,H5T_NATIVE_FLOAT,mspaceid,dspaceid,
			 H5P_DEFAULT,aux);
	H5Err = H5Sclose(mspaceid);
      }
    }
    MPIErr = MPI_Barrier(COMPUTE_COMM);
  }

  //Write U

  x=(float*)u.x;


  if(reduced) {
    if(rank==0) {
      hsize_t sized_u[2]={(hsize_t)NY,(hsize_t)NZ};
      dspaceid_u=H5Screate_simple(2,sized_u,sized_u);
      dsetid_u=H5Dcreate(fileid,"u_kx0",H5T_NATIVE_FLOAT,dspaceid_u,
                         H5P_DEFAULT,H5P_DEFAULT,H5P_DEFAULT);
      H5Err=H5Dwrite(dsetid_u,H5T_NATIVE_FLOAT,H5S_ALL,H5S_ALL,H5P_DEFAULT,x);
    }
    MPIErr=MPI_Barrier(COMPUTE_COMM);
  } else {
    if (rank == 0){
      dsetid_u = H5Dcreate(fileid, "u", H5T_NATIVE_FLOAT, dspaceid,
                           H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    }

    for (i=0; i<NX; i++){
      if (i/myNX == rank){
      for (j=0; j<NY; j++){
        for (k=0; k<NZ; k++){
          aux[j*NZ + k] = x[(i%myNX)*NY*NZ + j*NZ + k];
        }
      }
      if (rank != 0) MPIErr = MPI_Send(aux,NY*NZ,MPI_FLOAT,0,11,COMPUTE_COMM);
      }
      if (rank == 0){
        if (i/myNX != 0)
          MPIErr = MPI_Recv(aux,NY*NZ,MPI_FLOAT,i/myNX,11,COMPUTE_COMM,MPI_STATUS_IGNORE);
        mspaceid = H5Screate_simple(3,sizem,sizem);
        start[0] = 0;
        H5Err = H5Sselect_hyperslab(mspaceid,H5S_SELECT_SET,start,stride,count,sizem);
        start[0] = i;
        H5Err = H5Sselect_hyperslab(dspaceid,H5S_SELECT_SET,start,stride,count,sizem);
        H5Err = H5Dwrite(dsetid_u,H5T_NATIVE_FLOAT,mspaceid,dspaceid,H5P_DEFAULT,aux);
        H5Err = H5Sclose(mspaceid);
      }
      MPIErr = MPI_Barrier(COMPUTE_COMM);
    }
  }

  if (rank == 0){
  
  
  //Write t and nu and counter
  


  hsize_t sized_t[1]={1};
  
  //Write t
  
  dspaceid_t = H5Screate_simple(1,sized_t,sized_t);
  dsetid_t   = H5Dcreate(fileid, "time", H5T_NATIVE_DOUBLE, dspaceid_t,
        H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  H5Err = H5Dwrite(dsetid_t,H5T_NATIVE_DOUBLE,dspaceid_t,dspaceid_t,
  H5P_DEFAULT,&time);

  //Write nu
  
  dspaceid_nu = H5Screate_simple(1,sized_t,sized_t);
  dsetid_nu   = H5Dcreate(fileid, "nu", H5T_NATIVE_DOUBLE, dspaceid_nu,
        H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  H5Err = H5Dwrite(dsetid_nu,H5T_NATIVE_DOUBLE,dspaceid_nu,dspaceid_nu,
  H5P_DEFAULT,&nu);
  
  //Write c
  
  dspaceid_c = H5Screate_simple(1,sized_t,sized_t);
  dsetid_c   = H5Dcreate(fileid, "n_file", H5T_NATIVE_UINT, dspaceid_c,
        H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  H5Err = H5Dwrite(dsetid_c,H5T_NATIVE_UINT,dspaceid_c,dspaceid_c,
  H5P_DEFAULT,&counter);
  
  
  }

  //Write time and so on
  
  if( rank==0 ){
    
  H5Err = H5Dclose(dsetid_u);
  H5Err = H5Dclose(dsetid_v);
  H5Err = H5Dclose(dsetid_w);
  
  H5Err = H5Dclose(dsetid_t);
  H5Err = H5Dclose(dsetid_nu);
  H5Err = H5Dclose(dsetid_c);

  H5Err = H5Sclose(dspaceid);

  H5Err = H5Sclose(dspaceid_t);
  H5Err = H5Sclose(dspaceid_c);
  H5Err = H5Sclose(dspaceid_nu);
  if(reduced) H5Err = H5Sclose(dspaceid_u);

  // Keep final fields and synchronous checkpoints self-describing for restart.
  forcing_write_metadata(fileid,forcing_snapshot());
  H5Err = H5Fclose(fileid);
  
  }
  

  
  free(aux);
  return MPIErr;
}

int wrte_parallel_float_all(char *filename, vectorField u, double time,double nu,unsigned int counter,int NX, int NY, int NZ,
			 int rank, int size){
  return wrte_parallel_float_state(filename,u,time,nu,counter,NX,NY,NZ,rank,size,0);
}

int wrte_parallel_float_reduced(char *filename, vectorField u, double time,double nu,unsigned int counter,int NX, int NY, int NZ,
			 int rank, int size){
  return wrte_parallel_float_state(filename,u,time,nu,counter,NX,NY,NZ,rank,size,1);
}

int read_parallel_float_dataset(char *filename, float *x,const char* dataset, int NX, int NY, int NZ,
			 int rank, int size){
  int i,j,k;
  int MPIErr;
  int valid=1;
  herr_t H5Err;
  hid_t fileid=-1, dsetid=-1, dspaceid=-1, mspaceid;
  hsize_t sizem[3], sized[3], start[3], stride[3], count[3];
  float *aux;
  
  int myNX = NX/size;

  aux = (float *) malloc(NY*NZ*sizeof(float));

  if (rank == 0){
    fileid = H5Fopen(filename, H5F_ACC_RDONLY, H5P_DEFAULT);
    start[0] = 0; start[1] = 0; start[2] = 0;
    sized[0] = NX; sized[1] = NY; sized[2] = NZ;
    sizem[0] = 1; sizem[1] = NY; sizem[2] = NZ;
    stride[0] = 1; stride[1] = NY; stride[2] = NZ;
    count[0] = 1; count[1] = 1; count[2] = 1;
    if(fileid<0) valid=0;
    if(valid && (dsetid = H5Dopen(fileid, dataset, H5P_DEFAULT))<0) valid=0;
    if(valid && (dspaceid = H5Dget_space(dsetid))<0) valid=0;
    hsize_t actual[3]={0,0,0};
    if(valid && (H5Sget_simple_extent_ndims(dspaceid)!=3 ||
                 H5Sget_simple_extent_dims(dspaceid,actual,NULL)<0 ||
                 actual[0]!=(hsize_t)NX || actual[1]!=(hsize_t)NY || actual[2]!=(hsize_t)NZ))
      valid=0;
  }
  MPIErr=MPI_Bcast(&valid,1,MPI_INT,0,COMPUTE_COMM);
  if(!valid) {
    if(rank==0) {
      fprintf(stderr,"Velocity dataset '%s' in '%s' is missing or does not have shape %dx%dx%d\n",
              dataset,filename,NX,NY,NZ);
      if(dspaceid>=0) H5Sclose(dspaceid);
      if(dsetid>=0) H5Dclose(dsetid);
      if(fileid>=0) H5Fclose(fileid);
    }
    MPI_Abort(MPI_COMM_WORLD,1); abort();
  }
  
  for (i=0; i<NX; i++){
    if (i/myNX == 0){
      if (rank == 0){
	mspaceid = H5Screate_simple(3,sizem,sizem);
	start[0] = 0;
	H5Err = H5Sselect_hyperslab(mspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	start[0] = i;
	H5Err = H5Sselect_hyperslab(dspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	H5Err = H5Dread(dsetid,H5T_NATIVE_FLOAT,mspaceid,dspaceid,
			H5P_DEFAULT,aux);
	H5Err = H5Sclose(mspaceid);
	for (j=0; j<NY; j++){
	  for (k=0; k<NZ; k++){
	    x[(i%myNX)*NY*NZ + j*NZ + k] = aux[j*NZ + k];
	  }
	}
      }
    }
    else{
      if (i/myNX == rank){
	MPIErr = MPI_Recv(aux,NY*NZ,MPI_FLOAT,0,11,COMPUTE_COMM,
			  MPI_STATUS_IGNORE); 
	for (j=0; j<NY; j++){
	  for (k=0; k<NZ; k++){
	    x[(i%myNX)*NY*NZ + j*NZ + k] = aux[j*NZ + k];
	  }
	}
      }
      
      else if (rank == 0){
	mspaceid = H5Screate_simple(3,sizem,sizem);
	start[0] = 0;
	H5Err = H5Sselect_hyperslab(mspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	start[0] = i;
	H5Err = H5Sselect_hyperslab(dspaceid,H5S_SELECT_SET,
				    start,stride,count,sizem);
	H5Err = H5Dread(dsetid,H5T_NATIVE_FLOAT,mspaceid,dspaceid,
			H5P_DEFAULT,aux);
	H5Err = H5Sclose(mspaceid);
	MPIErr = MPI_Send(aux,NY*NZ,MPI_FLOAT,i/myNX,11,COMPUTE_COMM);
      }
    }
    MPIErr = MPI_Barrier(COMPUTE_COMM);
  }
  
  
  if (rank == 0){
    H5Err = H5Dclose(dsetid);
    H5Err = H5Sclose(dspaceid);
    H5Err = H5Fclose(fileid);
  }

  free(aux);
  return MPIErr;
}

int read_parallel_float_plane(char *filename, float *x,const char* dataset, int NX, int NY, int NZ,
			 int rank, int size){
  int j,k;
  int MPIErr=MPI_SUCCESS;
  int valid=1;
  hid_t fileid=-1, dsetid=-1, dspaceid=-1;
  float *aux;

  aux = (float *) malloc(NY*NZ*sizeof(float));
  
  if (rank == 0){
    fileid = H5Fopen(filename, H5F_ACC_RDONLY, H5P_DEFAULT);
    if(fileid<0) valid=0;
    if(valid && (dsetid=H5Dopen(fileid,dataset,H5P_DEFAULT))<0) valid=0;
    if(valid && (dspaceid=H5Dget_space(dsetid))<0) valid=0;
    hsize_t actual[2]={0,0};
    if(valid && (H5Sget_simple_extent_ndims(dspaceid)!=2 ||
                 H5Sget_simple_extent_dims(dspaceid,actual,NULL)<0 ||
                 actual[0]!=(hsize_t)NY || actual[1]!=(hsize_t)NZ)) valid=0;
    if(valid && H5Dread(dsetid,H5T_NATIVE_FLOAT,H5S_ALL,H5S_ALL,H5P_DEFAULT,aux)<0) valid=0;
    if(valid)
      for(j=0;j<NY;j++) for(k=0;k<NZ;k++) x[j*NZ+k]=aux[j*NZ+k];
    if(dspaceid>=0) H5Sclose(dspaceid);
    if(dsetid>=0) H5Dclose(dsetid);
    if(fileid>=0) H5Fclose(fileid);
  }

  MPIErr=MPI_Bcast(&valid,1,MPI_INT,0,COMPUTE_COMM);
  if(!valid) {
    if(rank==0) fprintf(stderr,"Reduced velocity dataset '%s' in '%s' is missing or does not have shape %dx%d\n",
                        dataset,filename,NY,NZ);
    MPI_Abort(MPI_COMM_WORLD,1); abort();
  }

  free(aux);
  return MPIErr;
}

int velocity_file_is_reduced(const char *filename, int rank){
  int reduced=0, valid=1;
  if(rank==0) {
    hid_t file=H5Fopen(filename,H5F_ACC_RDONLY,H5P_DEFAULT);
    if(file<0) valid=0;
    else {
      const htri_t plane=H5Lexists(file,"u_kx0",H5P_DEFAULT);
      const htri_t full=H5Lexists(file,"u",H5P_DEFAULT);
      if(plane>0 && full<=0) reduced=1;
      else if(full<=0) valid=0;
      H5Fclose(file);
    }
  }
  MPI_Bcast(&valid,1,MPI_INT,0,COMPUTE_COMM);
  MPI_Bcast(&reduced,1,MPI_INT,0,COMPUTE_COMM);
  if(!valid) {
    if(rank==0) fprintf(stderr,"Velocity file '%s' contains neither a full u dataset nor a reduced u_kx0 dataset\n",filename);
    MPI_Abort(MPI_COMM_WORLD,1); abort();
  }
  return reduced;
}

int read_parallel_float_variables(char *filename, double* time,double* nu,unsigned int* counter, int NX, int NY, int NZ,
			 int rank, int size){
  int MPIErr=MPI_SUCCESS;
  int valid=1;
  hid_t fileid=-1, dsetid=-1, dspaceid=-1;
  if (rank == 0){
    
    fileid = H5Fopen(filename, H5F_ACC_RDONLY, H5P_DEFAULT);
    if(fileid<0) valid=0;

    //Read time

    if(valid && (dsetid=H5Dopen(fileid,"time",H5P_DEFAULT))<0) valid=0;
    if(valid && (dspaceid=H5Dget_space(dsetid))<0) valid=0;
    if(valid && H5Dread(dsetid,H5T_NATIVE_DOUBLE,H5S_ALL,H5S_ALL,H5P_DEFAULT,time)<0) valid=0;
    if(valid) { H5Dclose(dsetid); H5Sclose(dspaceid); }

    //Read viscosity, used to reject checkpoints from another compiled case.

    if(valid && (dsetid=H5Dopen(fileid,"nu",H5P_DEFAULT))<0) valid=0;
    if(valid && (dspaceid=H5Dget_space(dsetid))<0) valid=0;
    if(valid && H5Dread(dsetid,H5T_NATIVE_DOUBLE,H5S_ALL,H5S_ALL,H5P_DEFAULT,nu)<0) valid=0;
    if(valid) { H5Dclose(dsetid); H5Sclose(dspaceid); }
    
    //Read counter
    
    if(valid && (dsetid=H5Dopen(fileid,"n_file",H5P_DEFAULT))<0) valid=0;
    if(valid && (dspaceid=H5Dget_space(dsetid))<0) valid=0;
    if(valid && H5Dread(dsetid,H5T_NATIVE_UINT,H5S_ALL,H5S_ALL,H5P_DEFAULT,counter)<0) valid=0;
    if(valid) { H5Dclose(dsetid); H5Sclose(dspaceid); }
    
      
    if(fileid>=0) H5Fclose(fileid);
  }

  MPIErr=MPI_Bcast(&valid,1,MPI_INT,0,COMPUTE_COMM);
  if(!valid) {
    if(rank==0) fprintf(stderr,"Checkpoint metadata in '%s' is missing or unreadable\n",filename);
    MPI_Abort(MPI_COMM_WORLD,1); abort();
  }

  return MPIErr;
}




