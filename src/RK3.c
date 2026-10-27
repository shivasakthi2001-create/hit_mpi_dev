
#include "turH.h"
#include <string.h>


//RK2 CODE

static vectorField uw;
static vectorField r;
extern float2* aux_dev[6];
float* umax;
float* umax_d;


void RK3setup(void)
{
	

	size_t size=NXSIZE*NY*NZ*sizeof(float2);

        float2* uw_buffer;
        CHECK_CUDART( cudaMalloc( (void**)&uw_buffer, 3*size) );
        uw.x = uw_buffer;
        uw.y = uw.x + (size_t)NXSIZE*NY*NZ;
        uw.z = uw.y + (size_t)NXSIZE*NY*NZ;

	//cudaCheck(cudaMalloc( (void**)&uw.x,size),"malloc_t1");
	//cudaCheck(cudaMalloc( (void**)&uw.y,size),"malloc_t1");
	//cudaCheck(cudaMalloc( (void**)&uw.z,size),"malloc_t1");
       	
	set2zero(uw.x);
	set2zero(uw.y);
	set2zero(uw.z);

        float2* r_buffer;
        CHECK_CUDART( cudaMalloc( (void**)&r_buffer, 3*size) );
        
        r.x = r_buffer;
        r.y = r.x + (size_t)NXSIZE*NY*NZ;
        r.z = r.y + (size_t)NXSIZE*NY*NZ;
	
//	cudaCheck(cudaMalloc( (void**)&r.x,size),"malloc_t1");
//	cudaCheck(cudaMalloc( (void**)&r.y,size),"malloc_t1");
//	cudaCheck(cudaMalloc( (void**)&r.z,size),"malloc_t1");

	set2zero(r.x);
	set2zero(r.y);
	set2zero(r.z);

        umax=(float*)malloc(10*sizeof(float));
        CHECK_CUDART( cudaHostRegister(umax, 10*sizeof(float), 0) );
        CHECK_CUDART( cudaMalloc( (void**)&umax_d, 10*sizeof(float)) );

	return;

}

static void calcCascadeFluxes(vectorField u,vectorField a,vectorField b,
			      float2* aux,float time,int counter, case_config_t *config){


  float eta=pow(REYNOLDS,-3.0f/4.0f)*pow(ENERGY_IN,-1.0f/4.0f);
  
  float alpha[6]={10.f*eta,20.f*eta,40.f*eta,80.f*eta,160.0f*eta,320.0f*eta};
  float tauS[6];
  float T[6];
  char thispath[100];
  
  
  for(int i=0;i<6;i++){
    tauS[i]=calc_tauS(u,a,b,aux,alpha[i]);
    //T[i]=calc_T(u,a,b,aux,alpha[i]);
    
  }
  
  FILE* fp_tauS;
  FILE* fp_T;
  
  if(RANK==0){
    strcpy(thispath,config->path);
    fp_tauS=fopen(strcat(thispath,"/tauS.dat"),"a");
    /* strcpy(thispath,config->path); */
    /* fp_T=fopen(strcat(thispath,"/T.dat"),"a"); */
    strcpy(thispath,config->path);
    printf("TauS path: %s",strcat(thispath,"/tauS.dat"));
    
    fprintf(fp_tauS,"%05d %e %e %e %e %e %e %e\n ",counter,time,tauS[0],tauS[1],tauS[2],tauS[3],tauS[4],tauS[5]);
    //    fprintf(fp_T,"%05d %e %e %e %e %e %e %e\n ",counter,time,T[0],T[1],T[2],T[3],T[4],T[5]);
    
    fclose(fp_tauS);
    // fclose(fp_T);
    
  }
  
}

static void readTime(int* counter,double* time,const char *filename){

  FILE* fp;
  if(RANK==0) {
  fp=fopen(filename,"r");
  if (fp == NULL) {
    	printf("No time file");
  *counter=0;
  *time=0.0;
  }else{
  if(fscanf(fp,"%d",counter)!=1 || fscanf(fp,"%lf",time)!=1 ||
     *counter<0 || !isfinite(*time) || *time<0) {
    fprintf(stderr,"Invalid restart counter '%s': expected nonnegative step and finite time\n",filename);
    MPI_Abort(MPI_COMM_WORLD,1); abort();
  }
  fclose(fp);
  }
  }
  mpiCheck(MPI_Bcast(counter,1,MPI_INT,0,MPI_COMM_WORLD),"restart counter");
  mpiCheck(MPI_Bcast(time,1,MPI_DOUBLE,0,MPI_COMM_WORLD),"restart time");
       	
  
}

static void writeTime(int counter,double time,const char *filename){

  ensure_output_parent(filename);
  FILE* fp;
  fp=fopen(filename,"w");
  if(!fp) {
    fprintf(stderr,"Cannot write restart counter '%s'\n",filename);
    MPI_Abort(MPI_COMM_WORLD,1); abort();
  }
  fprintf(fp,"%d\n",counter);
  fprintf(fp,"%.17g\n",time);
  fclose(fp);

}

void readU(vectorField u,double* time_elapsed,int* counter,const char* folder,case_config_t *config){
  
    vectorField u_host;

    size_t size=NXSIZE*NY*NZ*sizeof(float2);


    u_host.x=(float2*)malloc(size); 
    u_host.y=(float2*)malloc(size);
    u_host.z=(float2*)malloc(size);
  
   char filename[256];
   char filenumber[256];
   strcpy(filename,folder);
   sprintf(filenumber,"hit.1024.%05d.h5",*counter);
   strcat(filename,filenumber);
  
   if(RANK==0){
    printf("\nReading from: %s", filename);
   }
    
    mpiCheck(read_parallel_float_plane(filename,(float*)u_host.x,"u",NX,NY,2*NZ,RANK,SIZE),"write");
    mpiCheck(read_parallel_float_dataset(filename,(float*)u_host.y,"v",NX,NY,2*NZ,RANK,SIZE),"write");
    mpiCheck(read_parallel_float_dataset(filename,(float*)u_host.z,"w",NX,NY,2*NZ,RANK,SIZE),"write");
    unsigned int count;
    double *nu;
    mpiCheck(read_parallel_float_variables(filename,time_elapsed,nu,&count,NX,NY,NZ,RANK,SIZE),"write");
    *counter=(int)count;
    
    if(RANK==0){
    printf("\nStarting simulation at (time,counter,Re)=%e,%d,%e",*time_elapsed,*counter,1.0/(*nu));
    }
  
    cudaCheck(cudaMemcpy(u.x,u_host.x, NY*NZ*sizeof(float2), cudaMemcpyHostToDevice),"MemInfo1_A");
    cudaCheck(cudaMemcpy(u.y,u_host.y, size, cudaMemcpyHostToDevice),"MemInfo1_A");
    cudaCheck(cudaMemcpy(u.z,u_host.z, size, cudaMemcpyHostToDevice),"MemInfo1_A");
  
    recovertFourier(u);
    dealias(u);
    
    free(u_host.x);
    free(u_host.y);
    free(u_host.z);
    
    return;

}
  


static void writeU(vectorField u,int counter,double time_elapsed,const char* folder,case_config_t *config){

    vectorField u_host;

    size_t size=NXSIZE*NY*NZ*sizeof(float2);


    u_host.x=(float2*)malloc(size);	
    u_host.y=(float2*)malloc(size);
    u_host.z=(float2*)malloc(size);

   cudaCheck(cudaMemcpy(u_host.x,u.x,size,cudaMemcpyDeviceToHost),"MemInfo1_B");
   cudaCheck(cudaMemcpy(u_host.y,u.y,size,cudaMemcpyDeviceToHost),"MemInfo1_B");
   cudaCheck(cudaMemcpy(u_host.z,u.z,size,cudaMemcpyDeviceToHost),"MemInfo1_B");
   
   char filename[256];
   char filenumber[256];
   const size_t folder_length=strlen(folder);
   const char *separator=(folder_length && folder[folder_length-1]!='/' && folder[folder_length-1]!='\\') ? "/" : "";
   sprintf(filenumber,"hit.1024.%05d.h5",counter);
   if(snprintf(filename,sizeof(filename),"%s%s%s",folder,separator,filenumber)>=(int)sizeof(filename)) {
     fprintf(stderr,"Snapshot output path is too long\n");
     MPI_Abort(MPI_COMM_WORLD,1); abort();
   }
   if(RANK==0) ensure_output_parent(filename);
   mpiCheck(MPI_Barrier(MPI_COMM_WORLD),"create snapshot output directory");
   if(RANK==0){
    printf("\nWriting to: %s", filename);
   }
   
   
   double nu=1.0/REYNOLDS;
   mpiCheck(wrte_parallel_float_all(filename,u_host,time_elapsed,nu,(unsigned int)counter,NX,NY,2*NZ,RANK,SIZE),"write");
   
   /*
   char filename_U[128];
   char filename_V[128];
   char filename_W[128];

   sprintf(filename_U,"./Ux.%05d.h5",counter);
   sprintf(filename_V,"./Uy.%05d.h5",counter);
   sprintf(filename_W,"./Uz.%05d.h5",counter);
   

   if (RANK == 0){ printf("Writing data number %d.\n",counter);}
   
      mpiCheck(wrte_parallel_float_plane(filename_U,(float*)u_host.x,NY,2*NZ,RANK,SIZE),"write");
      mpiCheck(wrte_parallel_float(filename_V,(float*)u_host.y,NX,NY,2*NZ,RANK,SIZE),"write");
      mpiCheck(wrte_parallel_float(filename_W,(float*)u_host.z,NX,NY,2*NZ,RANK,SIZE),"write");
   
   if (RANK==0){   
      
   char filename_time[128]; 
   sprintf(filename_time,"./time.%05d.bin",counter);

   FILE* fp;
   fp=fopen(filename_time,"w");
   fwrite((const void *)&time_elapsed,sizeof(double),1,fp);
   fclose(fp);
   
   char filename_counter[128]; 
   sprintf(filename_counter,"./counter.%05d.bin",counter);

   fp=fopen(filename_counter,"w");
   fwrite((const void *)&counter,sizeof(int),1,fp);
   fclose(fp);
      
   }
   */
   
   free((void* )u_host.x);
   free((void* )u_host.y);
   free((void* )u_host.z);




}

int RK3step(vectorField u,float* time, case_config_t *config)
{
	
	static double time_elapsed=0.0f;
	//static int counter=0;	
        int counter_in=0;
        int counter=0;


	readTime(&counter,&time_elapsed,config->restart_file);
  
	//counter=200;
	//readU(u,&time_elapsed,&counter,"./",config);
  
	//counter=counter*30;
	printf("initial_time=%d,%e",counter,time_elapsed);

	
	float pi=acos(-1.0f);
	float om=2.0f*pi/N;	
	
	float Delta[3];
	float Delta_1[3];
	float Delta_2[3];
	float Delta_3[3];  

	int frec=2000;

	int kf=2;
		
	float dt=0.0f;
	float Cf;	

    FILE *statistics_file = open_statistics(config);
    FILE *spectrum_file = open_energy_spectrum(config);
    probe_recorder *probes = open_probes(config);
    flow_statistics stats;
    turnover_history turnovers = {};
    budget_history budget = {};
    FILE *budget_file = open_energy_budget(config);
    int last_snapshot_step = -1;

	//RK2 time steps	
	double start_timer=MPI_Wtime();
 
	if (config->tauS){
	  //	  calcCascadeFluxes(u,uw,r,AUX,time_elapsed,counter,config);
	}



    if(RANK==0) printf("\nRun limits: end time %.17g, maximum %d additional steps\n",config->time,config->max_steps);
	while(counter_in < config->max_steps && time_elapsed < config->time){
	  if(counter_in==1) start_timer=MPI_Wtime(); // Exclude the first step from steady-state timing.
	  double timer=MPI_Wtime();
    const bool sample_statistics = config->stats_every > 0 && counter % config->stats_every == 0;
START_RANGE("RK3_step",0)
START_RANGE("frcng_Dealias",1)
	//Calc forcing	
	  if(config->forcing){
	    Cf=caclCf(u,AUX,kf,config);
	  }
	  else{
	    Cf = 0.0;
	  }   

	//Initial dealiasing

	dealias(u);	

	//Generate delta for dealiasing	
	
	genDelta(Delta);
	

	//printf("\n%f,%f,%f\n",Delta[0],Delta[1],Delta[2]);	
	
	for(int i=0;i<3;i++){
	Delta_1[i]=om*Delta[i];
	Delta_2[i]=om*(Delta[i]+1.0f/3.0f);
	Delta_3[i]=om*(Delta[i]+2.0f/3.0f);}
END_RANGE
	//First substep	
START_RANGE("1st_sub",2)
START_RANGE("copyVectorField",1)
    const bool sample_budget = config->budget_enabled && counter % config->budget_every == 0;
    if (sample_statistics || sample_budget) collect_spectral_statistics(u, &stats, sample_budget, kf);
    if (sample_statistics) update_turnovers(&stats, time_elapsed, &turnovers);
    if (sample_budget) write_energy_budget(budget_file, counter, time_elapsed, Cf, &stats, &budget);
    if (config->spectrum_enabled && counter % config->spectrum_every == 0)
        write_energy_spectrum(spectrum_file, u, counter, time_elapsed, config->spectrum_components);

	copyVectorField(uw,u);	
END_RANGE
START_RANGE("F+Dt",6)
	dt=Fdt(uw,r,Delta_1,Cf,config->CFL,sample_statistics ? &stats.max_speed : NULL,probes,
        sample_statistics ? stats.minimum : NULL, sample_statistics ? stats.maximum : NULL);
END_RANGE
    if (!isfinite(dt) || dt<=0) {
        fprintf(stderr,"RK3 requires a finite positive timestep; got %.9g\n",dt);
        MPI_Abort(MPI_COMM_WORLD,1); abort();
    }
    const double remaining=config->time-time_elapsed;
    const bool reaches_end=(double)dt>=remaining;
    if (reaches_end) {
        dt=(float)remaining;
        if((double)dt>remaining) dt=nextafterf(dt,0.0f);
    }
    if (dt<=0) {
        fprintf(stderr,"Remaining simulation time is too small for a float timestep\n");
        MPI_Abort(MPI_COMM_WORLD,1); abort();
    }
    if (sample_statistics) write_statistics(statistics_file, time_elapsed, dt, &stats);
    write_probes(probes, counter, time_elapsed, dt);
START_RANGE("RK1",5)
	RK3_step_1(u,uw,r,REYNOLDS,dt,Cf,kf,0);
END_RANGE
START_RANGE("RK2",7)
	RK3_step_2(u,uw,r,REYNOLDS,dt,Cf,kf,0);
END_RANGE
END_RANGE
	//Second substep	
START_RANGE("2nd_sub",3)
START_RANGE("RK1",5)
	RK3_step_1(u,uw,r,REYNOLDS,dt,Cf,kf,1); 
END_RANGE
START_RANGE("F",6)	
	F(u,r,Delta_2); 
END_RANGE
START_RANGE("RK2",7)
	RK3_step_2(u,uw,r,REYNOLDS,dt,Cf,kf,1); 
END_RANGE
END_RANGE	
	//Third substep
START_RANGE("3rd_sub",4)
START_RANGE("RK1",5)
	RK3_step_1(u,uw,r,REYNOLDS,dt,Cf,kf,2); 
END_RANGE
START_RANGE("F",6)
	F(u,r,Delta_3); 
END_RANGE
START_RANGE("RK2",7)
	RK3_step_2(u,uw,r,REYNOLDS,dt,Cf,kf,2); 
END_RANGE
END_RANGE
START_RANGE("projFourier",5)	
	//Project fourier to ensure continuity
	projectFourier(u);
END_RANGE
START_RANGE("imposeSymetry",5)
	if(counter%1000==0){	
	imposeSymetry(u);}
END_RANGE	
	counter++;
        counter_in++;
    // The integrator uses float dt; keep the final clock at the double-precision
    // requested endpoint rather than taking another step for float roundoff.
    time_elapsed=reaches_end ? config->time : time_elapsed+(double)dt;
END_RANGE
timer = MPI_Wtime()-timer;
	if(RANK==0 /*&& counter%10==0*/){
          printf("Timer: %3.4f sec ",timer);
	  printf("Timestep: %d,%d ",counter,counter_in);
	  printf("Simulation time: %f, ",time_elapsed);
	  printf("Forcing coefficient: %3.8f\n",Cf);
	}
	//End of step
	if (counter%100==0 && config->tauS){
        //calcCascadeFluxes(u,uw,r,AUX,time_elapsed,counter,config);
	}

	//Write movie data
    if (config->snapshots_every > 0 && counter % config->snapshots_every == 0) {
        // Use the actual simulation step so interval changes cannot alias indices.
        writeU(u,counter,time_elapsed,config->snapshot_directory,config);
        last_snapshot_step = counter;
    }


	}

    if (config->snapshots_write_final && last_snapshot_step != counter)
        writeU(u,counter,time_elapsed,config->snapshot_directory,config);

	
  double total_timer=MPI_Wtime()-start_timer;
  if(RANK==0){
          printf("\nTotal time: %3.6f sec, Average: %3.6f sec/iter \n\n",total_timer,total_timer/(double)(counter_in>1 ? counter_in-1 : 1));
	}
    close_probes(probes);
    close_statistics(statistics_file);
    close_statistics(spectrum_file);
    close_statistics(budget_file);

	*time=time_elapsed;

    if(RANK==0) {
        printf("Stopped after %d additional steps: %s (time %.17g, step %d)\n",
               counter_in,time_elapsed>=config->time ? "simulation time limit reached" : "step limit reached",time_elapsed,counter);
        writeTime(counter,time_elapsed,config->restart_file);
    }

        printf("final_time=%d,%e",counter,time_elapsed);
	

	if (RANK == 0){ printf("RK iterations finished.\n");}

	return counter;	
	
}

