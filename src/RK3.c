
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

        umax=(float*)malloc(4*sizeof(float));
        CHECK_CUDART( cudaHostRegister(umax, 4*sizeof(float), 0) );
        CHECK_CUDART( cudaMalloc( (void**)&umax_d, 4*sizeof(float)) );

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

static float calcDt(vectorField uw,float Cf){	
	
	const float cfl=0.5;
	float dt=0.0f;

	float dtc=0.0f;	
	float dtf=0.0f;
	float dtv=0.0f;	
	
	float N3= (float) N*N*N;
#if 0
        float* uwx = (float*)malloc(2*NXSIZE*NY*NZ*sizeof(float));
        float* uwy = (float*)malloc(2*NXSIZE*NY*NZ*sizeof(float));
        float* uwz = (float*)malloc(2*NXSIZE*NY*NZ*sizeof(float));
        CHECK_CUDART( cudaMemcpy( uwx, (float*)uw.x,2*NXSIZE*NY*NZ*sizeof(float), cudaMemcpyDeviceToHost) );
        CHECK_CUDART( cudaMemcpy( uwy, (float*)uw.y,2*NXSIZE*NY*NZ*sizeof(float), cudaMemcpyDeviceToHost) );
        CHECK_CUDART( cudaMemcpy( uwz, (float*)uw.z,2*NXSIZE*NY*NZ*sizeof(float), cudaMemcpyDeviceToHost) );

        for(int i=0; i<3; i++) umax[i] = 0.f;

        for(int i=0; i<2*NXSIZE*NY*NZ; i++){
           if(fabs(uwx[i]) > umax[0]) umax[0] = uwx[i];
           if(fabs(uwy[i]) > umax[1]) umax[1] = uwy[i];
           if(fabs(uwz[i]) > umax[2]) umax[2] = uwz[i]; 
        }	
        free(uwx); free(uwy); free(uwz);

        reduceMAX(&umax[0],&umax[1],&umax[2]);

        if(RANK == 0 /*&& counter%10==0*/){
        printf("\nCPU: Vmax=( %3.8f, %3.8f, %3.8f )\n",umax[0]/N3,umax[1]/N3,umax[2]/N3);
        }
#endif
#if 0
	//float* umax=(float*)malloc(4*sizeof(float));
        calcUmax(uw,umax,umax+1,umax+2);

//        if(RANK == 0 /*&& counter%10==0*/){
//        printf("\nOLD: Vmax=( %3.8f, %3.8f, %3.8f )\n",umax[0]/N3,umax[1]/N3,umax[2]/N3);
//        }
//#endif
//#if 0
#else
        calc_Umax2(uw, (float*)aux_dev[0]);

        CHECK_CUDART( cudaMemcpy(umax,(float*)aux_dev[0],3*sizeof(float),cudaMemcpyDeviceToHost) );

        //MPI REDUCE
        reduceMAX(&umax[0],&umax[1],&umax[2]);	
#endif
	float c=(fabs(umax[0]/N3)+fabs(umax[1]/N3)+fabs(umax[2]/N3));
	
	dtc=cfl/((N/3.0f)*c);	
	dtv=cfl*REYNOLDS/((N/3.0f)*(N/3.0f));
	dtf=cfl/Cf;	

	if(RANK == 0 /*&& counter%10==0*/){
	printf("\nVmax=( %3.8f, %3.8f, %3.8f )\n",umax[0]/N3,umax[1]/N3,umax[2]/N3);
	}
	
	dt=fmin(dtc,dtv);
	dt=fmin(dt,dtf);

	//free(umax);

	return dt;

}

static void readTime(int* counter,double* time){

  FILE* fp;
  fp=fopen("./timeCounter.out","r");
  if (fp == NULL) {
    	printf("No time file");
  *counter=0;
  *time=0.0;
  }else{
  fscanf(fp,"%d\n",counter);
  fscanf(fp,"%lf\n",time);
  fclose(fp);
  }
       	
  
}

static void writeTime(int counter,double time){

  FILE* fp;
  fp=fopen("./timeCounter.out","w");
  fprintf(fp,"%d\n",counter);
  fprintf(fp,"%lf\n",time);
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
   strcpy(filename,folder);
   sprintf(filenumber,"hit.1024.%05d.h5",counter);
   strcat(filename,filenumber);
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


	readTime(&counter,&time_elapsed);
  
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
	double start_timer;
 
	if (config->tauS){
	  //	  calcCascadeFluxes(u,uw,r,AUX,time_elapsed,counter,config);
	}



	//while(time_elapsed < *time){
	while(counter_in < 500){
	  if(counter_in==1) start_timer=MPI_Wtime();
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
	dt=Fdt(uw,r,Delta_1,Cf,sample_statistics ? &stats.max_speed : NULL,probes);
END_RANGE
//START_RANGE("Dt",2)
//	dt=calcDt(uw,Cf);	
//END_RANGE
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
	time_elapsed+=(double)dt;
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
        writeU(u,counter,time_elapsed,"./",config);
        last_snapshot_step = counter;
    }


	}

    if (config->snapshots_write_final && last_snapshot_step != counter)
        writeU(u,counter,time_elapsed,"./",config);

	
  double total_timer=MPI_Wtime()-start_timer;
  if(RANK==0){
          printf("\nTotal time: %3.6f sec, Average: %3.6f sec/iter \n\n",total_timer,total_timer/(double)(counter-1));
	}
    close_probes(probes);
    close_statistics(statistics_file);
    close_statistics(spectrum_file);
    close_statistics(budget_file);

	*time=time_elapsed;

	writeTime(counter,time_elapsed);

        printf("final_time=%d,%e",counter,time_elapsed);
	

	if (RANK == 0){ printf("RK iterations finished.\n");}

	return counter;	
	
}

