
#include "turH.h"
#include "directionalCorrelation.h"
#include "symmetry.h"
#include "async_checkpoint.h"
// Runtime forcing supplies method selection, frozen RHS coefficients and the
// sampled state attached to each full or asynchronous checkpoint.
#include "forcing_runtime.h"
#include <errno.h>
#include <limits.h>
#include <string.h>
#include <sys/stat.h>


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

void read_checkpoint(vectorField u,double* time_elapsed,int* counter,const char* filename){
  
    vectorField u_host;

    size_t size=NXSIZE*NY*NZ*sizeof(float2);


    u_host.x=(float2*)calloc(1,size);
    u_host.y=(float2*)malloc(size);
    u_host.z=(float2*)malloc(size);
  
   if(RANK==0){
    printf("\nReading checkpoint: %s", filename);
   }
    
    const bool reduced=velocity_file_is_reduced(filename,RANK)!=0;
    if(reduced)
      mpiCheck(read_parallel_float_plane((char *)filename,(float*)u_host.x,"u_kx0",NX,NY,2*NZ,RANK,SIZE),"read checkpoint u kx=0 plane");
    else
      mpiCheck(read_parallel_float_dataset((char *)filename,(float*)u_host.x,"u",NX,NY,2*NZ,RANK,SIZE),"read checkpoint u");
    mpiCheck(read_parallel_float_dataset((char *)filename,(float*)u_host.y,"v",NX,NY,2*NZ,RANK,SIZE),"read checkpoint v");
    mpiCheck(read_parallel_float_dataset((char *)filename,(float*)u_host.z,"w",NX,NY,2*NZ,RANK,SIZE),"read checkpoint w");
    unsigned int count=0;
    double nu=0.0;
    mpiCheck(read_parallel_float_variables((char *)filename,time_elapsed,&nu,&count,NX,NY,NZ,RANK,SIZE),"read checkpoint metadata");
    mpiCheck(MPI_Bcast(time_elapsed,1,MPI_DOUBLE,0,COMPUTE_COMM),"checkpoint time");
    mpiCheck(MPI_Bcast(&nu,1,MPI_DOUBLE,0,COMPUTE_COMM),"checkpoint viscosity");
    mpiCheck(MPI_Bcast(&count,1,MPI_UNSIGNED,0,COMPUTE_COMM),"checkpoint step");
    // Preserve viscosity compatibility except for the explicitly warned
    // changed-energy_in experiment permitted by the forcing restart policy.
    const double expected_nu=1.0/REYNOLDS;
    if(!isfinite(*time_elapsed) || *time_elapsed<0.0 || count>(unsigned int)INT_MAX ||
       !isfinite(nu) || !forcing_restart_viscosity(nu)) {
      if(RANK==0)
        fprintf(stderr,"Invalid or incompatible checkpoint metadata in '%s' (time=%.17g, step=%u, nu=%.17g; expected nu=%.17g)\n",
                filename,*time_elapsed,count,nu,expected_nu);
      MPI_Abort(MPI_COMM_WORLD,1); abort();
    }
    *counter=(int)count;
    
    if(RANK==0){
    printf("\nRestarting simulation at (time,step)=(%.17g,%d)%s",*time_elapsed,*counter,
           reduced ? " from reduced approximate state" : "");
    }
  
    // Validate every stored component before uploading a direct-mode restart.
    // Reduced files contain v/w and u(kx=0); their remaining u is reconstructed
    // after upload. A full saved field is not silently projected or repaired.
    if(forcing_direct_symmetry()) {
        const float2 *fields[3]={u_host.x,u_host.y,u_host.z};
        for(int c=0;c<3;++c) for(size_t i=0;i<size/sizeof(float2);++i)
            if(!isfinite(fields[c][i].x) || !isfinite(fields[c][i].y)) {
                fprintf(stderr,"ERROR: nonfinite checkpoint velocity rank=%d component=%d index=%zu\n",RANK,c,i);
                MPI_Abort(MPI_COMM_WORLD,1);abort();
            }
    }
    cudaCheck(cudaMemcpy(u.x,u_host.x, size, cudaMemcpyHostToDevice),"checkpoint u copy");
    cudaCheck(cudaMemcpy(u.y,u_host.y, size, cudaMemcpyHostToDevice),"MemInfo1_A");
    cudaCheck(cudaMemcpy(u.z,u_host.z, size, cudaMemcpyHostToDevice),"MemInfo1_A");
    if(reduced) recovertFourier(u);
    
    free(u_host.x);
    free(u_host.y);
    free(u_host.z);
    
    return;

}
  


static void write_checkpoint(vectorField u,int counter,double time_elapsed,const checkpoint_targets &targets,bool reduced){

    vectorField u_host;

    size_t size=NXSIZE*NY*NZ*sizeof(float2);


    u_host.x=(float2*)malloc(size);	
    u_host.y=(float2*)malloc(size);
    u_host.z=(float2*)malloc(size);

   const bool checkpoint_timed=hit_timing_active();
   const double capture_start=checkpoint_timed ? hit_timing_now() : 0.0;
   cudaCheck(cudaMemcpy(u_host.x,u.x,size,cudaMemcpyDeviceToHost),"MemInfo1_B");
   cudaCheck(cudaMemcpy(u_host.y,u.y,size,cudaMemcpyDeviceToHost),"MemInfo1_B");
   cudaCheck(cudaMemcpy(u_host.z,u.z,size,cudaMemcpyDeviceToHost),"MemInfo1_B");
   if(checkpoint_timed)
     hit_timing_add(HIT_TIMER_CHECKPOINT_CAPTURE,hit_timing_now()-capture_start,
                    3ull*(unsigned long long)size);
   const double disk_start=checkpoint_timed ? hit_timing_now() : 0.0;
   
   const char *filename=targets.filename;
   char temporary[528];
   snprintf(temporary,sizeof(temporary),"%s.tmp",filename);
   if(RANK==0) prepare_checkpoint_output(targets);
   mpiCheck(MPI_Barrier(COMPUTE_COMM),"prepare checkpoint output");
   if(RANK==0) printf("\nWriting checkpoint: %s",filename);
   double nu=1.0/REYNOLDS;
   if(reduced)
     mpiCheck(wrte_parallel_float_reduced(temporary,u_host,time_elapsed,nu,(unsigned int)counter,NX,NY,2*NZ,RANK,SIZE),"write reduced checkpoint");
   else
     mpiCheck(wrte_parallel_float_all(temporary,u_host,time_elapsed,nu,(unsigned int)counter,NX,NY,2*NZ,RANK,SIZE),"write checkpoint");
   if(RANK==0) publish_checkpoint_output(targets);
   mpiCheck(MPI_Barrier(COMPUTE_COMM),"finalize checkpoint");
   if(checkpoint_timed)
     hit_timing_add(HIT_TIMER_CHECKPOINT_DISK,hit_timing_now()-disk_start,
                    3ull*(unsigned long long)size);
   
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

int RK3step(vectorField u,double* time,int starting_counter,case_config_t *config)
{
	
	double time_elapsed=*time;
        int counter_in=0;
        int counter=starting_counter;
  
	//counter=counter*30;
	printf("initial_time=%d,%e",counter,time_elapsed);

	
	float pi=acos(-1.0f);
	float om=2.0f*pi/N;	
	
	float Delta[3];
	float Delta_1[3];
	float Delta_2[3];
	float Delta_3[3];  

	int frec=2000;

	const int kf=config->forcing_kf;
		
	float dt=0.0f;
	float Cf;	

    FILE *statistics_file = open_statistics(config);
    FILE *spectrum_file = open_energy_spectrum(config);
    directional_correlation_recorder *correlation = open_directional_correlation(config);
    probe_recorder *probes = open_probes(config);
    velocity_pdf_recorder *pdf = open_velocity_pdf(config);
    flow_statistics stats;
    turnover_history turnovers = {};
    budget_history budget = {};
    // Continue sampled/trapezoidal totals only for an unchanged saved experiment;
    // this also retains the preceding sample across a split sampling interval.
    forcing_restore_histories(&budget,&turnovers);
    FILE *budget_file = open_energy_budget(config);
    prepare_statistics_workspace(config->stats_every > 0 || config->budget_enabled,
                                 config->spectrum_enabled ? energy_spectrum_bins() : 0,
                                 config->spectrum_components != 0);
    int last_checkpoint_step = -1;

	//RK2 time steps	
	double start_timer=MPI_Wtime();
 
	if (config->tauS){
	  //	  calcCascadeFluxes(u,uw,r,AUX,time_elapsed,counter,config);
	}



    if(RANK==0) printf("\nRun limits: end time %.17g, maximum %d additional steps\n",config->time,config->max_steps);
	while(counter_in < config->max_steps && time_elapsed < config->time){
	  if(config->timing_enabled &&
	     counter_in==config->timing_warmup_steps && !hit_timing_started()) {
	    cudaCheck(cudaDeviceSynchronize(),"start timing window");
	    mpiCheck(MPI_Barrier(COMPUTE_COMM),"start timing window");
	    hit_timing_begin();
	  }
	  const double step_timer=hit_timing_active() ? hit_timing_now() : 0.0;
	  if(counter_in==1) start_timer=MPI_Wtime(); // Exclude the first step from steady-state timing.
	  double timer=MPI_Wtime();
    const bool sample_statistics = config->stats_every > 0 && counter % config->stats_every == 0;
START_RANGE("RK3_step",0)
START_RANGE("frcng_Dealias",1)
	  const double forcing_timer=hit_timing_active() ? hit_timing_now() : 0.0;
	  hit_gpu_timing_begin(HIT_TIMER_GPU_FORCING_STREAM,compute_stream);
	//Calc forcing	
      // The linear Cf term belongs only to negative damping. Passing Cf=0 for
      // Alvelius removes it from both explicit and implicit RK operators; its
      // additive vector is inserted into each unshifted RHS below.
	  if(config->forcing && !forcing_is_alvelius()){
	    Cf=caclCf(u,AUX,kf,config);
	  }
	  else{
	    Cf = 0.0;
	  }   

	//Initial dealiasing

	dealias(u);	

	//Generate delta for dealiasing	
	
	genDelta(Delta,(unsigned long long)counter);
	

	//printf("\n%f,%f,%f\n",Delta[0],Delta[1],Delta[2]);	
	
	for(int i=0;i<3;i++){
	Delta_1[i]=om*Delta[i];
	Delta_2[i]=om*(Delta[i]+1.0f/3.0f);
	Delta_3[i]=om*(Delta[i]+2.0f/3.0f);}
	hit_gpu_timing_finish(HIT_TIMER_GPU_FORCING_STREAM,compute_stream);
	if(hit_timing_active())
	  hit_timing_add(HIT_TIMER_FORCING_DEALIAS,hit_timing_now()-forcing_timer,0);
END_RANGE
	//First substep	
START_RANGE("1st_sub",2)
    double diagnostics_timer=hit_timing_active() ? hit_timing_now() : 0.0;
START_RANGE("copyVectorField",1)
    const bool sample_budget = config->budget_enabled && counter % config->budget_every == 0;
    if (sample_statistics || sample_budget) collect_spectral_statistics(u, &stats, sample_budget, kf);
    if (sample_statistics) update_turnovers(&stats, time_elapsed, &turnovers);
    // Negative damping can write production now as Cf*forced_power. Alvelius
    // must wait for accepted dt and generated f, while keeping this same K/eps.
    if (sample_budget && !forcing_is_alvelius()) write_energy_budget(budget_file, counter, time_elapsed, Cf, &stats, &budget);
    if (config->spectrum_enabled && counter % config->spectrum_every == 0)
        write_energy_spectrum(spectrum_file, u, counter, time_elapsed, config->spectrum_components);
    if (correlation && counter % config->correlation_every == 0)
        sample_directional_correlation(correlation,u,counter,time_elapsed);

	copyVectorField(uw,u);	
END_RANGE
    if(hit_timing_active())
      hit_timing_add(HIT_TIMER_DIAGNOSTICS,hit_timing_now()-diagnostics_timer,0);
    const double rhs_1=hit_timing_active() ? hit_timing_now() : 0.0;
    hit_gpu_timing_begin(HIT_TIMER_GPU_RHS_STREAM,compute_stream);
START_RANGE("F+Dt",6)
	dt=Fdt(uw,r,Delta_1,Cf,config->CFL,sample_statistics ? &stats.max_speed : NULL,probes,
        sample_statistics ? stats.minimum : NULL, sample_statistics ? stats.maximum : NULL,
        pdf && counter % config->pdf_every == 0 ? pdf : NULL);
END_RANGE
    hit_gpu_timing_finish(HIT_TIMER_GPU_RHS_STREAM,compute_stream);
    if(hit_timing_active()) hit_timing_add(HIT_TIMER_RHS_TOTAL,hit_timing_now()-rhs_1,0);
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
    // Fdt worked on uw, leaving u as the unshifted starting velocity. Generate
    // only AFTER endpoint clipping, using absolute counter for reproducibility.
    // The resulting force remains fixed through all three RK stages.
    if(forcing_is_alvelius()) {
        forcing_generate(u,(unsigned long long)counter,dt,sample_budget);
        forcing_add(r);
        if(sample_budget) {
            const double power=forcing_sample_power();
            flow_statistics budget_stats=stats;
            // Reuse the existing budget writer: its scalar multiplier is one
            // because power already contains <u_n.f_n> + dt/2*<f_n^2>. This is
            // an isolated-force estimator, not exact coupled RK energy input.
            budget_stats.forced_power=power;
            write_energy_budget(budget_file,counter,time_elapsed,1.0,&budget_stats,&budget);
        }
    }
    // Freeze the last sampled histories for any checkpoint of this step.
    forcing_capture_histories(&budget,&turnovers);
    diagnostics_timer=hit_timing_active() ? hit_timing_now() : 0.0;
    if (sample_statistics) write_statistics(statistics_file, time_elapsed, dt, &stats);
    write_probes(probes, counter, time_elapsed, dt);
    if(pdf && counter % config->pdf_every == 0) write_velocity_pdf(pdf,counter,time_elapsed,dt);
    if(hit_timing_active())
      hit_timing_add(HIT_TIMER_DIAGNOSTICS,hit_timing_now()-diagnostics_timer,0);
    double rk_update_timer=hit_timing_active() ? hit_timing_now() : 0.0;
    hit_gpu_timing_begin(HIT_TIMER_GPU_RK_UPDATE,compute_stream);
START_RANGE("RK1",5)
	RK3_step_1(u,uw,r,REYNOLDS,dt,Cf,kf,0);
END_RANGE
    hit_gpu_timing_finish(HIT_TIMER_GPU_RK_UPDATE,compute_stream);
    if(hit_timing_active())
      hit_timing_add(HIT_TIMER_RK_UPDATE,hit_timing_now()-rk_update_timer,0);
    rk_update_timer=hit_timing_active() ? hit_timing_now() : 0.0;
    hit_gpu_timing_begin(HIT_TIMER_GPU_RK_UPDATE,compute_stream);
START_RANGE("RK2",7)
	RK3_step_2(u,uw,r,REYNOLDS,dt,Cf,kf,0);
END_RANGE
    hit_gpu_timing_finish(HIT_TIMER_GPU_RK_UPDATE,compute_stream);
	if(hit_timing_active())
	  hit_timing_add(HIT_TIMER_RK_UPDATE,hit_timing_now()-rk_update_timer,0);
END_RANGE
	//Second substep	
START_RANGE("2nd_sub",3)
	rk_update_timer=hit_timing_active() ? hit_timing_now() : 0.0;
	hit_gpu_timing_begin(HIT_TIMER_GPU_RK_UPDATE,compute_stream);
START_RANGE("RK1",5)
	RK3_step_1(u,uw,r,REYNOLDS,dt,Cf,kf,1); 
END_RANGE
	hit_gpu_timing_finish(HIT_TIMER_GPU_RK_UPDATE,compute_stream);
	if(hit_timing_active())
	  hit_timing_add(HIT_TIMER_RK_UPDATE,hit_timing_now()-rk_update_timer,0);
START_RANGE("F",6)	
	const double rhs_2=hit_timing_active() ? hit_timing_now() : 0.0;
	hit_gpu_timing_begin(HIT_TIMER_GPU_RHS_STREAM,compute_stream);
	F(u,r,Delta_2);
    // F has undone its dealiasing phase shift; add the SAME unshifted f to
    // the fresh nonlinear RHS. RK3_step_1 consumes the preceding RHS history,
    // so all current/history uses see this accepted step fixed realization.
    forcing_add(r);
	hit_gpu_timing_finish(HIT_TIMER_GPU_RHS_STREAM,compute_stream);
	if(hit_timing_active()) hit_timing_add(HIT_TIMER_RHS_TOTAL,hit_timing_now()-rhs_2,0);
END_RANGE
START_RANGE("RK2",7)
	rk_update_timer=hit_timing_active() ? hit_timing_now() : 0.0;
	hit_gpu_timing_begin(HIT_TIMER_GPU_RK_UPDATE,compute_stream);
	RK3_step_2(u,uw,r,REYNOLDS,dt,Cf,kf,1); 
	hit_gpu_timing_finish(HIT_TIMER_GPU_RK_UPDATE,compute_stream);
END_RANGE
	if(hit_timing_active())
	  hit_timing_add(HIT_TIMER_RK_UPDATE,hit_timing_now()-rk_update_timer,0);
END_RANGE	
	//Third substep
START_RANGE("3rd_sub",4)
	rk_update_timer=hit_timing_active() ? hit_timing_now() : 0.0;
	hit_gpu_timing_begin(HIT_TIMER_GPU_RK_UPDATE,compute_stream);
START_RANGE("RK1",5)
	RK3_step_1(u,uw,r,REYNOLDS,dt,Cf,kf,2); 
END_RANGE
	hit_gpu_timing_finish(HIT_TIMER_GPU_RK_UPDATE,compute_stream);
	if(hit_timing_active())
	  hit_timing_add(HIT_TIMER_RK_UPDATE,hit_timing_now()-rk_update_timer,0);
START_RANGE("F",6)
	const double rhs_3=hit_timing_active() ? hit_timing_now() : 0.0;
	hit_gpu_timing_begin(HIT_TIMER_GPU_RHS_STREAM,compute_stream);
	F(u,r,Delta_3);
    // F has undone its dealiasing phase shift; add the SAME unshifted f to
    // the fresh nonlinear RHS. RK3_step_1 consumes the preceding RHS history,
    // so all current/history uses see this accepted step fixed realization.
    forcing_add(r);
	hit_gpu_timing_finish(HIT_TIMER_GPU_RHS_STREAM,compute_stream);
	if(hit_timing_active()) hit_timing_add(HIT_TIMER_RHS_TOTAL,hit_timing_now()-rhs_3,0);
END_RANGE
START_RANGE("RK2",7)
	rk_update_timer=hit_timing_active() ? hit_timing_now() : 0.0;
	hit_gpu_timing_begin(HIT_TIMER_GPU_RK_UPDATE,compute_stream);
	RK3_step_2(u,uw,r,REYNOLDS,dt,Cf,kf,2); 
	hit_gpu_timing_finish(HIT_TIMER_GPU_RK_UPDATE,compute_stream);
END_RANGE
	if(hit_timing_active())
	  hit_timing_add(HIT_TIMER_RK_UPDATE,hit_timing_now()-rk_update_timer,0);
END_RANGE
START_RANGE("projFourier",5)	
	const double projection_timer=hit_timing_active() ? hit_timing_now() : 0.0;
	hit_gpu_timing_begin(HIT_TIMER_GPU_PROJECTION,compute_stream);
	//Project fourier to ensure continuity
	projectFourier(u);
	hit_gpu_timing_finish(HIT_TIMER_GPU_PROJECTION,compute_stream);
	if(hit_timing_active())
	  hit_timing_add(HIT_TIMER_PROJECTION,hit_timing_now()-projection_timer,0);
END_RANGE
START_RANGE("imposeSymetry",5)
    // counter is the pre-step absolute index. Repair after 1000, 2000, ...
    // completed steps; direct fresh starts were already repaired in setUp.
    // Legacy scheduling remains available for old-method ground-truth runs.
    if(forcing_direct_symmetry()) {
        if((counter+1)%1000==0) directSymmetry(u);
    } else if(counter%1000==0) imposeSymetry(u);
    // Finish queued numerical/status checks before advancing the accepted
    // counter or publishing a checkpoint. nullptr/no generator is a no-op.
    forcing_complete((unsigned long long)counter);
END_RANGE	
	counter++;
        counter_in++;
    // The integrator uses float dt; keep the final clock at the double-precision
    // requested endpoint rather than taking another step for float roundoff.
    time_elapsed=reaches_end ? config->time : time_elapsed+(double)dt;
END_RANGE
	if(hit_timing_active()) hit_timing_add(HIT_TIMER_RK_STEP,hit_timing_now()-step_timer,0);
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

	//Write restart state after completed RK3 steps.
    const bool final_restart=config->checkpoints_write_final &&
        (counter_in>=config->max_steps || time_elapsed>=config->time);
    const bool restart_due=final_restart ||
        (config->checkpoints_every>0 && counter%config->checkpoints_every==0);
    const bool snapshot_due=config->snapshots_enabled && counter%config->snapshots_every==0;
    if (restart_due || snapshot_due) {
        // Capture once for the union of cadences. Only restart_due marks the
        // final restart as satisfied; a snapshot-only step must not suppress it.
        const checkpoint_targets targets=checkpoint_output_targets(config,counter,restart_due,snapshot_due);
	const double checkpoint_timer=hit_timing_active() ? hit_timing_now() : 0.0;
	if(async_checkpoint_enabled())
	  async_checkpoint_submit(u.x,u.y,u.z,counter,time_elapsed,
	                          targets,config->checkpoints_reduced);
	else
	  write_checkpoint(u,counter,time_elapsed,targets,config->checkpoints_reduced);
	if(hit_timing_active())
	  hit_timing_add(HIT_TIMER_CHECKPOINT_IO,hit_timing_now()-checkpoint_timer,0);
        if(restart_due) last_checkpoint_step = counter;
    }


	}

    if (config->checkpoints_write_final && last_checkpoint_step != counter)
    {
        // Zero-step invocations can still request a final restart. Nonempty
        // runs already coalesce their final restart with any snapshot above.
        const checkpoint_targets targets=checkpoint_output_targets(config,counter,true,false);
        const double checkpoint_timer=hit_timing_active() ? hit_timing_now() : 0.0;
        if(async_checkpoint_enabled())
          async_checkpoint_submit(u.x,u.y,u.z,counter,time_elapsed,
                                  targets,config->checkpoints_reduced);
        else
          write_checkpoint(u,counter,time_elapsed,targets,config->checkpoints_reduced);
        if(hit_timing_active())
          hit_timing_add(HIT_TIMER_CHECKPOINT_IO,hit_timing_now()-checkpoint_timer,0);
    }

	
  double total_timer=MPI_Wtime()-start_timer;
  if(RANK==0){
          printf("\nTotal time: %3.6f sec, Average: %3.6f sec/iter \n\n",total_timer,total_timer/(double)(counter_in>1 ? counter_in-1 : 1));
	}
    close_velocity_pdf(pdf);
    close_probes(probes);
    close_statistics(statistics_file);
    close_directional_correlation(correlation);
    close_statistics(spectrum_file);
    close_statistics(budget_file);
    const double statistics_cleanup_start=hit_timing_active() ? hit_timing_now() : 0.0;
    release_statistics_workspace();
    if(hit_timing_active())
        hit_timing_add(HIT_TIMER_DIAGNOSTICS,hit_timing_now()-statistics_cleanup_start,0);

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

