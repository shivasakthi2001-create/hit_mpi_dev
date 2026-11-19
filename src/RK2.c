
#include "turH.h"


//RK2 CODE

static vectorField uw;
static vectorField r;


void RK2setup(void)
{
	

	size_t size=NXSIZE*NY*NZ*sizeof(float2);

	cudaCheck(cudaMalloc( (void**)&uw.x,size),"malloc_t1");
	cudaCheck(cudaMalloc( (void**)&uw.y,size),"malloc_t1");
	cudaCheck(cudaMalloc( (void**)&uw.z,size),"malloc_t1");
	
	set2zero(uw.x);
	set2zero(uw.y);
	set2zero(uw.z);

	cudaCheck(cudaMalloc( (void**)&r.x,size),"malloc_t1");
	cudaCheck(cudaMalloc( (void**)&r.y,size),"malloc_t1");
	cudaCheck(cudaMalloc( (void**)&r.z,size),"malloc_t1");

	set2zero(r.x);
	set2zero(r.y);
	set2zero(r.z);

	return;

}


static float calcDt(vectorField uw,vectorField u, case_config_t *config){	
	
	const float cfl = config->CFL;
	float dt=0.0f;

	float dtc=0.0f;	
	float dtf=0.0f;
	float dtv=0.0f;	
	
	float N3=(float)N*(float)N*(float)N;
	
	float* umax=(float*)malloc(3*sizeof(float));
	
	calcUmax(uw,umax,umax+1,umax+2);

	float c=(fabs(umax[0]/N3)+fabs(umax[1]/N3)+fabs(umax[2]/N3));
	
	dtc=cfl/((N/3)*c);	
	dtv=cfl*REYNOLDS/((N/3)*(N/3));
	/*
	if(RANK == 0){
	printf("\nVmax=(%f,%f,%f)\n",umax[0]/N3,umax[1]/N3,umax[2]/N3);
	}
	*/
	dt=fmin(dtc,dtv);
	//dt=fmin(dt,dtf);

	free(umax);

	return dt;

}


int RK2step(vectorField u,float* time, case_config_t *config)
{
	
	static double time_elapsed=0.0;
	static int counter=0;
    int counter_in=0;

	float pi=acos(-1.0f);
	float om=2.0f*pi/N;	
	
	float* Delta=(float*)malloc(3*sizeof(float));
	float* Delta_1=(float*)malloc(3*sizeof(float));
	float* Delta_2=(float*)malloc(3*sizeof(float));	

	int frec=2000;

	const int kf=config->forcing_kf;
		
	float dt=0.0f;
	float Cf;	

    FILE *statistics_file = open_statistics(config);
    FILE *spectrum_file = open_energy_spectrum(config);
    probe_recorder *probes = open_probes(config);
    velocity_pdf_recorder *pdf = open_velocity_pdf(config);
    flow_statistics stats;
    turnover_history turnovers = {};
    budget_history budget = {};
    FILE *budget_file = open_energy_budget(config);
    prepare_statistics_workspace(config->stats_every > 0 || config->budget_enabled,
                                 config->spectrum_enabled ? energy_spectrum_bins() : 0,
                                 config->spectrum_components != 0);

	//RK2 time steps	

	while(counter_in < config->max_steps && time_elapsed < config->time){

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
	
	genDelta(Delta,(unsigned long long)counter);
	

	//printf("\n%f,%f,%f\n",Delta[0],Delta[1],Delta[2]);	
	
	for(int i=0;i<3;i++){
	Delta_1[i]=om*Delta[i];
	Delta_2[i]=om*(Delta[i]+0.5f);}
	
	//First substep

    const bool sample_statistics = config->stats_every > 0 && counter % config->stats_every == 0;
    const bool sample_budget = config->budget_enabled && counter % config->budget_every == 0;
    if (sample_statistics || sample_budget) collect_spectral_statistics(u, &stats, sample_budget, kf);
    if (sample_statistics) update_turnovers(&stats, time_elapsed, &turnovers);
    if (sample_budget) write_energy_budget(budget_file, counter, time_elapsed, Cf, &stats, &budget);
    if (config->spectrum_enabled && counter % config->spectrum_every == 0)
        write_energy_spectrum(spectrum_file, u, counter, time_elapsed, config->spectrum_components);

	copyVectorField(uw,u);	

	F(uw,r,Delta_1,sample_statistics ? &stats.max_speed : NULL,probes,
        sample_statistics ? stats.minimum : NULL, sample_statistics ? stats.maximum : NULL,
        pdf && counter % config->pdf_every == 0 ? pdf : NULL);

	dt=calcDt(uw,u,config);
    if(!isfinite(dt) || dt<=0) {fprintf(stderr,"Invalid RK2 timestep\n");MPI_Abort(MPI_COMM_WORLD,1);abort();}
    const double remaining=config->time-time_elapsed;
    const bool reaches_end=(double)dt>=remaining;
    if(reaches_end) {
        dt=(float)remaining;
        if((double)dt>remaining) dt=nextafterf(dt,0.0f);
    }
    if(dt<=0) {fprintf(stderr,"Remaining time is too small for a float timestep\n");MPI_Abort(MPI_COMM_WORLD,1);abort();}

    if (sample_statistics) write_statistics(statistics_file, time_elapsed, dt, &stats);
    write_probes(probes, counter, time_elapsed, dt);
    if(pdf && counter % config->pdf_every == 0) write_velocity_pdf(pdf,counter,time_elapsed,dt);

	RK2_step_1(uw,u,r,REYNOLDS,dt,Cf,kf);

	//Second substep
	
	RK2_step_05(u,uw,REYNOLDS,dt,Cf,kf);	
	
	F(uw,r,Delta_2); 

	RK2_step_2(u,r,REYNOLDS,dt,Cf,kf);	 

	projectFourier(u);
	if(counter%1000){	
	imposeSymetry(u);}	

	counter++;
    counter_in++;
    time_elapsed=reaches_end ? config->time : time_elapsed+(double)dt;

	if(RANK==0){
	  printf("Timestep: %d, ",counter);
	  printf("Simulation time: %f, ",time_elapsed);
	  printf("Forcing coefficient: %f\n",Cf);
	}

	//End of step
	}
	
    close_velocity_pdf(pdf);
    close_probes(probes);
    close_statistics(statistics_file);
    close_statistics(spectrum_file);
    close_statistics(budget_file);
    const double statistics_cleanup_start=hit_timing_active() ? hit_timing_now() : 0.0;
    release_statistics_workspace();
    if(hit_timing_active())
        hit_timing_add(HIT_TIMER_DIAGNOSTICS,hit_timing_now()-statistics_cleanup_start,0);

	*time=time_elapsed;

	free(Delta);
	free(Delta_1);
	free(Delta_2);

	if (RANK == 0){ printf("RK iterations finished.\n");}

	return counter;	
	
}

