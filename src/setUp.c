#include "turH.h"
#include "directionalCorrelation.h"
#include "symmetry.h"
#include "async_checkpoint.h"
// Configure forcing/viscosity before device setup, then initialize selected
// resources only after loading and validating the starting Fourier field.
#include "forcing_runtime.h"

char host_name[MPI_MAX_PROCESSOR_NAME];
char mybus[16];
int pipe_xfer;
int gpu_mpi;
int nonblocking_exchange;
int together;
int SMCOUNT;

MPI_Request *send_requests;
MPI_Request *recv_requests;
MPI_Status *send_status;
MPI_Status *recv_status;

static vectorField u;
static vectorField u_host;


int read_parallel_double(char *filename, double *x, int Nx, int Ny, int Nz,
			 int rank, int size);
int wrte_parallel_double(char *filename, double *x, int Nx, int Ny, int Nz,
			 int rank, int size);

#include <cstring>
#include <string>

int stringCmp( const void *a, const void *b)
{
     return strcmp((const char*)a,(const char*)b);
}


void setUp(void){

   //ASSIGN CUDA DEVICE
   int rank=0, local_rank=0, deviceCount;
   char (*host_names)[MPI_MAX_PROCESSOR_NAME];
   MPI_Comm nodeComm;
   int n, namelen, color, nprocs, local_procs;
   size_t bytes;
   MPI_Comm_rank(COMPUTE_COMM, &rank);
   MPI_Comm_size(COMPUTE_COMM, &nprocs);
   MPI_Get_processor_name(host_name,&namelen);
   bytes = nprocs * sizeof(char[MPI_MAX_PROCESSOR_NAME]);
   host_names = (char (*)[MPI_MAX_PROCESSOR_NAME]) malloc(bytes);
   strcpy(host_names[rank], host_name);
   for (n=0; n<nprocs; n++)
   {
      MPI_Bcast(&(host_names[n]),MPI_MAX_PROCESSOR_NAME, MPI_CHAR, n, COMPUTE_COMM);
   }
   qsort(host_names, nprocs,  sizeof(char[MPI_MAX_PROCESSOR_NAME]), stringCmp);
   color = 0;
   for (n=0; n<nprocs; n++)
   {
      if(n>0&&strcmp(host_names[n-1], host_names[n])) color++;
      if(strcmp(host_name, host_names[n]) == 0) break;
   }
   MPI_Comm_split(COMPUTE_COMM, color, 0, &nodeComm);
   MPI_Comm_rank(nodeComm, &local_rank);
   MPI_Comm_size(nodeComm, &local_procs);
   free(host_names);
   CHECK_CUDART( cudaGetDeviceCount(&deviceCount) );
   CHECK_CUDART( cudaSetDevice(local_rank%deviceCount) );
   int dev;
   struct cudaDeviceProp deviceProp;
   CHECK_CUDART( cudaGetDevice(&dev) );
   CHECK_CUDART( cudaGetDeviceProperties(&deviceProp, dev) );
   sprintf(&mybus[0], "0000:%02x:%02x.0", deviceProp.pciBusID, deviceProp.pciDeviceID);
   printf("rank: %d host: %s device: %s IGLOBAL: %d\n",RANK,host_name,mybus,IGLOBAL); 
   printf("rank: %d Dcap: %d.%d \n",RANK,deviceProp.major,deviceProp.minor); 
   printf("rank: %d MaxTPB: %d MaxTD: %d %d %d MaxGS: %d %d %d",RANK,deviceProp.maxThreadsPerBlock,*deviceProp.maxThreadsDim,*(deviceProp.maxThreadsDim+1),
	*(deviceProp.maxThreadsDim+2),*(deviceProp.maxGridSize),*(deviceProp.maxGridSize+1),*(deviceProp.maxGridSize+2));
   fflush(stdout);
   SMCOUNT = deviceProp.multiProcessorCount;
   MPI_Barrier(COMPUTE_COMM);
   if(rank==0){
     printf("\n# Running on '%s'\n", deviceProp.name);
     printf("# SMs = %d\n", deviceProp.multiProcessorCount);
     printf("# clock = %d\n", deviceProp.clockRate);
   }
   if(rank==0)
     printf("# FFT communication: pipeline=%s transfer=%s exchange=%s batch_peers=%d\n",
            pipe_xfer ? "true" : "false",
            gpu_mpi ? "gpu_direct" : "host_staged",
            nonblocking_exchange ? "nonblocking" : "sendrecv", together);

  send_requests = (MPI_Request*)malloc(SIZE*sizeof(MPI_Request));
  recv_requests = (MPI_Request*)malloc(SIZE*sizeof(MPI_Request));
  send_status = (MPI_Status*)malloc(SIZE*sizeof(MPI_Status));  
  recv_status = (MPI_Status*)malloc(SIZE*sizeof(MPI_Status));

   //test cuda error check
   //CHECK_CUDART( cudaMemcpy( NULL, NULL, 1, cudaMemcpyDeviceToHost) );	

	/*
	if(SIZE%Ndevices!=0){
	printf("Error_ndevices");
	exit(1);
	}

	int A=SIZE/Ndevices;
	*/	

	//Setups
	fftSetup();
	setFftAsync();
	
	//RK2setup();
	RK3setup();
	
	size_t size=NXSIZE*NY*NZ*sizeof(float2);
	cudaCheck(cudaMalloc( (void**)&AUX,size),"malloc_t1");		

	setTransposeCudaMpi();	

	return;

}

void starSimulation(void){

        config_t config;
	config_setting_t *read;
	config_setting_t *write;
	const char *str;
	
	// Read configuration file
	config_init(&config);
  
	if (! config_read_file(&config, "run.conf")){
	  fprintf(stderr, "%s:%d - %s\n", config_error_file(&config),
		  config_error_line(&config), config_error_text(&config));
	  config_destroy(&config);
	  return;
	}
    // Match the runtime configuration to the constants used by every kernel.
    config_setting_t *nss_setting=config_lookup(&config,"application.NSS");
    config_setting_t *res_setting=config_lookup(&config,"application.RES");
    if(!nss_setting || config_setting_type(nss_setting)!=CONFIG_TYPE_INT ||
       config_setting_get_int(nss_setting)<=0) {
        if(RANK==0) fprintf(stderr,"ERROR: application.NSS is required and must be a positive integer (compiled NSS=%d)\n",NSS);
        MPI_Abort(MPI_COMM_WORLD,1); abort();
    }
    const int configured_nss=config_setting_get_int(nss_setting);
    if(!res_setting || (config_setting_type(res_setting)!=CONFIG_TYPE_FLOAT &&
                        config_setting_type(res_setting)!=CONFIG_TYPE_INT)) {
        if(RANK==0) fprintf(stderr,"ERROR: application.RES is required and must be a finite positive number (compiled RES=%.17g)\n",(double)RES);
        MPI_Abort(MPI_COMM_WORLD,1); abort();
    }
    const double configured_res=config_setting_type(res_setting)==CONFIG_TYPE_FLOAT ?
        config_setting_get_float(res_setting) : config_setting_get_int(res_setting);
    if(!isfinite(configured_res) || configured_res<=0) {
        if(RANK==0) fprintf(stderr,"ERROR: application.RES must be finite and positive; configured=%.17g, compiled=%.17g\n",configured_res,(double)RES);
        MPI_Abort(MPI_COMM_WORLD,1); abort();
    }
    if(configured_nss!=NSS || configured_res!=(double)RES) {
        if(RANK==0) {
            fprintf(stderr,"ERROR: configuration does not match this executable:\n"
                           "  application.NSS: configured=%d, compiled=%d\n"
                           "  application.RES: configured=%.17g, compiled=%.17g\n"
                           "Rebuild with matching HIT_NSS/HIT_RES or use a matching run.conf. Simulation aborted.\n",
                    configured_nss,NSS,configured_res,(double)RES);
            fflush(stderr);
        }
        MPI_Abort(MPI_COMM_WORLD,1); abort();
    }
    config_setting_t *cfl_setting=config_lookup(&config,"application.CFL");
    if(!cfl_setting || (config_setting_type(cfl_setting)!=CONFIG_TYPE_FLOAT &&
                       config_setting_type(cfl_setting)!=CONFIG_TYPE_INT)) {
        fprintf(stderr,"application.CFL is required and must be a finite positive number\n");
        MPI_Abort(MPI_COMM_WORLD,1); abort();
    }
    const double requested_cfl=config_setting_type(cfl_setting)==CONFIG_TYPE_FLOAT ?
        config_setting_get_float(cfl_setting) : config_setting_get_int(cfl_setting);
    const float cfl=(float)requested_cfl;
    if(!isfinite(requested_cfl) || !isfinite(cfl) || cfl<=0) {
        fprintf(stderr,"application.CFL must be finite, positive, and representable as a float\n");
        MPI_Abort(MPI_COMM_WORLD,1); abort();
    }
    config_setting_t *kf_setting=config_lookup(&config,"application.forcing_kf");
    if(!kf_setting || config_setting_type(kf_setting)!=CONFIG_TYPE_INT ||
       config_setting_get_int(kf_setting)<2 ||
       config_setting_get_int(kf_setting)>(int)floor(sqrt(2.0)*NSS/3.0)) {
        if(RANK==0) fprintf(stderr,"ERROR: application.forcing_kf is required and must be an integer in [2,%d] (strict forcing band 0 < |k| < k_f)\n",(int)floor(sqrt(2.0)*NSS/3.0));
        MPI_Abort(MPI_COMM_WORLD,1); abort();
    }
    const int forcing_kf=config_setting_get_int(kf_setting);
    if(RANK==0) printf("# Configured forcing cutoff k_f=%d: 0 < |k| < %d\n",forcing_kf,forcing_kf);
    // Read method, power and seed once. The shared viscosity is derived here
    // before timestep limits, CUDA wrappers and diagnostics can consume it.
    forcing_configure(&config);
    // Run limits are required: never silently substitute a duration or step count.
    config_setting_t *end_setting=config_lookup(&config,"application.time");
    config_setting_t *steps_setting=config_lookup(&config,"application.max_steps");
    double end_time=0;
    int max_steps=0;
    if (!end_setting || (config_setting_type(end_setting)!=CONFIG_TYPE_FLOAT &&
                         config_setting_type(end_setting)!=CONFIG_TYPE_INT)) {
        fprintf(stderr,"application.time is required and must be a nonnegative finite number\n");
        MPI_Abort(MPI_COMM_WORLD,1); abort();
    }
    end_time=config_setting_type(end_setting)==CONFIG_TYPE_FLOAT ?
        config_setting_get_float(end_setting) : config_setting_get_int(end_setting);
    if (!isfinite(end_time) || end_time<0 || !steps_setting ||
        config_setting_type(steps_setting)!=CONFIG_TYPE_INT ||
        (max_steps=config_setting_get_int(steps_setting))<0) {
        fprintf(stderr,"application.time must be finite and >= 0; application.max_steps is required and must be an integer >= 0\n");
        MPI_Abort(MPI_COMM_WORLD,1); abort();
    }

    // Communication variants are runtime choices so one executable can compare
    // host-staged, GPU-direct, blocking, and nonblocking FFT exchanges.
    pipe_xfer = 0;
    gpu_mpi = 0;
    nonblocking_exchange = 0;
    together = 1;
    config_lookup_bool(&config, "application.communication.pipeline", &pipe_xfer);
    const char *transfer_mode = "host_staged";
    const char *exchange_mode = "sendrecv";
    config_lookup_string(&config, "application.communication.transfer", &transfer_mode);
    config_lookup_string(&config, "application.communication.exchange", &exchange_mode);
    config_lookup_int(&config, "application.communication.batch_peers", &together);
    if(strcmp(transfer_mode,"host_staged")==0)
      gpu_mpi=0;
    else if(strcmp(transfer_mode,"gpu_direct")==0)
      gpu_mpi=1;
    else {
      if(RANK==0) fprintf(stderr,"application.communication.transfer must be 'host_staged' or 'gpu_direct'\n");
      MPI_Abort(MPI_COMM_WORLD,1); abort();
    }
    if(strcmp(exchange_mode,"sendrecv")==0)
      nonblocking_exchange=0;
    else if(strcmp(exchange_mode,"nonblocking")==0)
      nonblocking_exchange=1;
    else {
      if(RANK==0) fprintf(stderr,"application.communication.exchange must be 'sendrecv' or 'nonblocking'\n");
      MPI_Abort(MPI_COMM_WORLD,1); abort();
    }
    const int power_of_two_ranks = SIZE > 0 && (SIZE & (SIZE-1)) == 0;
    if(together<1 || together>SIZE || (!pipe_xfer && gpu_mpi) ||
       (pipe_xfer && !power_of_two_ranks)) {
      if(RANK==0)
        fprintf(stderr,"Invalid communication configuration: batch_peers must be in [1,%d], gpu_direct requires pipeline=true, and pipelined XOR exchange requires a power-of-two compute-rank count\n",SIZE);
      MPI_Abort(MPI_COMM_WORLD,1); abort();
    }

    // Timing and NVTX are compiled from run.conf to keep the disabled path free
    // of instrumentation. Reject a different runtime file instead of silently
    // running a binary whose feature set does not match its provenance.
    int timing_enabled=HIT_CONFIG_TIMING_ENABLED;
    int gpu_timing_enabled=HIT_CONFIG_GPU_TIMING_ENABLED;
    int nvtx_enabled=HIT_CONFIG_NVTX_ENABLED;
    int timing_warmup_steps=10;
    config_lookup_bool(&config,"application.performance.timing.enabled",&timing_enabled);
    config_lookup_bool(&config,"application.performance.timing.gpu",&gpu_timing_enabled);
    config_lookup_int(&config,"application.performance.timing.warmup_steps",&timing_warmup_steps);
    config_lookup_bool(&config,"application.performance.nvtx.enabled",&nvtx_enabled);
    if(timing_enabled!=HIT_CONFIG_TIMING_ENABLED ||
       gpu_timing_enabled!=HIT_CONFIG_GPU_TIMING_ENABLED ||
       nvtx_enabled!=HIT_CONFIG_NVTX_ENABLED || timing_warmup_steps<0 ||
       (gpu_timing_enabled && !timing_enabled)) {
      if(RANK==0)
        fprintf(stderr,"Performance configuration does not match this executable or is invalid. Reconfigure with the same run.conf (timing=%d/%d, gpu_timing=%d/%d, nvtx=%d/%d, warmup=%d).\n",
                timing_enabled,HIT_CONFIG_TIMING_ENABLED,
                gpu_timing_enabled,HIT_CONFIG_GPU_TIMING_ENABLED,
                nvtx_enabled,HIT_CONFIG_NVTX_ENABLED,timing_warmup_steps);
      MPI_Abort(MPI_COMM_WORLD,1); abort();
    }
	const char *output_root_value = "";
	config_lookup_string(&config, "application.output.root", &output_root_value);
	const char *read_file_value = "";
	config_lookup_string(&config,"application.read.file",&read_file_value);
	const char *read_u_value = "-";
	const char *read_v_value = "-";
	const char *read_w_value = "-";
	config_lookup_string(&config,"application.read.U",&read_u_value);
	config_lookup_string(&config,"application.read.V",&read_v_value);
	config_lookup_string(&config,"application.read.W",&read_w_value);
	const char *statfile_value = config_setting_get_string(config_lookup(&config,"application.statfile"));
	const char *legacy_path_value = config_setting_get_string(config_lookup(&config,"application.path"));
	const char *write_file_value = "";
	const char *write_u_value = "-";
	const char *write_v_value = "-";
	const char *write_w_value = "-";
	config_lookup_string(&config,"application.write.file",&write_file_value);
	config_lookup_string(&config,"application.write.U",&write_u_value);
	config_lookup_string(&config,"application.write.V",&write_v_value);
	config_lookup_string(&config,"application.write.W",&write_w_value);
	const std::string statfile_path = resolve_output_path(output_root_value, statfile_value);
	const std::string legacy_output_path = resolve_output_path(output_root_value, legacy_path_value);
	const std::string write_u_path = resolve_output_path(output_root_value, write_u_value);
	const std::string write_v_path = resolve_output_path(output_root_value, write_v_value);
	const std::string write_w_path = resolve_output_path(output_root_value, write_w_value);
	const std::string write_file_path = resolve_output_path(output_root_value, write_file_value);
	const std::string timing_file_path = resolve_output_path(output_root_value, "performance/timings.csv");

	case_config_t case_config = {
	  cfl,
	  end_time,
	  (float)configured_res,
	  (int) config_setting_get_bool(config_lookup(&config,"application.forcing")),
          forcing_kf,
	  (int) config_setting_get_bool(config_lookup(&config,"application.tauS")),
	  (int) config_setting_get_int(config_lookup(&config,"application.stats_every")),
	  (char *) read_u_value,
	  (char *) read_v_value,
	  (char *) read_w_value,
	  const_cast<char *>(statfile_path.c_str()),
	  const_cast<char *>(legacy_output_path.c_str()),
	  const_cast<char *>(write_u_path.c_str()),
	  const_cast<char *>(write_v_path.c_str()),
	  const_cast<char *>(write_w_path.c_str()),
	};

    case_config.max_steps=max_steps;
    case_config.write_file=write_file_path.c_str();
    case_config.read_file=read_file_value;
    case_config.timing_file=timing_file_path.c_str();
    case_config.timing_enabled=timing_enabled;
    case_config.gpu_timing_enabled=gpu_timing_enabled;
    case_config.timing_warmup_steps=timing_warmup_steps;
    case_config.write_reduced=0;
    config_lookup_bool(&config,"application.write.reduced",&case_config.write_reduced);

    // Spectrum collection is independent of scalar statistics and probes.
    case_config.spectrum_enabled = 0;
    case_config.spectrum_every = 5;
    const char *spectrum_file_value = "output/energy_spectrum.csv";
    config_lookup_bool(&config, "application.energy_spectrum.enabled", &case_config.spectrum_enabled);
    config_lookup_int(&config, "application.energy_spectrum.every", &case_config.spectrum_every);
    config_lookup_string(&config, "application.energy_spectrum.file", &spectrum_file_value);
    const std::string spectrum_file_path = resolve_output_path(output_root_value, spectrum_file_value);
    case_config.spectrum_file = spectrum_file_path.c_str();

    case_config.spectrum_components = 0;
    config_lookup_bool(&config, "application.energy_spectrum.components", &case_config.spectrum_components);
    case_config.budget_enabled = 0;
    case_config.budget_every = 5;
    const char *budget_file_value = "output/energy_budget.csv";
    config_lookup_bool(&config, "application.energy_budget.enabled", &case_config.budget_enabled);
    config_lookup_int(&config, "application.energy_budget.every", &case_config.budget_every);
    config_lookup_string(&config, "application.energy_budget.file", &budget_file_value);
    const std::string budget_file_path = resolve_output_path(output_root_value, budget_file_value);
    case_config.budget_file = budget_file_path.c_str();

    // The checkpoint group supersedes the old snapshots name. Keep the old
    // settings as fallbacks so existing run files remain usable.
    case_config.checkpoints_every = 30;
    case_config.checkpoints_write_final = 1;
    case_config.checkpoints_reduced = 0;
    if(!config_lookup_int(&config, "application.checkpoints.every", &case_config.checkpoints_every))
      config_lookup_int(&config, "application.snapshots.every", &case_config.checkpoints_every);
    if(!config_lookup_bool(&config, "application.checkpoints.write_final", &case_config.checkpoints_write_final))
      config_lookup_bool(&config, "application.snapshots.write_final", &case_config.checkpoints_write_final);
    config_lookup_bool(&config, "application.checkpoints.reduced", &case_config.checkpoints_reduced);
    const char *checkpoint_directory_value = ".";
    if(!config_lookup_string(&config, "application.checkpoints.directory", &checkpoint_directory_value))
      config_lookup_string(&config, "application.snapshots.directory", &checkpoint_directory_value);
    const std::string checkpoint_directory_path = resolve_output_path(output_root_value, checkpoint_directory_value);
    case_config.checkpoint_directory = checkpoint_directory_path.c_str();

    const char *restart_file_value = "timeCounter.out";
    config_lookup_string(&config, "application.restart.counter_file", &restart_file_value);
    const std::string restart_file_path = resolve_output_path(output_root_value, restart_file_value);
    case_config.restart_file = restart_file_path.c_str();
    const char *restart_from_value = "";
    config_lookup_string(&config, "application.restart.from", &restart_from_value);

    case_config.probes_enabled = 0;
    const char *probe_file_value = "output/probes.h5";
    case_config.probe_order = 8;
    config_lookup_bool(&config, "application.probes.enabled", &case_config.probes_enabled);
    config_lookup_string(&config, "application.probes.file", &probe_file_value);
    config_lookup_int(&config, "application.probes.interpolation_order", &case_config.probe_order);
    const std::string probe_file_path = resolve_output_path(output_root_value, probe_file_value);
    case_config.probe_file = probe_file_path.c_str();

    configure_directional_correlation(&config,&case_config,output_root_value);

	// Initialize CUDA/FFT resources after validating the configuration.
    setUp();

	//Size
		
	size_t size=NXSIZE*NY*NZ*sizeof(float2);


	// Memory Alloc	

	u_host.x=(float2*)calloc(1,size);
	u_host.y=(float2*)malloc(size);
	u_host.z=(float2*)malloc(size);


	// Allocate memory in device and host 	

	cudaCheck(cudaMalloc( (void**)&u.x,size),"malloc_t1");
	cudaCheck(cudaMalloc( (void**)&u.y,size),"malloc_t1");
	cudaCheck(cudaMalloc( (void**)&u.z,size),"malloc_t1");

		double time = 0.0;
		int counter = 0;
		const bool restarting = restart_from_value && restart_from_value[0];
		bool reduced_initial = false;

		if (restarting) {
          // Reconcile the resolved key/settings before comparing saved nu or
          // creating the generator. An unchanged RANDOM restart reuses its key.
		  forcing_read_metadata(restart_from_value);
		  read_checkpoint(u,&time,&counter,restart_from_value);
          // Full checkpoints are inspected without another startup repair,
          // preserving exact continuation for a valid saved state.
          if(forcing_direct_symmetry()) validateCheckpointSymmetry(u);
		} else {
		  // MPI copy of the configured initial condition to nodes. A combined
		  // file takes precedence; absent read.file retains legacy U/V/W input.
	        if (case_config.read_file && case_config.read_file[0] && strcmp(case_config.read_file, "-") != 0) {
            reduced_initial=velocity_file_is_reduced(case_config.read_file,RANK)!=0;
            if (RANK == 0) printf("Reading %s initial field: %s\n",reduced_initial ? "projected reduced" : "combined",case_config.read_file);
            // v and w alone cannot determine u when kx=0. The reduced format
            // therefore keeps u_kx0 explicitly and reconstructs other u later.
            if(reduced_initial)
              mpiCheck(read_parallel_float_plane((char *)case_config.read_file,(float*)u_host.x,"u_kx0",NX,NY,2*NZ,RANK,SIZE),"read initial u kx=0 plane");
            else
              mpiCheck(read_parallel_float_dataset((char *)case_config.read_file,(float*)u_host.x,"u",NX,NY,2*NZ,RANK,SIZE),"read initial u");
            mpiCheck(read_parallel_float_dataset((char *)case_config.read_file,(float*)u_host.y,"v",NX,NY,2*NZ,RANK,SIZE),"read initial v");
            mpiCheck(read_parallel_float_dataset((char *)case_config.read_file,(float*)u_host.z,"w",NX,NY,2*NZ,RANK,SIZE),"read initial w");
          }
          else if ((case_config.read_file && strcmp(case_config.read_file, "-") == 0) ||
                   strcmp(case_config.readU, "-") == 0){
            // If the file name is -, then a dummy field is created
            if (RANK == 0){ printf("Creating dummy file.\n");}
            mpiCheck(create_parallel_float((float*)u_host.x,NX,NY,2*NZ,RANK,SIZE),"read");
            mpiCheck(create_parallel_float((float*)u_host.y,NX,NY,2*NZ,RANK,SIZE),"read");
            mpiCheck(create_parallel_float((float*)u_host.z,NX,NY,2*NZ,RANK,SIZE),"read");
          }
        else{
          if (RANK == 0){
            printf("Reading start files \n");
            printf("%s \n", case_config.readU);
          }
          mpiCheck(read_parallel_float(case_config.readU,(float*)u_host.x,NX,NY,2*NZ,RANK,SIZE),"read");
          mpiCheck(read_parallel_float(case_config.readV,(float*)u_host.y,NX,NY,2*NZ,RANK,SIZE),"read");
          mpiCheck(read_parallel_float(case_config.readW,(float*)u_host.z,NX,NY,2*NZ,RANK,SIZE),"read");
        }


    // Reject nonfinite fresh input before any reconstruction or projection can
    // hide it. The restart reader performs its own corresponding field check.
    if(forcing_is_alvelius() || forcing_direct_symmetry()) {
        const float2 *fields[3]={u_host.x,u_host.y,u_host.z};
        const size_t count=size/sizeof(float2);
        for(int c=0;c<3;++c) for(size_t i=0;i<count;++i)
            if(!isfinite(fields[c][i].x) || !isfinite(fields[c][i].y)) {
                fprintf(stderr,"ERROR: nonfinite initial/restart velocity rank=%d component=%d index=%zu\n",RANK,c,i);
                MPI_Abort(MPI_COMM_WORLD,1);abort();
            }
    }

	//COPY to GPUs

	cudaCheck(cudaMemcpy(u.x,u_host.x, size, cudaMemcpyHostToDevice),"MemInfo1_A");
	cudaCheck(cudaMemcpy(u.y,u_host.y, size, cudaMemcpyHostToDevice),"MemInfo1_A");
	cudaCheck(cudaMemcpy(u.z,u_host.z, size, cudaMemcpyHostToDevice),"MemInfo1_A");

	//U sep up

    // Build all three components first, then enforce the retained spectral
    // support and incompressibility. For kx!=0, u=-(ky*v+kz*w)/kx.
	if(reduced_initial) recovertFourier(u);
	dealias(u);
	projectFourier(u);
		}

    // Only fresh runs receive startup conjugate-pair repair. Thus initial
    // statistics and the first Alvelius phase constraint see the repaired field.
    if(!restarting && forcing_direct_symmetry()) directSymmetry(u);
    // Write resolved controls/parentage before opening per-run diagnostics;
    // forcing_start then allocates only the resources needed by this method.
    forcing_provenance(&case_config,restart_from_value);
    forcing_start(u);

	//RK integration

	if(RANK==0){printf("\nStarting RK iterations");} 
	
		counter=RK3step(u,&time,counter,&case_config);

	double final_io_start=hit_timing_active() ? hit_timing_now() : 0.0;
	int mpierr = MPI_Barrier(COMPUTE_COMM);

	if (RANK == 0){ printf("RK iterations finished.\n");}

	//COPY to CPU

	cudaCheck(cudaMemcpy(u_host.x,u.x,size,cudaMemcpyDeviceToHost),"MemInfo1_B");
	cudaCheck(cudaMemcpy(u_host.y,u.y,size,cudaMemcpyDeviceToHost),"MemInfo1_B");
	cudaCheck(cudaMemcpy(u_host.z,u.z,size,cudaMemcpyDeviceToHost),"MemInfo1_B");
		

	// Write the final state. New configurations use one combined HDF5 file;
	// legacy configurations without application.write.file retain U/V/W files.
        if (case_config.write_file && case_config.write_file[0] && strcmp(case_config.write_file, "-") != 0) {
          if (RANK == 0) {
            printf("Writing %s final field: %s\n",case_config.write_reduced ? "reduced approximate" : "combined",case_config.write_file);
            ensure_output_parent(case_config.write_file);
          }
          mpiCheck(MPI_Barrier(COMPUTE_COMM),"create combined final output directory");
          const double nu=1.0/REYNOLDS;
          if(case_config.write_reduced)
            mpiCheck(wrte_parallel_float_reduced((char *)case_config.write_file,u_host,time,nu,(unsigned int)counter,
                                                 NX,NY,2*NZ,RANK,SIZE),"write reduced final field");
          else
            mpiCheck(wrte_parallel_float_all((char *)case_config.write_file,u_host,time,nu,(unsigned int)counter,
                                             NX,NY,2*NZ,RANK,SIZE),"write combined final field");
        }
        else if (strcmp(case_config.writeU, "-") == 0){
           if (RANK == 0){ printf("Skipping output .\n");}
         }
        else{
            if (RANK == 0){ printf("Writing output.\n");}
	        if (RANK == 0) {
	          ensure_output_parent(case_config.writeU);
	          ensure_output_parent(case_config.writeV);
	          ensure_output_parent(case_config.writeW);
	        }
	        mpiCheck(MPI_Barrier(COMPUTE_COMM),"create final output directories");
        mpiCheck(wrte_parallel_float(case_config.writeU,(float*)u_host.x,NX,NY,2*NZ,RANK,SIZE),"write");
        mpiCheck(wrte_parallel_float(case_config.writeV,(float*)u_host.y,NX,NY,2*NZ,RANK,SIZE),"write");
        mpiCheck(wrte_parallel_float(case_config.writeW,(float*)u_host.z,NX,NY,2*NZ,RANK,SIZE),"write");
        }

	if(hit_timing_active())
	  hit_timing_add(HIT_TIMER_FINAL_IO,hit_timing_now()-final_io_start,0);
	async_checkpoint_wait_compute();
	if(hit_timing_started()) {
	  cudaCheck(cudaDeviceSynchronize(),"finish timing window");
	  hit_timing_finish();
	  if(RANK==0) ensure_output_parent(case_config.timing_file);
	  mpiCheck(MPI_Barrier(COMPUTE_COMM),"create timing output directory");
	  hit_timing_write_csv(case_config.timing_file,RANK,COMPUTE_COMM);
	}

	if (RANK == 0){ printf("Nothing important left to do.\n");}

    // Finish force/repair work before releasing their reusable buffers.
	forcing_stop();
    releaseDirectSymmetry();
	config_destroy(&config);

return;

}


