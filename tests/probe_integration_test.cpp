// Actual solver FFT + F/Fdt hooks + HDF5 schema/append/read-only regression.
#include "turH.h"
#include "symmetry.h"
#include "forcing_runtime.h"
#include "forcingAlvelius.h"
#include <array>
#include <vector>
#include <cstring>
#include <string>
int RANK,SIZE,IGLOBAL,NXSIZE,NYSIZE;
cudaError_t RET;
float2 *AUX;
static void require(bool condition,const char *message) {
    if(!condition) {fprintf(stderr,"rank %d: %s\n",RANK,message); MPI_Abort(MPI_COMM_WORLD,2);}
}
static std::vector<hsize_t> dims(hid_t file,const char *name) {
    hid_t d=H5Dopen2(file,name,H5P_DEFAULT),s=H5Dget_space(d);
    int n=H5Sget_simple_extent_ndims(s); std::vector<hsize_t> result(n);
    H5Sget_simple_extent_dims(s,result.data(),NULL); H5Sclose(s); H5Dclose(d); return result;
}
static void read(hid_t file,const char *name,hid_t type,void *data) {
    hid_t d=H5Dopen2(file,name,H5P_DEFAULT);
    require(d>=0 && H5Dread(d,type,H5S_ALL,H5S_ALL,H5P_DEFAULT,data)>=0,"HDF5 read failed"); H5Dclose(d);
}
#include "forcing_cutoff_checks.h"

int main(int argc,char **argv) {
    MPI_Init(&argc,&argv); require(initialize_compute_communicator(MPI_COMM_WORLD)==MPI_SUCCESS,"compute communicator initialization");
    MPI_Comm_rank(COMPUTE_COMM,&RANK); MPI_Comm_size(COMPUTE_COMM,&SIZE);
    require(argc==2 || argc==3,"usage: probe_integration_test new-file.h5 [zero-energy|nonfinite-energy]");
    require(N%SIZE==0,"grid must divide MPI size");
    NXSIZE=NYSIZE=N/SIZE; IGLOBAL=RANK*NXSIZE; H5open(); setUp();
    const size_t count=(size_t)NXSIZE*NY*NZ;
    const double n3=(double)N*N*N;
    vectorField u,scratch,rhs;
    float2 *buffer;
    cudaCheck(cudaMalloc((void **)&buffer,3*count*sizeof(float2)),"contiguous scratch");
    scratch={buffer,buffer+count,buffer+2*count};
    float2 **ud[3]={&u.x,&u.y,&u.z},**rd[3]={&rhs.x,&rhs.y,&rhs.z};
    float2 *sd[3]={scratch.x,scratch.y,scratch.z};
    std::vector<float2> host[3];
    for(int c=0;c<3;++c) {
        host[c].resize(count,make_float2(0,0));
        cudaCheck(cudaMalloc((void **)ud[c],count*sizeof(float2)),"u allocation");
        cudaCheck(cudaMalloc((void **)rd[c],count*sizeof(float2)),"rhs allocation");
    }
    // Isolate the actual RK current/history coefficients from FFT/nonlinearity:
    // start at rest, disable viscosity with Re=inf, use Cf=0, and hold r=f.
    // Three stages must then produce u=dt*f and K=power*dt within float error.
    // Numerical status must cover the entire velocity field, including modes
    // outside the forced band. Submission success alone cannot establish this.
    if(argc==3 && !strcmp(argv[2],"alvelius-full-field-status")) {
        config_t controls;config_init(&controls);
        require(config_read_string(&controls,R"(application:{forcing_method="alvelius";forcing=true;forcing_kf=2;symmetry="direct";};)"),"status fixture configuration");
        forcing_configure(&controls);forcing_start(u);
        unsigned int *device=forcing_velocity_status(),host_status=0;
        require(device!=nullptr,"controller status allocation");
        cudaCheck(cudaMemsetAsync(device,0,sizeof(*device),compute_stream),"clear status fixture");
        for(int c=0;c<3;++c) cudaCheck(cudaMemsetAsync(*ud[c],0,count*sizeof(float2),compute_stream),"clear status velocity");
        const float2 bad=make_float2(NAN,0);
        if(RANK==0) cudaCheck(cudaMemcpyAsync(u.x+4*NZ,&bad,sizeof(bad),cudaMemcpyHostToDevice,compute_stream),"unforced NaN fixture");
        projectFourier(u);
        cudaCheck(cudaStreamSynchronize(compute_stream),"projection status ready");
        cudaCheck(cudaMemcpy(&host_status,device,sizeof(host_status),cudaMemcpyDeviceToHost),"read projection status");
        require(RANK==0 ? (host_status&hit_alvelius::NONFINITE_VELOCITY)!=0 : host_status==0,"full-field nonfinite status missing or spurious");
        forcing_stop();config_destroy(&controls);
        if(RANK==0) printf("ALVELIUS_FULL_FIELD_STATUS_PASSED N=%d\n",N);
        MPI_Barrier(COMPUTE_COMM);H5close();finalize_compute_communicator();MPI_Finalize();return 0;
    }
    if(argc==3 && !strcmp(argv[2],"alvelius-rk-force-only")) {
        const float dt=0.001f;
        for(int c=0;c<3;++c) {
            cudaCheck(cudaMemset(*ud[c],0,count*sizeof(float2)),"rest velocity");
            cudaCheck(cudaMemset(*rd[c],0,count*sizeof(float2)),"zero nonlinear RHS");
        }
        hit_alvelius::Generator *g=hit_alvelius::create(N,IGLOBAL,NXSIZE,{1,2,1.5,.5,1,1000});
        cudaCheck(hit_alvelius::generate(g,u.x,u.y,u.z,0,double(dt),compute_stream),"force-only generation");
        cudaCheck(hit_alvelius::add_rhs(g,rhs.x,rhs.y,rhs.z,compute_stream),"fixed force RHS");
        // r already contains the fixed force and is never overwritten by F in
        // this fixture. Do not add f again between these artificial stages.
        for(int stage=0;stage<3;++stage) {
            RK3_step_1(u,scratch,rhs,INFINITY,dt,0,2,stage);
            RK3_step_2(u,scratch,rhs,INFINITY,dt,0,2,stage);
        }
        const size_t modes=hit_alvelius::local_count(g);
        std::vector<hit_alvelius::Mode> mode(modes);
        std::vector<hit_alvelius::Force> force(modes);
        if(modes) {
            cudaCheck(cudaMemcpy(mode.data(),hit_alvelius::device_modes(g),modes*sizeof(mode[0]),cudaMemcpyDeviceToHost),"force-only mode descriptors");
            cudaCheck(cudaMemcpy(force.data(),hit_alvelius::device_values(g),modes*sizeof(force[0]),cudaMemcpyDeviceToHost),"force-only coefficients");
        }
        double local[2]={0,0},global[2]={0,0};
        for(int c=0;c<3;++c) {
            cudaCheck(cudaMemcpy(host[c].data(),*ud[c],count*sizeof(float2),cudaMemcpyDeviceToHost),"force-only RK output");
            for(size_t p=0;p<modes;++p) {
                const float2 actual=host[c][mode[p].index],f=force[p].component[c];
                local[0]=fmax(local[0],hypot(double(actual.x)-double(dt)*f.x,double(actual.y)-double(dt)*f.y));
                local[1]=fmax(local[1],double(dt)*hypot(double(f.x),double(f.y)));
            }
        }
        MPI_Allreduce(local,global,2,MPI_DOUBLE,MPI_MAX,COMPUTE_COMM);
        prepare_statistics_workspace(true,0,false);
        flow_statistics stats={};collect_spectral_statistics(u,&stats,false,2);
        const double energy=.5*(stats.variance[0]+stats.variance[1]+stats.variance[2]);
        // Compare the full-step increment to the force values actually stored
        // on the GPU, then independently check energy through solver statistics.
        const double increment_error=global[0]/global[1],energy_error=fabs(energy/dt-1);
        require(increment_error<1e-6,"RK does not produce dt*f");
        require(energy_error<1e-6,"RK force-only energy is not P*dt");
        if(RANK==0) printf("ALVELIUS_RK_FORCE_ONLY_PASSED N=%d relative_increment_error=%.9g relative_energy_error=%.9g\n",N,increment_error,energy_error);
        cudaCheck(hit_alvelius::destroy(&g),"release force-only generator");release_statistics_workspace();
        MPI_Barrier(COMPUTE_COMM);H5close();finalize_compute_communicator();MPI_Finalize();return 0;
    }
    // Correction-only benchmark on identical valid spectra: one warmup creates
    // reusable workspace; three reported repetitions use rank-maximum wall time.
    // Input restoration and readiness/barrier work are outside each measurement.
    if(argc==3 && !strcmp(argv[2],"symmetry-benchmark")) {
        // Valid low-mode field, identical for both methods. Copies are outside timing.
        for(int c=0;c<3;++c) {
            if(IGLOBAL<=1 && 1<IGLOBAL+NXSIZE) host[c][((1-IGLOBAL)*NY+2)*NZ]=make_float2(float((c+1)*n3),float(.25*n3));
            if(IGLOBAL<=N-1 && N-1<IGLOBAL+NXSIZE) host[c][((N-1-IGLOBAL)*NY+NY-2)*NZ]=make_float2(float((c+1)*n3),float(-.25*n3));
            cudaCheck(cudaMemcpy(sd[c],host[c].data(),count*sizeof(float2),cudaMemcpyHostToDevice),"benchmark reference");
        }
        for(int method=0;method<2;++method) for(int repeat=-1;repeat<3;++repeat) {
            copyVectorField(u,scratch);
            cudaCheck(cudaStreamSynchronize(compute_stream),"benchmark input ready");
            MPI_Barrier(COMPUTE_COMM);
            const double begin=MPI_Wtime();
            if(method) directSymmetry(u); else imposeSymetry(u);
            cudaCheck(cudaStreamSynchronize(compute_stream),"benchmark correction ready");
            struct {double value;int rank;} local={MPI_Wtime()-begin,RANK},maximum={};
            MPI_Reduce(&local,&maximum,1,MPI_DOUBLE_INT,MPI_MAXLOC,0,COMPUTE_COMM);
            if(RANK==0 && repeat>=0) printf("SYMMETRY_BENCH N=%d ranks=%d method=%s repeat=%d max_seconds=%.9g rank=%d\n",N,SIZE,method ? "direct" : "legacy",repeat,maximum.value,maximum.rank);
        }
        releaseDirectSymmetry();
        MPI_Barrier(COMPUTE_COMM);H5close();finalize_compute_communicator();MPI_Finalize();return 0;
    }

    if(argc==3 && !strcmp(argv[2],"symmetry-reference")) {
        // Exercise both production communication paths without changing FFT setup.
        gpu_mpi=getenv("HIT_TEST_SYMMETRY_GPU_DIRECT") ? 1 : 0;
        for(int c=0;c<3;++c) {
            for(int x=0;x<NXSIZE;++x) for(int y=0;y<NY;++y) {
                const int gx=IGLOBAL+x;
                host[c][(size_t(x)*NY+y)*NZ]=make_float2(float(3*gx+y+c+1),float(gx-2*y+c));
                host[c][(size_t(x)*NY+y)*NZ+1]=make_float2(float(c+1),float(gx+y));
            }
            cudaCheck(cudaMemcpy(*ud[c],host[c].data(),count*sizeof(float2),cudaMemcpyHostToDevice),"symmetry fixture");
        }
        directSymmetry(u);
        for(int c=0;c<3;++c) {
            cudaCheck(cudaMemcpy(host[c].data(),*ud[c],count*sizeof(float2),cudaMemcpyDeviceToHost),"symmetry result");
            for(int x=0;x<NXSIZE;++x) for(int y=0;y<NY;++y) for(int z=0;z<NZ;++z) {
                const int gx=IGLOBAL+x,px=(NX-gx)%NX,py=(NY-y)%NY;
                float2 expected=make_float2(0,0);
                if(z==0) expected=make_float2(.5f*float(3*gx+y+c+1)+.5f*float(3*px+py+c+1),.5f*float(gx-2*y+c)-.5f*float(px-2*py+c));
                if(z==0 && gx==0 && y==0) expected=make_float2(0,0);
                if(z==1) expected=make_float2(float(c+1),float(gx+y));
                const float2 actual=host[c][(size_t(x)*NY+y)*NZ+z];
                require(actual.x==expected.x && actual.y==expected.y,"direct symmetry differs from independent original-pair reference");
            }
        }
        // Repeating the operation must be idempotent and reuse the buffers.
        directSymmetry(u);
        std::vector<float2> again(count);
        for(int c=0;c<3;++c) {
            cudaCheck(cudaMemcpy(again.data(),*ud[c],count*sizeof(float2),cudaMemcpyDeviceToHost),"repeated symmetry result");
            require(!memcmp(again.data(),host[c].data(),count*sizeof(float2)),"repair is not idempotent");
        }
        releaseDirectSymmetry();
        if(RANK==0) printf("DIRECT_SYMMETRY_REFERENCE_PASSED N=%d ranks=%d\n",N,SIZE);
        MPI_Barrier(COMPUTE_COMM);H5close();finalize_compute_communicator();MPI_Finalize();return 0;
    }
    if(argc==3) {
        for(int c=0;c<3;++c) cudaCheck(cudaMemset(*ud[c],0,count*sizeof(float2)),"empty forcing fixture");
        require(!strcmp(argv[2],"zero-energy") || !strcmp(argv[2],"nonfinite-energy"),"unknown forcing error fixture");
        if(!strcmp(argv[2],"nonfinite-energy") && RANK==0) {
            const float2 bad=make_float2(NAN,0);
            cudaCheck(cudaMemcpy(u.x+1,&bad,sizeof(bad),cudaMemcpyHostToDevice),"nonfinite forcing fixture");
        }
        case_config_t config={}; caclCf(u,AUX,3,&config);
        require(false,"invalid forcing energy did not abort");
    }
    verify_forcing_cutoffs(u,scratch,rhs);
    // u=3cos(z), v=2sin(x), w=4cos(2y): divergence-free, distinguishes all axes.
    for(int i=0;i<NXSIZE;++i) {
        int x=i+IGLOBAL;
        if(x==0) {
            host[0][i*NY*NZ+1].x=1.5*n3;
            host[2][i*NY*NZ+2*NZ].x=2*n3;
            host[2][i*NY*NZ+(NY-2)*NZ].x=2*n3;
        }
        if(x==1) host[1][i*NY*NZ].y=-n3;
        if(x==N-1) host[1][i*NY*NZ].y=n3;
    }
    for(int c=0;c<3;++c) cudaCheck(cudaMemcpy(*ud[c],host[c].data(),count*sizeof(float2),cudaMemcpyHostToDevice),"u copy");
    case_config_t config={}; config.probe_file=argv[1]; config.probe_order=8;
    require(open_probes(&config)==NULL,"disabled probes must be a no-op");
    // Independent optional outputs work with scalar statistics and probes off.
    for(int components=0;components<=1;++components) {
        std::string spectrum_path=std::string(argv[1])+(components?".components.csv":".spectrum.csv");
        config.spectrum_file=spectrum_path.c_str(); config.spectrum_every=5;
        config.spectrum_enabled=0; config.spectrum_components=components;
        require(open_energy_spectrum(&config)==NULL,"disabled spectrum must be a no-op");
        config.spectrum_enabled=1;
        FILE *spectrum=open_energy_spectrum(&config);
        write_energy_spectrum(spectrum,u,0,0.0,components);
        write_energy_spectrum(spectrum,u,5,.125,components);
        close_statistics(spectrum);
        if(RANK==0) {
            FILE *file=fopen(spectrum_path.c_str(),"r"); require(file!=NULL,"spectrum output missing");
            char line[512]; require(fgets(line,sizeof(line),file)!=NULL &&
                !strcmp(line,components?"step,time,shell,energy,energy_u,energy_v,energy_w\n":"step,time,shell,energy\n"),"spectrum CSV header");
            for(int sample=0;sample<2;++sample) {
                double total=0.0;
                for(int b=0;b<energy_spectrum_bins();++b) {
                    long long step; double time,energy,eu,ev,ew; int shell;
                    require(fgets(line,sizeof(line),file)!=NULL,"spectrum row missing");
                    int columns=sscanf(line,"%lld,%lf,%d,%lf,%lf,%lf,%lf",&step,&time,&shell,&energy,&eu,&ev,&ew);
                    require(columns==(components?7:4),"spectrum column count");
                    require(step==sample*5 && time==sample*.125 && shell==b,"spectrum coordinates");
                    double expected=b==1?3.25:(b==2?4.0:0.0);
                    require(fabs(energy-expected)<1.e-8,"spectrum CSV shell energy"); total+=energy;
                    if(components) require(fabs(eu-(b==1?2.25:0))<1.e-8 && fabs(ev-(b==1?1.0:0))<1.e-8 && fabs(ew-(b==2?4.0:0))<1.e-8,"component CSV energy");
                }
                require(fabs(total-7.25)<1.e-8,"spectrum CSV integrated TKE");
            }
            require(fgetc(file)==EOF,"extra spectrum rows"); fclose(file);
        }
    }
    config.spectrum_file=NULL;
    flow_statistics diagnostics={};
    collect_spectral_statistics(u,&diagnostics,true,2);
    const double expected_L=3*acos(-1.0)/4 * 5.25/7.25;
    const double expected_T=expected_L/sqrt(2*7.25/3);
    require(fabs(diagnostics.integral_length-expected_L)<1.e-12,"integral length");
    require(fabs(diagnostics.turnover_time-expected_T)<1.e-12,"turnover time");
    require(fabs(diagnostics.forced_power-6.5)<1.e-12,"actual forcing band");
    turnover_history turnover={};
    update_turnovers(&diagnostics,0,&turnover);
    require(diagnostics.accumulated_turnovers==0,"initial turnover count");
    update_turnovers(&diagnostics,.125,&turnover);
    require(fabs(diagnostics.accumulated_turnovers-.125/expected_T)<1.e-12,"constant turnover integration");
    diagnostics.turnover_time*=2;
    update_turnovers(&diagnostics,.25,&turnover);
    require(fabs(diagnostics.accumulated_turnovers-.21875/expected_T)<1.e-12,"variable turnover trapezoid");
    std::string scalar_path=std::string(argv[1])+".statistics.csv";
    config.statfile=const_cast<char *>(scalar_path.c_str()); config.stats_every=5;
    for(int c=0;c<3;++c) {diagnostics.minimum[c]=-c-1;diagnostics.maximum[c]=c+2;}
    FILE *scalar=open_statistics(&config); write_statistics(scalar,.25,.001,&diagnostics); close_statistics(scalar);
    config.stats_every=0;
    if(RANK==0) {
        FILE *file=fopen(scalar_path.c_str(),"r"); char line[2048];
        require(file && fgets(line,sizeof(line),file),"scalar header missing");
        require(strstr(line,"integral_length,turnover_time,accumulated_turnovers")!=NULL,"new scalar columns missing");
        require(fgets(line,sizeof(line),file)!=NULL,"scalar row missing");
        double values[26]; char *position=line;
        for(int c=0;c<26;++c) {
            char *end; values[c]=strtod(position,&end); require(end!=position,"scalar value missing");
            require(c==25?*end=='\n':*end==',',"scalar column count"); position=end+1;
        }
        require(fabs(values[17]-expected_L)<1.e-12 && fabs(values[18]-2*expected_T)<1.e-12 && fabs(values[19]-.21875/expected_T)<1.e-12,"saved scale/turnover values");
        for(int c=0;c<3;++c) require(values[20+2*c]==-c-1 && values[21+2*c]==c+2,"saved signed extrema");
        require(strstr(line,"min_u")==NULL,"numeric scalar row expected");
        fclose(file);
    }
    std::string budget_path=std::string(argv[1])+".budget.csv";
    config.budget_file=budget_path.c_str(); config.budget_every=5;
    require(open_energy_budget(&config)==NULL,"disabled budget must be a no-op");
    config.budget_enabled=1;
    FILE *budget_file=open_energy_budget(&config); budget_history history={};
    write_energy_budget(budget_file,0,0,.2,&diagnostics,&history);
    write_energy_budget(budget_file,5,.125,0,&diagnostics,&history);
    close_statistics(budget_file);
    if(RANK==0) {
        FILE *file=fopen(budget_path.c_str(),"r"); char line[1024];
        require(file && fgets(line,sizeof(line),file),"budget header missing");
        for(int i=0;i<2;++i) {
            long long step; double time,k,p,eps,dk,res,interval,ci,cd,cr;
            require(fgets(line,sizeof(line),file) && sscanf(line,"%lld,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf",&step,&time,&k,&p,&eps,&dk,&res,&interval,&ci,&cd,&cr)==11,"budget CSV schema");
            require(step==5*i && time==.125*i && fabs(k-7.25)<1.e-12,"budget coordinates and TKE");
            require(fabs(p-(i?0:1.3))<1.e-12,"measured input including forcing-off case");
            require(fabs(eps-38.5/REYNOLDS)<1.e-8,"budget dissipation");
            if(i==0) require(isnan(dk) && isnan(res) && ci==0 && cd==0 && cr==0,"initial budget interval undefined");
            else require(dk==0 && fabs(res-(eps-.65))<1.e-12 && interval==.125 && fabs(ci-.08125)<1.e-12 && fabs(cd-.125*eps)<1.e-12 && fabs(cr-(cd-ci))<1.e-12,"interval and cumulative budget");
        }
        require(fgetc(file)==EOF,"extra budget rows"); fclose(file);
        printf("Integral length, turnover integration, component CSV and independent energy budget passed.\n");
    }
    config.probes_enabled=1;
    const float shifts[4][3]={{0,0,0},{.13f,-.21f,.17f},{-.31f,.27f,-.19f},{.29f,-.11f,.37f}};
    std::array<double,4> times,dts;
    double time=0;
    for(int session=0;session<2;++session) {
        probe_recorder *recorder=open_probes(&config);
        for(int sample=2*session;sample<2*session+2;++sample) {
            const bool use_fdt=sample%2;
            std::vector<float2> original_physical[3],original_rhs[3];
            float sampled_dt=0;
            for(int enabled=1;enabled>=0;--enabled) {
                copyVectorField(scratch,u);
                float shift[3]; memcpy(shift,shifts[sample],sizeof(shift));
                float dt=.001f;
                double measured_maximum=-1.0, measured_min[3], measured_max[3];
                if(use_fdt) dt=Fdt(scratch,rhs,shift,0,0.5f,enabled?&measured_maximum:NULL,enabled?recorder:NULL,enabled?measured_min:NULL,enabled?measured_max:NULL);
                else F(scratch,rhs,shift,enabled?&measured_maximum:NULL,enabled?recorder:NULL,enabled?measured_min:NULL,enabled?measured_max:NULL);
                cudaCheck(cudaDeviceSynchronize(),"finish RHS");
                if(enabled) {
                    sampled_dt=dt;
                    times[sample]=time; dts[sample]=dt;
                    write_probes(recorder,sample,time,dt);
                    time+=dt;
                    for(int c=0;c<3;++c) {
                        original_physical[c].resize(count); original_rhs[c].resize(count);
                        cudaCheck(cudaMemcpy(original_physical[c].data(),sd[c],count*sizeof(float2),cudaMemcpyDeviceToHost),"save physical");
                        cudaCheck(cudaMemcpy(original_rhs[c].data(),*rd[c],count*sizeof(float2),cudaMemcpyDeviceToHost),"save RHS");
                    }
                    if(use_fdt) {
                        // Independent CFL reference includes the original FFT
                        // padding, exactly as the unchanged CFL GPU channels do.
                        float local_abs[3]={0,0,0},global_abs[3];
                        for(int c=0;c<3;++c) {
                            const float *values=(const float *)original_physical[c].data();
                            for(size_t h=0;h<2*count;++h) local_abs[c]=fmaxf(local_abs[c],fabsf(values[h]));
                        }
                        MPI_Allreduce(local_abs,global_abs,3,MPI_FLOAT,MPI_MAX,COMPUTE_COMM);
                        const float n3_float=(float)N*N*N;
                        const float speed=fabs(global_abs[0]/n3_float)+fabs(global_abs[1]/n3_float)+fabs(global_abs[2]/n3_float);
                        const float expected_dt=fmin(0.5f/((N/3.0f)*speed),0.5f*REYNOLDS/((N/3.0f)*(N/3.0f)));
                        require(dt==expected_dt,"Fdt disagrees with independent CFL reference");
                    }
                    // Independent host reduction of the actual shifted physical grid.
                    double local_maximum=0.0, lo[3]={INFINITY,INFINITY,INFINITY}, hi[3]={-INFINITY,-INFINITY,-INFINITY};
                    for(size_t q=0;q<(size_t)NYSIZE*NX*N;++q) {
                        const size_t h=(q/N)*(2*NZ)+q%N;
                        double speed2=0.0;
                        for(int c=0;c<3;++c) {
                            const double value=((const float *)original_physical[c].data())[h]/n3;
                            speed2+=value*value; lo[c]=fmin(lo[c],value); hi[c]=fmax(hi[c],value);
                        }
                        local_maximum=fmax(local_maximum,sqrt(speed2));
                    }
                    double reference_min[3], reference_max[3];
                    MPI_Allreduce(lo,reference_min,3,MPI_DOUBLE,MPI_MIN,COMPUTE_COMM);
                    MPI_Allreduce(hi,reference_max,3,MPI_DOUBLE,MPI_MAX,COMPUTE_COMM);
                    for(int c=0;c<3;++c) {
                        require(fabs(measured_min[c]-reference_min[c])<2.e-6,"F/Fdt signed minimum");
                        require(fabs(measured_max[c]-reference_max[c])<2.e-6,"F/Fdt signed maximum");
                    }
                    double reference_maximum=0.0;
                    MPI_Allreduce(&local_maximum,&reference_maximum,1,MPI_DOUBLE,MPI_MAX,COMPUTE_COMM);
                    require(fabs(measured_maximum-reference_maximum)<2.e-6*fmax(1.0,reference_maximum),"F/Fdt maximum speed disagrees with physical grid");
                } else {
                    require(dt==sampled_dt,"diagnostics changed dt");
                    for(int c=0;c<3;++c) {
                        std::vector<float2> actual(count);
                        cudaCheck(cudaMemcpy(actual.data(),sd[c],count*sizeof(float2),cudaMemcpyDeviceToHost),"check physical");
                        require(!memcmp(actual.data(),original_physical[c].data(),count*sizeof(float2)),"probes changed physical velocity");
                        cudaCheck(cudaMemcpy(actual.data(),*rd[c],count*sizeof(float2),cudaMemcpyDeviceToHost),"check RHS");
                        require(!memcmp(actual.data(),original_rhs[c].data(),count*sizeof(float2)),"probes changed nonlinear RHS");
                    }
                }
            }
        }
        close_probes(recorder); // Second session appends to the first.
    }
    // Exercise the fused CFL/statistics kernel with strictly signed fields.
    float *extrema_device;
    cudaCheck(cudaMalloc((void **)&extrema_device,10*sizeof(float)),"allocate extrema fixture");
    for(int sign=-1;sign<=1;sign+=2) {
        float initial[10]={0,0,0,0,-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY};
        for(int c=0;c<3;++c) {
            std::vector<float> physical(2*count,NAN);
            for(size_t q=0;q<(size_t)NYSIZE*NX*N;++q)
                physical[(q/N)*(2*NZ)+q%N]=sign*(c+1+RANK)*n3;
            cudaCheck(cudaMemcpy(sd[c],physical.data(),2*count*sizeof(float),cudaMemcpyHostToDevice),"copy signed CFL fixture");
        }
        cudaCheck(cudaMemcpy(extrema_device,initial,sizeof(initial),cudaMemcpyHostToDevice),"initialize signed extrema");
        calc_Umax2(scratch,extrema_device,true);
        cudaCheck(cudaStreamSynchronize(compute_stream),"signed extrema completion");
        cudaCheck(cudaMemcpy(initial,extrema_device,sizeof(initial),cudaMemcpyDeviceToHost),"read signed extrema");
        for(int c=0;c<3;++c) {
            require(initial[4+c]==-sign*(c+1+RANK),"fused signed minimum excludes padding");
            require(initial[7+c]==sign*(c+1+RANK),"fused signed maximum excludes padding");
        }
    }
    cudaCheck(cudaFree(extrema_device),"free extrema fixture");
    for(int c=0;c<3;++c) {
        std::vector<float2> actual(count);
        cudaCheck(cudaMemcpy(actual.data(),*ud[c],count*sizeof(float2),cudaMemcpyDeviceToHost),"check spectral state");
        require(!memcmp(actual.data(),host[c].data(),count*sizeof(float2)),"probes changed spectral state");
    }
    if(RANK==0) {
        hid_t file=H5Fopen(argv[1],H5F_ACC_RDONLY,H5P_DEFAULT); require(file>=0,"file not written");
        require(dims(file,"velocity")==std::vector<hsize_t>({4,HIT_PROBE_COUNT,3}),"velocity shape");
        require(dims(file,"positions")==std::vector<hsize_t>({HIT_PROBE_COUNT,3}),"positions shape");
        require(dims(file,"phase_shift")==std::vector<hsize_t>({4,3}),"phase-shift shape");
        for(const char *name : {"time","dt","step"}) require(dims(file,name)==std::vector<hsize_t>({4}),"scalar series shape");
        std::array<double,3*HIT_PROBE_COUNT> xyz;
        std::array<float,4*3*HIT_PROBE_COUNT> velocities;
        std::array<double,4> saved_times,saved_dt;
        std::array<long long,4> steps;
        std::array<double,12> saved_shifts;
        read(file,"positions",H5T_NATIVE_DOUBLE,xyz.data()); read(file,"velocity",H5T_NATIVE_FLOAT,velocities.data());
        read(file,"time",H5T_NATIVE_DOUBLE,saved_times.data()); read(file,"dt",H5T_NATIVE_DOUBLE,saved_dt.data());
        read(file,"step",H5T_NATIVE_LLONG,steps.data()); read(file,"phase_shift",H5T_NATIVE_DOUBLE,saved_shifts.data());
        double error=0;
        const double box=2*acos(-1.0);
        for(int p=0;p<HIT_PROBE_COUNT;++p) {
            require((int)(xyz[3*p]*8/box)==p/32,"x stratification");
            require((int)(xyz[3*p+1]*8/box)==(p/4)%8,"y stratification");
            require((int)(xyz[3*p+2]*4/box)==p%4,"z stratification");
            const double expected[3]={3*cos(xyz[3*p+2]),2*sin(xyz[3*p]),4*cos(2*xyz[3*p+1])};
            for(int s=0;s<4;++s) for(int c=0;c<3;++c)
                error=fmax(error,fabs(velocities[(s*HIT_PROBE_COUNT+p)*3+c]-expected[c]));
        }
        require(error<2.e-4,"fixed probe coordinates/axis order/phase correction mismatch");
        for(int s=0;s<4;++s) {
            require(steps[s]==s && saved_times[s]==times[s] && saved_dt[s]==dts[s],"time/step precision");
            for(int c=0;c<3;++c) require(saved_shifts[3*s+c]==(double)shifts[s][c],"saved phase sign");
        }
        H5Fclose(file);
        printf("Probe FFT/F/Fdt/HDF5 append integration passed (%d ranks), max error %.3g. RHS, dt and velocity unchanged.\n",SIZE,error);
    }
    release_statistics_workspace();
    MPI_Barrier(COMPUTE_COMM); H5close(); require(finalize_compute_communicator()==MPI_SUCCESS,"compute communicator finalization"); MPI_Finalize();
}
