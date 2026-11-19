#include "turH.h"
#include "forcing_runtime.h"
#include <cmath>
#include "runtime_parameters.h"
#include "forcingAlvelius.h"
#include <cstring>
#include <cstdlib>
#include <cerrno>
#include <random>
#include <limits>
#include <vector>
#include <sys/stat.h>

// Host controller for the selected forcing method. The CUDA generator owns only
// compact mode data; this layer owns configuration, accepted-step scheduling,
// sampled diagnostics and the forcing state carried by solver checkpoints.
namespace {
// current describes this invocation; saved is the parent checkpoint record.
// A changed experiment keeps absolute time/step but starts new sampled histories.
forcing_record current={},saved={};
bool configured=false,have_saved=false,new_experiment=false;
hit_alvelius::Generator *generator=nullptr;
// Pinned host destinations allow stream-ordered status/power D2H copies.
// ready is reused only after the previous force has finished being consumed.
unsigned int *status=nullptr;
double *local_power=nullptr;
cudaEvent_t ready=nullptr;
bool power_pending=false;
unsigned long long generated_step=0;
// Abort the whole world, including dedicated checkpoint writers, so no peer
// remains blocked in a collective after a forcing failure.
void fail(const char *message) {
    fprintf(stderr,"ERROR: forcing rank %d: %s\n",RANK,message);
    MPI_Abort(MPI_COMM_WORLD,1);abort();
}
// Enqueue/completion errors are distinct from the generator numerical bitmask.
void cuda_ok(cudaError_t error,const char *message) {
    if(error!=cudaSuccess) {fprintf(stderr,"CUDA forcing rank %d step %llu: %s: %s\n",RANK,generated_step,message,cudaGetErrorString(error));fail(message);}
}
// Missing optional controls use the documented compatibility default; present
// values must be numeric and finite instead of silently falling back.
double number(config_t *cfg,const char *key,double fallback) {
    config_setting_t *v=config_lookup(cfg,key);if(!v) return fallback;
    const int type=config_setting_type(v);
    if(type!=CONFIG_TYPE_FLOAT && type!=CONFIG_TYPE_INT && type!=CONFIG_TYPE_INT64) fail(key);
    const double result=type==CONFIG_TYPE_FLOAT ? config_setting_get_float(v) :
        type==CONFIG_TYPE_INT64 ? double(config_setting_get_int64(v)) : config_setting_get_int(v);
    if(!std::isfinite(result)) fail(key);return result;
}
// Convert HDF5 failures into the same whole-job fatal path as CUDA failures.
void h5ok(herr_t result) {if(result<0) fail("forcing checkpoint metadata HDF5 failure");}
// Describe fields by name and C member offset, letting HDF5 convert scalar types
// rather than treating an in-memory struct (including padding) as file bytes.
hid_t metadata_type() {
    // The phase snapshot is carried in memory only; keep the original forcing
    // compound extent unchanged and write phase metadata separately.
    hid_t t=H5Tcreate(H5T_COMPOUND,HOFFSET(forcing_record,phase));if(t<0) fail("create forcing metadata type");
#define MEMBER(name,type) h5ok(H5Tinsert(t,#name,HOFFSET(forcing_record,name),type))
    MEMBER(version,H5T_NATIVE_INT);MEMBER(method,H5T_NATIVE_INT);MEMBER(enabled,H5T_NATIVE_INT);
    MEMBER(random_seed,H5T_NATIVE_INT);MEMBER(symmetry,H5T_NATIVE_INT);MEMBER(forcing_kf,H5T_NATIVE_INT);MEMBER(seed,H5T_NATIVE_ULLONG);
    MEMBER(energy_in,H5T_NATIVE_DOUBLE);MEMBER(k_max,H5T_NATIVE_DOUBLE);MEMBER(k_peak,H5T_NATIVE_DOUBLE);MEMBER(sigma,H5T_NATIVE_DOUBLE);
    MEMBER(budget_initialized,H5T_NATIVE_INT);MEMBER(turnover_initialized,H5T_NATIVE_INT);
    hsize_t n=8;hid_t a=H5Tarray_create2(H5T_NATIVE_DOUBLE,1,&n);MEMBER(budget,a);h5ok(H5Tclose(a));
    n=3;a=H5Tarray_create2(H5T_NATIVE_DOUBLE,1,&n);MEMBER(turnover,a);h5ok(H5Tclose(a));
#undef MEMBER
    return t;
}
// Validate the complete named scalar schema BEFORE reading into one record.
// HDF5 can otherwise leave missing members at zero, or write multiple records
// into one host object when the file dataspace is not scalar.
void validate_metadata(hid_t dataset) {
    if(dataset<0) fail("open forcing checkpoint metadata");
    hid_t space=H5Dget_space(dataset),actual=H5Dget_type(dataset),expected=metadata_type();
    if(space<0 || actual<0 || H5Sget_simple_extent_type(space)!=H5S_SCALAR ||
       H5Tget_class(actual)!=H5T_COMPOUND) fail("forcing metadata must be a scalar compound record");
    const int count=H5Tget_nmembers(expected);
    for(int i=0;i<count;++i) {
        char *name=H5Tget_member_name(expected,i);if(!name) fail("inspect forcing metadata schema");
        const int index=H5Tget_member_index(actual,name);
        if(index<0) {fprintf(stderr,"Missing forcing metadata member: %s\n",name);fail("incomplete forcing metadata schema");}
        hid_t have=H5Tget_member_type(actual,index),want=H5Tget_member_type(expected,i);
        if(have<0 || want<0 || H5Tget_class(have)!=H5Tget_class(want)) fail("invalid forcing metadata member type");
        if(H5Tget_class(want)==H5T_ARRAY) {
            hsize_t have_dims[1]={0},want_dims[1]={0};
            if(H5Tget_array_ndims(have)!=1 || H5Tget_array_ndims(want)!=1 ||
               H5Tget_array_dims2(have,have_dims)<0 || H5Tget_array_dims2(want,want_dims)<0 ||
               have_dims[0]!=want_dims[0]) fail("invalid forcing metadata history shape");
            hid_t have_base=H5Tget_super(have),want_base=H5Tget_super(want);
            if(have_base<0 || want_base<0 || H5Tget_class(have_base)!=H5Tget_class(want_base) ||
               H5Tget_size(have_base)!=H5Tget_size(want_base) || H5Tget_precision(have_base)!=H5Tget_precision(want_base)) fail("invalid forcing metadata history type");
            h5ok(H5Tclose(have_base));h5ok(H5Tclose(want_base));
        } else {
            if(H5Tget_size(have)!=H5Tget_size(want) || H5Tget_precision(have)!=H5Tget_precision(want)) fail("invalid forcing metadata member width");
            if(H5Tget_class(want)==H5T_INTEGER && H5Tget_sign(have)!=H5Tget_sign(want))
                fail("invalid forcing metadata member signedness");
        }
        h5ok(H5free_memory(name));h5ok(H5Tclose(have));h5ok(H5Tclose(want));
    }
    h5ok(H5Tclose(expected));h5ok(H5Tclose(actual));h5ok(H5Sclose(space));
}
// Canonicalize existing prefixes and lexical suffixes so aliases such as
// checkpoint symlinks and "new/../checkpoints" cannot bypass parent separation.
std::string canonical_path(const char *path) {
    std::string prefix=path;std::vector<std::string> suffix;
    for(;;) {
        char *resolved=realpath(prefix.c_str(),nullptr);
        if(resolved) {
            std::string result=resolved;free(resolved);
            for(auto it=suffix.rbegin();it!=suffix.rend();++it) {
                if(it->empty() || *it==".") continue;
                if(*it=="..") {const size_t slash=result.find_last_of('/');result=slash==0 ? "/" : result.substr(0,slash);}
                else result+=(result=="/" ? "" : "/")+*it;
            }
            return result;
        }
        if(errno!=ENOENT && errno!=ENOTDIR) fail("cannot resolve restart output path");
        const size_t slash=prefix.find_last_of('/');
        suffix.push_back(slash==std::string::npos ? prefix : prefix.substr(slash+1));
        prefix=slash==std::string::npos ? "." : slash==0 ? "/" : prefix.substr(0,slash);
    }
}
// Changed/legacy experiments must not truncate the parent's counter, reuse its
// checkpoint directory, or append/replace an existing diagnostic/final field.
void protect_new_outputs(const case_config_t *config,const char *restart) {
    const char *outputs[]={config->statfile,config->budget_file,config->spectrum_file,
        config->probe_file,config->write_file,config->writeU,config->writeV,config->writeW,
        config->timing_file,config->restart_file,
        config->checkpoints_overwrite ? config->checkpoint_file : NULL,
          config->correlation_enabled ? config->correlation_file : NULL,
          config->correlation_enabled ? config->directional_spectrum_file : NULL};
    for(const char *path:outputs) {
        if(!path || !path[0] || !strcmp(path,"-")) continue;
        struct stat status;
        if(lstat(path,&status)==0) {fprintf(stderr,"Existing output: %s\n",path);fail("new experiment requires fresh output paths");}
        if(errno!=ENOENT && errno!=ENOTDIR) fail("cannot verify new-experiment output path");
    }
    if(restart && restart[0] && (config->checkpoints_every>0 || config->checkpoints_write_final)) {
        const std::string parent=canonical_path(restart);
        const size_t slash=parent.find_last_of('/');
        const std::string directory=slash==0 ? "/" : parent.substr(0,slash);
        if(config->checkpoint_directory && canonical_path(config->checkpoint_directory)==directory)
            fail("new experiment requires a checkpoint directory separate from its parent");
        if(config->snapshots_enabled && canonical_path(config->snapshot_directory)==directory)
            fail("new experiment requires a snapshot directory separate from its parent");
    }
}
// Ordinary numeric settings can share this comparison. uint64 seeds are compared
// separately below, because converting them to double would discard low bits.
void changed(const char *key,double old_value,double new_value) {
    if(old_value==new_value) return;new_experiment=true;
    if(RANK==0) fprintf(stderr,"WARNING: new experiment: %s changed %.17g -> %.17g\n",key,old_value,new_value);
}
}

// Called before CUDA setup. Preserve old configurations with explicit defaults,
// resolve one seed for all compute ranks, and derive the shared power/viscosity.
void forcing_configure(config_t *cfg) {
    configured=true;current={};current.version=1;
    phase_shift_configure(cfg);
    const char *method="negative_damping";
    if(config_lookup(cfg,"application.forcing_method") && !config_lookup_string(cfg,"application.forcing_method",&method)) fail("forcing_method must be a string");
    if(!strcmp(method,"alvelius")) current.method=1;
    else if(strcmp(method,"negative_damping")) fail("forcing_method must be negative_damping or alvelius");
    config_setting_t *enabled=config_lookup(cfg,"application.forcing");
    if(!enabled || config_setting_type(enabled)!=CONFIG_TYPE_BOOL) fail("application.forcing must be a boolean");
    current.enabled=config_setting_get_bool(enabled);
    if(!config_lookup_int(cfg,"application.forcing_kf",&current.forcing_kf)) fail("missing forcing_kf");
    // Both forcing methods use the same effective float power and viscosity.
    // energy_in remains positive even when the separate enable flag is false.
    configureEnergyInput(cfg);
    current.energy_in=double(ENERGY_IN); // Persist the effective float power.
    // Alvelius has a fixed inclusive lower radius of 1 and an exclusive upper
    // radius. Its Gaussian peak/width are different controls from forcing_kf.
    current.k_max=number(cfg,"application.alvelius.k_max",2);
    current.k_peak=number(cfg,"application.alvelius.k_peak",1.5);
    current.sigma=number(cfg,"application.alvelius.sigma",0.5);
    if(current.k_max<=1 || current.k_max>floor(sqrt(2.0)*N/3) || current.k_peak<1 ||
       current.k_peak>=current.k_max || current.sigma<=0) fail("invalid Alvelius k_max, k_peak or sigma");
    // Keep the selector as well as the resolved uint64 value. RANDOM is resolved
    // at startup; an unchanged RANDOM restart later restores the saved value.
    current.seed=1000;
    config_setting_t *seed=config_lookup(cfg,"application.forcing_seed");
    if(seed) {
        const int type=config_setting_type(seed);
        if(type==CONFIG_TYPE_STRING) {
            const char *text=config_setting_get_string(seed);
            if(!strcmp(text,"RANDOM")) current.random_seed=1;
            else {
                // Decimal strings also represent the upper half of uint64 seeds.
                if(!text[0]) fail("empty forcing_seed");
                for(const char *p=text;*p;++p) if(*p<'0' || *p>'9') fail("forcing_seed must be a nonnegative integer, decimal uint64 string or RANDOM");
                char *end=nullptr;errno=0;current.seed=strtoull(text,&end,10);
                if(errno==ERANGE || !end || *end) fail("forcing_seed exceeds uint64 range");
            }
        } else if(type==CONFIG_TYPE_INT || type==CONFIG_TYPE_INT64) {
            const long long value=type==CONFIG_TYPE_INT ? config_setting_get_int(seed) : config_setting_get_int64(seed);
            if(value<0) fail("forcing_seed must be nonnegative");current.seed=(unsigned long long)value;
        } else fail("forcing_seed must be integer or RANDOM");
    }
    // Stage 1 defaults to legacy repair for an uncontaminated old-method regression.
    // Alvelius always requires the explicit, startup-corrected path.
    const char *symmetry=current.method ? "direct" : "legacy";
    if(config_lookup(cfg,"application.symmetry") && !config_lookup_string(cfg,"application.symmetry",&symmetry)) fail("symmetry must be a string");
    if(!strcmp(symmetry,"direct")) current.symmetry=1;
    else if(strcmp(symmetry,"legacy")) fail("symmetry must be direct or legacy");
    if(current.method && !current.symmetry) fail("Alvelius requires symmetry=direct");
    // Only one rank requests entropy. All ranks receive exactly the same key;
    // random words within that key are indexed by global mode and absolute step.
    if(current.random_seed && RANK==0) {
        try {std::random_device entropy;current.seed=(static_cast<unsigned long long>(entropy())<<32)^entropy();}
        catch(...) {fail("cannot obtain RANDOM seed entropy");}
    }
    mpiCheck(MPI_Bcast(&current.seed,1,MPI_UNSIGNED_LONG_LONG,0,COMPUTE_COMM),"forcing resolved seed");
}
// These queries also remain safe before runtime configuration has been read.
bool forcing_is_alvelius() {return configured && current.method==1;}
bool forcing_direct_symmetry() {return configured && current.symmetry==1;}
// After restart reconciliation/startup repair, allocate one reusable generator
// only for enabled Alvelius forcing. Negative damping needs no such buffers.
void forcing_start(vectorField u) {
    if(RANK==0) printf("# Forcing: method=%s enabled=%d energy_in=%.17g nu=%.17g seed=%llu selector=%s symmetry=%s RNG=Philox4x32-10-v1\n",
        current.method ? "alvelius" : "negative_damping",current.enabled,current.energy_in,1.0/REYNOLDS,current.seed,current.random_seed ? "RANDOM" : "numeric",current.symmetry ? "direct" : "legacy");
    if(!forcing_is_alvelius() || !current.enabled) return;
    try {generator=hit_alvelius::create(N,IGLOBAL,NXSIZE,{1,current.k_max,current.k_peak,current.sigma,current.energy_in,current.seed});}
    catch(const std::exception &e) {fail(e.what());}
    cuda_ok(cudaMallocHost((void**)&status,sizeof(*status)),"allocate pinned status");
    cuda_ok(cudaMallocHost((void**)&local_power,sizeof(*local_power)),"allocate pinned production");
    cuda_ok(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming),"create force-ready event");
    (void)u;
}
// Generate once from the unshifted starting velocity and accepted/clipped dt.
// Keep the coefficients fixed until all RK current/history uses are complete.
void forcing_generate(vectorField u,unsigned long long step,double dt,bool budget) {
    if(!generator) return;generated_step=step;
    hit_gpu_timing_begin(HIT_TIMER_GPU_FORCE_GENERATION,compute_stream);
    cuda_ok(hit_alvelius::generate(generator,u.x,u.y,u.z,step,dt,compute_stream),"generate force");
    hit_gpu_timing_finish(HIT_TIMER_GPU_FORCE_GENERATION,compute_stream);
    power_pending=budget;
    // Production is sampled only at the existing budget cadence, using the same
    // starting state and dt as the generated force (not a later RK velocity).
    if(budget) {
        cuda_ok(hit_alvelius::sample_power(generator,u.x,u.y,u.z,dt,local_power,compute_stream),"sample forcing production");
    }
    hit_gpu_timing_interval status_interval;
    hit_gpu_interval_begin(&status_interval,HIT_TIMER_FORCE_STATUS_D2H,compute_stream,sizeof(*status));
    cuda_ok(hit_alvelius::copy_status_async(generator,status,compute_stream),"copy numerical status");
    hit_gpu_interval_finish(&status_interval);
    cuda_ok(cudaEventRecord(ready,compute_stream),"record force ready");
}
// Call after a nonlinear RHS has returned to unshifted Fourier coordinates.
// Each call adds the same coefficients to the newly evaluated RHS; RK weights
// determine their contribution, rather than repeatedly scaling/redrawing force.
void forcing_add(vectorField rhs) {
    if(!generator) return;
    hit_gpu_timing_begin(HIT_TIMER_GPU_FORCE_APPLICATION,compute_stream);
    cuda_ok(hit_alvelius::add_rhs(generator,rhs.x,rhs.y,rhs.z,compute_stream),"apply compact force");
    hit_gpu_timing_finish(HIT_TIMER_GPU_FORCE_APPLICATION,compute_stream);
}
// The existing projection kernel ORs full-field nonfinite detections into this
// flag; nullptr disables that extra check when no Alvelius generator is active.
unsigned int *forcing_velocity_status() {return hit_alvelius::device_status(generator);}
// Inspect status only after its stream event completes. This may be used for a
// sampled budget and again after projection before accepting the completed step.
// The wait includes preceding queued work, so it is not an isolated force cost.
void forcing_complete(unsigned long long step) {
    if(!generator) return;
    const double start=hit_timing_active() ? hit_timing_now() : 0;
    // Recopy after projection so nonfinite full-field outputs are caught too.
    // This stream-specific completion is needed before accepting a timestep.
    hit_gpu_timing_interval interval;
    hit_gpu_interval_begin(&interval,HIT_TIMER_FORCE_STATUS_D2H,compute_stream,sizeof(*status));
    cuda_ok(hit_alvelius::copy_status_async(generator,status,compute_stream),"copy final forcing/velocity status");
    hit_gpu_interval_finish(&interval);
    cuda_ok(cudaEventRecord(ready,compute_stream),"record final status ready");
    cuda_ok(cudaEventSynchronize(ready),"complete forcing/velocity status");
    if(hit_timing_active()) hit_timing_add(HIT_TIMER_FORCE_STATUS_WAIT,hit_timing_now()-start,0);
    if(*status) {fprintf(stderr,"ERROR: Alvelius rank %d timestep %llu numerical status=%u\n",RANK,step,*status);fail("invalid velocity or unrepresentable force");}
}
// Generation queued a compact local reduction and D2H copy. Make them visible
// before one scalar compute-communicator sum; no reduction is done per RK stage.
double forcing_sample_power() {
    if(!generator) return 0;
    forcing_complete(generated_step);
    if(!power_pending) fail("production requested without sample");
    double result=0;mpiCheck(MPI_Allreduce(local_power,&result,1,MPI_DOUBLE,MPI_SUM,COMPUTE_COMM),"Alvelius sampled production");
    if(!std::isfinite(result)) fail("nonfinite sampled production");return result;
}
// Finish outstanding uses before freeing device/pinned-host buffers and event.
void forcing_stop() {
    if(!generator) return;
    cuda_ok(cudaStreamSynchronize(compute_stream),"finish force uses");
    cuda_ok(hit_alvelius::destroy(&generator),"release force buffers");
    cuda_ok(cudaEventDestroy(ready),"release event");
    cuda_ok(cudaFreeHost(status),"release status");cuda_ok(cudaFreeHost(local_power),"release production");
    status=nullptr;local_power=nullptr;
}
// Snapshot the last sampled state, not an exact per-RK-stage energy integral.
// budget slots: time, K, input, dissipation, cumulative input/dissipation, initial
// K, reserved. turnover slots: sample time, inverse turnover time, total turns.
void forcing_capture_histories(const budget_history *b,const turnover_history *t) {
    current.budget_initialized=b->initialized;current.turnover_initialized=t->initialized;
    const double values[8]={b->time,b->energy,b->input,b->dissipation,b->cumulative_input,b->cumulative_dissipation,b->initial_energy,0};
    memcpy(current.budget,values,sizeof(values));current.turnover[0]=t->time;current.turnover[1]=t->rate;current.turnover[2]=t->turnovers;
}
// Only an unchanged metadata-bearing continuation inherits sampled totals.
// Legacy or deliberately changed experiments retain the caller zero histories.
void forcing_restore_histories(budget_history *b,turnover_history *t) {
    if(!have_saved || new_experiment) return;
    b->initialized=saved.budget_initialized;b->time=saved.budget[0];b->energy=saved.budget[1];b->input=saved.budget[2];b->dissipation=saved.budget[3];
    b->cumulative_input=saved.budget[4];b->cumulative_dissipation=saved.budget[5];b->initial_energy=saved.budget[6];
    t->initialized=saved.turnover_initialized;t->time=saved.turnover[0];t->rate=saved.turnover[1];t->turnovers=saved.turnover[2];
}
// Return plain values so asynchronous writers cannot observe later mutations.
forcing_record forcing_snapshot() {forcing_record record=current;record.phase=phase_shift_snapshot();return record;}
// Write the same record for synchronous and asynchronous checkpoints. With
// several I/O ranks, all join the collective transfer but only writer 0 selects
// data; empty selections on the other writers prevent competing scalar writes.
void forcing_write_metadata(hid_t file,const forcing_record &record) {
    if(!record.version) return;
    hid_t type=metadata_type(),space=H5Screate(H5S_SCALAR);
    hid_t dataset=H5Dcreate2(file,"forcing_metadata",type,space,H5P_DEFAULT,H5P_DEFAULT,H5P_DEFAULT);
    if(dataset<0) fail("create forcing checkpoint metadata");
    hid_t file_space=H5Dget_space(dataset),transfer=H5Pcreate(H5P_DATASET_XFER);
    if(file_space<0 || transfer<0) fail("create forcing metadata transfer");
    int io_size=0;
    if(IO_COMM!=MPI_COMM_NULL) mpiCheck(MPI_Comm_size(IO_COMM,&io_size),"forcing metadata writer count");
    if(io_size>1) {
        int io_rank=0;mpiCheck(MPI_Comm_rank(IO_COMM,&io_rank),"forcing metadata writer rank");
        h5ok(H5Pset_dxpl_mpio(transfer,H5FD_MPIO_COLLECTIVE));
        if(io_rank!=0) {h5ok(H5Sselect_none(space));h5ok(H5Sselect_none(file_space));}
    }
    h5ok(H5Dwrite(dataset,type,space,file_space,transfer,&record));
    h5ok(H5Pclose(transfer));h5ok(H5Sclose(file_space));
    h5ok(H5Dclose(dataset));h5ok(H5Sclose(space));h5ok(H5Tclose(type));
    phase_shift_write_metadata(file,record.phase);
}
// Read one parent record, broadcast it, and classify continuation versus a new
// experiment. A file with no forcing dataset is explicitly treated as legacy.
// Check scalar shape and every required member before H5Dread; value checks
// alone cannot detect missing seed fields or a malformed array dataspace.
void forcing_read_metadata(const char *filename) {
    if(phase_shift_read_metadata(filename)) new_experiment=true;
    int present=0;
    if(RANK==0) {
        hid_t file=H5Fopen(filename,H5F_ACC_RDONLY,H5P_DEFAULT);if(file<0) fail("open forcing metadata");
        const htri_t exists=H5Lexists(file,"forcing_metadata",H5P_DEFAULT);if(exists<0) fail("inspect forcing metadata");
        present=exists>0;
        if(present) {hid_t d=H5Dopen2(file,"forcing_metadata",H5P_DEFAULT),type=metadata_type();validate_metadata(d);h5ok(H5Dread(d,type,H5S_ALL,H5S_ALL,H5P_DEFAULT,&saved));h5ok(H5Dclose(d));h5ok(H5Tclose(type));}
        h5ok(H5Fclose(file));
    }
    mpiCheck(MPI_Bcast(&present,1,MPI_INT,0,COMPUTE_COMM),"forcing metadata presence");
    if(!present) {new_experiment=true;if(RANK==0) fprintf(stderr,"WARNING: legacy checkpoint has no forcing metadata: new experiment/accumulation segment; exact forcing continuation is not claimed\n");return;}
    mpiCheck(MPI_Bcast(&saved,sizeof(saved),MPI_BYTE,0,COMPUTE_COMM),"forcing checkpoint metadata");
    if(saved.version!=1 || !std::isfinite(saved.energy_in) || saved.energy_in<=0) fail("invalid forcing checkpoint metadata");
    if(saved.random_seed<0 || saved.random_seed>1 || saved.budget_initialized<0 || saved.budget_initialized>1 ||
       saved.turnover_initialized<0 || saved.turnover_initialized>1 ||
       saved.method<0 || saved.method>1 || saved.enabled<0 || saved.enabled>1 ||
       saved.symmetry<0 || saved.symmetry>1 || (saved.method && !saved.symmetry) ||
       saved.forcing_kf<2 || saved.forcing_kf>int(floor(sqrt(2.0)*N/3)) || !std::isfinite(saved.k_max) ||
       !std::isfinite(saved.k_peak) || !std::isfinite(saved.sigma) || saved.k_max<=1 ||
       saved.k_max>floor(sqrt(2.0)*N/3) || saved.k_peak<1 || saved.k_peak>=saved.k_max || saved.sigma<=0)
        fail("invalid forcing checkpoint settings");
    for(int i=0;i<8;++i) if(!std::isfinite(saved.budget[i])) fail("invalid budget checkpoint history");
    for(int i=0;i<3;++i) if(!std::isfinite(saved.turnover[i])) fail("invalid turnover checkpoint history");
    have_saved=true;
    // RANDOM on both sides means continue the parent random sequence. A changed
    // numeric key or selector is instead reported as a new experiment below.
    if(current.random_seed && saved.random_seed) current.seed=saved.seed;
    changed("forcing_method",saved.method,current.method);changed("forcing enabled",saved.enabled,current.enabled);
    changed("forcing_kf",saved.forcing_kf,current.forcing_kf);
    changed("energy_in",saved.energy_in,current.energy_in);changed("symmetry",saved.symmetry,current.symmetry);
    changed("k_max",saved.k_max,current.k_max);changed("k_peak",saved.k_peak,current.k_peak);changed("sigma",saved.sigma,current.sigma);
    changed("seed selector",saved.random_seed,current.random_seed);
    if(saved.seed!=current.seed) {new_experiment=true;if(RANK==0) fprintf(stderr,"WARNING: new experiment: forcing_seed changed %llu -> %llu\n",saved.seed,current.seed);}
}
// A matching viscosity is immediately compatible. Otherwise permit only the
// documented energy_in change when old_nu matches the saved/reference power
// under the same legacy formula; the configured new viscosity stays active.
bool forcing_restart_viscosity(double old_nu) {
    if(old_nu==1.0/REYNOLDS) return true;
    const float old_power=have_saved ? float(saved.energy_in) : 1.0f;
    const float old_re=powf(sqrt(2.0f)/3.0f*NSS/RES,4.0f/3.0f)*powf(old_power,-1.0f/3.0f);
    if(old_nu!=1.0/old_re || (have_saved && saved.energy_in==current.energy_in)) return false;
    new_experiment=true;
    if(RANK==0) fprintf(stderr,"WARNING: new experiment: viscosity changed %.17g -> %.17g with energy_in\n",old_nu,1.0/REYNOLDS);
    return true;
}
// Record effective controls, resolved RNG key/counter convention and parentage.
// Include effective phase-shift controls and their independent RNG domain.
void forcing_provenance(const case_config_t *config,const char *restart) {
    const char *path=config->statfile;
    if(RANK!=0 || !configured) return;
    ensure_output_parent(path);
    if(new_experiment) protect_new_outputs(config,restart);
    const std::string name=std::string(path)+".forcing.txt";
    FILE *file=fopen(name.c_str(),"wx");if(!file) fail("forcing provenance exists or cannot be created; choose a fresh output path");
    fprintf(file,"method=%s\nenabled=%d\nenergy_in=%.17g\nnu=%.17g\nk_min=1\nk_max=%.17g\nk_peak=%.17g\nsigma=%.17g\nseed_selector=%s\nresolved_seed=%llu\nrng=Philox4x32-10-v1\nmode_key=((kx*N+ky)*(N/2+1)+kz); counter=(mode_low,mode_high,step_low,step_high)\nsymmetry=%s\nnew_experiment=%d\n",
        current.method ? "alvelius" : "negative_damping",current.enabled,current.energy_in,1.0/REYNOLDS,current.k_max,current.k_peak,current.sigma,current.random_seed ? "RANDOM" : "numeric",current.seed,current.symmetry ? "direct" : "legacy",new_experiment);
    fprintf(file,"forcing_kf=%d\nN=%d\nRES=%.17g\nCFL=%.17g\ncompute_ranks=%d\nparent_checkpoint=%s\n",current.forcing_kf,N,(double)RES,(double)config->CFL,SIZE,restart ? restart : "");
    phase_shift_provenance(file);
    if(fclose(file)) fail("close forcing provenance");
}
