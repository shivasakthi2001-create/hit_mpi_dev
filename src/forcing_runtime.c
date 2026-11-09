#include "turH.h"
#include "forcing_runtime.h"
#include <cmath>
#include "symmetry.h"
#include <cstring>
#include <string>

namespace {
forcing_record current={},saved={};
bool configured=false,have_saved=false,new_experiment=false;
void fail(const char *message) {
    fprintf(stderr,"ERROR: forcing rank %d: %s\n",RANK,message);
    MPI_Abort(MPI_COMM_WORLD,1);abort();
}
void h5ok(herr_t result) {if(result<0) fail("forcing checkpoint metadata HDF5 failure");}
hid_t metadata_type() {
    hid_t t=H5Tcreate(H5T_COMPOUND,sizeof(forcing_record));if(t<0) fail("create forcing metadata type");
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
// This commit supports unchanged continuation. The following restart-policy
// change will explicitly classify and permit changed experiments.
void changed(const char *key,double old_value,double new_value) {
    if(old_value==new_value) return;
    fprintf(stderr,"Changed checkpoint setting: %s %.17g -> %.17g\n",key,old_value,new_value);
    fail("checkpoint forcing settings differ; changed-experiment restart support is not enabled");
}
}

// Snapshot the currently supported negative-damping controls. Reserved stochastic
// fields keep the version-1 on-disk layout stable for the later RK3 integration.
void forcing_configure(config_t *config) {
    current={};current.version=1;configured=true;
    const char *method="negative_damping";
    if(config_lookup(config,"application.forcing_method") &&
       (!config_lookup_string(config,"application.forcing_method",&method) || strcmp(method,"negative_damping")))
        fail("only negative_damping is integrated at this stage");
    config_setting_t *enabled=config_lookup(config,"application.forcing");
    if(!enabled || config_setting_type(enabled)!=CONFIG_TYPE_BOOL) fail("application.forcing must be boolean");
    current.enabled=config_setting_get_bool(enabled);
    if(!config_lookup_int(config,"application.forcing_kf",&current.forcing_kf)) fail("missing forcing_kf");
    current.energy_in=double(ENERGY_IN);current.symmetry=directSymmetryEnabled();
    current.k_max=2;current.k_peak=1.5;current.sigma=.5;current.seed=1000;
}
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
forcing_record forcing_snapshot() {return current;}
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
}
// Read one parent record, broadcast it, and classify continuation versus a new
// experiment. A file with no forcing dataset is explicitly treated as legacy.
// Check scalar shape and every required member before H5Dread; value checks
// alone cannot detect missing seed fields or a malformed array dataspace.
void forcing_read_metadata(const char *filename) {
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
    if(saved.seed!=current.seed) fail("forcing_seed differs from checkpoint; changed-experiment restart support is not enabled");
}
// Each invocation records its effective controls and parent before diagnostics
// are opened; exclusive creation prevents replacing an existing record.
void forcing_provenance(const case_config_t *config,const char *restart) {
    if(RANK!=0 || !configured) return;
    const std::string name=std::string(config->statfile)+".forcing.txt";
    ensure_output_parent(name.c_str());
    FILE *file=fopen(name.c_str(),"wx");if(!file) fail("forcing provenance exists or cannot be created; choose a fresh output path");
    fprintf(file,"method=negative_damping\nenabled=%d\nenergy_in=%.17g\nnu=%.17g\nforcing_kf=%d\nsymmetry=%s\nnew_experiment=%d\nparent_checkpoint=%s\n",
        current.enabled,current.energy_in,1.0/REYNOLDS,current.forcing_kf,current.symmetry ? "direct" : "legacy",new_experiment,restart ? restart : "");
    if(fclose(file)) fail("close forcing provenance");
}
