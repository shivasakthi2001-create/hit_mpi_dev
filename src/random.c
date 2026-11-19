#include "turH.h"
#include "phaseShiftRuntime.h"
#include "phaseShiftCore.h"
#include <cerrno>
#include <climits>
#include <cstring>
#include <random>
namespace {
phase_shift_record phase={1,0,0,1000};
void fail(const char *message) {
    fprintf(stderr,"ERROR: phase shifts rank %d: %s\n",RANK,message);
    MPI_Abort(MPI_COMM_WORLD,1);abort();
}
void h5ok(herr_t code) {if(code<0) fail("phase-shift metadata HDF5 failure");}
}
// Absence of the group preserves legacy repeated srand(1000) behavior. The
// supplied run.conf explicitly opts into varying Philox shifts instead.
void phase_shift_configure(config_t *cfg) {
    phase={1,0,0,1000};
    config_setting_t *group=config_lookup(cfg,"application.phase_shift");
    if(group) {
        if(config_setting_type(group)!=CONFIG_TYPE_GROUP) fail("phase_shift must be a group");
        config_setting_t *mode=config_setting_get_member(group,"random");
        if(!mode || config_setting_type(mode)!=CONFIG_TYPE_BOOL) fail("phase_shift.random must be a boolean");
        phase.varying=config_setting_get_bool(mode);phase.seed=phase.varying ? 2000 : 1000;
        config_setting_t *seed=config_setting_get_member(group,"seed");
        if(seed) {
            const int type=config_setting_type(seed);
            if(type==CONFIG_TYPE_STRING) {
                const char *s=config_setting_get_string(seed);
                if(!strcmp(s,"RANDOM")) phase.random_seed=1;
                else {
                    if(!s[0]) fail("empty phase_shift.seed");
                    for(const char *q=s;*q;++q) if(*q<'0'||*q>'9') fail("phase_shift.seed must be nonnegative integer, decimal uint64 string or RANDOM");
                    char *end=nullptr;errno=0;phase.seed=strtoull(s,&end,10);
                    if(errno==ERANGE || !end || *end) fail("phase_shift.seed exceeds uint64 range");
                }
            } else if(type==CONFIG_TYPE_INT || type==CONFIG_TYPE_INT64) {
                const long long value=type==CONFIG_TYPE_INT ? config_setting_get_int(seed) : config_setting_get_int64(seed);
                if(value<0) fail("phase_shift.seed must be nonnegative");phase.seed=(unsigned long long)value;
            } else fail("invalid phase_shift.seed type");
        }
    }
    if(phase.random_seed && RANK==0) {
        try {std::random_device entropy;phase.seed=(static_cast<unsigned long long>(entropy())<<32)^entropy();}
        catch(...) {fail("cannot obtain phase_shift RANDOM seed entropy");}
        if(!phase.varying) phase.seed&=UINT_MAX;
    }
    if(!phase.varying && phase.seed>UINT_MAX) fail("repeated libc-rand seed must fit unsigned int");
    mpiCheck(MPI_Bcast(&phase.seed,1,MPI_UNSIGNED_LONG_LONG,0,COMPUTE_COMM),"phase-shift resolved seed");
}
// Legacy repeated mode deliberately preserves the old libc draws and broadcast.
// Varying mode is rank-independent host arithmetic without per-step MPI or CUDA.
void genDelta(float *delta,unsigned long long step) {
    if(phase.varying) {
        for(unsigned c=0;c<3;++c) delta[c]=phase_shift_fraction(phase.seed,step,c);
    } else {
        srand((unsigned)phase.seed);
        for(int c=0;c<3;++c) delta[c]=float(rand()%10000)/10001.0f;
        mpiCheck(MPI_Bcast(delta,3,MPI_FLOAT,0,COMPUTE_COMM),"repeated phase shifts");
    }
}
phase_shift_record phase_shift_snapshot() {return phase;}
// Store algorithm version/mode/selector/key separately to preserve the existing
// forcing_metadata schema. All writers join; only writer zero selects data.
void phase_shift_write_metadata(hid_t file,const phase_shift_record &record) {
    const unsigned long long values[4]={(unsigned long long)record.version,
        (unsigned long long)record.varying,(unsigned long long)record.random_seed,record.seed};
    hsize_t length=4;hid_t space=H5Screate_simple(1,&length,nullptr);
    hid_t dataset=H5Dcreate2(file,"phase_shift_metadata",H5T_STD_U64LE,space,H5P_DEFAULT,H5P_DEFAULT,H5P_DEFAULT);
    if(dataset<0) fail("create phase_shift_metadata");
    hid_t filespace=H5Dget_space(dataset),transfer=H5Pcreate(H5P_DATASET_XFER);
    int writers=0;if(IO_COMM!=MPI_COMM_NULL) mpiCheck(MPI_Comm_size(IO_COMM,&writers),"phase metadata writers");
    if(writers>1) {
        int rank=0;mpiCheck(MPI_Comm_rank(IO_COMM,&rank),"phase metadata writer rank");
        h5ok(H5Pset_dxpl_mpio(transfer,H5FD_MPIO_COLLECTIVE));
        if(rank) {h5ok(H5Sselect_none(space));h5ok(H5Sselect_none(filespace));}
    }
    h5ok(H5Dwrite(dataset,H5T_NATIVE_ULLONG,space,filespace,transfer,values));
    h5ok(H5Pclose(transfer));h5ok(H5Sclose(filespace));h5ok(H5Dclose(dataset));h5ok(H5Sclose(space));
}
bool phase_shift_read_metadata(const char *filename) {
    unsigned long long values[4]={};int present=0;
    if(RANK==0) {
        hid_t file=H5Fopen(filename,H5F_ACC_RDONLY,H5P_DEFAULT);if(file<0) fail("open phase checkpoint");
        const htri_t exists=H5Lexists(file,"phase_shift_metadata",H5P_DEFAULT);if(exists<0) fail("inspect phase metadata");
        present=exists>0;
        if(present) {
            hid_t d=H5Dopen2(file,"phase_shift_metadata",H5P_DEFAULT),s=H5Dget_space(d),type=H5Dget_type(d);
            hsize_t length=0;
            if(H5Sget_simple_extent_ndims(s)!=1 || H5Sget_simple_extent_dims(s,&length,nullptr)<0 || length!=4 ||
               H5Tget_class(type)!=H5T_INTEGER || H5Tget_size(type)!=8 || H5Tget_precision(type)!=64 || H5Tget_sign(type)!=H5T_SGN_NONE)
                fail("phase_shift_metadata must be four uint64 values");
            h5ok(H5Dread(d,H5T_NATIVE_ULLONG,H5S_ALL,H5S_ALL,H5P_DEFAULT,values));
            h5ok(H5Tclose(type));h5ok(H5Sclose(s));h5ok(H5Dclose(d));
        }
        h5ok(H5Fclose(file));
    }
    mpiCheck(MPI_Bcast(&present,1,MPI_INT,0,COMPUTE_COMM),"phase metadata presence");
    if(!present) {
        if(RANK==0) fprintf(stderr,"WARNING: legacy checkpoint has no phase-shift metadata: new experiment/accumulation segment; exact phase continuation is not claimed\n");
        return true;
    }
    mpiCheck(MPI_Bcast(values,4,MPI_UNSIGNED_LONG_LONG,0,COMPUTE_COMM),"phase metadata values");
    if(values[0]!=1 || values[1]>1 || values[2]>1 || (!values[1] && values[3]>UINT_MAX)) fail("invalid phase-shift metadata values");
    // RANDOM means continue the saved key only when the algorithm/mode matches.
    if(phase.random_seed && values[2] && values[1]==(unsigned)phase.varying) phase.seed=values[3];
    const bool changed=values[1]!=(unsigned)phase.varying || values[2]!=(unsigned)phase.random_seed || values[3]!=phase.seed;
    if(changed && RANK==0) fprintf(stderr,"WARNING: new experiment: phase shifts changed (random=%llu seed_selector=%llu seed=%llu) -> (random=%d seed_selector=%d seed=%llu)\n",
        values[1],values[2],values[3],phase.varying,phase.random_seed,phase.seed);
    return changed;
}
void phase_shift_provenance(FILE *file) {
    fprintf(file,"phase_shift_random=%d\nphase_shift_seed_selector=%s\nphase_shift_resolved_seed=%llu\nphase_shift_version=1\nphase_shift_rng=%s\n",
        phase.varying,phase.random_seed ? "RANDOM" : "numeric",phase.seed,
        phase.varying ? "Philox4x32-10" : "libc_rand_reseeded_each_step");
    fprintf(file,"phase_shift_counter=%s\n",phase.varying ?
        "(step_low,step_high,component,0x50485331); fraction=(word0>>8)/2^24" :
        "none; srand(seed) each step; fraction=(rand()%10000)/10001");
}
