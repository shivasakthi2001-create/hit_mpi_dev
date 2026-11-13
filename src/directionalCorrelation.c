#include "turH.h"
#include "directionalCorrelation.h"
#include <string>
#include <vector>
#include <cstring>

struct directional_correlation_recorder {
    FILE *correlations, *spectra;
    directional_correlation_gpu *gpu;
    std::vector<double> local, global;
    std::vector<cufftDoubleComplex> values;
};
static std::string correlation_path, directional_spectrum_path;
static void correlation_fail(const char *message) {
    fprintf(stderr,"Directional correlation: %s\n",message);
    MPI_Abort(MPI_COMM_WORLD,1); abort();
}
static config_setting_t *member(config_setting_t *group,const char *key,int type) {
    config_setting_t *s=config_setting_get_member(group,key);
    if(s && config_setting_type(s)!=type) correlation_fail(key);
    return s;
}
void configure_directional_correlation(config_t *config,case_config_t *c,const char *root) {
    c->correlation_enabled=0; c->correlation_every=5;
    const char *file="statistics/directional_correlation.csv";
    const char *spectrum="statistics/directional_spectrum.csv";
    config_setting_t *g=config_lookup(config,"application.directional_correlation");
    if(g) {
        if(config_setting_type(g)!=CONFIG_TYPE_GROUP) correlation_fail("expected a configuration group");
        config_setting_t *s=member(g,"enabled",CONFIG_TYPE_BOOL);
        if(s) c->correlation_enabled=config_setting_get_bool(s);
        s=member(g,"every",CONFIG_TYPE_INT); if(s) c->correlation_every=config_setting_get_int(s);
        s=member(g,"file",CONFIG_TYPE_STRING); if(s) file=config_setting_get_string(s);
        s=member(g,"spectrum_file",CONFIG_TYPE_STRING); if(s) spectrum=config_setting_get_string(s);
    }
    correlation_path=resolve_output_path(root,file);
    directional_spectrum_path=resolve_output_path(root,spectrum);
    c->correlation_file=correlation_path.c_str();
    c->directional_spectrum_file=directional_spectrum_path.c_str();
    if(!c->correlation_enabled) return;
    if(N<2 || N%2) correlation_fail("requires an even physical grid size");
    if(c->correlation_every<=0 || !file[0] || !spectrum[0] || !strcmp(file,"-") || !strcmp(spectrum,"-"))
        correlation_fail("every must be positive and output filenames nonempty");
    // Compare all resolved output names BEFORE opening anything. Exclusive file
    // creation is a second guard, including reruns and restart output collisions.
    const char *others[]={c->statfile,c->probe_file,c->spectrum_file,c->budget_file,
        c->write_file,c->writeU,c->writeV,c->writeW,c->timing_file,c->restart_file,
        c->checkpoints_overwrite ? c->checkpoint_file : NULL};
    if(correlation_path==directional_spectrum_path) correlation_fail("output files must differ");
    for(const char *other:others) if(other &&
        (correlation_path==other || directional_spectrum_path==other))
        correlation_fail("output path collides with another diagnostic or field");
}
static FILE *correlation_open(const char *path,const char *header) {
    if(RANK!=0) return NULL;
    ensure_output_parent(path);
    FILE *f=fopen(path,"wx");
    if(!f) correlation_fail("cannot create output (choose fresh paths on restart)");
    if(fputs(header,f)==EOF || fflush(f)) correlation_fail("cannot write header");
    return f;
}
directional_correlation_recorder *open_directional_correlation(const case_config_t *c) {
    if(!c->correlation_enabled) return NULL; // No allocation/FFT/output when off.
    directional_correlation_recorder *r=new directional_correlation_recorder{};
    r->correlations=correlation_open(c->correlation_file,
        "step,time,axis,lag_index,separation,R_uu,R_vv,R_ww,rho_uu,rho_vv,rho_ww\n");
    r->spectra=correlation_open(c->directional_spectrum_file,
        "step,time,axis,k_index,wavenumber,power_u,power_v,power_w\n");
    r->local.resize(9*N);
    if(RANK==0) {r->global.resize(9*N);r->values.resize(9*N);}
    r->gpu=create_directional_correlation_gpu(RANK==0);
    return r;
}
void sample_directional_correlation(directional_correlation_recorder *r,vectorField u,
                                    long long step,double time) {
    if(!r) return;
    const double start=hit_timing_active() ? hit_timing_now() : 0;
    // Earlier writes to u and these read-only kernels share compute_stream.
    // The spectral-layout slab has global kx=IGLOBAL+local_x. There is no
    // assumption that a rank owns the whole x direction before this reduction.
    directional_power_gpu(r->gpu,u,r->local.data());
    hit_timing_set_mpi_detail(HIT_TIMER_CORRELATION_MPI);
    mpiCheck(MPI_Reduce(r->local.data(),RANK==0 ? r->global.data() : NULL,
        9*N,MPI_DOUBLE,MPI_SUM,0,COMPUTE_COMM),"directional spectrum reduction");
    hit_timing_clear_mpi_detail();
    if(RANK==0) {
        // Root NOW owns nine complete contiguous length-N vectors. The local
        // batched 1D iFFT therefore never transforms a truncated distributed slab.
        directional_ifft_gpu(r->gpu,r->global.data(),r->values.data());
        const double output_start=hit_timing_active() ? hit_timing_now() : 0;
        const char *axes[3]={"x","y","z"};
        for(int a=0;a<3;++a) {
            double variance[3];
            for(int c=0;c<3;++c) {
                variance[c]=r->values[(a*3+c)*N].x;
                if(!isfinite(variance[c]) || variance[c]<0) correlation_fail("invalid variance");
            }
            for(int q=0;q<N;++q) {
                const double *p=r->global.data()+a*3*N+q;
                if(fprintf(r->spectra,"%lld,%.17e,%s,%d,%d,%.17e,%.17e,%.17e\n",
                    step,time,axes[a],q,q<N/2?q:q-N,p[0],p[N],p[2*N])<0)
                    correlation_fail("cannot write directional spectrum");
            }
            for(int lag=0;lag<=N/2;++lag) {
                double cov[3],rho[3];
                for(int c=0;c<3;++c) {
                    const cufftDoubleComplex value=r->values[(a*3+c)*N+lag];
                    if(!isfinite(value.x) || !isfinite(value.y)) correlation_fail("nonfinite covariance");
                    cov[c]=value.x;
                    rho[c]=variance[c]>0 ? cov[c]/variance[c] : NAN;
                }
                if(fprintf(r->correlations,"%lld,%.17e,%s,%d,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e\n",
                    step,time,axes[a],lag,2*acos(-1.0)*lag/N,
                    cov[0],cov[1],cov[2],rho[0],rho[1],rho[2])<0)
                    correlation_fail("cannot write directional correlation");
            }
        }
        if(fflush(r->spectra) || fflush(r->correlations)) correlation_fail("cannot flush output");
        if(hit_timing_active()) hit_timing_add(HIT_TIMER_CORRELATION_OUTPUT,hit_timing_now()-output_start,0);
    }
    if(hit_timing_active()) hit_timing_add(HIT_TIMER_CORRELATION_TOTAL,hit_timing_now()-start,0);
}
void close_directional_correlation(directional_correlation_recorder *r) {
    if(!r) return;
    if((r->spectra && fclose(r->spectra)) || (r->correlations && fclose(r->correlations)))
        correlation_fail("cannot close output");
    destroy_directional_correlation_gpu(r->gpu); delete r;
}
