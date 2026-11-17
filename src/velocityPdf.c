#include "turH.h"
#include "velocityPdf.h"
#include "velocityPdfBins.h"
#include <array>
#include <string>
#include <cstring>
struct velocity_pdf_recorder {
    FILE *file;
    velocity_pdf_gpu *gpu;
    std::array<unsigned long long,HIT_PDF_COUNTS> global;
    bool pending;
};
static std::string pdf_path;
static void pdf_fail(const char *message) {
    fprintf(stderr,"ERROR: velocity PDF: %s\n",message);
    MPI_Abort(MPI_COMM_WORLD,1);abort();
}
void configure_velocity_pdf(config_t *config,case_config_t *c,const char *root) {
    c->pdf_enabled=0;c->pdf_every=0;c->pdf_file="";
    config_setting_t *g=config_lookup(config,"application.velocity_pdf");
    if(!g) return; // Backward compatible: no allocation, kernels or file.
    if(config_setting_type(g)!=CONFIG_TYPE_GROUP) pdf_fail("velocity_pdf must be a group");
    for(int i=0;i<config_setting_length(g);++i) {
        const char *key=config_setting_name(config_setting_get_elem(g,i));
        if(strcmp(key,"enabled") && strcmp(key,"every") && strcmp(key,"file")) pdf_fail("unknown velocity_pdf setting (bins are fixed)");
    }
    config_setting_t *enabled=config_setting_get_member(g,"enabled");
    if(!enabled || config_setting_type(enabled)!=CONFIG_TYPE_BOOL) pdf_fail("enabled must be a boolean");
    c->pdf_enabled=config_setting_get_bool(enabled);
    config_setting_t *every=config_setting_get_member(g,"every");
    if(every) {
        if(config_setting_type(every)!=CONFIG_TYPE_INT || config_setting_get_int(every)<=0) pdf_fail("every must be a positive integer");
        c->pdf_every=config_setting_get_int(every);
    }
    config_setting_t *file=config_setting_get_member(g,"file");
    if(file && config_setting_type(file)!=CONFIG_TYPE_STRING) pdf_fail("file must be a string");
    if(!c->pdf_enabled) return;
    if(!every || !file) pdf_fail("enabled PDF requires explicit every and file settings");
    const char *name=config_setting_get_string(file);
    if(!name[0] || !strcmp(name,"-")) pdf_fail("file must be a nonempty output filename");
    pdf_path=resolve_output_path(root,name);c->pdf_file=pdf_path.c_str();
    const char *others[]={c->statfile,c->probe_file,c->spectrum_file,c->budget_file,
        c->correlation_file,c->directional_spectrum_file,c->timing_file,c->restart_file,
        c->write_file,c->writeU,c->writeV,c->writeW,
        c->checkpoints_overwrite ? c->checkpoint_file : NULL};
    for(const char *other:others) if(other && pdf_path==other) pdf_fail("file collides with another output");
}
velocity_pdf_recorder *open_velocity_pdf(const case_config_t *c) {
    if(!c->pdf_enabled) return NULL;
    velocity_pdf_recorder *r=new velocity_pdf_recorder{};
    if(RANK==0) {
        ensure_output_parent(c->pdf_file);
        r->file=fopen(c->pdf_file,"wx");
        if(!r->file) pdf_fail("cannot create output; choose a fresh file on restart");
        if(fputs("step,time,dt,component,bin,bin_left,bin_right,count,pdf,total,underflow,overflow,nonfinite\n",r->file)==EOF || fflush(r->file)) pdf_fail("cannot write header");
    }
    r->gpu=create_velocity_pdf_gpu();return r;
}
void sample_velocity_pdf(velocity_pdf_recorder *r,vectorField physical) {
    if(r->pending) pdf_fail("previous sample has not been written");
    enqueue_velocity_pdf_gpu(r->gpu,physical);r->pending=true;
}
void write_velocity_pdf(velocity_pdf_recorder *r,long long step,double time,double dt) {
    if(!r->pending || !isfinite(time) || !isfinite(dt) || dt<=0) pdf_fail("invalid sample state or clock");
    const unsigned long long *local=wait_velocity_pdf_gpu(r->gpu);
    hit_timing_set_mpi_detail(HIT_TIMER_PDF_MPI);
    mpiCheck(MPI_Reduce(local,r->global.data(),HIT_PDF_COUNTS,MPI_UNSIGNED_LONG_LONG,MPI_SUM,0,COMPUTE_COMM),"PDF count reduction");
    hit_timing_clear_mpi_detail();
    // MPI wrapper accounts for pdf_mpi when timing is enabled; no second timer.
    if(RANK==0) {
        const double start=hit_timing_active() ? hit_timing_now() : 0;
        const unsigned long long total=static_cast<unsigned long long>(N)*N*N;
        for(int c=0;c<3;++c) {
            const auto *counts=r->global.data()+c*HIT_PDF_STRIDE;
            unsigned long long sum=0;for(int b=0;b<HIT_PDF_STRIDE;++b) sum+=counts[b];
            if(sum!=total) pdf_fail("count conservation failed (FFT padding/layout or MPI error)");
            if(counts[258]) pdf_fail("nonfinite physical velocity samples");
            for(int b=0;b<HIT_PDF_BINS;++b) {
                const double left=velocity_pdf_edge(b),right=velocity_pdf_edge(b+1);
                // Normalize by ALL points, not only those inside [-12,12].
                const double density=double(counts[b])/(double(total)*(right-left));
                if(fprintf(r->file,"%lld,%.17e,%.17e,%c,%d,%.17e,%.17e,%llu,%.17e,%llu,%llu,%llu,%llu\n",
                    step,time,dt,"uvw"[c],b,left,right,counts[b],density,total,counts[256],counts[257],counts[258])<0) pdf_fail("cannot write sample");
            }
        }
        if(fflush(r->file)) pdf_fail("cannot flush sample");
        if(hit_timing_active()) hit_timing_add(HIT_TIMER_PDF_OUTPUT,hit_timing_now()-start,0);
    }
    r->pending=false;
}
void close_velocity_pdf(velocity_pdf_recorder *r) {
    if(!r) return;
    if(r->pending) pdf_fail("unwritten final sample");
    if(r->file && fclose(r->file)) pdf_fail("cannot close output");
    destroy_velocity_pdf_gpu(r->gpu);delete r;
}
