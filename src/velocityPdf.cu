#include "turH_cuda.h"
#include "velocityPdf.h"
#include "velocityPdfBins.h"
#include "timing.h"
static const int PDF_BLOCKS=256, PDF_THREADS=256;
struct velocity_pdf_gpu {
    unsigned long long *partial,*counts,*host;
    cudaEvent_t complete,ready;
};
static __global__ void histogramPhysical(vectorField u,unsigned long long *partial,int nysize) {
    __shared__ unsigned long long counts[HIT_PDF_COUNTS];
    for(int b=threadIdx.x;b<HIT_PDF_COUNTS;b+=blockDim.x) counts[b]=0;
    __syncthreads();
    const double norm=1.0/(double(N)*N*N);
    // Sample the nonlinear term's existing phase-shifted lattice. A fractional
    // translation can change discrete histogram counts, while preserving the
    // continuous volume distribution; no fixed-point interpolation is applied.
    // After inverse FFT the layout is [local y][x][padded z]. Only N real
    // values per row are physical; the remaining two floats are never sampled.
    for(size_t q=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
        q<size_t(nysize)*NX*N;q+=size_t(gridDim.x)*blockDim.x) {
        const size_t h=(q/N)*(2*NZ)+q%N;
        const double values[3]={double(((const float*)u.x)[h])*norm,
                                double(((const float*)u.y)[h])*norm,
                                double(((const float*)u.z)[h])*norm};
        for(int c=0;c<3;++c) atomicAdd(counts+c*HIT_PDF_STRIDE+velocity_pdf_bin(values[c]),1ULL);
    }
    __syncthreads();
    for(int b=threadIdx.x;b<HIT_PDF_COUNTS;b+=blockDim.x)
        partial[size_t(blockIdx.x)*HIT_PDF_COUNTS+b]=counts[b];
}
static __global__ void sumPdfBlocks(const unsigned long long *partial,unsigned long long *out) {
    const int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=HIT_PDF_COUNTS) return;
    unsigned long long sum=0;
    for(int block=0;block<PDF_BLOCKS;++block) sum+=partial[size_t(block)*HIT_PDF_COUNTS+b];
    out[b]=sum;
}
velocity_pdf_gpu *create_velocity_pdf_gpu(void) {
    velocity_pdf_gpu *g=new velocity_pdf_gpu{};
    cudaCheck(cudaMalloc((void**)&g->partial,size_t(PDF_BLOCKS)*HIT_PDF_COUNTS*sizeof(unsigned long long)),"PDF partial histograms");
    cudaCheck(cudaMalloc((void**)&g->counts,HIT_PDF_COUNTS*sizeof(unsigned long long)),"PDF counts");
    cudaCheck(cudaMallocHost((void**)&g->host,HIT_PDF_COUNTS*sizeof(unsigned long long)),"PDF pinned counts");
    cudaCheck(cudaEventCreateWithFlags(&g->complete,cudaEventDisableTiming),"PDF completion event");
    cudaCheck(cudaEventCreateWithFlags(&g->ready,cudaEventDisableTiming),"PDF visibility event");
    return g;
}
void enqueue_velocity_pdf_gpu(velocity_pdf_gpu *g,vectorField physical) {
    const double start=hit_timing_active() ? hit_timing_now() : 0;
    hit_gpu_timing_begin(HIT_TIMER_GPU_PDF_HISTOGRAM,compute_stream);
    histogramPhysical<<<PDF_BLOCKS,PDF_THREADS,0,compute_stream>>>(physical,g->partial,NYSIZE);
    cudaCheck(cudaGetLastError(),"PDF physical histogram");
    sumPdfBlocks<<<(HIT_PDF_COUNTS+127)/128,128,0,compute_stream>>>(g->partial,g->counts);
    cudaCheck(cudaGetLastError(),"PDF block reduction");
    hit_gpu_timing_finish(HIT_TIMER_GPU_PDF_HISTOGRAM,compute_stream);
    cudaCheck(cudaEventRecord(g->complete,compute_stream),"PDF kernels complete");
    if(hit_timing_active()) hit_timing_add(HIT_TIMER_PDF_LAUNCH,hit_timing_now()-start,0);
    const double transfer=hit_timing_active() ? hit_timing_now() : 0;
    cudaCheck(cudaStreamWaitEvent(d2h_stream,g->complete,0),"PDF D2H dependency");
    hit_gpu_timing_begin(HIT_TIMER_GPU_PDF_D2H,d2h_stream);
    cudaCheck(cudaMemcpyAsync(g->host,g->counts,HIT_PDF_COUNTS*sizeof(unsigned long long),cudaMemcpyDeviceToHost,d2h_stream),"PDF counts D2H");
    hit_gpu_timing_finish(HIT_TIMER_GPU_PDF_D2H,d2h_stream);
    cudaCheck(cudaEventRecord(g->ready,d2h_stream),"PDF host ready event");
    if(hit_timing_active()) hit_timing_add(HIT_TIMER_PDF_D2H,hit_timing_now()-transfer,HIT_PDF_COUNTS*sizeof(unsigned long long));
}
const unsigned long long *wait_velocity_pdf_gpu(velocity_pdf_gpu *g) {
    const double start=hit_timing_active() ? hit_timing_now() : 0;
    // Host visibility is required by MPI; this wait is not added for timing.
    cudaCheck(cudaEventSynchronize(g->ready),"PDF counts ready");
    if(hit_timing_active()) hit_timing_add(HIT_TIMER_PDF_WAIT,hit_timing_now()-start,0);
    return g->host;
}
void destroy_velocity_pdf_gpu(velocity_pdf_gpu *g) {
    if(!g) return;
    cudaCheck(cudaEventDestroy(g->complete),"PDF completion event free");
    cudaCheck(cudaEventDestroy(g->ready),"PDF ready event free");
    cudaCheck(cudaFree(g->partial),"PDF partials free");
    cudaCheck(cudaFree(g->counts),"PDF counts free");
    cudaCheck(cudaFreeHost(g->host),"PDF pinned counts free");
    delete g;
}
