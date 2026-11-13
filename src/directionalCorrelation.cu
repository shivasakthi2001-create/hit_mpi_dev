#include "turH_cuda.h"
#include "directionalCorrelation.h"
#include "timing.h"

// Persistent block histograms bound scratch by O(N), not by the grid volume.
static const int CORR_BLOCKS=64, CORR_THREADS=128;
struct directional_correlation_gpu {
    double *partial, *local, *host_power;
    cufftDoubleComplex *fft, *host_fft;
    cufftHandle plan;
};
static void corr_fft_check(cufftResult status) {
    if(status!=CUFFT_SUCCESS) {
        fprintf(stderr,"Directional correlation: cuFFT error %d\n",int(status));
        MPI_Abort(MPI_COMM_WORLD,1); abort();
    }
}
// Each y-grid block handles one separation axis. The stored field is always
// [local kx][global ky][kz>=0], not the transposed physical-space y slabs.
static __global__ void directionalPower(vectorField u,double *partial,
        int nxsize,int x_begin,bool shared_histogram) {
    extern __shared__ double cache[];
    const int axis=blockIdx.y, stride=3*N;
    double *out=partial+((axis*CORR_BLOCKS+blockIdx.x)*stride);
    double *hist=shared_histogram ? cache : out;
    for(int b=threadIdx.x;b<stride;b+=blockDim.x) hist[b]=0;
    __syncthreads();
    const double norm=1.0/(double(N)*N*N);
    for(size_t h=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
        h<size_t(nxsize)*NY*NZ;h+=size_t(gridDim.x)*blockDim.x) {
        const int x=int(h/(NY*NZ))+x_begin, y=int(h/NZ)%NY, z=int(h%NZ);
        if(x==0 && y==0 && z==0) continue; // Remove the spatial mean only.
        const int q=axis==0 ? x : axis==1 ? y : z;
        const int partner=q ? N-q : 0;
        const bool missing_partner=z>0 && z<N/2;
        const float2 v[3]={u.x[h],u.y[h],u.z[h]};
        for(int c=0;c<3;++c) {
            const double re=double(v[c].x)*norm, im=double(v[c].y)*norm;
            const double p=re*re+im*im;
            if(p==0.0) continue; // Dealiased zero modes need no atomic update.
            atomicAdd(hist+c*N+q,p);
            // A missing -kz mode lies at (-kx,-ky,-kz), possibly on another
            // rank's x slab. Deposit its power into the mirrored 1D bin HERE;
            // simply doubling bin q would give incorrect directional spectra.
            if(missing_partner) atomicAdd(hist+c*N+partner,p);
        }
    }
    __syncthreads();
    if(shared_histogram)
        for(int b=threadIdx.x;b<stride;b+=blockDim.x) out[b]=hist[b];
}
static __global__ void sumDirectional(const double *partial,double *out) {
    int q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=9*N) return;
    const int axis=q/(3*N), bin=q%(3*N);
    double sum=0;
    for(int b=0;b<CORR_BLOCKS;++b) sum+=partial[(axis*CORR_BLOCKS+b)*3*N+bin];
    out[q]=sum;
}
static __global__ void realToComplex(const double *in,cufftDoubleComplex *out) {
    const int q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q<9*N) {out[q].x=in[q];out[q].y=0;}
}
directional_correlation_gpu *create_directional_correlation_gpu(bool fft_owner) {
    directional_correlation_gpu *g=new directional_correlation_gpu{};
    cudaCheck(cudaMalloc((void**)&g->partial,size_t(CORR_BLOCKS)*9*N*sizeof(double)),"correlation partials");
    cudaCheck(cudaMalloc((void**)&g->local,9*N*sizeof(double)),"correlation powers");
    cudaCheck(cudaMallocHost((void**)&g->host_power,9*N*sizeof(double)),"correlation pinned powers");
    if(fft_owner) {
        cudaCheck(cudaMalloc((void**)&g->fft,9*N*sizeof(cufftDoubleComplex)),"correlation FFT buffer");
        cudaCheck(cudaMallocHost((void**)&g->host_fft,9*N*sizeof(cufftDoubleComplex)),"correlation pinned FFT");
        int length=N;
        corr_fft_check(cufftPlanMany(&g->plan,1,&length,NULL,1,N,NULL,1,N,CUFFT_Z2Z,9));
        corr_fft_check(cufftSetStream(g->plan,compute_stream));
    }
    return g;
}
void directional_power_gpu(directional_correlation_gpu *g,vectorField u,double *host) {
    const bool shared=3*size_t(N)*sizeof(double)<=32768;
    hit_gpu_timing_begin(HIT_TIMER_GPU_CORRELATION_REDUCE,compute_stream);
    directionalPower<<<dim3(CORR_BLOCKS,3),CORR_THREADS,shared ? 3*N*sizeof(double) : 0,compute_stream>>>(u,g->partial,NXSIZE,IGLOBAL,shared);
    cudaCheck(cudaGetLastError(),"directional power kernel");
    sumDirectional<<<(9*N+127)/128,128,0,compute_stream>>>(g->partial,g->local);
    cudaCheck(cudaGetLastError(),"directional sum kernel");
    hit_gpu_timing_finish(HIT_TIMER_GPU_CORRELATION_REDUCE,compute_stream);
    const double start=hit_timing_active() ? hit_timing_now() : 0;
    hit_gpu_timing_begin(HIT_TIMER_GPU_CORRELATION_D2H,compute_stream);
    cudaCheck(cudaMemcpyAsync(g->host_power,g->local,9*N*sizeof(double),cudaMemcpyDeviceToHost,compute_stream),"correlation power D2H");
    hit_gpu_timing_finish(HIT_TIMER_GPU_CORRELATION_D2H,compute_stream);
    // Required host visibility for MPI, not a synchronization solely for timing.
    cudaCheck(cudaStreamSynchronize(compute_stream),"correlation power ready");
    if(hit_timing_active()) hit_timing_add(HIT_TIMER_CORRELATION_WAIT,hit_timing_now()-start,9*N*sizeof(double));
    for(int i=0;i<9*N;++i) host[i]=g->host_power[i];
}
void directional_ifft_gpu(directional_correlation_gpu *g,const double *power,cufftDoubleComplex *host) {
    if(!g->plan) {fprintf(stderr,"Correlation FFT called on a non-owner\n");MPI_Abort(MPI_COMM_WORLD,1);}
    for(int i=0;i<9*N;++i) g->host_power[i]=power[i];
    hit_gpu_timing_begin(HIT_TIMER_GPU_CORRELATION_H2D,compute_stream);
    cudaCheck(cudaMemcpyAsync(g->local,g->host_power,9*N*sizeof(double),cudaMemcpyHostToDevice,compute_stream),"correlation global H2D");
    hit_gpu_timing_finish(HIT_TIMER_GPU_CORRELATION_H2D,compute_stream);
    hit_gpu_timing_begin(HIT_TIMER_GPU_CORRELATION_REDUCE,compute_stream);
    realToComplex<<<(9*N+127)/128,128,0,compute_stream>>>(g->local,g->fft);
    cudaCheck(cudaGetLastError(),"correlation complex preparation");
    hit_gpu_timing_finish(HIT_TIMER_GPU_CORRELATION_REDUCE,compute_stream);
    hit_gpu_timing_begin(HIT_TIMER_GPU_CORRELATION_IFFT,compute_stream);
    // cuFFT inverse is UNNORMALIZED: powers already contain 1/N^6, so the
    // required covariance is sum_k P(k) exp(ikr), with NO extra 1/N factor.
    corr_fft_check(cufftExecZ2Z(g->plan,g->fft,g->fft,CUFFT_INVERSE));
    hit_gpu_timing_finish(HIT_TIMER_GPU_CORRELATION_IFFT,compute_stream);
    const double start=hit_timing_active() ? hit_timing_now() : 0;
    hit_gpu_timing_begin(HIT_TIMER_GPU_CORRELATION_D2H,compute_stream);
    cudaCheck(cudaMemcpyAsync(g->host_fft,g->fft,9*N*sizeof(cufftDoubleComplex),cudaMemcpyDeviceToHost,compute_stream),"correlation FFT D2H");
    hit_gpu_timing_finish(HIT_TIMER_GPU_CORRELATION_D2H,compute_stream);
    cudaCheck(cudaStreamSynchronize(compute_stream),"correlation FFT ready");
    if(hit_timing_active()) hit_timing_add(HIT_TIMER_CORRELATION_WAIT,hit_timing_now()-start,9*N*sizeof(cufftDoubleComplex));
    for(int i=0;i<9*N;++i) host[i]=g->host_fft[i];
}
void destroy_directional_correlation_gpu(directional_correlation_gpu *g) {
    if(!g) return;
    if(g->plan) corr_fft_check(cufftDestroy(g->plan));
    if(g->fft) cudaCheck(cudaFree(g->fft),"free correlation FFT");
    if(g->host_fft) cudaCheck(cudaFreeHost(g->host_fft),"free pinned correlation FFT");
    cudaCheck(cudaFree(g->partial),"free correlation partials");
    cudaCheck(cudaFree(g->local),"free correlation power");
    cudaCheck(cudaFreeHost(g->host_power),"free pinned correlation powers");
    delete g;
}
