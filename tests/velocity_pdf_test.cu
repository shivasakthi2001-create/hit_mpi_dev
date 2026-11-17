// Exact CPU/GPU count comparison: every edge and adjacent float, outliers,
// real nonfinites, poisoned FFT padding, MPI y slabs, repeated buffer reuse.
#include <mpi.h>
#include "turH_cuda.h"
#include "velocityPdf.h"
#include "velocityPdfBins.h"
#include <vector>
#include <array>
#include <algorithm>
#include <limits>
int RANK,SIZE,IGLOBAL,NXSIZE,NYSIZE;
cudaStream_t compute_stream,d2h_stream;
void cudaCheck(cudaError_t e,const char *where) {
    if(e!=cudaSuccess) {fprintf(stderr,"%s: %s\n",where,cudaGetErrorString(e));MPI_Abort(MPI_COMM_WORLD,1);}
}
int main(int argc,char **argv) {
    MPI_Init(&argc,&argv);MPI_Comm_rank(MPI_COMM_WORLD,&RANK);MPI_Comm_size(MPI_COMM_WORLD,&SIZE);
    if(N%SIZE) MPI_Abort(MPI_COMM_WORLD,2);
    NXSIZE=NYSIZE=N/SIZE;IGLOBAL=RANK*NXSIZE;
    int devices;cudaCheck(cudaGetDeviceCount(&devices),"devices");cudaCheck(cudaSetDevice(RANK%devices),"device");
    cudaCheck(cudaStreamCreate(&compute_stream),"compute stream");cudaCheck(cudaStreamCreate(&d2h_stream),"D2H stream");
    std::vector<double> edges;for(int b=0;b<=HIT_PDF_BINS;++b) edges.push_back(velocity_pdf_edge(b));
    std::vector<float> pattern={-13.f,13.f,std::numeric_limits<float>::quiet_NaN(),INFINITY,-INFINITY};
    for(double e:edges) {
        float v=float(e);pattern.push_back(v);pattern.push_back(nextafterf(v,-INFINITY));pattern.push_back(nextafterf(v,INFINITY));
    }
    const double n3=double(N)*N*N;
    // Reference uses a binary search, not the production arithmetic bin mapper.
    std::vector<float> raw;std::vector<int> reference;
    for(float v:pattern) {
        const float scaled=float(v*n3);raw.push_back(scaled);const double normalized=double(scaled)/n3;
        int b=!isfinite(normalized) ? 258 : normalized<edges.front() ? 256 : normalized>edges.back() ? 257 :
            normalized==edges.back() ? 255 : int(std::upper_bound(edges.begin(),edges.end(),normalized)-edges.begin()-1);
        reference.push_back(b);
    }
    const size_t physical=size_t(NYSIZE)*NX*N,padded=size_t(NYSIZE)*NX*(2*NZ);
    std::vector<float> host(padded,std::numeric_limits<float>::quiet_NaN());float2 *d[3];
    std::array<unsigned long long,HIT_PDF_COUNTS> expected={},global_expected={},global={};
    for(int c=0;c<3;++c) {
        for(size_t q=0;q<physical;++q) {
            size_t p=(q+size_t(RANK)*physical+17*c)%raw.size();host[(q/N)*(2*NZ)+q%N]=raw[p];
            ++expected[c*HIT_PDF_STRIDE+reference[p]];
        }
        cudaCheck(cudaMalloc((void**)&d[c],padded*sizeof(float)),"physical input");
        cudaCheck(cudaMemcpy(d[c],host.data(),padded*sizeof(float),cudaMemcpyHostToDevice),"input copy");
    }
    MPI_Reduce(expected.data(),global_expected.data(),HIT_PDF_COUNTS,MPI_UNSIGNED_LONG_LONG,MPI_SUM,0,MPI_COMM_WORLD);
    velocity_pdf_gpu *g=create_velocity_pdf_gpu();vectorField u={d[0],d[1],d[2]};
    for(int repeat=0;repeat<2;++repeat) {
        enqueue_velocity_pdf_gpu(g,u);auto local=wait_velocity_pdf_gpu(g);
        MPI_Reduce(local,global.data(),HIT_PDF_COUNTS,MPI_UNSIGNED_LONG_LONG,MPI_SUM,0,MPI_COMM_WORLD);
        if(RANK==0) for(int b=0;b<HIT_PDF_COUNTS;++b) if(global[b]!=global_expected[b]) {
            fprintf(stderr,"PDF mismatch counter%d: %llu != %llu\n",b,global[b],global_expected[b]);MPI_Abort(MPI_COMM_WORLD,3);
        }
    }
    // Check pure constants and buffer reset, with different component bins.
    for(int c=0;c<3;++c) {
        std::fill(host.begin(),host.end(),std::numeric_limits<float>::quiet_NaN());
        for(size_t q=0;q<physical;++q) host[(q/N)*(2*NZ)+q%N]=float((c-1)*4*n3);
        cudaCheck(cudaMemcpy(d[c],host.data(),padded*sizeof(float),cudaMemcpyHostToDevice),"constant copy");
    }
    enqueue_velocity_pdf_gpu(g,u);auto local=wait_velocity_pdf_gpu(g);
    MPI_Reduce(local,global.data(),HIT_PDF_COUNTS,MPI_UNSIGNED_LONG_LONG,MPI_SUM,0,MPI_COMM_WORLD);
    if(RANK==0) for(int c=0;c<3;++c) for(int b=0;b<HIT_PDF_STRIDE;++b) {
        const int expected_bin=c==0 ? 48 : c==1 ? 128 : 208;
        if(global[c*HIT_PDF_STRIDE+b]!=(b==expected_bin ? static_cast<unsigned long long>(N)*N*N : 0ULL)) MPI_Abort(MPI_COMM_WORLD,4);
    }
    destroy_velocity_pdf_gpu(g);for(auto p:d) cudaCheck(cudaFree(p),"input free");
    cudaCheck(cudaStreamDestroy(d2h_stream),"D2H stream free");cudaCheck(cudaStreamDestroy(compute_stream),"compute stream free");
    if(RANK==0) printf("PDF_ANALYTIC_PASSED N=%d ranks=%d all_edges_padding_nonfinite_constants_reuse\n",N,SIZE);
    MPI_Finalize();return 0;
}
