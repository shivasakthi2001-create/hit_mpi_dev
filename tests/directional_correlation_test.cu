// Analytic MPI/CUDA regression, including oblique modes, slab boundaries,
// a nonzero mean, both RFFT boundary planes, Nyquist and a constant field.
#include <mpi.h>
#include "turH_cuda.h"
#include "directionalCorrelation.h"
#include <vector>
#include <algorithm>
#include <cstring>

int RANK,SIZE,IGLOBAL,NXSIZE,NYSIZE;
cudaStream_t compute_stream;
void cudaCheck(cudaError_t e,const char *where) {
    if(e!=cudaSuccess) {fprintf(stderr,"%s: %s\n",where,cudaGetErrorString(e));MPI_Abort(MPI_COMM_WORLD,1);}
}
struct Mode {int c,x,y,z;double re,im;};
static void near(double a,double b) {
    if(!isfinite(a) || fabs(a-b)>2e-12*fmax(1.0,fabs(b))) {
        fprintf(stderr,"rank %d: %.17g != %.17g\n",RANK,a,b);MPI_Abort(MPI_COMM_WORLD,2);
    }
}
int main(int argc,char **argv) {
    MPI_Init(&argc,&argv);MPI_Comm_rank(MPI_COMM_WORLD,&RANK);MPI_Comm_size(MPI_COMM_WORLD,&SIZE);
    if(N%SIZE) MPI_Abort(MPI_COMM_WORLD,3);
    NXSIZE=NYSIZE=N/SIZE;IGLOBAL=RANK*NXSIZE;
    int devices;cudaCheck(cudaGetDeviceCount(&devices),"devices");
    cudaCheck(cudaSetDevice(RANK%devices),"device");
    cudaCheck(cudaStreamCreate(&compute_stream),"stream");
    const size_t count=size_t(NXSIZE)*NY*NZ;
    const double n3=double(N)*N*N;
    std::vector<Mode> modes={
        {0,1,2,3,1,0},{0,-1,-2,-3,1,0},
        {1,3,-2,1,0,-.5},{1,-3,2,-1,0,.5},
        {1,2,1,0,.25,0},{1,-2,-1,0,.25,0},
        {2,0,2,0,1.5,0},{2,0,-2,0,1.5,0},
        {0,-N/2,0,0,.25,0},{2,0,0,N/2,.125,0}};
    std::vector<float2> h[3];float2 *d[3];
    for(int c=0;c<3;++c) {h[c].resize(count,make_float2(0,0));cudaCheck(cudaMalloc((void**)&d[c],count*sizeof(float2)),"field");}
    std::vector<double> expected(9*N,0),local(9*N),global(9*N);
    for(const Mode &m:modes) {
        const int x=(m.x+N)%N,y=(m.y+N)%N;
        if(m.z>=0 && x>=IGLOBAL && x<IGLOBAL+NXSIZE)
            h[m.c][(size_t(x-IGLOBAL)*NY+y)*NZ+m.z]=make_float2(m.re*n3,m.im*n3);
        const int k[3]={x,y,(m.z+N)%N};
        for(int a=0;a<3;++a) expected[(a*3+m.c)*N+k[a]]+=m.re*m.re+m.im*m.im;
    }
    if(IGLOBAL==0) for(int c=0;c<3;++c) h[c][0].x=float((c+1)*n3); // Must not enter correlations.
    vectorField u={d[0],d[1],d[2]};
    for(int c=0;c<3;++c) cudaCheck(cudaMemcpy(d[c],h[c].data(),count*sizeof(float2),cudaMemcpyHostToDevice),"input");
    directional_correlation_gpu *g=create_directional_correlation_gpu(RANK==0);
    for(int repeat=0;repeat<2;++repeat) {
        directional_power_gpu(g,u,local.data());
        MPI_Reduce(local.data(),global.data(),9*N,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
        if(RANK==0) {
            std::vector<cufftDoubleComplex> result(9*N);
            directional_ifft_gpu(g,global.data(),result.data());
            for(int q=0;q<9*N;++q) near(global[q],expected[q]);
            for(int a=0;a<3;++a) for(int c=0;c<3;++c) for(int lag=0;lag<N;++lag) {
                double value=0;
                for(const Mode &m:modes) if(m.c==c) {
                    const int k[3]={m.x,m.y,m.z};
                    value+=(m.re*m.re+m.im*m.im)*cos(2*acos(-1.0)*k[a]*lag/N);
                }
                near(result[(a*3+c)*N+lag].x,value);
                near(result[(a*3+c)*N+lag].y,0);
            }
        }
    }
    // Diagnostic must leave all original spectral coefficients byte-identical.
    for(int c=0;c<3;++c) {
        std::vector<float2> after(count);
        cudaCheck(cudaMemcpy(after.data(),d[c],count*sizeof(float2),cudaMemcpyDeviceToHost),"verify input");
        if(memcmp(after.data(),h[c].data(),count*sizeof(float2))) MPI_Abort(MPI_COMM_WORLD,4);
        cudaCheck(cudaMemsetAsync(d[c],0,count*sizeof(float2),compute_stream),"constant fixture");
    }
    directional_power_gpu(g,u,local.data());
    MPI_Reduce(local.data(),global.data(),9*N,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
    if(RANK==0) {
        std::vector<cufftDoubleComplex> result(9*N);directional_ifft_gpu(g,global.data(),result.data());
        for(int q=0;q<9*N;++q) {near(global[q],0);near(result[q].x,0);near(result[q].y,0);}
    }
    destroy_directional_correlation_gpu(g);
    for(int c=0;c<3;++c) cudaCheck(cudaFree(d[c]),"free field");
    cudaCheck(cudaStreamDestroy(compute_stream),"destroy stream");
    if(RANK==0) printf("DIRECTIONAL_CORRELATION_PASSED N=%d ranks=%d\n",N,SIZE);
    MPI_Finalize();return 0;
}
