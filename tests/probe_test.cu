// CUDA/MPI probe regression: physical y slabs, phase correction, padding, convergence.
#include <mpi.h>
#include "turH_cuda.h"
#include <array>
#include <vector>
#include <limits>

int RANK,SIZE,IGLOBAL,NXSIZE,NYSIZE;
cudaError_t RET;
cudaStream_t compute_stream;
void cudaCheck(cudaError_t result,const char *where) {
    if(result!=cudaSuccess) { fprintf(stderr,"%s: %s\n",where,cudaGetErrorString(result)); MPI_Abort(MPI_COMM_WORLD,1); }
}
static std::array<double,3> field(double x,double y,double z) {
    return {{1.25+sin(x)+.3*cos(2*y-z),-.75+.5*cos(2*x+z)+.2*sin(y),.125+cos(z)+.4*sin(x-2*y)}};
}
int main(int argc,char **argv) {
    MPI_Init(&argc,&argv); MPI_Comm_rank(MPI_COMM_WORLD,&RANK); MPI_Comm_size(MPI_COMM_WORLD,&SIZE);
    if(N%SIZE || N<16) MPI_Abort(MPI_COMM_WORLD,1);
    NXSIZE=NYSIZE=N/SIZE; IGLOBAL=NXSIZE*RANK;
    cudaCheck(cudaStreamCreate(&compute_stream),"create stream");
    const double box=2*acos(-1.0),n3=(double)N*N*N;
    const size_t count=(size_t)NYSIZE*NX*NZ;
    std::vector<float2> host[3]; float2 *device[3];
    for(int c=0;c<3;++c) {host[c].resize(count); cudaCheck(cudaMalloc((void **)&device[c],count*sizeof(float2)),"allocate field");}
    vectorField u={device[0],device[1],device[2]};
    std::array<probe_position,HIT_PROBE_COUNT> points;
    for(int p=0;p<HIT_PROBE_COUNT;++p)
        points[p]={box*fmod(.137+p*.61803398875,1.),box*fmod(.291+p*.41421356237,1.),box*fmod(.467+p*.73205080757,1.)};
    points[0]={0,0,0}; points[1]={box-1.e-9,box-1.e-9,box-1.e-9};
    for(int rank=0;rank<SIZE && rank+2<HIT_PROBE_COUNT;++rank) points[rank+2]={.01,rank*box/SIZE+.0001,box-.01};
    probe_position *positions;
    double *partial;
    cudaCheck(cudaMalloc((void **)&positions,sizeof(points)),"allocate positions");
    cudaCheck(cudaMalloc((void **)&partial,HIT_PROBE_COUNT*3*sizeof(double)),"allocate samples");
    cudaCheck(cudaMemcpy(positions,points.data(),sizeof(points),cudaMemcpyHostToDevice),"copy positions");
    const float shifts[4][3]={{0,0,0},{.13f,-.21f,.17f},{-.37f,.29f,-.46f},{6.1f,-6.2f,6.0f}};
    for(const auto &shift : shifts) {
        for(int c=0;c<3;++c) {
            float *values=(float *)host[c].data();
            for(size_t h=0;h<2*count;++h) values[h]=std::numeric_limits<float>::quiet_NaN();
        }
        for(int y=0;y<NYSIZE;++y) for(int x=0;x<NX;++x) for(int z=0;z<N;++z) {
            auto value=field(x*box/N+shift[0],(y+RANK*NYSIZE)*box/N+shift[1],z*box/N+shift[2]);
            size_t h=((size_t)y*NX+x)*(2*NZ)+z;
            for(int c=0;c<3;++c) ((float *)host[c].data())[h]=value[c]*n3;
        }
        for(int c=0;c<3;++c) cudaCheck(cudaMemcpy(device[c],host[c].data(),count*sizeof(float2),cudaMemcpyHostToDevice),"copy physical field");
        double errors[3]; int oi=0;
        for(int order : {4,6,8}) {
            std::array<double,3*HIT_PROBE_COUNT> local,global;
            sample_probes_kernel(u,positions,HIT_PROBE_COUNT,shift,order,partial);
            cudaCheck(cudaStreamSynchronize(compute_stream),"sample completion");
            cudaCheck(cudaMemcpy(local.data(),partial,sizeof(local),cudaMemcpyDeviceToHost),"copy samples");
            MPI_Allreduce(local.data(),global.data(),3*HIT_PROBE_COUNT,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
            double error=0;
            for(int p=0;p<HIT_PROBE_COUNT;++p) {
                auto expected=field(points[p].x,points[p].y,points[p].z);
                for(int c=0;c<3;++c) {
                    if(!isfinite(global[3*p+c])) MPI_Abort(MPI_COMM_WORLD,2);
                    error=fmax(error,fabs(global[3*p+c]-expected[c]));
                }
            }
            errors[oi++]=error;
        }
        if(errors[2]>2.e-4 || errors[2]>=errors[0]/10) {
            fprintf(stderr,"rank %d probe errors orders 4/6/8: %g %g %g\n",RANK,errors[0],errors[1],errors[2]); MPI_Abort(MPI_COMM_WORLD,3);
        }
        if(RANK==0) printf("Probe interpolation errors (4/6/8): %.3g %.3g %.3g\n",errors[0],errors[1],errors[2]);
    }
    for(int c=0;c<3;++c) cudaCheck(cudaFree(device[c]),"free field");
    cudaCheck(cudaFree(positions),"free positions"); cudaCheck(cudaFree(partial),"free samples"); cudaCheck(cudaStreamDestroy(compute_stream),"destroy stream");
    if(RANK==0) printf("Fixed Eulerian probe tests passed (%d ranks).\n",SIZE);
    MPI_Finalize();
}
