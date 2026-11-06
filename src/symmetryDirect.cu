#include "turH.h"
#include "symmetry.h"
#include <vector>
#include <climits>
#include <algorithm>

// Direct projection of the retained kz=0 boundary plane onto real-field
// Hermitian symmetry. Fresh fields are dealiased first, so kz=N/2 is zero.
// Snapshot partner values before any writes; no volume FFT is used.
namespace {
// Reuse one pair of packed three-component planes and peer row maps. Host
// staging is allocated only for the host-staged communication configuration.
struct Workspace {
    int ranks=0,nx=0,offset=0;
    int *send_rows=nullptr,*recv_rows=nullptr;
    float2 *send=nullptr,*recv=nullptr,*host_send=nullptr,*host_recv=nullptr;
    std::vector<size_t> send_count,recv_count,send_offset,recv_offset;
} work;
// A local CUDA failure must stop compute and dedicated I/O ranks together.
void check(cudaError_t error,const char *name) {
    if(error==cudaSuccess) return;
    fprintf(stderr,"ERROR: symmetry rank %d %s: %s\n",RANK,name,cudaGetErrorString(error));
    MPI_Abort(MPI_COMM_WORLD,1);abort();
}
// Gather ORIGINAL kz=0 values in peer-sorted x-row order, with u/v/w adjacent.
__global__ void pack_plane(vectorField u,const int *rows,float2 *out,int nx) {
    for(size_t p=size_t(blockIdx.x)*blockDim.x+threadIdx.x;p<size_t(nx)*NY;p+=size_t(gridDim.x)*blockDim.x) {
        const int row=int(p/NY),y=int(p%NY);const size_t h=(size_t(rows[row])*NY+y)*NZ;
        out[3*p]=u.x[h];out[3*p+1]=u.y[h];out[3*p+2]=u.z[h];
    }
}
// partners contains the original (-kx,-ky,0) value for each destination row.
// Write (a+conj(b))/2 independently for each mode; both ranks obtain conjugates
// without races because neither reads a partner value being overwritten.
__global__ void repair_plane(vectorField u,const int *rows,const float2 *partners,int nx,int global_x) {
    for(size_t p=size_t(blockIdx.x)*blockDim.x+threadIdx.x;p<size_t(nx)*NY;p+=size_t(gridDim.x)*blockDim.x) {
        const int row=int(p/NY),y=int(p%NY),gx=rows[row]+global_x;
        const size_t h=(size_t(rows[row])*NY+y)*NZ;
        const size_t other=3*(size_t(row)*NY+(NY-y)%NY);
        float2 *v[3]={u.x,u.y,u.z};
        for(int c=0;c<3;++c) {
            const float2 a=v[c][h],b=partners[other+c];
            // Multiplying before adding avoids intermediate overflow.
            float2 fixed=make_float2(.5f*a.x+.5f*b.x,.5f*a.y-.5f*b.y);
            if((2*gx)%NX==0 && (2*y)%NY==0) fixed.y=0;
            if(gx==0 && y==0) fixed=make_float2(0,0);
            v[c][h]=fixed;
        }
    }
}
// Build both maps from global indices. Reversing a slab can split its rows
// over several peers; a single opposite-rank assumption is not sufficient.
void prepare() {
    if(work.send && work.ranks==SIZE && work.nx==NXSIZE && work.offset==IGLOBAL) return;
    if(work.send) {fprintf(stderr,"ERROR: symmetry decomposition changed during run\n");MPI_Abort(MPI_COMM_WORLD,1);}
    work.ranks=SIZE;work.nx=NXSIZE;work.offset=IGLOBAL;
    std::vector<int> sendrows,recvrows;
    work.send_count.resize(SIZE);work.recv_count.resize(SIZE);
    work.send_offset.resize(SIZE);work.recv_offset.resize(SIZE);
    // Send rows are grouped by their partner owner. Receive rows follow each
    // sender original order, matching the packed message without a full plane
    // all-gather or an extra reordering kernel.
    for(int peer=0;peer<SIZE;++peer) {
        work.send_offset[peer]=sendrows.size();work.recv_offset[peer]=recvrows.size();
        for(int x=0;x<NXSIZE;++x) {
            const int gx=IGLOBAL+x,target=(NX-gx)%NX;
            if(target/NXSIZE==peer) sendrows.push_back(x);
        }
        for(int x=0;x<NXSIZE;++x) {
            const int gx=peer*NXSIZE+x,target=(NX-gx)%NX;
            if(target/NXSIZE==RANK) recvrows.push_back(target-IGLOBAL);
        }
        work.send_count[peer]=sendrows.size()-work.send_offset[peer];
        work.recv_count[peer]=recvrows.size()-work.recv_offset[peer];
    }
    const size_t bytes=size_t(NXSIZE)*NY*3*sizeof(float2);
    check(cudaMalloc((void**)&work.send_rows,NXSIZE*sizeof(int)),"allocate send row map");
    check(cudaMalloc((void**)&work.recv_rows,NXSIZE*sizeof(int)),"allocate receive row map");
    check(cudaMemcpy(work.send_rows,sendrows.data(),NXSIZE*sizeof(int),cudaMemcpyHostToDevice),"upload send row map");
    check(cudaMemcpy(work.recv_rows,recvrows.data(),NXSIZE*sizeof(int),cudaMemcpyHostToDevice),"upload receive row map");
    check(cudaMalloc((void**)&work.send,bytes),"allocate send plane");
    check(cudaMalloc((void**)&work.recv,bytes),"allocate receive plane");
    if(!gpu_mpi) {
        check(cudaMallocHost((void**)&work.host_send,bytes),"allocate staged send plane");
        check(cudaMallocHost((void**)&work.host_recv,bytes),"allocate staged receive plane");
    }
}
}
static void exchange_and_repair(vectorField u,bool repair);
// The write path is used only for fresh startup and periodic correction.
void directSymmetry(vectorField u) {exchange_and_repair(u,true);}
// Share the plane exchange between repair and checkpoint inspection. Wait for
// packing/staging before MPI consumes buffers; finish MPI before GPU unpacking.
static void exchange_and_repair(vectorField u,bool repair) {
    const double begin=hit_timing_active() ? hit_timing_now() : 0;prepare();
    const size_t bytes=size_t(NXSIZE)*NY*3*sizeof(float2),rowbytes=size_t(NY)*3*sizeof(float2);
    const int blocks=int(std::min<size_t>((size_t(NXSIZE)*NY+255)/256,65535));
    hit_gpu_timing_begin(HIT_TIMER_GPU_SYMMETRY,compute_stream);
    pack_plane<<<blocks,256,0,compute_stream>>>(u,work.send_rows,work.send,NXSIZE);
    check(cudaGetLastError(),"pack plane");
    hit_gpu_timing_finish(HIT_TIMER_GPU_SYMMETRY,compute_stream);
    float2 *send=work.send,*recv=work.recv;
    if(!gpu_mpi) {
        hit_gpu_timing_interval interval;
        hit_gpu_interval_begin(&interval,HIT_TIMER_SYMMETRY_D2H,compute_stream,bytes);
        check(cudaMemcpyAsync(work.host_send,work.send,bytes,cudaMemcpyDeviceToHost,compute_stream),"stage send plane");
        hit_gpu_interval_finish(&interval);
        check(cudaStreamSynchronize(compute_stream),"plane D2H ready");
        send=work.host_send;recv=work.host_recv;
    } else check(cudaStreamSynchronize(compute_stream),"GPU-direct plane ready");
    const double network=hit_timing_active() ? hit_timing_now() : 0;
    std::vector<MPI_Request> requests;
    // Byte chunks stay within MPI int counts; post all receives before sends
    // so split partner rows and self-messages cannot create a blocking cycle.
    const size_t chunk=64u*1024u*1024u;
    for(int peer=0;peer<SIZE;++peer) {
        for(size_t off=0;off<work.recv_count[peer]*rowbytes;off+=chunk) {
            const int count=int(std::min(chunk,work.recv_count[peer]*rowbytes-off));
            MPI_Request r;mpiCheck(MPI_Irecv((char*)recv+work.recv_offset[peer]*rowbytes+off,count,MPI_BYTE,peer,741,COMPUTE_COMM,&r),"symmetry plane receive");requests.push_back(r);
        }
    }
    for(int peer=0;peer<SIZE;++peer) {
        for(size_t off=0;off<work.send_count[peer]*rowbytes;off+=chunk) {
            const int count=int(std::min(chunk,work.send_count[peer]*rowbytes-off));
            MPI_Request r;mpiCheck(MPI_Isend((char*)send+work.send_offset[peer]*rowbytes+off,count,MPI_BYTE,peer,741,COMPUTE_COMM,&r),"symmetry plane send");requests.push_back(r);
        }
    }
    mpiCheck(MPI_Waitall(int(requests.size()),requests.data(),MPI_STATUSES_IGNORE),"symmetry plane exchange");
    if(hit_timing_active()) hit_timing_add(HIT_TIMER_SYMMETRY_MPI,hit_timing_now()-network,bytes);
    if(!gpu_mpi) {
        hit_gpu_timing_interval interval;
        hit_gpu_interval_begin(&interval,HIT_TIMER_SYMMETRY_H2D,compute_stream,bytes);
        check(cudaMemcpyAsync(work.recv,work.host_recv,bytes,cudaMemcpyHostToDevice,compute_stream),"stage receive plane");
        hit_gpu_interval_finish(&interval);
    }
    // Full-checkpoint validation is read-only: compare packed originals with
    // their conjugate partners instead of changing the saved continuation state.
    if(!repair) {
        check(cudaStreamSynchronize(compute_stream),"checkpoint partners ready");
        std::vector<float2> original(size_t(NXSIZE)*NY*3),partners(original.size());
        std::vector<int> sendrows(NXSIZE),recvrows(NXSIZE);
        check(cudaMemcpy(original.data(),work.send,bytes,cudaMemcpyDeviceToHost),"inspect checkpoint plane");
        check(cudaMemcpy(partners.data(),work.recv,bytes,cudaMemcpyDeviceToHost),"inspect checkpoint partners");
        check(cudaMemcpy(sendrows.data(),work.send_rows,NXSIZE*sizeof(int),cudaMemcpyDeviceToHost),"inspect send rows");
        check(cudaMemcpy(recvrows.data(),work.recv_rows,NXSIZE*sizeof(int),cudaMemcpyDeviceToHost),"inspect receive rows");
        std::vector<int> packed(NXSIZE);
        for(int i=0;i<NXSIZE;++i) packed[sendrows[i]]=i;
        double local[2]={0,0},global[2]={0,0};
        for(int row=0;row<NXSIZE;++row) for(int y=0;y<NY;++y) for(int c=0;c<3;++c) {
            const float2 a=original[3*(size_t(packed[recvrows[row]])*NY+y)+c];
            const float2 b=partners[3*(size_t(row)*NY+(NY-y)%NY)+c];
            const double dr=double(a.x)-b.x,di=double(a.y)+b.y;
            local[0]+=dr*dr+di*di;local[1]+=double(a.x)*a.x+double(a.y)*a.y;
        }
        mpiCheck(MPI_Allreduce(local,global,2,MPI_DOUBLE,MPI_SUM,COMPUTE_COMM),"checkpoint Hermitian validation");
        // Global relative L2 defect, with an absolute norm for a zero plane.
        // This is a numerical restart guard, not a statistical flow criterion.
        const double relative=global[1]>0 ? sqrt(global[0]/global[1]) : sqrt(global[0]);
        if(RANK==0) printf("# Checkpoint kz=0 relative Hermitian defect=%.17g (limit 2e-5)\n",relative);
        if(!std::isfinite(relative) || relative>2e-5) {
            fprintf(stderr,"ERROR: checkpoint violates Hermitian symmetry; no silent repair during exact continuation\n");
            MPI_Abort(MPI_COMM_WORLD,1);abort();
        }
        return;
    }
    hit_gpu_timing_begin(HIT_TIMER_GPU_SYMMETRY,compute_stream);
    repair_plane<<<blocks,256,0,compute_stream>>>(u,work.recv_rows,work.recv,NXSIZE,IGLOBAL);
    check(cudaGetLastError(),"repair conjugate pairs");
    hit_gpu_timing_finish(HIT_TIMER_GPU_SYMMETRY,compute_stream);
    if(hit_timing_active()) hit_timing_add(HIT_TIMER_SYMMETRY_TOTAL,hit_timing_now()-begin,0);
}
// Release the reusable maps/planes after all compute-stream accesses finish.
void releaseDirectSymmetry() {
    if(!work.send) return;
    check(cudaStreamSynchronize(compute_stream),"finish repair");
    check(cudaFree(work.send_rows),"release send map");check(cudaFree(work.recv_rows),"release receive map");
    check(cudaFree(work.send),"release send plane");check(cudaFree(work.recv),"release receive plane");
    if(work.host_send) check(cudaFreeHost(work.host_send),"release staged send");
    if(work.host_recv) check(cudaFreeHost(work.host_recv),"release staged receive");
    work=Workspace();
}

// Reconstruction of reduced input, when applicable, precedes this inspection.
void validateCheckpointSymmetry(vectorField u) {exchange_and_repair(u,false);}

namespace { bool direct_enabled=false; }
// Validate the runtime selector and record the resolved method in the run log.
void configureSymmetry(config_t *config) {
    const char *method="legacy";
    config_setting_t *setting=config_lookup(config,"application.symmetry");
    if(setting && (config_setting_type(setting)!=CONFIG_TYPE_STRING ||
                  !(method=config_setting_get_string(setting)))) {
        fprintf(stderr,"ERROR: application.symmetry must be 'legacy' or 'direct'\n");
        MPI_Abort(MPI_COMM_WORLD,1);abort();
    }
    if(strcmp(method,"legacy") && strcmp(method,"direct")) {
        fprintf(stderr,"ERROR: application.symmetry must be 'legacy' or 'direct'\n");
        MPI_Abort(MPI_COMM_WORLD,1);abort();
    }
    direct_enabled=!strcmp(method,"direct");
    if(RANK==0) printf("# Hermitian symmetry method=%s\n",method);
}
bool directSymmetryEnabled() {return direct_enabled;}
