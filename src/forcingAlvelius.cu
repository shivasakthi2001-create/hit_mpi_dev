#include "forcingAlvelius.h"
#include "timing.h"

#include <cfloat>
#include <string>

namespace hit_alvelius {
// Device buffers persist across accepted steps. values contains only forced
// modes, and power holds 256 partial sums plus one final sampled scalar.
struct Generator {
    int n;
    std::size_t count;
    Parameters parameters;
    Mode *modes;
    Force *values;
    unsigned int *status;
    double *power;
    double tail_limit;
};

// Creation reports exceptions so the runtime controller can abort all ranks.
static void checked(cudaError_t result,const char *operation) {
    if(result!=cudaSuccess)
        throw std::runtime_error(std::string("Alvelius: ")+operation+": "+cudaGetErrorString(result));
}

// Prepare geometry/weights once on the host and upload the local compact list.
// Partial allocation failures release already-created buffers before rethrowing.
Generator *create(int n,int x_begin,int x_count,const Parameters &parameters) {
    const Plan plan=make_plan(n,x_begin,x_count,parameters);
    const double half=std::ceil(parameters.k_max),width=2*half-1;
    // Upper bound on the global stored candidate count, independent of partition.
    // Bound the sum of lost RFFT-weighted fractions across every candidate,
    // including MPI partners; this limit does not depend on the partition.
    const double tail_limit=1e-10/(width*width*half);
    Generator *g=new Generator{n,plan.modes.size(),parameters,nullptr,nullptr,nullptr,nullptr,tail_limit};
    try {
        if(g->count>std::numeric_limits<std::size_t>::max()/sizeof(Mode) ||
           g->count>std::numeric_limits<std::size_t>::max()/sizeof(Force))
            throw std::invalid_argument("Alvelius: mode buffer size overflow");
        checked(cudaMalloc(reinterpret_cast<void**>(&g->status),sizeof(unsigned int)),"allocate status");
        checked(cudaMemset(g->status,0,sizeof(unsigned int)),"initialize status");
        checked(cudaMalloc(reinterpret_cast<void**>(&g->power),257*sizeof(double)),"allocate compact power reduction");
        if(g->count) {
            checked(cudaMalloc(reinterpret_cast<void**>(&g->modes),g->count*sizeof(Mode)),"allocate modes");
            checked(cudaMalloc(reinterpret_cast<void**>(&g->values),g->count*sizeof(Force)),"allocate values");
            checked(cudaMemcpy(g->modes,plan.modes.data(),g->count*sizeof(Mode),cudaMemcpyHostToDevice),"upload modes");
        }
    } catch(...) {destroy(&g);throw;}
    return g;
}

// One independent sample per compact mode; no full-grid scan or mutable RNG.
// Numerical failures set shared status and poison the sample instead of silently
// replacing a meaningful prescribed force with zero.
static __global__ void generate_kernel(const Mode *modes,Force *values,std::size_t count,
        const float2 *ux,const float2 *uy,const float2 *uz,double scale,double tail_limit,
        std::uint64_t seed,std::uint64_t step,unsigned int *status) {
    for(std::size_t p=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
        p<count;p+=std::size_t(gridDim.x)*blockDim.x) {
        const Mode m=modes[p];
        Force out={};
        if(scale==0.0 || m.fraction==0.0) {values[p]=out;continue;}
        const float2 v[3]={ux[m.index],uy[m.index],uz[m.index]};
        Complex u[3],f[3];unsigned int error=OK;
        for(int c=0;c<3;++c) {
            u[c]={double(v[c].x),double(v[c].y)};
            if(!isfinite(v[c].x) || !isfinite(v[c].y)) error|=NONFINITE_VELOCITY;
        }
        if(!error) {
            sample(m,u,scale,seed,step,f);
            double largest=0.0;
            for(int c=0;c<3;++c) {
                if(!isfinite(f[c].re) || !isfinite(f[c].im) ||
                   fabs(f[c].re)>FLT_MAX || fabs(f[c].im)>FLT_MAX)
                    error|=UNREPRESENTABLE_FORCE;
                largest=fmax(largest,fmax(fabs(f[c].re),fabs(f[c].im)));
                out.component[c]=make_float2(float(f[c].re),float(f[c].im));
            }
            // Reject an all-subnormal/underflowed nonzero force instead of
            // silently losing its prescribed power in float storage.
            // Permit only tails whose combined worst-case lost normalization is <=1e-10.
            // All modes meeting this bound together still lose at most 1e-10.
            const double fraction=m.fraction*(m.k[2]==0 ? 1.0 : 2.0);
            if(largest<FLT_MIN && fraction>tail_limit)
                error|=UNREPRESENTABLE_FORCE;
        }
        if(error) {
            atomicOr(status,error);
            for(int c=0;c<3;++c) out.component[c]=make_float2(NAN,NAN);
        }
        values[p]=out;
    }
}

// Called once per full step. The amplitude uses actual dt, while the random key
// uses the absolute step; stages reuse values without resetting this status.
cudaError_t generate(Generator *g,const float2 *ux,const float2 *uy,const float2 *uz,
                     std::uint64_t step,double dt,cudaStream_t stream) {
    if(!g || !std::isfinite(dt) || dt<=0.0 || (g->count && (!ux || !uy || !uz)))
        return cudaErrorInvalidValue;
    const double n3=double(g->n)*g->n*g->n;
    // Order the arithmetic to avoid overflowing 2*power when power/dt is valid.
    const double scale=n3*(std::sqrt(g->parameters.power)/std::sqrt(dt))*std::sqrt(2.0);
    if(!std::isfinite(scale)) return cudaErrorInvalidValue;
    cudaError_t result=cudaMemsetAsync(g->status,0,sizeof(unsigned int),stream);
    if(result!=cudaSuccess || !g->count) return result;
    const std::size_t needed=g->count/128+(g->count%128!=0);
    const unsigned int blocks=unsigned(needed<65535 ? needed : 65535);
    generate_kernel<<<blocks,128,0,stream>>>(g->modes,g->values,g->count,ux,uy,uz,
                                         scale,g->tail_limit,g->parameters.seed,step,g->status);
    return cudaGetLastError();
}

// Delivery is asynchronous: the caller must wait on the same stream/event
// before dereferencing the pinned host flag.
cudaError_t copy_status_async(const Generator *g,unsigned int *host_status,cudaStream_t stream) {
    if(!g || !host_status) return cudaErrorInvalidValue;
    return cudaMemcpyAsync(host_status,g->status,sizeof(unsigned int),cudaMemcpyDeviceToHost,stream);
}
// Borrowed views remain owned by Generator and valid until destroy/recreation.
unsigned int *device_status(Generator *g) {return g ? g->status : nullptr;}
std::size_t local_count(const Generator *g) {return g ? g->count : 0;}
const Mode *device_modes(const Generator *g) {return g ? g->modes : nullptr;}
const Force *device_values(const Generator *g) {return g ? g->values : nullptr;}

// Scatter into an existing unshifted RHS. Each stored mode has one descriptor,
// so no atomic additions are needed. The guard skips invalid generated force.
static __global__ void add_rhs_kernel(const Mode *modes,const Force *force,
        std::size_t count,float2 *rx,float2 *ry,float2 *rz,const unsigned int *status) {
    if(*status) return; // Host aborts before the timestep is accepted.
    float2 *r[3]={rx,ry,rz};
    for(std::size_t p=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
        p<count;p+=std::size_t(gridDim.x)*blockDim.x)
        for(int c=0;c<3;++c) {
            const std::size_t h=modes[p].index;
            r[c][h].x+=force[p].component[c].x;
            r[c][h].y+=force[p].component[c].y;
        }
}
// The caller supplies RK coefficients through its normal current/history
// updates; this operation adds f, not dt*f, and never redraws the sample.
cudaError_t add_rhs(Generator *g,float2 *rx,float2 *ry,float2 *rz,cudaStream_t stream) {
    if(!g) return cudaErrorInvalidValue;
    if(!g->count) return cudaSuccess;
    const unsigned int blocks=unsigned((g->count+127)/128<65535 ? (g->count+127)/128 : 65535);
    add_rhs_kernel<<<blocks,128,0,stream>>>(g->modes,g->values,g->count,rx,ry,rz,g->status);
    return cudaGetLastError();
}
// Sample isolated-increment production: <u_n.f_n> + dt/2*<|f_n|^2>.
// Use actual float coefficients and RFFT multiplicities, then divide by N^6
// because both u and f use the solver unnormalised Fourier convention.
static __global__ void power_kernel(const Mode *modes,const Force *force,std::size_t count,
        const float2 *ux,const float2 *uy,const float2 *uz,double dt,double invn6,double *out) {
    __shared__ double sum[128];
    const float2 *u[3]={ux,uy,uz}; double value=0;
    for(std::size_t p=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
        p<count;p+=std::size_t(gridDim.x)*blockDim.x) {
        double work=0,norm=0;
        for(int c=0;c<3;++c) {
            const float2 v=u[c][modes[p].index],f=force[p].component[c];
            work+=double(v.x)*f.x+double(v.y)*f.y;
            norm+=double(f.x)*f.x+double(f.y)*f.y;
        }
        value+=(modes[p].k[2]==0 ? 1.0 : 2.0)*(work+0.5*dt*norm)*invn6;
    }
    sum[threadIdx.x]=value;__syncthreads();
    for(int d=64;d;d/=2) {if(threadIdx.x<d) sum[threadIdx.x]+=sum[threadIdx.x+d];__syncthreads();}
    if(threadIdx.x==0) out[blockIdx.x]=sum[0];
}
// Compact second reduction; only one thread writes the final power slot.
static __global__ void power_finish(double *out,int count) {
    double sum=0;for(int i=0;i<count;++i) sum+=out[i];out[256]=sum;
}
// Budget-cadence work only: reduce locally on the GPU and queue one scalar D2H
// copy. The runtime controller supplies the later host wait and global MPI sum.
cudaError_t sample_power(Generator *g,const float2 *ux,const float2 *uy,const float2 *uz,
                         double dt,double *host_power,cudaStream_t stream) {
    if(!g || !host_power) return cudaErrorInvalidValue;
    const int blocks=int((g->count+127)/128<256 ? (g->count+127)/128 : 256);
    const double n3=double(g->n)*g->n*g->n;
    hit_gpu_timing_begin(HIT_TIMER_GPU_FORCE_PRODUCTION,stream);
    if(blocks) power_kernel<<<blocks,128,0,stream>>>(g->modes,g->values,g->count,ux,uy,uz,dt,1/(n3*n3),g->power);
    power_finish<<<1,1,0,stream>>>(g->power,blocks);
    cudaError_t error=cudaGetLastError();
    if(error!=cudaSuccess) return error;
    hit_gpu_timing_finish(HIT_TIMER_GPU_FORCE_PRODUCTION,stream);
    hit_gpu_timing_interval interval;
    hit_gpu_interval_begin(&interval,HIT_TIMER_FORCE_STATUS_D2H,stream,sizeof(double));
    error=cudaMemcpyAsync(host_power,g->power+256,sizeof(double),cudaMemcpyDeviceToHost,stream);
    hit_gpu_interval_finish(&interval);
    return error;
}
// The owner finishes stream uses first. Null cleanup is harmless, the handle
// is cleared, and the first release error is retained for the caller.
cudaError_t destroy(Generator **handle) {
    if(!handle) return cudaErrorInvalidValue;
    Generator *g=*handle;if(!g) return cudaSuccess;
    cudaError_t first=cudaSuccess;
    void *pointers[4]={g->values,g->modes,g->status,g->power};
    for(int i=0;i<4;++i) if(pointers[i]) {
        const cudaError_t error=cudaFree(pointers[i]);
        if(first==cudaSuccess && error!=cudaSuccess) first=error;
    }
    delete g;*handle=nullptr;return first;
}
} // namespace hit_alvelius
