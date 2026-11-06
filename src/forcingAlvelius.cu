#include "forcingAlvelius.h"

#include <cfloat>
#include <string>

namespace hit_alvelius {
struct Generator {
    int n;
    std::size_t count;
    Parameters parameters;
    Mode *modes;
    Force *values;
    unsigned int *status;
};

static void checked(cudaError_t result,const char *operation) {
    if(result!=cudaSuccess)
        throw std::runtime_error(std::string("Alvelius: ")+operation+": "+cudaGetErrorString(result));
}

Generator *create(int n,int x_begin,int x_count,const Parameters &parameters) {
    const Plan plan=make_plan(n,x_begin,x_count,parameters);
    Generator *g=new Generator{n,plan.modes.size(),parameters,nullptr,nullptr,nullptr};
    try {
        if(g->count>std::numeric_limits<std::size_t>::max()/sizeof(Mode) ||
           g->count>std::numeric_limits<std::size_t>::max()/sizeof(Force))
            throw std::invalid_argument("Alvelius: mode buffer size overflow");
        checked(cudaMalloc(reinterpret_cast<void**>(&g->status),sizeof(unsigned int)),"allocate status");
        checked(cudaMemset(g->status,0,sizeof(unsigned int)),"initialize status");
        if(g->count) {
            checked(cudaMalloc(reinterpret_cast<void**>(&g->modes),g->count*sizeof(Mode)),"allocate modes");
            checked(cudaMalloc(reinterpret_cast<void**>(&g->values),g->count*sizeof(Force)),"allocate values");
            checked(cudaMemcpy(g->modes,plan.modes.data(),g->count*sizeof(Mode),cudaMemcpyHostToDevice),"upload modes");
        }
    } catch(...) {destroy(&g);throw;}
    return g;
}

static __global__ void generate_kernel(const Mode *modes,Force *values,std::size_t count,
        const float2 *ux,const float2 *uy,const float2 *uz,double scale,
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
            if(largest<FLT_MIN) error|=UNREPRESENTABLE_FORCE;
        }
        if(error) {
            atomicOr(status,error);
            for(int c=0;c<3;++c) out.component[c]=make_float2(NAN,NAN);
        }
        values[p]=out;
    }
}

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
                                         scale,g->parameters.seed,step,g->status);
    return cudaGetLastError();
}

cudaError_t copy_status_async(const Generator *g,unsigned int *host_status,cudaStream_t stream) {
    if(!g || !host_status) return cudaErrorInvalidValue;
    return cudaMemcpyAsync(host_status,g->status,sizeof(unsigned int),cudaMemcpyDeviceToHost,stream);
}
std::size_t local_count(const Generator *g) {return g ? g->count : 0;}
const Mode *device_modes(const Generator *g) {return g ? g->modes : nullptr;}
const Force *device_values(const Generator *g) {return g ? g->values : nullptr;}
cudaError_t destroy(Generator **handle) {
    if(!handle) return cudaErrorInvalidValue;
    Generator *g=*handle;if(!g) return cudaSuccess;
    cudaError_t first=cudaSuccess;
    void *pointers[3]={g->values,g->modes,g->status};
    for(int i=0;i<3;++i) if(pointers[i]) {
        const cudaError_t error=cudaFree(pointers[i]);
        if(first==cudaSuccess && error!=cudaSuccess) first=error;
    }
    delete g;*handle=nullptr;return first;
}
} // namespace hit_alvelius
