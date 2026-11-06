// Independent generator test: no solver integration or existing buffers used.
#include "forcingAlvelius.h"
#include <mpi.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
using namespace hit_alvelius;
static int rank_id;
static void require(bool ok,const char *message) {
    if(!ok){fprintf(stderr,"rank %d: %s\n",rank_id,message);MPI_Abort(MPI_COMM_WORLD,2);}
}
static void check(cudaError_t result) {require(result==cudaSuccess,cudaGetErrorString(result));}
// Use the same canonical-mode fixture on every decomposition. The generator
// receives float coefficients, so expected constraint tolerances include rounding.
static void input(const Mode &m,double n3,Complex u[3]) {
    const double a=double(m.canonical_id%17+1)/32,b=double(m.canonical_id%11+1)/16;
    for(int c=0;c<3;++c) {
        u[c]={n3*(a*m.e1[c]+b*m.e2[c]),n3*(.25*m.e1[c]-.375*m.e2[c])};
        if(m.conjugate)u[c].im=-u[c].im;
    }
}
// Run a published Philox vector on-device as well as the portable CPU KATs.
static __global__ void rng_known_answer(RandomWords *result) {
    const RandomWords zero={{0,0,0,0}};result[0]=philox(zero,0);
}
int main(int argc,char **argv) try {
    MPI_Init(&argc,&argv);int ranks;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank_id);MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    require(argc==3,"usage: forcing_alvelius_cuda_test N output-prefix");
    const int n=std::stoi(argv[1]),nz=n/2+1,nx=n/ranks,start=rank_id*nx;
    require(n%ranks==0,"grid must divide rank count");
    int devices=0;check(cudaGetDeviceCount(&devices));require(devices>0,"CUDA device unavailable");
    // Sharing a GPU between ranks is permitted for partition correctness tests;
    // these runs are not measurements of multi-GPU simulation performance.
    check(cudaSetDevice(rank_id%devices));cudaStream_t stream;check(cudaStreamCreate(&stream));
    const Parameters parameters={1,3,2,.5,1,1729};const Plan plan=make_plan(n,start,nx,parameters);
    const std::size_t count=std::size_t(nx)*n*nz;const double n3=double(n)*n*n;
    std::vector<float2> host[3];float2 *u[3]={};
    for(int c=0;c<3;++c) {
        host[c].resize(count,make_float2(0,0));
        check(cudaMalloc(reinterpret_cast<void**>(&u[c]),count*sizeof(float2)));
    }
    for(const Mode &m:plan.modes) {
        Complex value[3];input(m,n3,value);
        for(int c=0;c<3;++c)host[c][m.index]=make_float2(float(value[c].re),float(value[c].im));
    }
    for(int c=0;c<3;++c)check(cudaMemcpy(u[c],host[c].data(),count*sizeof(float2),cudaMemcpyHostToDevice));
    unsigned int *status=nullptr;check(cudaMallocHost(reinterpret_cast<void**>(&status),sizeof(*status)));
    Generator *g=create(n,start,nx,parameters);
    require(local_count(g)==plan.modes.size(),"compact mode count mismatch");
    const Mode *saved_modes=device_modes(g);const Force *saved_values=device_values(g);
    std::vector<Force> forces(local_count(g)),first;
    // Same seed/step/velocity with several dt values checks amplitude scaling,
    // force-only power and finite-precision velocity-force correlation.
    const double timesteps[]={.003,.012,.0001};
    for(int repeat=0;repeat<3;++repeat) {
        const double dt=timesteps[repeat];
        check(generate(g,u[0],u[1],u[2],17,dt,stream));
        require(saved_modes==device_modes(g) && saved_values==device_values(g),"per-step buffer changed");
        check(copy_status_async(g,status,stream));
        if(!forces.empty())check(cudaMemcpyAsync(forces.data(),device_values(g),forces.size()*sizeof(Force),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));require(*status==OK,"valid sample has device error");
        double power=0,cross=0,divergence=0,constraint=0;
        for(std::size_t i=0;i<forces.size();++i) {
            const Mode &m=plan.modes[i];double f2=0,u2=0,dot=0,kr=0,ki=0,kk=0;
            const double w=m.k[2]==0?1.:2.;
            for(int c=0;c<3;++c) {
                const float2 a=forces[i].component[c],b=host[c][m.index];
                f2+=double(a.x)*a.x+double(a.y)*a.y;u2+=double(b.x)*b.x+double(b.y)*b.y;
                dot+=double(a.x)*b.x+double(a.y)*b.y;
                kr+=m.k[c]*double(a.x);ki+=m.k[c]*double(a.y);kk+=double(m.k[c])*m.k[c];
            }
            power+=w*.5*dt*f2/(n3*n3);cross+=w*dot/(n3*n3);
            if(f2>0)divergence=fmax(divergence,hypot(kr,ki)/sqrt(kk*f2));
            if(f2*u2>0)constraint=fmax(constraint,fabs(dot)/sqrt(f2*u2));
        }
        // MPI belongs to the TEST: the generator itself needs no normalization
        // collective. Sum physical power/work and take worst per-mode defects.
        double totals[2]={power,cross},global[2],errors[2]={divergence,constraint},maxima[2];
        MPI_Allreduce(totals,global,2,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        MPI_Allreduce(errors,maxima,2,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
        require(fabs(global[0]-parameters.power)<3e-7,"discrete force-only power mismatch");
        require(fabs(global[1])<5e-6,"nonzero total velocity-force correlation");
        require(maxima[0]<2e-7 && maxima[1]<2e-7,"per-mode constraint mismatch");
        if(rank_id==0)printf("N=%d ranks=%d dt=%.8g power_error=%.9g correlation=%.9g div=%.9g orth=%.9g\n",n,ranks,dt,global[0]-1,global[1],maxima[0],maxima[1]);
        if(repeat==0)first=forces;
    }
    // Exercise the zero-velocity phase fallback and multiple CUDA blocks.
    for(int c=0;c<3;++c)check(cudaMemsetAsync(u[c],0,count*sizeof(float2),stream));
    Parameters wide=parameters;wide.k_max=8;wide.k_peak=4;wide.sigma=1;
    Generator *rest=create(n,start,nx,wide);const Plan rest_plan=make_plan(n,start,nx,wide);
    std::vector<Force> rest_force(local_count(rest));
    check(generate(rest,u[0],u[1],u[2],23,.003,stream));check(copy_status_async(rest,status,stream));
    if(!rest_force.empty())check(cudaMemcpyAsync(rest_force.data(),device_values(rest),rest_force.size()*sizeof(Force),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));require(*status==OK,"forcing from rest failed");
    double local_rest=0,global_rest=0;
    for(std::size_t i=0;i<rest_force.size();++i) {
        double f2=0;for(int c=0;c<3;++c) {
            const float2 v=rest_force[i].component[c];f2+=double(v.x)*v.x+double(v.y)*v.y;
        }
        local_rest+=(rest_plan.modes[i].k[2]==0?1.:2.)*.5*.003*f2/(n3*n3);
    }
    MPI_Allreduce(&local_rest,&global_rest,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
    require(fabs(global_rest-1)<3e-7,"power from rest/multiple blocks mismatch");
    if(rank_id==0)printf("N=%d ranks=%d rest_power_error=%.9g (band [1,8))\n",n,ranks,global_rest-1);
    check(destroy(&rest));
    for(int c=0;c<3;++c)check(cudaMemcpyAsync(u[c],host[c].data(),count*sizeof(float2),cudaMemcpyHostToDevice,stream));
    check(cudaStreamSynchronize(stream));
    // Recreating resources must not change a counter-based sample: no previous
    // RNG draws or mutable generator history should be required.
    check(destroy(&g));require(!g,"destroy did not clear handle");check(destroy(&g));
    g=create(n,start,nx,parameters);check(generate(g,u[0],u[1],u[2],17,timesteps[0],stream));
    if(!forces.empty())check(cudaMemcpyAsync(forces.data(),device_values(g),forces.size()*sizeof(Force),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    require(first.empty() || std::memcmp(first.data(),forces.data(),first.size()*sizeof(Force))==0,"recreation changed sample");
    {
        // Small (global mode ID, force) snapshots support an offline raw-byte
        // comparison across ranks and exact stored conjugate-pair checks.
        std::ofstream file(std::string(argv[2])+".rank"+std::to_string(rank_id)+".bin",std::ios::binary);
        require(bool(file),"cannot create comparison snapshot");
        for(std::size_t i=0;i<plan.modes.size();++i) {
            const std::uint64_t global=plan.modes[i].index+std::uint64_t(start)*n*nz;
            file.write(reinterpret_cast<const char*>(&global),sizeof(global));
            file.write(reinterpret_cast<const char*>(&forces[i]),sizeof(Force));
        }
        require(bool(file),"snapshot write failed");
    }
    // Distinguish invalid host arguments from asynchronous device-status errors.
    // A later valid generation must clear the preceding numerical status.
    require(generate(g,u[0],u[1],u[2],17,0,stream)==cudaErrorInvalidValue,"zero dt accepted");
    if(!plan.modes.empty()) {
        const std::size_t index=plan.modes.front().index;const float2 bad=make_float2(NAN,0);
        check(cudaMemcpyAsync(u[0]+index,&bad,sizeof(bad),cudaMemcpyHostToDevice,stream));
        check(generate(g,u[0],u[1],u[2],17,.003,stream));check(copy_status_async(g,status,stream));
        check(cudaStreamSynchronize(stream));require(*status&NONFINITE_VELOCITY,"NaN input not flagged");
        check(cudaMemcpyAsync(u[0]+index,&host[0][index],sizeof(float2),cudaMemcpyHostToDevice,stream));
    }
    check(generate(g,u[0],u[1],u[2],17,.003,stream));check(copy_status_async(g,status,stream));
    check(cudaStreamSynchronize(stream));require(*status==OK,"device status not reset");check(destroy(&g));
    // The standalone core permits zero power for API tests; the runtime solver
    // instead requires positive energy_in and uses forcing=false to disable it.
    // Extreme nonzero powers must report meaningful float representation loss.
    for(double power:{0.,1e300,1e-300}) {
        Parameters p=parameters;p.power=power;g=create(n,start,nx,p);
        check(generate(g,u[0],u[1],u[2],17,.003,stream));check(copy_status_async(g,status,stream));
        check(cudaStreamSynchronize(stream));
        if(plan.modes.empty() || power==0)require(*status==OK,"zero power/empty slab status");
        else require(*status&UNREPRESENTABLE_FORCE,"force range error not flagged");
        if(power==0 && !forces.empty()) {
            check(cudaMemcpy(forces.data(),device_values(g),forces.size()*sizeof(Force),cudaMemcpyDeviceToHost));
            for(const Force &f:forces) for(int c=0;c<3;++c)
                require(f.component[c].x==0 && f.component[c].y==0,"zero power did not produce zero force");
        }
        check(destroy(&g));
    }
    // Ranks with no local forced modes still support generation/status/cleanup.
    g=create(n,0,0,parameters);require(local_count(g)==0,"empty slab allocates modes");
    check(generate(g,nullptr,nullptr,nullptr,0,.003,stream));check(copy_status_async(g,status,stream));
    check(cudaStreamSynchronize(stream));require(*status==OK,"empty slab status");check(destroy(&g));
    RandomWords *words=nullptr,got;check(cudaMalloc(reinterpret_cast<void**>(&words),sizeof(got)));
    rng_known_answer<<<1,1,0,stream>>>(words);check(cudaGetLastError());
    check(cudaMemcpyAsync(&got,words,sizeof(got),cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));
    const std::uint32_t expected[4]={0x6627e8d5u,0xe169c58du,0xbc57ac4cu,0x9b00dbd8u};
    for(int i=0;i<4;++i)require(got.v[i]==expected[i],"GPU Philox KAT mismatch");
    check(cudaFree(words));for(int c=0;c<3;++c)check(cudaFree(u[c]));check(cudaFreeHost(status));
    check(cudaStreamDestroy(stream));MPI_Barrier(MPI_COMM_WORLD);
    if(rank_id==0)printf("Alvelius CUDA standalone tests PASSED (N=%d ranks=%d).\n",n,ranks);
    MPI_Finalize();return 0;
} catch(const std::exception &e) {fprintf(stderr,"FAIL: %s\n",e.what());MPI_Abort(MPI_COMM_WORLD,3);return 3;}
