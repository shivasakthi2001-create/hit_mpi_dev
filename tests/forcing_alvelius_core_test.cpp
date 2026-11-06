// CPU-only tests of the portable force mathematics. Synthetic transverse
// velocities have known Hermitian partners; no solver, GPU or turbulent run
// is needed to check normalization, constraints and counter reproducibility.
#include "forcingAlveliusCore.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
using namespace hit_alvelius;
static void require(bool ok,const char *message) {if(!ok) throw std::runtime_error(message);}
// Squared complex vector norm used for Parseval power and constraint scales.
static double magnitude(const Complex f[3]) {double x=0;for(int c=0;c<3;++c)x+=f[c].re*f[c].re+f[c].im*f[c].im;return x;}
// Deterministic transverse fixture derived from canonical global mode ID.
// A conjugate partner differs only by imaginary sign, independent of partition.
static void velocity(const Mode &m,double n3,Complex u[3]) {
    const double a=double(m.canonical_id%17+1)/32,b=double(m.canonical_id%11+1)/16;
    for(int c=0;c<3;++c) {
        u[c]={n3*(a*m.e1[c]+b*m.e2[c]),n3*(.25*m.e1[c]-.375*m.e2[c])};
        if(m.conjugate) u[c].im=-u[c].im;
    }
}
static void kat() {
    // Published Random123 Philox4x32-10 known-answer vectors (not generated
    // using the implementation under test): github.com/DEShawResearch/random123.
    const RandomWords counters[]={{{0,0,0,0}},{{0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu}},
        {{0x243f6a88u,0x85a308d3u,0x13198a2eu,0x03707344u}}};
    const std::uint64_t keys[]={0,UINT64_MAX,UINT64_C(0x299f31d0a4093822)};
    const std::uint32_t expected[3][4]={{0x6627e8d5u,0xe169c58du,0xbc57ac4cu,0x9b00dbd8u},
        {0x408f276du,0x41c83b0eu,0xa20bc7c6u,0x6d5451fdu},
        {0xd16cfe09u,0x94fdccebu,0x5001e420u,0x24126ea1u}};
    for(int i=0;i<3;++i) {const RandomWords got=philox(counters[i],keys[i]);
        for(int c=0;c<4;++c)require(got.v[c]==expected[i][c],"Philox KAT mismatch");}
}
// Verify an entire band with independent sums for weighted power, divergence
// and velocity-force work; then replay it under simulated slab decompositions.
static void band(int n,const Parameters &p) {
    const Plan full=make_plan(n,0,n,p); const double n3=double(n)*n*n,dt=.003;
    const double scale=n3*std::sqrt(2*p.power/dt);
    double weight=0,power=0,cross=0,max_constraint=0;
    std::map<std::size_t,std::vector<Complex> > saved;
    for(const Mode &m:full.modes) {
        const double w=m.k[2]==0 ? 1 : 2;
        weight+=w*m.fraction;
        Complex u[3],f[3];velocity(m,n3,u);sample(m,u,scale,p.seed,17,f);
        power+=w*magnitude(f)*dt/(2*n3*n3);
        double dot=0,kr=0,ki=0,kk=0;
        for(int c=0;c<3;++c) {dot+=u[c].re*f[c].re+u[c].im*f[c].im;
            kr+=m.k[c]*f[c].re;ki+=m.k[c]*f[c].im;kk+=double(m.k[c])*m.k[c];}
        cross+=w*dot/(n3*n3);
        const double denominator=std::sqrt(magnitude(u)*magnitude(f));
        if(denominator)max_constraint=std::max(max_constraint,std::fabs(dot)/denominator);
        require(std::hypot(kr,ki)<=2e-13*std::sqrt(kk*magnitude(f)),"force is not solenoidal");
        saved[m.index]=std::vector<Complex>(f,f+3);
        Complex half[3];sample(m,u,.5*scale,p.seed,17,half);
        for(int c=0;c<3;++c) require(half[c].re==.5*f[c].re && half[c].im==.5*f[c].im,"dt amplitude scaling");
    }
    require(std::fabs(weight-1)<2e-13,"RFFT discrete normalization");
    require(std::fabs(power-p.power)<2e-12*std::max(1.,p.power),"force-only input power");
    require(max_constraint<2e-13,"velocity-force constraint");
    require(std::fabs(cross)<2e-12,"total velocity-force correlation");
    // Stored kz=0 partners must agree exactly under conjugation, not just after
    // an ensemble average. Other negative-kz partners are implicit in the RFFT.
    for(const Mode &m:full.modes) if(m.k[2]==0 && m.conjugate) {
        const auto &a=saved.at(m.index),&b=saved.at(std::size_t(m.canonical_id));
        for(int c=0;c<3;++c) require(a[c].re==b[c].re && a[c].im==-b[c].im,"Hermitian force pair");
    }
    // These are host-side partition checks; the CUDA test exercises actual MPI.
    for(int ranks:{1,2,4}) for(int rank=0;rank<ranks;++rank) {
        const int nx=n/ranks,start=rank*nx;
        const Plan part=make_plan(n,start,nx,p);
        for(const Mode &m:part.modes) {
            Complex u[3],f[3];velocity(m,n3,u);sample(m,u,scale,p.seed,17,f);
            const auto &expected=saved.at(m.index+std::size_t(start)*n*(n/2+1));
            for(int c=0;c<3;++c) require(f[c].re==expected[c].re && f[c].im==expected[c].im,"partition-dependent random force");
        }
    }
    require(make_plan(n,0,0,p).modes.empty(),"empty local slab");
    const Mode &m=full.modes.front();Complex u[3],a[3],b[3];velocity(m,n3,u);
    // High absolute-step bits must affect Philox too; truncating to 32 bits
    // would repeat samples despite a different full counter.
    sample(m,u,scale,p.seed,17,a);sample(m,u,scale,p.seed,17+(UINT64_C(1)<<40),b);
    require(std::memcmp(a,b,sizeof(a))!=0,"high step bits ignored");
    sample(m,u,scale,p.seed+1,17,b);require(std::memcmp(a,b,sizeof(a))!=0,"seed ignored");
    printf("n=%d band=[%g,%g) modes=%zu power_error=%.3g constraint=%.3g\n",n,p.k_min,p.k_max,full.modes.size(),power-p.power,max_constraint);
}
// Ensemble covariance for one transverse mode should approach half the
// solenoidal projector. Monte Carlo tolerances here do not certify full-flow
// statistical isotropy or long-time stationarity.
static void isotropy(int n) {
    const Parameters p={1,3,2,.5,1,1729};const Plan plan=make_plan(n,0,n,p);
    Mode m={};for(const Mode &candidate:plan.modes) if(candidate.k[0]==1 && candidate.k[1]==1 && candidate.k[2]==1) {m=candidate;break;}
    require(m.fraction>0,"isotropy mode missing");m.fraction=1;
    Complex u[3],f[3];velocity(m,1,u);double covariance[3][3]={},mean[3][2]={};
    const int samples=32768;
    for(int t=0;t<samples;++t) {
        sample(m,u,1,p.seed,t,f);
        for(int i=0;i<3;++i) {
            mean[i][0]+=f[i].re/samples;mean[i][1]+=f[i].im/samples;
            for(int j=0;j<3;++j) covariance[i][j]+=(f[i].re*f[j].re+f[i].im*f[j].im)/samples;
        }
    }
    for(int i=0;i<3;++i) {
        require(std::hypot(mean[i][0],mean[i][1])<.02,"nonzero ensemble mean");
        for(int j=0;j<3;++j) require(std::fabs(covariance[i][j]-.5*((i==j?1.:0.)-1./3.))<.012,"polarization covariance anisotropy");
    }
}
int main(int argc,char **argv) try {
    const int n=argc>1 ? std::stoi(argv[1]) : 32;
    kat();
    for(int max:{2,3,4,8,15}) band(n,Parameters{1,double(max),.5*(max+1),.5,1,1729});
    isotropy(n);
    Parameters p={1,3,2,.5,1,1729};
    // Reject invalid parameters and bands whose Gaussian has no numerically
    // representable support; these are setup errors, not time-evolving states.
    for(int error=0;error<7;++error) {
        Parameters bad=p;
        if(error==0)bad.sigma=0;
        if(error==1)bad.power=-1;
        if(error==2)bad.k_peak=bad.k_max;
        if(error==3)bad.k_min=-1;
        if(error==4)bad.k_max=n;
        if(error==5){bad.k_min=.1;bad.k_max=.2;bad.k_peak=.15;}
        if(error==6){bad.k_peak=1.5;bad.sigma=1e-300;}
        bool rejected=false;try{make_plan(n,0,n,bad);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"invalid or empty band accepted");
    }
    printf("Alvelius CPU core tests PASSED (N=%d).\n",n);return 0;
} catch(const std::exception &e) {fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
