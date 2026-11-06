#ifndef HIT_FORCING_ALVELIUS_CORE_H
#define HIT_FORCING_ALVELIUS_CORE_H

// Isotropic Alvelius (1999), equations 11--15. Pure mathematics and host setup;
// no CUDA, MPI, HDF5, solver globals, allocations during sampling, or RNG state.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#ifdef __CUDACC__
#define HIT_ALVELIUS_HD __host__ __device__
#else
#define HIT_ALVELIUS_HD
#endif

namespace hit_alvelius {
// User-specified spectrum and power. This mathematical core also allows power=0
// for isolated tests; the solver requires positive energy_in and disables force
// with its separate enable flag.
struct Parameters {
    double k_min, k_max; // k_min <= |k| < k_max; zero is always excluded.
    double k_peak, sigma; // Radial Gaussian exp(-0.5*((|k|-k_peak)/sigma)^2).
    double power; // Desired dK/dt for the force-only Euler increment.
    std::uint64_t seed;
};
// One locally owned stored Fourier mode. canonical_id is global, so random
// draws survive MPI repartitioning; index is local and used only for memory access.
struct Mode {
    std::size_t index; // Local [kx][ky][kz] RFFT slab index, kz=0..N/2.
    std::uint64_t canonical_id;
    int k[3]; // Canonical wavevector; conjugate=true represents its negative.
    bool conjugate;
    double e1[3], e2[3];
    double fraction; // Sum over stored modes of RFFT_weight*fraction is one.
};
// Double intermediates protect phase constraints and small spectrum weights;
// the CUDA wrapper converts the final coefficients to float2.
struct Complex { double re, im; };
struct RandomWords { std::uint32_t v[4]; };

// Independent implementation of the Philox4x32-10 round algorithm of Salmon
// et al. (SC11). KATs: DEShawResearch/random123, tests/kat_vectors.
// Counter layout: (canonical mode low/high, full timestep low/high).
HIT_ALVELIUS_HD inline RandomWords philox(RandomWords c, std::uint64_t seed) {
    std::uint32_t a=(std::uint32_t)seed, b=(std::uint32_t)(seed>>32);
    // Each round mixes high/low halves of integer products with the seed key.
    // Unsigned overflow in the key increments is part of the Philox algorithm.
    for(int round=0;round<10;++round) {
        const std::uint64_t p=std::uint64_t(0xd2511f53u)*c.v[0];
        const std::uint64_t q=std::uint64_t(0xcd9e8d57u)*c.v[2];
        const RandomWords next={{std::uint32_t(q>>32)^c.v[1]^a,
            std::uint32_t(q),std::uint32_t(p>>32)^c.v[3]^b,std::uint32_t(p)}};
        c=next;
        a+=0x9e3779b9u; b+=0xbb67ae85u;
    }
    return c;
}
// Map an integer word strictly inside (0,1), avoiding phase endpoint aliases.
HIT_ALVELIUS_HD inline double uniform_open(std::uint32_t word) {
    return (double(word)+0.5)*(1.0/4294967296.0);
}

// Returns unnormalised Fourier coefficients, in the same units as input u.
// scale=N^3*sqrt(2*power/dt). No velocity modification is performed here.
// Input must satisfy Hermitian symmetry: canonicalisation then guarantees
// conjugate force partners, including pairs split between different MPI slabs.
HIT_ALVELIUS_HD inline void sample(const Mode &m,const Complex u[3],double scale,
                                  std::uint64_t seed,std::uint64_t step,Complex f[3]) {
    for(int c=0;c<3;++c) f[c]={0.0,0.0};
    if(m.fraction==0.0 || scale==0.0) return;
    const double pi=3.141592653589793238462643383279502884;
    const RandomWords ctr={{std::uint32_t(m.canonical_id),std::uint32_t(m.canonical_id>>32),
                           std::uint32_t(step),std::uint32_t(step>>32)}};
    const RandomWords random=philox(ctr,seed);
    const double phi=pi*uniform_open(random.v[0]);
    const double psi=2*pi*uniform_open(random.v[1]);
    const double ga=sin(2*phi),gb=cos(2*phi),cs=cos(psi),sn=sin(psi);
    // Convert a stored conjugate partner to canonical velocity, then resolve
    // its two transverse components. Both partners therefore solve one phase
    // problem using the same random counter.
    Complex xi[2]={{0.0,0.0},{0.0,0.0}};
    for(int c=0;c<3;++c) {
        const double im=m.conjugate ? -u[c].im : u[c].im;
        xi[0].re+=m.e1[c]*u[c].re; xi[0].im+=m.e1[c]*im;
        xi[1].re+=m.e2[c]*u[c].re; xi[1].im+=m.e2[c]*im;
    }
    // W=ga*conj(xi1)+gb*exp(i*psi)*conj(xi2).
    // Choose phase z so Re(z*W)=0, with an independent random sign.
    const double wr=ga*xi[0].re+gb*(cs*xi[1].re+sn*xi[1].im);
    const double wi=-ga*xi[0].im+gb*(sn*xi[1].re-cs*xi[1].im);
    const double length=hypot(wr,wi);
    double zr,zi;
    if(length>0.0) {
        const double sign=(random.v[3]&1u) ? 1.0 : -1.0;
        zr=sign*wi/length; zi=sign*wr/length;
    } else {
        // Rest state or an exactly degenerate constraint: any phase works.
        const double theta=2*pi*uniform_open(random.v[2]);
        zr=cos(theta); zi=sin(theta);
    }
    // e1/e2 are orthonormal and ga^2+gb^2=1: the resulting squared norm is
    // scale^2*fraction regardless of the velocity-dependent common phase.
    const double amplitude=scale*sqrt(m.fraction);
    const Complex a={amplitude*ga*zr,amplitude*ga*zi};
    const Complex b={amplitude*gb*(zr*cs-zi*sn),amplitude*gb*(zr*sn+zi*cs)};
    for(int c=0;c<3;++c) {
        f[c].re=a.re*m.e1[c]+b.re*m.e2[c];
        f[c].im=a.im*m.e1[c]+b.im*m.e2[c];
        if(m.conjugate) f[c].im=-f[c].im;
    }
}

// Startup-only planning scans the global candidate band for normalization,
// while retaining descriptors only for the requested local x slab.
struct Plan { std::vector<Mode> modes; int n; };
inline Plan make_plan(int n,int x_begin,int x_count,const Parameters &p) {
    if(n<8 || n%2 || x_begin<0 || x_begin>n || x_count<0 || x_count>n-x_begin)
        throw std::invalid_argument("Alvelius: invalid even grid or x slab");
    const std::uint64_t nn=std::uint64_t(n)*n;
    if(nn>std::numeric_limits<std::uint64_t>::max()/std::uint64_t(n/2+1) ||
       nn>std::numeric_limits<std::size_t>::max()/std::size_t(n/2+1))
        throw std::invalid_argument("Alvelius: grid indices exceed available integer range");
    if(!std::isfinite(p.k_min) || !std::isfinite(p.k_max) ||
       !std::isfinite(p.k_peak) || !std::isfinite(p.sigma) || !std::isfinite(p.power) ||
       p.k_min<0 || p.k_max<=p.k_min || p.k_peak<p.k_min || p.k_peak>=p.k_max ||
       p.sigma<=0 || p.power<0 || p.k_max>std::floor(std::sqrt(2.0)*n/3.0))
        throw std::invalid_argument("Alvelius: invalid band, Gaussian width/peak, or power");
    Plan plan; plan.n=n;
    double maximum=-std::numeric_limits<double>::infinity(),sum=0.0;
    // A vector inside the sphere cannot exceed this component bound. The radial
    // test below enforces the inclusive lower/exclusive upper sphere exactly.
    const int limit=int(std::ceil(p.k_max))-1,nz=n/2+1;
    for(int kx=-limit;kx<=limit;++kx) for(int ky=-limit;ky<=limit;++ky)
    for(int kz=0;kz<=limit;++kz) {
        const double kk=double(kx)*kx+double(ky)*ky+double(kz)*kz;
        if(kk==0 || kk<p.k_min*p.k_min || kk>=p.k_max*p.k_max) continue;
        const double radius=std::sqrt(kk),delta=(radius-p.k_peak)/p.sigma;
        // Gaussian radial power density / k^2, then exact discrete RFFT
        // normalization. Sigma is a standard deviation, not Alvelius's c.
        const double log_weight=-0.5*delta*delta-std::log(kk);
        if(!std::isfinite(log_weight)) continue;
        // Online log-sum-exp: rescale the accumulated sum when a larger weight
        // arrives, preserving narrow Gaussians without requiring a second pass.
        if(log_weight>maximum) {sum*=std::exp(maximum-log_weight);maximum=log_weight;}
        sum+=(kz==0 ? 1.0 : 2.0)*std::exp(log_weight-maximum);
        const int gx=kx<0 ? n+kx : kx,gy=ky<0 ? n+ky : ky;
        // Ownership filtering is AFTER the sum, so every MPI slab obtains the
        // same global normalization without a per-step MPI collective.
        if(gx<x_begin || gx>=x_begin+x_count) continue;
        Mode mode={};
        mode.index=(std::size_t(gx-x_begin)*n+gy)*nz+kz;
        // Negative kz is implicit in RFFT storage. Only kz=0 contains explicit
        // stored conjugate partners; the supported band excludes Nyquist modes.
        mode.conjugate=(kz==0 && (kx<0 || (kx==0 && ky<0)));
        const int sign=mode.conjugate ? -1 : 1;
        mode.k[0]=sign*kx;mode.k[1]=sign*ky;mode.k[2]=sign*kz;
        const int cx=mode.k[0]<0 ? n+mode.k[0] : mode.k[0];
        const int cy=mode.k[1]<0 ? n+mode.k[1] : mode.k[1];
        mode.canonical_id=(std::uint64_t(cx)*n+cy)*nz+mode.k[2];
        double khat[3];for(int c=0;c<3;++c) khat[c]=mode.k[c]/radius;
        // Cross with the least-parallel coordinate axis to avoid a singular
        // transverse basis for wavevectors lying on a coordinate axis.
        int axis=0;for(int c=1;c<3;++c) if(std::fabs(khat[c])<std::fabs(khat[axis])) axis=c;
        double unit[3]={0.0,0.0,0.0};unit[axis]=1.0;
        for(int c=0;c<3;++c) mode.e1[c]=khat[(c+1)%3]*unit[(c+2)%3]-khat[(c+2)%3]*unit[(c+1)%3];
        const double norm=std::sqrt(mode.e1[0]*mode.e1[0]+mode.e1[1]*mode.e1[1]+mode.e1[2]*mode.e1[2]);
        for(int c=0;c<3;++c) mode.e1[c]/=norm;
        for(int c=0;c<3;++c) mode.e2[c]=khat[(c+1)%3]*mode.e1[(c+2)%3]-khat[(c+2)%3]*mode.e1[(c+1)%3];
        mode.fraction=log_weight;plan.modes.push_back(mode);
    }
    if(!(sum>0.0) || !std::isfinite(sum))
        throw std::invalid_argument("Alvelius: band/width contains no representable nonzero modes");
    // Interior kz modes count twice because their negative-kz partners are not
    // stored. The fractions consequently satisfy sum(RFFT_weight*fraction)=1.
    for(std::size_t i=0;i<plan.modes.size();++i)
        plan.modes[i].fraction=std::exp(plan.modes[i].fraction-maximum)/sum;
    return plan;
}
} // namespace hit_alvelius
#undef HIT_ALVELIUS_HD
#endif
