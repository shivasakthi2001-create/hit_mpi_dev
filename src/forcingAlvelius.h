#ifndef HIT_FORCING_ALVELIUS_H
#define HIT_FORCING_ALVELIUS_H

#include "forcingAlveliusCore.h"
#include <cuda_runtime.h>

// Compact generator used by the runtime forcing controller. RK3 holds each
// generated vector fixed through its stages. The amplitude controls force-only
// input power; the sampled budget is not exact coupled-RK energy attribution.
namespace hit_alvelius {
struct Generator;
struct Force { float2 component[3]; };
// Bit flags combine generation errors with full-field projection checks;
// cudaSuccess alone describes API submission, not the numerical sample.
enum DeviceStatus { OK=0, NONFINITE_VELOCITY=1, UNREPRESENTABLE_FORCE=2 };

// Grid must match the caller's even cubic FFT grid; slab layout is
// ((local_kx*N)+ky)*(N/2+1)+kz. Parameters are explicit, with no hidden defaults.
// Throws std::invalid_argument for invalid parameters, std::runtime_error for
// allocation/copy errors, or std::bad_alloc for host allocation failure.
// Select the CUDA device first. Setup allocates only compact forced-mode data
// and status/power-reduction workspaces, and computes globally normalized
// weights without MPI.
Generator *create(int n,int x_begin,int x_count,const Parameters &parameters);

// Asynchronous, caller-owned stream; no allocation, FFT, MPI call or hidden
// synchronization. dt must be the ACTUAL accepted timestep, including clipping.
// Inputs are full local, unshifted, unnormalised float2 Fourier slabs and must
// already obey Hermitian symmetry. No input velocity or RHS is modified.
// Repeating (seed,step,velocity,dt) reproduces the same force on a fixed CUDA
// implementation, independent of slab partition. Do not redraw per RK substage
// or reuse a sample across changed dt/velocity without an explicit scheme.
// cudaSuccess reports enqueue success only: ALSO check DeviceStatus before use.
cudaError_t generate(Generator *generator,const float2 *ux,const float2 *uy,
                     const float2 *uz,std::uint64_t step,double dt,cudaStream_t stream);

// Call on the SAME stream after generate, with pinned host memory for genuinely
// asynchronous delivery; inspect only after the copy/event completes. A nonzero
// status makes the corresponding force invalid (NaNs are written, not silent 0s).
// Overflow or meaningful all-subnormal forcing reports UNREPRESENTABLE_FORCE.
// Negligible tails may underflow only within a total normalized loss bound 1e-10.
cudaError_t copy_status_async(const Generator *generator,unsigned int *host_status,cudaStream_t stream);
unsigned int *device_status(Generator *generator);
std::size_t local_count(const Generator *generator);
// Both returned device arrays belong to the generator. Buffers are reused on
// the next generate; keep operations on one ordered stream or add dependencies.
const Mode *device_modes(const Generator *generator);
const Force *device_values(const Generator *generator);
// Add the fixed f to a fresh spectral RHS. Reuse the same ordered stream as
// generation; RK stage/history coefficients are applied by the solver.
cudaError_t add_rhs(Generator *generator,float2 *rx,float2 *ry,float2 *rz,cudaStream_t stream);
// Queue local sampled production and a pinned-host scalar copy. It includes
// dt/2*<f^2>, which remains essential when the linear velocity-force term is zero.
cudaError_t sample_power(Generator *generator,const float2 *ux,const float2 *uy,
                         const float2 *uz,double dt,double *host_power,cudaStream_t stream);
// Destroy after all uses complete, on the same device. Null handle is a no-op;
// *generator is reset to null and the first CUDA release error is returned.
cudaError_t destroy(Generator **generator);
} // namespace hit_alvelius
#endif
