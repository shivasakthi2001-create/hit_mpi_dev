#ifndef HIT_FORCING_ALVELIUS_H
#define HIT_FORCING_ALVELIUS_H

#include "forcingAlveliusCore.h"
#include <cuda_runtime.h>

// Standalone generator, NOT yet selected by run.conf or called by the solver.
// Do not insert its force into RK3 without deriving/validating the RK coupling
// and updating the discrete energy budget and timestep handling.
namespace hit_alvelius {
struct Generator;
struct Force { float2 component[3]; };
enum DeviceStatus { OK=0, NONFINITE_VELOCITY=1, UNREPRESENTABLE_FORCE=2 };

// Grid must match the caller's even cubic FFT grid; slab layout is
// ((local_kx*N)+ky)*(N/2+1)+kz. Parameters are explicit, with no hidden defaults.
// Throws std::invalid_argument for invalid parameters, std::runtime_error for
// allocation/copy errors, or std::bad_alloc for host allocation failure.
// Select the CUDA device first. Setup allocates only compact forced-mode data
// and one status word, and computes globally normalized weights without MPI.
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
// A nonzero mode must have at least one normal float coefficient; an all-
// subnormal or overflowing result reports UNREPRESENTABLE_FORCE.
cudaError_t copy_status_async(const Generator *generator,unsigned int *host_status,cudaStream_t stream);
std::size_t local_count(const Generator *generator);
const Mode *device_modes(const Generator *generator);
const Force *device_values(const Generator *generator);
// Both returned device arrays belong to the generator. Buffers are reused on
// the next generate; keep operations on one ordered stream or add dependencies.
// Destroy after all uses complete, on the same device. Null handle is a no-op;
// *generator is reset to null and the first CUDA release error is returned.
cudaError_t destroy(Generator **generator);
} // namespace hit_alvelius
#endif
