#include "turH_cuda.h"

static __device__ int periodic_index(int i, int n) {
    i %= n;
    return i < 0 ? i+n : i;
}

static __device__ void interpolation_weights(double q, int order, int *base, double *w) {
    *base = (int)floor(q) - (order/2-1);
    for (int i=0; i<order; ++i) {
        w[i] = 1.0;
        for (int j=0; j<order; ++j)
            if (i != j) w[i] *= (q-(*base+j))/(i-j);
    }
}

static __global__ void fixed_probe_samples(vectorField physical,
    const probe_position *positions, int count, double dx, double dy, double dz,
    int order, int rank, int nysize, double *partial) {
    const int p = blockIdx.x*blockDim.x + threadIdx.x;
    if (p >= count) return;
    const double cells_per_radian = N/(2.0*3.14159265358979323846);
    const probe_position point = positions[p];
    double wx[8], wy[8], wz[8];
    int bx, by, bz;
    // u_shifted(x) = u(x+Delta), so evaluate x_probe-Delta.
    interpolation_weights((point.x-dx)*cells_per_radian,order,&bx,wx);
    interpolation_weights((point.y-dy)*cells_per_radian,order,&by,wy);
    interpolation_weights((point.z-dz)*cells_per_radian,order,&bz,wz);
    double values[3] = {0.0,0.0,0.0};
    for (int j=0; j<order; ++j) {
        const int y = periodic_index(by+j,NY);
        if (y < rank*nysize || y >= (rank+1)*nysize) continue;
        for (int i=0; i<order; ++i) {
            const int x = periodic_index(bx+i,NX);
            for (int k=0; k<order; ++k) {
                const int z = periodic_index(bz+k,N);
                // After fftBack1T_B: [local physical y][physical x][padded z].
                const size_t h = ((size_t)(y-rank*nysize)*NX+x)*(2*NZ)+z;
                const double weight = wx[i]*wy[j]*wz[k];
                values[0] += weight*((const float *)physical.x)[h];
                values[1] += weight*((const float *)physical.y)[h];
                values[2] += weight*((const float *)physical.z)[h];
            }
        }
    }
    const double normalization = 1.0/((double)N*N*N);
    for (int c=0; c<3; ++c) partial[3*p+c] = values[c]*normalization;
}

void sample_probes_kernel(vectorField physical, const probe_position *positions,
    int count, const float *shift, int order, double *partial) {
    fixed_probe_samples<<<(count+63)/64,64,0,compute_stream>>>(physical,positions,count,
        shift[0],shift[1],shift[2],order,RANK,NYSIZE,partial);
    cudaCheck(cudaGetLastError(),"fixed probe interpolation launch");
}
