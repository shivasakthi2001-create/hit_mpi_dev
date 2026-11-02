// Analytic CUDA/MPI regression: mean flow, fluctuations, Nyquist, and padding.
#include <mpi.h>
#include "turH_cuda.h"
#include <vector>

int RANK, SIZE, IGLOBAL, NXSIZE, NYSIZE;
cudaError_t RET;
cudaStream_t compute_stream;

void cudaCheck(cudaError_t result, const char *where) {
    if (result != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(result));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
void kernelCheck(cudaError_t result, const char *where, int check) {
    cudaCheck(result, where);
    if (check) cudaCheck(cudaGetLastError(), where);
}
static void near(double value, double expected, const char *name) {
    if (!isfinite(value) || fabs(value-expected) > 2.e-6 * fmax(1.0, fabs(expected))) {
        fprintf(stderr, "rank %d %s: %.17g != %.17g\n", RANK, name, value, expected);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
}
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &RANK);
    MPI_Comm_size(MPI_COMM_WORLD, &SIZE);
    if (N % SIZE != 0) MPI_Abort(MPI_COMM_WORLD, 3);
    NXSIZE = NYSIZE = N / SIZE;
    IGLOBAL = RANK * NXSIZE;
    cudaCheck(cudaStreamCreate(&compute_stream), "create stream");
    const size_t count = (size_t)NXSIZE*NY*NZ;
    const double n3 = (double)N*N*N;
    std::vector<float2> host[3];
    float2 *device[3];
    for (int c=0; c<3; ++c) {
        host[c].resize(count, make_float2(0,0));
        cudaCheck(cudaMalloc((void **)&device[c], count*sizeof(float2)), "allocate");
    }
    for (int i=0; i<NXSIZE; ++i) {
        const int x = i+IGLOBAL;
        if (x == 0) {
            host[0][i*NY*NZ].x = 2*n3;
            host[1][i*NY*NZ].x = -n3;
            host[2][i*NY*NZ].x = .5*n3;
            host[0][i*NY*NZ+1].x = 1.5*n3;
            host[2][i*NY*NZ+2*NZ].x = 2*n3;
            host[2][i*NY*NZ+(NY-2)*NZ].x = 2*n3;
            host[2][i*NY*NZ+N/2].x = .25*n3;
        }
        if (x == 1) host[1][i*NY*NZ].y = -n3;
        if (x == N-1) host[1][i*NY*NZ].y = n3;
    }
    vectorField u = {device[0], device[1], device[2]};
    for (int c=0; c<3; ++c)
        cudaCheck(cudaMemcpy(device[c], host[c].data(), count*sizeof(float2), cudaMemcpyHostToDevice), "copy spectrum");
    double local[9], global[9];
    statistics_spectral_kernel(u, local, true, 2);
    MPI_Allreduce(local, global, 9, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    near(global[0], 2, "mean u"); near(global[1], -1, "mean v"); near(global[2], .5, "mean w");
    near(global[3], 4.5, "variance u"); near(global[4], 2, "variance v"); near(global[5], 8.0625, "variance w");
    near(global[6], (4.5+2+32+.0625*(N/2)*(N/2))/REYNOLDS, "dissipation");

    near(global[7], 5.25+.03125/(N/2), "inverse-wavenumber energy moment");
    near(global[8], 6.5, "forcing band power excludes boundary and mean");
    double disabled[9]; statistics_spectral_kernel(u, disabled, false, 2);
    near(disabled[8], 0, "disabled budget band reduction");

    const int bins = (int)floor(sqrt(3.0)*(N/2)+0.5)+1;
    std::vector<double> shells(bins), global_shells(bins);
    energy_spectrum_kernel(u, shells.data(), bins);
    MPI_Allreduce(shells.data(), global_shells.data(), bins, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    double total = 0.0;
    for (int b=0; b<bins; ++b) {
        double expected_energy = 0.0;
        if (b == 1) expected_energy += 3.25;
        if (b == 2) expected_energy += 4.0;
        if (b == N/2) expected_energy += .03125;
        near(global_shells[b], expected_energy, "shell energy including Nyquist");
        total += global_shells[b];
    }
    near(total, .5*(global[3]+global[4]+global[5]), "spectrum integrates to TKE");

    std::vector<double> components(3*bins), global_components(3*bins);
    energy_spectrum_kernel(u, components.data(), bins, true);
    MPI_Allreduce(components.data(), global_components.data(), 3*bins, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    for (int b=0;b<bins;++b) {
        const double expected_u=b==1?2.25:0.0;
        const double expected_v=b==1?1.0:0.0;
        const double expected_w=(b==2?4.0:0.0)+(b==N/2?.03125:0.0);
        near(global_components[b],expected_u,"u component spectrum");
        near(global_components[bins+b],expected_v,"v component spectrum");
        near(global_components[2*bins+b],expected_w,"w component spectrum");
        near(global_components[b]+global_components[bins+b]+global_components[2*bins+b],global_shells[b],"component spectra sum");
    }

    // The furthest corner exercises the last shell and x/y Nyquist signs.
    for (int c=0; c<3; ++c) std::fill(host[c].begin(), host[c].end(), make_float2(0,0));
    if (IGLOBAL <= N/2 && N/2 < IGLOBAL+NXSIZE)
        host[0][((N/2-IGLOBAL)*NY+N/2)*NZ+N/2].x = n3;
    for (int c=0; c<3; ++c)
        cudaCheck(cudaMemcpy(device[c], host[c].data(), count*sizeof(float2), cudaMemcpyHostToDevice), "copy corner");
    energy_spectrum_kernel(u, shells.data(), bins);
    MPI_Allreduce(shells.data(), global_shells.data(), bins, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    for (int b=0; b<bins; ++b) near(global_shells[b], b == bins-1 ? .5 : 0.0, "last radial shell");

    statistics_spectral_kernel(u, local, true, 2);
    MPI_Allreduce(local, global, 9, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    near(global[7],.5/(sqrt(3.0)*(N/2)),"exact radial moment at corner");
    near(global[8],0,"corner outside forcing band");

    const double pi = acos(-1.0);
    double expected_local = 0;
    for (int c=0; c<3; ++c) {
        float *values = (float *)host[c].data();
        // Deliberately poison both real FFT padding values in every row.
        for (size_t h=0; h<2*count; ++h) values[h] = 1.e30f;
    }
    for (int i=0; i<NXSIZE; ++i) for (int j=0; j<NY; ++j) for (int k=0; k<N; ++k) {
        const size_t h = ((size_t)i*NY+j)*(2*NZ)+k;
        const double x = 2+3*cos(2*pi*k/N);
        const double y = -1+2*sin(2*pi*(i+IGLOBAL)/N);
        const double z = .5+4*cos(4*pi*j/N)+.25*(k%2 ? -1 : 1);
        const double values[3] = {x,y,z};
        for (int c=0; c<3; ++c) ((float *)host[c].data())[h] = values[c]*n3;
        expected_local = fmax(expected_local, sqrt(x*x+y*y+z*z));
    }
    for (int c=0; c<3; ++c)
        cudaCheck(cudaMemcpy(device[c], host[c].data(), count*sizeof(float2), cudaMemcpyHostToDevice), "copy physical");
    const double actual_local = statistics_max_speed_kernel(u);
    double actual, expected;
    MPI_Allreduce(&actual_local, &actual, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&expected_local, &expected, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    near(actual, expected, "maximum speed excluding padding");

    // Signed extrema must work for positive-only and negative-only fields,
    // across rank boundaries, with poisoned FFT padding and empty GPU blocks.
    for(int sign=-1;sign<=1;sign+=2) {
        double expected_lo[3]={INFINITY,INFINITY,INFINITY},expected_hi[3]={-INFINITY,-INFINITY,-INFINITY};
        for(int c=0;c<3;++c) {
            float *v=(float *)host[c].data();
            for(size_t h=0;h<2*count;++h) v[h]=NAN;
            for(int i=0;i<NXSIZE;++i) for(int j=0;j<NY;++j) for(int k=0;k<N;++k) {
                size_t h=((size_t)i*NY+j)*(2*NZ)+k;
                double value=sign*(c+1+(i+IGLOBAL)/(double)N+k/(double)(N*N));
                v[h]=value*n3;
                double rounded=v[h]/(double)n3;
                expected_lo[c]=fmin(expected_lo[c],rounded);expected_hi[c]=fmax(expected_hi[c],rounded);
            }
            cudaCheck(cudaMemcpy(device[c],host[c].data(),count*sizeof(float2),cudaMemcpyHostToDevice),"copy signed physical");
        }
        double lo[3],hi[3]; statistics_max_speed_kernel(u,lo,hi);
        for(int c=0;c<3;++c) {near(lo[c],expected_lo[c],"signed local minimum");near(hi[c],expected_hi[c],"signed local maximum");}
    }

    // Uniform mean flow has exactly zero turbulent energy and dissipation.
    for (int c=0; c<3; ++c) {
        std::fill(host[c].begin(), host[c].end(), make_float2(0,0));
        if (RANK == 0) host[c][0].x = (c+1)*n3;
        cudaCheck(cudaMemcpy(device[c], host[c].data(), count*sizeof(float2), cudaMemcpyHostToDevice), "copy uniform flow");
    }
    statistics_spectral_kernel(u, local, true, 2);
    MPI_Allreduce(local, global, 9, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    for (int c=0; c<3; ++c) { near(global[c], c+1, "uniform mean"); near(global[c+3], 0, "uniform variance"); }
    near(global[6], 0, "uniform dissipation");
    near(global[7], 0, "uniform inverse moment");
    near(global[8], 0, "uniform forcing power");
    energy_spectrum_kernel(u, shells.data(), bins);
    for (int b=0; b<bins; ++b) near(shells[b], 0, "uniform flow spectrum excludes mean");
    // All preceding cases alternate scalar/spectrum/component/physical calls,
    // exercising reuse, growth, and overwrite of formerly unrelated scratch.
    release_statistics_workspace();
    release_statistics_workspace(); // Idempotent teardown.
    prepare_statistics_workspace(false,0,false); // Disabled diagnostics.
    double repeated[9];
    statistics_spectral_kernel(u,repeated,true,2); // Lazy recreation after teardown.
    for(int c=0;c<9;++c) near(repeated[c],local[c],"statistics after workspace recreation");
    release_statistics_workspace();
    for (int c=0; c<3; ++c) cudaCheck(cudaFree(device[c]), "free");
    cudaCheck(cudaStreamDestroy(compute_stream), "destroy stream");
    if (RANK == 0) printf("Statistics analytic tests passed (%d MPI ranks).\n", SIZE);
    MPI_Finalize();
}
