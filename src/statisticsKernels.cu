
#include "turH_cuda.h"

static __global__ void calcEkernel(float2* ux,float2* uy,float2* uz,float2* t,int IGLOBAL,int NXSIZE)
{
	

        int ind  = blockIdx.x * blockDim.x + threadIdx.x;


        int  k = ind%NZ;
        int  i = ind/(NZ*NY);
        int  j = ind/NZ-i*NY;

	
	float N3=(float)N*(float)N*(float)N;

	int h=i*NY*NZ+j*NZ+k;

//	if(i<NXSIZE &&  j<NY && k<NZ )
        if( ind < (NXSIZE*NY*NZ) )
	{

	// Read {u1,u2,u3}	
	
	float2 u1=ux[h];
	float2 u2=uy[h];
	float2 u3=uz[h];


	// Normalize velocities

	u1.x/=N3;
	u1.y/=N3;

	
	u2.x/=N3;
	u2.y/=N3;
	
	
	u3.x/=N3;
	u3.y/=N3;
	
	float2 energy;

	if(k==0){
	energy.x=u1.x*u1.x+u2.x*u2.x+u3.x*u3.x;
	energy.y=u1.y*u1.y+u2.y*u2.y+u3.y*u3.y;
	}else{
	energy.x=2.0f*(u1.x*u1.x+u2.x*u2.x+u3.x*u3.x);
	energy.y=2.0f*(u1.y*u1.y+u2.y*u2.y+u3.y*u3.y);	
	};	

	energy.x*=0.5f;
	energy.y*=0.5f;	


	// write
	
	t[h]=energy;

	}
	
	
	
}

static __global__ void calcDkernel(float2* ux,float2* uy,float2* uz,float2* t,float Reynolds,int IGLOBAL,int NXSIZE)
{
	
        int ind  = blockIdx.x * blockDim.x + threadIdx.x;

        int  k = ind%NZ;
        int  i = ind/(NZ*NY);
        int  j = ind/NZ-i*NY;
	
	float N3=(float)N*(float)N*(float)N;

	int h=i*NY*NZ+j*NZ+k;

//	if(i<NXSIZE &&  j<NY && k<NZ )
        if( ind < (NXSIZE*NY*NZ) )
	{

	// Read {u1,u2,u3}	
	
	float2 u1=ux[h];
	float2 u2=uy[h];
	float2 u3=uz[h];
	
	float k1;
	float k2;
	float k3;

	// X indices		
	k1=(i+IGLOBAL)<NX/2 ? (float)(i+IGLOBAL) : (float)(i+IGLOBAL)-(float)NX ;

	// Y indice
	
	k2=j<NY/2 ? (float)j : (float)j-(float)NY;
	
	// Z indices
	k3=(float)k;

	float kk=k1*k1+k2*k2+k3*k3;	


	// Normalize velocities

	u1.x/=N3;
	u1.y/=N3;

	
	u2.x/=N3;
	u2.y/=N3;
	
	
	u3.x/=N3;
	u3.y/=N3;
	
	float2 energy;

	if(k==0){
	energy.x=u1.x*u1.x+u2.x*u2.x+u3.x*u3.x;
	energy.y=u1.y*u1.y+u2.y*u2.y+u3.y*u3.y;
	}else{
	energy.x=2.0f*(u1.x*u1.x+u2.x*u2.x+u3.x*u3.x);
	energy.y=2.0f*(u1.y*u1.y+u2.y*u2.y+u3.y*u3.y);	
	}	

	energy.x=(kk/Reynolds)*energy.x;
	energy.y=(kk/Reynolds)*energy.y;

	// write
	
	t[h]=energy;

	}
	
	
	
}


static dim3 threadsPerBlock;
static dim3 blocksPerGrid;


extern void calc_E_kernel( vectorField u, float2* t)
{
         int elements = NXSIZE*NY*NZ;

        // Operate over N*N*(N/2+1) matrix
        threadsPerBlock.x=THREADSPERBLOCK_NU;

        blocksPerGrid.x=(elements+threadsPerBlock.x-1)/threadsPerBlock.x;

	
	calcEkernel<<<blocksPerGrid,threadsPerBlock,0,compute_stream>>>(u.x,u.y,u.z,t,IGLOBAL,NXSIZE);
	kernelCheck(RET,"MemInfo1_caca_2",1);	

	
	return;
}


extern void calc_D_kernel( vectorField u, float2* t)
{
         int elements = NXSIZE*NY*NZ;

        // Operate over N*N*(N/2+1) matrix
        threadsPerBlock.x=THREADSPERBLOCK_NU;

        blocksPerGrid.x=(elements+threadsPerBlock.x-1)/threadsPerBlock.x;

		
	calcDkernel<<<blocksPerGrid,threadsPerBlock,0,compute_stream>>>(u.x,u.y,u.z,t,REYNOLDS,IGLOBAL,NXSIZE);
	kernelCheck(RET,"MemInfo1_caca_2",1);	
	
	
	return;
}




// Bounded block count keeps diagnostics scratch memory independent of grid size.
static const int STATS_THREADS = 128;
static const int STATS_BLOCKS = 256;

static __global__ void spectralStatistics(vectorField u, double *partial,
                                         int nxsize, int iglobal, double reynolds, bool budget, int kf) {
    __shared__ double sums[9][STATS_THREADS];
    const int tid = threadIdx.x;
    double value[9] = {0.0};
    const double norm = 1.0 / ((double)N * N * N);
    for (size_t h = (size_t)blockIdx.x * blockDim.x + tid;
         h < (size_t)nxsize * NY * NZ; h += (size_t)gridDim.x * blockDim.x) {
        const int k = h % NZ;
        const int j = (h / NZ) % NY;
        const int i = h / (NY * NZ) + iglobal;
        const int kx = i < NX/2 ? i : i - NX;
        const int ky = j < NY/2 ? j : j - NY;
        const double kk = (double)kx*kx + (double)ky*ky + (double)k*k;
        const double weight = (k == 0 || (N % 2 == 0 && k == N/2)) ? 1.0 : 2.0;
        const float2 components[3] = {u.x[h], u.y[h], u.z[h]};
        for (int c = 0; c < 3; ++c) {
            const double re = components[c].x * norm;
            const double im = components[c].y * norm;
            if (i == 0 && j == 0 && k == 0) {
                value[c] += re;
            } else {
                const double power = weight * (re*re + im*im);
                value[3+c] += power;
                value[6] += kk * power / reynolds;
                value[7] += 0.5 * power / sqrt(kk);
                if (budget && kk < (double)kf*kf) value[8] += power;
            }
        }
    }
    for (int c = 0; c < 9; ++c) sums[c][tid] = value[c];
    __syncthreads();
    for (int stride = STATS_THREADS/2; stride; stride /= 2) {
        if (tid < stride)
            for (int c = 0; c < 9; ++c) sums[c][tid] += sums[c][tid+stride];
        __syncthreads();
    }
    if (tid == 0)
        for (int c = 0; c < 9; ++c) partial[9*blockIdx.x+c] = sums[c][0];
}

static __global__ void maximumSpeed(vectorField u, double *partial, int nxsize) {
    __shared__ double maximum[7][STATS_THREADS];
    const int tid = threadIdx.x;
    const double norm = 1.0 / ((double)N * N * N);
    double value[7] = {0,-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY};
    // Real CUFFT rows contain N values followed by padding; never sample padding.
    for (size_t q = (size_t)blockIdx.x * blockDim.x + tid;
         q < (size_t)nxsize * NY * N; q += (size_t)gridDim.x * blockDim.x) {
        const size_t h = (q / N) * (2*NZ) + q % N;
        const double x = ((const float *)u.x)[h] * norm;
        const double y = ((const float *)u.y)[h] * norm;
        const double z = ((const float *)u.z)[h] * norm;
        value[0] = fmax(value[0], x*x + y*y + z*z);
        const double v[3]={x,y,z};
        for(int c=0;c<3;++c) {value[1+c]=fmax(value[1+c],-v[c]);value[4+c]=fmax(value[4+c],v[c]);}
    }
    for(int c=0;c<7;++c) maximum[c][tid] = value[c];
    __syncthreads();
    for (int stride = STATS_THREADS/2; stride; stride /= 2) {
        if (tid < stride) for(int c=0;c<7;++c) maximum[c][tid] = fmax(maximum[c][tid], maximum[c][tid+stride]);
        __syncthreads();
    }
    if (tid == 0) for(int c=0;c<7;++c) partial[7*blockIdx.x+c] = maximum[c][0];
}

// Statistics calls are serialized on compute_stream and finish their copies
// before returning, so all diagnostics can share one per-rank scratch buffer.
static double *statistics_workspace = NULL;
static size_t statistics_workspace_capacity = 0;

void release_statistics_workspace(void) {
    if (statistics_workspace)
        cudaCheck(cudaFree(statistics_workspace), "statistics workspace free");
    statistics_workspace = NULL;
    statistics_workspace_capacity = 0;
}

static double *reserve_statistics_workspace(size_t bytes) {
    if (bytes > statistics_workspace_capacity) {
        release_statistics_workspace();
        cudaCheck(cudaMalloc((void **)&statistics_workspace, bytes), "statistics workspace allocation");
        statistics_workspace_capacity = bytes;
    }
    return statistics_workspace;
}

void prepare_statistics_workspace(bool scalar, int bins, bool components) {
    const size_t scalar_bytes = scalar ? 9*STATS_BLOCKS*sizeof(double) : 0;
    const size_t spectrum_bytes = bins > 0 ? (size_t)(STATS_BLOCKS+1)*bins*(components ? 3 : 1)*sizeof(double) : 0;
    reserve_statistics_workspace(scalar_bytes > spectrum_bytes ? scalar_bytes : spectrum_bytes);
}

void statistics_spectral_kernel(vectorField u, double *local, bool budget, int kf) {
    double host[9*STATS_BLOCKS];
    double *device = reserve_statistics_workspace(sizeof(host));
    spectralStatistics<<<STATS_BLOCKS, STATS_THREADS, 0, compute_stream>>>(u, device, NXSIZE, IGLOBAL, REYNOLDS, budget, kf);
    cudaCheck(cudaGetLastError(), "spectral statistics launch");
    cudaCheck(cudaStreamSynchronize(compute_stream), "spectral statistics completion");
    cudaCheck(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost), "spectral statistics copy");
    for (int c = 0; c < 9; ++c) {
        local[c] = 0.0;
        for (int block = 0; block < STATS_BLOCKS; ++block) local[c] += host[9*block+c];
    }
}

double statistics_max_speed_kernel(vectorField physical, double *minimum, double *maximum) {
    double host[7*STATS_BLOCKS];
    double *device = reserve_statistics_workspace(sizeof(host));
    maximumSpeed<<<STATS_BLOCKS, STATS_THREADS, 0, compute_stream>>>(physical, device, NXSIZE);
    cudaCheck(cudaGetLastError(), "maximum speed launch");
    cudaCheck(cudaStreamSynchronize(compute_stream), "maximum speed completion");
    cudaCheck(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost), "maximum speed copy");
    double result[7]={0,-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY};
    for (int block=0;block<STATS_BLOCKS;++block)
        for(int c=0;c<7;++c) result[c]=fmax(result[c],host[7*block+c]);
    for(int c=0;c<3;++c) {
        if(minimum) minimum[c]=-result[1+c];
        if(maximum) maximum[c]=result[4+c];
    }
    return sqrt(result[0]);
}

// Shared shell histograms avoid global atomics for every Fourier mode.
static __global__ void shellEnergy(vectorField u, double *partial, int bins,
                                    int nxsize, int iglobal, bool components) {
    extern __shared__ double shells[];
    const int count = bins * (components ? 3 : 1);
    for (int b = threadIdx.x; b < count; b += blockDim.x) shells[b] = 0.0;
    __syncthreads();
    const double norm = 1.0 / ((double)N * N * N);
    for (size_t h = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         h < (size_t)nxsize * NY * NZ; h += (size_t)gridDim.x * blockDim.x) {
        const int k = h % NZ;
        const int j = (h / NZ) % NY;
        const int i = h / (NY * NZ) + iglobal;
        const int kx = i < NX/2 ? i : i-NX;
        const int ky = j < NY/2 ? j : j-NY;
        const double kk = (double)kx*kx + (double)ky*ky + (double)k*k;
        if (kk == 0.0) continue; // Turbulent energy excludes the mean velocity.
        const int shell = (int)floor(sqrt(kk) + 0.5);
        const float2 values[3] = {u.x[h], u.y[h], u.z[h]};
        double power = 0.0;
        const double weight = (k == 0 || (N%2 == 0 && k == N/2)) ? 1.0 : 2.0;
        for (int c = 0; c < 3; ++c) {
            const double re = values[c].x * norm, im = values[c].y * norm;
            const double component_power = re*re + im*im;
            power += component_power;
            if (components) atomicAdd(&shells[c*bins+shell], 0.5*weight*component_power);
        }
        if (!components) atomicAdd(&shells[shell], 0.5 * weight * power);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < count; b += blockDim.x)
        partial[blockIdx.x*count+b] = shells[b];
}

static __global__ void sumShellBlocks(const double *partial, double *result, int bins) {
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= bins) return;
    double energy = 0.0;
    for (int block = 0; block < STATS_BLOCKS; ++block) energy += partial[block*bins+b];
    result[b] = energy;
}

void energy_spectrum_kernel(vectorField u, double *local, int bins, bool components) {
    const int count = bins * (components ? 3 : 1);
    const size_t bytes = (size_t)count * sizeof(double);
    double *device = reserve_statistics_workspace((STATS_BLOCKS+1)*bytes);
    shellEnergy<<<STATS_BLOCKS, STATS_THREADS, bytes, compute_stream>>>(u, device, bins, NXSIZE, IGLOBAL, components);
    cudaCheck(cudaGetLastError(), "spectrum histogram launch");
    double *result = device + STATS_BLOCKS*count;
    sumShellBlocks<<<(count+STATS_THREADS-1)/STATS_THREADS, STATS_THREADS, 0, compute_stream>>>(device, result, count);
    cudaCheck(cudaGetLastError(), "spectrum reduction launch");
    cudaCheck(cudaStreamSynchronize(compute_stream), "spectrum completion");
    cudaCheck(cudaMemcpy(local, result, bytes, cudaMemcpyDeviceToHost), "spectrum copy");
}
