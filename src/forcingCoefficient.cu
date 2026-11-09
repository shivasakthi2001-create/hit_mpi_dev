// Legacy negative-damping coefficient and velocity-extrema kernels. The runtime
// controller selects this scalar Cf path or the separate additive Alvelius force.
#include "turH_cuda.h"

extern int SMCOUNT;

//__device__ unsigned int retirementCount = 0;

__device__ static float atomicMax(float* address, float val)
{
    int* address_as_i = (int*) address;
    int old = *address_as_i, assumed;
    do {
        assumed = old;
        old = ::atomicCAS(address_as_i, assumed,
            __float_as_int(::fmaxf(val, __int_as_float(assumed))));
    } while (assumed != old);
    return __int_as_float(old);
}

#define UMAX_BLK (128)
#define UMAX_GRD (70)

static __global__ void calcUmaxKernel(const float2 * __restrict data, const float2 *uy, const float2 *uz, float * __restrict temp, const int elements)
{
  __shared__ float scratch[UMAX_BLK];
  int index;
  float2 max={0.f,0.f};
  //const int stride = UMAX_BLK*gridDim.x;
  if (blockIdx.y == 3) {
    // Speed and signed component extrema share this physical-field pass.
    __shared__ float extrema[7][UMAX_BLK];
    float values[7]={0,-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY};
    const double norm = 1.0 / ((double)N*N*N);
    const size_t points = (size_t)elements / NZ * N;
    for (size_t q=threadIdx.x+blockIdx.x*UMAX_BLK; q<points; q+=(size_t)UMAX_BLK*UMAX_GRD) {
      const size_t h = (q/N)*(2*NZ)+q%N;
      const double v[3]={((const float *)data)[h]*norm, ((const float *)uy)[h]*norm, ((const float *)uz)[h]*norm};
      values[0]=fmaxf(values[0],(float)sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]));
      for(int c=0;c<3;++c) {
        values[1+c]=fmaxf(values[1+c],(float)-v[c]);
        values[4+c]=fmaxf(values[4+c],(float)v[c]);
      }
    }
    for(int c=0;c<7;++c) extrema[c][threadIdx.x]=values[c];
    __syncthreads();
    for(int offset=UMAX_BLK/2;offset>0;offset/=2) {
      if(threadIdx.x<offset) for(int c=0;c<7;++c)
        extrema[c][threadIdx.x]=fmaxf(extrema[c][threadIdx.x],extrema[c][threadIdx.x+offset]);
      __syncthreads();
    }
    if(threadIdx.x==0) for(int c=0;c<7;++c) atomicMax(&temp[3+c],extrema[c][0]);
    return;
  } else {
  data += blockIdx.y*elements;
  for(index=threadIdx.x+blockIdx.x*UMAX_BLK; index<elements; index+=UMAX_BLK*UMAX_GRD)
  {
    float2 val  = data[index];
    if(val.x<0.f) val.x = -val.x;
    if(val.y<0.f) val.y = -val.y;
    if(val.x>max.x) max.x = val.x;
    if(val.y>max.y) max.y = val.y;
  }
  }
  if(max.y > max.x) max.x = max.y;
  scratch[threadIdx.x] = max.x;
  __syncthreads();
  for(int offset=UMAX_BLK/2; offset>0; offset/=2)
  {
    if(threadIdx.x<offset){
      float val=scratch[threadIdx.x+offset];
      if(val>max.x){
        max.x = val;
        scratch[threadIdx.x] = val;
      }
    }
    __syncthreads();
  }
  if(threadIdx.x==0) atomicMax(&temp[blockIdx.y],scratch[0]);
}

#if 0
static __global__ void calcUmaxKernel(const float * __restrict x, const float * __restrict y, const float * __restrict z, float * __restrict temp, const int elements)
{
  //__shared__ int me;
  __shared__ float scratch[3][UMAX_BLK];
  int index;
  float max_x=0.f, max_y=0.f, max_z=0.f;
  //me = 0; __syncthreads();
  for(index=threadIdx.x+blockIdx.x*UMAX_BLK; index<elements; index+=UMAX_BLK*UMAX_GRD)
  {
    float val_x = x[index];
    float val_y = y[index];
    float val_z = z[index];

    val_x = val_x > 0 ? val_x : -val_x;
    val_y = val_y > 0 ? val_y : -val_y;
    val_z = val_z > 0 ? val_z : -val_z;

    if(val_x>max_x) max_x = val_x;
    if(val_y>max_y) max_y = val_y;
    if(val_z>max_z) max_z = val_z;
    //if(index == 3381025 && (max_y/((float)N*(float)N*(float)N))>4.63f) { me = 1; printf("max_x = %g val_x = %g \n",max_y/((float)N*(float)N*(float)N),val_y/((float)N*(float)N*(float)N)); }
  }
  scratch[0][threadIdx.x] = max_x;
  scratch[1][threadIdx.x] = max_y;
  scratch[2][threadIdx.x] = max_z;
  __syncthreads();
#if 1
  for(int offset=UMAX_BLK/2; offset>0; offset/=2)
  {
    if(threadIdx.x<offset){
      scratch[0][threadIdx.x] = scratch[0][threadIdx.x+offset] > scratch[0][threadIdx.x] ? scratch[0][threadIdx.x+offset] : scratch[0][threadIdx.x];
      scratch[1][threadIdx.x] = scratch[1][threadIdx.x+offset] > scratch[1][threadIdx.x] ? scratch[1][threadIdx.x+offset] : scratch[1][threadIdx.x];
      scratch[2][threadIdx.x] = scratch[2][threadIdx.x+offset] > scratch[2][threadIdx.x] ? scratch[2][threadIdx.x+offset] : scratch[2][threadIdx.x];
    }
    __syncthreads();
  }
  if(threadIdx.x==0){
    atomicMax(&temp[0],scratch[0][0]); 
    atomicMax(&temp[1],scratch[1][0]); 
    atomicMax(&temp[2],scratch[2][0]);
  }
}
#endif
#if 0
  if(threadIdx.x<64){
    float val_x = scratch[0][threadIdx.x+64];
    float val_y = scratch[1][threadIdx.x+64];
    float val_z = scratch[2][threadIdx.x+64];    
    if(val_x>max_x) max_x = val_x;
    if(val_y>max_y) max_y = val_y;
    if(val_z>max_z) max_z = val_z;
    scratch[0][threadIdx.x] = max_x;
    scratch[1][threadIdx.x] = max_y;
    scratch[2][threadIdx.x] = max_z;
  }
  __syncthreads();
  if(threadIdx.x<32){
    float val_x = scratch[0][threadIdx.x+32];
    float val_y = scratch[1][threadIdx.x+32];
    float val_z = scratch[2][threadIdx.x+32];
    if(val_x>max_x) max_x = val_x;
    if(val_y>max_y) max_y = val_y;
    if(val_z>max_z) max_z = val_z;
    scratch[0][threadIdx.x] = max_x;
    scratch[1][threadIdx.x] = max_y;
    scratch[2][threadIdx.x] = max_z;
  }
  __syncthreads();
  if(threadIdx.x<16){
    float val_x = scratch[0][threadIdx.x+16];
    float val_y = scratch[1][threadIdx.x+16];
    float val_z = scratch[2][threadIdx.x+16];
    if(val_x>max_x) max_x = val_x;
    if(val_y>max_y) max_y = val_y;
    if(val_z>max_z) max_z = val_z;
    scratch[0][threadIdx.x] = max_x;
    scratch[1][threadIdx.x] = max_y;
    scratch[2][threadIdx.x] = max_z;
  }
  __syncthreads();
  if(threadIdx.x<8){
    float val_x = scratch[0][threadIdx.x+8];
    float val_y = scratch[1][threadIdx.x+8];
    float val_z = scratch[2][threadIdx.x+8];
    if(val_x>max_x) max_x = val_x;
    if(val_y>max_y) max_y = val_y;
    if(val_z>max_z) max_z = val_z;
    scratch[0][threadIdx.x] = max_x;
    scratch[1][threadIdx.x] = max_y;
    scratch[2][threadIdx.x] = max_z;
  }
  __syncthreads();
  if(threadIdx.x<4){
    float val_x = scratch[0][threadIdx.x+4];
    float val_y = scratch[1][threadIdx.x+4];
    float val_z = scratch[2][threadIdx.x+4];
    if(val_x>max_x) max_x = val_x;
    if(val_y>max_y) max_y = val_y;
    if(val_z>max_z) max_z = val_z;
    scratch[0][threadIdx.x] = max_x;
    scratch[1][threadIdx.x] = max_y;
    scratch[2][threadIdx.x] = max_z;
  }
  __syncthreads();
  if(threadIdx.x<2){
    float val_x = scratch[0][threadIdx.x+2];
    float val_y = scratch[1][threadIdx.x+2];
    float val_z = scratch[2][threadIdx.x+2];
    if(val_x>max_x) max_x = val_x;
    if(val_y>max_y) max_y = val_y;
    if(val_z>max_z) max_z = val_z;
    scratch[0][threadIdx.x] = max_x;
    scratch[1][threadIdx.x] = max_y;
    scratch[2][threadIdx.x] = max_z;
  }
  __syncthreads();
  if(threadIdx.x<1){
    float val_x = scratch[0][threadIdx.x+1];
    float val_y = scratch[1][threadIdx.x+1];
    float val_z = scratch[2][threadIdx.x+1];
    if(val_x>max_x) max_x = val_x;
    if(val_y>max_y) max_y = val_y;
    if(val_z>max_z) max_z = val_z;
    //int out_idx = blockIdx.x;
    atomicMax(&temp[0],max_x); //out_idx += UMAX_BLK;
    atomicMax(&temp[1],max_y); //out_idx += UMAX_BLK;
    atomicMax(&temp[2],max_z);
  }
}
#endif
#if 0
  __syncthreads();
  __shared__ bool amLast;
  __threadfence();
  if(threadIdx.x==0){
    unsigned int ticket = atomicInc(&retirementCount, UMAX_BLK);
    amLast = (ticket == UMAX_BLK-1);
    //if(me==1) printf("block: %d, ticket: %d, amLast: %d, max_y: %g \n",blockIdx.x,ticket,amLast,max_y/((float)N*(float)N*(float)N));
  }
  __syncthreads();
  if(amLast){
    int idx = threadIdx.x;
    scratch[0][threadIdx.x] = temp[idx]; idx += UMAX_BLK;
    scratch[1][threadIdx.x] = temp[idx]; idx += UMAX_BLK;
    scratch[2][threadIdx.x] = temp[idx]; 

  __syncthreads();
  if(threadIdx.x<64){
    float val_x = scratch[0][threadIdx.x+64];
    float val_y = scratch[1][threadIdx.x+64];
    float val_z = scratch[2][threadIdx.x+64];
    if(val_x>max_x) max_x = val_x;
    if(val_y>max_y) max_y = val_y;
    if(val_z>max_z) max_z = val_z;
    scratch[0][threadIdx.x] = max_x;
    scratch[1][threadIdx.x] = max_y;
    scratch[2][threadIdx.x] = max_z;
  }
  __syncthreads();
  if(threadIdx.x<32){
    float val_x = scratch[0][threadIdx.x+32];
    float val_y = scratch[1][threadIdx.x+32];
    float val_z = scratch[2][threadIdx.x+32];
    if(val_x>max_x) max_x = val_x;
    if(val_y>max_y) max_y = val_y;
    if(val_z>max_z) max_z = val_z;
    scratch[0][threadIdx.x] = max_x;
    scratch[1][threadIdx.x] = max_y;
    scratch[2][threadIdx.x] = max_z;
  }
  __syncthreads();
  if(threadIdx.x<16){
    float val_x = scratch[0][threadIdx.x+16];
    float val_y = scratch[1][threadIdx.x+16];
    float val_z = scratch[2][threadIdx.x+16];
    if(val_x>max_x) max_x = val_x;
    if(val_y>max_y) max_y = val_y;
    if(val_z>max_z) max_z = val_z;
    scratch[0][threadIdx.x] = max_x;
    scratch[1][threadIdx.x] = max_y;
    scratch[2][threadIdx.x] = max_z;
  }
  __syncthreads();
  if(threadIdx.x<8){
    float val_x = scratch[0][threadIdx.x+8];
    float val_y = scratch[1][threadIdx.x+8];
    float val_z = scratch[2][threadIdx.x+8];
    if(val_x>max_x) max_x = val_x;
    if(val_y>max_y) max_y = val_y;
    if(val_z>max_z) max_z = val_z;
    scratch[0][threadIdx.x] = max_x;
    scratch[1][threadIdx.x] = max_y;
    scratch[2][threadIdx.x] = max_z;
  }
  __syncthreads();
  if(threadIdx.x<4){
    float val_x = scratch[0][threadIdx.x+4];
    float val_y = scratch[1][threadIdx.x+4];
    float val_z = scratch[2][threadIdx.x+4];
    if(val_x>max_x) max_x = val_x;
    if(val_y>max_y) max_y = val_y;
    if(val_z>max_z) max_z = val_z;
    scratch[0][threadIdx.x] = max_x;
    scratch[1][threadIdx.x] = max_y;
    scratch[2][threadIdx.x] = max_z;
  }
  __syncthreads();
  if(threadIdx.x<2){
    float val_x = scratch[0][threadIdx.x+2];
    float val_y = scratch[1][threadIdx.x+2];
    float val_z = scratch[2][threadIdx.x+2];
    if(val_x>max_x) max_x = val_x;
    if(val_y>max_y) max_y = val_y;
    if(val_z>max_z) max_z = val_z;
    scratch[0][threadIdx.x] = max_x;
    scratch[1][threadIdx.x] = max_y;
    scratch[2][threadIdx.x] = max_z;
  }
  __syncthreads();
  if(threadIdx.x<1){
    float val_x = scratch[0][threadIdx.x+1];
    float val_y = scratch[1][threadIdx.x+1];
    float val_z = scratch[2][threadIdx.x+1];
    if(val_x>max_x) max_x = val_x;
    if(val_y>max_y) max_y = val_y;
    if(val_z>max_z) max_z = val_z;
    temp[0] = max_x;
    temp[1] = max_y;
    temp[2] = max_z;
    retirementCount = 0;

//        float N3=(float)N*N*N;
//    printf("%g %g %g \n",max_x/N3, max_y/N3, max_z/N3);
  }
  }//if amLast
}
#endif
#endif

// Specialized k_f=2 float sum retained for the old-method regression. Its
// three-entry x stencil requires slabs at least three entries wide; caclCf
// chooses the general globally indexed path for narrower slabs/larger bands.
static __global__ void calcEnergyShellKernel2(float2* ux,float2* uy,float2* uz,float2* t,int ks,int IGLOBAL,int NXSIZE)
{
    __shared__ float scratch[2][3][3];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tz = threadIdx.z;
    scratch[tz][ty][tx] = 0.f;
    int i = tx-1;
    int j = ty-1;
    int k = tz;
    if(tx==0) i = NXSIZE - 1;
    if(ty==0) j = NY - 1;
    int ig = i + IGLOBAL;
    float k1=(ig)<NX/2 ? (float)(ig) : (float)(ig)-(float)NX ;
    float k2=j<NY/2 ? (float)j : (float)j-(float)NY ;
    float k3=(float)k;
    float kk=k1*k1+k2*k2+k3*k3;
    float N3=(float)N*(float)N*(float)N;
    int h = i*NY*NZ+j*NZ+k;

    float2 u1,u2,u3;
    float E1=0.0f,E2=0.0f,E3=0.0f;

    if(kk<ks*ks){
      u1=ux[h];
      u2=uy[h];
      u3=uz[h];
      u1.x=u1.x/N3;
      u2.x=u2.x/N3;
      u3.x=u3.x/N3;
      u1.y=u1.y/N3;
      u2.y=u2.y/N3;
      u3.y=u3.y/N3;
      E1=(u1.x*u1.x+u1.y*u1.y);
      E2=(u2.x*u2.x+u2.y*u2.y);
      E3=(u3.x*u3.x+u3.y*u3.y);
    }
    float factor = 2.0f;
    if(k==0) factor = 1.0f;
    if(ig+j+k == 0) factor = 0.0f;
    scratch[tz][ty][tx] = factor*(E1+E2+E3);
    __syncthreads();
    if(tz==0) scratch[0][ty][tx] += scratch[1][ty][tx];
    __syncthreads();
    if(ty==0) scratch[tz][0][tx] += scratch[tz][1][tx] + scratch[tz][2][tx];
    __syncthreads();
    if(tx==0) scratch[tz][ty][0] += scratch[tz][ty][1] + scratch[tz][ty][2];
    __syncthreads();
    if(tx==0&&ty==0&&tz==0) t[0].x = scratch[0][0][0];
}

// Sum only the compact candidate cube, mapping global modes to their MPI slab.
// AUX supplies at most 256 double partial sums; no allocation is needed here.
static __global__ void forcedBandEnergy(vectorField u, double *partial, int kf,
                                        int iglobal, int nxsize) {
    __shared__ double sums[256];
    const int width=2*kf-1;
    const size_t candidates=(size_t)width*width*kf;
    const double norm=1.0/((double)N*N*N);
    double energy=0.0;
    for(size_t p=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
        p<candidates; p+=(size_t)gridDim.x*blockDim.x) {
        const int kz=p%kf;
        const int ky=(int)((p/kf)%width)-(kf-1);
        const int kx=(int)(p/((size_t)kf*width))-(kf-1);
        const int kk=kx*kx+ky*ky+kz*kz;
        const int gx=kx<0 ? NX+kx : kx;
        if(kk==0 || kk>=kf*kf || gx<iglobal || gx>=iglobal+nxsize) continue;
        const int gy=ky<0 ? NY+ky : ky;
        const size_t h=((size_t)(gx-iglobal)*NY+gy)*NZ+kz;
        const float2 values[3]={u.x[h],u.y[h],u.z[h]};
        const double weight=(kz==0 || kz==N/2) ? 1.0 : 2.0;
        for(int c=0;c<3;++c) {
            const double re=values[c].x*norm, im=values[c].y*norm;
            energy+=weight*(re*re+im*im);
        }
    }
    sums[threadIdx.x]=energy;
    __syncthreads();
    for(int stride=128;stride;stride/=2) {
        if(threadIdx.x<stride) sums[threadIdx.x]+=sums[threadIdx.x+stride];
        __syncthreads();
    }
    if(threadIdx.x==0) partial[blockIdx.x]=sums[0];
}

static __global__ void finishForcedBandEnergy(double *partial, int blocks) {
    if(threadIdx.x==0) {
        double energy=0.0;
        for(int b=0;b<blocks;++b) energy+=partial[b];
        // The existing MPI reduction and coefficient use float precision.
        ((float*)partial)[0]=(float)energy;
    }
}

static __global__ void calcEnergyShellKernel(float2* ux,float2* uy,float2* uz,float2* t,int ks,int IGLOBAL,int NXSIZE)
{
	

        int ind  = blockIdx.x * blockDim.x + threadIdx.x;


        int  k = ind%NZ;
        int  i = ind/(NZ*NY);
        int  j = ind/NZ-i*NY;


	float k1,k2,k3;
	float kk;

	float N3=(float)N*(float)N*(float)N;

	
	int h=i*NY*NZ+j*NZ+k;

//	if (i<NXSIZE && j<NY && k<NZ)
        if( ind < (NXSIZE*NY*NZ) )
	{

	// X indices		
	k1=(i+IGLOBAL)<NX/2 ? (float)(i+IGLOBAL) : (float)(i+IGLOBAL)-(float)NX ;

	// Y indice
	k2=j<NY/2 ? (float)j : (float)j-(float)NY ;
	
	// Z indices
	k3=(float)k;

	// Wave numbers

	kk=k1*k1+k2*k2+k3*k3;

	float e1,e2;

	if(kk<ks*ks){		

	// Read {u1,u2,u3}	
	
	float2 u1=ux[h];
	float2 u2=uy[h];
	float2 u3=uz[h];


	u1.x=u1.x/N3;
	u2.x=u2.x/N3;
	u3.x=u3.x/N3;

	u1.y=u1.y/N3;
	u2.y=u2.y/N3;
	u3.y=u3.y/N3;

	float E1=(u1.x*u1.x+u1.y*u1.y);
	float E2=(u2.x*u2.x+u2.y*u2.y);	
	float E3=(u3.x*u3.x+u3.y*u3.y);

	e1=2.0f*(E1+E2+E3);	
	e2=0.0f;

	}else{
	
	e1=0.0f;
	e2=0.0f;
	
	}


	if(k==0){
	e1*=1.0f/2.0f;	
	e2*=1.0f/2.0f;
	}
	
	if(h==0){
	e1=0.0f;
	e2=0.0f;
	}

        //if(e1>0.0f) printf("e[%d][%d][%d] (%d) = %g\n",i,j,k,h,e1);

	t[h].x=e1;
	t[h].y=e2;

	}
}

static dim3 threadsPerBlock;
static dim3 blocksPerGrid;

void calc_Umax2(vectorField u, float* temp, bool collect_speed)
{
  int elements=NXSIZE*NY*NZ;
  blocksPerGrid.x = UMAX_GRD;//SMCOUNT*8;
  blocksPerGrid.y = collect_speed ? 4 : 3;

  //printf("elements = %d \n",elements);
  calcUmaxKernel<<<blocksPerGrid,UMAX_BLK,0,compute_stream>>>(u.x,u.y,u.z,temp,elements);
  kernelCheck(RET,"calcUmaxKernel",1);
}

void calc_energy_shell(vectorField u,float2* t,int ks)
{

        int elements = NXSIZE*NY*NZ;

        // Operate over N*N*(N/2+1) matrix
        threadsPerBlock.x=THREADSPERBLOCK_NU;

        blocksPerGrid.x=(elements+threadsPerBlock.x-1)/threadsPerBlock.x;


	calcEnergyShellKernel<<<blocksPerGrid,threadsPerBlock,0,compute_stream>>>(u.x,u.y,u.z,t,ks,IGLOBAL,NXSIZE);
	kernelCheck(RET,"rk_initstep",1);
		
	return;

}

static void calc_energy_shell2(vectorField u,float2* t,int ks)
{

        threadsPerBlock.x=3;
        threadsPerBlock.y=3;
        threadsPerBlock.z=2;

        blocksPerGrid.y=1;
        blocksPerGrid.x=1;

        calcEnergyShellKernel2<<<blocksPerGrid,threadsPerBlock,0,compute_stream>>>(u.x,u.y,u.z,t,ks,IGLOBAL,NXSIZE);
        kernelCheck(RET,"calcEng2",1);

        return;

}


// Q_f=sum_band RFFT_weight*|u_hat/N^3|^2=2*K_f, excluding the mean.
// Cf=energy_in/Q_f makes instantaneous negative-damping production Cf*Q_f
// equal the shared target. The compact partial sums reuse the caller AUX array.
float caclCf(vectorField u,float2* t,int kf, case_config_t *config)
{
    float energy_loc,energy;
    // Retain the original arithmetic/reduction order for the production default.
    // Its three-point local x stencil is unique only for slabs at least 3 wide.
    if(kf==2 && NXSIZE>=3) {
        calc_energy_shell2(u,t,kf);
    } else {
        const size_t candidates=(size_t)(2*kf-1)*(2*kf-1)*kf;
        const int blocks=(int)((candidates+255)/256<256 ? (candidates+255)/256 : 256);
        forcedBandEnergy<<<blocks,256,0,compute_stream>>>(u,(double*)t,kf,IGLOBAL,NXSIZE);
        kernelCheck(RET,"forcedBandEnergy",1);
        finishForcedBandEnergy<<<1,1,0,compute_stream>>>((double*)t,blocks);
        kernelCheck(RET,"finishForcedBandEnergy",1);
    }
    cudaCheck(cudaMemcpyAsync(&energy_loc,t,sizeof(float),cudaMemcpyDeviceToHost,compute_stream),"forcing energy D2H");
    cudaCheck(cudaStreamSynchronize(compute_stream),"forcing energy ready");
    // Only owned modes enter each local sum; all compute ranks need the same
    // global growth coefficient, including ranks with no forced modes.
    reduceSUM(&energy_loc,&energy);
    const float Cf=ENERGY_IN/energy;
    if(!isfinite(energy) || energy<=0.0f || !isfinite(Cf) || Cf<=0.0f) {
        if(RANK==0) fprintf(stderr,"ERROR: forcing band 0 < |k| < %d has zero, nonfinite, or unrepresentable energy/coefficient (energy=%g). Simulation aborted.\n",kf,energy);
        MPI_Abort(MPI_COMM_WORLD,1);
    }
    return Cf;
}
