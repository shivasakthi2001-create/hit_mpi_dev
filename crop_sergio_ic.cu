// Spectral R2C input -> spectral R2C output; no FFT is performed.
// Layout: [kx][ky][2*kz real/imag], unnormalized forward coefficients.
#include <cuda_runtime.h>
#include <cufft.h>
#include <hdf5.h>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_OK(x) do { cudaError_t e=(x); if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); } while(0)
#define H5_OK(x) do { if((x)<0) throw std::runtime_error("HDF5 call failed"); } while(0)

static std::vector<float> read_field(const std::string& file, int n) {
    const size_t count=(size_t)n*n*(n+2);
    std::vector<float> a(count);
    hid_t f=H5Fopen(file.c_str(),H5F_ACC_RDONLY,H5P_DEFAULT);
    if(f<0) throw std::runtime_error("Cannot open "+file);
    hid_t d=H5Dopen2(f,"u",H5P_DEFAULT);
    if(d<0){H5Fclose(f); throw std::runtime_error("Dataset u missing in "+file);}
    hid_t s=H5Dget_space(d);
    hsize_t dims[3];
    if(H5Sget_simple_extent_ndims(s)!=3){H5Sclose(s);H5Dclose(d);H5Fclose(f);throw std::runtime_error("u is not 3D");}
    H5Sget_simple_extent_dims(s,dims,nullptr);
    if(dims[0]!=(hsize_t)n || dims[1]!=(hsize_t)n || dims[2]!=(hsize_t)(n+2)){
        H5Sclose(s);H5Dclose(d);H5Fclose(f);
        throw std::runtime_error("Unexpected dimensions in "+file);
    }
    H5_OK(H5Dread(d,H5T_NATIVE_FLOAT,H5S_ALL,H5S_ALL,H5P_DEFAULT,a.data()));
    H5Sclose(s); H5Dclose(d); H5Fclose(f);
    return a;
}

static void write_field(const std::string& file,const std::vector<float>& a,int n){
    hsize_t dims[3]={(hsize_t)n,(hsize_t)n,(hsize_t)(n+2)};
    hid_t f=H5Fcreate(file.c_str(),H5F_ACC_EXCL,H5P_DEFAULT,H5P_DEFAULT);
    if(f<0) throw std::runtime_error("Cannot create "+file);
    hid_t s=H5Screate_simple(3,dims,nullptr);
    hid_t d=H5Dcreate2(f,"u",H5T_IEEE_F32LE,s,H5P_DEFAULT,H5P_DEFAULT,H5P_DEFAULT);
    if(d<0){H5Sclose(s);H5Fclose(f);throw std::runtime_error("Cannot create dataset u");}
    H5_OK(H5Dwrite(d,H5T_NATIVE_FLOAT,H5S_ALL,H5S_ALL,H5P_DEFAULT,a.data()));
    H5Dclose(d); H5Sclose(s); H5Fclose(f);
}

__device__ __forceinline__ int signed_k(int i,int n){return (i<n/2)?i:i-n;}

__global__ void copy_low_modes(const cufftComplex* src,cufftComplex* dst,int ns,int nt,float scale){
    const int ntz=nt/2+1;
    const size_t total=(size_t)nt*nt*ntz;
    const size_t q=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=total) return;
    const int kz=(int)(q%ntz);
    const size_t p=q/ntz;
    const int iy=(int)(p%nt), ix=(int)(p/nt);
    const int kx=signed_k(ix,nt), ky=signed_k(iy,nt);
    // Leave all target Nyquist modes zero.
    const int limit=(ns<nt?ns:nt)/2;
    if(abs(kx)>=limit || abs(ky)>=limit || kz>=limit) return;
    const int sx=(kx>=0)?kx:ns+kx;
    const int sy=(ky>=0)?ky:ns+ky;
    const int nsz=ns/2+1;
    const cufftComplex value=src[((size_t)sx*ns+sy)*nsz+kz];
    dst[q].x=value.x*scale;
    dst[q].y=value.y*scale;
}

static void convert_one(const std::string& in,const std::string& out,int ns,int nt){
    std::cout<<"Reading spectral coefficients: "<<in<<"\n";
    std::vector<float> hsrc=read_field(in,ns);
    for(int x=0;x<ns;++x) for(int y=0;y<ns;++y) for(int z=0;z<ns+2;++z){
        const float v=hsrc[((size_t)x*ns+y)*(ns+2)+z];
        if(!std::isfinite(v)) throw std::runtime_error("Nonfinite source coefficient");
        if(nt>=ns && (x==ns/2 || y==ns/2 || z>=ns) && v!=0)
            throw std::runtime_error("Upsampling/identity requires zero source Nyquist planes");
    }
    const size_t src_real=(size_t)ns*ns*(ns+2);
    const size_t tgt_complex=(size_t)nt*nt*(nt/2+1);
    float* dsrc=nullptr;
    cufftComplex* dspec=nullptr;
    try{
        CUDA_OK(cudaMalloc((void**)&dsrc,src_real*sizeof(float)));
        CUDA_OK(cudaMalloc((void**)&dspec,tgt_complex*sizeof(cufftComplex)));
        CUDA_OK(cudaMemcpy(dsrc,hsrc.data(),src_real*sizeof(float),cudaMemcpyHostToDevice));
        std::vector<float>().swap(hsrc);
        CUDA_OK(cudaMemset(dspec,0,tgt_complex*sizeof(cufftComplex)));
        const int threads=256;
        const int blocks=(int)((tgt_complex+threads-1)/threads);
        // Preserve Fourier-series amplitudes: F_target/N_target^3 = F_source/N_source^3.
        const double ratio=(double)nt/ns;
        const float scale=(float)(ratio*ratio*ratio);
        copy_low_modes<<<blocks,threads>>>((const cufftComplex*)dsrc,dspec,ns,nt,scale);
        CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> hout(2*tgt_complex);
        CUDA_OK(cudaMemcpy(hout.data(),dspec,hout.size()*sizeof(float),cudaMemcpyDeviceToHost));
        std::cout<<"Writing spectral coefficients: "<<out<<" scale="<<scale<<"\n";
        write_field(out,hout,nt);
        cudaFree(dsrc); cudaFree(dspec);
    }catch(...){
        if(dsrc) cudaFree(dsrc);
        if(dspec) cudaFree(dspec);
        throw;
    }
}

int main(int argc,char** argv){
    try{
        if(argc!=9){
            std::cerr<<"Usage: "<<argv[0]<<" NS NT inU inV inW outU outV outW\n";
            return 1;
        }
        const int ns=std::stoi(argv[1]), nt=std::stoi(argv[2]);
        if(ns<=0||nt<=0||ns%2||nt%2) throw std::runtime_error("NS and NT must be even and positive");
        // Refuse existing output files before writing any component.
        for(int i=6;i<9;++i){
            std::ifstream existing(argv[i],std::ios::binary);
            if(existing.good()) throw std::runtime_error("Output already exists: "+std::string(argv[i]));
            for(int j=6;j<i;++j)
                if(std::string(argv[i])==argv[j]) throw std::runtime_error("Output paths must be distinct");
        }
        CUDA_OK(cudaSetDevice(0));
        cudaDeviceProp p{}; CUDA_OK(cudaGetDeviceProperties(&p,0));
        std::cout<<"GPU: "<<p.name<<"\n";
        convert_one(argv[3],argv[6],ns,nt);
        convert_one(argv[4],argv[7],ns,nt);
        convert_one(argv[5],argv[8],ns,nt);
        std::cout<<"Finished successfully\n";
        return 0;
    }catch(const std::exception& e){
        std::cerr<<"ERROR: "<<e.what()<<"\n";
        return 1;
    }
}
