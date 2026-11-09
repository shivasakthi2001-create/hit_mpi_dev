// Independent CPU reference for every supported N=32 cutoff, including modes
// on the strict boundary, all signs, slab boundaries, and a nonzero mean.
// Small-grid legacy regression: the independent CPU sum visits the full local
// spectrum, rather than reproducing either compact CUDA indexing scheme. This
// checks negative-damping normalization while Alvelius remains a separate path.
static void verify_forcing_cutoffs(vectorField u, vectorField work, vectorField rhs) {
    const size_t count=(size_t)NXSIZE*NY*NZ;
    const double n3=(double)N*N*N;
    std::vector<float2> input[3],output(count);
    float2 *device[3]={u.x,u.y,u.z};
    float2 *result[3]={work.x,work.y,work.z};
    for(int c=0;c<3;++c) {
        input[c].resize(count);
        for(size_t h=0;h<count;++h) {
            const int gx=h/(NY*NZ)+IGLOBAL, gy=(h/NZ)%NY, kz=h%NZ;
            input[c][h]=make_float2(n3*(1+(13*gx+7*gy+3*kz+c)%7)/16.0,
                                    n3*((5*gx+gy+kz+c)%5-2)/32.0);
        }
        cudaCheck(cudaMemcpy(device[c],input[c].data(),count*sizeof(float2),cudaMemcpyHostToDevice),"forcing fixture");
    }
    cudaCheck(cudaMemset(rhs.x,0,count*sizeof(float2)),"forcing rhs x");
    cudaCheck(cudaMemset(rhs.y,0,count*sizeof(float2)),"forcing rhs y");
    cudaCheck(cudaMemset(rhs.z,0,count*sizeof(float2)),"forcing rhs z");
    case_config_t config={};
    double max_coefficient_error=0.0,max_budget_error=0.0,max_rk_error=0.0;
    for(int kf=2;kf<=(int)floor(sqrt(2.0)*N/3.0);++kf) {
        double local=0.0,expected=0.0;
        for(size_t h=0;h<count;++h) {
            const int gx=h/(NY*NZ)+IGLOBAL, gy=(h/NZ)%NY, kz=h%NZ;
            const int kx=gx<N/2?gx:gx-N, ky=gy<N/2?gy:gy-N;
            const int kk=kx*kx+ky*ky+kz*kz;
            if(kk==0 || kk>=kf*kf) continue;
            const double weight=(kz==0 || kz==N/2)?1.0:2.0;
            for(int c=0;c<3;++c) {
                const double re=input[c][h].x/n3,im=input[c][h].y/n3;
                local+=weight*(re*re+im*im);
            }
        }
        MPI_Allreduce(&local,&expected,1,MPI_DOUBLE,MPI_SUM,COMPUTE_COMM);
        // The coefficient must inject the requested power for precisely this
        // discrete band, including boundary exclusions and FFT multiplicities.
        const float cf=caclCf(u,AUX,kf,&config);
        const double coefficient_error=fabs(cf/(ENERGY_IN/expected)-1.0);
        max_coefficient_error=fmax(max_coefficient_error,coefficient_error);
        require(coefficient_error<2.e-6,"forcing normalization differs from independent CPU band sum");
        flow_statistics stats={}; collect_spectral_statistics(u,&stats,true,kf);
        const double budget_error=fabs(cf*stats.forced_power-ENERGY_IN);
        max_budget_error=fmax(max_budget_error,budget_error);
        require(fabs(stats.forced_power-expected)<1.e-11*expected,"budget and forcing band differ");
        require(budget_error<2.e-6*ENERGY_IN,"forcing power does not equal ENERGY_IN");
        const float dt=.01f,coefficient=.7f,reynolds=100.0f;
        // A fixed nonzero Cf makes wrong mode membership visible even when a
        // large-band normalized coefficient would be too small to distinguish.
        RK3_step_1(u,work,rhs,reynolds,dt,coefficient,kf,0);
        cudaCheck(cudaStreamSynchronize(compute_stream),"forcing RK ready");
        for(int c=0;c<3;++c) {
            cudaCheck(cudaMemcpy(output.data(),result[c],count*sizeof(float2),cudaMemcpyDeviceToHost),"forcing RK output");
            for(size_t h=0;h<count;++h) {
                const int gx=h/(NY*NZ)+IGLOBAL,gy=(h/NZ)%NY,kz=h%NZ;
                const int kx=gx<N/2?gx:gx-N,ky=gy<N/2?gy:gy-N;
                const int kk=kx*kx+ky*ky+kz*kz;
                const double lap=-(double)kk/reynolds+((kk>0 && kk<kf*kf)?coefficient:0.0);
                const double factor=1.0+dt*(29.0/96.0)*lap;
                const double error=fmax(fabs(output[h].x-input[c][h].x*factor),fabs(output[h].y-input[c][h].y*factor))/n3;
                max_rk_error=fmax(max_rk_error,error);
                require(error<2.e-7,"RK forcing mode selection or cutoff boundary mismatch");
            }
        }
    }
    double local_errors[3]={max_coefficient_error,max_budget_error,max_rk_error},errors[3];
    MPI_Allreduce(local_errors,errors,3,MPI_DOUBLE,MPI_MAX,COMPUTE_COMM);
    if(RANK==0) printf("Forcing cutoffs 2..%d passed (%d ranks): max coefficient relative error %.9g, budget error %.9g, RK normalized error %.9g.\n",(int)floor(sqrt(2.0)*N/3.0),SIZE,errors[0],errors[1],errors[2]);
}
