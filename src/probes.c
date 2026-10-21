#include "turH.h"
#include <array>
#include <vector>
#include <string>
#include <stdint.h>
#include <errno.h>
#include <string.h>
#include <sys/stat.h>

struct probe_recorder {
    int order;
    probe_position *positions_device = NULL;
    double *partial_device = NULL;
    std::array<probe_position,HIT_PROBE_COUNT> positions;
    std::array<double,3*HIT_PROBE_COUNT> local, global;
    double shift[3] = {0,0,0};
    bool pending = false;
    hid_t file = -1, velocity = -1, time = -1, step = -1, dt = -1, shifts = -1;
    hsize_t samples = 0;
    long long last_step = -1;
    double last_time = -1.0;
};

static void probe_error(const char *message) {
    fprintf(stderr,"rank %d: Probes: %s\n",RANK,message);
    MPI_Abort(MPI_COMM_WORLD,1);
    abort();
}
static hid_t checked(hid_t result, const char *message) {
    if (result < 0) probe_error(message);
    return result;
}
static void generate_positions(probe_recorder *r) {
    // One point per 8x8x4 cell. Separate deterministic RNG, independent of genDelta.
    uint32_t state = 1729;
    int p = 0;
    for (int x=0;x<8;++x) for (int y=0;y<8;++y) for (int z=0;z<4;++z) {
        double point[3];
        const int cell[3] = {x,y,z}, cells[3] = {8,8,4};
        for (int c=0;c<3;++c) {
            state ^= state << 13; state ^= state >> 17; state ^= state << 5;
            const double offset = 0.4*((state>>8)/16777216.0-0.5);
            point[c] = (cell[c]+0.5+offset)*(2.0*acos(-1.0)/cells[c]);
        }
        r->positions[p++] = {point[0],point[1],point[2]};
    }
}
static void int_attribute(hid_t file,const char *name,int value) {
    const hid_t space=checked(H5Screate(H5S_SCALAR),"attribute space");
    const hid_t attr=checked(H5Acreate2(file,name,H5T_STD_I32LE,space,H5P_DEFAULT,H5P_DEFAULT),"attribute create");
    checked(H5Awrite(attr,H5T_NATIVE_INT,&value),"attribute write");
    checked(H5Aclose(attr),"attribute close"); checked(H5Sclose(space),"attribute space close");
}
static int read_int_attribute(hid_t file,const char *name) {
    int value;
    hid_t attr=checked(H5Aopen(file,name,H5P_DEFAULT),"missing probe metadata");
    checked(H5Aread(attr,H5T_NATIVE_INT,&value),"read probe metadata");
    checked(H5Aclose(attr),"attribute close"); return value;
}
static void text_attribute(hid_t file,const char *name,const char *value) {
    hid_t space=checked(H5Screate(H5S_SCALAR),"text attribute space");
    hid_t type=checked(H5Tcopy(H5T_C_S1),"text attribute type");
    checked(H5Tset_size(type,strlen(value)+1),"text attribute size");
    hid_t attr=checked(H5Acreate2(file,name,type,space,H5P_DEFAULT,H5P_DEFAULT),"text attribute create");
    checked(H5Awrite(attr,type,value),"text attribute write");
    checked(H5Aclose(attr),"text attribute close"); checked(H5Tclose(type),"text type close"); checked(H5Sclose(space),"text space close");
}
static hid_t series(hid_t file,const char *name,hid_t type,std::vector<hsize_t> shape) {
    std::vector<hsize_t> maximum=shape, chunk=shape;
    maximum[0]=H5S_UNLIMITED; chunk[0]=1;
    hid_t space=checked(H5Screate_simple((int)shape.size(),shape.data(),maximum.data()),"series space");
    hid_t props=checked(H5Pcreate(H5P_DATASET_CREATE),"series properties");
    checked(H5Pset_chunk(props,(int)shape.size(),chunk.data()),"series chunks");
    hid_t dataset=checked(H5Dcreate2(file,name,type,space,H5P_DEFAULT,props,H5P_DEFAULT),"series create");
    checked(H5Pclose(props),"series properties close"); checked(H5Sclose(space),"series space close");
    return dataset;
}
static std::vector<hsize_t> dimensions(hid_t dataset) {
    hid_t space=checked(H5Dget_space(dataset),"read series shape");
    int rank=H5Sget_simple_extent_ndims(space);
    if(rank<1) probe_error("invalid probe dataset rank");
    std::vector<hsize_t> dims(rank);
    checked(H5Sget_simple_extent_dims(space,dims.data(),NULL),"read dimensions");
    checked(H5Sclose(space),"shape close"); return dims;
}
static void append(hid_t dataset,hid_t type,const void *data,std::vector<hsize_t> shape,hsize_t row) {
    shape[0]=row+1;
    checked(H5Dset_extent(dataset,shape.data()),"extend probe dataset");
    hid_t file_space=checked(H5Dget_space(dataset),"probe write space");
    std::vector<hsize_t> start(shape.size(),0),count=shape;
    start[0]=row; count[0]=1;
    checked(H5Sselect_hyperslab(file_space,H5S_SELECT_SET,start.data(),NULL,count.data(),NULL),"probe row selection");
    hid_t memory_space=checked(H5Screate_simple((int)count.size(),count.data(),NULL),"probe memory space");
    checked(H5Dwrite(dataset,type,memory_space,file_space,H5P_DEFAULT,data),"probe data write");
    checked(H5Sclose(memory_space),"memory space close"); checked(H5Sclose(file_space),"file space close");
}
static void last_value(hid_t dataset,hid_t type,void *value,hsize_t row) {
    hid_t space=checked(H5Dget_space(dataset),"last sample space");
    const hsize_t one=1;
    checked(H5Sselect_hyperslab(space,H5S_SELECT_SET,&row,NULL,&one,NULL),"last sample select");
    hid_t mem=checked(H5Screate_simple(1,&one,NULL),"last sample memory");
    checked(H5Dread(dataset,type,mem,space,H5P_DEFAULT,value),"last sample read");
    checked(H5Sclose(mem),"last memory close"); checked(H5Sclose(space),"last space close");
}
static void open_probe_file(probe_recorder *r,const char *filename) {
    const std::string path(filename);
    for(size_t i=1;i<path.size();++i)
        if(path[i]=='/' && mkdir(path.substr(0,i).c_str(),0777)!=0 && errno!=EEXIST)
            probe_error("cannot create output directory");
    struct stat info;
    bool exists=stat(filename,&info)==0;
    if(!exists && errno!=ENOENT) probe_error("cannot inspect probe output path");
    if(!exists) {
        r->file=checked(H5Fcreate(filename,H5F_ACC_EXCL,H5P_DEFAULT,H5P_DEFAULT),"create probe file");
        int_attribute(r->file,"format_version",1);
        int_attribute(r->file,"grid_size",N);
        int_attribute(r->file,"probe_count",HIT_PROBE_COUNT);
        int_attribute(r->file,"interpolation_order",r->order);
        int_attribute(r->file,"coordinate_seed",1729);
        text_attribute(r->file,"coordinates","fixed Eulerian x,y,z in [0,2*pi); periodic domain");
        text_attribute(r->file,"velocity_components","u,v,w; nondimensional; normalized physical velocity");
        text_attribute(r->file,"sampling","before each step, first nonlinear evaluation; time and dt are nonuniform");
        text_attribute(r->file,"interpolation","periodic tensor-product Lagrange; evaluate shifted field at position-Delta");
        hsize_t shape[2]={HIT_PROBE_COUNT,3};
        hid_t space=checked(H5Screate_simple(2,shape,NULL),"positions space");
        hid_t dataset=checked(H5Dcreate2(r->file,"positions",H5T_IEEE_F64LE,space,H5P_DEFAULT,H5P_DEFAULT,H5P_DEFAULT),"positions dataset");
        std::array<double,3*HIT_PROBE_COUNT> coordinates;
        for(int p=0;p<HIT_PROBE_COUNT;++p) {
            coordinates[3*p]=r->positions[p].x; coordinates[3*p+1]=r->positions[p].y; coordinates[3*p+2]=r->positions[p].z;
        }
        checked(H5Dwrite(dataset,H5T_NATIVE_DOUBLE,H5S_ALL,H5S_ALL,H5P_DEFAULT,coordinates.data()),"positions write");
        checked(H5Dclose(dataset),"positions close"); checked(H5Sclose(space),"positions space close");
        r->velocity=series(r->file,"velocity",H5T_IEEE_F32LE,{0,HIT_PROBE_COUNT,3});
        r->time=series(r->file,"time",H5T_IEEE_F64LE,{0});
        r->dt=series(r->file,"dt",H5T_IEEE_F64LE,{0});
        r->step=series(r->file,"step",H5T_STD_I64LE,{0});
        r->shifts=series(r->file,"phase_shift",H5T_IEEE_F64LE,{0,3});
    } else {
        r->file=checked(H5Fopen(filename,H5F_ACC_RDWR,H5P_DEFAULT),"open existing probe file");
        if(read_int_attribute(r->file,"format_version")!=1 || read_int_attribute(r->file,"grid_size")!=N ||
           read_int_attribute(r->file,"probe_count")!=HIT_PROBE_COUNT || read_int_attribute(r->file,"interpolation_order")!=r->order ||
           read_int_attribute(r->file,"coordinate_seed")!=1729)
            probe_error("existing probe file has incompatible settings; choose a new probes.file");
        hid_t coords=checked(H5Dopen2(r->file,"positions",H5P_DEFAULT),"open positions");
        if(dimensions(coords)!=std::vector<hsize_t>({HIT_PROBE_COUNT,3})) probe_error("invalid probe positions shape");
        std::array<double,3*HIT_PROBE_COUNT> stored;
        checked(H5Dread(coords,H5T_NATIVE_DOUBLE,H5S_ALL,H5S_ALL,H5P_DEFAULT,stored.data()),"read stored positions");
        checked(H5Dclose(coords),"close stored positions");
        for(int p=0;p<HIT_PROBE_COUNT;++p)
            if(stored[3*p]!=r->positions[p].x || stored[3*p+1]!=r->positions[p].y || stored[3*p+2]!=r->positions[p].z)
                probe_error("existing probe coordinates differ; choose a new probes.file");
        r->velocity=checked(H5Dopen2(r->file,"velocity",H5P_DEFAULT),"open velocity");
        r->time=checked(H5Dopen2(r->file,"time",H5P_DEFAULT),"open time");
        r->step=checked(H5Dopen2(r->file,"step",H5P_DEFAULT),"open step");
        r->dt=checked(H5Dopen2(r->file,"dt",H5P_DEFAULT),"open dt");
        r->shifts=checked(H5Dopen2(r->file,"phase_shift",H5P_DEFAULT),"open phase shift");
        auto v=dimensions(r->velocity);
        if(v.size()!=3 || v[1]!=HIT_PROBE_COUNT || v[2]!=3) probe_error("invalid velocity shape");
        r->samples=v[0];
        for(hid_t dataset : {r->time,r->step,r->dt})
            if(dimensions(dataset)!=std::vector<hsize_t>({r->samples})) probe_error("incomplete probe file: sample counts differ");
        if(dimensions(r->shifts)!=std::vector<hsize_t>({r->samples,3})) probe_error("incomplete phase shift dataset");
        if(r->samples) {
            last_value(r->time,H5T_NATIVE_DOUBLE,&r->last_time,r->samples-1);
            last_value(r->step,H5T_NATIVE_LLONG,&r->last_step,r->samples-1);
        }
    }
    checked(H5Fflush(r->file,H5F_SCOPE_LOCAL),"flush probe metadata");
}

probe_recorder *open_probes(const case_config_t *config) {
    if(!config->probes_enabled) return NULL;
    if(config->probe_order!=4 && config->probe_order!=6 && config->probe_order!=8)
        probe_error("interpolation_order must be 4, 6 or 8");
    if(N<config->probe_order) probe_error("grid smaller than interpolation stencil");
    if(!config->probe_file || !config->probe_file[0]) probe_error("probes.file must name an HDF5 file");
    probe_recorder *r=new probe_recorder;
    r->order=config->probe_order;
    generate_positions(r);
    cudaCheck(cudaMalloc((void **)&r->positions_device,sizeof(probe_position)*HIT_PROBE_COUNT),"probe positions allocation");
    cudaCheck(cudaMalloc((void **)&r->partial_device,sizeof(double)*3*HIT_PROBE_COUNT),"probe values allocation");
    cudaCheck(cudaMemcpy(r->positions_device,r->positions.data(),sizeof(probe_position)*HIT_PROBE_COUNT,cudaMemcpyHostToDevice),"probe positions copy");
    if(RANK==0) open_probe_file(r,config->probe_file);
    return r;
}
void sample_probes(vectorField physical,const float *shift,probe_recorder *r) {
    if(!r) return;
    if(r->pending) probe_error("probe sample was not written before the next sample");
    sample_probes_kernel(physical,r->positions_device,HIT_PROBE_COUNT,shift,r->order,r->partial_device);
    cudaCheck(cudaMemcpyAsync(r->local.data(),r->partial_device,sizeof(double)*3*HIT_PROBE_COUNT,cudaMemcpyDeviceToHost,compute_stream),"probe samples copy");
    cudaCheck(cudaStreamSynchronize(compute_stream),"probe samples completion");
    mpiCheck(MPI_Reduce(r->local.data(),r->global.data(),3*HIT_PROBE_COUNT,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD),"probe stencil reduction");
    for(int c=0;c<3;++c) r->shift[c]=shift[c];
    r->pending=true;
}
void write_probes(probe_recorder *r,int step,double time,double dt) {
    if(!r) return;
    if(!r->pending) probe_error("no physical probe sample available for this step");
    if(RANK==0) {
        if(!isfinite(time) || !isfinite(dt) || dt<=0 || step<=r->last_step || time<=r->last_time)
            probe_error("nonfinite or nonincreasing sample time/step; use a new file for a fresh run");
        std::array<float,3*HIT_PROBE_COUNT> velocities;
        for(int i=0;i<3*HIT_PROBE_COUNT;++i) {
            velocities[i]=(float)r->global[i];
            if(!isfinite(velocities[i])) probe_error("nonfinite probe velocity");
        }
        const long long step64=step;
        append(r->velocity,H5T_NATIVE_FLOAT,velocities.data(),{0,HIT_PROBE_COUNT,3},r->samples);
        append(r->time,H5T_NATIVE_DOUBLE,&time,{0},r->samples);
        append(r->dt,H5T_NATIVE_DOUBLE,&dt,{0},r->samples);
        append(r->step,H5T_NATIVE_LLONG,&step64,{0},r->samples);
        append(r->shifts,H5T_NATIVE_DOUBLE,r->shift,{0,3},r->samples);
        checked(H5Fflush(r->file,H5F_SCOPE_LOCAL),"flush probe sample");
        ++r->samples; r->last_step=step64; r->last_time=time;
    }
    r->pending=false;
}
void close_probes(probe_recorder *r) {
    if(!r) return;
    if(r->pending) probe_error("unwritten final probe sample");
    if(RANK==0) {
        for(hid_t dataset : {r->velocity,r->time,r->step,r->dt,r->shifts}) checked(H5Dclose(dataset),"close probe dataset");
        checked(H5Fclose(r->file),"close probe file");
    }
    cudaCheck(cudaFree(r->partial_device),"free probe values");
    cudaCheck(cudaFree(r->positions_device),"free probe positions");
    delete r;
}
