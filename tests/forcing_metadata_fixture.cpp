// Create malformed copies of generated checkpoints for restart negative tests.
// This helper never edits the input file or stored regression ground truth.
#include <hdf5.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
#include <limits>
#include <string>
static void require(bool ok,const char *what) {if(!ok){fprintf(stderr,"fixture: %s\n",what);std::exit(2);}}
int main(int argc,char **argv) {
    require(argc==4,"usage: forcing_metadata_fixture INPUT OUTPUT ACTION");
    require(std::strcmp(argv[1],argv[2])!=0,"input/output must differ");
    {std::ifstream input(argv[1],std::ios::binary);std::ofstream output(argv[2],std::ios::binary|std::ios::trunc);require(bool(input)&&bool(output),"open copy");output<<input.rdbuf();require(bool(output),"copy checkpoint");}
    hid_t file=H5Fopen(argv[2],H5F_ACC_RDWR,H5P_DEFAULT);require(file>=0,"open copied checkpoint");
    const std::string action=argv[3];
    if(action=="legacy") {require(H5Ldelete(file,"forcing_metadata",H5P_DEFAULT)>=0,"remove metadata");H5Fclose(file);return 0;}
    if(action=="bad-viscosity") {
        hid_t dataset=H5Dopen2(file,"nu",H5P_DEFAULT);double value=0;require(dataset>=0 && H5Dread(dataset,H5T_NATIVE_DOUBLE,H5S_ALL,H5S_ALL,H5P_DEFAULT,&value)>=0,"read nu");value*=2;
        require(H5Dwrite(dataset,H5T_NATIVE_DOUBLE,H5S_ALL,H5S_ALL,H5P_DEFAULT,&value)>=0,"write nu");H5Dclose(dataset);H5Fclose(file);return 0;
    }
    hid_t dataset=H5Dopen2(file,"forcing_metadata",H5P_DEFAULT);require(dataset>=0,"open metadata");
    hid_t old=H5Dget_type(dataset);const size_t bytes=H5Tget_size(old);std::vector<unsigned char> data(bytes*2,0);
    require(H5Dread(dataset,old,H5S_ALL,H5S_ALL,H5P_DEFAULT,data.data())>=0,"read metadata");H5Dclose(dataset);
    hid_t type=H5Tcreate(H5T_COMPOUND,bytes);require(type>=0,"create fixture type");
    for(int i=0;i<H5Tget_nmembers(old);++i) {
        char *name=H5Tget_member_name(old,i);hid_t member=H5Tget_member_type(old,i);size_t offset=H5Tget_member_offset(old,i);
        if(action=="missing-seed" && !std::strcmp(name,"seed")) {H5Tclose(member);H5free_memory(name);continue;}
        if(action=="wrong-seed-type" && !std::strcmp(name,"seed")) {H5Tclose(member);member=H5Tcopy(H5T_NATIVE_DOUBLE);}
        if(action=="short-budget" && !std::strcmp(name,"budget")) {H5Tclose(member);hsize_t count=7;member=H5Tarray_create2(H5T_NATIVE_DOUBLE,1,&count);}
        require(H5Tinsert(type,name,offset,member)>=0,"insert member");H5Tclose(member);H5free_memory(name);
    }
    if(action=="bad-version" || action=="bad-history-flag") {
        const char *name=action=="bad-version" ? "version" : "budget_initialized";const int i=H5Tget_member_index(old,name);require(i>=0,"find flag");const int value=2;std::memcpy(data.data()+H5Tget_member_offset(old,i),&value,sizeof(value));
    }
    if(action=="nan-history") {const int i=H5Tget_member_index(old,"budget");const double value=std::numeric_limits<double>::quiet_NaN();std::memcpy(data.data()+H5Tget_member_offset(old,i),&value,sizeof(value));}
    require(H5Ldelete(file,"forcing_metadata",H5P_DEFAULT)>=0,"replace metadata");
    hid_t space;
    if(action=="array-records") {hsize_t count=2;space=H5Screate_simple(1,&count,NULL);std::memcpy(data.data()+bytes,data.data(),bytes);}
    else space=H5Screate(H5S_SCALAR);
    dataset=H5Dcreate2(file,"forcing_metadata",type,space,H5P_DEFAULT,H5P_DEFAULT,H5P_DEFAULT);require(dataset>=0,"create fixture metadata");
    require(H5Dwrite(dataset,type,H5S_ALL,H5S_ALL,H5P_DEFAULT,data.data())>=0,"write fixture metadata");
    H5Dclose(dataset);H5Sclose(space);H5Tclose(type);H5Tclose(old);H5Fclose(file);return 0;
}
