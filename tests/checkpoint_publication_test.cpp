// Exercise the production publication helper, including inode lifetime and
// preservation of the last valid restart before a replacement is published.
#include "turH.h"
#include "checkpoint_output.h"
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <cassert>

static void require(bool ok) {if(!ok) {fprintf(stderr,"Publication assertion failed\n");MPI_Abort(MPI_COMM_WORLD,2);}}
static std::string read(const std::string &p) {std::ifstream f(p);std::string s;f>>s;return s;}
static void capture(const checkpoint_targets &t,const char *text) {
    prepare_checkpoint_output(t);std::ofstream f(std::string(t.filename)+".tmp");f<<text;f.close();require(bool(f));
}
int main(int argc,char **argv) {
    MPI_Init(&argc,&argv);require(argc==3);
    std::string folder=argv[1],mode=argv[2];checkpoint_targets t={};
    snprintf(t.filename,sizeof(t.filename),"%s/restart.h5",folder.c_str());t.replace=1;
    snprintf(t.snapshot,sizeof(t.snapshot),"%s/snapshot.00000006.h5",folder.c_str());
    capture(t,"step6");publish_checkpoint_output(t);
    struct stat a,b;require(!stat(t.filename,&a) && !stat(t.snapshot,&b));
    require(a.st_dev==b.st_dev && a.st_ino==b.st_ino && a.st_nlink==2);
    if(mode=="snapshot-collision") {capture(t,"DO_NOT_PUBLISH");return 4;}
    t.snapshot[0]=0;capture(t,"step8");publish_checkpoint_output(t);
    require(read(folder+"/snapshot.00000006.h5")=="step6" && read(t.filename)=="step8");
    require(!stat((folder+"/snapshot.00000006.h5").c_str(),&a) && a.st_nlink==1);
    const int old=open(t.filename,O_RDONLY);require(old>=0);
    capture(t,"step10");publish_checkpoint_output(t);
    require(!fstat(old,&a) && a.st_nlink==0);close(old);
    capture(t,"unpublished");require(read(t.filename)=="step10");
    if(mode=="temporary-collision") {prepare_checkpoint_output(t);return 5;}
    require(!unlink((std::string(t.filename)+".tmp").c_str()));
    require(read(folder+"/snapshot.00000006.h5")=="step6");
    printf("CHECKPOINT_PUBLICATION_PASSED\n");MPI_Finalize();return 0;
}
