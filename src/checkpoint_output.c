#include "turH.h"
#include "checkpoint_output.h"
#include <cerrno>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

static std::string checkpoint_directory,rolling_file,snapshot_directory;
static void storage_fail(const char *message,const char *path="") {
    fprintf(stderr,"Checkpoint output error: %s %s (%s)\n",message,path,strerror(errno));
    MPI_Abort(MPI_COMM_WORLD,1);abort();
}
static config_setting_t *setting(config_setting_t *g,const char *key,int type) {
    config_setting_t *s=g ? config_setting_get_member(g,key) : NULL;
    if(s && config_setting_type(s)!=type) storage_fail("invalid configuration type",key);
    return s;
}
static int integer(config_setting_t *g,const char *key,int fallback) {
    config_setting_t *s=setting(g,key,CONFIG_TYPE_INT);return s ? config_setting_get_int(s) : fallback;
}
static int boolean(config_setting_t *g,const char *key,int fallback) {
    config_setting_t *s=setting(g,key,CONFIG_TYPE_BOOL);return s ? config_setting_get_bool(s) : fallback;
}
static const char *string_value(config_setting_t *g,const char *key,const char *fallback) {
    config_setting_t *s=setting(g,key,CONFIG_TYPE_STRING);return s ? config_setting_get_string(s) : fallback;
}
static config_setting_t *group(config_t *cfg,const char *key) {
    config_setting_t *g=config_lookup(cfg,key);
    if(g && config_setting_type(g)!=CONFIG_TYPE_GROUP) storage_fail("expected configuration group",key);
    return g;
}
void configure_checkpoint_output(config_t *cfg,case_config_t *c,const char *root) {
    config_setting_t *g=group(cfg,"application.checkpoints");
    config_setting_t *s=group(cfg,"application.snapshots");
    // Preserve old snapshots-as-checkpoints configs unless the new enabled flag
    // identifies an independent snapshot group. New configs use both groups.
    const bool legacy=s && !config_setting_get_member(s,"enabled");
    config_setting_t *restart=g ? g : legacy ? s : NULL;
    c->checkpoints_every=integer(restart,"every",legacy ? integer(s,"every",30) : 30);
    c->checkpoints_write_final=boolean(restart,"write_final",legacy ? boolean(s,"write_final",1) : 1);
    c->checkpoints_reduced=boolean(g,"reduced",0);
    c->checkpoints_overwrite=boolean(g,"overwrite",0);
    const char *directory=string_value(restart,"directory",legacy ? string_value(s,"directory",".") : ".");
    const char *file=string_value(g,"file",NULL);
    if(!directory[0] || !strcmp(directory,"-") || (file && (!file[0] || !strcmp(file,"-"))))
        storage_fail("invalid checkpoint output path");
    checkpoint_directory=resolve_output_path(root,directory);
    rolling_file=file ? resolve_output_path(root,file) : checkpoint_directory+"/restart.h5";
    c->checkpoint_directory=checkpoint_directory.c_str();
    c->checkpoint_file=rolling_file.c_str();
    c->snapshots_enabled=legacy ? 0 : boolean(s,"enabled",0);
    c->snapshots_every=legacy ? 0 : integer(s,"every",1000);
    const char *snapdir=legacy ? "raw/snapshots" : string_value(s,"directory","raw/snapshots");
    if(c->snapshots_enabled && (c->snapshots_every<=0 || !snapdir[0] || !strcmp(snapdir,"-")))
        storage_fail("snapshots require positive every and a directory");
    snapshot_directory=resolve_output_path(root,snapdir);
    c->snapshot_directory=snapshot_directory.c_str();
    // Catch accidental reuse of fixed diagnostic/final-field names before opening
    // anything. Hard-link publication separately prevents snapshot replacement.
    const char *others[]={c->statfile,c->probe_file,c->spectrum_file,c->budget_file,
        c->write_file,c->writeU,c->writeV,c->writeW,c->timing_file,c->restart_file};
    if(c->checkpoints_overwrite)
        for(const char *other:others) if(other && rolling_file==other)
            storage_fail("rolling restart collides with another output",other);
}
static void copy_path(char *out,size_t size,const std::string &path) {
    if(path.size()>=size) storage_fail("path too long",path.c_str());
    memcpy(out,path.c_str(),path.size()+1);
}
checkpoint_targets checkpoint_output_targets(const case_config_t *c,int step,bool restart_due,bool snapshot_due) {
    checkpoint_targets t={};char suffix[96];
    snprintf(suffix,sizeof(suffix),c->checkpoints_reduced ? ".%08d.reduced.h5" : ".%08d.h5",step);
    const std::string snapshot=std::string(c->snapshot_directory)+"/snapshot"+suffix;
    if(restart_due) {
        const std::string primary=c->checkpoints_overwrite ? c->checkpoint_file :
            std::string(c->checkpoint_directory)+"/checkpoint"+suffix;
        copy_path(t.filename,sizeof(t.filename),primary);t.replace=c->checkpoints_overwrite;
        if(snapshot_due) copy_path(t.snapshot,sizeof(t.snapshot),snapshot);
    } else if(snapshot_due) copy_path(t.filename,sizeof(t.filename),snapshot);
    else storage_fail("empty checkpoint request");
    if(t.snapshot[0] && !strcmp(t.filename,t.snapshot)) storage_fail("restart and snapshot names must differ");
    return t;
}
static bool exists(const char *path) {
    struct stat info;
    if(lstat(path,&info)==0) return true;
    if(errno!=ENOENT) storage_fail("cannot inspect path",path);
    return false;
}
void prepare_checkpoint_output(const checkpoint_targets &t) {
    ensure_output_parent(t.filename);
    if(exists(t.filename)) {
        struct stat info;
        if(!t.replace) storage_fail("output already exists",t.filename);
        if(lstat(t.filename,&info) || !S_ISREG(info.st_mode)) storage_fail("rolling target must be a regular file",t.filename);
    }
    if(t.snapshot[0]) {
        ensure_output_parent(t.snapshot);
        if(exists(t.snapshot)) storage_fail("snapshot already exists",t.snapshot);
        // Fail before capture if a shared write cannot be hard-linked.
        std::string a=t.filename,b=t.snapshot;struct stat x,y;
        const size_t ap=a.find_last_of('/'),bp=b.find_last_of('/');
        a=ap==std::string::npos ? "." : ap==0 ? "/" : a.substr(0,ap);
        b=bp==std::string::npos ? "." : bp==0 ? "/" : b.substr(0,bp);
        if(stat(a.c_str(),&x) || stat(b.c_str(),&y) || x.st_dev!=y.st_dev)
            storage_fail("coincident outputs require the same filesystem");
    }
    const std::string temporary=std::string(t.filename)+".tmp";
    const int fd=open(temporary.c_str(),O_WRONLY|O_CREAT|O_EXCL,0666);
    if(fd<0) storage_fail("cannot reserve fresh temporary file",temporary.c_str());
    if(close(fd)) storage_fail("cannot close temporary reservation",temporary.c_str());
}
void publish_checkpoint_output(const checkpoint_targets &t) {
    const std::string temporary=std::string(t.filename)+".tmp";
    // Link the completed new inode before replacing the rolling name. A failed
    // write/link leaves the previous restart untouched. Never truncate an inode
    // already referenced by an immutable snapshot.
    if(t.snapshot[0] && link(temporary.c_str(),t.snapshot)) storage_fail("cannot publish snapshot hard link",t.snapshot);
    if(t.replace) {
        if(rename(temporary.c_str(),t.filename)) storage_fail("cannot replace rolling restart",t.filename);
    } else {
        // link is exclusive, unlike rename, so a racing output cannot be lost.
        if(link(temporary.c_str(),t.filename)) storage_fail("cannot publish immutable field",t.filename);
        if(unlink(temporary.c_str())) storage_fail("cannot remove completed temporary link",temporary.c_str());
    }
}
