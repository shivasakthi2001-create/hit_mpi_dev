#ifndef HIT_CHECKPOINT_OUTPUT_H
#define HIT_CHECKPOINT_OUTPUT_H

// One captured field can publish a rolling restart and an immutable snapshot.
struct checkpoint_targets {
    char filename[512];
    char snapshot[512];
    int replace;
};
void configure_checkpoint_output(config_t *,case_config_t *,const char *root);
checkpoint_targets checkpoint_output_targets(const case_config_t *,int step,
                                             bool restart_due,bool snapshot_due);
// Called by compute rank zero before capture; reserves a fresh .tmp file.
void prepare_checkpoint_output(const checkpoint_targets &);
// Called only after HDF5 close, by compute rank zero or writer rank zero.
// Existing restart data is never opened for writing: rename replaces its link.
void publish_checkpoint_output(const checkpoint_targets &);
#endif
