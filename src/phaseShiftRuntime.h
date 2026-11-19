#ifndef HIT_PHASE_SHIFT_RUNTIME_H
#define HIT_PHASE_SHIFT_RUNTIME_H
// Value-only state travels with the existing asynchronous checkpoint snapshot.
struct phase_shift_record {int version,varying,random_seed;unsigned long long seed;};
void phase_shift_configure(config_t *cfg);
phase_shift_record phase_shift_snapshot();
void phase_shift_write_metadata(hid_t file,const phase_shift_record &record);
// Return true for legacy or changed controls: reset sampled experiment histories.
bool phase_shift_read_metadata(const char *filename);
void phase_shift_provenance(FILE *file);
#endif
