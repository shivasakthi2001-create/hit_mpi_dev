#ifndef HIT_FORCING_RUNTIME_H
#define HIT_FORCING_RUNTIME_H
#include <hdf5.h>
// Include after turH.h. This plain record is also captured with asynchronous
// checkpoint commands; it contains values, not pointers to live histories.
struct forcing_record {
    // version=1 schema; method: 0 negative damping, 1 Alvelius; symmetry:
    // 0 legacy FFT repair, 1 direct plane repair. Selectors are stored as ints.
    int version, method, enabled, random_seed, symmetry, forcing_kf;
    // Resolved key, even for a RANDOM selector: continuing must reuse this key.
    unsigned long long seed;
    double energy_in, k_max, k_peak, sigma;
    int budget_initialized, turnover_initialized;
    // Fixed slot order is documented at forcing_capture_histories; these are
    // sampled/trapezoidal history values and have no mutable RNG state.
    double budget[8], turnover[3];
};
void forcing_configure(config_t *config);
void forcing_capture_histories(const budget_history *,const turnover_history *);
void forcing_restore_histories(budget_history *,turnover_history *);
forcing_record forcing_snapshot();
void forcing_write_metadata(hid_t file,const forcing_record &record);
void forcing_read_metadata(const char *filename);
bool forcing_restart_viscosity(double saved_nu);
void forcing_provenance(const case_config_t *config,const char *restart);
#endif
