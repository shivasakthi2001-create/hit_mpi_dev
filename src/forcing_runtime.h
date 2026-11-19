#ifndef HIT_FORCING_RUNTIME_H
#define HIT_FORCING_RUNTIME_H
#include <stdint.h>
#include <hdf5.h>
#include "phaseShiftRuntime.h"
// Solver-facing forcing lifecycle and restart interface. Include after turH.h,
// which supplies vectorField, case_config_t and sampled-history declarations.
// Plain values are snapshotted with asynchronous checkpoints; no live pointers.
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
    phase_shift_record phase; // captured with the velocity for CPU writers
};
// Startup: parse on compute ranks, reconcile a parent record if restarting,
// then write provenance and create selected resources after velocity loading.
void forcing_configure(config_t *cfg);
bool forcing_is_alvelius();
bool forcing_direct_symmetry();
void forcing_start(vectorField u);
// Per accepted full step: generate once, add to each fresh unshifted RK RHS,
// and check completion before accepting the step. dt includes endpoint clipping.
void forcing_generate(vectorField u, unsigned long long step, double dt, bool budget);
void forcing_add(vectorField rhs);
unsigned int *forcing_velocity_status();
void forcing_complete(unsigned long long step);
// Returns the global sampled force-only estimator, including its quadratic term.
double forcing_sample_power();
void forcing_stop();
// Persist/restore sampled energy and turnover totals for exact full restarts.
void forcing_capture_histories(const budget_history *, const turnover_history *);
void forcing_restore_histories(budget_history *, turnover_history *);
forcing_record forcing_snapshot();
void forcing_write_metadata(hid_t file, const forcing_record &record);
void forcing_read_metadata(const char *filename);
bool forcing_restart_viscosity(double saved_nu);
void forcing_provenance(const case_config_t *config,const char *restart);
// Plane-only real-field symmetry: repair fresh/periodic fields, but inspect
// full checkpoints without rewriting their saved velocity coefficients.
#include "symmetry.h"
#endif
