#ifndef HIT_STATISTICS_H
#define HIT_STATISTICS_H

/* Spatial averages over the complete periodic domain. */
typedef struct {
    double mean[3];
    double variance[3];
    double dissipation;
    double max_speed;
    double minimum[3], maximum[3]; // Signed physical velocity extrema.
    double integral_length;
    double turnover_time;
    double accumulated_turnovers;
    double forced_power; // <u'^2> summed over the actual forcing band
} flow_statistics;

typedef struct {
    bool initialized;
    double time, rate, turnovers;
} turnover_history;

typedef struct {
    bool initialized;
    double time, energy, input, dissipation;
    double cumulative_input, cumulative_dissipation;
    double initial_energy;
} budget_history;

/* These declarations follow vectorField and case_config_t in turH.h. */
int energy_spectrum_bins(void);
void energy_spectrum_kernel(vectorField u, double *local, int bins, bool components = false);
FILE *open_energy_spectrum(case_config_t *config);
void write_energy_spectrum(FILE *file, vectorField u, long long step, double time, bool components = false);
void collect_spectral_statistics(vectorField u, flow_statistics *stats, bool budget = false, int kf = 2);
void update_turnovers(flow_statistics *stats, double time, turnover_history *history);
FILE *open_energy_budget(case_config_t *config);
void write_energy_budget(FILE *file, long long step, double time, double forcing_coefficient,
                         const flow_statistics *stats, budget_history *history);
void collect_physical_statistics(vectorField physical, double *max_speed, double *minimum = NULL, double *maximum = NULL);
FILE *open_statistics(case_config_t *config);
void write_statistics(FILE *file, double time, double dt, const flow_statistics *stats);
void close_statistics(FILE *file);
// One shared GPU scratch allocation per rank/device; release before shutdown.
void prepare_statistics_workspace(bool scalar, int bins, bool components);
void release_statistics_workspace(void);
void statistics_spectral_kernel(vectorField u, double *local, bool budget = false, int kf = 2);
double statistics_max_speed_kernel(vectorField physical, double *minimum = NULL, double *maximum = NULL);

#endif
