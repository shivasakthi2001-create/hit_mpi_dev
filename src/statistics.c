
#include "turH.h"


void calc_E( vectorField u, float2* t,float* E){


	calc_E_kernel(u,t);
		
	*E=sumElements2(t);



return;

}

void calc_D( vectorField u, float2* t,float* D){


	calc_D_kernel(u,t);

	*D=sumElements2(t);


	return;
}

#include <errno.h>
#include <string.h>
#include <sys/stat.h>
#include <string>
#include <vector>

static const char statistics_header[] =
    "time,tke,mean_dissipation,u_rms,vorticity_rms,kolmogorov_length,"
    "taylor_length,taylor_reynolds,kmax_eta,mean_u,mean_v,mean_w,"
    "variance_u,variance_v,variance_w,max_speed,dt,integral_length,turnover_time,accumulated_turnovers,min_u,max_u,min_v,max_v,min_w,max_w\n";

static void statistics_error(const char *message) {
    fprintf(stderr, "Statistics: %s\n", message);
    MPI_Abort(MPI_COMM_WORLD, 1);
    abort();
}

FILE *open_statistics(case_config_t *config) {
    if (config->stats_every <= 0 || RANK != 0) return NULL;
    if (!config->statfile || !config->statfile[0])
        statistics_error("application.statfile must name an output file");

    // Create missing parent directories, including nested output paths.
    const std::string path(config->statfile);
    for (size_t i = 1; i < path.size(); ++i) {
        if (path[i] == '/' && mkdir(path.substr(0, i).c_str(), 0777) != 0 && errno != EEXIST)
            statistics_error("cannot create statistics output directory");
    }
    FILE *file = fopen(config->statfile, "a+");
    if (!file) {
        fprintf(stderr, "Cannot open statistics file '%s': %s\n", config->statfile, strerror(errno));
        statistics_error("output file could not be opened");
    }
    rewind(file);
    char header[1024];
    if (fgets(header, sizeof(header), file)) {
        if (strcmp(header, statistics_header) != 0)
            statistics_error("existing file has a different format; choose a new application.statfile");
    } else if (ferror(file)) {
        statistics_error("cannot read statistics file header");
    } else {
        if (fputs(statistics_header, file) == EOF || fflush(file) != 0)
            statistics_error("cannot write statistics file header");
    }
    if (fseek(file, 0, SEEK_END) != 0) statistics_error("cannot seek statistics file");
    return file;
}

void collect_spectral_statistics(vectorField u, flow_statistics *stats, bool budget, int kf) {
    double local[9], global[9];
    // Fourier zero mode gives the mean. Nonzero modes give central variances
    // directly, avoiding subtraction of nearly equal large second moments.
    CHECK_CUDART(cudaDeviceSynchronize());
    statistics_spectral_kernel(u, local, budget, kf);
    mpiCheck(MPI_Allreduce(local, global, 9, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD),
             "statistics sums");
    for (int c = 0; c < 3; ++c) {
        stats->mean[c] = global[c];
        stats->variance[c] = global[3+c];
    }
    stats->dissipation = global[6];
    const double energy = 0.5 * (global[3] + global[4] + global[5]);
    stats->integral_length = energy > 0 ? 3.0*acos(-1.0)/4.0 * global[7]/energy : NAN;
    const double urms = sqrt(2.0*energy/3.0);
    stats->turnover_time = urms > 0 ? stats->integral_length/urms : NAN;
    stats->accumulated_turnovers = 0.0;
    stats->forced_power = global[8];

}

void collect_physical_statistics(vectorField physical, double *max_speed, double *minimum, double *maximum) {
    // Called by the nonlinear RHS once all velocity components are physical.
    // The kernel reads the phase-shifted grid and excludes CUFFT row padding.
    double lo[3], hi[3], local[7], global[7];
    local[0]=statistics_max_speed_kernel(physical,lo,hi);
    for(int c=0;c<3;++c) {local[1+c]=-lo[c]; local[4+c]=hi[c];}
    mpiCheck(MPI_Allreduce(local, global, 7, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD), "statistics velocity extrema");
    *max_speed=global[0];
    for(int c=0;c<3;++c) {
        if(minimum) minimum[c]=-global[1+c];
        if(maximum) maximum[c]=global[4+c];
    }
}

void write_statistics(FILE *file, double time, double dt, const flow_statistics *stats) {
    if (RANK != 0 || !file) return;
    const double energy = 0.5 * (stats->variance[0] + stats->variance[1] + stats->variance[2]);
    const double dissipation = stats->dissipation;
    const double u_rms = sqrt(2.0 * energy / 3.0);
    const double omega_rms = sqrt(REYNOLDS * dissipation);
    const double lambda = dissipation > 0.0 ? sqrt(15.0 * u_rms * u_rms / (REYNOLDS * dissipation)) : 0.0;
    const double eta = dissipation > 0.0 ? pow(REYNOLDS, -0.75) * pow(dissipation, -0.25) : 0.0;
    const double kmax = sqrt(2.0) * N / 3.0;
    if (fprintf(file,
                "%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,"
                "%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e\n",
                time, energy, dissipation, u_rms, omega_rms, eta, lambda,
                u_rms * lambda * REYNOLDS, kmax * eta,
                stats->mean[0], stats->mean[1], stats->mean[2],
                stats->variance[0], stats->variance[1], stats->variance[2],
                stats->max_speed, dt, stats->integral_length, stats->turnover_time,
                stats->accumulated_turnovers,
                stats->minimum[0], stats->maximum[0], stats->minimum[1], stats->maximum[1],
                stats->minimum[2], stats->maximum[2]) < 0 || fflush(file) != 0)
        statistics_error("cannot write statistics sample");
}

void close_statistics(FILE *file) {
    if (file && fclose(file) != 0) statistics_error("cannot close statistics file");
}

// Unit-width radial shells for the 2*pi periodic domain. Include every stored
// mode, even when a caller has not applied the solver's spherical dealiasing.
int energy_spectrum_bins(void) {
    return (int)floor(sqrt(3.0) * (N/2) + 0.5) + 1;
}

FILE *open_energy_spectrum(case_config_t *config) {
    if (!config->spectrum_enabled) return NULL;
    if (config->spectrum_every <= 0)
        statistics_error("application.energy_spectrum.every must be positive when enabled");
    if (!config->spectrum_file || !config->spectrum_file[0])
        statistics_error("application.energy_spectrum.file must name an output file");
    if (strcmp(config->spectrum_file, config->statfile ? config->statfile : "") == 0 ||
        strcmp(config->spectrum_file, config->probe_file ? config->probe_file : "") == 0)
        statistics_error("energy spectrum requires its own output file");
    if (RANK != 0) return NULL;
    const std::string path(config->spectrum_file);
    for (size_t i = 1; i < path.size(); ++i)
        if (path[i] == '/' && mkdir(path.substr(0, i).c_str(), 0777) != 0 && errno != EEXIST)
            statistics_error("cannot create energy spectrum output directory");
    // Exclusive creation protects previous spectra against accidental reruns.
    FILE *file = fopen(config->spectrum_file, "wx");
    if (!file) statistics_error("cannot create spectrum file (choose a new path if it already exists)");
    if (fprintf(file, "%s", config->spectrum_components ? "step,time,shell,energy,energy_u,energy_v,energy_w\n" : "step,time,shell,energy\n") < 0 || fflush(file) != 0)
        statistics_error("cannot write energy spectrum header");
    return file;
}

void write_energy_spectrum(FILE *file, vectorField u, long long step, double time, bool components) {
    const int bins = energy_spectrum_bins();
    const int count = bins * (components ? 3 : 1);
    std::vector<double> local(count), global(count);
    // Synchronize other solver streams before reading the current Fourier field.
    CHECK_CUDART(cudaDeviceSynchronize());
    energy_spectrum_kernel(u, local.data(), bins, components);
    mpiCheck(MPI_Reduce(local.data(), global.data(), count, MPI_DOUBLE, MPI_SUM, 0,
                        MPI_COMM_WORLD), "energy spectrum shells");
    if (RANK != 0) return;
    for (int shell = 0; shell < bins; ++shell) {
        int result;
        if (components) {
            const double eu=global[shell], ev=global[bins+shell], ew=global[2*bins+shell];
            result=fprintf(file, "%lld,%.17e,%d,%.17e,%.17e,%.17e,%.17e\n", step,time,shell,eu+ev+ew,eu,ev,ew);
        } else result=fprintf(file, "%lld,%.17e,%d,%.17e\n",step,time,shell,global[shell]);
        if (result < 0) statistics_error("cannot write energy spectrum sample");
    }
    if (fflush(file) != 0) statistics_error("cannot flush energy spectrum sample");
}

void update_turnovers(flow_statistics *stats, double time, turnover_history *history) {
    const double rate = stats->turnover_time > 0.0 ? 1.0/stats->turnover_time : 0.0;
    if (history->initialized) {
        if (time <= history->time) statistics_error("turnover sample times must increase");
        history->turnovers += 0.5*(history->rate+rate)*(time-history->time);
    }
    history->initialized = true;
    history->time = time; history->rate = rate;
    stats->accumulated_turnovers = history->turnovers;
}

FILE *open_energy_budget(case_config_t *config) {
    if (!config->budget_enabled) return NULL;
    if (config->budget_every <= 0) statistics_error("application.energy_budget.every must be positive when enabled");
    if (!config->budget_file || !config->budget_file[0]) statistics_error("energy budget file must name an output file");
    const char *other_files[] = {config->statfile,config->probe_file,config->spectrum_file};
    for (const char *other : other_files)
        if (other && strcmp(config->budget_file,other)==0) statistics_error("energy budget requires its own output file");
    if (RANK != 0) return NULL;
    const std::string path(config->budget_file);
    for (size_t i=1;i<path.size();++i)
        if (path[i]=='/' && mkdir(path.substr(0,i).c_str(),0777)!=0 && errno!=EEXIST)
            statistics_error("cannot create energy budget directory");
    FILE *file=fopen(config->budget_file,"wx");
    if (!file) statistics_error("cannot create energy budget file (choose a fresh path)");
    if (fprintf(file,"step,time,tke,power_input,dissipation,dk_dt,budget_residual,interval_dt,cumulative_input,cumulative_dissipation,cumulative_residual\n")<0 || fflush(file)!=0)
        statistics_error("cannot write energy budget header");
    return file;
}

void write_energy_budget(FILE *file, long long step, double time, double forcing_coefficient,
                         const flow_statistics *stats, budget_history *history) {
    if (RANK != 0) return;
    const double energy=0.5*(stats->variance[0]+stats->variance[1]+stats->variance[2]);
    const double input=forcing_coefficient*stats->forced_power;
    double interval=0.0, derivative=NAN, residual=NAN;
    if (history->initialized) {
        interval=time-history->time;
        if (interval<=0.0) statistics_error("budget sample times must increase");
        derivative=(energy-history->energy)/interval;
        const double mean_input=0.5*(input+history->input);
        const double mean_dissipation=0.5*(stats->dissipation+history->dissipation);
        residual=derivative-(mean_input-mean_dissipation);
        history->cumulative_input+=interval*mean_input;
        history->cumulative_dissipation+=interval*mean_dissipation;
    } else history->initial_energy=energy;
    history->initialized=true; history->time=time; history->energy=energy;
    history->input=input; history->dissipation=stats->dissipation;
    const double cumulative_residual=energy-history->initial_energy-history->cumulative_input+history->cumulative_dissipation;
    if (fprintf(file,"%lld,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e\n",
                step,time,energy,input,stats->dissipation,derivative,residual,interval,
                history->cumulative_input,history->cumulative_dissipation,cumulative_residual)<0 || fflush(file)!=0)
        statistics_error("cannot write energy budget sample");
}
