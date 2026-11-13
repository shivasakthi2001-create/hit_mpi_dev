#ifndef HIT_DIRECTIONAL_CORRELATION_H
#define HIT_DIRECTIONAL_CORRELATION_H

// Nine full signed 1D power spectra: [separation axis][velocity component][k].
// All interfaces follow vectorField/case_config_t from turH.h or turH_cuda.h.
struct directional_correlation_gpu;
struct directional_correlation_recorder;
void configure_directional_correlation(config_t *, case_config_t *, const char *root);
directional_correlation_recorder *open_directional_correlation(const case_config_t *);
void sample_directional_correlation(directional_correlation_recorder *, vectorField,
                                    long long step, double time);
void close_directional_correlation(directional_correlation_recorder *);
// GPU backend also used by the analytic MPI regression. No volume-sized buffer.
directional_correlation_gpu *create_directional_correlation_gpu(bool fft_owner);
void directional_power_gpu(directional_correlation_gpu *, vectorField, double *host);
// Input is a COMPLETE global spectrum; only its owning rank may call this.
void directional_ifft_gpu(directional_correlation_gpu *, const double *power,
                          cufftDoubleComplex *correlations);
void destroy_directional_correlation_gpu(directional_correlation_gpu *);
#endif
