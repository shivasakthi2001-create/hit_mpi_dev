#ifndef HIT_PROBES_H
#define HIT_PROBES_H

static const int HIT_PROBE_COUNT = 256;
struct probe_position { double x, y, z; };
struct probe_recorder;
struct case_config_t;

probe_recorder *open_probes(const case_config_t *config);
void sample_probes(vectorField physical, const float *shift, probe_recorder *recorder);
void write_probes(probe_recorder *recorder, int step, double time, double dt);
void close_probes(probe_recorder *recorder);
// Output: 3*count double-precision partial sums on the device, in probe order.
void sample_probes_kernel(vectorField physical, const probe_position *positions,
                          int count, const float *shift, int order, double *partial);

#endif
