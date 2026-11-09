#ifndef HIT_RUNTIME_PARAMETERS_H
#define HIT_RUNTIME_PARAMETERS_H
// Include after turH.h. Read the shared positive float power once at startup;
// retain the existing viscosity formula, nu=1/REYNOLDS.
void configureEnergyInput(config_t *config);
#endif
