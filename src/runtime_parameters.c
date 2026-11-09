#include "turH.h"
#include "runtime_parameters.h"

// One host definition supplies all CPU code and CUDA launch wrappers. Preserve
// the legacy float arithmetic at energy_in=1; configuration runs before use.
float ENERGY_IN=1.0f;
float REYNOLDS=powf(sqrt(2.0f)/3.0f*NSS/RES,4.0f/3.0f)*powf(1.0f,-1.0f/3.0f);

void configureEnergyInput(config_t *config) {
    config_setting_t *setting=config_lookup(config,"application.energy_in");
    double requested=1.0;
    if(setting) {
        const int type=config_setting_type(setting);
        if(type==CONFIG_TYPE_FLOAT) requested=config_setting_get_float(setting);
        else if(type==CONFIG_TYPE_INT) requested=config_setting_get_int(setting);
        else if(type==CONFIG_TYPE_INT64) requested=double(config_setting_get_int64(setting));
        else {
            fprintf(stderr,"ERROR: application.energy_in must be numeric\n");
            MPI_Abort(MPI_COMM_WORLD,1);abort();
        }
    }
    const float power=float(requested);
    if(!isfinite(requested) || requested<=0 || !isfinite(power) || power<=0) {
        fprintf(stderr,"ERROR: energy_in must be finite, positive and representable in float\n");
        MPI_Abort(MPI_COMM_WORLD,1);abort();
    }
    ENERGY_IN=power;
    REYNOLDS=powf(sqrt(2.0f)/3.0f*NSS/RES,4.0f/3.0f)*powf(ENERGY_IN,-1.0f/3.0f);
    if(!isfinite(REYNOLDS) || REYNOLDS<=0 || !isfinite(1.0/REYNOLDS)) {
        fprintf(stderr,"ERROR: unrepresentable derived viscosity\n");
        MPI_Abort(MPI_COMM_WORLD,1);abort();
    }
    if(RANK==0) printf("# Shared energy_in=%.17g nu=%.17g\n",double(ENERGY_IN),1.0/REYNOLDS);
}
