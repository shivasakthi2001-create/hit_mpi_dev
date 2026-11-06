#ifndef HIT_SYMMETRY_H
#define HIT_SYMMETRY_H
// Include after turH.h. Independent of the forcing method.
// Missing application.symmetry preserves the legacy FFT behavior.
void configureSymmetry(config_t *config);
bool directSymmetryEnabled();
void directSymmetry(vectorField u);
void releaseDirectSymmetry();
void validateCheckpointSymmetry(vectorField u);
#endif
