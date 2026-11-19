#ifndef HIT_PHASE_SHIFT_CORE_H
#define HIT_PHASE_SHIFT_CORE_H
#include "forcingAlveliusCore.h"
// Separate counter domain from forcing's (mode_low,mode_high,step_low,step_high).
// A fixed key plus absolute step/component needs no mutable restart RNG state.
inline float phase_shift_fraction(std::uint64_t seed,std::uint64_t step,unsigned component) {
    const hit_alvelius::RandomWords counter={{std::uint32_t(step),std::uint32_t(step>>32),
                                             component,0x50485331u}}; // "PHS1"
    const auto words=hit_alvelius::philox(counter,seed);
    // Exactly representable 24-bit fractions in [0,1), never rounded to 1.
    return float(words.v[0]>>8)*(1.0f/16777216.0f);
}
#endif
