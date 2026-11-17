#ifndef HIT_VELOCITY_PDF_BINS_H
#define HIT_VELOCITY_PDF_BINS_H
#include <math.h>
#ifdef __CUDACC__
#define HIT_PDF_HD __host__ __device__
#else
#define HIT_PDF_HD
#endif
// Fixed, shared bin contract: 48 coarse left, 160 fine central, 48 coarse right.
// The three extra counters preserve out-of-range/nonfinite probability mass.
static const int HIT_PDF_BINS=256, HIT_PDF_STRIDE=259, HIT_PDF_COUNTS=3*259;
HIT_PDF_HD inline double velocity_pdf_edge(int i) {
    return i<=48 ? -12.0+i/6.0 : i<=208 ? -4.0+(i-48)/20.0 : 4.0+(i-208)/6.0;
}
HIT_PDF_HD inline int velocity_pdf_bin(double v) {
    if(!isfinite(v)) return 258;
    if(v < -12.0) return 256;
    if(v > 12.0) return 257;
    if(v==12.0) return 255; // Last bin includes the upper endpoint.
    int b=v < -4.0 ? int(floor((v+12.0)*6.0)) :
          v < 4.0 ? 48+int(floor((v+4.0)*20.0)) : 208+int(floor((v-4.0)*6.0));
    b=b<0 ? 0 : b>255 ? 255 : b;
    // Correct rounding at non-binary rational edges, including +/- tiny values.
    while(b>0 && v<velocity_pdf_edge(b)) --b;
    while(b<255 && v>=velocity_pdf_edge(b+1)) ++b;
    return b;
}
#undef HIT_PDF_HD
#endif
