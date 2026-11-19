// Host-only test of the production varying-shift core. No CUDA or solver work.
#include "phaseShiftCore.h"
#include <cstdio>
#include <stdexcept>
int main() {
    const hit_alvelius::RandomWords zero={{0,0,0,0}};
    const auto answer=hit_alvelius::philox(zero,0);
    const std::uint32_t expected[4]={0x6627e8d5u,0xe169c58du,0xbc57ac4cu,0x9b00dbd8u};
    for(int c=0;c<4;++c) if(answer.v[c]!=expected[c]) throw std::runtime_error("Philox known-answer failure");
    double sum[3]={},cross=0;const unsigned count=20000;
    for(unsigned long long step=0;step<count;++step) {
        float value[3];
        for(unsigned c=0;c<3;++c) {
            value[c]=phase_shift_fraction(2000,step,c);
            if(!(value[c]>=0 && value[c]<1) || value[c]!=phase_shift_fraction(2000,step,c))
                throw std::runtime_error("range/replay failure");
            sum[c]+=value[c];
        }
        cross+=(value[0]-.5)*(value[1]-.5);
    }
    for(int c=0;c<3;++c) if(std::fabs(sum[c]/count-.5)>.02) throw std::runtime_error("mean failure");
    if(std::fabs(cross/count)>.01) throw std::runtime_error("component covariance failure");
    for(unsigned c=0;c<3;++c) {
        const float a=phase_shift_fraction(2000,25,c);
        if(a==phase_shift_fraction(2000,26,c) || a==phase_shift_fraction(2001,25,c) ||
           a==phase_shift_fraction(2000,25+(UINT64_C(1)<<32),c) ||
           a==phase_shift_fraction(2000+(UINT64_C(1)<<32),25,c))
            throw std::runtime_error("step/key high bits not distinguished");
    }
    puts("PHASE_SHIFT_CORE_PASSED");return 0;
}
