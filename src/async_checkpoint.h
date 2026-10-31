#ifndef HIT_ASYNC_CHECKPOINT_H
#define HIT_ASYNC_CHECKPOINT_H

#include <cuda_runtime.h>

int async_checkpoint_enabled(void);
void async_checkpoint_submit(float2 *u, float2 *v, float2 *w, int step,
                             double time, const char *directory, int reduced);
void async_checkpoint_wait_compute(void);
void async_checkpoint_finish_compute(void);
void async_checkpoint_service(void);

#endif
