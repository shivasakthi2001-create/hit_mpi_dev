#ifndef HIT_VELOCITY_PDF_H
#define HIT_VELOCITY_PDF_H
// Included after vectorField/case_config_t (or after turH_cuda.h in CUDA tests).
struct velocity_pdf_recorder;
struct velocity_pdf_gpu;
void configure_velocity_pdf(config_t *,case_config_t *,const char *root);
velocity_pdf_recorder *open_velocity_pdf(const case_config_t *);
void sample_velocity_pdf(velocity_pdf_recorder *,vectorField physical);
void write_velocity_pdf(velocity_pdf_recorder *,long long step,double time,double dt);
void close_velocity_pdf(velocity_pdf_recorder *);
// Exact production backend also exercised by the independent CUDA/MPI fixture.
velocity_pdf_gpu *create_velocity_pdf_gpu(void);
void enqueue_velocity_pdf_gpu(velocity_pdf_gpu *,vectorField physical);
const unsigned long long *wait_velocity_pdf_gpu(velocity_pdf_gpu *);
void destroy_velocity_pdf_gpu(velocity_pdf_gpu *);
#endif
