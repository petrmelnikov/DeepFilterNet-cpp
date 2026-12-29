#pragma once
#include <stddef.h>

#if defined(_WIN32) && defined(DF_BUILD_DLL)
#define DF_API __declspec(dllexport)
#elif defined(_WIN32) && defined(DF_USE_DLL)
#define DF_API __declspec(dllimport)
#else
#define DF_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DFState DFState;
enum { DF_SAMPLE_RATE = 48000, DF_FRAME = 480, DF_DELAY = 1440 };
enum { DF_MASK_INDEPENDENT = 0, DF_MASK_MAX = 1, DF_MASK_MEAN = 2 };

/* UTF-8 path to a directory with the three ONNX files. One state per stream.
   Calls on the same state must be serialized. NULL on failure, see df_last_error. */
DF_API DFState* df_create(const char* directory, float atten_lim_db, const char* log_level);
DF_API DFState* df_create_multi(const char* directory, float atten_lim_db, size_t channels, int reduce_mask);
DF_API const char* df_last_error(void);
DF_API void df_free(DFState* state);
DF_API void df_reset(DFState* state);
DF_API size_t df_get_frame_length(const DFState* state);
DF_API size_t df_get_delay(const DFState* state);
DF_API void df_set_atten_lim(DFState* state, float db);
DF_API void df_set_post_filter_beta(DFState* state, float beta);
DF_API void df_set_thresholds(DFState* state, float minimum, float max_erb, float max_df);

/* 480 interleaved frames per channel in [-1,1]. In-place processing is supported.
   Returns the mean estimated local SNR in dB, or NaN on invalid input. */
DF_API float df_process_frame(DFState* state, const float* input, float* output);

/* Alternative mono spectral interface. Input is 481 interleaved real/imag pairs,
   normalized by 960. Supply buffers for 32 gains and [5][96][2] coefficients.
   A skipped stage sets the corresponding pointer to NULL. Reset before switching
   between spectral and time-domain processing. */
DF_API float df_process_frame_raw(DFState* state, const float* input, float** gains, float** coefficients);
DF_API char* df_next_log_msg(DFState* state);
DF_API void df_free_log_msg(char* message);

#ifdef __cplusplus
}
#endif
