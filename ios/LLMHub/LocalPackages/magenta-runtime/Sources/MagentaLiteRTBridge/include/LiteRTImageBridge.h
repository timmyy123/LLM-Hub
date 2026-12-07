#ifndef LITERT_IMAGE_BRIDGE_H_
#define LITERT_IMAGE_BRIDGE_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Accelerators for LiteRTImageModelCreate (LiteRT's kLiteRtHwAccelerator* bits).
enum {
  kLiteRTImageAcceleratorCpu = 1 << 0,
  kLiteRTImageAcceleratorGpu = 1 << 1,
};

/// A persistent LiteRT compiled model with float32 inputs and outputs (signature 0), for the image tools
/// (Object Eraser, Background Remover). Returns NULL on failure and writes a diagnostic status.
/// The caller owns the handle; calls on one handle must be serialized.
void *LiteRTImageModelCreate(const char *model_path, int32_t accelerator, int32_t *status);
void LiteRTImageModelDestroy(void *handle);
int32_t LiteRTImageModelInputCount(void *handle);
int32_t LiteRTImageModelOutputCount(void *handle);
/// Number of float elements of input or output [index], 0 if out of range.
int64_t LiteRTImageModelInputElements(void *handle, int32_t index);
int64_t LiteRTImageModelOutputElements(void *handle, int32_t index);
/// Copies [count] floats into input [index]; count must equal its element count.
int32_t LiteRTImageModelWriteInput(void *handle, int32_t index, const float *data, size_t count);
int32_t LiteRTImageModelRun(void *handle);
/// Copies output [index] into [data]; count must equal its element count.
int32_t LiteRTImageModelReadOutput(void *handle, int32_t index, float *data, size_t count);

#ifdef __cplusplus
}
#endif

#endif  // LITERT_IMAGE_BRIDGE_H_
