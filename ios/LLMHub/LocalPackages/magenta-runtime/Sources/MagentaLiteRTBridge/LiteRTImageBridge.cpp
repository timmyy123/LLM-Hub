#include "LiteRTImageBridge.h"

#include <cstring>
#include <memory>
#include <vector>

// The same LiteRT C API declarations as MagentaLiteRTBridge.cpp: the symbols are exported by the CLiteRTLM
// framework that LiteRT-LM already links.
namespace {

using LiteRtStatus = int32_t;
using LiteRtParamIndex = size_t;
using LiteRtEnvironment = void *;
using LiteRtModel = void *;
using LiteRtSignature = void *;
using LiteRtTensor = void *;
using LiteRtCompiledModel = void *;
using LiteRtOptions = void *;
using LiteRtTensorBuffer = void *;
using LiteRtTensorBufferRequirements = void *;

enum LiteRtElementType : int32_t {
  kLiteRtElementTypeFloat32 = 1,
};

struct LiteRtLayout {
  unsigned int rank : 7;
  unsigned int has_strides : 1;
  int32_t dimensions[8];
  uint32_t strides[8];
};

struct LiteRtRankedTensorType {
  LiteRtElementType element_type;
  LiteRtLayout layout;
};

enum LiteRtTensorBufferLockMode : int32_t {
  kLiteRtTensorBufferLockModeRead = 0,
  kLiteRtTensorBufferLockModeWrite = 1,
};

extern "C" {
LiteRtStatus LiteRtCreateEnvironment(int, const void *, LiteRtEnvironment *);
void LiteRtDestroyEnvironment(LiteRtEnvironment);
LiteRtStatus LiteRtCreateModelFromFile(LiteRtEnvironment, const char *, LiteRtModel *);
void LiteRtDestroyModel(LiteRtModel);
LiteRtStatus LiteRtGetModelSignature(LiteRtModel, LiteRtParamIndex, LiteRtSignature *);
LiteRtStatus LiteRtGetNumSignatureInputs(LiteRtSignature, LiteRtParamIndex *);
LiteRtStatus LiteRtGetNumSignatureOutputs(LiteRtSignature, LiteRtParamIndex *);
LiteRtStatus LiteRtGetSignatureInputTensorByIndex(LiteRtSignature, LiteRtParamIndex, LiteRtTensor *);
LiteRtStatus LiteRtGetSignatureOutputTensorByIndex(LiteRtSignature, LiteRtParamIndex, LiteRtTensor *);
LiteRtStatus LiteRtGetRankedTensorType(LiteRtTensor, LiteRtRankedTensorType *);
LiteRtStatus LiteRtCreateCompiledModel(LiteRtEnvironment, LiteRtModel, LiteRtOptions, LiteRtCompiledModel *);
LiteRtStatus LiteRtCreateOptions(LiteRtOptions *);
void LiteRtDestroyOptions(LiteRtOptions);
LiteRtStatus LiteRtSetOptionsHardwareAccelerators(LiteRtOptions, int);
void LiteRtDestroyCompiledModel(LiteRtCompiledModel);
LiteRtStatus LiteRtGetCompiledModelInputBufferRequirements(LiteRtCompiledModel, LiteRtParamIndex, LiteRtParamIndex,
                                                           LiteRtTensorBufferRequirements *);
LiteRtStatus LiteRtGetCompiledModelOutputBufferRequirements(LiteRtCompiledModel, LiteRtParamIndex, LiteRtParamIndex,
                                                            LiteRtTensorBufferRequirements *);
LiteRtStatus LiteRtCreateManagedTensorBufferFromRequirements(LiteRtEnvironment, const LiteRtRankedTensorType *,
                                                            LiteRtTensorBufferRequirements, LiteRtTensorBuffer *);
void LiteRtDestroyTensorBuffer(LiteRtTensorBuffer);
LiteRtStatus LiteRtGetTensorBufferPackedSize(LiteRtTensorBuffer, size_t *);
LiteRtStatus LiteRtLockTensorBuffer(LiteRtTensorBuffer, void **, LiteRtTensorBufferLockMode);
LiteRtStatus LiteRtUnlockTensorBuffer(LiteRtTensorBuffer);
LiteRtStatus LiteRtRunCompiledModel(LiteRtCompiledModel, LiteRtParamIndex, size_t, LiteRtTensorBuffer *, size_t,
                                    LiteRtTensorBuffer *);
}

constexpr LiteRtStatus kOk = 0;

struct ImageModel {
  LiteRtEnvironment environment = nullptr;
  LiteRtModel model = nullptr;
  LiteRtOptions options = nullptr;
  LiteRtCompiledModel compiled = nullptr;
  std::vector<LiteRtTensorBuffer> inputs;
  std::vector<LiteRtTensorBuffer> outputs;
  std::vector<int64_t> input_elements;
  std::vector<int64_t> output_elements;

  ~ImageModel() {
    for (auto buffer : outputs) LiteRtDestroyTensorBuffer(buffer);
    for (auto buffer : inputs) LiteRtDestroyTensorBuffer(buffer);
    if (compiled) LiteRtDestroyCompiledModel(compiled);
    if (options) LiteRtDestroyOptions(options);
    if (model) LiteRtDestroyModel(model);
    if (environment) LiteRtDestroyEnvironment(environment);
  }
};

int64_t ElementCount(const LiteRtRankedTensorType &type) {
  int64_t count = 1;
  for (unsigned int i = 0; i < type.layout.rank; ++i) {
    if (type.layout.dimensions[i] <= 0) return 0;
    count *= type.layout.dimensions[i];
  }
  return count;
}

// Creates the buffer for one signature tensor; returns its float element count, or a negative status.
int64_t AddBuffer(ImageModel *m, LiteRtSignature signature, LiteRtParamIndex index, bool input) {
  LiteRtTensor tensor = nullptr;
  LiteRtRankedTensorType type{};
  LiteRtTensorBufferRequirements requirements = nullptr;
  LiteRtTensorBuffer buffer = nullptr;
  LiteRtStatus status = input ? LiteRtGetSignatureInputTensorByIndex(signature, index, &tensor)
                              : LiteRtGetSignatureOutputTensorByIndex(signature, index, &tensor);
  if (status != kOk || !tensor || LiteRtGetRankedTensorType(tensor, &type) != kOk) return -10;
  if (type.element_type != kLiteRtElementTypeFloat32) return -11;
  const int64_t elements = ElementCount(type);
  if (elements <= 0) return -12;
  status = input ? LiteRtGetCompiledModelInputBufferRequirements(m->compiled, 0, index, &requirements)
                 : LiteRtGetCompiledModelOutputBufferRequirements(m->compiled, 0, index, &requirements);
  if (status != kOk) return -13;
  if (LiteRtCreateManagedTensorBufferFromRequirements(m->environment, &type, requirements, &buffer) != kOk ||
      !buffer) {
    return -14;
  }
  if (input) {
    m->inputs.push_back(buffer);
    m->input_elements.push_back(elements);
  } else {
    m->outputs.push_back(buffer);
    m->output_elements.push_back(elements);
  }
  return elements;
}

}  // namespace

void *LiteRTImageModelCreate(const char *model_path, int32_t accelerator, int32_t *status_out) {
  if (status_out) *status_out = -1;
  if (!model_path) return nullptr;
  auto m = std::make_unique<ImageModel>();
  LiteRtStatus status = LiteRtCreateEnvironment(0, nullptr, &m->environment);
  if (status != kOk) { if (status_out) *status_out = 1000 + status; return nullptr; }
  status = LiteRtCreateModelFromFile(m->environment, model_path, &m->model);
  if (status != kOk) { if (status_out) *status_out = 1100 + status; return nullptr; }

  LiteRtSignature signature = nullptr;
  LiteRtParamIndex input_count = 0, output_count = 0;
  if (LiteRtGetModelSignature(m->model, 0, &signature) != kOk || !signature ||
      LiteRtGetNumSignatureInputs(signature, &input_count) != kOk ||
      LiteRtGetNumSignatureOutputs(signature, &output_count) != kOk || input_count < 1 || output_count < 1) {
    if (status_out) *status_out = -2;
    return nullptr;
  }

  status = LiteRtCreateOptions(&m->options);
  if (status != kOk) { if (status_out) *status_out = 1200 + status; return nullptr; }
  status = LiteRtSetOptionsHardwareAccelerators(m->options, accelerator);
  if (status != kOk) { if (status_out) *status_out = 1300 + status; return nullptr; }
  status = LiteRtCreateCompiledModel(m->environment, m->model, m->options, &m->compiled);
  if (status != kOk) { if (status_out) *status_out = 1400 + status; return nullptr; }

  for (LiteRtParamIndex i = 0; i < input_count; ++i) {
    const int64_t result = AddBuffer(m.get(), signature, i, true);
    if (result < 0) { if (status_out) *status_out = static_cast<int32_t>(result); return nullptr; }
  }
  for (LiteRtParamIndex i = 0; i < output_count; ++i) {
    const int64_t result = AddBuffer(m.get(), signature, i, false);
    if (result < 0) { if (status_out) *status_out = static_cast<int32_t>(result) - 10; return nullptr; }
  }
  if (status_out) *status_out = 0;
  return m.release();
}

void LiteRTImageModelDestroy(void *handle) { delete static_cast<ImageModel *>(handle); }

int32_t LiteRTImageModelInputCount(void *handle) {
  auto *m = static_cast<ImageModel *>(handle);
  return m ? static_cast<int32_t>(m->inputs.size()) : 0;
}

int32_t LiteRTImageModelOutputCount(void *handle) {
  auto *m = static_cast<ImageModel *>(handle);
  return m ? static_cast<int32_t>(m->outputs.size()) : 0;
}

int64_t LiteRTImageModelInputElements(void *handle, int32_t index) {
  auto *m = static_cast<ImageModel *>(handle);
  if (!m || index < 0 || static_cast<size_t>(index) >= m->input_elements.size()) return 0;
  return m->input_elements[index];
}

int64_t LiteRTImageModelOutputElements(void *handle, int32_t index) {
  auto *m = static_cast<ImageModel *>(handle);
  if (!m || index < 0 || static_cast<size_t>(index) >= m->output_elements.size()) return 0;
  return m->output_elements[index];
}

int32_t LiteRTImageModelWriteInput(void *handle, int32_t index, const float *data, size_t count) {
  auto *m = static_cast<ImageModel *>(handle);
  if (!m || !data || index < 0 || static_cast<size_t>(index) >= m->inputs.size() ||
      static_cast<int64_t>(count) != m->input_elements[index]) {
    return -1;
  }
  LiteRtTensorBuffer buffer = m->inputs[index];
  size_t packed_size = 0;
  void *destination = nullptr;
  if (LiteRtGetTensorBufferPackedSize(buffer, &packed_size) != kOk || packed_size != count * sizeof(float) ||
      LiteRtLockTensorBuffer(buffer, &destination, kLiteRtTensorBufferLockModeWrite) != kOk || !destination) {
    return -2;
  }
  std::memcpy(destination, data, packed_size);
  return LiteRtUnlockTensorBuffer(buffer) == kOk ? 0 : -3;
}

int32_t LiteRTImageModelRun(void *handle) {
  auto *m = static_cast<ImageModel *>(handle);
  if (!m) return -1;
  LiteRtStatus status = LiteRtRunCompiledModel(m->compiled, 0, m->inputs.size(), m->inputs.data(),
                                               m->outputs.size(), m->outputs.data());
  return status == kOk ? 0 : 1500 + status;
}

int32_t LiteRTImageModelReadOutput(void *handle, int32_t index, float *data, size_t count) {
  auto *m = static_cast<ImageModel *>(handle);
  if (!m || !data || index < 0 || static_cast<size_t>(index) >= m->outputs.size() ||
      static_cast<int64_t>(count) != m->output_elements[index]) {
    return -1;
  }
  LiteRtTensorBuffer buffer = m->outputs[index];
  size_t packed_size = 0;
  void *source = nullptr;
  if (LiteRtGetTensorBufferPackedSize(buffer, &packed_size) != kOk || packed_size != count * sizeof(float) ||
      LiteRtLockTensorBuffer(buffer, &source, kLiteRtTensorBufferLockModeRead) != kOk || !source) {
    return -2;
  }
  std::memcpy(data, source, packed_size);
  return LiteRtUnlockTensorBuffer(buffer) == kOk ? 0 : -3;
}
