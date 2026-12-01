#ifndef __SD_MODEL_DIFFUSION_LTXV_EXTERNAL_API_H__
#define __SD_MODEL_DIFFUSION_LTXV_EXTERNAL_API_H__

// Host side of LTXVExternalRunner (ltxv_external.hpp): the application registers an executor that runs
// the four LTX-Video transformer chunks (LLM Hub: LiteRT NPU models through JNI). Kept free of ggml
// headers so the JNI layer can include it.

#include <cstddef>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace LTXV {
// Chunk index the host's executor maps to the VAE decoder (ltxv_vae.tflite); 0..3 are the transformer.
constexpr int kExternalVaeChunk = 4;
// Chunk index for the image encoder (ltxv_vae_enc.tflite): one RGB image [3, H, W] in [-1, 1] -> latent mean
// [128, H/32, W/32] before per-channel normalization. Executors without it return false (ggml encodes instead).
constexpr int kExternalVaeEncoderChunk = 5;

    // Runs one transformer chunk. Inputs and outputs are float32 in the chunk graph's order:
    //   chunk 0: latent [T, C], t_freq [T, 256], caption [128, 4096], mask [128], cos, sin [T, D/2]
    //            -> x [T, D], tmod [T, 6D], emb [T, D], context [128, D]
    //   chunk 1, 2: x, tmod, context, mask, cos, sin -> x
    //   chunk 3: x, tmod, emb, context, mask, cos, sin -> out [T, C]
    struct ExternalChunkExecutor {
        virtual ~ExternalChunkExecutor() = default;
        virtual bool run(int chunk,
                         const std::vector<std::pair<const float*, size_t>>& inputs,
                         std::vector<std::vector<float>>& outputs) = 0;
    };

    // Called by the video pipeline right before the text encoder runs. The QNN transformer sets it to free its chunks
    // when they are large (5 s graphs), so the T5 pass does not stack on them; they reload before sampling.
    inline std::function<void()>& before_text_encoder() {
        static std::function<void()> hook;
        return hook;
    }

    // Whether the loaded transformer runs graphs compiled for a fixed token count (the QNN and external NPU runners).
    // Image conditioning then keeps the clip's tokens: a keyframe replaces a latent frame instead of being appended.
    inline bool& fixed_token_transformer() {
        static bool fixed = false;
        return fixed;
    }

    // The executor the next LTXVExternalRunner picks up (set by the host before creating the context).
    inline std::shared_ptr<ExternalChunkExecutor>& external_chunk_executor() {
        static std::shared_ptr<ExternalChunkExecutor> executor;
        return executor;
    }

}  // namespace LTXV

#endif  // __SD_MODEL_DIFFUSION_LTXV_EXTERNAL_API_H__
