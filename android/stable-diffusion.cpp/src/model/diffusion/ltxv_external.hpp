#ifndef __SD_MODEL_DIFFUSION_LTXV_EXTERNAL_HPP__
#define __SD_MODEL_DIFFUSION_LTXV_EXTERNAL_HPP__

// LTX-Video 0.9 transformer run by the host application, chunk by chunk.
//
// The transformer is precompiled offline into four chunks with the same static inputs as the QNN
// build (ltxv_qnn.hpp): [tokens, dim] hidden states, 128 T5 tokens, per-token timestep features and
// a [tokens, dim/2] rotary table. LLM Hub runs them as LiteRT NPU models (MediaTek, Google Tensor)
// through an ExternalChunkExecutor registered from JNI. Like the QNN runner, this replaces LTXVRunner
// inside the normal stable-diffusion.cpp pipeline: T5, image conditioning, sampling and the VAE stay
// on ggml.

#include <cinttypes>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "model/diffusion/ltxv.hpp"
#include "model/diffusion/ltxv_external_api.h"
#include "model/vae/ltx_vae.hpp"

namespace LTXV {

    struct LTXVExternalRunner : public DiffusionModelRunner {
        static constexpr int kChunks      = 4;
        static constexpr int kTextTokens  = 128;
        static constexpr float kMaskValue = -10000.f;

        LTXVConfig config;
        std::shared_ptr<ExternalChunkExecutor> executor;
        std::map<float, std::vector<float>> t_freq_cache;
        std::string rope_key;
        std::vector<float> rope_cos, rope_sin;

        LTXVExternalRunner(ggml_backend_t backend,
                           const String2TensorStorage& tensor_storage_map,
                           const std::string& prefix,
                           std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : DiffusionModelRunner(backend, prefix, weight_manager),
              config(LTXVConfig::detect_from_weights(tensor_storage_map, prefix)),
              executor(external_chunk_executor()) {
            if (executor == nullptr) {
                LOG_ERROR("ltxv external: no chunk executor registered");
            }
            fixed_token_transformer() = true;
        }

        ~LTXVExternalRunner() override {
            fixed_token_transformer() = false;
        }

        std::string get_desc() override {
            return "ltxv_external";
        }

        // Weights live in the host's chunk models; nothing to load through ggml.
        void get_param_tensors(std::map<std::string, ggml_tensor*>&, const std::string&) override {}

        // Same features as LTXVQnnRunner::t_freq: diffusers Timesteps(256, flip_sin_to_cos=True, shift=0)
        // of t * timestep_scale_multiplier.
        const std::vector<float>& t_freq(float t) {
            auto it = t_freq_cache.find(t);
            if (it != t_freq_cache.end()) {
                return it->second;
            }
            std::vector<float> f(256);
            const int half = 128;
            for (int i = 0; i < half; i++) {
                double freq = std::exp(-std::log(10000.0) * i / half);
                double arg  = static_cast<double>(t) * config.timestep_scale_multiplier * freq;
                f[i]        = static_cast<float>(std::cos(arg));
                f[half + i] = static_cast<float>(std::sin(arg));
            }
            return t_freq_cache.emplace(t, std::move(f)).first->second;
        }

        // Same table as LTXVQnnRunner::build_rope.
        void build_rope(int64_t w, int64_t h, int64_t frames, float fps) {
            std::string key = std::to_string(w) + "x" + std::to_string(h) + "x" + std::to_string(frames) + "@" + std::to_string(fps);
            if (key == rope_key) {
                return;
            }
            const int dim   = static_cast<int>(config.hidden_size);
            const int n     = dim / 6;
            const int pad   = dim / 2 - 3 * n;
            const auto& mp  = config.positional_embedding_max_pos;
            const int st    = std::get<0>(config.vae_scale_factors);
            const int ss    = std::get<1>(config.vae_scale_factors);
            const int64_t T = w * h * frames;
            std::vector<double> indices(n);
            for (int i = 0; i < n; i++) {
                double ratio = n > 1 ? static_cast<double>(i) / (n - 1) : 0.0;
                indices[i]   = std::exp(std::log(config.positional_embedding_theta) * ratio) * (M_PI / 2);
            }
            rope_cos.assign(static_cast<size_t>(T) * dim / 2, 1.f);
            rope_sin.assign(static_cast<size_t>(T) * dim / 2, 0.f);
            size_t token = 0;
            for (int64_t t = 0; t < frames; t++) {
                double pt = std::max(0.0, static_cast<double>(t * st + 1 - st)) / fps / mp[0];
                for (int64_t y = 0; y < h; y++) {
                    for (int64_t x = 0; x < w; x++, token++) {
                        double coords[3] = {pt, static_cast<double>(y * ss) / mp[1], static_cast<double>(x * ss) / mp[2]};
                        size_t base      = token * dim / 2 + pad;
                        for (int i = 0; i < n; i++) {
                            for (int a = 0; a < 3; a++) {
                                double f                   = indices[i] * (coords[a] * 2 - 1);
                                rope_cos[base + i * 3 + a] = static_cast<float>(std::cos(f));
                                rope_sin[base + i * 3 + a] = static_cast<float>(std::sin(f));
                            }
                        }
                    }
                }
            }
            rope_key = key;
        }

        sd::Tensor<float> compute(int n_threads, const DiffusionParams& p) override {
            SD_UNUSED(n_threads);
            GGML_ASSERT(p.x != nullptr && p.timesteps != nullptr);
            if (executor == nullptr) {
                return {};
            }
            const auto* extra = diffusion_extra_as<LTXAVDiffusionExtra>(p);
            if (extra->video_positions != nullptr && !extra->video_positions->empty()) {
                LOG_ERROR("ltxv external: keyframe (end image) conditioning is not supported on the NPU");
                return {};
            }
            const auto& x   = *p.x;
            const int64_t W = x.shape()[0];
            const int64_t H = x.shape()[1];
            const int64_t F = x.shape()[2];
            const int64_t C = config.in_channels;
            const int64_t T = W * H * F;
            if (x.shape()[3] != C) {
                LOG_ERROR("ltxv external: batched inputs are not supported (channels %" PRId64 ")", x.shape()[3]);
                return {};
            }
            if (p.context == nullptr || p.context->numel() != kTextTokens * config.caption_channels) {
                LOG_ERROR("ltxv external: expected %d T5 tokens", kTextTokens);
                return {};
            }

            // ggml [W, H, F, C] -> token-major [T, C]
            std::vector<float> latent(static_cast<size_t>(T * C));
            const float* xs = x.data();
            for (int64_t c = 0; c < C; c++) {
                for (int64_t tok = 0; tok < T; tok++) {
                    latent[tok * C + c] = xs[c * T + tok];
                }
            }
            const auto& ts = *p.timesteps;
            std::vector<float> freq(static_cast<size_t>(T * 256));
            for (int64_t tok = 0; tok < T; tok++) {
                float t        = ts.numel() == T ? ts.data()[tok] : ts.data()[0];
                const auto& tf = t_freq(t);
                std::copy(tf.begin(), tf.end(), freq.begin() + tok * 256);
            }
            std::vector<float> mask(kTextTokens, 0.f);
            if (p.y != nullptr && p.y->numel() == kTextTokens) {
                for (int i = 0; i < kTextTokens; i++) {
                    mask[i] = std::isfinite(p.y->data()[i]) ? p.y->data()[i] : kMaskValue;
                }
            }
            build_rope(W, H, F, extra->frame_rate > 0.f ? extra->frame_rate : 24.f);

            using Inputs = std::vector<std::pair<const float*, size_t>>;
            auto in      = [](const std::vector<float>& v) { return std::make_pair(v.data(), v.size()); };
            const std::pair<const float*, size_t> caption(p.context->data(), static_cast<size_t>(p.context->numel()));

            std::vector<std::vector<float>> first;
            if (!executor->run(0, Inputs{in(latent), in(freq), caption, in(mask), in(rope_cos), in(rope_sin)}, first) || first.size() < 4) {
                LOG_ERROR("ltxv external: chunk 0 failed");
                return {};
            }
            std::vector<float> h = std::move(first[0]);
            const auto& tmod     = first[1];
            const auto& emb      = first[2];
            const auto& ctx      = first[3];
            for (int i = 1; i < kChunks - 1; i++) {
                std::vector<std::vector<float>> next;
                if (!executor->run(i, Inputs{in(h), in(tmod), in(ctx), in(mask), in(rope_cos), in(rope_sin)}, next) || next.empty()) {
                    LOG_ERROR("ltxv external: chunk %d failed", i);
                    return {};
                }
                h = std::move(next[0]);
            }
            std::vector<std::vector<float>> last;
            if (!executor->run(kChunks - 1, Inputs{in(h), in(tmod), in(emb), in(ctx), in(mask), in(rope_cos), in(rope_sin)}, last) ||
                last.empty() || last[0].size() != static_cast<size_t>(T * C)) {
                LOG_ERROR("ltxv external: chunk %d failed", kChunks - 1);
                return {};
            }

            // token-major [T, C] -> ggml [W, H, F, C]
            const auto& out = last[0];
            sd::Tensor<float> result(x.shape());
            float* rs = result.data();
            for (int64_t c = 0; c < C; c++) {
                for (int64_t tok = 0; tok < T; tok++) {
                    rs[c * T + tok] = out[tok * C + c];
                }
            }
            return result;
        }
    };

}  // namespace LTXV

// LTX-Video VAE whose decoder is run by the host application (ltxv_vae.tflite on the NPU, chunk
// LTXV::kExternalVaeChunk of the ExternalChunkExecutor). The compiled decoder takes the un-normalized
// latent as [T, C, H, W] plus the decode timestep and returns [F, 3, H, W] in [-1, 1]; ggml's decoder
// works on [C, T, H, W] and [3, F, H, W]. Encoding (image-to-video) stays on ggml.
struct LTXVideoExternalVAE : public LTXVideoVAE {
    // Taken at construction: the host clears the shared slot once the context is created.
    std::shared_ptr<LTXV::ExternalChunkExecutor> executor;

    LTXVideoExternalVAE(ggml_backend_t backend,
                        const String2TensorStorage& tensor_storage_map,
                        const std::string& prefix,
                        SDVersion version,
                        std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
        : LTXVideoVAE(backend, tensor_storage_map, prefix, false, version, weight_manager),
          executor(LTXV::external_chunk_executor()) {}

    std::string get_desc() override {
        return "ltx_video_vae_external";
    }

    using LTXVideoVAE::encode;

    // A single image (start image, end image, keyframe) encodes on the NPU when the host has the encoder graph;
    // anything else, or a host without it, uses the ggml encoder.
    sd::Tensor<float> encode(int n_threads,
                             const sd::Tensor<float>& x,
                             sd_tiling_params_t tiling_params,
                             bool circular_x,
                             bool circular_y) override {
        const int64_t W = x.shape()[0], H = x.shape()[1];
        const bool one_frame = x.dim() >= 4 && x.shape()[2] == 1 && x.shape()[3] == 3;
        if (executor != nullptr && one_frame && W % 32 == 0 && H % 32 == 0) {
            int64_t t0 = ggml_time_ms();
            std::vector<float> image(x.data(), x.data() + 3 * H * W);  // [3, 1, H, W] in memory
            if (scale_input) {
                for (auto& v : image) v = v * 2.f - 1.f;
            }
            std::vector<std::vector<float>> outputs;
            const int64_t lw = W / 32, lh = H / 32;
            if (executor->run(LTXV::kExternalVaeEncoderChunk, {{image.data(), image.size()}}, outputs) &&
                !outputs.empty() && outputs[0].size() == static_cast<size_t>(128 * lh * lw)) {
                sd::Tensor<float> mean(x.dim() == 5 ? std::vector<int64_t>{lw, lh, 1, 128, 1} : std::vector<int64_t>{lw, lh, 1, 128});
                std::copy(outputs[0].begin(), outputs[0].end(), mean.data());
                auto latent = normalize_latents(n_threads, mean);
                runner_end();
                LOG_INFO("ltxv external: image encode on the NPU took %.2fs", (ggml_time_ms() - t0) / 1000.f);
                return latent;
            }
        }
        return LTXVideoVAE::encode(n_threads, x, tiling_params, circular_x, circular_y);
    }

    sd::Tensor<float> decode(int n_threads,
                             const sd::Tensor<float>& x,
                             sd_tiling_params_t tiling_params,
                             bool decode_video,
                             bool circular_x,
                             bool circular_y,
                             bool silent) override {
        SD_UNUSED(tiling_params);
        SD_UNUSED(decode_video);
        SD_UNUSED(circular_x);
        SD_UNUSED(circular_y);
        SD_UNUSED(silent);
        if (executor == nullptr || x.shape()[3] != 128) {
            LOG_ERROR("ltxv external: no NPU VAE decoder for this latent");
            return {};
        }
        const int64_t W = x.shape()[0], H = x.shape()[1], T = x.shape()[2], C = x.shape()[3];
        const int64_t F = (T - 1) * 8 + 1, OW = W * 32, OH = H * 32;
        int64_t t0 = ggml_time_ms();
        // [C, T, H, W] in memory -> [T, C, H, W].
        auto z = un_normalize_latents(n_threads, x);
        runner_end();
        if (z.empty()) {
            return {};
        }
        std::vector<float> zt(static_cast<size_t>(C * T * H * W));
        const float* zs = z.data();
        const int64_t hw = H * W;
        for (int64_t c = 0; c < C; c++) {
            for (int64_t t = 0; t < T; t++) {
                std::copy(zs + (c * T + t) * hw, zs + (c * T + t + 1) * hw, zt.begin() + (t * C + c) * hw);
            }
        }
        const float temb = decode_timestep_tensor.values()[0];
        std::vector<std::vector<float>> outputs;
        if (!executor->run(LTXV::kExternalVaeChunk, {{zt.data(), zt.size()}, {&temb, 1}}, outputs) ||
            outputs.empty() || outputs[0].size() != static_cast<size_t>(3 * F * OH * OW)) {
            LOG_ERROR("ltxv external: NPU VAE decode failed");
            return {};
        }
        // [F, 3, H, W] -> [3, F, H, W] (ggml [W, H, F, 3]).
        sd::Tensor<float> out(x.dim() == 5 ? std::vector<int64_t>{OW, OH, F, 3, 1}
                                           : std::vector<int64_t>{OW, OH, F, 3});
        float* os = out.data();
        const float* vs = outputs[0].data();
        const int64_t plane = OH * OW;
        for (int64_t f = 0; f < F; f++) {
            for (int64_t ch = 0; ch < 3; ch++) {
                std::copy(vs + (f * 3 + ch) * plane, vs + (f * 3 + ch + 1) * plane, os + (ch * F + f) * plane);
            }
        }
        if (scale_input) {
            scale_tensor_to_0_1(&out);
        }
        LOG_INFO("ltxv external: VAE decode on the NPU took %.2fs", (ggml_time_ms() - t0) / 1000.f);
        return out;
    }
};

#endif  // __SD_MODEL_DIFFUSION_LTXV_EXTERNAL_HPP__
