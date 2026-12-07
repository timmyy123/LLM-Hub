#include <jni.h>
#include <android/log.h>
#include <asm/hwcap.h>
#include <dirent.h>
#include <dlfcn.h>
#include <sys/auxv.h>

#include <algorithm>
#include <cmath>
#include <atomic>
#include <chrono>
#include <mutex>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "llama.h"
#include "ggml-backend.h"
#include "mtmd-helper.h"
#include "mtmd.h"
#include "llmhub_voice.h"

#if defined(LLMHUB_VULKAN)
#define LLAMA_JNI(name) Java_com_llmhub_llmhub_inference_LlamaCppVulkanNative_##name
#elif defined(LLMHUB_SNAPDRAGON)
#define LLAMA_JNI(name) Java_com_llmhub_llmhub_inference_LlamaCppSnapdragonNative_##name
#else
#define LLAMA_JNI(name) Java_com_llmhub_llmhub_inference_LlamaCppNative_##name
#endif

namespace {

constexpr const char * TAG = "LlamaCppFallback";

llama_model * g_model = nullptr;
llama_context * g_context = nullptr;
llama_sampler * g_sampler = nullptr;
// Optional output grammar (GBNF), checked per token like llama.cpp common_sampler: see sample_next().
llama_sampler * g_grammar = nullptr;
mtmd_context * g_mtmd = nullptr;
std::atomic_bool g_stop{false};
// nativeStartCompletion result when a stop arrived during prompt evaluation (not an error).
constexpr int kStoppedDuringPrompt = 11;
// True while nativeStartCompletion evaluates the prompt; the abort callback only acts then.
std::atomic_bool g_in_prompt{false};
// One model per library, shared by every Kotlin service that uses it (Chat and Agent each have
// their own LlamaCppInferenceService and thread). The lock keeps a load, free or decode on one
// thread from running into another's (concurrent unloads double-freed g_model); nativeStop
// stays lock-free so it can interrupt a running decode. g_epoch changes on every load/unload so
// a service can tell that another one replaced its model.
std::recursive_mutex g_mutex;
std::atomic_int g_epoch{0};
int32_t g_generated = 0;
int32_t g_max_tokens = 0;
int64_t g_decode_start_us = 0;
std::string g_utf8_buffer;
bool g_backend_initialized = false;
// Set when ggml fails to allocate a buffer. clip's warmup ignores a failed compute-buffer reserve
// and then encodes into the missing buffer (null dereference), so the projector load checks this.
std::atomic_bool g_alloc_failed{false};
// The device of an LFM3 speech projector (its vision encoder, audio encoder and voice decoder), chosen apart from the
// text model's: Live Camera's Audio Backend. Empty is the CPU. Read by the next nativeLoadModel.
std::string g_speech_projector_device;
// A backend on the speech projector's device when the text model is elsewhere (see nativeLoadModel); freed after mtmd.
ggml_backend_t g_projector_backend = nullptr;
// Spoken conversation with an LFM3 speech model (LFM3-Audio, LFM3-Omni) on g_context/g_mtmd, see llmhub_voice.h.
// Atomic so nativeStop can reach it without the lock.
std::atomic<lhv_session *> g_voice{nullptr};
std::string g_voice_text;
std::vector<float> g_voice_pcm;

void close_voice() {
    lhv_session * voice = g_voice.exchange(nullptr);
    if (voice != nullptr) lhv_session_free(voice);
    g_voice_text.clear();
    g_voice_pcm.clear();
    if (g_context != nullptr) llama_set_embeddings(g_context, false);
}

void log_callback(ggml_log_level level, const char * text, void *) {
    int priority = ANDROID_LOG_DEBUG;
    if (level == GGML_LOG_LEVEL_ERROR) {
        priority = ANDROID_LOG_ERROR;
        if (text != nullptr && std::strstr(text, "failed to allocate") != nullptr) g_alloc_failed = true;
    } else if (level == GGML_LOG_LEVEL_WARN) priority = ANDROID_LOG_WARN;
    else if (level == GGML_LOG_LEVEL_INFO) priority = ANDROID_LOG_INFO;
    __android_log_write(priority, TAG, text);
}

int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool valid_utf8(const std::string & value) {
    const auto * p = reinterpret_cast<const unsigned char *>(value.data());
    const auto * end = p + value.size();
    while (p < end) {
        int count = 0;
        if ((*p & 0x80) == 0) count = 1;
        else if ((*p & 0xE0) == 0xC0) count = 2;
        else if ((*p & 0xF0) == 0xE0) count = 3;
        else if ((*p & 0xF8) == 0xF0) count = 4;
        else return false;
        if (p + count > end) return false;
        for (int i = 1; i < count; ++i) {
            if ((p[i] & 0xC0) != 0x80) return false;
        }
        p += count;
    }
    return true;
}

std::string from_jstring(JNIEnv * env, jstring value) {
    if (value == nullptr) return {};
    const char * chars = env->GetStringUTFChars(value, nullptr);
    std::string result(chars != nullptr ? chars : "");
    if (chars != nullptr) env->ReleaseStringUTFChars(value, chars);
    return result;
}

void free_sampler() {
    if (g_sampler != nullptr) {
        llama_sampler_free(g_sampler);
        g_sampler = nullptr;
    }
    if (g_grammar != nullptr) {
        llama_sampler_free(g_grammar);
        g_grammar = nullptr;
    }
}

// Sample with the normal chain and keep the token when the grammar allows it. Only when it does not is the grammar
// applied to the whole vocabulary first, which is the expensive part (the same approach as llama.cpp's common_sampler).
llama_token sample_next(const llama_vocab * vocab) {
    if (g_grammar == nullptr) return llama_sampler_sample(g_sampler, g_context, -1);
    const float * logits = llama_get_logits_ith(g_context, -1);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<llama_token_data> candidates(static_cast<size_t>(n_vocab));
    auto sample = [&](bool constrained) {
        for (int32_t i = 0; i < n_vocab; ++i) candidates[static_cast<size_t>(i)] = {i, logits[i], 0.0f};
        llama_token_data_array array = {candidates.data(), candidates.size(), -1, false};
        if (constrained) llama_sampler_apply(g_grammar, &array);
        llama_sampler_apply(g_sampler, &array);
        return array.data[array.selected].id;
    };
    llama_token token = sample(false);
    llama_token_data single = {token, 1.0f, 0.0f};
    llama_token_data_array check = {&single, 1, -1, false};
    llama_sampler_apply(g_grammar, &check);
    if (std::isinf(single.logit) && single.logit < 0) token = sample(true);
    llama_sampler_accept(g_grammar, token);
    llama_sampler_accept(g_sampler, token);
    return token;
}

void unload_model() {
    close_voice();
    free_sampler();
    if (g_mtmd != nullptr) {
        mtmd_free(g_mtmd);
        g_mtmd = nullptr;
    }
    if (g_projector_backend != nullptr) {
        ggml_backend_free(g_projector_backend);
        g_projector_backend = nullptr;
    }
    if (g_context != nullptr) {
        llama_free(g_context);
        g_context = nullptr;
    }
    if (g_model != nullptr) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
    g_utf8_buffer.clear();
    g_generated = 0;
    g_max_tokens = 0;
    g_epoch.fetch_add(1);
}

std::string format_chat(
    const std::vector<std::string> & roles,
    const std::vector<std::string> & contents
) {
    std::vector<llama_chat_message> messages;
    messages.reserve(roles.size());
    for (size_t i = 0; i < roles.size(); ++i) {
        messages.push_back({roles[i].c_str(), contents[i].c_str()});
    }

    const char * chat_template = llama_model_chat_template(g_model, nullptr);
    int32_t required = llama_chat_apply_template(
        chat_template, messages.data(), messages.size(), true, nullptr, 0);
    if (required >= 0) {
        std::vector<char> buffer(static_cast<size_t>(required) + 1);
        int32_t written = llama_chat_apply_template(
            chat_template, messages.data(), messages.size(), true,
            buffer.data(), static_cast<int32_t>(buffer.size()));
        if (written >= 0) return std::string(buffer.data(), static_cast<size_t>(written));
    }

    __android_log_write(ANDROID_LOG_WARN, TAG, "Model chat template could not be applied");
    return {};
}

bool read_messages(
    JNIEnv * env,
    jobjectArray role_array,
    jobjectArray content_array,
    std::vector<std::string> & roles,
    std::vector<std::string> & contents
) {
    const jsize role_count = env->GetArrayLength(role_array);
    const jsize content_count = env->GetArrayLength(content_array);
    if (role_count == 0 || role_count != content_count) return false;
    roles.reserve(role_count);
    contents.reserve(content_count);
    for (jsize i = 0; i < role_count; ++i) {
        auto role = static_cast<jstring>(env->GetObjectArrayElement(role_array, i));
        auto content = static_cast<jstring>(env->GetObjectArrayElement(content_array, i));
        roles.push_back(from_jstring(env, role));
        contents.push_back(from_jstring(env, content));
        env->DeleteLocalRef(role);
        env->DeleteLocalRef(content);
    }
    return true;
}

int decode_tokens(const std::vector<llama_token> & tokens) {
    const int32_t batch_size = static_cast<int32_t>(llama_n_batch(g_context));
    for (size_t offset = 0; offset < tokens.size(); offset += batch_size) {
        if (g_stop.load()) return 2;
        const int32_t count = std::min<int32_t>(
            batch_size, static_cast<int32_t>(tokens.size() - offset));
        llama_batch batch = llama_batch_get_one(
            const_cast<llama_token *>(tokens.data() + offset), count);
        const int result = llama_decode(g_context, batch);
        if (result != 0) return result;
    }
    return 0;
}

#ifndef LLMHUB_SNAPDRAGON
// The source build has no CPU backend linked in: CMake builds one libllmhub_ggml-cpu-<variant>.so
// per ARM feature level (GGML_CPU_ALL_VARIANTS). Load the variant with the highest
// ggml_backend_score() on this CPU (0 means it needs a feature the CPU lacks), the same choice
// ggml_backend_load_best() makes for upstream libggml-cpu-*.so names.
bool load_cpu_backend(const std::string & library_dir) {
    if (ggml_backend_reg_by_name("CPU") != nullptr) return true;
    constexpr const char * prefix = "libllmhub_ggml-cpu-";
    constexpr const char * suffix = ".so";
    DIR * dir = opendir(library_dir.c_str());
    if (dir == nullptr) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Cannot list native libraries in %s", library_dir.c_str());
        return false;
    }
    std::string best_path;
    int best_score = 0;
    while (const dirent * entry = readdir(dir)) {
        const std::string name = entry->d_name;
        if (name.rfind(prefix, 0) != 0 || name.size() <= std::strlen(suffix) ||
            name.compare(name.size() - std::strlen(suffix), std::string::npos, suffix) != 0) {
            continue;
        }
        const std::string path = library_dir + "/" + name;
        void * handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr) {
            __android_log_print(ANDROID_LOG_WARN, TAG, "Cannot open %s: %s", name.c_str(), dlerror());
            continue;
        }
        auto score_fn = reinterpret_cast<int (*)()>(dlsym(handle, "ggml_backend_score"));
        const int score = score_fn != nullptr ? score_fn() : 0;
        dlclose(handle);
        __android_log_print(ANDROID_LOG_DEBUG, TAG, "CPU variant %s score %d", name.c_str(), score);
        if (score > best_score) {
            best_score = score;
            best_path = path;
        }
    }
    closedir(dir);
    if (best_path.empty() || ggml_backend_load(best_path.c_str()) == nullptr) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "No CPU backend variant loaded from %s", library_dir.c_str());
        return false;
    }
    __android_log_print(
        ANDROID_LOG_INFO, TAG, "CPU backend: %s (score %d)",
        best_path.substr(best_path.rfind('/') + 1).c_str(), best_score);
    return true;
}
#endif

} // namespace

#ifndef LLMHUB_SNAPDRAGON
extern "C" JNIEXPORT jboolean JNICALL
LLAMA_JNI(nativeHasIlrcpc)(JNIEnv *, jobject) {
    return (getauxval(AT_HWCAP) & HWCAP_ILRCPC) != 0 ? JNI_TRUE : JNI_FALSE;
}
#endif

extern "C" JNIEXPORT jint JNICALL
LLAMA_JNI(nativeInit)(JNIEnv * env, jobject, jstring library_dir, jstring htp_dir) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    if (!g_backend_initialized) {
        llama_log_set(log_callback, nullptr);
#ifdef LLMHUB_SNAPDRAGON
        const std::string htp_path = from_jstring(env, htp_dir);
        if (!htp_path.empty()) {
            const char * old_path = std::getenv("ADSP_LIBRARY_PATH");
            const std::string path = htp_path + (old_path != nullptr ? ";" + std::string(old_path) : "");
            setenv("ADSP_LIBRARY_PATH", path.c_str(), 1);
        }
        const std::string native_path = from_jstring(env, library_dir);
        ggml_backend_load_all_from_path(native_path.c_str());
#else
        (void) htp_dir;
        // libllmhub_llama_cpu and libllmhub_llama_vulkan share one ggml, so whichever loads
        // first registers the CPU variant. Only the Vulkan runtime loads the Vulkan module: a CPU
        // load must not probe a GPU driver.
        const std::string native_path = from_jstring(env, library_dir);
        if (!load_cpu_backend(native_path)) return 1;
#ifdef LLMHUB_VULKAN
        if (ggml_backend_reg_by_name("Vulkan") == nullptr &&
            ggml_backend_load((native_path + "/libllmhub_ggml-vulkan.so").c_str()) == nullptr) {
            __android_log_write(ANDROID_LOG_ERROR, TAG, "Vulkan backend did not load");
            return 1;
        }
#endif
#endif
        llama_backend_init();
        g_backend_initialized = true;
    }
    return 0;
}

extern "C" JNIEXPORT jint JNICALL
LLAMA_JNI(nativeLoadModel)(
    JNIEnv * env, jobject, jstring model_path, jstring mmproj_path,
    jint context_size, jint thread_count, jstring device_name, jint gpu_layers, jint flash_attention) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    unload_model();
    const std::string path = from_jstring(env, model_path);

    llama_model_params model_params = llama_model_default_params();
#if defined(LLMHUB_SNAPDRAGON) || defined(LLMHUB_VULKAN)
    const std::string requested_device = from_jstring(env, device_name);
    // No device: the text model on the CPU, in this runtime only for a speech projector on its GPU or NPU.
    ggml_backend_dev_t selected_device = requested_device.empty() ? nullptr : ggml_backend_dev_by_name(requested_device.c_str());
    if (!requested_device.empty() && selected_device == nullptr) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Requested accelerator unavailable: %s", requested_device.c_str());
        return 3;
    }
    ggml_backend_dev_t selected_devices[] = {selected_device, nullptr};
    model_params.devices = selected_devices;
    model_params.n_gpu_layers = selected_device == nullptr ? 0 : std::max(0, static_cast<int>(gpu_layers));
#else
    (void) device_name;
    (void) gpu_layers;
    // An empty device list keeps the model off a Vulkan device that the Vulkan runtime may have
    // registered in the shared ggml earlier in this process.
    ggml_backend_dev_t no_devices[] = {nullptr};
    model_params.devices = no_devices;
    model_params.n_gpu_layers = 0;
#endif
    g_model = llama_model_load_from_file(path.c_str(), model_params);
    if (g_model == nullptr) return 1;

    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = static_cast<uint32_t>(context_size);
    context_params.n_batch = static_cast<uint32_t>(std::min(context_size, 512));
    context_params.n_ubatch = context_params.n_batch;
    context_params.n_threads = thread_count;
    context_params.n_threads_batch = thread_count;
    context_params.flash_attn_type = flash_attention < 0 ? LLAMA_FLASH_ATTN_TYPE_AUTO
        : flash_attention == 0 ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_ENABLED;
    // A stop (nativeStop/Reset/Unload) also aborts a prompt batch partway through on the CPU backend.
    // Between-batch checks alone left a reply running for a whole batch: ~7 s per 512 tokens with
    // LFM3's 256k context on a Tab S9+, so leaving or switching chats mid-prompt waited that long.
    // Only while the prompt is evaluated: aborting a one-token decode mid-graph bought nothing (a token
    // takes ~50 ms and the stop is checked between tokens) and made the following unload stall the app's
    // main thread for up to 1.5 s on the Tab S9+.
    context_params.abort_callback = [](void *) { return g_in_prompt.load() && g_stop.load(); };
    context_params.abort_callback_data = nullptr;
    const std::string projector_path = from_jstring(env, mmproj_path);
    // An LFM3 speech model's voice conversation transcribes each turn in a second sequence (llmhub_voice.h),
    // which shares the cache with the conversation.
    const bool speech_projector = !projector_path.empty() && mtmd_get_cap_from_file(projector_path.c_str()).gen_audio;
    if (speech_projector) {
        context_params.n_seq_max = 2;
        context_params.kv_unified = true;
    }
    g_context = llama_init_from_model(g_model, context_params);
    if (g_context == nullptr) {
        unload_model();
        return 2;
    }

    if (!projector_path.empty()) {
        mtmd_helper_log_set(log_callback, nullptr);
        mtmd_context_params mtmd_params = mtmd_context_params_default();
        mtmd_params.use_gpu = model_params.n_gpu_layers > 0;
#if defined(LLMHUB_SNAPDRAGON) || defined(LLMHUB_VULKAN)
        // Keep the vision encoder on the same explicitly selected accelerator as the text model.
        // Without this, mtmd picks the first GPU backend (often OpenCL even for HTP0 requests).
        mtmd_params.device = selected_device;
        std::string projector_device = requested_device;
        if (speech_projector) {
            // An LFM3 speech projector runs where the user chose (Live Camera's Audio Backend, the CPU by default).
            // On HTP0 its voice came out as noise on the Tab S9+ (the text was right); the owner keeps the choice.
            projector_device = g_speech_projector_device;
            mtmd_params.device = projector_device.empty() ? nullptr : ggml_backend_dev_by_name(projector_device.c_str());
            if (!projector_device.empty() && mtmd_params.device == nullptr) {
                __android_log_print(ANDROID_LOG_ERROR, TAG, "Requested audio accelerator unavailable: %s", projector_device.c_str());
                unload_model();
                return 4;
            }
            mtmd_params.use_gpu = mtmd_params.device != nullptr;
            if (mtmd_params.device != nullptr && mtmd_params.device != selected_device) {
                // Nothing has started this device yet: llama.cpp starts the text model's device when it creates the
                // context, and mtmd allocates its weights before it makes its own backend. On a GPUOpenCL projector
                // with the text model on HTP0 that weight allocation crashed (SIGSEGV in libggml-opencl, Tab S9+).
                g_projector_backend = ggml_backend_dev_init(mtmd_params.device, nullptr);
                if (g_projector_backend == nullptr) {
                    __android_log_print(ANDROID_LOG_ERROR, TAG, "Audio accelerator did not start: %s", projector_device.c_str());
                    unload_model();
                    return 4;
                }
            }
        }
        __android_log_print(ANDROID_LOG_INFO, TAG, "%s device: %s", speech_projector ? "Speech projector" : "Vision encoder",
                            mtmd_params.device == nullptr ? "CPU" : projector_device.c_str());
#endif
        mtmd_params.n_threads = thread_count;
        mtmd_params.print_timings = true;
        if (speech_projector) {
            // LFM3 speech models see at most Live Camera's small frames (384 px, about 110 tokens); the vision encoder's
            // working memory is sized for the largest image (LFM3 Omni: native resolution, up to 2,048 tokens).
            mtmd_params.image_max_tokens = 256;
        }
        g_alloc_failed = false;
        g_mtmd = mtmd_init_from_file(projector_path.c_str(), g_model, mtmd_params);
#if defined(LLMHUB_SNAPDRAGON) || defined(LLMHUB_VULKAN)
        if (g_mtmd != nullptr && mtmd_params.use_gpu && g_alloc_failed) {
            // The encoder's compute buffer did not fit on the accelerator (LFM3 VL warms up at
            // 1472x1472 and Adreno OpenCL has no flash attention for it, so it asks for one 4.4 GB
            // buffer). On a GPU, run the encoder on the CPU and keep the text model on the GPU.
            // An NPU request never moves the encoder to the CPU: it fails the projector load instead.
            mtmd_free(g_mtmd);
            g_mtmd = nullptr;
            if (projector_device.rfind("HTP", 0) == 0) {
                __android_log_write(ANDROID_LOG_ERROR, TAG, "Vision encoder does not fit on the NPU");
            } else {
                __android_log_write(ANDROID_LOG_WARN, TAG, "Vision encoder does not fit on the GPU; using the CPU for it");
                mtmd_params.use_gpu = false;
                mtmd_params.device = nullptr;
                g_mtmd = mtmd_init_from_file(projector_path.c_str(), g_model, mtmd_params);
            }
        }
#endif
        // A vision projector, or the audio projector of a speech model (LFM3-Audio has no vision).
        if (g_mtmd == nullptr || !(mtmd_support_vision(g_mtmd) || mtmd_support_audio(g_mtmd))) {
            __android_log_print(
                ANDROID_LOG_ERROR, TAG, "Failed to load vision projector: %s", projector_path.c_str());
            if (g_mtmd != nullptr) {
                mtmd_free(g_mtmd);
                g_mtmd = nullptr;
            }
#if defined(LLMHUB_SNAPDRAGON) || defined(LLMHUB_VULKAN)
            // An accelerator vision failure should trigger the CPU retry, not a
            // successful but unexpectedly text-only load.
            unload_model();
            return 4;
#endif
        } else {
            __android_log_print(
                ANDROID_LOG_INFO, TAG, "Loaded vision projector: %s", projector_path.c_str());
        }
    }
    return 0;
}

extern "C" JNIEXPORT void JNICALL
LLAMA_JNI(nativeSetSpeechProjectorDevice)(JNIEnv * env, jobject, jstring device_name) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    g_speech_projector_device = from_jstring(env, device_name);
}

extern "C" JNIEXPORT jboolean JNICALL
LLAMA_JNI(nativeSupportsVision)(JNIEnv *, jobject) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    return g_mtmd != nullptr && mtmd_support_vision(g_mtmd) ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jstring JNICALL
LLAMA_JNI(nativeMediaMarker)(JNIEnv * env, jobject) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    return env->NewStringUTF(mtmd_default_marker());
}

extern "C" JNIEXPORT jstring JNICALL
LLAMA_JNI(nativeFormatChat)(
    JNIEnv * env, jobject, jobjectArray role_array, jobjectArray content_array) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    if (g_model == nullptr) return nullptr;
    std::vector<std::string> roles;
    std::vector<std::string> contents;
    if (!read_messages(env, role_array, content_array, roles, contents)) return nullptr;
    const std::string formatted = format_chat(roles, contents);
    if (formatted.empty()) return nullptr;
    return env->NewStringUTF(formatted.c_str());
}

extern "C" JNIEXPORT jint JNICALL
LLAMA_JNI(nativeStartCompletion)(
    JNIEnv * env, jobject, jstring formatted_prompt, jobjectArray image_path_array,
    jint max_tokens, jfloat temperature, jint top_k, jfloat top_p, jstring grammar) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    if (g_model == nullptr || g_context == nullptr) return 1;

    g_stop.store(false);
    g_generated = 0;
    const int32_t requested_max_tokens = std::max(1, static_cast<int32_t>(max_tokens));
    g_utf8_buffer.clear();
    llama_memory_clear(llama_get_memory(g_context), false);

    free_sampler();
    g_sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (lhv_supports_speech(g_mtmd)) {
        // An LFM3 speech model answers chat in text: it must not switch to speech (the model cards' text mode).
        int32_t ids[4];
        const int32_t n = lhv_speech_switch_tokens(llama_model_get_vocab(g_model), ids, 4);
        std::vector<llama_logit_bias> bias;
        for (int32_t i = 0; i < n; ++i) bias.push_back({ids[i], -INFINITY});
        if (!bias.empty()) {
            llama_sampler_chain_add(g_sampler, llama_sampler_init_logit_bias(
                llama_vocab_n_tokens(llama_model_get_vocab(g_model)), static_cast<int32_t>(bias.size()), bias.data()));
        }
    }
    llama_sampler_chain_add(g_sampler, llama_sampler_init_top_k(std::max(1, static_cast<int32_t>(top_k))));
    llama_sampler_chain_add(g_sampler, llama_sampler_init_top_p(
        std::clamp(static_cast<float>(top_p), 0.0f, 1.0f), 1));
    llama_sampler_chain_add(g_sampler, llama_sampler_init_temp(
        std::max(0.0f, static_cast<float>(temperature))));
    llama_sampler_chain_add(g_sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    const std::string grammar_text = from_jstring(env, grammar);
    if (!grammar_text.empty()) {
        g_grammar = llama_sampler_init_grammar(llama_model_get_vocab(g_model), grammar_text.c_str(), "root");
        // An invalid grammar is a caller bug; generate unconstrained rather than fail the reply.
        if (g_grammar == nullptr) __android_log_print(ANDROID_LOG_ERROR, TAG, "Output grammar rejected; generating without it");
    }

    const std::string prompt = from_jstring(env, formatted_prompt);
    if (prompt.empty()) return 2;

    const jsize image_count = image_path_array == nullptr ? 0 : env->GetArrayLength(image_path_array);
    if (image_count > 0) {
        // Images need a vision projector; an LFM3 speech model's audio needs its audio encoder (mtmd reads WAV files).
        if (g_mtmd == nullptr || !(mtmd_support_vision(g_mtmd) || mtmd_support_audio(g_mtmd))) return 6;

        std::vector<mtmd_helper_bitmap_wrapper> bitmap_wrappers;
        std::vector<const mtmd_bitmap *> bitmaps;
        bitmap_wrappers.reserve(static_cast<size_t>(image_count));
        bitmaps.reserve(static_cast<size_t>(image_count));
        for (jsize i = 0; i < image_count; ++i) {
            auto path_value = static_cast<jstring>(env->GetObjectArrayElement(image_path_array, i));
            const std::string path = from_jstring(env, path_value);
            env->DeleteLocalRef(path_value);
            // A video the app sampled itself (phones have no ffmpeg): mtmd picks its model's frames from it.
            mtmd_helper_init_opt media_opt = mtmd_helper_init_opt_default();
            media_opt.video_params.decoder = lhv_raw_video_decoder();
            mtmd_helper_bitmap_wrapper wrapper =
                mtmd_helper_bitmap_init_from_file(g_mtmd, path.c_str(), false, media_opt);
            if (wrapper.bitmap == nullptr) {
                for (auto & loaded : bitmap_wrappers) {
                    mtmd_bitmap_free(loaded.bitmap);
                    if (loaded.video_ctx != nullptr) mtmd_helper_video_free(loaded.video_ctx);
                }
                return 7;
            }
            bitmaps.push_back(wrapper.bitmap);
            bitmap_wrappers.push_back(wrapper);
        }

        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        mtmd_input_text input_text{
            prompt.data(),
            prompt.size(),
            true,
            true,
        };
        const int32_t tokenize_result = mtmd_tokenize(
            g_mtmd, chunks, &input_text, bitmaps.data(), bitmaps.size());
        for (auto & loaded : bitmap_wrappers) {
            mtmd_bitmap_free(loaded.bitmap);
            if (loaded.video_ctx != nullptr) mtmd_helper_video_free(loaded.video_ctx);
        }
        if (tokenize_result != 0) {
            mtmd_input_chunks_free(chunks);
            __android_log_print(
                ANDROID_LOG_ERROR, TAG, "Vision prompt tokenization failed with code %d", tokenize_result);
            return 8;
        }

        const int32_t context_size = static_cast<int32_t>(llama_n_ctx(g_context));
        const size_t prompt_tokens = mtmd_helper_get_n_tokens(chunks);
        if (prompt_tokens >= static_cast<size_t>(context_size)) {
            mtmd_input_chunks_free(chunks);
            __android_log_print(
                ANDROID_LOG_ERROR,
                TAG,
                "Vision prompt needs %zu tokens but context is %d",
                prompt_tokens,
                context_size);
            return 9;
        }

        g_max_tokens = std::max(
            1,
            std::min(requested_max_tokens, context_size - static_cast<int32_t>(prompt_tokens)));
        llama_pos new_n_past = 0;
        g_in_prompt.store(true);
        const int32_t eval_result = mtmd_helper_eval_chunks(
            g_mtmd,
            g_context,
            chunks,
            0,
            0,
            static_cast<int32_t>(llama_n_batch(g_context)),
            true,
            &new_n_past);
        g_in_prompt.store(false);
        mtmd_input_chunks_free(chunks);
        if (eval_result != 0 && g_stop.load()) return kStoppedDuringPrompt;
        if (eval_result != 0) {
            __android_log_print(
                ANDROID_LOG_ERROR, TAG, "Vision prompt evaluation failed with code %d", eval_result);
            return 10;
        }
        __android_log_print(
            ANDROID_LOG_DEBUG,
            TAG,
            "Starting vision completion with %zu prompt tokens, %d images, and room for %d/%d output tokens",
            prompt_tokens,
            image_count,
            g_max_tokens,
            requested_max_tokens);
        g_decode_start_us = now_us();
        return 0;
    }

    const llama_vocab * vocab = llama_model_get_vocab(g_model);
    int32_t token_count = llama_tokenize(
        vocab, prompt.data(), static_cast<int32_t>(prompt.size()), nullptr, 0, true, true);
    if (token_count >= 0) return 3;
    token_count = -token_count;
    std::vector<llama_token> tokens(static_cast<size_t>(token_count));
    token_count = llama_tokenize(
        vocab, prompt.data(), static_cast<int32_t>(prompt.size()),
        tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
    if (token_count < 0) return 4;
    tokens.resize(static_cast<size_t>(token_count));

    const int32_t context_size = static_cast<int32_t>(llama_n_ctx(g_context));
    // Preserve the conversation first. The requested response length is only a ceiling; it must
    // not evict chat history before generation has even started. Keep one context slot for the
    // first generated token and cap the response to whatever remains after prompt evaluation.
    const int32_t prompt_limit = std::max(1, context_size - 1);
    if (static_cast<int32_t>(tokens.size()) > prompt_limit) {
        const size_t remove_count = tokens.size() - static_cast<size_t>(prompt_limit);
        const llama_token first = tokens.front();
        tokens.erase(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(remove_count));
        // Preserve the tokenizer's leading special token while retaining the newest context.
        if (!tokens.empty()) tokens.front() = first;
        __android_log_write(ANDROID_LOG_WARN, TAG, "Prompt truncated to fit CPU fallback context");
    }

    g_max_tokens = std::max(
        1,
        std::min(requested_max_tokens, context_size - static_cast<int32_t>(tokens.size())));
    __android_log_print(
        ANDROID_LOG_DEBUG,
        TAG,
        "Starting completion with %d prompt tokens and room for %d/%d requested output tokens",
        static_cast<int32_t>(tokens.size()),
        g_max_tokens,
        requested_max_tokens);

    g_in_prompt.store(true);
    const int decode_result = decode_tokens(tokens);
    g_in_prompt.store(false);
    if (decode_result != 0) return g_stop.load() ? kStoppedDuringPrompt : 5;
    g_decode_start_us = now_us();
    return 0;
}

extern "C" JNIEXPORT jstring JNICALL
LLAMA_JNI(nativeNextToken)(JNIEnv * env, jobject) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    if (g_context == nullptr || g_sampler == nullptr || g_stop.load() || g_generated >= g_max_tokens) {
        return nullptr;
    }

    const llama_vocab * vocab = llama_model_get_vocab(g_model);
    llama_token token = sample_next(vocab);
    if (llama_vocab_is_eog(vocab, token)) return nullptr;

    int32_t piece_size = llama_token_to_piece(vocab, token, nullptr, 0, 0, true);
    if (piece_size < 0) piece_size = -piece_size;
    std::vector<char> piece(static_cast<size_t>(piece_size) + 1);
    const int32_t written = llama_token_to_piece(
        vocab, token, piece.data(), static_cast<int32_t>(piece.size()), 0, true);
    if (written > 0) g_utf8_buffer.append(piece.data(), static_cast<size_t>(written));

    llama_batch batch = llama_batch_get_one(&token, 1);
    if (llama_decode(g_context, batch) != 0) return nullptr;
    ++g_generated;

    if (!valid_utf8(g_utf8_buffer)) return env->NewStringUTF("");
    jstring result = env->NewStringUTF(g_utf8_buffer.c_str());
    g_utf8_buffer.clear();
    return result;
}

extern "C" JNIEXPORT void JNICALL
LLAMA_JNI(nativeStop)(JNIEnv *, jobject) {
    g_stop.store(true);
    lhv_stop(g_voice.load());
}

extern "C" JNIEXPORT void JNICALL
LLAMA_JNI(nativeReset)(JNIEnv *, jobject) {
    g_stop.store(true);
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    if (g_context != nullptr) llama_memory_clear(llama_get_memory(g_context), false);
    if (g_sampler != nullptr) llama_sampler_reset(g_sampler);
}

extern "C" JNIEXPORT void JNICALL
LLAMA_JNI(nativeUnload)(JNIEnv *, jobject) {
    g_stop.store(true);
    lhv_stop(g_voice.load());
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    unload_model();
}

extern "C" JNIEXPORT jdouble JNICALL
LLAMA_JNI(nativeDecodeSpeed)(JNIEnv *, jobject) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    const int64_t elapsed = now_us() - g_decode_start_us;
    return elapsed > 0 ? static_cast<double>(g_generated) * 1000000.0 / static_cast<double>(elapsed) : 0.0;
}

extern "C" JNIEXPORT jint JNICALL
LLAMA_JNI(nativeModelEpoch)(JNIEnv *, jobject) {
    return g_epoch.load();
}

// Per-token hidden states (after the final norm) of a text, from a model loaded just for this call and freed
// before returning, so it never touches the chat model (g_model). SANA-Video encodes its prompt with Gemma-2
// this way. Returns n_tokens * n_embd floats, or null on failure. nativeInit must have run.
extern "C" JNIEXPORT jfloatArray JNICALL
LLAMA_JNI(nativeTokenEmbeddings)(JNIEnv * env, jobject, jstring model_path, jstring text, jint max_tokens, jint thread_count) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    if (!g_backend_initialized) return nullptr;
    const std::string path = from_jstring(env, model_path);
    const std::string input = from_jstring(env, text);
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path.c_str(), mparams);
    if (model == nullptr) return nullptr;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(static_cast<size_t>(std::max(8, (int) max_tokens + 8)));
    int n = llama_tokenize(vocab, input.c_str(), (int32_t) input.size(), tokens.data(), (int32_t) tokens.size(), true, false);
    if (n < 0) n = 0;
    n = std::min(n, (int) max_tokens);
    jfloatArray result = nullptr;
    if (n > 0) {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = std::max(64, n + 8);
        cparams.n_batch = cparams.n_ctx;
        cparams.n_ubatch = cparams.n_ctx;
        cparams.n_threads = thread_count > 0 ? thread_count : 4;
        cparams.n_threads_batch = cparams.n_threads;
        cparams.embeddings = true;
        cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        llama_context * ctx = llama_init_from_model(model, cparams);
        if (ctx != nullptr) {
            llama_batch batch = llama_batch_init(n, 0, 1);
            for (int i = 0; i < n; i++) {
                batch.token[i] = tokens[i];
                batch.pos[i] = i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = true;
            }
            batch.n_tokens = n;
            if (llama_decode(ctx, batch) == 0) {
                const int dim = llama_model_n_embd(model);
                std::vector<float> out(static_cast<size_t>(n) * dim);
                bool ok = true;
                for (int i = 0; i < n && ok; i++) {
                    const float * e = llama_get_embeddings_ith(ctx, i);
                    if (e == nullptr) ok = false;
                    else std::memcpy(out.data() + static_cast<size_t>(i) * dim, e, sizeof(float) * dim);
                }
                if (ok) {
                    result = env->NewFloatArray(static_cast<jsize>(out.size()));
                    if (result != nullptr) env->SetFloatArrayRegion(result, 0, static_cast<jsize>(out.size()), out.data());
                }
            }
            llama_batch_free(batch);
            llama_free(ctx);
        }
    }
    llama_model_free(model);
    return result;
}

// ---- Spoken conversation with an LFM3 speech model (llmhub_voice.h) ----
// Results are llmhub_voice.h's LHV_* codes. The Kotlin side is LlamaCppVoiceSession.

extern "C" JNIEXPORT jboolean JNICALL
LLAMA_JNI(nativeSupportsSpeech)(JNIEnv *, jobject) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    return lhv_supports_speech(g_mtmd) ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jint JNICALL
LLAMA_JNI(nativeVoiceOpen)(JNIEnv * env, jobject, jstring system_prompt, jboolean think_header) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    close_voice();
    if (g_context == nullptr) return LHV_ERROR;
    lhv_session * voice = lhv_session_create(g_context, g_mtmd, think_header ? 1 : 0);
    if (voice == nullptr) return LHV_UNSUPPORTED;
    g_voice.store(voice);
    g_stop.store(false);
    const std::string system = from_jstring(env, system_prompt);
    return lhv_reset(voice, system.c_str());
}

extern "C" JNIEXPORT jint JNICALL
LLAMA_JNI(nativeVoiceSetRepeatPenalty)(JNIEnv *, jobject, jfloat penalty, jint last_n) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    lhv_session * voice = g_voice.load();
    if (voice == nullptr) return LHV_ERROR;
    return lhv_set_repeat_penalty(voice, penalty, last_n);
}

extern "C" JNIEXPORT jint JNICALL
LLAMA_JNI(nativeVoiceWarmup)(JNIEnv *, jobject, jint width, jint height) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    lhv_session * voice = g_voice.load();
    if (voice == nullptr) return LHV_ERROR;
    const auto start = std::chrono::steady_clock::now();
    const int32_t result = lhv_warmup(voice, width, height);
    __android_log_print(ANDROID_LOG_INFO, TAG, "Voice warm-up: %.0f ms, result %d",
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(), result);
    return result;
}

extern "C" JNIEXPORT jint JNICALL
LLAMA_JNI(nativeVoiceReset)(JNIEnv * env, jobject, jstring system_prompt) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    lhv_session * voice = g_voice.load();
    if (voice == nullptr) return LHV_ERROR;
    g_stop.store(false);
    const std::string system = from_jstring(env, system_prompt);
    return lhv_reset(voice, system.c_str());
}

extern "C" JNIEXPORT jint JNICALL
LLAMA_JNI(nativeVoiceAddTextTurn)(JNIEnv * env, jobject, jstring user_text, jstring assistant_text) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    lhv_session * voice = g_voice.load();
    if (voice == nullptr) return LHV_ERROR;
    const std::string user = from_jstring(env, user_text);
    const std::string assistant = from_jstring(env, assistant_text);
    return lhv_add_text_turn(voice, user.c_str(), assistant.c_str());
}

// pcm: mono F32 at 16 kHz. frames: RGB24 camera frames (widths[i] * heights[i] * 3 bytes), may be null. text: what the
// user said, written down; when set the turn is the frames and this text instead of the audio (Live Camera).
extern "C" JNIEXPORT jint JNICALL
LLAMA_JNI(nativeVoiceUserTurn)(
    JNIEnv * env, jobject, jfloatArray pcm, jobjectArray frames, jintArray widths, jintArray heights, jstring text) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    lhv_session * voice = g_voice.load();
    if (voice == nullptr) return LHV_ERROR;
    g_stop.store(false);
    std::vector<float> samples(pcm != nullptr ? static_cast<size_t>(env->GetArrayLength(pcm)) : 0);
    if (!samples.empty()) env->GetFloatArrayRegion(pcm, 0, static_cast<jsize>(samples.size()), samples.data());
    const jsize n_frames = frames != nullptr ? env->GetArrayLength(frames) : 0;
    std::vector<std::vector<uint8_t>> rgb(static_cast<size_t>(n_frames));
    std::vector<lhv_frame> lframes;
    if (n_frames > 0) {
        std::vector<jint> w(static_cast<size_t>(n_frames)), h(static_cast<size_t>(n_frames));
        env->GetIntArrayRegion(widths, 0, n_frames, w.data());
        env->GetIntArrayRegion(heights, 0, n_frames, h.data());
        for (jsize i = 0; i < n_frames; ++i) {
            auto bytes = static_cast<jbyteArray>(env->GetObjectArrayElement(frames, i));
            const jsize len = env->GetArrayLength(bytes);
            if (len != w[i] * h[i] * 3) {
                env->DeleteLocalRef(bytes);
                return LHV_ERROR;
            }
            rgb[i].resize(static_cast<size_t>(len));
            env->GetByteArrayRegion(bytes, 0, len, reinterpret_cast<jbyte *>(rgb[i].data()));
            env->DeleteLocalRef(bytes);
            lframes.push_back({rgb[i].data(), w[i], h[i]});
        }
    }
    const int64_t start = now_us();
    g_in_prompt.store(true);
    std::string said;
    if (text != nullptr) {
        const char * chars = env->GetStringUTFChars(text, nullptr);
        if (chars != nullptr) { said = chars; env->ReleaseStringUTFChars(text, chars); }
    }
    int32_t ret = text != nullptr
        ? lhv_user_turn_text(voice, said.c_str(), lframes.data(), static_cast<int32_t>(lframes.size()))
        : lhv_user_turn(voice, samples.data(), samples.size(), lframes.data(), static_cast<int32_t>(lframes.size()));
    g_in_prompt.store(false);
    if (ret == LHV_ERROR && g_stop.load()) ret = LHV_STOPPED;
    double tokenize_ms = 0, eval_ms = 0;
    lhv_last_media_timing(voice, &tokenize_ms, &eval_ms);
    __android_log_print(ANDROID_LOG_INFO, TAG, "Voice turn: %.2f s audio, %d frames, prefill %.0f ms (tokenize %.0f ms, read %.0f ms), n_past %d, result %d",
        samples.size() / 16000.0, static_cast<int>(lframes.size()), (now_us() - start) / 1000.0, tokenize_ms, eval_ms,
        lhv_n_past(voice), ret);
    return ret;
}

static bool g_reply_audio_seen = false;

extern "C" JNIEXPORT jint JNICALL
LLAMA_JNI(nativeVoiceRespondStart)(JNIEnv *, jobject, jint max_steps, jint mode) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    lhv_session * voice = g_voice.load();
    if (voice == nullptr) return LHV_ERROR;
    if (g_stop.load()) return LHV_STOPPED;
    g_decode_start_us = now_us();
    g_generated = 0;
    g_reply_audio_seen = false;
    const int32_t ret = lhv_respond_start_mode(voice, max_steps, mode);
    // Timing of the reply's start (the first reply of a session was ~2 s slower to speak on HTP0).
    __android_log_print(ANDROID_LOG_INFO, TAG, "Voice reply start (mode %d): %.0f ms, result %d", mode, (now_us() - g_decode_start_us) / 1000.0, ret);
    return ret;
}

// One text token or audio frame; read its output with nativeVoiceText / nativeVoicePcm.
extern "C" JNIEXPORT jint JNICALL
LLAMA_JNI(nativeVoiceRespondStep)(JNIEnv *, jobject) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    lhv_session * voice = g_voice.load();
    g_voice_text.clear();
    g_voice_pcm.clear();
    if (voice == nullptr) return LHV_ERROR;
    if (g_stop.load()) lhv_stop(voice);
    const char * text = nullptr;
    size_t text_len = 0;
    const float * pcm = nullptr;
    size_t n_pcm = 0;
    const int64_t step_start = now_us();
    const int32_t ret = lhv_respond_step(voice, &text, &text_len, &pcm, &n_pcm);
    if (text_len > 0) g_voice_text.assign(text, text_len);
    if (n_pcm > 0) g_voice_pcm.assign(pcm, pcm + n_pcm);
    ++g_generated;
    // The first steps of the reply and the step that brings its first audio, timed.
    if (g_generated <= 3 || (n_pcm > 0 && !g_reply_audio_seen)) {
        __android_log_print(ANDROID_LOG_INFO, TAG, "Voice reply step %d: %.0f ms (%s), %.0f ms since reply start",
            g_generated, (now_us() - step_start) / 1000.0, n_pcm > 0 ? "audio" : (text_len > 0 ? "text" : "none"),
            (now_us() - g_decode_start_us) / 1000.0);
    }
    if (n_pcm > 0) g_reply_audio_seen = true;
    return ret;
}

// Ends a reply the caller stopped reading (cancelled), where it is.
extern "C" JNIEXPORT void JNICALL
LLAMA_JNI(nativeVoiceEndReply)(JNIEnv *, jobject) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    lhv_end_reply(g_voice.load());
}

extern "C" JNIEXPORT jstring JNICALL
LLAMA_JNI(nativeVoiceText)(JNIEnv * env, jobject) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    if (g_voice_text.empty() || !valid_utf8(g_voice_text)) return nullptr;
    return env->NewStringUTF(g_voice_text.c_str());
}

extern "C" JNIEXPORT jfloatArray JNICALL
LLAMA_JNI(nativeVoicePcm)(JNIEnv * env, jobject) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    if (g_voice_pcm.empty()) return nullptr;
    jfloatArray out = env->NewFloatArray(static_cast<jsize>(g_voice_pcm.size()));
    if (out != nullptr) env->SetFloatArrayRegion(out, 0, static_cast<jsize>(g_voice_pcm.size()), g_voice_pcm.data());
    return out;
}

// What was said in pcm (mono F32, 16 kHz), with LiquidAI's documented ASR prompt; null on failure. language: an English
// language name, or null to detect it. sink (LlamaCppTextSink, may be null) gets the text as it is written.
// The conversation is not touched.
struct TextSinkCall {
    JNIEnv * env;
    jobject sink;
    jmethodID on_text;
};

TextSinkCall text_sink(JNIEnv * env, jobject sink) {
    TextSinkCall call{env, sink, nullptr};
    if (sink != nullptr) {
        jclass cls = env->GetObjectClass(sink);
        call.on_text = env->GetMethodID(cls, "onText", "(Ljava/lang/String;)V");
        env->DeleteLocalRef(cls);
    }
    return call;
}

void text_sink_call(const char * text, void * user_data) {
    auto * c = static_cast<TextSinkCall *>(user_data);
    if (c->sink == nullptr || c->on_text == nullptr) return;
    jstring piece = c->env->NewStringUTF(text);
    c->env->CallVoidMethod(c->sink, c->on_text, piece);
    c->env->DeleteLocalRef(piece);
    if (c->env->ExceptionCheck()) c->env->ExceptionClear();
}

extern "C" JNIEXPORT jstring JNICALL
LLAMA_JNI(nativeVoiceTranscribe)(JNIEnv * env, jobject, jfloatArray pcm, jstring language, jobject sink) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    lhv_session * voice = g_voice.load();
    if (voice == nullptr || pcm == nullptr) return nullptr;
    g_stop.store(false);
    std::vector<float> samples(static_cast<size_t>(env->GetArrayLength(pcm)));
    env->GetFloatArrayRegion(pcm, 0, static_cast<jsize>(samples.size()), samples.data());
    const std::string lang = from_jstring(env, language);
    TextSinkCall call{env, sink, nullptr};
    if (sink != nullptr) {
        jclass cls = env->GetObjectClass(sink);
        call.on_text = env->GetMethodID(cls, "onText", "(Ljava/lang/String;)V");
        env->DeleteLocalRef(cls);
    }
    auto on_text = [](const char * text, void * user_data) {
        auto * c = static_cast<TextSinkCall *>(user_data);
        if (c->sink == nullptr || c->on_text == nullptr) return;
        jstring piece = c->env->NewStringUTF(text);
        c->env->CallVoidMethod(c->sink, c->on_text, piece);
        c->env->DeleteLocalRef(piece);
        if (c->env->ExceptionCheck()) c->env->ExceptionClear();
    };
    std::vector<char> buf(1 << 16);
    const int64_t start = now_us();
    const int32_t n = lhv_transcribe(voice, samples.data(), samples.size(), lang.empty() ? nullptr : lang.c_str(),
        sink != nullptr ? +on_text : nullptr, &call, buf.data(), buf.size());
    double tokenize_ms = 0, eval_ms = 0;
    lhv_last_media_timing(voice, &tokenize_ms, &eval_ms);
    __android_log_print(ANDROID_LOG_INFO, TAG, "Voice transcription: %.2f s audio in %.0f ms (tokenize %.0f ms, read %.0f ms), result %d",
        samples.size() / 16000.0, (now_us() - start) / 1000.0, tokenize_ms, eval_ms, n);
    if (n < 0) return nullptr;
    std::string text(buf.data(), static_cast<size_t>(n));
    if (!valid_utf8(text)) return nullptr;
    return env->NewStringUTF(text.c_str());
}

// Live transcription with LFM3 Audio (LiveASR, llmhub_voice.h). sink (LlamaCppTextSink) gets the text as it is written.
extern "C" JNIEXPORT jboolean JNICALL
LLAMA_JNI(nativeLiveAsrSupported)(JNIEnv *, jobject) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    return lhv_live_asr_supported(g_voice.load()) ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jint JNICALL
LLAMA_JNI(nativeLiveAsrStart)(JNIEnv *, jobject) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    lhv_session * voice = g_voice.load();
    if (voice == nullptr) return LHV_ERROR;
    g_stop.store(false);
    return lhv_live_asr_start(voice);
}

extern "C" JNIEXPORT jint JNICALL
LLAMA_JNI(nativeLiveAsrPush)(JNIEnv * env, jobject, jfloatArray pcm, jobject sink) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    lhv_session * voice = g_voice.load();
    if (voice == nullptr || pcm == nullptr) return LHV_ERROR;
    std::vector<float> samples(static_cast<size_t>(env->GetArrayLength(pcm)));
    env->GetFloatArrayRegion(pcm, 0, static_cast<jsize>(samples.size()), samples.data());
    TextSinkCall call = text_sink(env, sink);
    return lhv_live_asr_push(voice, samples.data(), samples.size(), text_sink_call, &call);
}

extern "C" JNIEXPORT jint JNICALL
LLAMA_JNI(nativeLiveAsrFinish)(JNIEnv * env, jobject, jobject sink) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    lhv_session * voice = g_voice.load();
    if (voice == nullptr) return LHV_ERROR;
    TextSinkCall call = text_sink(env, sink);
    return lhv_live_asr_finish(voice, text_sink_call, &call);
}

extern "C" JNIEXPORT void JNICALL
LLAMA_JNI(nativeLiveAsrCancel)(JNIEnv *, jobject) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    lhv_live_asr_cancel(g_voice.load());
}

extern "C" JNIEXPORT jint JNICALL
LLAMA_JNI(nativeVoiceSampleRate)(JNIEnv *, jobject) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    return lhv_output_sample_rate(g_voice.load());
}

extern "C" JNIEXPORT jintArray JNICALL
LLAMA_JNI(nativeVoiceContextUse)(JNIEnv * env, jobject) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    lhv_session * voice = g_voice.load();
    jint values[2] = {lhv_n_past(voice), lhv_n_ctx(voice)};
    jintArray out = env->NewIntArray(2);
    if (out != nullptr) env->SetIntArrayRegion(out, 0, 2, values);
    return out;
}

extern "C" JNIEXPORT void JNICALL
LLAMA_JNI(nativeVoiceClose)(JNIEnv *, jobject) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    close_voice();
}
