// See include/llmhub_voice.h.

#include "llmhub_voice.h"

#if __has_include(<llama/llama.h>)
#include <llama/llama.h>
#include <llama/mtmd.h>
#include <llama/mtmd-helper.h>
#else
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#endif

#include <algorithm>
#include <chrono>
#include <atomic>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr llama_seq_id kSeqChat = 0;
constexpr llama_seq_id kSeqAsr  = 1;
// room kept free for the reply when a turn goes in
constexpr int32_t kReplyReserve = 768;

const char * kUserHeader      = "<|im_start|>user\n";
const char * kTurnEnd         = "<|im_end|>\n";
const char * kAssistantHeader = "<|im_start|>assistant\n";
const char * kEmptyThink      = "<think></think>";

// length of the longest prefix of s that is complete UTF-8
size_t utf8_complete_prefix(const std::string & s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char) s[i];
        size_t n = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        if (i + n > s.size()) break;
        i += n;
    }
    return i;
}

} // namespace

struct lhv_session {
    llama_context * ctx = nullptr;
    mtmd_context * mctx = nullptr;
    const llama_model * model = nullptr;
    const llama_vocab * vocab = nullptr;
    bool think_header = false;

    mtmd_helper_gen_audio * gen = nullptr;
    llama_sampler * smpl = nullptr;

    std::atomic<bool> stop{false};
    llama_pos n_past = 0;
    // text that goes in before the next user turn (the end of the previous reply)
    std::string pending;
    // lhv_set_repeat_penalty; the earlier replies' text since the last reset
    float repeat_penalty = 1.0f;
    int32_t repeat_last_n = 0;
    std::string earlier_replies;

    // the reply being generated
    bool responding = false;
    llama_token sampled = LLAMA_TOKEN_NULL;
    std::vector<float> h_state;
    int32_t n_steps = 0;
    int32_t max_steps = 0;
    std::string text_bytes; // UTF-8 not yet complete
    std::string text_out;
    std::vector<float> pcm_out;
    double tokenize_ms = 0;
    double eval_ms = 0;

    // live transcription (lhv_live_asr_*)
    mtmd_audio_stream * live = nullptr;
    llama_sampler * live_smpl = nullptr;
    llama_token live_sampled = LLAMA_TOKEN_NULL;
    llama_pos live_pos = 0;
    std::string live_bytes; // UTF-8 not yet complete
    bool live_has_text = false;

    ~lhv_session() {
        close_live();
        if (smpl) llama_sampler_free(smpl);
        if (gen) mtmd_helper_gen_audio_free(gen);
    }

    int32_t n_ctx_seq() const { return (int32_t) llama_n_ctx_seq(ctx); }

    std::vector<llama_token> tokenize(const std::string & text, bool add_special) const {
        std::vector<llama_token> out(text.size() + 16);
        int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), out.data(), (int32_t) out.size(), add_special, true);
        if (n < 0) {
            out.resize((size_t) -n);
            n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), out.data(), (int32_t) out.size(), add_special, true);
        }
        out.resize(n > 0 ? (size_t) n : 0);
        return out;
    }

    // the token of a special piece such as "<|mixed_start|>", LLAMA_TOKEN_NULL if it is not one token
    llama_token special_token(const char * piece) const {
        const auto toks = tokenize(piece, false);
        return toks.size() == 1 ? toks[0] : LLAMA_TOKEN_NULL;
    }

    // decodes tokens on a sequence from position pos, logits of the last one if asked
    bool decode_tokens(const std::vector<llama_token> & toks, llama_seq_id seq, llama_pos & pos, bool logits_last) {
        const int32_t n_batch = (int32_t) llama_n_batch(ctx);
        for (size_t off = 0; off < toks.size(); off += (size_t) n_batch) {
            if (stop.load()) return false;
            const int32_t n = (int32_t) std::min<size_t>((size_t) n_batch, toks.size() - off);
            llama_batch batch = llama_batch_init(n, 0, 1);
            for (int32_t i = 0; i < n; i++) {
                batch.token[i] = toks[off + (size_t) i];
                batch.pos[i] = pos + i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = seq;
                batch.logits[i] = logits_last && off + (size_t) i == toks.size() - 1;
            }
            batch.n_tokens = n;
            const int ret = llama_decode(ctx, batch);
            llama_batch_free(batch);
            if (ret != 0) return false;
            pos += n;
        }
        return true;
    }

    // text and media (markers in text, bitmaps in order) on a sequence from position pos
    int32_t eval_media(const std::string & text, std::vector<mtmd_bitmap *> & bitmaps, bool add_special, llama_seq_id seq,
                       llama_pos & pos, bool logits_last, bool check_room) {
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        mtmd_input_text input{ text.c_str(), text.size(), add_special, true };
        std::vector<const mtmd_bitmap *> cbitmaps(bitmaps.begin(), bitmaps.end());
        using clock = std::chrono::steady_clock;
        const auto t0 = clock::now();
        int32_t ret = mtmd_tokenize(mctx, chunks, &input, cbitmaps.data(), cbitmaps.size());
        tokenize_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
        for (auto * b : bitmaps) mtmd_bitmap_free(b);
        bitmaps.clear();
        if (ret != 0) {
            mtmd_input_chunks_free(chunks);
            return LHV_ERROR;
        }
        if (check_room && pos + (int32_t) mtmd_helper_get_n_tokens(chunks) + kReplyReserve >= n_ctx_seq()) {
            mtmd_input_chunks_free(chunks);
            return LHV_CONTEXT_FULL;
        }
        llama_pos new_pos = pos;
        const auto t1 = clock::now();
        ret = mtmd_helper_eval_chunks(mctx, ctx, chunks, pos, seq, (int32_t) llama_n_batch(ctx), logits_last, &new_pos);
        eval_ms = std::chrono::duration<double, std::milli>(clock::now() - t1).count();
        mtmd_input_chunks_free(chunks);
        if (ret != 0) return stop.load() ? LHV_STOPPED : LHV_ERROR;
        pos = new_pos;
        return LHV_OK;
    }

    void sample_next() {
        sampled = LLAMA_TOKEN_NULL;
        if (!mtmd_helper_gen_audio_next_is_text(gen)) return;
        sampled = llama_sampler_sample(smpl, ctx, -1);
    }

    // control tokens (turn and mode switches) stay out of the text
    void add_piece(llama_token tok) {
        if (llama_vocab_is_control(vocab, tok)) return;
        char buf[256];
        const int32_t n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, false);
        if (n > 0) text_bytes.append(buf, (size_t) n);
        const size_t complete = utf8_complete_prefix(text_bytes);
        text_out.append(text_bytes, 0, complete);
        text_bytes.erase(0, complete);
    }

    void close_live() {
        if (live) mtmd_audio_stream_free(live);
        live = nullptr;
        if (live_smpl) llama_sampler_free(live_smpl);
        live_smpl = nullptr;
        llama_memory_seq_rm(llama_get_memory(ctx), kSeqAsr, -1, -1);
    }

    // Decodes the rows the stream has ready and samples one token after each step, as llama.cpp's server does for
    // live transcription; text tokens go to on_text. Returns LHV_OK (needs more audio), LHV_DONE (stream ended), or an error.
    int32_t live_steps(lhv_text_cb on_text, void * user_data) {
        const int32_t n_embd = llama_model_n_embd_inp(model);
        while (true) {
            if (stop.load()) return LHV_STOPPED;
            const int32_t n = mtmd_audio_stream_step(live, live_sampled);
            if (n == -2) return LHV_ERROR;
            if (n == -1) return LHV_DONE;
            if (n == 0) return LHV_OK;
            if (mtmd_audio_stream_is_seq_start(live)) {
                // A new text context (every ~30 s): the old one goes, the text carries on in a new line.
                llama_memory_seq_rm(llama_get_memory(ctx), kSeqAsr, -1, -1);
                live_pos = 0;
                if (live_has_text && on_text) on_text("\n", user_data);
            }
            const float * rows = mtmd_audio_stream_get_output_embd(live);
            llama_batch batch = llama_batch_init(n, n_embd, 1);
            std::memcpy(batch.embd, rows, sizeof(float) * (size_t) n * (size_t) n_embd);
            for (int32_t i = 0; i < n; i++) {
                batch.pos[i] = live_pos + i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = kSeqAsr;
                batch.logits[i] = i == n - 1;
            }
            batch.n_tokens = n;
            const int ret = llama_decode(ctx, batch);
            llama_batch_free(batch);
            if (ret != 0) return stop.load() ? LHV_STOPPED : LHV_ERROR;
            live_pos += n;
            live_sampled = llama_sampler_sample(live_smpl, ctx, -1);
            if (!llama_vocab_is_control(vocab, live_sampled) && !llama_vocab_is_eog(vocab, live_sampled)) {
                char buf[256];
                const int32_t k = llama_token_to_piece(vocab, live_sampled, buf, sizeof(buf), 0, false);
                if (k > 0) live_bytes.append(buf, (size_t) k);
                const size_t complete = utf8_complete_prefix(live_bytes);
                if (complete > 0 && on_text) {
                    const std::string ready = live_bytes.substr(0, complete);
                    on_text(ready.c_str(), user_data);
                    live_has_text = true;
                }
                live_bytes.erase(0, complete);
            }
        }
    }

    // A reply still open (stopped from another thread while its caller went on to the next turn) ends where it is.
    void close_open_reply() {
        if (!responding) return;
        mtmd_helper_gen_audio_flush(gen);
        end_reply();
    }

    // The reply's pipeline reads the hidden state of every row it decodes. Anything else (the user's turn, a
    // transcription) must not: with embeddings on, llama.cpp outputs every row of a batch (192 image rows each with
    // its logits), which made reading a camera frame much slower.
    void hidden_states(bool on) { llama_set_embeddings(ctx, on); }

    void end_reply() {
        hidden_states(false);
        // the pipeline decoded the reply, the conversation ends where it stopped
        n_past = llama_memory_seq_pos_max(llama_get_memory(ctx), kSeqChat) + 1;
        pending = kTurnEnd;
        responding = false;
    }
};

extern "C" {

int32_t lhv_supports_speech(const mtmd_context * mctx) {
    return mctx != nullptr && mtmd_gen_audio_get_info(mctx).type == MTMD_GEN_AUDIO_TYPE_LFM3A ? 1 : 0;
}

int32_t lhv_supports_vision(const mtmd_context * mctx) {
    return mctx != nullptr && mtmd_support_vision(const_cast<mtmd_context *>(mctx)) ? 1 : 0;
}

int32_t lhv_speech_switch_tokens(const llama_vocab * vocab, int32_t * out, int32_t n_max) {
    int32_t n = 0;
    for (const char * piece : { "<|audio_start|>", "<|mixed_start|>" }) {
        llama_token tok[4];
        const int32_t k = llama_tokenize(vocab, piece, (int32_t) strlen(piece), tok, 4, false, true);
        if (k == 1 && n < n_max) out[n++] = tok[0];
    }
    return n;
}

lhv_session * lhv_session_create(llama_context * ctx, mtmd_context * mctx, int32_t think_header) {
    if (ctx == nullptr || !lhv_supports_speech(mctx) || !mtmd_support_audio(mctx)) return nullptr;
    auto * s = new lhv_session();
    s->ctx = ctx;
    s->mctx = mctx;
    s->model = llama_get_model(ctx);
    s->vocab = llama_model_get_vocab(s->model);
    s->think_header = think_header != 0;
    s->gen = mtmd_helper_gen_audio_init(ctx, mctx);
    if (s->gen == nullptr) {
        delete s;
        return nullptr;
    }
    return s;
}

void lhv_session_free(lhv_session * s) {
    delete s;
}

int32_t lhv_reset(lhv_session * s, const char * system_prompt) {
    s->stop = false;
    s->responding = false;
    s->hidden_states(false);
    llama_memory_t mem = llama_get_memory(s->ctx);
    llama_memory_seq_rm(mem, kSeqChat, -1, -1);
    llama_memory_seq_rm(mem, kSeqAsr, -1, -1);
    s->n_past = 0;
    s->pending.clear();
    s->earlier_replies.clear();
    std::string text;
    const std::string sys = system_prompt ? system_prompt : "";
    if (!sys.empty()) text = "<|im_start|>system\n" + sys + kTurnEnd;
    // the BOS of the chat template goes in with the first tokens
    std::vector<llama_token> toks = s->tokenize(text, true);
    if (toks.empty()) return LHV_OK;
    return s->decode_tokens(toks, kSeqChat, s->n_past, false) ? LHV_OK : LHV_ERROR;
}

int32_t lhv_add_text_turn(lhv_session * s, const char * user_text, const char * assistant_text) {
    s->close_open_reply();
    s->hidden_states(false);
    std::string text = s->pending + kUserHeader + (user_text ? user_text : "") + kTurnEnd + kAssistantHeader +
                       (assistant_text ? assistant_text : "");
    const auto toks = s->tokenize(text, s->n_past == 0);
    if (s->n_past + (int32_t) toks.size() + kReplyReserve >= s->n_ctx_seq()) return LHV_CONTEXT_FULL;
    if (!s->decode_tokens(toks, kSeqChat, s->n_past, false)) return LHV_ERROR;
    s->pending = kTurnEnd;
    if (assistant_text != nullptr && *assistant_text != '\0') s->earlier_replies += std::string(assistant_text) + "\n";
    return LHV_OK;
}

int32_t lhv_set_repeat_penalty(lhv_session * s, float penalty, int32_t last_n) {
    s->repeat_penalty = penalty;
    s->repeat_last_n = last_n;
    return LHV_OK;
}

int32_t lhv_user_turn(lhv_session * s, const float * pcm, size_t n_samples, const lhv_frame * frames, int32_t n_frames) {
    s->stop = false;
    s->close_open_reply();
    s->hidden_states(false);
    if (n_frames > 0 && !mtmd_support_vision(s->mctx)) return LHV_UNSUPPORTED;
    const std::string marker = mtmd_default_marker();
    std::string text = s->pending + kUserHeader;
    std::vector<mtmd_bitmap *> bitmaps;
    for (int32_t i = 0; i < n_frames; i++) {
        bitmaps.push_back(mtmd_bitmap_init((uint32_t) frames[i].width, (uint32_t) frames[i].height, frames[i].rgb));
        text += marker;
    }
    if (pcm != nullptr && n_samples > 0) {
        bitmaps.push_back(mtmd_bitmap_init_from_audio(n_samples, pcm));
        text += marker;
    }
    const int32_t ret = s->eval_media(text, bitmaps, s->n_past == 0, kSeqChat, s->n_past, false, true);
    if (ret == LHV_OK) s->pending.clear();
    return ret;
}

int32_t lhv_user_turn_text(lhv_session * s, const char * text, const lhv_frame * frames, int32_t n_frames) {
    s->stop = false;
    s->close_open_reply();
    s->hidden_states(false);
    if (n_frames > 0 && !mtmd_support_vision(s->mctx)) return LHV_UNSUPPORTED;
    const std::string marker = mtmd_default_marker();
    std::string prompt = s->pending + kUserHeader;
    std::vector<mtmd_bitmap *> bitmaps;
    for (int32_t i = 0; i < n_frames; i++) {
        bitmaps.push_back(mtmd_bitmap_init((uint32_t) frames[i].width, (uint32_t) frames[i].height, frames[i].rgb));
        prompt += marker;
    }
    prompt += text ? text : "";
    const int32_t ret = s->eval_media(prompt, bitmaps, s->n_past == 0, kSeqChat, s->n_past, false, true);
    if (ret == LHV_OK) s->pending.clear();
    return ret;
}

int32_t lhv_warmup(lhv_session * s, int32_t width, int32_t height) {
    // encodes the media chunks of one prompt with the projector only; the language model never sees them
    auto encode_only = [&](mtmd_bitmap * bitmap) -> int32_t {
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const std::string text = mtmd_default_marker();
        mtmd_input_text input{ text.c_str(), text.size(), false, true };
        const mtmd_bitmap * bitmaps[] = { bitmap };
        int32_t ret = mtmd_tokenize(s->mctx, chunks, &input, bitmaps, 1);
        mtmd_bitmap_free(bitmap);
        for (size_t i = 0; ret == 0 && i < mtmd_input_chunks_size(chunks); i++) {
            const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_TEXT) ret = mtmd_encode_chunk(s->mctx, chunk);
        }
        mtmd_input_chunks_free(chunks);
        return ret == 0 ? LHV_OK : LHV_ERROR;
    };
    if (width > 0 && height > 0 && mtmd_support_vision(s->mctx)) {
        std::vector<uint8_t> grey((size_t) width * height * 3, 128);
        if (encode_only(mtmd_bitmap_init((uint32_t) width, (uint32_t) height, grey.data())) != LHV_OK) return LHV_ERROR;
    }
    if (mtmd_support_audio(s->mctx)) {
        std::vector<float> silence((size_t) std::max(1, mtmd_get_audio_sample_rate(s->mctx)), 0.0f);
        if (encode_only(mtmd_bitmap_init_from_audio(silence.size(), silence.data())) != LHV_OK) return LHV_ERROR;
    }
    // one voice step: the code passes take a hidden state and the codes known so far, the codec one frame of codes
    mtmd_gen_state * state = mtmd_gen_state_init(s->mctx, mtmd_gen_state_params_default());
    if (state == nullptr) return LHV_ERROR;
    const size_t n_cb = 12; // LFM3 speech: 12 codebooks per frame
    std::vector<float> hidden((size_t) llama_model_n_embd(s->model), 0.0f);
    std::vector<int32_t> codes(n_cb, -1);
    mtmd_gen_inp inp = mtmd_gen_inp_default(s->mctx);
    inp.type = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
    inp.embd = hidden.data();
    inp.codes = codes.data();
    inp.n_codes = codes.size();
    mtmd_gen_out out{};
    int32_t ret = mtmd_gen_audio_process(s->mctx, state, &inp, &out);
    if (ret == 0) {
        std::fill(codes.begin(), codes.end(), 0);
        ret = mtmd_gen_audio_process(s->mctx, state, &inp, &out); // all codes known: the feedback embedding
    }
    if (ret == 0) {
        mtmd_gen_inp wav = mtmd_gen_inp_default(s->mctx);
        wav.type = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
        wav.codes = codes.data();
        wav.n_codes = codes.size();
        ret = mtmd_gen_audio_process(s->mctx, state, &wav, &out);
    }
    mtmd_gen_state_free(state);
    return ret == 0 ? LHV_OK : LHV_ERROR;
}

int32_t lhv_respond_start(lhv_session * s, int32_t max_steps) {
    return lhv_respond_start_mode(s, max_steps, LHV_REPLY_MIXED);
}

int32_t lhv_respond_start_mode(lhv_session * s, int32_t max_steps, int32_t mode) {
    if (mode != LHV_REPLY_MIXED && mode != LHV_REPLY_TEXT && mode != LHV_REPLY_SPEECH) return LHV_ERROR;
    if (s->stop.load()) return LHV_STOPPED;
    s->hidden_states(true);
    std::string prompt = std::string(kTurnEnd) + kAssistantHeader + (s->think_header ? kEmptyThink : "");
    mtmd_helper_gen_audio_inp inp = mtmd_helper_gen_audio_inp_default();
    inp.stream = true;
    inp.seq_id = kSeqChat;
    inp.prompt = prompt.c_str();
    inp.prompt_len = prompt.size();
    inp.n_past = s->n_past;
    inp.out_mode = mode == LHV_REPLY_TEXT   ? MTMD_HELPER_GEN_AUDIO_OUT_TEXT
                 : mode == LHV_REPLY_SPEECH ? MTMD_HELPER_GEN_AUDIO_OUT_AUDIO
                                            : MTMD_HELPER_GEN_AUDIO_OUT_MIXED;
    inp.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
    if (mtmd_helper_gen_audio_set_input(s->gen, &inp) != 0) return LHV_ERROR;
    int32_t ret;
    while ((ret = mtmd_helper_gen_audio_step_prompt(s->gen, (int32_t) llama_n_batch(s->ctx))) > 0) {
        if (s->stop.load()) break;
    }
    if (ret < 0) return LHV_ERROR;
    const float * h = llama_get_embeddings_ith(s->ctx, -1);
    if (h == nullptr) return LHV_ERROR;
    s->h_state.assign(h, h + llama_model_n_embd(s->model));

    // greedy text, as the model cards recommend; the pipeline may forbid some tokens
    if (s->smpl) llama_sampler_free(s->smpl);
    s->smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    size_t n_bias = 0;
    const llama_logit_bias * bias = mtmd_helper_gen_audio_get_logit_bias(s->gen, &n_bias);
    if (n_bias > 0) {
        llama_sampler_chain_add(s->smpl, llama_sampler_init_logit_bias(llama_vocab_n_tokens(s->vocab), (int32_t) n_bias, bias));
    }
    if (s->repeat_penalty > 1.0f && s->repeat_last_n > 0) {
        llama_sampler_chain_add(s->smpl, llama_sampler_init_penalties(llama_vocab_n_tokens(s->vocab), s->repeat_last_n,
                                                                      s->repeat_penalty, 0.0f, 0.0f));
    }
    llama_sampler_chain_add(s->smpl, llama_sampler_init_greedy());
    if (s->repeat_penalty > 1.0f && s->repeat_last_n > 0 && !s->earlier_replies.empty()) {
        // the earlier replies count as already said; the reply's own tokens are added as they are sampled
        for (llama_token tok : s->tokenize(s->earlier_replies, false)) llama_sampler_accept(s->smpl, tok);
    }

    s->n_steps = 0;
    s->max_steps = max_steps;
    s->text_bytes.clear();
    s->responding = true;
    s->sample_next();
    if (s->stop.load()) {
        // a stop during the prompt: the reply ends before it starts
        mtmd_helper_gen_audio_flush(s->gen);
        s->end_reply();
        return LHV_STOPPED;
    }
    return LHV_OK;
}

int32_t lhv_respond_step(lhv_session * s, const char ** text, size_t * text_len, const float ** pcm, size_t * n_pcm) {
    s->text_out.clear();
    s->pcm_out.clear();
    *text = nullptr;
    *text_len = 0;
    *pcm = nullptr;
    *n_pcm = 0;
    if (!s->responding) return LHV_DONE;

    bool model_stop = false;
    const bool cancelled = s->stop.load();
    if (!cancelled) {
        const float * h_next = nullptr;
        if (mtmd_helper_gen_audio_step_gen(s->gen, s->sampled, s->h_state.data(), &h_next, &model_stop) != 0) {
            s->end_reply();
            return LHV_ERROR;
        }
        if (s->sampled != LLAMA_TOKEN_NULL && !model_stop) s->add_piece(s->sampled);
        if (h_next != nullptr) s->h_state.assign(h_next, h_next + s->h_state.size());
        s->n_steps++;
    }

    const bool ctx_full = llama_memory_seq_pos_max(llama_get_memory(s->ctx), kSeqChat) + 2 >= s->n_ctx_seq();
    const bool done = cancelled || model_stop || ctx_full || (s->max_steps > 0 && s->n_steps >= s->max_steps);
    if (!done) s->sample_next();
    if (done) mtmd_helper_gen_audio_flush(s->gen);

    int32_t rate = 0;
    const char * data = nullptr;
    size_t len = 0;
    if (mtmd_helper_gen_audio_get_output(s->gen, &rate, &data, &len, nullptr) == 0 && len > 0) {
        const float * f = (const float *) data;
        s->pcm_out.assign(f, f + len / sizeof(float));
    }
    if (done) {
        if (!s->text_bytes.empty()) {
            s->text_out += s->text_bytes;
            s->text_bytes.clear();
        }
        s->end_reply();
    }
    *text = s->text_out.c_str();
    *text_len = s->text_out.size();
    *pcm = s->pcm_out.data();
    *n_pcm = s->pcm_out.size();
    return done ? LHV_DONE : LHV_OK;
}

void lhv_stop(lhv_session * s) {
    if (s) s->stop = true;
}

void lhv_end_reply(lhv_session * s) {
    if (s) s->close_open_reply();
}

int32_t lhv_stop_requested(const lhv_session * s) {
    return s && s->stop.load() ? 1 : 0;
}

int32_t lhv_transcribe(lhv_session * s, const float * pcm, size_t n_samples, const char * language,
                       lhv_text_cb on_text, void * user_data, char * buf, size_t buf_size) {
    if (buf_size == 0) return LHV_ERROR;
    buf[0] = 0;
    if (pcm == nullptr || n_samples == 0) return LHV_ERROR;
    if (llama_n_seq_max(s->ctx) < 2) return LHV_UNSUPPORTED;
    s->close_open_reply();
    s->hidden_states(false);
    s->stop = false;
    llama_memory_t mem = llama_get_memory(s->ctx);
    llama_memory_seq_rm(mem, kSeqAsr, -1, -1);

    const std::string lang = language ? language : "";
    const std::string instruction = lang.empty() ? "Perform ASR." : "Perform ASR in " + lang + ".";
    std::string text = std::string("<|im_start|>system\n") + instruction + kTurnEnd + kUserHeader + mtmd_default_marker() +
                       kTurnEnd + kAssistantHeader + (s->think_header ? kEmptyThink : "");
    std::vector<mtmd_bitmap *> bitmaps{ mtmd_bitmap_init_from_audio(n_samples, pcm) };
    llama_pos pos = 0;
    int32_t ret = s->eval_media(text, bitmaps, true, kSeqAsr, pos, true, false);
    if (ret != LHV_OK) {
        llama_memory_seq_rm(mem, kSeqAsr, -1, -1);
        return ret;
    }

    // text only: no switch to speech
    std::vector<llama_logit_bias> bias;
    for (const char * piece : { "<|audio_start|>", "<|mixed_start|>", "<think>" }) {
        const llama_token t = s->special_token(piece);
        if (t != LLAMA_TOKEN_NULL) bias.push_back({ t, -INFINITY });
    }
    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (!bias.empty()) {
        llama_sampler_chain_add(smpl, llama_sampler_init_logit_bias(llama_vocab_n_tokens(s->vocab), (int32_t) bias.size(), bias.data()));
    }
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    // about 3 words a second, with room (the model card's examples allow 1024 new tokens)
    const int32_t max_tokens = std::min<int32_t>(4096, std::max<int32_t>(64, (int32_t) (n_samples / 16000.0 * 8.0) + 32));
    std::string out;
    std::string pending; // UTF-8 not yet complete
    ret = LHV_OK;
    for (int32_t i = 0; i < max_tokens; i++) {
        if (s->stop.load()) { ret = LHV_STOPPED; break; }
        const llama_token tok = llama_sampler_sample(smpl, s->ctx, -1);
        if (llama_vocab_is_eog(s->vocab, tok)) break;
        if (!llama_vocab_is_control(s->vocab, tok)) {
            char piece[256];
            const int32_t n = llama_token_to_piece(s->vocab, tok, piece, sizeof(piece), 0, false);
            if (n > 0) {
                out.append(piece, (size_t) n);
                pending.append(piece, (size_t) n);
                const size_t complete = utf8_complete_prefix(pending);
                if (on_text && complete > 0) {
                    const std::string ready = pending.substr(0, complete);
                    on_text(ready.c_str(), user_data);
                }
                pending.erase(0, complete);
            }
        }
        if (!s->decode_tokens({ tok }, kSeqAsr, pos, true)) { ret = s->stop.load() ? LHV_STOPPED : LHV_ERROR; break; }
    }
    llama_sampler_free(smpl);
    llama_memory_seq_rm(mem, kSeqAsr, -1, -1);
    if (ret != LHV_OK) return ret;

    // trim
    const size_t b = out.find_first_not_of(" \n\t");
    const size_t e = out.find_last_not_of(" \n\t");
    out = b == std::string::npos ? std::string() : out.substr(b, e - b + 1);
    const size_t n = std::min(out.size(), buf_size - 1);
    std::memcpy(buf, out.data(), n);
    buf[n] = 0;
    return (int32_t) n;
}

int32_t lhv_live_asr_supported(const lhv_session * s) {
    return s && llama_model_chat_template(s->model, "asr") != nullptr && mtmd_support_audio_stream(s->mctx) ? 1 : 0;
}

int32_t lhv_live_asr_start(lhv_session * s) {
    if (!lhv_live_asr_supported(s)) return LHV_UNSUPPORTED;
    if (llama_n_seq_max(s->ctx) < 2) return LHV_UNSUPPORTED;
    s->stop = false;
    s->close_open_reply();
    s->hidden_states(false);
    s->close_live();
    // The model's "asr" chat template (llama.cpp's conversion writes the card's prompt): the audio follows in the
    // assistant turn.
    const std::string prompt = std::string("<|im_start|>system\nPerform live ASR.") + kTurnEnd + kAssistantHeader;
    std::vector<llama_token> toks = s->tokenize(prompt, true);
    mtmd_audio_stream_params params = mtmd_audio_stream_params_default();
    params.prompt = toks.data();
    params.n_prompt = toks.size();
    s->live = mtmd_audio_stream_init(s->mctx, params);
    if (s->live == nullptr) return LHV_ERROR;
    // Text only, as the stream wants it (mtmd's own bias for LFM3 live ASR), then greedy.
    llama_logit_bias bias[16];
    const int32_t n_bias = std::min<int32_t>(16, mtmd_helper_audio_stream_get_logit_bias(s->mctx, s->model, bias, 16));
    s->live_smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (n_bias > 0) {
        llama_sampler_chain_add(s->live_smpl, llama_sampler_init_logit_bias(llama_vocab_n_tokens(s->vocab), n_bias, bias));
    }
    llama_sampler_chain_add(s->live_smpl, llama_sampler_init_greedy());
    s->live_sampled = LLAMA_TOKEN_NULL;
    s->live_pos = 0;
    s->live_bytes.clear();
    s->live_has_text = false;
    return LHV_OK;
}

int32_t lhv_live_asr_push(lhv_session * s, const float * pcm, size_t n_samples, lhv_text_cb on_text, void * user_data) {
    if (s == nullptr || s->live == nullptr) return LHV_ERROR;
    if (n_samples > 0 && mtmd_audio_stream_push(s->live, pcm, n_samples) != 0) return LHV_DONE;
    return s->live_steps(on_text, user_data);
}

int32_t lhv_live_asr_finish(lhv_session * s, lhv_text_cb on_text, void * user_data) {
    if (s == nullptr || s->live == nullptr) return LHV_ERROR;
    mtmd_audio_stream_flush(s->live, true);
    int32_t ret = s->live_steps(on_text, user_data);
    if (!s->live_bytes.empty() && on_text) on_text(s->live_bytes.c_str(), user_data);
    s->close_live();
    return ret == LHV_DONE ? LHV_OK : ret;
}

void lhv_live_asr_cancel(lhv_session * s) {
    if (s) s->close_live();
}

int32_t lhv_output_sample_rate(const lhv_session * s) {
    return s ? mtmd_gen_audio_get_info(s->mctx).sample_rate : 0;
}

void lhv_last_media_timing(const lhv_session * s, double * tokenize_ms, double * eval_ms) {
    *tokenize_ms = s ? s->tokenize_ms : 0;
    *eval_ms = s ? s->eval_ms : 0;
}

int32_t lhv_n_past(const lhv_session * s) {
    return s ? s->n_past : 0;
}

int32_t lhv_n_ctx(const lhv_session * s) {
    return s ? s->n_ctx_seq() : 0;
}

} // extern "C"

// ---- lhv_raw_video_decoder: the app's sampled video for mtmd's video helper

namespace {

struct lhv_raw_video {
    std::vector<uint8_t> data;
    uint32_t width = 0, height = 0, n_frames = 0, audio_rate = 0, n_audio = 0;
    float fps = 0;
    size_t frames_at = 0, audio_at = 0;
    uint32_t next = 0;
    std::vector<float> audio_out;
};

constexpr size_t kRawHeader = 8 + 6 * 4;

uint32_t read_u32(const uint8_t * p) { uint32_t v; memcpy(&v, p, 4); return v; }

void * raw_open(void *, const char * path, const unsigned char * buf, size_t len, mtmd_helper_video_stream_info * info) {
    auto v = std::make_unique<lhv_raw_video>();
    if (buf != nullptr && len > 0) {
        v->data.assign(buf, buf + len);
    } else if (path != nullptr) {
        FILE * f = fopen(path, "rb");
        if (f == nullptr) return nullptr;
        fseek(f, 0, SEEK_END);
        const long n = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (n > 0) {
            v->data.resize((size_t) n);
            if (fread(v->data.data(), 1, (size_t) n, f) != (size_t) n) v->data.clear();
        }
        fclose(f);
    }
    if (v->data.size() < kRawHeader || memcmp(v->data.data(), "LHVID001", 8) != 0) return nullptr;
    const uint8_t * h = v->data.data() + 8;
    v->width = read_u32(h);
    v->height = read_u32(h + 4);
    memcpy(&v->fps, h + 8, 4);
    v->n_frames = read_u32(h + 12);
    v->audio_rate = read_u32(h + 16);
    v->n_audio = read_u32(h + 20);
    const size_t frame_bytes = (size_t) v->width * v->height * 3;
    v->frames_at = kRawHeader;
    v->audio_at = v->frames_at + frame_bytes * v->n_frames;
    if (v->width == 0 || v->height == 0 || v->n_frames == 0 || !(v->fps > 0) ||
            v->audio_at + (size_t) v->n_audio * sizeof(float) > v->data.size()) {
        return nullptr;
    }
    info->width = v->width;
    info->height = v->height;
    info->fps = v->fps;
    info->n_frames = (int32_t) v->n_frames;
    info->duration = v->n_frames / v->fps;
    return v.release();
}

// the helper picks frames by index from the stored rate
bool raw_start(void *, uint32_t, uint32_t, float, bool * fps_picked) {
    *fps_picked = false;
    return true;
}

bool raw_read_frame(void * state, unsigned char * rgb, uint32_t width, uint32_t height) {
    auto * v = static_cast<lhv_raw_video *>(state);
    if (v->next >= v->n_frames) return false;
    const uint8_t * src = v->data.data() + v->frames_at + (size_t) v->next * v->width * v->height * 3;
    v->next++;
    if (rgb == nullptr) return true;
    if (width == v->width && height == v->height) {
        memcpy(rgb, src, (size_t) width * height * 3);
        return true;
    }
    // bilinear scale to the size the helper asked for
    for (uint32_t y = 0; y < height; y++) {
        const float sy = std::max(0.0f, (y + 0.5f) * v->height / height - 0.5f);
        const uint32_t y0 = std::min((uint32_t) sy, v->height - 1), y1 = std::min(y0 + 1, v->height - 1);
        const float fy = sy - y0;
        for (uint32_t x = 0; x < width; x++) {
            const float sx = std::max(0.0f, (x + 0.5f) * v->width / width - 0.5f);
            const uint32_t x0 = std::min((uint32_t) sx, v->width - 1), x1 = std::min(x0 + 1, v->width - 1);
            const float fx = sx - x0;
            for (int c = 0; c < 3; c++) {
                const float a = src[((size_t) y0 * v->width + x0) * 3 + c] * (1 - fx) + src[((size_t) y0 * v->width + x1) * 3 + c] * fx;
                const float b = src[((size_t) y1 * v->width + x0) * 3 + c] * (1 - fx) + src[((size_t) y1 * v->width + x1) * 3 + c] * fx;
                rgb[((size_t) y * width + x) * 3 + c] = (unsigned char) std::lround(a * (1 - fy) + b * fy);
            }
        }
    }
    return true;
}

const float * raw_read_audio(void * state, int sample_rate, size_t * n_samples) {
    auto * v = static_cast<lhv_raw_video *>(state);
    *n_samples = 0;
    if (v->n_audio == 0 || v->audio_rate == 0 || sample_rate <= 0) return nullptr;
    const float * src = reinterpret_cast<const float *>(v->data.data() + v->audio_at);
    const size_t n = (size_t) ((double) v->n_audio * sample_rate / v->audio_rate);
    v->audio_out.resize(n);
    for (size_t i = 0; i < n; i++) {
        const double t = (double) i * v->audio_rate / sample_rate;
        const size_t j = std::min((size_t) t, (size_t) v->n_audio - 1), k = std::min(j + 1, (size_t) v->n_audio - 1);
        v->audio_out[i] = (float) (src[j] + (src[k] - src[j]) * (t - j));
    }
    *n_samples = n;
    return v->audio_out.data();
}

void raw_close(void * state) { delete static_cast<lhv_raw_video *>(state); }

const mtmd_helper_video_decoder kRawDecoder = {
    raw_open, raw_start, raw_read_frame, raw_read_audio, raw_close, nullptr,
};

} // namespace

const mtmd_helper_video_decoder * lhv_raw_video_decoder(void) {
    return &kRawDecoder;
}
