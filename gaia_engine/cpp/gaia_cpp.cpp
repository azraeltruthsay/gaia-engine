// gaia_cpp.cpp — pybind11 extension: LlamaCppBackend
//
// In-process GGUF inference backend with hidden state extraction.
// Wraps llama.cpp directly — no subprocess, no HTTP round-trips.
//
// Replaces the llama-server subprocess path in manager.py for GGUF models,
// providing the same generation speed (~97 tok/s CPU) plus full hidden state
// access via cb_eval tensor callbacks (SAE/polygraph compatible).
//
// Architecture:
//   Python (GAIAEngine / manager.py)
//     └── GaiaCppBackendAdapter (backend.py) — Python wrapper
//         └── LlamaCppBackend (this file) — C++ pybind11 class
//             └── llama.cpp libllama.so — inference engine
//                 └── cb_eval callback → HiddenStateCaptureState
//
// Thread safety: ONE active generate/generate_stream at a time per instance.
// manager.py's _inference_semaphore provides the outer guard.
// The C++ inference_mtx_ catches any internal races.
//
// KV reuse (GAIA_Project-d12t): the KV cache is kept between requests.
// Reading the prompt is the dominant cost on CPU (~155 tok/s vs ~10 tok/s
// generation, but GAIA prompts are 1.5-3k tokens), and every request used to
// clear the cache and read its whole prompt again. Now:
//   - prefix reuse: only the tokens after the longest common prefix with
//     what is already in the KV are evaluated;
//   - snapshots: after an expensive prompt read, the KV state is copied
//     into a small in-memory set (LRU; a loaded baseline is pinned). A
//     request that shares more with a snapshot than with the live cache
//     restores it first, so callers that alternate between different
//     prompts don't evict each other's prefix;
//   - save_state/load_state persist the live KV to disk, so a baseline
//     (e.g. a system prompt) survives a restart.
// The cache is dropped whenever it could be stale: LoRA changes, decode
// errors, and requests that capture every prompt token's hidden state.
//
// MTP speculative decoding (GAIA_Project-ojwf): enable_mtp() loads a draft
// "assistant" (e.g. google/gemma-4-12B-it-assistant, 4 layers) that reads the
// target's hidden states and proposes the next few tokens; the target checks
// them all in one batch. Every token still comes from the target's own
// sampler, accepted only while it matches the draft, so the output follows the
// same distribution as without MTP (greedy: byte-identical on CPU). Gemma 4's
// assistant shares the target's KV cache, so prefix reuse and snapshots stay
// valid. Driven by llama.cpp's common speculative driver (b11804+).

#include <pybind11/pybind11.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <memory>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <cstdlib>
#include <string>
#include <thread>
#include <chrono>
#include <unordered_map>
#include <vector>

#include "llama.h"
#include "ggml-backend.h"
#include "llama-ext.h"   // llama_set_embeddings_nextn (staging API, used to switch MTP off)
#include "common.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "hidden_state_capture.hpp"

namespace py = pybind11;

// Free memory on the first GPU device (bytes), 0 if there is none. The
// backend's VRAM is measured as the drop in free memory across its own
// allocations (frlp): the gearbox budgets gears from it, and reported 0 made
// it count Core's whole GGUF as an outside tenant.
static size_t gaia_gpu_free_bytes() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            return free;
        }
    }
    return 0;
}
// A CPU-gear model touches no GPU at all (2026-11-11). With CUDA up in the
// process, n_gpu_layers=0 still reserved ~1.9 GB of CUDA compute buffers for
// op offload; the gearbox counted that as an outside tenant and refused every
// wake from park. Hiding CUDA from the process instead (the old way) blinded
// it for good: CUDA initialises once, so a later GPU load ran on the CPU.
// GAIA_CPP_CPU_OP_OFFLOAD=1 keeps the GPU-assisted prompt pass for CPU loads.
static ggml_backend_dev_t gaia_no_devices[] = { nullptr };
static bool gaia_cpu_op_offload() {
    const char* v = std::getenv("GAIA_CPP_CPU_OP_OFFLOAD");
    return v && *v && std::string(v) != "0";
}
static bool gaia_gpu_visible() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i)
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) return true;
    return false;
}
static void gaia_cpu_only(llama_model_params& m) {
    if (!gaia_cpu_op_offload()) m.devices = gaia_no_devices;
}
static void gaia_cpu_only(llama_context_params& c) {
    if (!gaia_cpu_op_offload()) { c.offload_kqv = false; c.op_offload = false; }
}
static long long gaia_gpu_delta(size_t before) {
    size_t after = gaia_gpu_free_bytes();
    return before > after ? static_cast<long long>(before - after) : 0;
}

// ── GenerateResult ────────────────────────────────────────────────────────────

// Internal result uses raw C++ vectors — no Python objects.
// Converted to numpy in the pybind11 wrappers AFTER re-acquiring the GIL.
// 4xn2/995m.1: a token can end inside a multi-byte character. Text crosses to
// Python only in whole characters: a str can't hold half of one.
// The length of `s` up to its last complete UTF-8 character.
static size_t gaia_utf8_complete_len(const std::string& s) {
    const size_t n = s.size();
    for (size_t back = 1; back <= 4 && back <= n; ++back) {
        const unsigned char c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0xC0) == 0x80) continue;  // continuation byte: keep looking
        size_t need = 1;
        if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        return back >= need ? n : n - back;
    }
    return n;
}

// Passes text on to `cb` in whole characters; an unfinished one waits for the
// rest. What is still unfinished at the end is dropped.
struct GaiaUtf8Stream {
    std::function<void(const std::string&)> cb;
    std::string held;
    void push(const std::string& piece) {
        if (!cb) return;
        held += piece;
        const size_t n = gaia_utf8_complete_len(held);
        if (n == 0) return;
        cb(held.substr(0, n));
        held.erase(0, n);
    }
};

struct GenerateResult {
    std::string text;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    // d12t: how the prompt was read — tokens taken from the KV cache vs
    // evaluated now, and whether a snapshot was restored to get them.
    int reused_tokens = 0;
    int evaluated_tokens = 0;
    bool snapshot_restored = false;
    // ojwf: MTP draft tokens proposed / accepted in this request (0 = MTP off).
    int draft_tokens = 0;
    int draft_accepted = 0;
    // Stopped by abort_generation() before it ended on its own.
    bool aborted = false;
    // {layer_idx → raw float vector}, converted to numpy after GIL re-acquisition
    std::unordered_map<int, std::vector<float>> hidden_states;
};

// ── LlamaCppBackend ───────────────────────────────────────────────────────────

class LlamaCppBackend {
public:
    // Args:
    //   model_path    — path to .gguf file
    //   n_gpu_layers  — layers to offload to GPU (0=CPU, -1=all)
    //   capture_layers— layer indices for hidden state extraction (empty=none)
    //   n_ctx         — context window size
    //   n_threads     — CPU threads for generation (-1 = auto = hw_concurrency/2)
    //   n_threads_batch — CPU threads for reading the prompt (-1 = n_threads).
    //                   Generation is memory-bandwidth bound and peaks around
    //                   the physical core count; prompt reading is compute
    //                   bound and keeps scaling (ojwf: 12B Q8 on a 16-core
    //                   9950X3D, prefill 57 tok/s at 16 threads, 78 at 24).
    LlamaCppBackend(
        const std::string& model_path,
        int n_gpu_layers,
        std::vector<int> capture_layers,
        int n_ctx,
        int n_threads,
        int n_threads_batch,
        const std::string& kv_type,
        int n_slots = 1
    )
        : model_path_(model_path), n_gpu_layers_(n_gpu_layers), n_slots_(std::max(1, n_slots))
    {
        llama_backend_init();
        if (n_gpu_layers != 0 && !gaia_gpu_visible())
            throw std::runtime_error("GPU load asked for, but this process sees no GPU");
        // Measure only a GPU load: asking a device for its free memory creates
        // the process's CUDA context (259 MB measured, 8xr4.28.7), which a CPU
        // load must never pay. Same guard on every measurement below.
        const size_t gpu_free0 = n_gpu_layers != 0 ? gaia_gpu_free_bytes() : 0;

        // ── Model params ────────────────────────────────────────────────────
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = n_gpu_layers;
        if (n_gpu_layers == 0) gaia_cpu_only(mparams);

        model_ = llama_model_load_from_file(model_path.c_str(), mparams);
        if (!model_) {
            throw std::runtime_error("Failed to load GGUF model: " + model_path);
        }

        vocab_ = llama_model_get_vocab(model_);
        // In the house format a turn has no closer: the next one opens with
        // <|turn>. Gemma's vocab doesn't mark it EOG, so a reply could run on
        // into an invented "user" turn ("Augustus. user\nHow many sides does a
        // heptagon have?. Seven.", 2026-11-11). It ends her turn here.
        {
            llama_token t[4];
            const char* opener = "<|turn>";
            int n = llama_tokenize(vocab_, opener, (int)std::strlen(opener), t, 4, false, true);
            turn_open_ = (n == 1) ? t[0] : LLAMA_TOKEN_NULL;
        }

        // ── Context params ─────────────────────────────────────────────────
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = static_cast<uint32_t>(n_ctx);
        cparams.n_batch = static_cast<uint32_t>(n_ctx);
        // 995m.1: several requests at once. Each slot is its own sequence
        // (1..n_slots; 0 stays the single-request path's), all in one cache
        // shared by every sequence, sized so each request still has n_ctx.
        if (n_slots_ > 1) {
            cparams.n_ctx = static_cast<uint32_t>(n_ctx) * static_cast<uint32_t>(n_slots_);
            cparams.n_seq_max = static_cast<uint32_t>(n_slots_ + 1);
            cparams.kv_unified = true;
        }
        cparams.n_threads = (n_threads > 0)
            ? n_threads
            : static_cast<int>(std::thread::hardware_concurrency() / 2);
        cparams.n_threads_batch = (n_threads_batch > 0) ? n_threads_batch : cparams.n_threads;
        if (n_gpu_layers == 0) gaia_cpu_only(cparams);
        reader_threads_ = std::max(2, static_cast<int>(cparams.n_threads_batch) / 2);

        // KV cache precision (frlp): "f16" (default) or "q8_0", which halves
        // the cache (12B at 8k context: 2.5 -> ~1.3 GB of VRAM). A quantized V
        // cache needs flash attention, so it is switched on explicitly.
        if (!kv_type.empty() && kv_type != "f16") {
            ggml_type t;
            if (kv_type == "q8_0") t = GGML_TYPE_Q8_0;
            else if (kv_type == "bf16") t = GGML_TYPE_BF16;
            else if (kv_type == "f32") t = GGML_TYPE_F32;
            else throw std::runtime_error("unsupported kv_type '" + kv_type + "' (f16, q8_0, bf16, f32)");
            cparams.type_k = t;
            cparams.type_v = t;
            cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        kv_type_ = kv_type.empty() ? "f16" : kv_type;

        // Register the hidden state eval callback
        capture_state_.capture_layers = std::move(capture_layers);
        cparams.cb_eval = gaia_cb_eval;
        cparams.cb_eval_user_data = &capture_state_;

        ctx_ = llama_init_from_model(model_, cparams);
        if (!ctx_) {
            llama_model_free(model_);
            throw std::runtime_error("Failed to create llama context");
        }
        llama_set_abort_callback(ctx_, &LlamaCppBackend::_abort_cb, this);
        vram_main_ = n_gpu_layers != 0 ? gaia_gpu_delta(gpu_free0) : 0;
        // r9rd: reused cache is cut back to a whole step from the start, so the
        // rest of the prompt is read in the same steps as a fresh read and the
        // answer is the same with or without reuse. Default: one step on the GPU
        // (its few-token kernel rounds differently), off on the CPU, where
        // re-reading up to a step costs seconds. GAIA_CPP_REUSE_ALIGN=N: N tokens.
        {
            const char* v = std::getenv("GAIA_CPP_REUSE_ALIGN");
            reuse_align_ = v && *v ? static_cast<size_t>(std::max(0, std::atoi(v)))
                         : n_gpu_layers != 0 ? std::min(llama_n_batch(ctx_), llama_n_ubatch(ctx_)) : 0;
        }
        if (n_slots_ > 1) {
            slots_.resize(static_cast<size_t>(n_slots_));
            sched_thread_ = std::thread([this] { _sched_loop(); });
        }
    }

    ~LlamaCppBackend() {
        if (sched_thread_.joinable()) {
            { std::lock_guard<std::mutex> lk(sched_mtx_); sched_stop_ = true; }
            sched_cv_.notify_all();
            sched_thread_.join();
        }
        _free_mtp();
        if (mtmd_) { mtmd_free(mtmd_); mtmd_ = nullptr; }
        lora_adapters_.clear();  // adapter memory managed by llama_model_free in b8250+
        if (reader_ctx_) { llama_free(reader_ctx_); reader_ctx_ = nullptr; }
        if (ctx_)   { llama_free(ctx_); ctx_ = nullptr; }
        if (model_) { llama_model_free(model_); model_ = nullptr; }
        llama_backend_free();
    }

    // ── generate() ───────────────────────────────────────────────────────────
    // Non-streaming. Returns full text + optional hidden states.
    GenerateResult generate(
        const std::string& prompt,
        int max_tokens,
        float temperature,
        float top_p,
        int top_k,
        bool capture_hidden,
        float repeat_penalty = 1.0f
    ) {
        Running running(this);
        if (_batched(capture_hidden))
            return _generate_batched(prompt, nullptr, max_tokens, temperature, top_p, top_k,
                                     capture_hidden, repeat_penalty);
        ExclusiveLock lock(this);
        CurFlag cur(this);
        repeat_penalty_ = repeat_penalty;
        GenerateResult r = _generate_impl(prompt, nullptr, max_tokens, temperature, top_p, top_k, capture_hidden);
        r.text.resize(gaia_utf8_complete_len(r.text));
        return r;
    }

    // ── generate_stream() ────────────────────────────────────────────────────
    // Streaming. Calls token_callback(delta_text) for each token from C++.
    // To avoid GIL deadlock, use py::gil_scoped_release before calling this
    // from Python, and ensure token_callback re-acquires the GIL internally.
    //
    // Returns GenerateResult after generation completes (same as generate()).
    GenerateResult generate_stream(
        const std::string& prompt,
        std::function<void(const std::string&)> token_callback,
        int max_tokens,
        float temperature,
        float top_p,
        int top_k,
        bool capture_hidden,
        float repeat_penalty = 1.0f
    ) {
        Running running(this);
        if (_batched(capture_hidden))
            return _generate_batched(prompt, token_callback, max_tokens, temperature, top_p, top_k,
                                     capture_hidden, repeat_penalty);
        ExclusiveLock lock(this);
        CurFlag cur(this);
        repeat_penalty_ = repeat_penalty;
        GaiaUtf8Stream out{token_callback, {}};
        auto cb = token_callback ? std::function<void(const std::string&)>(
            [&out](const std::string& p) { out.push(p); }) : nullptr;
        GenerateResult r = _generate_impl(prompt, cb, max_tokens, temperature, top_p, top_k, capture_hidden);
        r.text.resize(gaia_utf8_complete_len(r.text));
        return r;
    }

    // ── LoRA adapter management ───────────────────────────────────────────────
    //
    // llama.cpp b8250 API:
    //   llama_adapter_lora_init(model, path) → adapter*  (parse GGUF LoRA file)
    //   llama_set_adapter_lora(ctx, adapter, scale)      (activate on context)
    //   llama_rm_adapter_lora(ctx, adapter)              (deactivate from context)
    //   llama_clear_adapter_lora(ctx)                    (remove all from context)
    //   llama_adapter_lora_free(adapter)                 (free memory)
    //
    // Multiple adapters can be active simultaneously with different scales.
    // The adapter modifies the model weights in-place during forward pass.

    bool load_lora(const std::string& path, float scale) {
        ExclusiveLock lock(this);
        _invalidate_kv();  // cached KV was computed with the old adapters

        llama_adapter_lora* adapter = llama_adapter_lora_init(model_, path.c_str());
        if (!adapter) {
            return false;
        }

        lora_adapters_.push_back(adapter);
        lora_scales_.push_back(scale);

        // Apply all adapters at once (b8250 plural API)
        int32_t ret = llama_set_adapters_lora(
            ctx_,
            lora_adapters_.data(),
            lora_adapters_.size(),
            lora_scales_.data()
        );
        if (ret != 0) {
            // Roll back: remove the adapter we just added
            lora_adapters_.pop_back();
            lora_scales_.pop_back();
            // Re-apply previous set
            if (!lora_adapters_.empty()) {
                llama_set_adapters_lora(ctx_, lora_adapters_.data(),
                    lora_adapters_.size(), lora_scales_.data());
            }
            return false;
        }

        return true;
    }

    void clear_lora() {
        ExclusiveLock lock(this);
        _invalidate_kv();

        // Detach all adapters from context
        llama_set_adapters_lora(ctx_, nullptr, 0, nullptr);
        lora_adapters_.clear();
        lora_scales_.clear();
        // Adapters freed automatically with model (b8250+)
    }

    // ── Standby adapters, on for one request (idr0.7.1) ──────────────────────
    //
    // load_lora_standby() parses an adapter once and keeps it detached; it
    // returns its id (-1 on failure). generate_media(..., lora_extra=id)
    // attaches it next to the active set for that request only and restores
    // the set before returning. Attaching is a pointer swap plus a graph
    // rebuild (llama.cpp applies LoRA per graph), not a reload. It happens
    // under the run-alone lock, which the slot scheduler waits on too, so no
    // other request runs while it is attached; and the KV can't carry it over:
    // a media request reads into an emptied cache, takes no snapshot and
    // leaves the cache empty (and the lock drops the slots' cached prompts).
    // clear_lora() leaves standby adapters loaded; they go with the model.
    int load_lora_standby(const std::string& path) {
        ExclusiveLock lock(this, /*drops_slots=*/false);  // the active set is untouched
        llama_adapter_lora* adapter = llama_adapter_lora_init(model_, path.c_str());
        if (!adapter) return -1;
        standby_lora_.push_back(adapter);
        return static_cast<int>(standby_lora_.size()) - 1;
    }

    int standby_lora_count() const { return static_cast<int>(standby_lora_.size()); }

    // ── MTP speculative decoding (ojwf) ─────────────────────────────────────

    // Load an MTP draft model and turn speculative decoding on. n_max is how
    // many tokens to draft per step (3 was best for the 12B on CPU: 1.7x).
    // Returns "" on success, else why it could not be enabled (the backend
    // then runs exactly as before).
    std::string enable_mtp(const std::string& draft_path, int n_max) {
        ExclusiveLock lock(this);
        _free_mtp();
        const size_t gpu_free0 = n_gpu_layers_ != 0 ? gaia_gpu_free_bytes() : 0;

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = n_gpu_layers_;
        if (n_gpu_layers_ == 0) gaia_cpu_only(mparams);
        mtp_model_ = llama_model_load_from_file(draft_path.c_str(), mparams);
        if (!mtp_model_) return "could not load draft model " + draft_path;

        if (llama_model_n_embd_out(mtp_model_) != llama_model_n_embd_out(model_)) {
            _free_mtp();
            return "draft model does not match the target (hidden width differs)";
        }

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = llama_n_ctx(ctx_);
        // The drafter only ever decodes a few draft tokens at a time (Gemma 4's
        // assistant shares the target KV and never reads the prompt itself), so
        // a small batch keeps its compute buffer small: 512 cost ~520 MB VRAM
        // on the GPU for nothing (frlp).
        cparams.n_batch = 64;
        cparams.n_ubatch = 64;
        cparams.n_threads = llama_n_threads(ctx_);
        cparams.n_threads_batch = llama_n_threads_batch(ctx_);
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        // It works on the target's sequences: as many, laid out alike (995m.8).
        cparams.n_seq_max = llama_n_seq_max(ctx_);
        cparams.kv_unified = n_slots_ > 1;
        cparams.ctx_other = ctx_;
        cparams.n_rs_seq = 0;
        if (n_gpu_layers_ == 0) gaia_cpu_only(cparams);
        mtp_ctx_ = llama_init_from_model(mtp_model_, cparams);
        if (!mtp_ctx_) { _free_mtp(); return "could not create the MTP draft context"; }

        // The verify loop trims rejected draft tokens from the KV, which needs
        // partial sequence removal. (This probe clears the KV.)
        if (common_context_can_seq_rm(ctx_) != COMMON_CONTEXT_SEQ_RM_TYPE_PART) {
            _free_mtp();
            _invalidate_kv();
            return "target context cannot remove partial sequences; MTP needs it";
        }

        common_params_speculative sp;
        sp.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        sp.draft.n_max = std::max(1, n_max);
        sp.draft.ctx_tgt = ctx_;
        sp.draft.ctx_dft = mtp_ctx_;
        // A sequence per slot (+ the run-alone path's 0): drafts for every
        // generating slot come from one call (995m.8).
        spec_ = common_speculative_init(sp, static_cast<uint32_t>(n_slots_ + 1));
        if (!spec_) { _free_mtp(); _invalidate_kv(); return "speculative driver failed to start"; }

        mtp_n_max_ = sp.draft.n_max;
        mtp_path_ = draft_path;
        vram_mtp_ = n_gpu_layers_ != 0 ? gaia_gpu_delta(gpu_free0) : 0;
        _invalidate_kv();
        return "";
    }

    void disable_mtp() {
        ExclusiveLock lock(this);
        _free_mtp();
        _invalidate_kv();
    }

    py::dict mtp_stats() {
        // Called with the GIL held: never wait behind a request (995m.1).
        std::unique_lock<std::mutex> lock(inference_mtx_, std::try_to_lock);
        if (!lock.owns_lock()) { py::dict busy; busy["busy"] = true; return busy; }
        py::dict d;
        d["enabled"] = spec_ != nullptr;
        d["draft_model"] = mtp_path_;
        d["n_max"] = mtp_n_max_;
        d["drafted_total"] = stat_drafted_;
        d["accepted_total"] = stat_accepted_;
        d["acceptance"] = stat_drafted_ ? static_cast<double>(stat_accepted_) / stat_drafted_ : 0.0;
        return d;
    }

    // ── Images and audio (frlp) ──────────────────────────────────────────────
    //
    // load_mmproj() attaches the model's multimodal projector (the mmproj GGUF
    // exported from the same weights: convert_hf_to_gguf.py --mmproj). Media
    // then go through generate_media(): the prompt carries media_marker() where
    // each image or audio clip belongs, and media[i] holds that file's bytes
    // (jpg/png/bmp/gif; wav/mp3/flac). image_tokens > 0 pins every image to that
    // many tokens; Gemma 4 12B's HF processor uses 280 (max_soft_tokens), and
    // llama.cpp's own default gave fewer and lost a vision test.

    std::string load_mmproj(const std::string& path, int image_tokens) {
        ExclusiveLock lock(this);
        if (mtmd_) { mtmd_free(mtmd_); mtmd_ = nullptr; vram_mmproj_ = 0; }
        const size_t gpu_free0 = n_gpu_layers_ != 0 ? gaia_gpu_free_bytes() : 0;
        mtmd_context_params p = mtmd_context_params_default();
        p.use_gpu = n_gpu_layers_ != 0;
        p.print_timings = false;
        p.n_threads = llama_n_threads_batch(ctx_);
        p.warmup = false;
        if (image_tokens > 0) { p.image_min_tokens = image_tokens; p.image_max_tokens = image_tokens; }
        mtmd_ = mtmd_init_from_file(path.c_str(), model_, p);
        if (!mtmd_) return "could not load projector " + path;
        mmproj_path_ = path;
        if (n_gpu_layers_ != 0) vram_mmproj_ = gaia_gpu_delta(gpu_free0);
        return "";
    }

    std::string media_marker() const { return mtmd_ ? std::string(mtmd_get_marker(mtmd_)) : std::string(); }

    py::dict media_info() const {
        py::dict d;
        d["loaded"] = mtmd_ != nullptr;
        d["mmproj"] = mmproj_path_;
        d["vision"] = mtmd_ ? mtmd_support_vision(mtmd_) : false;
        d["audio"] = mtmd_ ? mtmd_support_audio(mtmd_) : false;
        return d;
    }

    GenerateResult generate_media(
        const std::string& prompt,
        const std::vector<std::string>& media,
        std::function<void(const std::string&)> token_cb,
        int max_tokens,
        float temperature,
        float top_p,
        int top_k,
        bool capture_hidden,
        float repeat_penalty = 1.0f,
        int lora_extra = -1,
        float lora_extra_scale = 1.0f
    ) {
        Running running(this);
        ExclusiveLock lock(this);
        CurFlag cur(this);
        repeat_penalty_ = repeat_penalty;
        if (!mtmd_) throw std::runtime_error("no projector loaded (load_mmproj)");

        // A standby adapter for this request only (idr0.7.1); put back on
        // every way out, before the lock is released (declared after it).
        struct LoraRestore {
            LlamaCppBackend* b = nullptr;
            ~LoraRestore() { if (b) b->_apply_active_lora(); }
        } lora_restore;
        if (lora_extra >= 0) {
            if (lora_extra >= static_cast<int>(standby_lora_.size()))
                throw std::runtime_error("unknown standby adapter " + std::to_string(lora_extra));
            std::vector<llama_adapter_lora*> a = lora_adapters_;
            std::vector<float> sc = lora_scales_;
            a.push_back(standby_lora_[static_cast<size_t>(lora_extra)]);
            sc.push_back(lora_extra_scale);
            lora_restore.b = this;
            if (llama_set_adapters_lora(ctx_, a.data(), a.size(), sc.data()) != 0)
                throw std::runtime_error("could not attach standby adapter " + std::to_string(lora_extra));
        }

        std::vector<mtmd_bitmap*> bitmaps;
        auto free_bitmaps = [&]() { for (auto* b : bitmaps) mtmd_bitmap_free(b); bitmaps.clear(); };
        for (size_t i = 0; i < media.size(); ++i) {
            mtmd_helper_bitmap_wrapper w = mtmd_helper_bitmap_init_from_buf(
                mtmd_, reinterpret_cast<const unsigned char*>(media[i].data()), media[i].size(),
                false, mtmd_helper_init_opt_default());
            if (w.video_ctx) mtmd_helper_video_free(w.video_ctx);  // video isn't supported here
            if (!w.bitmap) {
                free_bitmaps();
                throw std::runtime_error("media " + std::to_string(i) + ": not a supported image or audio file");
            }
            bitmaps.push_back(w.bitmap);
        }

        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        mtmd_input_text text{prompt.c_str(), prompt.size(), /*add_special=*/true, /*parse_special=*/true};
        int32_t rc = mtmd_tokenize(mtmd_, chunks, &text,
                                   const_cast<const mtmd_bitmap**>(bitmaps.data()), bitmaps.size());
        free_bitmaps();
        if (rc != 0) {
            mtmd_input_chunks_free(chunks);
            throw std::runtime_error(rc == 1 ? "media markers in the prompt don't match the media given"
                                             : "media preprocessing failed");
        }

        GenerateResult result;
        result.prompt_tokens = static_cast<int>(mtmd_helper_get_n_tokens(chunks));
        std::vector<llama_token> text_tokens;  // for the repetition penalty
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
            size_t n = 0;
            const llama_token* t = mtmd_input_chunk_get_tokens_text(mtmd_input_chunks_get(chunks, i), &n);
            if (t) text_tokens.insert(text_tokens.end(), t, t + n);
        }
        result.evaluated_tokens = result.prompt_tokens;

        // Media aren't part of the token-based prefix cache: read fresh, and
        // leave the cache empty afterwards (snapshots of text prompts stay).
        llama_memory_clear(llama_get_memory(ctx_), true);
        kv_tokens_.clear();

        if (capture_hidden) {
            capture_state_.reset_captures();
            capture_state_.active.store(true, std::memory_order_release);
        }
        llama_pos n_past = 0;
        rc = mtmd_helper_eval_chunks(mtmd_, ctx_, chunks, 0, 0,
                                     static_cast<int32_t>(llama_n_batch(ctx_)), true, &n_past);
        if (capture_hidden) capture_state_.active.store(false, std::memory_order_release);
        mtmd_input_chunks_free(chunks);
        if (rc != 0) {
            llama_memory_clear(llama_get_memory(ctx_), true);
            throw std::runtime_error("evaluating the media prompt failed (rc=" + std::to_string(rc) + ")");
        }
        ++stat_requests_;
        stat_evaluated_ += result.evaluated_tokens;

        llama_sampler* sampler = _build_sampler(temperature, top_p, top_k, text_tokens);
        std::string full_text;
        int n_generated = 0;
        for (int step = 0; step < max_tokens; ++step) {
            if (_aborting()) { result.aborted = true; break; }
            llama_token tok = llama_sampler_sample(sampler, ctx_, -1);
            if (_ends_turn(tok)) break;
            std::string piece = _token_to_piece(tok);
            full_text += piece;
            ++n_generated;
            if (token_cb && !piece.empty()) token_cb(piece);
            if (capture_hidden) {
                capture_state_.reset_captures();
                capture_state_.active.store(true, std::memory_order_release);
            }
            llama_batch next = llama_batch_get_one(&tok, 1);
            int ret = llama_decode(ctx_, next);
            if (capture_hidden) capture_state_.active.store(false, std::memory_order_release);
            if (ret != 0) { result.aborted = _aborting(); break; }
        }
        llama_sampler_free(sampler);
        if (capture_hidden) result.hidden_states = _copy_captures();

        llama_memory_clear(llama_get_memory(ctx_), true);
        kv_tokens_.clear();
        result.text = std::move(full_text);
        result.completion_tokens = n_generated;
        return result;
    }

    // ── KV cache control (d12t) ─────────────────────────────────────────────

    void set_prefix_reuse(bool enabled) {
        ExclusiveLock lock(this, /*drops_slots=*/false);
        prefix_reuse_ = enabled;
        if (!enabled) _invalidate_kv();
    }

    // Shortest prompt read worth a snapshot (tokens evaluated).
    void set_snapshot_min_tokens(int n) {
        ExclusiveLock lock(this, /*drops_slots=*/false);
        min_snapshot_tokens_ = static_cast<size_t>(std::max(1, n));
    }

    // Number of unpinned in-memory snapshots kept (0 disables them). A
    // snapshot holds the full KV for its prompt: ~144 KB/token for an 8B
    // model with 36 layers and 8 KV heads, so ~430 MB at 3k tokens.
    void set_snapshot_slots(int n) {
        ExclusiveLock lock(this, /*drops_slots=*/false);
        snapshot_slots_ = std::max(0, n);
        _evict_snapshots();
    }

    void clear_kv() {
        ExclusiveLock lock(this);
        _invalidate_kv();
    }

    // Persist the live KV (the last request's prompt + reply) to `path`.
    // Returns the number of tokens saved (0 = nothing to save / failed).
    int save_state(const std::string& path) {
        ExclusiveLock lock(this, /*drops_slots=*/false);
        // h87e (5): with slots, the last request ran in one of them, and
        // sequence 0 held something older (a state loaded at the last shift).
        if (n_slots_ > 1 && last_seq_ > 0) {
            Slot& sl = slots_[static_cast<size_t>(last_seq_ - 1)];
            if (sl.busy) return 0;
            const llama_seq_id seq = static_cast<llama_seq_id>(last_seq_);
            const size_t keep = std::min(sl.prefilled, sl.kv.size());
            if (keep < sl.kv.size()) {
                if (!llama_memory_seq_rm(llama_get_memory(ctx_), seq, static_cast<llama_pos>(keep), -1)) return 0;
                sl.kv.resize(keep);
            }
            if (sl.kv.empty()) return 0;
            size_t n = llama_state_seq_save_file(ctx_, path.c_str(), seq, sl.kv.data(), sl.kv.size());
            return n > 0 ? static_cast<int>(sl.kv.size()) : 0;
        }
        // h87e (6): only what was read as prompt. The reply generated after
        // it was computed a token at a time and differs from a fresh read
        // (r9rd); saved and restored, it was reused for the next turn, whose
        // prompt holds that reply. The generated tail is dropped first (it
        // is never reused from the live cache either).
        if (kv_prefilled_ < kv_tokens_.size()) {
            if (llama_memory_seq_rm(llama_get_memory(ctx_), 0, static_cast<llama_pos>(kv_prefilled_), -1)) {
                kv_tokens_.resize(kv_prefilled_);
            } else {
                return 0;
            }
        }
        if (kv_tokens_.empty()) return 0;
        size_t n = llama_state_seq_save_file(ctx_, path.c_str(), 0,
                                             kv_tokens_.data(), kv_tokens_.size());
        return n > 0 ? static_cast<int>(kv_tokens_.size()) : 0;
    }

    // Load a state saved by save_state() into the live KV, and keep it as a
    // pinned snapshot (never evicted) so later requests can build on it.
    // Returns the number of tokens loaded (0 = failed; the cache is then empty).
    int load_state(const std::string& path) {
        // h87e (5): with slots, the state goes into slot 0, where the
        // scheduler's prefix match finds it (it never looks at sequence 0);
        // so the lock mustn't drop the slots' caches on the way out.
        ExclusiveLock lock(this, /*drops_slots=*/n_slots_ <= 1);
        for (auto& sl : slots_) if (sl.busy) return 0;
        _invalidate_kv();
        if (n_slots_ > 1) {
            std::vector<llama_token> toks(static_cast<size_t>(llama_n_ctx(ctx_)));
            size_t n_tok = 0;
            size_t n = llama_state_seq_load_file(ctx_, path.c_str(), 1, toks.data(), toks.size(), &n_tok);
            if (n == 0 || n_tok == 0) {
                llama_memory_clear(llama_get_memory(ctx_), true);
                return 0;
            }
            toks.resize(n_tok);
            slots_[0].kv = toks;
            slots_[0].prefilled = n_tok;
            slots_[0].used = ++admit_tick_;   // the newest, not first out (dfs3)
            slots_[0].held = true;            // until a request is given it (yj81.1)
            last_seq_ = 1;
            return static_cast<int>(n_tok);
        }
        std::vector<llama_token> toks(static_cast<size_t>(llama_n_ctx(ctx_)));
        size_t n_tok = 0;
        size_t n = llama_state_seq_load_file(ctx_, path.c_str(), 0,
                                             toks.data(), toks.size(), &n_tok);
        if (n == 0 || n_tok == 0) {
            llama_memory_clear(llama_get_memory(ctx_), true);
            return 0;
        }
        toks.resize(n_tok);
        kv_tokens_ = toks;
        // save_state writes prompt reads only (h87e 6), so all of it is
        // reusable. It was marked 0 here, to be reused through the pinned
        // snapshot; but the live cache then equals that snapshot, so it was
        // never restored, and the live path reused nothing of it: a state
        // carried across a gear shift was loaded and then read again.
        kv_prefilled_ = n_tok;
        _take_snapshot(/*pinned=*/true, n_tok);
        return static_cast<int>(n_tok);
    }

    py::dict kv_stats() {
        // Called with the GIL held: never wait behind a request (995m.1).
        std::unique_lock<std::mutex> lock(inference_mtx_, std::try_to_lock);
        if (!lock.owns_lock()) { py::dict busy; busy["busy"] = true; return busy; }
        py::dict d;
        d["prefix_reuse"] = prefix_reuse_;
        d["aborted_total"] = static_cast<int64_t>(stat_aborted_.load());
        d["reuse_align"] = static_cast<int64_t>(reuse_align_);
        d["cached_tokens"] = static_cast<int>(kv_tokens_.size());
        d["slots"] = n_slots_;
        if (n_slots_ > 1) {
            py::list sl;
            for (auto& s : slots_) sl.append(static_cast<int>(s.kv.size()));
            d["slot_cached_tokens"] = sl;
            py::list pf;
            for (auto& s : slots_) pf.append(static_cast<int>(s.prefilled));
            d["slot_prefilled_tokens"] = pf;
            d["last_seq"] = last_seq_;
            d["batched_steps"] = stat_batched_steps_;
            d["batched_rows"] = stat_batched_rows_;
            // Where a scheduler step's time goes, ms in all: MTP drafting, the
            // target's decode, the drafter's update from the batch (995m.8).
            d["sched_draft_ms"] = stat_sched_us_[0] / 1000;
            d["sched_decode_ms"] = stat_sched_us_[1] / 1000;
            d["sched_spec_process_ms"] = stat_sched_us_[2] / 1000;
            d["sched_cache_full"] = stat_sched_full_;
        }
        d["snapshot_slots"] = snapshot_slots_;
        d["snapshot_min_tokens"] = static_cast<long long>(min_snapshot_tokens_);
        py::list snaps;
        size_t bytes = 0;
        for (const auto& sn : snapshots_) {
            py::dict e;
            e["tokens"] = static_cast<int>(sn.tokens.size());
            e["bytes"] = static_cast<long long>(sn.data.size());
            e["pinned"] = sn.pinned;
            e["prefilled"] = static_cast<int>(sn.prefilled);
            snaps.append(e);
            bytes += sn.data.size();
        }
        d["snapshots"] = snaps;
        d["snapshot_bytes"] = static_cast<long long>(bytes);
        d["requests"] = stat_requests_;
        d["reused_tokens_total"] = stat_reused_;
        d["evaluated_tokens_total"] = stat_evaluated_;
        d["snapshot_restores"] = stat_restores_;
        return d;
    }

    // List active adapter count (for health/status reporting)
    int active_adapter_count() const {
        return static_cast<int>(lora_adapters_.size());
    }

    // ── Accessors ─────────────────────────────────────────────────────────────

    int n_vocab()       const { return llama_vocab_n_tokens(vocab_); }
    int n_embd()        const { return llama_model_n_embd(model_); }
    int n_layer()       const { return llama_model_n_layer(model_); }
    bool has_gpu()      const { return n_gpu_layers_ != 0; }  // layers offloaded (frlp; was a TODO returning false)
    std::string model_path() const { return model_path_; }
    std::string kv_type() const { return kv_type_; }
    int slots() const { return n_slots_; }
    // MB of GPU memory this backend allocated (model + context, MTP draft,
    // projector), measured at load; 0 on the CPU.
    long long vram_mb() const { return (vram_main_ + vram_mtp_ + vram_mmproj_) / (1024 * 1024); }

    // GGUF general.architecture ("gemma4", "qwen3vl", ...): the prompt format
    // follows the model, not its file name (a symlink like core.gguf says
    // nothing about what it points to).
    std::string architecture() const {
        char buf[128] = {0};
        int n = llama_model_meta_val_str(model_, "general.architecture", buf, sizeof(buf));
        return n > 0 ? std::string(buf) : std::string();
    }

    std::vector<int> capture_layers() const {
        return capture_state_.capture_layers;
    }

    void set_capture_layers(std::vector<int> layers) {
        ExclusiveLock lock(this);
        capture_state_.capture_layers = std::move(layers);
    }

    // xzi: opt into capturing ALL prompt-token residuals (n_embd × n_tokens)
    // instead of just the last token — for SAE atlas sample efficiency. Default
    // off keeps the polygraph's last-token behavior.
    void set_capture_all_tokens(bool enabled) {
        capture_state_.all_tokens.store(enabled, std::memory_order_release);
    }
    bool capture_all_tokens() const {
        return capture_state_.all_tokens.load(std::memory_order_acquire);
    }

private:
    // ── Abort (yj81.1) ────────────────────────────────────────────────────
    // abort_generation() stops every generation in flight, and any that start
    // before they have all ended: the decode loops check abort_ between
    // tokens, and llama.cpp's abort callback checks it inside a decode (on the
    // CPU backend; on the GPU the loops' checks stop it). It is only set while
    // something runs, and the last generation to end clears it, so a stale
    // abort never stops the next request.
    //
    // abort_request(tag) stops only the generations bound to that tag (the
    // session they serve): bind_request(tag) on a thread tags the next
    // generation started on it, so one person's "stop" doesn't end another's
    // reply or her own background work on the other slots.
    using Flag = std::shared_ptr<std::atomic<bool>>;
    struct SlotReq;
    std::atomic<int> running_{0};
    std::atomic<bool> abort_{false};
    std::atomic<long long> stat_aborted_{0};
    std::mutex tags_mtx_;
    std::unordered_multimap<std::string, Flag> tags_;
    std::atomic<std::atomic<bool>*> cur_flag_{nullptr};   // the exclusive request's own flag
    inline static thread_local std::string tl_tag_;
    inline static thread_local Flag tl_flag_;
    struct Running {
        LlamaCppBackend* b;
        std::string tag;
        Flag flag, prev;
        explicit Running(LlamaCppBackend* backend) : b(backend) {
            b->running_.fetch_add(1);
            tag.swap(tl_tag_);
            if (!tag.empty()) {
                flag = std::make_shared<std::atomic<bool>>(false);
                std::lock_guard<std::mutex> lk(b->tags_mtx_);
                b->tags_.emplace(tag, flag);
            }
            prev = tl_flag_;
            tl_flag_ = flag;
        }
        ~Running() {
            tl_flag_ = prev;
            if (flag) {
                std::lock_guard<std::mutex> lk(b->tags_mtx_);
                auto range = b->tags_.equal_range(tag);
                for (auto it = range.first; it != range.second; ++it)
                    if (it->second == flag) { b->tags_.erase(it); break; }
            }
            if (b->running_.fetch_sub(1) == 1) b->abort_.store(false);
        }
    };
    // Held with the exclusive lock: this request's flag is the one to check.
    struct CurFlag {
        LlamaCppBackend* b;
        explicit CurFlag(LlamaCppBackend* backend) : b(backend) { b->cur_flag_.store(tl_flag_.get()); }
        ~CurFlag() { b->cur_flag_.store(nullptr); }
    };
    bool _aborting_all() const { return abort_.load(std::memory_order_relaxed); }
    bool _aborting() const {
        if (_aborting_all()) return true;
        auto* f = cur_flag_.load(std::memory_order_relaxed);
        return f && f->load(std::memory_order_relaxed);
    }
    static bool _abort_cb(void* p) { return static_cast<LlamaCppBackend*>(p)->_aborting(); }
    static bool _flagged(const std::shared_ptr<SlotReq>& r) { return r->flag && r->flag->load(); }

  public:
    // Stop every generation in flight; false when none was running.
    bool abort_generation() {
        if (running_.load() <= 0) return false;
        abort_.store(true);
        ++stat_aborted_;
        return true;
    }
    // Stop the generations bound to `tag`; how many were stopped.
    int abort_request(const std::string& tag) {
        if (tag.empty()) return 0;
        int n = 0;
        std::lock_guard<std::mutex> lk(tags_mtx_);
        auto range = tags_.equal_range(tag);
        for (auto it = range.first; it != range.second; ++it) {
            if (!it->second->exchange(true)) ++n;
        }
        stat_aborted_ += n;
        return n;
    }
    // Tag the next generation started on this thread ("" clears it).
    static void bind_request(const std::string& tag) { tl_tag_ = tag; }
    bool generating() const { return running_.load() > 0; }

  private:
    std::string model_path_;
    std::string kv_type_ = "f16";
    long long vram_main_ = 0, vram_mtp_ = 0, vram_mmproj_ = 0;  // bytes
    int n_gpu_layers_ = 0;
    llama_model* model_ = nullptr;
    llama_context* ctx_ = nullptr;
    const llama_vocab* vocab_ = nullptr;
    llama_token turn_open_ = LLAMA_TOKEN_NULL;
    bool _ends_turn(llama_token t) const {
        return llama_vocab_is_eog(vocab_, t) || (turn_open_ != LLAMA_TOKEN_NULL && t == turn_open_);
    }

    // ── Media state (frlp) ────────────────────────────────────────────────
    mtmd_context* mtmd_ = nullptr;
    std::string mmproj_path_;
    float repeat_penalty_ = 1.0f;  // set per request, under inference_mtx_

    // ── MTP state (ojwf) ──────────────────────────────────────────────────
    llama_model* mtp_model_ = nullptr;
    llama_context* mtp_ctx_ = nullptr;
    common_speculative* spec_ = nullptr;
    std::string mtp_path_;
    int mtp_n_max_ = 0;
    long long stat_drafted_ = 0, stat_accepted_ = 0;

    void _free_mtp() {
        if (spec_) { common_speculative_free(spec_); spec_ = nullptr; }
        if (mtp_ctx_) { llama_free(mtp_ctx_); mtp_ctx_ = nullptr; }
        if (mtp_model_) { llama_model_free(mtp_model_); mtp_model_ = nullptr; }
        // The driver switched the target to emitting next-n embeddings; a
        // plain decode doesn't need them.
        if (ctx_) llama_set_embeddings_nextn(ctx_, false, false);
        mtp_path_.clear();
        mtp_n_max_ = 0;
        vram_mtp_ = 0;
    }

public:
    // ── Reader context (d3px) ────────────────────────────────────────────────
    // A second, small context on the same weights that reads a prompt and
    // returns the last-token hidden state of `layers`, generating nothing.
    // Its own KV cache, capture state and lock: a read never waits for the
    // main context's generation (the second mind's verdicts held Prime's for
    // 7.7 s at a time, 2026-11-27). No LoRA adapter and no MTP: the probes
    // read the plain model. Created on first use (small: kReaderCtx tokens).
    std::unordered_map<int, std::vector<float>> read_hidden(const std::string& prompt,
                                                            const std::vector<int>& layers,
                                                            int* n_tokens = nullptr) {
        std::lock_guard<std::mutex> lock(reader_mtx_);
        if (!reader_ctx_) _init_reader();
        std::vector<llama_token> toks = _tokenize(prompt, true);
        if (toks.empty()) throw std::runtime_error("empty prompt");
        if (toks.size() > static_cast<size_t>(kReaderCtx))
            throw std::runtime_error("prompt longer than the reader's " + std::to_string(kReaderCtx) + " tokens");
        if (n_tokens) *n_tokens = static_cast<int>(toks.size());
        reader_state_.capture_layers = layers;
        llama_memory_clear(llama_get_memory(reader_ctx_), true);
        reader_state_.reset_captures();
        reader_state_.active.store(true, std::memory_order_release);
        llama_batch batch = llama_batch_get_one(toks.data(), static_cast<int32_t>(toks.size()));
        int rc = llama_decode(reader_ctx_, batch);
        reader_state_.active.store(false, std::memory_order_release);
        llama_memory_clear(llama_get_memory(reader_ctx_), true);
        if (rc != 0) throw std::runtime_error("reader decode failed (rc=" + std::to_string(rc) + ")");
        std::unordered_map<int, std::vector<float>> out;
        std::lock_guard<std::mutex> lk(reader_state_.mtx);
        for (auto& [layer_idx, cap] : reader_state_.captures)
            if (!cap.data.empty()) out[layer_idx] = cap.data;
        return out;
    }

private:
    // Small on purpose: on Core 12B (GPU) a 1024-token context with a
    // 1024-token micro-batch cost 1.43 GB of VRAM, most of it Gemma's 262k-wide
    // logits for every token of the micro-batch. The reader needs no logits.
    static constexpr int kReaderCtx = 512;
    static constexpr int kReaderUbatch = 64;

    void _init_reader() {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = kReaderCtx;
        cp.n_batch = kReaderCtx;
        cp.n_ubatch = kReaderUbatch;
        cp.n_threads = reader_threads_;
        cp.n_threads_batch = reader_threads_;
        if (n_gpu_layers_ == 0) gaia_cpu_only(cp);
        cp.cb_eval = gaia_cb_eval;
        cp.cb_eval_user_data = &reader_state_;
        reader_ctx_ = llama_init_from_model(model_, cp);
        if (!reader_ctx_) throw std::runtime_error("could not create the reader context");
    }

    llama_context* reader_ctx_ = nullptr;
    HiddenStateCaptureState reader_state_;
    std::mutex reader_mtx_;
    int reader_threads_ = 4;

    // Copy what the hidden-state callback captured (caller decides when the
    // capture belongs to a real token of the reply).
    std::unordered_map<int, std::vector<float>> _copy_captures() {
        std::unordered_map<int, std::vector<float>> out;
        std::lock_guard<std::mutex> lk(capture_state_.mtx);
        for (auto& [layer_idx, cap] : capture_state_.captures)
            if (!cap.data.empty()) out[layer_idx] = cap.data;
        return out;
    }

    // One token's row from an all-tokens capture (token-major, n_embd each).
    std::unordered_map<int, std::vector<float>> _copy_capture_row(size_t row) {
        std::unordered_map<int, std::vector<float>> out;
        std::lock_guard<std::mutex> lk(capture_state_.mtx);
        for (auto& [layer_idx, cap] : capture_state_.captures) {
            const size_t n = static_cast<size_t>(cap.n_embd);
            if (n == 0 || cap.data.size() < (row + 1) * n) continue;
            out[layer_idx].assign(cap.data.begin() + row * n, cap.data.begin() + (row + 1) * n);
        }
        return out;
    }

    // ── Several requests at once (995m.1) ─────────────────────────────────
    // With n_slots_ > 1 a scheduler thread owns the context while any slot is
    // busy: each step decodes one batch holding every generating request's
    // next token plus a chunk of a new request's prompt, then samples each
    // request from its own row with its own sampler. Callers wait for their
    // text and run their callbacks on their own thread (the scheduler never
    // touches Python). Slot i is sequence i+1; sequence 0 belongs to the
    // paths that run alone (MTP, images, a full-prompt capture), which take
    // ExclusiveLock: new requests wait while one is queued, and the batch
    // finishes what it has before handing the context over.
    struct SlotReq {
        std::vector<llama_token> prompt;
        int max_tokens = 0;
        float temperature = 0.7f, top_p = 0.9f, penalty = 1.0f;
        int top_k = 0;
        bool capture = false;
        std::mutex m;
        std::condition_variable cv;
        std::deque<std::string> pieces;
        bool done = false;
        std::string error;
        GenerateResult result;
        // scheduler-only
        int slot = -1;
        size_t fed = 0;              // prompt tokens in the KV so far
        bool sampling = false;       // prompt read; generating
        bool last = false;           // max_tokens reached: its last token is fed, not sampled after
        llama_token next = LLAMA_TOKEN_NULL;
        int n_gen = 0;
        llama_sampler* smpl = nullptr;
        std::string text;
        std::unordered_map<int, std::vector<float>> hidden;
        std::vector<llama_token> draft;   // this step's MTP draft (995m.8)
        Flag flag;                        // set by abort_request(its tag)
    };
    struct Slot {
        std::vector<llama_token> kv;   // tokens in this sequence's KV
        size_t prefilled = 0;          // how many of them were read as prompt (r9rd)
        bool busy = false;
        uint64_t used = 0;             // admission tick it was last given (dfs3)
        // yj81.1: a state restored by load_state is kept until a request is
        // given this slot. After a gear shift the warm-up, entity extraction
        // and goal check each took an idle slot, and the third evicted the
        // restored conversation (oldest tick) before her reply could use it.
        bool held = false;
    };
    uint64_t admit_tick_ = 0;

    // Run-alone lock: holds inference_mtx_ for an operation that uses the
    // context by itself. Counting the waiters stops the scheduler admitting
    // new requests; drops_slots: the operation may clear or change the whole
    // cache (most do), so the slots' cached prompts are let go afterwards.
    struct ExclusiveLock {
        LlamaCppBackend* b;
        bool drops;
        std::unique_lock<std::mutex> lk;
        ExclusiveLock(LlamaCppBackend* be, bool drops_slots = true)
            : b(be), drops(drops_slots) {
            b->exclusive_waiting_.fetch_add(1);
            lk = std::unique_lock<std::mutex>(b->inference_mtx_);
            b->exclusive_waiting_.fetch_sub(1);
        }
        ~ExclusiveLock() {
            if (drops) b->_drop_slot_caches();
            lk.unlock();
            b->sched_cv_.notify_all();
        }
    };

    int n_slots_ = 1;
    std::vector<Slot> slots_;
    std::mutex sched_mtx_;
    std::condition_variable sched_cv_;
    std::deque<std::shared_ptr<SlotReq>> pending_;
    int n_active_ = 0;                     // under sched_mtx_
    bool sched_stop_ = false;              // under sched_mtx_
    std::atomic<int> exclusive_waiting_{0};
    std::thread sched_thread_;
    long long stat_batched_steps_ = 0, stat_batched_rows_ = 0;
    long long stat_sched_us_[3] = {0, 0, 0};  // draft, decode, spec process (995m.8)
    long long stat_sched_full_ = 0;           // steps that found the cache full
    static constexpr int kPrefillChunk = 512;  // prompt tokens per step while others generate

    // Forget what the slots' sequences hold (call with inference_mtx_ held).
    void _drop_slot_caches() {
        if (slots_.empty()) return;
        llama_memory_t mem = llama_get_memory(ctx_);
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].busy) continue;
            if (!slots_[i].kv.empty()) llama_memory_seq_rm(mem, static_cast<llama_seq_id>(i + 1), -1, -1);
            slots_[i].kv.clear();
        }
    }

    bool _sched_idle() {
        std::lock_guard<std::mutex> lk(sched_mtx_);
        return pending_.empty() && n_active_ == 0;
    }

    // Whether a plain request goes to the scheduler: with slots, all of them
    // (the scheduler drafts per slot when MTP is on, 995m.8: before, an MTP
    // request ran alone while the scheduler was idle, which it stayed while
    // that request drafted, so every later one ran alone too, in turn). A
    // full-prompt capture always runs alone.
    bool _batched(bool capture_hidden) {
        if (n_slots_ <= 1) return false;
        if (capture_hidden && capture_state_.all_tokens.load(std::memory_order_acquire)) return false;
        // GAIA_CPP_MTP_ALONE=1: the old rule (a drafting request runs alone
        // while the scheduler is idle), kept to compare and as a fallback.
        static const bool mtp_alone = [] { const char* v = std::getenv("GAIA_CPP_MTP_ALONE"); return v && *v == '1'; }();
        if (spec_ && mtp_alone && _sched_idle()) return false;
        return true;   // 995m.8: the scheduler drafts too, so MTP requests batch
    }

    GenerateResult _generate_batched(
        const std::string& prompt, std::function<void(const std::string&)> token_cb,
        int max_tokens, float temperature, float top_p, int top_k, bool capture_hidden,
        float repeat_penalty
    ) {
        auto r = std::make_shared<SlotReq>();
        r->prompt = _tokenize(prompt, true);
        r->max_tokens = max_tokens;
        r->temperature = temperature;
        r->top_p = top_p;
        r->top_k = top_k;
        r->penalty = repeat_penalty;
        r->capture = capture_hidden && !capture_state_.capture_layers.empty();
        r->flag = tl_flag_;
        if (r->prompt.empty()) return r->result;
        {
            std::lock_guard<std::mutex> lk(sched_mtx_);
            if (sched_stop_) throw std::runtime_error("backend is shutting down");
            pending_.push_back(r);
        }
        sched_cv_.notify_all();

        GaiaUtf8Stream out{token_cb, {}};
        for (;;) {
            std::deque<std::string> got;
            bool done;
            {
                std::unique_lock<std::mutex> lk(r->m);
                r->cv.wait(lk, [&] { return r->done || !r->pieces.empty(); });
                got.swap(r->pieces);
                done = r->done;
            }
            for (auto& p : got) out.push(p);
            if (done) break;
        }
        if (!r->error.empty()) throw std::runtime_error(r->error);
        GenerateResult res = std::move(r->result);
        res.text.resize(gaia_utf8_complete_len(res.text));
        return res;
    }

    void _sched_loop() {
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(sched_mtx_);
                sched_cv_.wait(lk, [&] {
                    return sched_stop_ || (!pending_.empty() && exclusive_waiting_.load() == 0);
                });
                if (sched_stop_) {
                    for (auto& r : pending_) _finish(r, "backend is shutting down", /*counted=*/false);
                    pending_.clear();
                    return;
                }
            }
            std::unique_lock<std::mutex> inf(inference_mtx_);
            try {
                _run_episode();
            } catch (const std::exception& e) {
                fprintf(stderr, "gaia_cpp: scheduler step failed: %s\n", e.what());
            }
        }
    }

    // Hand a finished request back to its caller.
    void _finish(const std::shared_ptr<SlotReq>& r, const std::string& error = "", bool counted = true) {
        if (r->smpl) { llama_sampler_free(r->smpl); r->smpl = nullptr; }
        if (r->slot >= 0) slots_[static_cast<size_t>(r->slot)].busy = false;
        r->result.text = r->text;
        r->result.completion_tokens = r->n_gen;
        r->result.hidden_states = std::move(r->hidden);
        if (counted) {
            std::lock_guard<std::mutex> lk(sched_mtx_);
            --n_active_;
        }
        {
            std::lock_guard<std::mutex> lk(r->m);
            r->error = error;
            r->done = true;
        }
        r->cv.notify_all();
    }

    // Take waiting requests into free slots (inference_mtx_ held). A request
    // takes the free slot whose cached tokens share most of its prompt.
    // What a slot's cache would give this prompt: only what was read as prompt
    // (KV written while generating was computed a token at a time and differs
    // from a fresh read, r9rd), never the last token (it gives the logits),
    // rounded down to the reuse alignment.
    size_t _usable_reuse(const Slot& sl, const std::vector<llama_token>& prompt) const {
        if (!prefix_reuse_ || prompt.empty()) return 0;
        size_t reuse = std::min({_common_prefix(sl.kv, prompt), sl.prefilled, sl.kv.size()});
        if (reuse >= prompt.size()) reuse = prompt.size() - 1;
        if (reuse_align_) reuse -= reuse % reuse_align_;
        return reuse;
    }

    void _admit(std::vector<std::shared_ptr<SlotReq>>& active) {
        llama_memory_t mem = llama_get_memory(ctx_);
        while (static_cast<int>(active.size()) < n_slots_ && exclusive_waiting_.load() == 0) {
            std::shared_ptr<SlotReq> r;
            {
                std::lock_guard<std::mutex> lk(sched_mtx_);
                if (pending_.empty()) return;
                r = pending_.front();
                pending_.pop_front();
                ++n_active_;
            }
            // dfs3: the slot whose cache this request would actually use. A
            // slot sharing a few opening tokens used to win over an empty one,
            // so a short check and the conversation took turns in one slot and
            // each wiped the other. With nothing usable anywhere, an empty slot,
            // else the one least recently given.
            int best = -1;
            size_t best_reuse = 0;
            for (int i = 0; i < n_slots_; ++i) {
                const Slot& c = slots_[static_cast<size_t>(i)];
                if (c.busy) continue;
                size_t u = _usable_reuse(c, r->prompt);
                if (u > best_reuse) { best = i; best_reuse = u; }
            }
            // A held slot (a restored state, yj81.1) is passed over while
            // another idle slot can be given instead.
            for (int pass = 0; pass < 2 && best < 0; ++pass) {
                for (int i = 0; i < n_slots_; ++i) {
                    const Slot& c = slots_[static_cast<size_t>(i)];
                    if (c.busy) continue;
                    if (pass == 0 && c.held && !c.kv.empty()) continue;
                    if (best < 0) { best = i; continue; }
                    const Slot& b = slots_[static_cast<size_t>(best)];
                    if (b.kv.empty()) continue;
                    if (c.kv.empty() || c.used < b.used) best = i;
                }
            }
            Slot& sl = slots_[static_cast<size_t>(best)];
            sl.held = false;
            sl.used = ++admit_tick_;
            const llama_seq_id seq = static_cast<llama_seq_id>(best + 1);
            size_t reuse = _usable_reuse(sl, r->prompt);
            if (!llama_memory_seq_rm(mem, seq, static_cast<llama_pos>(reuse), -1)) {
                llama_memory_seq_rm(mem, seq, -1, -1);
                reuse = 0;
            }
            sl.kv.resize(reuse);
            sl.prefilled = reuse;
            sl.busy = true;
            last_seq_ = static_cast<int>(seq);
            r->slot = best;
            r->fed = reuse;
            r->smpl = _build_sampler(r->temperature, r->top_p, r->top_k, r->prompt, r->penalty);
            r->result.prompt_tokens = static_cast<int>(r->prompt.size());
            r->result.reused_tokens = static_cast<int>(reuse);
            r->result.evaluated_tokens = static_cast<int>(r->prompt.size() - reuse);
            ++stat_requests_;
            stat_reused_ += static_cast<long long>(reuse);
            stat_evaluated_ += r->result.evaluated_tokens;
            active.push_back(r);
        }
    }

    // Make room in a full cache: drop sequence 0's cache and idle slots'.
    bool _make_room() {
        llama_memory_t mem = llama_get_memory(ctx_);
        bool freed = false;
        if (!kv_tokens_.empty()) {
            llama_memory_seq_rm(mem, 0, -1, -1);
            kv_tokens_.clear();
            freed = true;
        }
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].busy || slots_[i].kv.empty()) continue;
            llama_memory_seq_rm(mem, static_cast<llama_seq_id>(i + 1), -1, -1);
            slots_[i].kv.clear();
            freed = true;
        }
        return freed;
    }

    // Decode steps until no slot is busy (inference_mtx_ held).
    // With an MTP draft (spec_, 995m.8) every generating slot proposes up to
    // n_max tokens a step, all slots drafted in one call; the step feeds each
    // slot's last token plus its draft, and the slot keeps the target's own
    // samples while they match its draft (as _generate_mtp does, per slot).
    void _run_episode() {
        // One step = one micro-batch: llama_decode splits anything larger into
        // n_ubatch pieces, and a hidden-state reading is taken per piece, so
        // its rows would no longer line up with the batch (995m.1).
        const int cap = static_cast<int>(std::min(llama_n_batch(ctx_), llama_n_ubatch(ctx_)));
        common_batch batch(ctx_);
        llama_memory_t mem = llama_get_memory(ctx_);
        std::vector<std::shared_ptr<SlotReq>> active;
        struct Out { std::shared_ptr<SlotReq> r; int row; };   // row: its first logits row
        struct Fed { std::shared_ptr<SlotReq> r; int n; bool tok; };  // n prompt tokens, or the sampled token

        for (;;) {
            // abort_request: only the flagged requests end, with what they have.
            for (auto it = active.begin(); it != active.end();) {
                if (!_flagged(*it)) { ++it; continue; }
                auto r = *it;
                llama_memory_seq_rm(mem, r->slot + 1, -1, -1);
                slots_[static_cast<size_t>(r->slot)].kv.clear();
                r->result.aborted = true;
                _finish(r);
                it = active.erase(it);
            }
            {
                std::vector<std::shared_ptr<SlotReq>> dropped;
                {
                    std::lock_guard<std::mutex> lk(sched_mtx_);
                    for (auto it = pending_.begin(); it != pending_.end();) {
                        if (_flagged(*it)) { dropped.push_back(*it); it = pending_.erase(it); }
                        else ++it;
                    }
                }
                for (auto& r : dropped) _finish(r, "generation aborted", /*counted=*/false);
            }
            if (_aborting_all()) {
                // Every request ends with what it has; the queued ones aren't started.
                for (auto& r : active) {
                    Slot& sl = slots_[static_cast<size_t>(r->slot)];
                    llama_memory_seq_rm(mem, r->slot + 1, -1, -1);
                    sl.kv.clear();
                    r->result.aborted = true;
                    _finish(r);
                }
                active.clear();
                std::deque<std::shared_ptr<SlotReq>> queued;
                {
                    std::lock_guard<std::mutex> lk(sched_mtx_);
                    queued.swap(pending_);
                }
                for (auto& r : queued) _finish(r, "generation aborted", /*counted=*/false);
                break;
            }
            _admit(active);
            if (active.empty()) break;

            // Drafts first, for every generating slot at once.
            if (spec_) {
                bool drafting = false;
                for (auto& r : active) {
                    r->draft.clear();
                    if (!r->sampling || r->last) continue;
                    const int n_max = std::min(mtp_n_max_, r->max_tokens - r->n_gen - 1);
                    if (n_max <= 0) continue;
                    Slot& sl = slots_[static_cast<size_t>(r->slot)];
                    common_speculative_get_draft_params(spec_, r->slot + 1) = {
                        /* .drafting = */ true,
                        /* .n_max    = */ n_max,
                        /* .pos0     = */ static_cast<llama_pos>(sl.kv.size()),
                        /* .id_last  = */ r->next,
                        /* .prompt   = */ &sl.kv,
                        /* .result   = */ &r->draft,
                    };
                    drafting = true;
                }
                if (drafting) {
                    const auto t0 = std::chrono::steady_clock::now();
                    common_speculative_draft(spec_);
                    stat_sched_us_[0] += std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count();
                }
            }

            batch.clear();
            std::vector<Out> outs;
            std::vector<Fed> fed;
            std::vector<int> out_rows;   // every logits row, in batch order: the reading rows
            auto add = [&](llama_token t, llama_pos pos, llama_seq_id seq, bool logits) {
                const int i = batch.add(t, pos, seq, logits);
                if (logits) out_rows.push_back(i);
                return i;
            };
            bool any_sampling = false;
            for (auto& r : active) {
                if (!r->sampling) continue;
                any_sampling = true;
                Slot& sl = slots_[static_cast<size_t>(r->slot)];
                const llama_pos p0 = static_cast<llama_pos>(sl.kv.size());
                int row = add(r->next, p0, r->slot + 1, true);
                for (size_t i = 0; i < r->draft.size(); ++i)
                    add(r->draft[i], p0 + 1 + static_cast<llama_pos>(i), r->slot + 1, true);
                outs.push_back({r, row});
                fed.push_back({r, 1, true});
            }
            // Prompts: a chunk per step while others generate (they shouldn't
            // stall behind a long read), the whole room when none do.
            int budget = any_sampling ? kPrefillChunk : cap - batch.size();
            for (auto& r : active) {
                if (r->sampling || budget <= 0) continue;
                Slot& sl = slots_[static_cast<size_t>(r->slot)];
                const int left = static_cast<int>(r->prompt.size() - r->fed);
                const int n = std::min(left, std::min(budget, cap - batch.size()));
                if (n <= 0) continue;
                int last_row = -1;
                for (int k = 0; k < n; ++k) {
                    const size_t at = r->fed + static_cast<size_t>(k);
                    last_row = add(r->prompt[at], static_cast<llama_pos>(sl.kv.size() + k), r->slot + 1,
                                   at + 1 == r->prompt.size());
                }
                if (r->fed + static_cast<size_t>(n) == r->prompt.size()) outs.push_back({r, last_row});
                fed.push_back({r, n, false});
                budget -= n;
            }
            if (batch.size() == 0) break;  // nothing fits: shouldn't happen

            bool capture = false;
            for (auto& o : outs) capture = capture || o.r->capture;
            if (capture) {
                capture_state_.reset_captures();
                capture_state_.rows.assign(out_rows.begin(), out_rows.end());
                capture_state_.batch_tokens = batch.size();
                capture_state_.active.store(true, std::memory_order_release);
            }
            const auto t_dec = std::chrono::steady_clock::now();
            int ret = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret == 1) ++stat_sched_full_;
            if (ret == 1 && _make_room()) ret = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            const auto t_proc = std::chrono::steady_clock::now();
            stat_sched_us_[1] += std::chrono::duration_cast<std::chrono::microseconds>(t_proc - t_dec).count();
            if (capture) {
                capture_state_.active.store(false, std::memory_order_release);
                capture_state_.rows.clear();
                capture_state_.batch_tokens = 0;
            }
            // The drafter keeps its own state from every target batch.
            if (ret == 0 && spec_ && !common_speculative_process(spec_, batch)) ret = -1;
            stat_sched_us_[2] += std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t_proc).count();
            if (ret != 0) {
                // Full (or failed): stop these requests with what they have,
                // as the single path does, and don't trust their caches.
                for (auto& r : active) {
                    Slot& sl = slots_[static_cast<size_t>(r->slot)];
                    llama_memory_seq_rm(mem, r->slot + 1, -1, -1);
                    sl.kv.clear();
                    r->result.aborted = _aborting_all() || _flagged(r);
                    _finish(r);
                }
                active.clear();
                continue;
            }
            ++stat_batched_steps_;
            stat_batched_rows_ += batch.size();

            // What is now in each sequence's KV (accepted drafts: below).
            for (auto& f : fed) {
                Slot& sl = slots_[static_cast<size_t>(f.r->slot)];
                if (f.tok) {
                    sl.kv.push_back(f.r->next);
                } else {
                    sl.kv.insert(sl.kv.end(), f.r->prompt.begin() + static_cast<long>(f.r->fed),
                                 f.r->prompt.begin() + static_cast<long>(f.r->fed) + f.n);
                    f.r->fed += static_cast<size_t>(f.n);
                    sl.prefilled = sl.kv.size();
                }
            }

            // The readings, one per logits row; each request keeps the row of
            // the last token it wrote to its KV this step.
            std::unordered_map<int, std::pair<size_t, std::vector<float>>> caps;
            if (capture) {
                std::lock_guard<std::mutex> lk(capture_state_.mtx);
                for (auto& [layer, c] : capture_state_.captures) {
                    if (c.n_embd <= 0) continue;
                    const size_t w = static_cast<size_t>(c.n_embd);
                    if (c.data.size() != w * out_rows.size()) continue;
                    caps[layer] = {w, std::move(c.data)};
                }
            }
            auto keep_reading = [&](const std::shared_ptr<SlotReq>& r, int row) {
                if (!r->capture || caps.empty()) return;
                auto it = std::lower_bound(out_rows.begin(), out_rows.end(), row);
                if (it == out_rows.end() || *it != row) return;
                const size_t k = static_cast<size_t>(it - out_rows.begin());
                for (auto& [layer, wd] : caps) {
                    const size_t w = wd.first;
                    r->hidden[layer].assign(wd.second.begin() + static_cast<long>(k * w),
                                            wd.second.begin() + static_cast<long>((k + 1) * w));
                }
            };

            // Sample each request that has logits this step.
            std::vector<std::shared_ptr<SlotReq>> finished;
            for (auto& o : outs) {
                auto& r = o.r;
                Slot& sl = slots_[static_cast<size_t>(r->slot)];
                const llama_seq_id seq = r->slot + 1;
                // The single path feeds every sampled token back, the last
                // too: its readings (and its cache) end at the last token
                // written. This step fed it; done.
                if (r->last) { keep_reading(r, o.row); finished.push_back(r); continue; }
                const bool first = !r->sampling;
                if (first) {
                    keep_reading(r, o.row);
                    r->sampling = true;
                    if (spec_) common_speculative_begin(spec_, seq, sl.kv);
                    if (r->max_tokens <= 0) { finished.push_back(r); continue; }
                }
                // The target samples each row itself; a draft token counts
                // only while the target picked the same one.
                const size_t m = r->draft.size();
                std::vector<llama_token> ids;
                for (size_t i = 0; i <= m; ++i) {
                    llama_token tok = llama_sampler_sample(r->smpl, ctx_, o.row + static_cast<int>(i));
                    ids.push_back(tok);
                    if (i < m && tok != r->draft[i]) break;
                }
                const size_t n_acc = ids.size() - 1;
                if (spec_ && !first) {
                    common_speculative_accept(spec_, seq, static_cast<uint16_t>(n_acc));
                    r->result.draft_tokens += static_cast<int>(m);
                    r->result.draft_accepted += static_cast<int>(n_acc);
                    stat_drafted_ += static_cast<long long>(m);
                    stat_accepted_ += static_cast<long long>(n_acc);
                }
                int read_row = o.row;   // the last token now in its KV
                bool stop = false;
                for (size_t k = 0; k < ids.size(); ++k) {
                    const llama_token tok = ids[k];
                    if (_ends_turn(tok)) { stop = true; break; }
                    std::string piece = _token_to_piece(tok);
                    r->text += piece;
                    ++r->n_gen;
                    if (!piece.empty()) {
                        { std::lock_guard<std::mutex> lk(r->m); r->pieces.push_back(piece); }
                        r->cv.notify_all();
                    }
                    if (k < n_acc) {            // an accepted draft: already decoded
                        sl.kv.push_back(tok);
                        read_row = o.row + 1 + static_cast<int>(k);
                    } else {
                        r->next = tok;          // fed next step
                    }
                    if (r->n_gen >= r->max_tokens) {
                        if (k < n_acc) stop = true;   // in the KV already
                        else r->last = true;
                        break;
                    }
                }
                // Rejected drafts (and any past the stop) leave the KV.
                if (m > 0) llama_memory_seq_rm(mem, seq, static_cast<llama_pos>(sl.kv.size()), -1);
                if (!first) keep_reading(r, read_row);
                if (stop) finished.push_back(r);
            }
            for (auto& r : finished) {
                _finish(r);
                active.erase(std::remove(active.begin(), active.end(), r), active.end());
            }
        }
    }

    HiddenStateCaptureState capture_state_;
    std::mutex inference_mtx_;
    std::vector<llama_adapter_lora*> lora_adapters_;
    std::vector<float> lora_scales_;
    std::vector<llama_adapter_lora*> standby_lora_;   // idr0.7.1: attached per request

    // Attach exactly the active set again (inference_mtx_ held).
    void _apply_active_lora() {
        if (lora_adapters_.empty()) llama_set_adapters_lora(ctx_, nullptr, 0, nullptr);
        else llama_set_adapters_lora(ctx_, lora_adapters_.data(), lora_adapters_.size(), lora_scales_.data());
    }

    // ── KV reuse state (d12t) ─────────────────────────────────────────────
    struct KvSnapshot {
        std::vector<llama_token> tokens;  // what the saved KV holds
        std::vector<uint8_t> data;        // llama_state_seq_get_data blob
        size_t prefilled = 0;             // leading tokens read as prompt (h87e 6)
        bool pinned = false;              // loaded baseline: never evicted
        uint64_t last_used = 0;
    };
    // Snapshot only prompt reads at least this long. 256 assumed a short
    // read was cheap (~0.4 s on the E4B); on the 12B on CPU 238 tokens take
    // ~2 s, and GAIA's per-turn intent prompt (238) was never kept (ojwf,
    // 2026-11-16). Settable: set_snapshot_min_tokens / GAIA_CPP_SNAPSHOT_MIN_TOKENS.
    size_t min_snapshot_tokens_ = 128;
    // A snapshot replaces the live cache only if it saves this many more
    // tokens of reading than the live cache does (restoring costs a copy).
    static constexpr size_t kMinRestoreGain = 64;

    bool prefix_reuse_ = true;
    size_t reuse_align_ = 0;   // r9rd: see the constructor
    size_t kv_prefilled_ = 0;  // r9rd: leading kv_tokens_ read as prompt
    // h87e (5): the sequence the last request used: 0 for one that ran alone,
    // slot i's i+1 for one the scheduler ran. save_state saves that one.
    int last_seq_ = 0;
    int snapshot_slots_ = 2;
    std::vector<llama_token> kv_tokens_;  // tokens currently in seq 0's KV
    std::vector<KvSnapshot> snapshots_;
    uint64_t use_clock_ = 0;
    long long stat_requests_ = 0, stat_reused_ = 0, stat_evaluated_ = 0, stat_restores_ = 0;

    static size_t _common_prefix(const std::vector<llama_token>& a, const std::vector<llama_token>& b) {
        size_t n = std::min(a.size(), b.size()), i = 0;
        while (i < n && a[i] == b[i]) ++i;
        return i;
    }

    void _invalidate_kv() {
        llama_memory_clear(llama_get_memory(ctx_), true);
        kv_tokens_.clear();
        snapshots_.clear();
        for (auto& sl : slots_) if (!sl.busy) sl.kv.clear();
    }

    // An aborted request drops only what it added: the first `n` tokens of
    // seq 0 were valid before it (h87e). _invalidate_kv also emptied every
    // snapshot, the pinned carried state among them; a gear shift aborts
    // whatever is running and then saves, so it saved nothing (0 tokens).
    void _keep_prefix(size_t n) {
        n = std::min(n, kv_tokens_.size());
        // Always trim: an aborted verify batch can sit past kv_tokens_.
        if (!llama_memory_seq_rm(llama_get_memory(ctx_), 0, static_cast<llama_pos>(n), -1)) {
            _invalidate_kv();
            return;
        }
        kv_tokens_.resize(n);
        kv_prefilled_ = std::min(kv_prefilled_, n);
    }

    // Copy the live KV into a snapshot (replacing one for the same tokens).
    void _take_snapshot(bool pinned, size_t prefilled = SIZE_MAX) {
        if (kv_tokens_.empty() || (!pinned && snapshot_slots_ <= 0)) return;
        size_t size = llama_state_seq_get_size(ctx_, 0);
        if (size == 0) return;
        KvSnapshot sn;
        sn.tokens = kv_tokens_;
        sn.prefilled = std::min(prefilled == SIZE_MAX ? kv_prefilled_ : prefilled, kv_tokens_.size());
        sn.data.resize(size);
        if (llama_state_seq_get_data(ctx_, sn.data.data(), size, 0) == 0) return;
        sn.pinned = pinned;
        sn.last_used = ++use_clock_;
        snapshots_.erase(std::remove_if(snapshots_.begin(), snapshots_.end(),
            [&](const KvSnapshot& o) { return o.tokens == sn.tokens; }), snapshots_.end());
        snapshots_.push_back(std::move(sn));
        _evict_snapshots();
    }

    // Keep at most snapshot_slots_ unpinned snapshots, least recently used out.
    void _evict_snapshots() {
        for (;;) {
            int unpinned = 0;
            for (const auto& s : snapshots_) unpinned += !s.pinned;
            if (unpinned <= snapshot_slots_) return;
            auto victim = snapshots_.end();
            for (auto it = snapshots_.begin(); it != snapshots_.end(); ++it)
                if (!it->pinned && (victim == snapshots_.end() || it->last_used < victim->last_used))
                    victim = it;
            snapshots_.erase(victim);
        }
    }

    // Prepare seq 0's KV for `prompt`: keep (or restore) the longest usable
    // prefix and drop the rest. Returns how many prompt tokens are already
    // in the KV; the caller evaluates the remainder. At least `n_tail` final
    // prompt tokens are always left to evaluate.
    size_t _prepare_kv(const std::vector<llama_token>& prompt, bool& restored, size_t n_tail = 1) {
        restored = false;
        llama_memory_t mem = llama_get_memory(ctx_);
        size_t reuse = _common_prefix(kv_tokens_, prompt);

        // A snapshot that shares clearly more of this prompt beats the live cache.
        KvSnapshot* best = nullptr;
        size_t best_n = reuse;
        for (auto& sn : snapshots_) {
            size_t n = _common_prefix(sn.tokens, prompt);
            if (n > best_n + kMinRestoreGain) { best = &sn; best_n = n; }
        }
        if (best) {
            llama_memory_clear(mem, true);
            if (llama_state_seq_set_data(ctx_, best->data.data(), best->data.size(), 0) > 0) {
                kv_tokens_ = best->tokens;
                best->last_used = ++use_clock_;
                reuse = std::min(best_n, best->prefilled);   // h87e 6: prompt reads only
                restored = true;
            } else {
                kv_tokens_.clear();  // failed restore left nothing usable
                reuse = 0;
            }
        }

        // Only what was read as prompt (r9rd): the live cache's generated
        // tokens were computed one at a time and differ from a fresh read.
        // A snapshot is taken right after a prompt read.
        if (!restored) reuse = std::min({reuse, kv_prefilled_, kv_tokens_.size()});
        // The last prompt token is always evaluated: its logits pick the
        // first reply token, and logits aren't part of the cache. (MTP keeps
        // one more: its drafter needs the target's hidden state for the token
        // before the last, which isn't cached either.)
        if (reuse + n_tail > prompt.size()) reuse = prompt.size() - n_tail;
        // ...and from a whole step, so the rest is read as a fresh read is.
        if (reuse_align_) reuse -= reuse % reuse_align_;
        if (reuse < kv_tokens_.size() && !llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(reuse), -1)) {
            llama_memory_clear(mem, true);  // partial removal unsupported: start over
            reuse = 0;
        }
        kv_tokens_.resize(reuse);
        kv_prefilled_ = reuse;
        last_seq_ = 0;
        return reuse;
    }

    // ── Tokenize ──────────────────────────────────────────────────────────────
    std::vector<llama_token> _tokenize(const std::string& text, bool add_bos) {
        // First call with n_max=0 to get length
        int n = llama_tokenize(vocab_, text.c_str(), static_cast<int32_t>(text.size()),
                               nullptr, 0, add_bos, true);
        if (n < 0) n = -n;  // negative means buffer too small — take abs
        std::vector<llama_token> tokens(static_cast<size_t>(n));
        llama_tokenize(vocab_, text.c_str(), static_cast<int32_t>(text.size()),
                       tokens.data(), n, add_bos, true);
        return tokens;
    }

    // ── Token to text ─────────────────────────────────────────────────────────
    std::string _token_to_piece(llama_token tok) {
        char buf[256];
        int n = llama_token_to_piece(vocab_, tok, buf, sizeof(buf), 0, true);
        if (n <= 0) return "";
        return std::string(buf, static_cast<size_t>(n));
    }

    // ── Build sampler ─────────────────────────────────────────────────────────
    // repeat_penalty_ != 1 (frlp): penalize every token already in the
    // context, prompt included, as HF's RepetitionPenaltyLogitsProcessor does
    // over input_ids (the GAIA engine's torch path defaults to 1.1). It runs
    // first, like HF's logits processors before its warpers.
    llama_sampler* _build_sampler(float temperature, float top_p, int top_k,
                                  const std::vector<llama_token>& history = {},
                                  float penalty = -1.0f) {  // < 0: repeat_penalty_ (995m.1: per request)
        if (penalty < 0.0f) penalty = repeat_penalty_;
        llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
        llama_sampler* chain = llama_sampler_chain_init(sparams);
        const bool penalize = penalty > 0.0f && penalty != 1.0f;
        if (penalize) {
            llama_sampler_chain_add(chain, llama_sampler_init_penalties(
                llama_vocab_n_tokens(vocab_), static_cast<int32_t>(llama_n_ctx(ctx_)),
                penalty, 0.0f, 0.0f));
        }

        if (top_k > 0) {
            llama_sampler_chain_add(chain, llama_sampler_init_top_k(top_k));
        }
        if (top_p < 1.0f) {
            llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p, 1));
        }
        if (temperature <= 0.0f) {
            llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        } else {
            llama_sampler_chain_add(chain, llama_sampler_init_temp(temperature));
            llama_sampler_chain_add(chain, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
        }
        if (penalize) for (llama_token t : history) llama_sampler_accept(chain, t);
        return chain;
    }

    // ── Core generation loop ──────────────────────────────────────────────────
    GenerateResult _generate_impl(
        const std::string& prompt,
        std::function<void(const std::string&)> token_cb,
        int max_tokens,
        float temperature,
        float top_p,
        int top_k,
        bool capture_hidden
    ) {
        GenerateResult result;

        // Tokenize prompt
        std::vector<llama_token> prompt_tokens = _tokenize(prompt, true);
        result.prompt_tokens = static_cast<int>(prompt_tokens.size());

        if (prompt_tokens.empty()) {
            return result;
        }

        // ojwf: speculative path. Not for full-prompt residual capture (SAE
        // atlas), which needs every prompt token's states from a fresh read.
        // A prompt-only read (max_tokens 0) never reaches MTP's verify step, so
        // it would capture the token before the last (o5g5): read it plainly.
        if (spec_ && prompt_tokens.size() >= 2 && max_tokens > 0
                && !(capture_hidden && capture_state_.all_tokens.load(std::memory_order_acquire))) {
            return _generate_mtp(prompt_tokens, token_cb, max_tokens, temperature, top_p, top_k, capture_hidden);
        }

        // ── Prompt eval ────────────────────────────────────────────────────
        // d12t: start from the cached prefix. Capturing every prompt token's
        // residuals (SAE atlas) needs them all evaluated, so it reads fresh.
        size_t reuse = 0;
        bool restored = false;
        bool full_capture = capture_hidden && capture_state_.all_tokens.load(std::memory_order_acquire);
        if (prefix_reuse_ && !full_capture) {
            reuse = _prepare_kv(prompt_tokens, restored);
        } else {
            llama_memory_clear(llama_get_memory(ctx_), true);
            kv_tokens_.clear();
        }

        if (capture_hidden) {
            capture_state_.reset_captures();
            capture_state_.active.store(true, std::memory_order_release);
        }

        llama_batch batch = llama_batch_get_one(
            prompt_tokens.data() + reuse,
            static_cast<int32_t>(prompt_tokens.size() - reuse)
        );
        int ret = llama_decode(ctx_, batch);

        if (capture_hidden) {
            capture_state_.active.store(false, std::memory_order_release);
        }

        if (ret != 0) {
            if (_aborting()) {
                _keep_prefix(reuse);   // what was cached before this read
                throw std::runtime_error("generation aborted");
            }
            _invalidate_kv();
            throw std::runtime_error("llama_decode failed on prompt (ret=" + std::to_string(ret) + ")");
        }
        kv_tokens_ = prompt_tokens;
        kv_prefilled_ = prompt_tokens.size();
        result.reused_tokens = static_cast<int>(reuse);
        result.evaluated_tokens = static_cast<int>(prompt_tokens.size() - reuse);
        result.snapshot_restored = restored;
        ++stat_requests_;
        stat_reused_ += static_cast<long long>(reuse);
        stat_evaluated_ += result.evaluated_tokens;
        stat_restores_ += restored;
        // Keep a baseline of an expensive read so a later prompt sharing it
        // doesn't pay for it again after another caller has moved the cache.
        if (prefix_reuse_ && !full_capture
                && static_cast<size_t>(result.evaluated_tokens) >= min_snapshot_tokens_) {
            _take_snapshot(/*pinned=*/false);
        }

        // ── Autoregressive generation loop ────────────────────────────────
        llama_sampler* sampler = _build_sampler(temperature, top_p, top_k, prompt_tokens);
        std::string full_text;
        int n_generated = 0;

        for (int step = 0; step < max_tokens; ++step) {
            if (_aborting()) {
                // A reply cut short isn't the KV a follow-up should reuse;
                // the prompt read under it is.
                result.aborted = true;
                _keep_prefix(kv_prefilled_);
                break;
            }
            llama_token tok = llama_sampler_sample(sampler, ctx_, -1);

            if (_ends_turn(tok)) {
                break;
            }

            std::string piece = _token_to_piece(tok);
            full_text += piece;
            ++n_generated;

            // Fire streaming callback if provided
            if (token_cb && !piece.empty()) {
                token_cb(piece);
            }

            // Capture hidden states for the current decode step
            // We capture every token's states (last-token position in cb_eval)
            // and overwrite — caller gets the LAST generated token's states.
            if (capture_hidden) {
                capture_state_.reset_captures();
                capture_state_.active.store(true, std::memory_order_release);
            }

            llama_batch next_batch = llama_batch_get_one(&tok, 1);
            ret = llama_decode(ctx_, next_batch);

            if (capture_hidden) {
                capture_state_.active.store(false, std::memory_order_release);
            }

            if (ret != 0) {
                // Context full, error or abort: stop gracefully, and don't
                // trust the cache for the next request.
                result.aborted = _aborting();
                if (result.aborted) _keep_prefix(kv_prefilled_); else _invalidate_kv();
                break;
            }
            kv_tokens_.push_back(tok);  // now in the KV: a follow-up can reuse it
        }

        llama_sampler_free(sampler);

        // ── Extract captured hidden states → raw vectors ─────────────────
        // Stored as C++ vectors here; converted to numpy in pybind11 wrappers
        // AFTER the GIL is re-acquired (py::array_t requires the GIL).
        if (capture_hidden) {
            std::lock_guard<std::mutex> lk(capture_state_.mtx);
            for (auto& [layer_idx, cap] : capture_state_.captures) {
                if (cap.data.empty()) continue;
                result.hidden_states[layer_idx] = std::move(cap.data);
            }
        }

        // d12t: the KV is kept (prompt + reply) for the next request's prefix.
        if (!prefix_reuse_ || full_capture) {
            llama_memory_clear(llama_get_memory(ctx_), true);
            kv_tokens_.clear();
        }

        result.text = std::move(full_text);
        result.completion_tokens = n_generated;
        return result;
    }

    // ── MTP generation loop (ojwf) ────────────────────────────────────────
    // Follows llama.cpp's examples/speculative-simple, minus checkpoints
    // (enable_mtp requires partial KV removal). The prompt is read up to its
    // last token; each step then evaluates [last token, draft...] in one
    // batch, keeps the target's sampled tokens while they match the draft,
    // and trims the rejected tail from the KV.
    GenerateResult _generate_mtp(
        const std::vector<llama_token>& prompt_tokens,
        std::function<void(const std::string&)> token_cb,
        int max_tokens,
        float temperature,
        float top_p,
        int top_k,
        bool capture_hidden
    ) {
        GenerateResult result;
        result.prompt_tokens = static_cast<int>(prompt_tokens.size());
        llama_memory_t mem = llama_get_memory(ctx_);
        const llama_seq_id seq = 0;

        // ── Prompt eval: everything but the last token ─────────────────────
        size_t reuse = 0;
        bool restored = false;
        if (prefix_reuse_) {
            reuse = _prepare_kv(prompt_tokens, restored, /*n_tail=*/2);
        } else {
            llama_memory_clear(mem, true);
            kv_tokens_.clear();
        }
        const size_t n_head = prompt_tokens.size() - 1;  // tokens put in the KV now

        if (capture_hidden) {
            capture_state_.reset_captures();
            capture_state_.active.store(true, std::memory_order_release);
        }
        common_batch batch_prompt(ctx_);
        for (size_t i = reuse; i < n_head; ++i)
            batch_prompt.add(prompt_tokens[i], static_cast<llama_pos>(i), seq, false);
        int ret = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_prompt.get());
        if (capture_hidden) capture_state_.active.store(false, std::memory_order_release);
        if (ret != 0) {
            if (_aborting()) {
                _keep_prefix(reuse);
                throw std::runtime_error("generation aborted");
            }
            _invalidate_kv();
            throw std::runtime_error("llama_process failed on prompt (ret=" + std::to_string(ret) + ")");
        }
        if (!common_speculative_process(spec_, batch_prompt)) {
            _invalidate_kv();
            throw std::runtime_error("MTP: speculative driver rejected the prompt batch");
        }
        // Hidden states fallback: the state at the end of the prompt read.
        if (capture_hidden) result.hidden_states = _copy_captures();

        llama_tokens prompt_tgt(prompt_tokens.begin(), prompt_tokens.begin() + n_head);
        kv_tokens_ = prompt_tgt;
        kv_prefilled_ = prompt_tgt.size();
        result.reused_tokens = static_cast<int>(reuse);
        result.evaluated_tokens = static_cast<int>(n_head - reuse) + 1;  // + the last token, read in step 1
        result.snapshot_restored = restored;
        ++stat_requests_;
        stat_reused_ += static_cast<long long>(reuse);
        stat_evaluated_ += result.evaluated_tokens;
        stat_restores_ += restored;
        if (prefix_reuse_ && static_cast<size_t>(result.evaluated_tokens) >= min_snapshot_tokens_) {
            _take_snapshot(/*pinned=*/false);
        }

        common_speculative_begin(spec_, seq, prompt_tgt);

        // ── Draft / verify loop ────────────────────────────────────────────
        llama_sampler* sampler = _build_sampler(temperature, top_p, top_k, prompt_tokens);
        llama_token id_last = prompt_tokens.back();
        int n_past = static_cast<int>(n_head);
        const int n_ctx = static_cast<int>(llama_n_ctx(ctx_));
        common_batch batch_tgt(ctx_);
        llama_tokens draft;
        std::string full_text;
        int n_generated = 0;
        bool done = false;

        while (!done && n_generated < max_tokens) {
            if (_aborting()) { result.aborted = true; _keep_prefix(kv_prefilled_); break; }
            int n_draft_max = std::min(n_ctx - n_past - 2, max_tokens - n_generated - 1);
            draft.clear();
            if (n_draft_max > 0) {
                common_speculative_get_draft_params(spec_, seq) = {
                    /* .drafting = */ true,
                    /* .n_max    = */ n_draft_max,
                    /* .pos0     = */ n_past,
                    /* .id_last  = */ id_last,
                    /* .prompt   = */ &prompt_tgt,
                    /* .result   = */ &draft,
                };
                common_speculative_draft(spec_);
            }

            batch_tgt.clear();
            batch_tgt.add(id_last, n_past, seq, true);
            for (size_t i = 0; i < draft.size(); ++i)
                batch_tgt.add(draft[i], n_past + 1 + static_cast<int>(i), seq, true);

            // Every row of the verify batch, so the state kept is the last
            // token actually accepted (o5g5: keeping the batch's last row only
            // when all drafts were accepted left the stream a few tokens behind).
            if (capture_hidden) {
                capture_state_.reset_captures();
                capture_state_.all_tokens.store(true, std::memory_order_release);
                capture_state_.active.store(true, std::memory_order_release);
            }
            ret = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get());
            if (capture_hidden) {
                capture_state_.active.store(false, std::memory_order_release);
                capture_state_.all_tokens.store(false, std::memory_order_release);
            }
            if (ret != 0 || !common_speculative_process(spec_, batch_tgt)) {
                result.aborted = _aborting();
                // context full or error: don't trust the cache; an abort keeps the prompt read
                if (result.aborted) _keep_prefix(kv_prefilled_); else _invalidate_kv();
                break;
            }
            ++n_past;  // id_last is now in the KV

            // The target samples each position itself; a draft token counts
            // only if the target picked the same one.
            std::vector<llama_token> ids;
            for (size_t i = 0; i <= draft.size(); ++i) {
                llama_token tok = llama_sampler_sample(sampler, ctx_, static_cast<int32_t>(i));
                ids.push_back(tok);
                if (i < draft.size() && tok != draft[i]) break;
            }
            const size_t n_acc = ids.size() - 1;
            common_speculative_accept(spec_, seq, static_cast<uint16_t>(n_acc));
            result.draft_tokens += static_cast<int>(draft.size());
            result.draft_accepted += static_cast<int>(n_acc);
            // Row n_acc is the last real token decoded: id_last plus the
            // accepted drafts (rows past it were rejected drafts).
            if (capture_hidden) result.hidden_states = _copy_capture_row(n_acc);

            prompt_tgt.push_back(id_last);  // in the KV
            for (size_t i = 0; i < ids.size(); ++i) {
                id_last = ids[i];
                if (_ends_turn(id_last)) { done = true; break; }
                std::string piece = _token_to_piece(id_last);
                full_text += piece;
                ++n_generated;
                if (token_cb && !piece.empty()) token_cb(piece);
                if (n_generated >= max_tokens) { done = true; break; }
                if (i + 1 < ids.size()) prompt_tgt.push_back(id_last);  // accepted draft: in the KV
            }
            // Drop rejected draft tokens (and anything past the stop point).
            n_past = static_cast<int>(prompt_tgt.size());
            llama_memory_seq_rm(mem, seq, n_past, -1);
            kv_tokens_ = prompt_tgt;
        }

        llama_sampler_free(sampler);
        stat_drafted_ += result.draft_tokens;
        stat_accepted_ += result.draft_accepted;

        if (!prefix_reuse_) {
            llama_memory_clear(mem, true);
            kv_tokens_.clear();
        }
        result.text = std::move(full_text);
        result.completion_tokens = n_generated;
        return result;
    }
};

// ── pybind11 module ───────────────────────────────────────────────────────────

// Convert raw C++ hidden states to Python dict of numpy arrays.
// MUST be called with the GIL held (which pybind11 guarantees in def lambdas).
static py::dict _hidden_states_to_numpy(
    const std::unordered_map<int, std::vector<float>>& hidden_states
) {
    py::dict result;
    for (const auto& [layer_idx, vec] : hidden_states) {
        if (vec.empty()) continue;
        auto arr = py::array_t<float>(static_cast<ssize_t>(vec.size()));
        auto buf = arr.request();
        std::memcpy(buf.ptr, vec.data(), vec.size() * sizeof(float));
        result[py::int_(layer_idx)] = std::move(arr);
    }
    return result;
}

PYBIND11_MODULE(gaia_cpp, m) {
    m.doc() = "gaia_cpp — in-process llama.cpp backend for GAIA Engine";

    py::class_<GenerateResult>(m, "GenerateResult")
        .def_readonly("text",              &GenerateResult::text)
        .def_readonly("prompt_tokens",     &GenerateResult::prompt_tokens)
        .def_readonly("completion_tokens", &GenerateResult::completion_tokens)
        .def_readonly("reused_tokens",     &GenerateResult::reused_tokens)
        .def_readonly("evaluated_tokens",  &GenerateResult::evaluated_tokens)
        .def_readonly("snapshot_restored", &GenerateResult::snapshot_restored)
        .def_readonly("draft_tokens",      &GenerateResult::draft_tokens)
        .def_readonly("draft_accepted",    &GenerateResult::draft_accepted)
        .def_readonly("aborted",           &GenerateResult::aborted)
        .def_property_readonly("hidden_states", [](const GenerateResult& r) {
            // Convert raw float vectors → numpy arrays (GIL is held here)
            return _hidden_states_to_numpy(r.hidden_states);
        });

    py::class_<LlamaCppBackend>(m, "LlamaCppBackend")
        .def(py::init<const std::string&, int, std::vector<int>, int, int, int, const std::string&, int>(),
            py::arg("model_path"),
            py::arg("n_gpu_layers")   = 0,
            py::arg("capture_layers") = std::vector<int>{},
            py::arg("n_ctx")          = 4096,
            py::arg("n_threads")      = -1,
            py::arg("n_threads_batch") = -1,
            py::arg("kv_type")        = std::string("f16"),
            py::arg("n_slots")        = 1,   // 995m.1: requests decoded together
            // yj81.1: loading the model reads GBs from disk; holding the GIL
            // for it froze the whole engine process, /health included (5 s of
            // every wake went to a probe waiting on Prime's CPU load). The
            // constructor touches no Python objects.
            py::call_guard<py::gil_scoped_release>())
        .def("n_slots", [](const LlamaCppBackend& self) { return self.slots(); })

        .def("generate",
            [](LlamaCppBackend& self,
               const std::string& prompt,
               int max_tokens,
               float temperature,
               float top_p,
               int top_k,
               bool capture_hidden,
               float repeat_penalty) {
                // pybind11 holds the GIL when entering this lambda.
                // Release it during the C++ inference loop so other Python
                // threads can run. The GIL is re-acquired when the
                // py::gil_scoped_release destructor fires, before we
                // return the result to Python for conversion.
                GenerateResult result;
                {
                    py::gil_scoped_release release;
                    result = self.generate(prompt, max_tokens, temperature, top_p, top_k, capture_hidden,
                                           repeat_penalty);
                }
                return result;
            },
            py::arg("prompt"),
            py::arg("max_tokens")     = 512,
            py::arg("temperature")    = 0.7f,
            py::arg("top_p")          = 0.9f,
            py::arg("top_k")          = 0,
            py::arg("capture_hidden") = false,
            py::arg("repeat_penalty") = 1.0f)

        .def("generate_stream",
            [](LlamaCppBackend& self,
               const std::string& prompt,
               py::object token_callback,
               int max_tokens,
               float temperature,
               float top_p,
               int top_k,
               bool capture_hidden,
               float repeat_penalty) {
                // The token callback fires from C++ while the GIL is released.
                // It must re-acquire the GIL to call back into Python.
                // py::gil_scoped_acquire is the pybind11-native way to do this.
                auto cpp_callback = [&token_callback](const std::string& delta) {
                    py::gil_scoped_acquire acquire;
                    try {
                        token_callback(py::cast(delta));
                    } catch (...) {}
                };
                GenerateResult result;
                {
                    py::gil_scoped_release release;
                    result = self.generate_stream(
                        prompt, cpp_callback, max_tokens, temperature, top_p, top_k, capture_hidden,
                        repeat_penalty);
                }
                return result;
            },
            py::arg("prompt"),
            py::arg("token_callback"),
            py::arg("max_tokens")     = 512,
            py::arg("temperature")    = 0.7f,
            py::arg("top_p")          = 0.9f,
            py::arg("top_k")          = 0,
            py::arg("capture_hidden") = false,
            py::arg("repeat_penalty") = 1.0f)

        .def("load_lora",  &LlamaCppBackend::load_lora,
            py::arg("path"), py::arg("scale") = 1.0f, py::call_guard<py::gil_scoped_release>())
        .def("clear_lora", &LlamaCppBackend::clear_lora, py::call_guard<py::gil_scoped_release>())
        .def("active_adapter_count", &LlamaCppBackend::active_adapter_count)
        .def("load_lora_standby", &LlamaCppBackend::load_lora_standby, py::arg("path"),
             py::call_guard<py::gil_scoped_release>())
        .def("standby_lora_count", &LlamaCppBackend::standby_lora_count)
        // d12t: KV cache control
        .def("set_prefix_reuse",   &LlamaCppBackend::set_prefix_reuse, py::arg("enabled"))
        .def("set_snapshot_slots", &LlamaCppBackend::set_snapshot_slots, py::arg("n"))
        .def("set_snapshot_min_tokens", &LlamaCppBackend::set_snapshot_min_tokens, py::arg("n"))
        .def("clear_kv",           &LlamaCppBackend::clear_kv, py::call_guard<py::gil_scoped_release>())
        .def("save_state",         &LlamaCppBackend::save_state, py::arg("path"),
             py::call_guard<py::gil_scoped_release>())
        .def("load_state",         &LlamaCppBackend::load_state, py::arg("path"),
             py::call_guard<py::gil_scoped_release>())
        .def("kv_stats",           &LlamaCppBackend::kv_stats)
        // yj81.1: stop every generation in flight (never waits)
        .def("abort_generation",   &LlamaCppBackend::abort_generation)
        .def("abort_request",      &LlamaCppBackend::abort_request, py::arg("tag"))
        .def_static("bind_request", &LlamaCppBackend::bind_request, py::arg("tag"))
        .def("generating",         &LlamaCppBackend::generating)
        // ojwf: MTP speculative decoding
        .def("enable_mtp",         &LlamaCppBackend::enable_mtp,
             py::arg("draft_path"), py::arg("n_max") = 3,
             py::call_guard<py::gil_scoped_release>())
        .def("disable_mtp",        &LlamaCppBackend::disable_mtp,
             py::call_guard<py::gil_scoped_release>())
        .def("mtp_stats",          &LlamaCppBackend::mtp_stats)
        // frlp: images and audio via libmtmd
        .def("load_mmproj",        &LlamaCppBackend::load_mmproj,
             py::arg("path"), py::arg("image_tokens") = 0,
             py::call_guard<py::gil_scoped_release>())
        .def("media_marker",       &LlamaCppBackend::media_marker)
        .def("media_info",         &LlamaCppBackend::media_info)
        .def("generate_media",
            [](LlamaCppBackend& self,
               const std::string& prompt,
               std::vector<std::string> media,      // file bytes (bytes objects)
               py::object token_callback,           // None for non-streaming
               int max_tokens, float temperature, float top_p, int top_k,
               bool capture_hidden, float repeat_penalty, int lora_extra, float lora_extra_scale) {
                std::function<void(const std::string&)> cb;
                if (!token_callback.is_none()) {
                    cb = [&token_callback](const std::string& delta) {
                        py::gil_scoped_acquire acquire;
                        try { token_callback(py::cast(delta)); } catch (...) {}
                    };
                }
                GenerateResult result;
                {
                    py::gil_scoped_release release;
                    result = self.generate_media(prompt, media, cb, max_tokens, temperature, top_p,
                                                 top_k, capture_hidden, repeat_penalty,
                                                 lora_extra, lora_extra_scale);
                }
                return result;
            },
            py::arg("prompt"), py::arg("media"), py::arg("token_callback") = py::none(),
            py::arg("max_tokens") = 512, py::arg("temperature") = 0.7f, py::arg("top_p") = 0.9f,
            py::arg("top_k") = 0, py::arg("capture_hidden") = false,
            py::arg("repeat_penalty") = 1.0f,
            py::arg("lora_extra") = -1, py::arg("lora_extra_scale") = 1.0f)

        .def("read_hidden",
            [](LlamaCppBackend& self, const std::string& prompt, std::vector<int> layers) {
                std::unordered_map<int, std::vector<float>> hs;
                int n = 0;
                {
                    py::gil_scoped_release release;
                    hs = self.read_hidden(prompt, layers, &n);
                }
                py::dict out;
                out["layers"] = _hidden_states_to_numpy(hs);
                out["prompt_tokens"] = n;
                return out;
            },
            py::arg("prompt"), py::arg("layers"))

        .def("n_vocab",         &LlamaCppBackend::n_vocab)
        .def("n_embd",          &LlamaCppBackend::n_embd)
        .def("n_layer",         &LlamaCppBackend::n_layer)
        .def("has_gpu",         &LlamaCppBackend::has_gpu)
        .def("model_path",      &LlamaCppBackend::model_path)
        .def("kv_type",         &LlamaCppBackend::kv_type)
        .def("vram_mb",         &LlamaCppBackend::vram_mb)
        .def("architecture",    &LlamaCppBackend::architecture)
        .def("capture_layers",  &LlamaCppBackend::capture_layers)
        .def("set_capture_layers", &LlamaCppBackend::set_capture_layers, py::call_guard<py::gil_scoped_release>())
        .def("capture_all_tokens", &LlamaCppBackend::capture_all_tokens)
        .def("set_capture_all_tokens", &LlamaCppBackend::set_capture_all_tokens,
            py::arg("enabled"));
}
