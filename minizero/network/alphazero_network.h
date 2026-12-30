#pragma once

#include "configuration.h"
#include "gpu_lock.h"
#include "network.h"
#include "utils.h"
#include <ATen/Context.h>
#include <torch/cuda.h>
#if defined(USE_CUDA) || (__has_include(<ATen/cuda/CUDAGraph.h>) && __has_include(<cuda_runtime_api.h>))
#define MINIZERO_HAVE_CUDA_GRAPHS 1
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#else
#define MINIZERO_HAVE_CUDA_GRAPHS 0
#endif
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef MINIZERO_USE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace minizero::network {

struct AlphaZeroBatchBuffers {
    torch::Tensor policy;
    torch::Tensor policy_logits;
    torch::Tensor value;
    torch::Tensor pct_feat;
    torch::Tensor ms_feat;
    // Persistent 1D pinned host capacities for non-blocking CUDA D2H reuse
    torch::Tensor policy_cap;
    torch::Tensor policy_logits_cap;
    torch::Tensor value_cap;
    torch::Tensor pct_feat_cap;
    torch::Tensor ms_feat_cap;
    // Reusable CPU host buffers for zero-torch-overhead ONNX Runtime inference
    std::vector<float> cpu_policy;
    std::vector<float> cpu_policy_logits;
    std::vector<float> cpu_value;
    std::vector<float> cpu_pct_feat;
    std::vector<float> cpu_ms_feat;
};

class AlphaZeroNetworkOutput : public NetworkOutput {
public:
    float value_;
    FloatView policy_;
    FloatView policy_logits_;
    FloatView pct_feat_;
    FloatView ms_feat_;
    std::shared_ptr<AlphaZeroBatchBuffers> batch_buffers_;

    AlphaZeroNetworkOutput(int policy_size)
    {
        value_ = 0.0f;
        owned_policy_.resize(policy_size, 0.0f);
        owned_policy_logits_.resize(policy_size, 0.0f);
        policy_ = FloatView(owned_policy_);
        policy_logits_ = FloatView(owned_policy_logits_);
    }

    AlphaZeroNetworkOutput(float value,
                           FloatView policy,
                           FloatView policy_logits,
                           std::shared_ptr<AlphaZeroBatchBuffers> batch_buffers,
                           FloatView pct_feat = FloatView(),
                           FloatView ms_feat = FloatView())
        : value_(value),
          policy_(policy),
          policy_logits_(policy_logits),
          pct_feat_(pct_feat),
          ms_feat_(ms_feat),
          batch_buffers_(std::move(batch_buffers))
    {
    }

private:
    std::vector<float> owned_policy_;
    std::vector<float> owned_policy_logits_;
};

class AlphaZeroNetwork : public Network {
public:
    enum class SpPrecisionMode {
        kFP32,
        kTF32,
        kBF16Pure
    };

    static inline std::string toLowerCopy(const char* v)
    {
        if (!v) { return ""; }
        std::string s(v);
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return s;
    }

    static inline bool isTruthyEnv(const std::string& s)
    {
        return s == "1" || s == "true" || s == "on" || s == "yes";
    }

    static inline bool isFalsyEnv(const std::string& s)
    {
        return s == "0" || s == "false" || s == "off" || s == "no";
    }

    static inline int bucketBatchSize(int batch_size)
    {
        static constexpr int kBuckets[] = {1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512};
        for (int b : kBuckets) {
            if (batch_size <= b) { return b; }
        }
        return ((batch_size + 63) / 64) * 64;
    }

    static inline SpPrecisionMode resolvePrecisionMode(int gpu_id, bool entity_slice_enabled, int& out_sm_major, int& out_sm_minor)
    {
        out_sm_major = 0;
        out_sm_minor = 0;
        if (gpu_id < 0) {
            return SpPrecisionMode::kFP32;
        }
#if MINIZERO_HAVE_CUDA_GRAPHS
        cudaDeviceProp prop{};
        const cudaError_t err = cudaGetDeviceProperties(&prop, gpu_id);
        const bool sm80_plus = (err == cudaSuccess && prop.major >= 8);
        if (err == cudaSuccess) {
            out_sm_major = prop.major;
            out_sm_minor = prop.minor;
        } else {
            (void)cudaGetLastError();
        }
#else
        const bool sm80_plus = false;
#endif
        const bool can_log_warn = shouldLogBackend() || !config::program_quiet;
        const std::string prec_env = toLowerCopy(std::getenv("MINIZERO_SP_PRECISION"));
        if (!prec_env.empty()) {
            if (prec_env == "fp32" || prec_env == "float32") {
                return SpPrecisionMode::kFP32;
            }
            if (prec_env == "tf32") {
                if (sm80_plus) {
                    return SpPrecisionMode::kTF32;
                }
                if (can_log_warn) {
                    std::cerr << "[AlphaZeroNetwork] Warning: MINIZERO_SP_PRECISION=tf32 requested on sm_"
                              << out_sm_major << out_sm_minor << " (< sm_80); falling back safely to FP32." << std::endl;
                }
                return SpPrecisionMode::kFP32;
            }
            if (prec_env == "bf16" || prec_env == "bf16_pure" || prec_env == "bfloat16") {
                if (sm80_plus && entity_slice_enabled) {
                    return SpPrecisionMode::kBF16Pure;
                }
                if (can_log_warn) {
                    std::cerr << "[AlphaZeroNetwork] Warning: MINIZERO_SP_PRECISION=" << prec_env
                              << " requested on sm_" << out_sm_major << out_sm_minor
                              << " (entity_slice=" << (entity_slice_enabled ? "on" : "off")
                              << "); falling back safely to FP32." << std::endl;
                }
                return SpPrecisionMode::kFP32;
            }
            if (can_log_warn) {
                std::cerr << "[AlphaZeroNetwork] Warning: unrecognized MINIZERO_SP_PRECISION='" << prec_env
                          << "' (expected fp32|tf32|bf16); falling back safely to FP32." << std::endl;
            }
            return SpPrecisionMode::kFP32;
        }
        if (isTruthyEnv(toLowerCopy(std::getenv("MINIZERO_SP_FP32")))) {
            return SpPrecisionMode::kFP32;
        }
        if (isTruthyEnv(toLowerCopy(std::getenv("MINIZERO_SP_TF32")))) {
            if (sm80_plus) {
                return SpPrecisionMode::kTF32;
            }
            if (can_log_warn) {
                std::cerr << "[AlphaZeroNetwork] Warning: MINIZERO_SP_TF32=1 requested on sm_"
                          << out_sm_major << out_sm_minor << " (< sm_80); falling back safely to FP32." << std::endl;
            }
            return SpPrecisionMode::kFP32;
        }
        const std::string bf16_env = toLowerCopy(std::getenv("MINIZERO_SP_BF16"));
        if (!bf16_env.empty()) {
            if (isFalsyEnv(bf16_env)) {
                return SpPrecisionMode::kFP32;
            }
            if (isTruthyEnv(bf16_env)) {
                return (sm80_plus && entity_slice_enabled) ? SpPrecisionMode::kBF16Pure : SpPrecisionMode::kFP32;
            }
        }
        // Default on CUDA sm_80+ (Ampere/Ada/Blackwell) for sliced Entity Transformer: bf16_pure;
        // T4 (< sm_80), nn_entity_slice_mode=none, and non-entity CNN models fall back safely to FP32 (never fp16_pure).
        return (sm80_plus && entity_slice_enabled) ? SpPrecisionMode::kBF16Pure : SpPrecisionMode::kFP32;
    }

    static inline bool isCudaGraphsDisabledByEnv()
    {
        return isTruthyEnv(toLowerCopy(std::getenv("MINIZERO_DISABLE_CUDA_GRAPHS")));
    }

    static inline int resolveCgMinBatch()
    {
        if (const char* v = std::getenv("MINIZERO_CG_MIN_BATCH")) {
            try {
                return std::max(1, std::stoi(v));
            } catch (...) {
            }
        }
        return 1;
    }

    static inline int resolveCgMaxBatch()
    {
        if (const char* v = std::getenv("MINIZERO_CG_MAX_BATCH")) {
            try {
                return std::max(1, std::stoi(v));
            } catch (...) {
            }
        }
        return 512;
    }

    static inline int resolveCgMaxGraphs()
    {
        if (const char* v = std::getenv("MINIZERO_CG_MAX_GRAPHS")) {
            try {
                return std::max(0, std::stoi(v));
            } catch (...) {
            }
        }
        return 32;
    }

    static inline bool shouldLogBackend()
    {
        return isTruthyEnv(toLowerCopy(std::getenv("MINIZERO_SP_LOG_BACKEND")));
    }

    static inline int bucketEntityP(int p_act, int p_max)
    {
        if (p_act <= 6) { return std::min(6, p_max); }
        if (p_act <= 8) { return std::min(8, p_max); }
        if (p_act <= 16) { return std::min(16, p_max); }
        if (p_act <= 20) { return std::min(20, p_max); }
        if (p_act <= 26) { return std::min(26, p_max); }
        if (p_act <= 32) { return std::min(32, p_max); }
        if (p_act <= 48) { return std::min(48, p_max); }
        return p_max;
    }

    static inline int bucketEntityF(int f_act, int f_side)
    {
        if (f_act <= 0) { return 0; }
        if (f_act <= 8) { return std::min(8, f_side); }
        if (f_act <= 16) { return std::min(16, f_side); }
        if (f_act <= 32) { return std::min(32, f_side); }
        return f_side;
    }

    static bool pinnedTransferEnabled()
    {
        static const bool enabled = []() -> bool {
            if (const char* v = std::getenv("MINIZERO_PINNED_TRANSFER")) {
                std::string s(v);
                std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (s == "0" || s == "false" || s == "off" || s == "no") {
                    return false;
                }
                if (s == "1" || s == "true" || s == "on" || s == "yes") {
                    return true;
                }
            }
            return true;
        }();
        return enabled;
    }

    AlphaZeroNetwork()
    {
        feature_size_ = 0;
        input_capacity_ = 0;
        input_data_ptr_ = nullptr;
        num_send_pcts_ = 1;
        pair_action_size_ = 0;
        pct_feat_channels_ = 0;
        pct_hidden_dim_ = 0;
        pct_is_entity_ = false;
        is_multiselect_ = false;
        ms_d_model_ = 0;
        ms_hidden_dim_ = 0;
        ms_h_pad_ = 0;
        ms_pct_pad_ = 0;
        ms_mix_components_ = 1;
        ms_sel_fleet_bias_ = 0.0f;
        has_forward_with_counts_ = false;
        entity_max_planets_ = 0;
        entity_max_fleets_per_side_ = 0;
        ort_enabled_ = false;
        ort_has_redirect_ = false;
        ort_f_in_ch_ = 20;
        precision_mode_ = SpPrecisionMode::kFP32;
        sm_major_ = 0;
        sm_minor_ = 0;
        cuda_graphs_enabled_ = false;
        cg_min_batch_ = 1;
        cg_max_batch_ = 512;
        cg_max_graphs_ = 32;
        cg_capture_failed_ = false;
#if MINIZERO_HAVE_CUDA_GRAPHS
        cg_has_pool_ = false;
        cg_pool_ = {0, 0};
#endif
        clear();
    }

    ~AlphaZeroNetwork() override
    {
        clearCudaGraphs();
    }

    void clearCudaGraphs()
    {
#if MINIZERO_HAVE_CUDA_GRAPHS
        const bool has_state = !cg_cache_.empty() || !cg_io_by_batch_.empty() || cg_has_pool_ || cg_stream_.has_value();
        if (!has_state) {
            return;
        }
        if (getDevice().is_cuda()) {
            try {
                ScopedGpuProcessLock gpu_lock(getDevice());
                c10::cuda::CUDAGuard dev_guard(getDevice().index());
                torch::cuda::synchronize(getDevice().index());
                for (auto& kv : cg_cache_) {
                    if (kv.second && kv.second->graph) {
                        kv.second->graph->reset();
                    }
                }
                cg_cache_.clear();
                cg_io_by_batch_.clear();
                cg_pool_ = {0, 0};
                cg_has_pool_ = false;
                cg_stream_.reset();
                // Return freed private-pool and per-stream warmup segments to the CUDA driver so
                // repeated load_model() hot-reloads don't leak reserved VRAM across fresh
                // graph_pool_handle() / getStreamFromPool() instances.
                c10::cuda::CUDACachingAllocator::emptyCache();
            } catch (...) {
                cg_cache_.clear();
                cg_io_by_batch_.clear();
                cg_pool_ = {0, 0};
                cg_has_pool_ = false;
                cg_stream_.reset();
                try {
                    ScopedGpuProcessLock gpu_lock(getDevice());
                    c10::cuda::CUDAGuard dev_guard(getDevice().index());
                    c10::cuda::CUDACachingAllocator::emptyCache();
                } catch (...) {
                }
            }
        } else {
            cg_cache_.clear();
            cg_io_by_batch_.clear();
            cg_pool_ = {0, 0};
            cg_has_pool_ = false;
            cg_stream_.reset();
        }
#endif
    }

    void loadModel(const std::string& nn_file_name, const int gpu_id) override
    {
        assert(batch_size_ == 0); // should avoid loading model when batch size is not 0
        // Reset CUDA graphs, ORT sessions, and output buffer pool BEFORE loading new .pt so a failed reload
        // can never leave stale graphs, ORT sessions, or wrong-sized cached buffers active.
        clearCudaGraphs();
        resetOrtState();
        output_buffer_pool_.clear();

        Network::loadModel(nn_file_name, gpu_id);
        feature_size_ = getNumInputChannels() * getInputChannelHeight() * getInputChannelWidth();
        const int wanted_cap = std::max(
            config::zero_num_parallel_games + 16,
            bucketBatchSize(std::max(1, config::zero_num_parallel_games)));
        input_capacity_ = std::max(64, std::min(kReserved_batch_size, wanted_cap));
        const bool use_pinned = getDevice().is_cuda() && pinnedTransferEnabled();
        if (use_pinned) {
            const std::vector<int64_t> target_sizes = {
                input_capacity_, getNumInputChannels(), getInputChannelHeight(), getInputChannelWidth()};
            if (!pinned_input_.defined() || !pinned_input_.is_pinned() ||
                pinned_input_.sizes() != c10::IntArrayRef(target_sizes)) {
                ScopedGpuProcessLock gpu_lock(getDevice());
#if MINIZERO_HAVE_CUDA_GRAPHS
                c10::cuda::CUDAGuard dev_guard(getDevice().index());
#endif
                pinned_input_ = torch::empty(
                    target_sizes,
                    torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU).pinned_memory(true));
            }
            input_buffer_.clear();
            input_buffer_.shrink_to_fit();
            input_data_ptr_ = pinned_input_.data_ptr<float>();
        } else {
            pinned_input_ = torch::Tensor();
            input_buffer_.resize(static_cast<size_t>(input_capacity_) * static_cast<size_t>(feature_size_));
            input_data_ptr_ = input_buffer_.data();
        }

        num_send_pcts_ = 1;
        pair_action_size_ = getActionSize();
        pct_feat_channels_ = 0;
        pct_hidden_dim_ = 0;
        pct_is_entity_ = false;
        pct_src_w_.clear();
        pct_dst_w_.clear();
        pct_glob_w_.clear();
        pct_glob_b_.clear();
        pct_rel_embed_.clear();
        pct_edge_w_.clear();
        pct_out_w_.clear();
        pct_out_b_.clear();
        is_multiselect_ = false;
        ms_d_model_ = 0;
        ms_hidden_dim_ = 0;
        ms_h_pad_ = 0;
        ms_pct_pad_ = 0;
        ms_mix_components_ = 1;
        ms_sel_own_w_.clear();
        ms_sel_tgt_w_.clear();
        ms_sel_tgt_b_.clear();
        ms_sel_prod_w_.clear();
        ms_sel_extra_w_.clear();
        ms_sel_out_w_.clear();
        ms_sel_out_b_.clear();
        ms_sel_fleet_bias_ = 0.0f;
        ms_sel_fleet_bias_vec_.clear();
        ms_mix_p_w_.clear();
        ms_mix_g_w_.clear();
        ms_mix_g_b_.clear();
        ms_mix_out_w_.clear();
        ms_mix_out_b_.clear();
        ms_pct_glob_w_.clear();
        ms_pct_tgt_w_.clear();
        ms_pct_tgt_b_.clear();
        ms_pct_sel_w_.clear();
        ms_pct_out_w_.clear();
        ms_pct_out_b_.clear();
        ms_sel_own_w_T_.clear();
        ms_sel_tgt_w_T_.clear();
        ms_sel_tgt_b_pad_.clear();
        ms_sel_prod_w_T_.clear();
        ms_sel_extra_w_T_.clear();
        ms_sel_out_w_T4_.clear();
        ms_mix_p_w_T_.clear();
        ms_mix_g_w_T_.clear();
        ms_mix_g_b_pad_.clear();
        ms_pct_glob_w_T_.clear();
        ms_pct_tgt_w_T_.clear();
        ms_pct_tgt_b_pad_.clear();
        ms_pct_sel_w_T_.clear();
        ms_pct_out_w_T_.clear();
        ms_pct_out_b_pad_.clear();
        has_forward_with_counts_ = false;
        entity_max_planets_ = 0;
        entity_max_fleets_per_side_ = 0;

        if (network_.find_method("forward_with_counts") && network_.find_method("get_entity_dims")) {
            std::vector<torch::jit::IValue> dummy_dims;
            auto dims = network_.get_method("get_entity_dims")(dummy_dims).toTuple()->elements();
            if (dims.size() >= 2) {
                entity_max_planets_ = static_cast<int>(dims[0].toInt());
                entity_max_fleets_per_side_ = static_cast<int>(dims[1].toInt());
                if (entity_max_planets_ > 0 && entity_max_fleets_per_side_ >= 0 &&
                    getInputChannelHeight() == entity_max_planets_ + 2 * entity_max_fleets_per_side_) {
                    has_forward_with_counts_ = true;
                }
            }
        }

        auto copy_vec = [](const torch::Tensor& t, std::vector<float>& dst) {
            torch::Tensor c = t.to(at::kCPU).to(torch::kFloat32).contiguous();
            dst.assign(c.data_ptr<float>(), c.data_ptr<float>() + c.numel());
        };

        if (network_.find_method("is_multiselect")) {
            std::vector<torch::jit::IValue> dummy_ms;
            is_multiselect_ = network_.get_method("is_multiselect")(dummy_ms).toBool();
        }

        if (network_.find_method("get_num_send_pcts")) {
            std::vector<torch::jit::IValue> dummy;
            num_send_pcts_ = std::max(1, static_cast<int>(network_.get_method("get_num_send_pcts")(dummy).toInt()));
            if (network_.find_method("get_pair_action_size")) {
                pair_action_size_ = static_cast<int>(network_.get_method("get_pair_action_size")(dummy).toInt());
            }
            if (is_multiselect_) {
                auto wdict = network_.get_method("get_multiselect_head_weights")(dummy).toGenericDict();
                torch::Tensor sel_own_w = wdict.at("sel_own_w").toTensor();
                ms_hidden_dim_ = static_cast<int>(sel_own_w.size(0));
                ms_d_model_ = static_cast<int>(sel_own_w.size(1));
                copy_vec(sel_own_w, ms_sel_own_w_);
                copy_vec(wdict.at("sel_tgt_w").toTensor(), ms_sel_tgt_w_);
                copy_vec(wdict.at("sel_tgt_b").toTensor(), ms_sel_tgt_b_);
                copy_vec(wdict.at("sel_prod_w").toTensor(), ms_sel_prod_w_);
                copy_vec(wdict.at("sel_extra_w").toTensor(), ms_sel_extra_w_);
                copy_vec(wdict.at("sel_out_w").toTensor(), ms_sel_out_w_);
                copy_vec(wdict.at("sel_out_b").toTensor(), ms_sel_out_b_);
                ms_mix_components_ = std::max(1, static_cast<int>(ms_sel_out_b_.size()));
                if (ms_d_model_ <= 0 || ms_d_model_ > 256 || ms_hidden_dim_ <= 0 || ms_hidden_dim_ > 256 || ms_mix_components_ < 1 || ms_mix_components_ > 16) {
                    throw std::runtime_error("Unsupported multiselect head dimensions: d=" + std::to_string(ms_d_model_) +
                                             " h=" + std::to_string(ms_hidden_dim_) + " M=" + std::to_string(ms_mix_components_));
                }
                ms_sel_fleet_bias_ = 0.0f;
                ms_sel_fleet_bias_vec_.assign(static_cast<size_t>(ms_mix_components_), 0.0f);
                if (wdict.contains("sel_fleet_bias")) {
                    torch::Tensor fb = wdict.at("sel_fleet_bias").toTensor().to(at::kCPU).to(torch::kFloat32).contiguous();
                    if (fb.numel() > 0) {
                        ms_sel_fleet_bias_ = fb.data_ptr<float>()[0];
                        for (int m = 0; m < ms_mix_components_; ++m) {
                            ms_sel_fleet_bias_vec_[static_cast<size_t>(m)] = fb.data_ptr<float>()[std::min<int64_t>(m, fb.numel() - 1)];
                        }
                    }
                }
                if (ms_mix_components_ > 1 && wdict.contains("mix_p_w")) {
                    copy_vec(wdict.at("mix_p_w").toTensor(), ms_mix_p_w_);
                    copy_vec(wdict.at("mix_g_w").toTensor(), ms_mix_g_w_);
                    copy_vec(wdict.at("mix_g_b").toTensor(), ms_mix_g_b_);
                    copy_vec(wdict.at("mix_out_w").toTensor(), ms_mix_out_w_);
                    copy_vec(wdict.at("mix_out_b").toTensor(), ms_mix_out_b_);
                }
                copy_vec(wdict.at("pct_glob_w").toTensor(), ms_pct_glob_w_);
                copy_vec(wdict.at("pct_tgt_w").toTensor(), ms_pct_tgt_w_);
                copy_vec(wdict.at("pct_tgt_b").toTensor(), ms_pct_tgt_b_);
                copy_vec(wdict.at("pct_sel_w").toTensor(), ms_pct_sel_w_);
                copy_vec(wdict.at("pct_out_w").toTensor(), ms_pct_out_w_);
                copy_vec(wdict.at("pct_out_b").toTensor(), ms_pct_out_b_);

                // Pre-transpose multiselect head matrices into [d][h_pad] once on model load for AVX2+FMA evaluation.
                auto transpose_pad = [](const std::vector<float>& src, int rows, int cols, int rows_pad, std::vector<float>& dst) {
                    dst.assign(static_cast<size_t>(cols) * static_cast<size_t>(rows_pad), 0.0f);
                    for (int r = 0; r < rows; ++r) {
                        const float* srow = src.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
                        for (int c = 0; c < cols; ++c) {
                            dst[static_cast<size_t>(c) * static_cast<size_t>(rows_pad) + static_cast<size_t>(r)] = srow[c];
                        }
                    }
                };
                auto pad_vec = [](const std::vector<float>& src, int padded, std::vector<float>& dst) {
                    dst.assign(static_cast<size_t>(padded), 0.0f);
                    const size_t n = std::min(src.size(), static_cast<size_t>(padded));
                    for (size_t i = 0; i < n; ++i) { dst[i] = src[i]; }
                };
                ms_h_pad_ = (ms_hidden_dim_ + 7) & ~7;
                ms_pct_pad_ = (num_send_pcts_ + 7) & ~7;
                transpose_pad(ms_sel_own_w_, ms_hidden_dim_, ms_d_model_, ms_h_pad_, ms_sel_own_w_T_);
                transpose_pad(ms_sel_tgt_w_, ms_hidden_dim_, ms_d_model_, ms_h_pad_, ms_sel_tgt_w_T_);
                transpose_pad(ms_sel_prod_w_, ms_hidden_dim_, ms_d_model_, ms_h_pad_, ms_sel_prod_w_T_);
                transpose_pad(ms_sel_extra_w_, ms_hidden_dim_, 4, ms_h_pad_, ms_sel_extra_w_T_);
                pad_vec(ms_sel_tgt_b_, ms_h_pad_, ms_sel_tgt_b_pad_);
                if (ms_mix_components_ <= 4) {
                    transpose_pad(ms_sel_out_w_, ms_mix_components_, ms_hidden_dim_, 4, ms_sel_out_w_T4_);
                }
                if (!ms_mix_p_w_.empty()) {
                    transpose_pad(ms_mix_p_w_, ms_hidden_dim_, ms_d_model_, ms_h_pad_, ms_mix_p_w_T_);
                    transpose_pad(ms_mix_g_w_, ms_hidden_dim_, ms_d_model_, ms_h_pad_, ms_mix_g_w_T_);
                    pad_vec(ms_mix_g_b_, ms_h_pad_, ms_mix_g_b_pad_);
                }
                transpose_pad(ms_pct_glob_w_, ms_hidden_dim_, ms_d_model_, ms_h_pad_, ms_pct_glob_w_T_);
                transpose_pad(ms_pct_tgt_w_, ms_hidden_dim_, ms_d_model_, ms_h_pad_, ms_pct_tgt_w_T_);
                transpose_pad(ms_pct_sel_w_, ms_hidden_dim_, ms_d_model_, ms_h_pad_, ms_pct_sel_w_T_);
                pad_vec(ms_pct_tgt_b_, ms_h_pad_, ms_pct_tgt_b_pad_);
                transpose_pad(ms_pct_out_w_, num_send_pcts_, ms_hidden_dim_, ms_pct_pad_, ms_pct_out_w_T_);
                pad_vec(ms_pct_out_b_, ms_pct_pad_, ms_pct_out_b_pad_);
            } else if (num_send_pcts_ > 1) {
                auto wdict = network_.get_method("get_pct_head_weights")(dummy).toGenericDict();
                torch::Tensor src_w = wdict.at("src_w").toTensor();
                pct_hidden_dim_ = static_cast<int>(src_w.size(0));
                pct_feat_channels_ = static_cast<int>(src_w.size(1));
                copy_vec(src_w, pct_src_w_);
                copy_vec(wdict.at("dst_w").toTensor(), pct_dst_w_);
                copy_vec(wdict.at("glob_w").toTensor(), pct_glob_w_);
                copy_vec(wdict.at("glob_b").toTensor(), pct_glob_b_);
                if (wdict.contains("edge_w")) {
                    pct_is_entity_ = true;
                    copy_vec(wdict.at("edge_w").toTensor(), pct_edge_w_);
                } else {
                    pct_is_entity_ = false;
                    copy_vec(wdict.at("rel_embed").toTensor(), pct_rel_embed_);
                }
                copy_vec(wdict.at("out_w").toTensor(), pct_out_w_);
                copy_vec(wdict.at("out_b").toTensor(), pct_out_b_);
            }
        }

        // Precision & CUDA Graph backend selection (after extracting FP32 CPU head weights above)
        sm_major_ = 0;
        sm_minor_ = 0;
        const bool entity_slice_enabled = has_forward_with_counts_ &&
                                          (config::nn_entity_slice_mode == "exact" || config::nn_entity_slice_mode == "bucket");
        precision_mode_ = resolvePrecisionMode(getDevice().is_cuda() ? gpu_id : -1, entity_slice_enabled, sm_major_, sm_minor_);
        cg_min_batch_ = resolveCgMinBatch();
        cg_max_batch_ = resolveCgMaxBatch();
        cg_max_graphs_ = resolveCgMaxGraphs();
#if MINIZERO_HAVE_CUDA_GRAPHS
        cuda_graphs_enabled_ = getDevice().is_cuda() && entity_slice_enabled &&
                               !isCudaGraphsDisabledByEnv() && (cg_max_graphs_ > 0);
#else
        cuda_graphs_enabled_ = false;
#endif
        cg_capture_failed_ = false;
        if (getDevice().is_cuda()) {
            ScopedGpuProcessLock gpu_lock(getDevice());
#if MINIZERO_HAVE_CUDA_GRAPHS
            c10::cuda::CUDAGuard dev_guard(getDevice().index());
#endif
            // Note: LibTorch cuBLAS/cuDNN TF32 flags are process-wide global context settings.
            const bool allow_tf32 = (precision_mode_ == SpPrecisionMode::kTF32);
            at::globalContext().setAllowTF32CuBLAS(allow_tf32);
            at::globalContext().setAllowTF32CuDNN(allow_tf32);
            if (precision_mode_ == SpPrecisionMode::kBF16Pure) {
                torch::Tensor saved_vbc;
                if (network_.hasattr("value_bin_centers")) {
                    auto iv = network_.attr("value_bin_centers");
                    if (iv.isTensor()) {
                        saved_vbc = iv.toTensor().to(torch::kFloat32).clone();
                    }
                }
                network_.to(torch::kBFloat16);
                if (saved_vbc.defined()) {
                    network_.setattr("value_bin_centers", saved_vbc);
                }
            }
            if (shouldLogBackend() || !config::program_quiet) {
                const char* prec_str = (precision_mode_ == SpPrecisionMode::kBF16Pure)
                                           ? "bf16_pure"
                                           : (precision_mode_ == SpPrecisionMode::kTF32 ? "tf32" : "fp32");
                std::cerr << "[AlphaZeroNetwork] gpu=" << gpu_id
                          << " sm=" << sm_major_ << "." << sm_minor_
                          << " precision=" << prec_str
                          << " cuda_graphs=" << (cuda_graphs_enabled_ ? "on" : "off")
                          << " (min_b=" << cg_min_batch_
                          << ", max_b=" << cg_max_batch_
                          << ", max_graphs=" << cg_max_graphs_ << ")"
                          << std::endl;
            }
        }
        tryLoadOrtSessions(nn_file_name, gpu_id);
        clear();
    }

    inline bool isOrtEnabled() const { return ort_enabled_; }
    inline bool hasPctHead() const { return !is_multiselect_ && num_send_pcts_ > 1; }
    inline bool isMultiselect() const { return is_multiselect_; }
    inline int getMultiselectMixComponents() const { return ms_mix_components_; }
    inline int getNumSendPcts() const { return num_send_pcts_; }
    inline int getPairActionSize() const { return (is_multiselect_ || num_send_pcts_ > 1) ? pair_action_size_ : getActionSize(); }
    inline int getPctFeatChannels() const { return pct_feat_channels_; }
    inline int getPctHiddenDim() const { return pct_hidden_dim_; }
    inline int getEntityMaxPlanets() const { return entity_max_planets_; }
    inline int getEntityMaxFleetsPerSide() const { return entity_max_fleets_per_side_; }

    static inline float* msEffScratch()
    {
        alignas(32) static thread_local float buf[256 * 256];
        return buf;
    }

    static inline uint64_t maskLowBits(uint64_t mask, int limit)
    {
        if (limit <= 0) { return 0ULL; }
        if (limit >= 64) { return mask; }
        return mask & ((1ULL << static_cast<unsigned>(limit)) - 1ULL);
    }

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static inline bool avx2FmaEnabled()
    {
        static const bool enabled = []() {
            if (const char* v = std::getenv("MINIZERO_DISABLE_AVX2")) {
                if (v[0] == '1' || v[0] == 't' || v[0] == 'T') { return false; }
            }
            return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
        }();
        return enabled;
    }

    __attribute__((target("avx2,fma"), always_inline))
    static inline __m256 msInitAcc8AVX2(
        const float* __restrict__ tgt_proj,
        const float* __restrict__ exw0, const float* __restrict__ exw1,
        const float* __restrict__ exw2, const float* __restrict__ exw3,
        int h, __m256 vdist, __m256 vleta, __m256 vieta, __m256 vfl)
    {
        __m256 v = _mm256_load_ps(tgt_proj + h);
        v = _mm256_fmadd_ps(_mm256_loadu_ps(exw0 + h), vdist, v);
        v = _mm256_fmadd_ps(_mm256_loadu_ps(exw1 + h), vleta, v);
        v = _mm256_fmadd_ps(_mm256_loadu_ps(exw2 + h), vieta, v);
        v = _mm256_fmadd_ps(_mm256_loadu_ps(exw3 + h), vfl, v);
        return v;
    }

    __attribute__((target("avx2,fma"), always_inline))
    static inline void msFinishEntityAVX2(
        float* __restrict__ dst_base, int idx, int stride, float is_fleet,
        int h_dim, int M,
        const float* __restrict__ sel_out_w, const float* __restrict__ sel_out_w_T4,
        const float* __restrict__ sel_out_b, const float* __restrict__ sel_fleet_bias_vec,
        const float* __restrict__ acc)
    {
        if (M <= 4 && sel_out_w_T4 != nullptr) {
            alignas(16) float init4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int m = 0; m < M; ++m) {
                init4[m] = sel_out_b[m] + is_fleet * sel_fleet_bias_vec[m];
            }
            __m128 vo = _mm_load_ps(init4);
            for (int h = 0; h < h_dim; ++h) {
                vo = _mm_fmadd_ps(_mm_loadu_ps(sel_out_w_T4 + static_cast<size_t>(h) * 4), _mm_set1_ps(acc[h]), vo);
            }
            alignas(16) float res4[4];
            _mm_store_ps(res4, vo);
            for (int m = 0; m < M; ++m) {
                dst_base[static_cast<size_t>(m * stride + idx)] = res4[m];
            }
        } else {
            for (int m = 0; m < M; ++m) {
                const float* ow = sel_out_w + static_cast<size_t>(m) * static_cast<size_t>(h_dim);
                float out_val = sel_out_b[m] + is_fleet * sel_fleet_bias_vec[m];
                for (int h = 0; h < h_dim; ++h) { out_val += ow[h] * acc[h]; }
                dst_base[static_cast<size_t>(m * stride + idx)] = out_val;
            }
        }
    }

    __attribute__((target("avx2,fma")))
    static void evalMultiselectMixLogitsCoreAVX2(
        const float* __restrict__ base,
        int d, int h_dim, int h_pad, int M, int stride, int p_max, int f_side,
        int target_idx, uint64_t legal_pmask, uint64_t legal_fmask,
        const float* __restrict__ mix_p_w_T, const float* __restrict__ mix_g_w_T,
        const float* __restrict__ mix_g_b_pad,
        const float* __restrict__ mix_out_w, const float* __restrict__ mix_out_b,
        const float* __restrict__ sel_tgt_w_T, const float* __restrict__ sel_tgt_b_pad,
        const float* __restrict__ sel_own_w_T, const float* __restrict__ sel_prod_w_T,
        const float* __restrict__ sel_extra_w_T,
        const float* __restrict__ sel_out_w, const float* __restrict__ sel_out_w_T4,
        const float* __restrict__ sel_out_b, const float* __restrict__ sel_fleet_bias_vec,
        double* __restrict__ out_mix_logpi,
        float* __restrict__ out_p_m, float* __restrict__ out_f_m)
    {
        const float* __restrict__ g_row = base;
        const float* __restrict__ t_row = base + static_cast<size_t>(1 + target_idx) * static_cast<size_t>(stride);
        const float tx = t_row[d + 1];
        const float ty = t_row[d + 2];
        const float tr = t_row[d + 3];
        const __m256 vzero = _mm256_setzero_ps();

        // 1. Per-target mixture weights log pi(m | d, h_global)
        if (M > 1 && mix_p_w_T != nullptr) {
            alignas(32) float mix_h[256];
            int h0 = 0;
            for (; h0 + 32 <= h_pad; h0 += 32) {
                __m256 a0 = _mm256_loadu_ps(mix_g_b_pad + h0 + 0);
                __m256 a1 = _mm256_loadu_ps(mix_g_b_pad + h0 + 8);
                __m256 a2 = _mm256_loadu_ps(mix_g_b_pad + h0 + 16);
                __m256 a3 = _mm256_loadu_ps(mix_g_b_pad + h0 + 24);
                for (int c = 0; c < d; ++c) {
                    const __m256 vtc = _mm256_set1_ps(t_row[c]);
                    const __m256 vgc = _mm256_set1_ps(g_row[c]);
                    const float* __restrict__ pcol = mix_p_w_T + static_cast<size_t>(c) * static_cast<size_t>(h_pad) + h0;
                    const float* __restrict__ gcol = mix_g_w_T + static_cast<size_t>(c) * static_cast<size_t>(h_pad) + h0;
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pcol + 0), vtc, a0);
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(gcol + 0), vgc, a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(pcol + 8), vtc, a1);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(gcol + 8), vgc, a1);
                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(pcol + 16), vtc, a2);
                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(gcol + 16), vgc, a2);
                    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(pcol + 24), vtc, a3);
                    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(gcol + 24), vgc, a3);
                }
                _mm256_store_ps(mix_h + h0 + 0, _mm256_max_ps(a0, vzero));
                _mm256_store_ps(mix_h + h0 + 8, _mm256_max_ps(a1, vzero));
                _mm256_store_ps(mix_h + h0 + 16, _mm256_max_ps(a2, vzero));
                _mm256_store_ps(mix_h + h0 + 24, _mm256_max_ps(a3, vzero));
            }
            if (h0 + 16 <= h_pad) {
                __m256 a0 = _mm256_loadu_ps(mix_g_b_pad + h0 + 0);
                __m256 a1 = _mm256_loadu_ps(mix_g_b_pad + h0 + 8);
                for (int c = 0; c < d; ++c) {
                    const __m256 vtc = _mm256_set1_ps(t_row[c]);
                    const __m256 vgc = _mm256_set1_ps(g_row[c]);
                    const float* __restrict__ pcol = mix_p_w_T + static_cast<size_t>(c) * static_cast<size_t>(h_pad) + h0;
                    const float* __restrict__ gcol = mix_g_w_T + static_cast<size_t>(c) * static_cast<size_t>(h_pad) + h0;
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pcol + 0), vtc, a0);
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(gcol + 0), vgc, a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(pcol + 8), vtc, a1);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(gcol + 8), vgc, a1);
                }
                _mm256_store_ps(mix_h + h0 + 0, _mm256_max_ps(a0, vzero));
                _mm256_store_ps(mix_h + h0 + 8, _mm256_max_ps(a1, vzero));
                h0 += 16;
            }
            for (; h0 < h_pad; h0 += 8) {
                __m256 a0 = _mm256_loadu_ps(mix_g_b_pad + h0);
                for (int c = 0; c < d; ++c) {
                    const __m256 vtc = _mm256_set1_ps(t_row[c]);
                    const __m256 vgc = _mm256_set1_ps(g_row[c]);
                    const float* __restrict__ pcol = mix_p_w_T + static_cast<size_t>(c) * static_cast<size_t>(h_pad) + h0;
                    const float* __restrict__ gcol = mix_g_w_T + static_cast<size_t>(c) * static_cast<size_t>(h_pad) + h0;
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pcol), vtc, a0);
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(gcol), vgc, a0);
                }
                _mm256_store_ps(mix_h + h0, _mm256_max_ps(a0, vzero));
            }
            double raw_m[16];
            double max_m = -std::numeric_limits<double>::infinity();
            for (int m = 0; m < M; ++m) {
                const float* ow = mix_out_w + static_cast<size_t>(m) * static_cast<size_t>(h_dim);
                double acc = static_cast<double>(mix_out_b[m]);
                for (int h = 0; h < h_dim; ++h) { acc += static_cast<double>(ow[h]) * static_cast<double>(mix_h[h]); }
                raw_m[m] = acc;
                if (acc > max_m) { max_m = acc; }
            }
            double sum_e = 0.0;
            for (int m = 0; m < M; ++m) { sum_e += std::exp(raw_m[m] - max_m); }
            const double log_z = max_m + std::log(sum_e);
            for (int m = 0; m < M; ++m) { out_mix_logpi[m] = raw_m[m] - log_z; }
        }

        // 2. Collect active legal entities first; skip target projection if none exist.
        struct ActiveEnt {
            const float* row;
            float* dst_base;
            int idx;
            int stride;
            float is_fleet;
            float dist;
            float log_eta;
            float inv_eta;
        };
        ActiveEnt ents[128];
        int n_ent = 0;
        uint64_t pm = maskLowBits(legal_pmask, p_max);
        while (pm) {
            const int i = __builtin_ctzll(pm);
            pm &= (pm - 1ULL);
            const float* e_row = base + static_cast<size_t>(1 + i) * static_cast<size_t>(stride);
            const float dx = e_row[d + 1] - tx;
            const float dy = e_row[d + 2] - ty;
            const float dist = std::sqrt(dx * dx + dy * dy + 1e-12f);
            const float flight = std::max(0.0f, 4.0f * dist - e_row[d + 3] - tr);
            const float log_eta = std::log1p(flight) / 3.0f;
            const float inv_eta = 1.0f / (1.0f + 0.5f * flight);
            ents[n_ent++] = {e_row, out_p_m, i, p_max, 0.0f, dist, log_eta, inv_eta};
        }
        uint64_t fm = maskLowBits(legal_fmask, f_side);
        while (fm) {
            const int s = __builtin_ctzll(fm);
            fm &= (fm - 1ULL);
            const float* e_row = base + static_cast<size_t>(1 + p_max + s) * static_cast<size_t>(stride);
            const float dx = e_row[d + 1] - tx;
            const float dy = e_row[d + 2] - ty;
            const float dist = std::sqrt(dx * dx + dy * dy + 1e-12f);
            const float flight = std::max(0.0f, 4.0f * dist - e_row[d + 3] - tr);
            const float log_eta = std::log1p(flight) / 3.0f;
            const float inv_eta = 1.0f / (1.0f + 0.5f * flight);
            ents[n_ent++] = {e_row, out_f_m, s, f_side, 1.0f, dist, log_eta, inv_eta};
        }
        if (n_ent == 0) { return; }

        // 3. Shared target projection & contiguous eff_w_T[c][h_pad] (thread_local avoids 256 KB stack frames)
        alignas(32) float tgt_proj[256];
        float* __restrict__ eff_w_T = msEffScratch();
        for (int h = 0; h < h_pad; h += 8) {
            _mm256_store_ps(tgt_proj + h, _mm256_loadu_ps(sel_tgt_b_pad + h));
        }
        for (int c = 0; c < d; ++c) {
            const __m256 vtc = _mm256_set1_ps(t_row[c]);
            const size_t row_off = static_cast<size_t>(c) * static_cast<size_t>(h_pad);
            const float* __restrict__ tw_col = sel_tgt_w_T + row_off;
            const float* __restrict__ ow_col = sel_own_w_T + row_off;
            const float* __restrict__ pw_col = sel_prod_w_T + row_off;
            float* __restrict__ eff_col = eff_w_T + row_off;
            for (int h = 0; h < h_pad; h += 8) {
                __m256 tp = _mm256_load_ps(tgt_proj + h);
                tp = _mm256_fmadd_ps(_mm256_loadu_ps(tw_col + h), vtc, tp);
                _mm256_store_ps(tgt_proj + h, tp);
                __m256 eff = _mm256_fmadd_ps(_mm256_loadu_ps(pw_col + h), vtc, _mm256_loadu_ps(ow_col + h));
                _mm256_store_ps(eff_col + h, eff);
            }
        }

        const float* __restrict__ exw0 = sel_extra_w_T;
        const float* __restrict__ exw1 = sel_extra_w_T + h_pad;
        const float* __restrict__ exw2 = sel_extra_w_T + 2 * h_pad;
        const float* __restrict__ exw3 = sel_extra_w_T + 3 * h_pad;

        // 4. Score entities in pairs (2x weight reuse per L1/L2 load, 14 YMM regs peak -> 0 spills)
        alignas(32) float acc_a[256];
        alignas(32) float acc_b[256];
        int e = 0;
        for (; e + 1 < n_ent; e += 2) {
            const ActiveEnt& ea = ents[e];
            const ActiveEnt& eb = ents[e + 1];
            const float* __restrict__ ra = ea.row;
            const float* __restrict__ rb = eb.row;
            const __m256 da = _mm256_set1_ps(ea.dist), la = _mm256_set1_ps(ea.log_eta), ia = _mm256_set1_ps(ea.inv_eta), fa = _mm256_set1_ps(ea.is_fleet);
            const __m256 db = _mm256_set1_ps(eb.dist), lb = _mm256_set1_ps(eb.log_eta), ib = _mm256_set1_ps(eb.inv_eta), fb = _mm256_set1_ps(eb.is_fleet);

            int h0 = 0;
            for (; h0 + 32 <= h_pad; h0 += 32) {
                __m256 a0 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0 + 0, da, la, ia, fa);
                __m256 a1 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0 + 8, da, la, ia, fa);
                __m256 a2 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0 + 16, da, la, ia, fa);
                __m256 a3 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0 + 24, da, la, ia, fa);
                __m256 b0 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0 + 0, db, lb, ib, fb);
                __m256 b1 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0 + 8, db, lb, ib, fb);
                __m256 b2 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0 + 16, db, lb, ib, fb);
                __m256 b3 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0 + 24, db, lb, ib, fb);
                for (int c = 0; c < d; ++c) {
                    const float* __restrict__ col = eff_w_T + static_cast<size_t>(c) * static_cast<size_t>(h_pad) + h0;
                    const __m256 w0 = _mm256_load_ps(col + 0);
                    const __m256 w1 = _mm256_load_ps(col + 8);
                    const __m256 w2 = _mm256_load_ps(col + 16);
                    const __m256 w3 = _mm256_load_ps(col + 24);
                    const __m256 va = _mm256_set1_ps(ra[c]);
                    const __m256 vb = _mm256_set1_ps(rb[c]);
                    a0 = _mm256_fmadd_ps(w0, va, a0);
                    a1 = _mm256_fmadd_ps(w1, va, a1);
                    a2 = _mm256_fmadd_ps(w2, va, a2);
                    a3 = _mm256_fmadd_ps(w3, va, a3);
                    b0 = _mm256_fmadd_ps(w0, vb, b0);
                    b1 = _mm256_fmadd_ps(w1, vb, b1);
                    b2 = _mm256_fmadd_ps(w2, vb, b2);
                    b3 = _mm256_fmadd_ps(w3, vb, b3);
                }
                _mm256_store_ps(acc_a + h0 + 0, _mm256_max_ps(a0, vzero));
                _mm256_store_ps(acc_a + h0 + 8, _mm256_max_ps(a1, vzero));
                _mm256_store_ps(acc_a + h0 + 16, _mm256_max_ps(a2, vzero));
                _mm256_store_ps(acc_a + h0 + 24, _mm256_max_ps(a3, vzero));
                _mm256_store_ps(acc_b + h0 + 0, _mm256_max_ps(b0, vzero));
                _mm256_store_ps(acc_b + h0 + 8, _mm256_max_ps(b1, vzero));
                _mm256_store_ps(acc_b + h0 + 16, _mm256_max_ps(b2, vzero));
                _mm256_store_ps(acc_b + h0 + 24, _mm256_max_ps(b3, vzero));
            }
            if (h0 + 16 <= h_pad) {
                __m256 a0 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0 + 0, da, la, ia, fa);
                __m256 a1 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0 + 8, da, la, ia, fa);
                __m256 b0 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0 + 0, db, lb, ib, fb);
                __m256 b1 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0 + 8, db, lb, ib, fb);
                for (int c = 0; c < d; ++c) {
                    const float* __restrict__ col = eff_w_T + static_cast<size_t>(c) * static_cast<size_t>(h_pad) + h0;
                    const __m256 w0 = _mm256_load_ps(col + 0);
                    const __m256 w1 = _mm256_load_ps(col + 8);
                    const __m256 va = _mm256_set1_ps(ra[c]);
                    const __m256 vb = _mm256_set1_ps(rb[c]);
                    a0 = _mm256_fmadd_ps(w0, va, a0);
                    a1 = _mm256_fmadd_ps(w1, va, a1);
                    b0 = _mm256_fmadd_ps(w0, vb, b0);
                    b1 = _mm256_fmadd_ps(w1, vb, b1);
                }
                _mm256_store_ps(acc_a + h0 + 0, _mm256_max_ps(a0, vzero));
                _mm256_store_ps(acc_a + h0 + 8, _mm256_max_ps(a1, vzero));
                _mm256_store_ps(acc_b + h0 + 0, _mm256_max_ps(b0, vzero));
                _mm256_store_ps(acc_b + h0 + 8, _mm256_max_ps(b1, vzero));
                h0 += 16;
            }
            for (; h0 < h_pad; h0 += 8) {
                __m256 a0 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0, da, la, ia, fa);
                __m256 b0 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0, db, lb, ib, fb);
                for (int c = 0; c < d; ++c) {
                    const float* __restrict__ col = eff_w_T + static_cast<size_t>(c) * static_cast<size_t>(h_pad) + h0;
                    const __m256 w0 = _mm256_load_ps(col);
                    a0 = _mm256_fmadd_ps(w0, _mm256_set1_ps(ra[c]), a0);
                    b0 = _mm256_fmadd_ps(w0, _mm256_set1_ps(rb[c]), b0);
                }
                _mm256_store_ps(acc_a + h0, _mm256_max_ps(a0, vzero));
                _mm256_store_ps(acc_b + h0, _mm256_max_ps(b0, vzero));
            }
            msFinishEntityAVX2(ea.dst_base, ea.idx, ea.stride, ea.is_fleet, h_dim, M, sel_out_w, sel_out_w_T4, sel_out_b, sel_fleet_bias_vec, acc_a);
            msFinishEntityAVX2(eb.dst_base, eb.idx, eb.stride, eb.is_fleet, h_dim, M, sel_out_w, sel_out_w_T4, sel_out_b, sel_fleet_bias_vec, acc_b);
        }
        if (e < n_ent) {
            const ActiveEnt& ea = ents[e];
            const float* __restrict__ ra = ea.row;
            const __m256 da = _mm256_set1_ps(ea.dist), la = _mm256_set1_ps(ea.log_eta), ia = _mm256_set1_ps(ea.inv_eta), fa = _mm256_set1_ps(ea.is_fleet);
            int h0 = 0;
            for (; h0 + 32 <= h_pad; h0 += 32) {
                __m256 a0 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0 + 0, da, la, ia, fa);
                __m256 a1 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0 + 8, da, la, ia, fa);
                __m256 a2 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0 + 16, da, la, ia, fa);
                __m256 a3 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0 + 24, da, la, ia, fa);
                for (int c = 0; c < d; ++c) {
                    const float* __restrict__ col = eff_w_T + static_cast<size_t>(c) * static_cast<size_t>(h_pad) + h0;
                    const __m256 va = _mm256_set1_ps(ra[c]);
                    a0 = _mm256_fmadd_ps(_mm256_load_ps(col + 0), va, a0);
                    a1 = _mm256_fmadd_ps(_mm256_load_ps(col + 8), va, a1);
                    a2 = _mm256_fmadd_ps(_mm256_load_ps(col + 16), va, a2);
                    a3 = _mm256_fmadd_ps(_mm256_load_ps(col + 24), va, a3);
                }
                _mm256_store_ps(acc_a + h0 + 0, _mm256_max_ps(a0, vzero));
                _mm256_store_ps(acc_a + h0 + 8, _mm256_max_ps(a1, vzero));
                _mm256_store_ps(acc_a + h0 + 16, _mm256_max_ps(a2, vzero));
                _mm256_store_ps(acc_a + h0 + 24, _mm256_max_ps(a3, vzero));
            }
            if (h0 + 16 <= h_pad) {
                __m256 a0 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0 + 0, da, la, ia, fa);
                __m256 a1 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0 + 8, da, la, ia, fa);
                for (int c = 0; c < d; ++c) {
                    const float* __restrict__ col = eff_w_T + static_cast<size_t>(c) * static_cast<size_t>(h_pad) + h0;
                    const __m256 va = _mm256_set1_ps(ra[c]);
                    a0 = _mm256_fmadd_ps(_mm256_load_ps(col + 0), va, a0);
                    a1 = _mm256_fmadd_ps(_mm256_load_ps(col + 8), va, a1);
                }
                _mm256_store_ps(acc_a + h0 + 0, _mm256_max_ps(a0, vzero));
                _mm256_store_ps(acc_a + h0 + 8, _mm256_max_ps(a1, vzero));
                h0 += 16;
            }
            for (; h0 < h_pad; h0 += 8) {
                __m256 a0 = msInitAcc8AVX2(tgt_proj, exw0, exw1, exw2, exw3, h0, da, la, ia, fa);
                for (int c = 0; c < d; ++c) {
                    const float* __restrict__ col = eff_w_T + static_cast<size_t>(c) * static_cast<size_t>(h_pad) + h0;
                    a0 = _mm256_fmadd_ps(_mm256_load_ps(col), _mm256_set1_ps(ra[c]), a0);
                }
                _mm256_store_ps(acc_a + h0, _mm256_max_ps(a0, vzero));
            }
            msFinishEntityAVX2(ea.dst_base, ea.idx, ea.stride, ea.is_fleet, h_dim, M, sel_out_w, sel_out_w_T4, sel_out_b, sel_fleet_bias_vec, acc_a);
        }
    }

    __attribute__((target("avx2,fma")))
    static void evalMultiselectPctLogitsCoreAVX2(
        const float* __restrict__ base,
        int d, int h_dim, int h_pad, int stride, int p_max, int num_pcts, int p_pad,
        int target_idx, uint64_t planet_mask,
        const float* __restrict__ pct_glob_w_T, const float* __restrict__ pct_tgt_w_T,
        const float* __restrict__ pct_sel_w_T, const float* __restrict__ pct_tgt_b_pad,
        const float* __restrict__ pct_out_w_T, const float* __restrict__ pct_out_b_pad,
        float* __restrict__ out_logits)
    {
        const float* __restrict__ g_row = base;
        const float* __restrict__ t_row = base + static_cast<size_t>(1 + target_idx) * static_cast<size_t>(stride);
        const __m256 vzero = _mm256_setzero_ps();

        alignas(32) float h_sel[256];
        int c0 = 0;
        for (; c0 + 8 <= d; c0 += 8) { _mm256_store_ps(h_sel + c0, vzero); }
        for (; c0 < d; ++c0) { h_sel[c0] = 0.0f; }

        int cnt = 0;
        uint64_t pm = maskLowBits(planet_mask, p_max);
        while (pm) {
            const int i = __builtin_ctzll(pm);
            pm &= (pm - 1ULL);
            const float* __restrict__ p_row = base + static_cast<size_t>(1 + i) * static_cast<size_t>(stride);
            int c = 0;
            for (; c + 8 <= d; c += 8) {
                _mm256_store_ps(h_sel + c, _mm256_add_ps(_mm256_load_ps(h_sel + c), _mm256_loadu_ps(p_row + c)));
            }
            for (; c < d; ++c) { h_sel[c] += p_row[c]; }
            ++cnt;
        }
        if (cnt > 1) {
            const float inv = 1.0f / static_cast<float>(cnt);
            const __m256 vinv = _mm256_set1_ps(inv);
            int c = 0;
            for (; c + 8 <= d; c += 8) {
                _mm256_store_ps(h_sel + c, _mm256_mul_ps(_mm256_load_ps(h_sel + c), vinv));
            }
            for (; c < d; ++c) { h_sel[c] *= inv; }
        }

        alignas(32) float hidden[256];
        int h0 = 0;
        for (; h0 + 32 <= h_pad; h0 += 32) {
            __m256 a0 = _mm256_loadu_ps(pct_tgt_b_pad + h0 + 0);
            __m256 a1 = _mm256_loadu_ps(pct_tgt_b_pad + h0 + 8);
            __m256 a2 = _mm256_loadu_ps(pct_tgt_b_pad + h0 + 16);
            __m256 a3 = _mm256_loadu_ps(pct_tgt_b_pad + h0 + 24);
            for (int c = 0; c < d; ++c) {
                const __m256 vgc = _mm256_set1_ps(g_row[c]);
                const __m256 vtc = _mm256_set1_ps(t_row[c]);
                const __m256 vsc = _mm256_set1_ps(h_sel[c]);
                const size_t off = static_cast<size_t>(c) * static_cast<size_t>(h_pad) + h0;
                const float* __restrict__ gcol = pct_glob_w_T + off;
                const float* __restrict__ tcol = pct_tgt_w_T + off;
                const float* __restrict__ scol = pct_sel_w_T + off;
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(gcol + 0), vgc, a0);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(tcol + 0), vtc, a0);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(scol + 0), vsc, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(gcol + 8), vgc, a1);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(tcol + 8), vtc, a1);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(scol + 8), vsc, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(gcol + 16), vgc, a2);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(tcol + 16), vtc, a2);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(scol + 16), vsc, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(gcol + 24), vgc, a3);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(tcol + 24), vtc, a3);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(scol + 24), vsc, a3);
            }
            _mm256_store_ps(hidden + h0 + 0, _mm256_max_ps(a0, vzero));
            _mm256_store_ps(hidden + h0 + 8, _mm256_max_ps(a1, vzero));
            _mm256_store_ps(hidden + h0 + 16, _mm256_max_ps(a2, vzero));
            _mm256_store_ps(hidden + h0 + 24, _mm256_max_ps(a3, vzero));
        }
        if (h0 + 16 <= h_pad) {
            __m256 a0 = _mm256_loadu_ps(pct_tgt_b_pad + h0 + 0);
            __m256 a1 = _mm256_loadu_ps(pct_tgt_b_pad + h0 + 8);
            for (int c = 0; c < d; ++c) {
                const __m256 vgc = _mm256_set1_ps(g_row[c]);
                const __m256 vtc = _mm256_set1_ps(t_row[c]);
                const __m256 vsc = _mm256_set1_ps(h_sel[c]);
                const size_t off = static_cast<size_t>(c) * static_cast<size_t>(h_pad) + h0;
                const float* __restrict__ gcol = pct_glob_w_T + off;
                const float* __restrict__ tcol = pct_tgt_w_T + off;
                const float* __restrict__ scol = pct_sel_w_T + off;
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(gcol + 0), vgc, a0);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(tcol + 0), vtc, a0);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(scol + 0), vsc, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(gcol + 8), vgc, a1);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(tcol + 8), vtc, a1);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(scol + 8), vsc, a1);
            }
            _mm256_store_ps(hidden + h0 + 0, _mm256_max_ps(a0, vzero));
            _mm256_store_ps(hidden + h0 + 8, _mm256_max_ps(a1, vzero));
            h0 += 16;
        }
        for (; h0 < h_pad; h0 += 8) {
            __m256 a0 = _mm256_loadu_ps(pct_tgt_b_pad + h0);
            for (int c = 0; c < d; ++c) {
                const __m256 vgc = _mm256_set1_ps(g_row[c]);
                const __m256 vtc = _mm256_set1_ps(t_row[c]);
                const __m256 vsc = _mm256_set1_ps(h_sel[c]);
                const size_t off = static_cast<size_t>(c) * static_cast<size_t>(h_pad) + h0;
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pct_glob_w_T + off), vgc, a0);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pct_tgt_w_T + off), vtc, a0);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pct_sel_w_T + off), vsc, a0);
            }
            _mm256_store_ps(hidden + h0, _mm256_max_ps(a0, vzero));
        }

        alignas(32) float out_pad[64];
        if (p_pad == 24) {
            __m256 o0 = _mm256_loadu_ps(pct_out_b_pad + 0);
            __m256 o1 = _mm256_loadu_ps(pct_out_b_pad + 8);
            __m256 o2 = _mm256_loadu_ps(pct_out_b_pad + 16);
            for (int h = 0; h < h_dim; ++h) {
                const __m256 vh = _mm256_set1_ps(hidden[h]);
                const float* __restrict__ ow = pct_out_w_T + static_cast<size_t>(h) * 24;
                o0 = _mm256_fmadd_ps(_mm256_loadu_ps(ow + 0), vh, o0);
                o1 = _mm256_fmadd_ps(_mm256_loadu_ps(ow + 8), vh, o1);
                o2 = _mm256_fmadd_ps(_mm256_loadu_ps(ow + 16), vh, o2);
            }
            _mm256_store_ps(out_pad + 0, o0);
            _mm256_store_ps(out_pad + 8, o1);
            _mm256_store_ps(out_pad + 16, o2);
        } else {
            for (int p0 = 0; p0 < p_pad; p0 += 8) {
                __m256 o0 = _mm256_loadu_ps(pct_out_b_pad + p0);
                for (int h = 0; h < h_dim; ++h) {
                    const __m256 vh = _mm256_set1_ps(hidden[h]);
                    const float* __restrict__ ow = pct_out_w_T + static_cast<size_t>(h) * static_cast<size_t>(p_pad) + p0;
                    o0 = _mm256_fmadd_ps(_mm256_loadu_ps(ow), vh, o0);
                }
                _mm256_store_ps(out_pad + p0, o0);
            }
        }
        std::memcpy(out_logits, out_pad, static_cast<size_t>(num_pcts) * sizeof(float));
    }
#endif

    [[gnu::noinline]]
    void evalMultiselectSelLogitsScalar(const float* base,
                                        int d, int h_dim, int stride, int p_max, int f_side,
                                        int target_idx, uint64_t legal_pmask, uint64_t legal_fmask,
                                        float* out_p, float* out_f) const
    {
        const float* t_row = base + static_cast<size_t>(1 + target_idx) * static_cast<size_t>(stride);
        const float tx = t_row[d + 1];
        const float ty = t_row[d + 2];
        const float tr = t_row[d + 3];

        float tgt_proj[256];
        float exw0[256], exw1[256], exw2[256], exw3[256];
        float* __restrict__ eff_w_T = msEffScratch();
        for (int h = 0; h < h_dim; ++h) {
            const float* tw = ms_sel_tgt_w_.data() + static_cast<size_t>(h) * static_cast<size_t>(d);
            const float* ow = ms_sel_own_w_.data() + static_cast<size_t>(h) * static_cast<size_t>(d);
            const float* pw = ms_sel_prod_w_.data() + static_cast<size_t>(h) * static_cast<size_t>(d);
            const float* exw = ms_sel_extra_w_.data() + static_cast<size_t>(h) * 4;
            exw0[h] = exw[0];
            exw1[h] = exw[1];
            exw2[h] = exw[2];
            exw3[h] = exw[3];
            float acc = ms_sel_tgt_b_[static_cast<size_t>(h)];
            for (int c = 0; c < d; ++c) {
                const float tc = t_row[c];
                acc += tw[c] * tc;
                eff_w_T[static_cast<size_t>(c) * static_cast<size_t>(h_dim) + static_cast<size_t>(h)] = ow[c] + pw[c] * tc;
            }
            tgt_proj[h] = acc;
        }

        auto score_entity = [&](const float* e_row, float is_fleet) -> float {
            const float dx = e_row[d + 1] - tx;
            const float dy = e_row[d + 2] - ty;
            const float dist = std::sqrt(dx * dx + dy * dy + 1e-12f);
            const float flight = std::max(0.0f, 4.0f * dist - e_row[d + 3] - tr);
            const float log_eta = std::log1p(flight) / 3.0f;
            const float inv_eta = 1.0f / (1.0f + 0.5f * flight);

            float acc[256];
            for (int h = 0; h < h_dim; ++h) {
                acc[h] = tgt_proj[h] + exw0[h] * dist + exw1[h] * log_eta + exw2[h] * inv_eta + exw3[h] * is_fleet;
            }
            for (int c = 0; c < d; ++c) {
                const float ec = e_row[c];
                const float* col = eff_w_T + static_cast<size_t>(c) * static_cast<size_t>(h_dim);
                for (int h = 0; h < h_dim; ++h) {
                    acc[h] += col[h] * ec;
                }
            }
            float out_val = ms_sel_out_b_[0] + is_fleet * ms_sel_fleet_bias_;
            for (int h = 0; h < h_dim; ++h) {
                if (acc[h] > 0.0f) { out_val += ms_sel_out_w_[static_cast<size_t>(h)] * acc[h]; }
            }
            return out_val;
        };

        const int p_limit = std::min(p_max, 64);
        for (int i = 0; i < p_limit; ++i) {
            if ((legal_pmask & (1ULL << static_cast<unsigned>(i))) == 0ULL) { continue; }
            const float* e_row = base + static_cast<size_t>(1 + i) * static_cast<size_t>(stride);
            out_p[i] = score_entity(e_row, 0.0f);
        }
        const int f_limit = std::min(f_side, 64);
        for (int s = 0; s < f_limit; ++s) {
            if ((legal_fmask & (1ULL << static_cast<unsigned>(s))) == 0ULL) { continue; }
            const float* e_row = base + static_cast<size_t>(1 + p_max + s) * static_cast<size_t>(stride);
            out_f[s] = score_entity(e_row, 1.0f);
        }
    }

    void evalMultiselectSelLogits(FloatView ms_feat,
                                  int target_idx,
                                  uint64_t legal_pmask,
                                  uint64_t legal_fmask,
                                  std::vector<float>& out_p_logits,
                                  std::vector<float>& out_f_logits) const
    {
        const int d = ms_d_model_;
        const int h_dim = ms_hidden_dim_;
        const int stride = d + 4;
        const int p_max = entity_max_planets_;
        const int f_side = entity_max_fleets_per_side_;
        assert(d > 0 && d <= 256 && h_dim > 0 && h_dim <= 256);
        assert(target_idx >= 0 && target_idx < p_max);

        out_p_logits.assign(static_cast<size_t>(p_max), 0.0f);
        out_f_logits.assign(static_cast<size_t>(f_side), 0.0f);

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (avx2FmaEnabled() && d > 0 && d <= 256 && h_dim > 0 && h_dim <= 256 &&
            ms_h_pad_ > 0 && ms_h_pad_ <= 256 && !ms_sel_tgt_w_T_.empty()) {
            evalMultiselectMixLogitsCoreAVX2(
                ms_feat.data(), d, h_dim, ms_h_pad_, /*M=*/1, stride, p_max, f_side,
                target_idx, legal_pmask, legal_fmask,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                ms_sel_tgt_w_T_.data(), ms_sel_tgt_b_pad_.data(),
                ms_sel_own_w_T_.data(), ms_sel_prod_w_T_.data(),
                ms_sel_extra_w_T_.data(),
                ms_sel_out_w_.data(),
                ms_sel_out_w_T4_.empty() ? nullptr : ms_sel_out_w_T4_.data(),
                ms_sel_out_b_.data(), ms_sel_fleet_bias_vec_.data(),
                nullptr, out_p_logits.data(), out_f_logits.data());
            return;
        }
#endif
        evalMultiselectSelLogitsScalar(
            ms_feat.data(), d, h_dim, stride, p_max, f_side,
            target_idx, legal_pmask, legal_fmask,
            out_p_logits.data(), out_f_logits.data());
    }

    [[gnu::noinline]]
    void evalMultiselectMixLogitsScalar(const float* base,
                                        int d, int h_dim, int M, int stride, int p_max, int f_side,
                                        int target_idx, uint64_t legal_pmask, uint64_t legal_fmask,
                                        double* out_mix_logpi,
                                        float* out_p_m, float* out_f_m) const
    {
        const float* g_row = base;
        const float* t_row = base + static_cast<size_t>(1 + target_idx) * static_cast<size_t>(stride);
        const float tx = t_row[d + 1];
        const float ty = t_row[d + 2];
        const float tr = t_row[d + 3];

        // 1. Per-target mixture weights log pi(m | d, h_global)
        if (M > 1 && !ms_mix_p_w_.empty()) {
            float mix_h[256];
            for (int h = 0; h < h_dim; ++h) {
                const float* pw = ms_mix_p_w_.data() + static_cast<size_t>(h) * static_cast<size_t>(d);
                const float* gw = ms_mix_g_w_.data() + static_cast<size_t>(h) * static_cast<size_t>(d);
                float acc = ms_mix_g_b_[static_cast<size_t>(h)];
                for (int c = 0; c < d; ++c) {
                    acc += pw[c] * t_row[c] + gw[c] * g_row[c];
                }
                mix_h[h] = (acc > 0.0f) ? acc : 0.0f;
            }
            double raw_m[16];
            double max_m = -std::numeric_limits<double>::infinity();
            for (int m = 0; m < M; ++m) {
                const float* ow = ms_mix_out_w_.data() + static_cast<size_t>(m) * static_cast<size_t>(h_dim);
                double acc = static_cast<double>(ms_mix_out_b_[static_cast<size_t>(m)]);
                for (int h = 0; h < h_dim; ++h) { acc += static_cast<double>(ow[h]) * static_cast<double>(mix_h[h]); }
                raw_m[m] = acc;
                if (acc > max_m) { max_m = acc; }
            }
            double sum_e = 0.0;
            for (int m = 0; m < M; ++m) { sum_e += std::exp(raw_m[m] - max_m); }
            const double log_z = max_m + std::log(sum_e);
            for (int m = 0; m < M; ++m) { out_mix_logpi[m] = raw_m[m] - log_z; }
        }

        // 2. Shared target projection & per-entity scoring into M components
        float tgt_proj[256];
        float exw0[256], exw1[256], exw2[256], exw3[256];
        float* __restrict__ eff_w_T = msEffScratch();
        for (int h = 0; h < h_dim; ++h) {
            const float* tw = ms_sel_tgt_w_.data() + static_cast<size_t>(h) * static_cast<size_t>(d);
            const float* ow = ms_sel_own_w_.data() + static_cast<size_t>(h) * static_cast<size_t>(d);
            const float* pw = ms_sel_prod_w_.data() + static_cast<size_t>(h) * static_cast<size_t>(d);
            const float* exw = ms_sel_extra_w_.data() + static_cast<size_t>(h) * 4;
            exw0[h] = exw[0];
            exw1[h] = exw[1];
            exw2[h] = exw[2];
            exw3[h] = exw[3];
            float acc = ms_sel_tgt_b_[static_cast<size_t>(h)];
            for (int c = 0; c < d; ++c) {
                const float tc = t_row[c];
                acc += tw[c] * tc;
                eff_w_T[static_cast<size_t>(c) * static_cast<size_t>(h_dim) + static_cast<size_t>(h)] = ow[c] + pw[c] * tc;
            }
            tgt_proj[h] = acc;
        }

        auto score_entity_m = [&](const float* e_row, float is_fleet, float* dst_base, int entity_idx, int entity_stride) {
            const float dx = e_row[d + 1] - tx;
            const float dy = e_row[d + 2] - ty;
            const float dist = std::sqrt(dx * dx + dy * dy + 1e-12f);
            const float flight = std::max(0.0f, 4.0f * dist - e_row[d + 3] - tr);
            const float log_eta = std::log1p(flight) / 3.0f;
            const float inv_eta = 1.0f / (1.0f + 0.5f * flight);

            float acc[256];
            for (int h = 0; h < h_dim; ++h) {
                acc[h] = tgt_proj[h] + exw0[h] * dist + exw1[h] * log_eta + exw2[h] * inv_eta + exw3[h] * is_fleet;
            }
            for (int c = 0; c < d; ++c) {
                const float ec = e_row[c];
                const float* col = eff_w_T + static_cast<size_t>(c) * static_cast<size_t>(h_dim);
                for (int h = 0; h < h_dim; ++h) {
                    acc[h] += col[h] * ec;
                }
            }
            for (int h = 0; h < h_dim; ++h) {
                if (acc[h] < 0.0f) { acc[h] = 0.0f; }
            }
            for (int m = 0; m < M; ++m) {
                const float* ow = ms_sel_out_w_.data() + static_cast<size_t>(m) * static_cast<size_t>(h_dim);
                float out_val = ms_sel_out_b_[static_cast<size_t>(m)] + is_fleet * ms_sel_fleet_bias_vec_[static_cast<size_t>(m)];
                for (int h = 0; h < h_dim; ++h) { out_val += ow[h] * acc[h]; }
                dst_base[static_cast<size_t>(m * entity_stride + entity_idx)] = out_val;
            }
        };

        const int p_limit = std::min(p_max, 64);
        for (int i = 0; i < p_limit; ++i) {
            if ((legal_pmask & (1ULL << static_cast<unsigned>(i))) == 0ULL) { continue; }
            const float* e_row = base + static_cast<size_t>(1 + i) * static_cast<size_t>(stride);
            score_entity_m(e_row, 0.0f, out_p_m, i, p_max);
        }
        const int f_limit = std::min(f_side, 64);
        for (int s = 0; s < f_limit; ++s) {
            if ((legal_fmask & (1ULL << static_cast<unsigned>(s))) == 0ULL) { continue; }
            const float* e_row = base + static_cast<size_t>(1 + p_max + s) * static_cast<size_t>(stride);
            score_entity_m(e_row, 1.0f, out_f_m, s, f_side);
        }
    }

    void evalMultiselectMixLogits(FloatView ms_feat,
                                  int target_idx,
                                  uint64_t legal_pmask,
                                  uint64_t legal_fmask,
                                  std::vector<double>& out_mix_logpi,
                                  std::vector<float>& out_p_logits_m,
                                  std::vector<float>& out_f_logits_m) const
    {
        const int d = ms_d_model_;
        const int h_dim = ms_hidden_dim_;
        const int M = ms_mix_components_;
        const int stride = d + 4;
        const int p_max = entity_max_planets_;
        const int f_side = entity_max_fleets_per_side_;
        assert(d > 0 && d <= 256 && h_dim > 0 && h_dim <= 256 && M >= 1 && M <= 16);
        assert(target_idx >= 0 && target_idx < p_max);

        out_p_logits_m.assign(static_cast<size_t>(M * p_max), 0.0f);
        out_f_logits_m.assign(static_cast<size_t>(M * f_side), 0.0f);
        out_mix_logpi.assign(static_cast<size_t>(M), 0.0);

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (avx2FmaEnabled() && d > 0 && d <= 256 && h_dim > 0 && h_dim <= 256 && M >= 1 && M <= 16 &&
            ms_h_pad_ > 0 && ms_h_pad_ <= 256 && !ms_sel_tgt_w_T_.empty()) {
            evalMultiselectMixLogitsCoreAVX2(
                ms_feat.data(), d, h_dim, ms_h_pad_, M, stride, p_max, f_side,
                target_idx, legal_pmask, legal_fmask,
                ms_mix_p_w_T_.empty() ? nullptr : ms_mix_p_w_T_.data(),
                ms_mix_g_w_T_.empty() ? nullptr : ms_mix_g_w_T_.data(),
                ms_mix_g_b_pad_.empty() ? nullptr : ms_mix_g_b_pad_.data(),
                ms_mix_out_w_.empty() ? nullptr : ms_mix_out_w_.data(),
                ms_mix_out_b_.empty() ? nullptr : ms_mix_out_b_.data(),
                ms_sel_tgt_w_T_.data(), ms_sel_tgt_b_pad_.data(),
                ms_sel_own_w_T_.data(), ms_sel_prod_w_T_.data(),
                ms_sel_extra_w_T_.data(),
                ms_sel_out_w_.data(),
                ms_sel_out_w_T4_.empty() ? nullptr : ms_sel_out_w_T4_.data(),
                ms_sel_out_b_.data(), ms_sel_fleet_bias_vec_.data(),
                out_mix_logpi.data(), out_p_logits_m.data(), out_f_logits_m.data());
            return;
        }
#endif
        evalMultiselectMixLogitsScalar(
            ms_feat.data(), d, h_dim, M, stride, p_max, f_side,
            target_idx, legal_pmask, legal_fmask,
            out_mix_logpi.data(), out_p_logits_m.data(), out_f_logits_m.data());
    }

    void evalMultiselectPctLogits(FloatView ms_feat,
                                  int target_idx,
                                  uint64_t planet_mask,
                                  std::vector<float>& out_logits) const
    {
        const int d = ms_d_model_;
        const int h_dim = ms_hidden_dim_;
        const int stride = d + 4;
        const int p_max = entity_max_planets_;
        const int num_pcts = num_send_pcts_;
        assert(d > 0 && d <= 256 && h_dim > 0 && h_dim <= 256);
        assert(target_idx >= 0 && target_idx < p_max);

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (avx2FmaEnabled() && d > 0 && d <= 256 && h_dim > 0 && h_dim <= 256 &&
            ms_h_pad_ > 0 && ms_h_pad_ <= 256 && num_pcts > 0 && ms_pct_pad_ > 0 && ms_pct_pad_ <= 64 &&
            !ms_pct_glob_w_T_.empty()) {
            out_logits.resize(static_cast<size_t>(num_pcts));
            evalMultiselectPctLogitsCoreAVX2(
                ms_feat.data(), d, h_dim, ms_h_pad_, stride, p_max, num_pcts, ms_pct_pad_,
                target_idx, planet_mask,
                ms_pct_glob_w_T_.data(), ms_pct_tgt_w_T_.data(),
                ms_pct_sel_w_T_.data(), ms_pct_tgt_b_pad_.data(),
                ms_pct_out_w_T_.data(), ms_pct_out_b_pad_.data(),
                out_logits.data());
            return;
        }
#endif

        const float* base = ms_feat.data();
        const float* g_row = base;
        const float* t_row = base + static_cast<size_t>(1 + target_idx) * static_cast<size_t>(stride);

        float h_sel[256];
        for (int c = 0; c < d; ++c) { h_sel[c] = 0.0f; }
        int cnt = 0;
        const int p_limit = std::min(p_max, 64);
        for (int i = 0; i < p_limit; ++i) {
            if ((planet_mask & (1ULL << static_cast<unsigned>(i))) == 0ULL) { continue; }
            const float* p_row = base + static_cast<size_t>(1 + i) * static_cast<size_t>(stride);
            for (int c = 0; c < d; ++c) { h_sel[c] += p_row[c]; }
            ++cnt;
        }
        if (cnt > 1) {
            const float inv = 1.0f / static_cast<float>(cnt);
            for (int c = 0; c < d; ++c) { h_sel[c] *= inv; }
        }

        float hidden[256];
        for (int h = 0; h < h_dim; ++h) {
            const float* gw = ms_pct_glob_w_.data() + static_cast<size_t>(h) * static_cast<size_t>(d);
            const float* tw = ms_pct_tgt_w_.data() + static_cast<size_t>(h) * static_cast<size_t>(d);
            const float* sw = ms_pct_sel_w_.data() + static_cast<size_t>(h) * static_cast<size_t>(d);
            float acc = ms_pct_tgt_b_[static_cast<size_t>(h)];
            for (int c = 0; c < d; ++c) {
                acc += gw[c] * g_row[c] + tw[c] * t_row[c] + sw[c] * h_sel[c];
            }
            hidden[h] = (acc > 0.0f) ? acc : 0.0f;
        }

        out_logits.resize(static_cast<size_t>(num_pcts));
        for (int p = 0; p < num_pcts; ++p) {
            const float* ow = ms_pct_out_w_.data() + static_cast<size_t>(p) * static_cast<size_t>(h_dim);
            float acc = ms_pct_out_b_[static_cast<size_t>(p)];
            for (int h = 0; h < h_dim; ++h) { acc += ow[h] * hidden[h]; }
            out_logits[static_cast<size_t>(p)] = acc;
        }
    }

    void computePctGlobalProj(FloatView pct_feat, std::vector<float>& out_glob_proj) const
    {
        const int c_p = pct_feat_channels_;
        const int h_dim = pct_hidden_dim_;
        const int n_cells = getHiddenChannelHeight() * getHiddenChannelWidth();
        const int expected_ch = pct_is_entity_ ? (c_p + 4) : c_p;
        assert(static_cast<int>(pct_feat.size()) == expected_ch * n_cells);
        (void)expected_ch;

        std::vector<float> g(static_cast<size_t>(2 * c_p), 0.0f);
        if (pct_is_entity_) {
            const float* valid_plane = pct_feat.data() + static_cast<size_t>(c_p) * static_cast<size_t>(n_cells);
            int valid_cnt = 0;
            for (int i = 0; i < n_cells; ++i) {
                if (valid_plane[i] > 0.5f) { ++valid_cnt; }
            }
            const float inv_n = 1.0f / static_cast<float>(std::max(1, valid_cnt));
            for (int c = 0; c < c_p; ++c) {
                const float* plane = pct_feat.data() + static_cast<size_t>(c) * static_cast<size_t>(n_cells);
                float sum = 0.0f;
                float mx = -std::numeric_limits<float>::infinity();
                for (int i = 0; i < n_cells; ++i) {
                    if (valid_plane[i] > 0.5f) {
                        const float v = plane[i];
                        sum += v;
                        if (v > mx) { mx = v; }
                    }
                }
                g[c] = sum * inv_n;
                g[c_p + c] = (valid_cnt > 0) ? mx : 0.0f;
            }
        } else {
            const float inv_n = 1.0f / static_cast<float>(n_cells);
            for (int c = 0; c < c_p; ++c) {
                const float* plane = pct_feat.data() + static_cast<size_t>(c) * static_cast<size_t>(n_cells);
                float sum = 0.0f;
                float mx = -std::numeric_limits<float>::infinity();
                for (int i = 0; i < n_cells; ++i) {
                    const float v = plane[i];
                    sum += v;
                    if (v > mx) { mx = v; }
                }
                g[c] = sum * inv_n;
                g[c_p + c] = mx;
            }
        }

        out_glob_proj.resize(static_cast<size_t>(h_dim));
        const int g_dim = 2 * c_p;
        for (int j = 0; j < h_dim; ++j) {
            const float* wrow = pct_glob_w_.data() + static_cast<size_t>(j) * static_cast<size_t>(g_dim);
            float acc = pct_glob_b_[j];
            for (int k = 0; k < g_dim; ++k) { acc += wrow[k] * g[k]; }
            out_glob_proj[j] = acc;
        }
    }

    void evalPctLogits(FloatView pct_feat,
                       const std::vector<float>& glob_proj,
                       int rot_src_cell,
                       int rot_dst_cell,
                       std::vector<float>& out_logits) const
    {
        const int c_p = pct_feat_channels_;
        const int h_dim = pct_hidden_dim_;
        const int grid_h = getHiddenChannelHeight();
        const int grid_w = getHiddenChannelWidth();
        const int n_cells = grid_h * grid_w;
        const int num_pcts = num_send_pcts_;

        // Small stack scratch for typical C_p<=128, H<=256
        float p_src[128];
        float p_dst[128];
        float hidden[256];
        assert(c_p <= 128 && h_dim <= 256);
        const float* base_ptr = pct_feat.data();
        for (int c = 0; c < c_p; ++c) {
            const float* plane = base_ptr + static_cast<size_t>(c) * static_cast<size_t>(n_cells);
            p_src[c] = plane[rot_src_cell];
            p_dst[c] = plane[rot_dst_cell];
        }

        if (pct_is_entity_) {
            const float* x_plane = base_ptr + static_cast<size_t>(c_p + 1) * static_cast<size_t>(n_cells);
            const float* y_plane = base_ptr + static_cast<size_t>(c_p + 2) * static_cast<size_t>(n_cells);
            const float* r_plane = base_ptr + static_cast<size_t>(c_p + 3) * static_cast<size_t>(n_cells);
            const float dx = x_plane[rot_dst_cell] - x_plane[rot_src_cell];
            const float dy = y_plane[rot_dst_cell] - y_plane[rot_src_cell];
            const float dist = std::sqrt(dx * dx + dy * dy + 1e-12f);
            const float flight_sec = std::max(0.0f, 4.0f * dist - r_plane[rot_src_cell] - r_plane[rot_dst_cell]);
            const float e0 = std::log1p(flight_sec) / 3.0f;
            const float e1 = 1.0f / (1.0f + 0.5f * flight_sec);

            for (int j = 0; j < h_dim; ++j) {
                const float* sw = pct_src_w_.data() + static_cast<size_t>(j) * static_cast<size_t>(c_p);
                const float* dw = pct_dst_w_.data() + static_cast<size_t>(j) * static_cast<size_t>(c_p);
                float acc = glob_proj[j] + pct_edge_w_[static_cast<size_t>(2 * j)] * e0 + pct_edge_w_[static_cast<size_t>(2 * j + 1)] * e1;
                for (int c = 0; c < c_p; ++c) {
                    acc += sw[c] * p_src[c] + dw[c] * p_dst[c];
                }
                hidden[j] = (acc > 0.0f) ? acc : 0.0f;
            }
        } else {
            const int dy = std::abs((rot_src_cell / grid_w) - (rot_dst_cell / grid_w));
            const int dx = std::abs((rot_src_cell % grid_w) - (rot_dst_cell % grid_w));
            const int rel_off = dy * grid_w + dx;

            for (int j = 0; j < h_dim; ++j) {
                const float* sw = pct_src_w_.data() + static_cast<size_t>(j) * static_cast<size_t>(c_p);
                const float* dw = pct_dst_w_.data() + static_cast<size_t>(j) * static_cast<size_t>(c_p);
                float acc = glob_proj[j] + pct_rel_embed_[static_cast<size_t>(j) * static_cast<size_t>(n_cells) + static_cast<size_t>(rel_off)];
                for (int c = 0; c < c_p; ++c) {
                    acc += sw[c] * p_src[c] + dw[c] * p_dst[c];
                }
                hidden[j] = (acc > 0.0f) ? acc : 0.0f;
            }
        }

        out_logits.resize(static_cast<size_t>(num_pcts));
        for (int p = 0; p < num_pcts; ++p) {
            const float* ow = pct_out_w_.data() + static_cast<size_t>(p) * static_cast<size_t>(h_dim);
            float acc = pct_out_b_[p];
            for (int j = 0; j < h_dim; ++j) { acc += ow[j] * hidden[j]; }
            out_logits[p] = acc;
        }
    }

    std::string toString() const override
    {
        std::ostringstream oss;
        oss << Network::toString();
        if (ort_enabled_) {
            oss << "Inference backend: ONNX Runtime CPU (" << ort_fleet_path_
                << (ort_nofleet_path_.empty() ? ", nofleet=LibTorch-fallback" : (", nofleet=" + ort_nofleet_path_))
                << ")" << std::endl;
        }
        return oss.str();
    }

    virtual int pushBack(std::vector<float> features)
    {
        assert(static_cast<int>(features.size()) == feature_size_);
        assert(batch_size_ < kReserved_batch_size);

        int index;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            index = batch_size_++;
            if (index >= input_capacity_) {
                overflow_inputs_.resize(index - input_capacity_ + 1);
            }
        }
        if (index < input_capacity_) {
            std::memcpy(input_data_ptr_ + static_cast<size_t>(index) * static_cast<size_t>(feature_size_),
                        features.data(),
                        static_cast<size_t>(feature_size_) * sizeof(float));
        } else {
            std::lock_guard<std::mutex> lock(mutex_);
            overflow_inputs_[index - input_capacity_] =
                torch::from_blob(features.data(), {1, getNumInputChannels(), getInputChannelHeight(), getInputChannelWidth()}).clone();
        }
        return index;
    }

    virtual std::vector<std::shared_ptr<NetworkOutput>> forward(bool need_policy = true)
    {
        assert(batch_size_ > 0);
        c10::InferenceMode guard;
        const bool is_cuda = getDevice().is_cuda();
        const bool use_pinned = is_cuda && pinnedTransferEnabled();
        const bool use_zero_sync = has_forward_with_counts_ &&
                                   (config::nn_entity_slice_mode == "exact" || config::nn_entity_slice_mode == "bucket");
        const bool need_entity_counts = use_zero_sync || ort_enabled_;
        int p_act = 1;
        int f_own_act = 0;
        int f_ene_act = 0;
        if (need_entity_counts) {
            for (int b = 0; b < batch_size_; ++b) {
                const float* ch0 = (b < input_capacity_)
                                       ? (input_data_ptr_ + static_cast<size_t>(b) * static_cast<size_t>(feature_size_))
                                       : overflow_inputs_[b - input_capacity_].data_ptr<float>();
                for (int i = entity_max_planets_ - 1; i >= p_act; --i) {
                    if (ch0[i] > 0.5f) {
                        p_act = i + 1;
                        break;
                    }
                }
                const float* own_ptr = ch0 + entity_max_planets_;
                for (int i = entity_max_fleets_per_side_ - 1; i >= f_own_act; --i) {
                    if (own_ptr[i] > 0.5f) {
                        f_own_act = i + 1;
                        break;
                    }
                }
                const float* ene_ptr = own_ptr + entity_max_fleets_per_side_;
                for (int i = entity_max_fleets_per_side_ - 1; i >= f_ene_act; --i) {
                    if (ene_ptr[i] > 0.5f) {
                        f_ene_act = i + 1;
                        break;
                    }
                }
            }
#ifdef MINIZERO_USE_ONNXRUNTIME
            if (ort_enabled_) {
                const int f_act = f_own_act + f_ene_act;
                Ort::Session* active_sess = (f_act > 0) ? ort_session_fleet_.get() : ort_session_nofleet_.get();
                if (active_sess != nullptr) {
                    return forwardOrt(need_policy, active_sess, p_act, f_own_act, f_ene_act);
                }
            }
#endif
            if (config::nn_entity_slice_mode == "bucket") {
                p_act = bucketEntityP(p_act, entity_max_planets_);
                f_own_act = bucketEntityF(f_own_act, entity_max_fleets_per_side_);
                f_ene_act = bucketEntityF(f_ene_act, entity_max_fleets_per_side_);
            }
        }

        // Acquire reusable pinned host output container outside the GPU lock (no CUDA calls here)
        auto buffers = acquireOutputBuffers(use_pinned);
        const int policy_size = getPairActionSize();
        const int discrete_value_size = getDiscreteValueSize();
        const size_t pct_feat_stride = hasPctHead()
                                           ? (static_cast<size_t>(pct_is_entity_ ? (pct_feat_channels_ + 4) : pct_feat_channels_) *
                                              static_cast<size_t>(getHiddenChannelHeight()) *
                                              static_cast<size_t>(getHiddenChannelWidth()))
                                           : 0;
        const size_t ms_feat_stride = isMultiselect()
                                          ? (static_cast<size_t>(1 + entity_max_planets_ + entity_max_fleets_per_side_) *
                                             static_cast<size_t>(ms_d_model_ + 4))
                                          : 0;

        auto copy_to_host = [&](const torch::Tensor& src_tensor,
                                torch::Tensor& dst_view,
                                torch::Tensor& dst_cap,
                                int64_t per_sample_numel) {
            if (!use_pinned) {
                dst_view = src_tensor.to(torch::kFloat32).to(at::kCPU).contiguous();
                return;
            }
            torch::Tensor src = (src_tensor.scalar_type() == torch::kFloat32) ? src_tensor : src_tensor.to(torch::kFloat32);
            if (!src.is_contiguous()) {
                src = src.contiguous();
            }
            const int64_t need = src.numel();
            if (!dst_cap.defined() || dst_cap.numel() < need || !dst_cap.is_pinned()) {
                const int64_t cap = std::max<int64_t>(need, per_sample_numel * static_cast<int64_t>(input_capacity_));
                dst_cap = torch::empty(
                    {cap},
                    torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU).pinned_memory(true));
            }
            dst_view = dst_cap.narrow(0, 0, need).view(src.sizes());
            dst_view.copy_(src, /*non_blocking=*/true);
        };

        const int batch_bucket = bucketBatchSize(batch_size_);
#if MINIZERO_HAVE_CUDA_GRAPHS
        const CudaGraphKey cg_key{batch_bucket, p_act, f_own_act, f_ene_act};
        bool use_cg_for_call = is_cuda && use_zero_sync && cuda_graphs_enabled_ &&
                               (batch_size_ >= cg_min_batch_) && (batch_bucket <= cg_max_batch_) &&
                               !cg_capture_failed_;
        if (use_cg_for_call &&
            cg_cache_.find(cg_key) == cg_cache_.end() &&
            static_cast<int>(cg_cache_.size()) >= cg_max_graphs_) {
            use_cg_for_call = false;
        }
#else
        const bool use_cg_for_call = false;
#endif

        // Pad tail rows on host with valid row 0 so a single contiguous H2D copy covers batch_bucket
        // without altering p_act / f_own_act / f_ene_act or introducing all-zero entity rows.
        const bool host_padded_for_cg = use_cg_for_call && overflow_inputs_.empty() && (batch_bucket <= input_capacity_);
        if (host_padded_for_cg && batch_size_ < batch_bucket) {
            const size_t row_bytes = static_cast<size_t>(feature_size_) * sizeof(float);
            const float* row0 = input_data_ptr_;
            for (int r = batch_size_; r < batch_bucket; ++r) {
                std::memcpy(input_data_ptr_ + static_cast<size_t>(r) * static_cast<size_t>(feature_size_), row0, row_bytes);
            }
        }

        const float* pct_feat_ptr = nullptr;
        const float* ms_feat_ptr = nullptr;

        // Acquire cross-process GPU execution lock strictly around H2D + forward + D2H + single sync
        ScopedGpuProcessLock gpu_lock(getDevice());
#if MINIZERO_HAVE_CUDA_GRAPHS
        std::optional<c10::cuda::CUDAGuard> dev_guard;
        if (is_cuda) {
            dev_guard.emplace(getDevice().index());
        }
#endif
        bool cg_done = false;
#if MINIZERO_HAVE_CUDA_GRAPHS
        if (use_cg_for_call) {
            const c10::DeviceIndex dev_idx = getDevice().index();
            bool cg_abort = false;
            try {
                if (!cg_stream_.has_value()) {
                    cg_stream_.emplace(at::cuda::getStreamFromPool(/*isHighPriority=*/false, dev_idx));
                }
                if (!cg_has_pool_) {
                    cg_pool_ = at::cuda::graph_pool_handle();
                    cg_has_pool_ = true;
                }
                at::cuda::CUDAStreamGuard stream_guard(*cg_stream_);

                std::shared_ptr<CudaGraphIOBuffers>& io = cg_io_by_batch_[batch_bucket];
                if (!io) {
                    io = std::make_shared<CudaGraphIOBuffers>();
                    io->static_in = torch::empty(
                        {batch_bucket, getNumInputChannels(), getInputChannelHeight(), getInputChannelWidth()},
                        torch::TensorOptions().dtype(torch::kFloat32).device(getDevice()));
                }

                if (host_padded_for_cg) {
                    if (use_pinned && pinned_input_.defined()) {
                        io->static_in.copy_(pinned_input_.narrow(0, 0, batch_bucket), /*non_blocking=*/true);
                    } else {
                        io->static_in.copy_(torch::from_blob(
                            input_data_ptr_,
                            {batch_bucket, getNumInputChannels(), getInputChannelHeight(), getInputChannelWidth()},
                            torch::kFloat32));
                    }
                } else {
                    torch::Tensor host_src;
                    if (overflow_inputs_.empty()) {
                        host_src = (use_pinned && pinned_input_.defined())
                                       ? pinned_input_.narrow(0, 0, batch_size_)
                                       : torch::from_blob(
                                             input_data_ptr_,
                                             {batch_size_, getNumInputChannels(), getInputChannelHeight(), getInputChannelWidth()},
                                             torch::kFloat32);
                    } else {
                        torch::Tensor base = (use_pinned && pinned_input_.defined())
                                                 ? pinned_input_.narrow(0, 0, input_capacity_)
                                                 : torch::from_blob(
                                                       input_data_ptr_,
                                                       {input_capacity_, getNumInputChannels(), getInputChannelHeight(), getInputChannelWidth()},
                                                       torch::kFloat32);
                        std::vector<torch::Tensor> parts;
                        parts.reserve(1 + overflow_inputs_.size());
                        parts.push_back(base);
                        parts.insert(parts.end(), overflow_inputs_.begin(), overflow_inputs_.end());
                        host_src = torch::cat(parts);
                    }
                    io->static_in.narrow(0, 0, batch_size_).copy_(host_src, /*non_blocking=*/use_pinned && host_src.is_pinned());
                    if (batch_size_ < batch_bucket) {
                        io->static_in.narrow(0, batch_size_, batch_bucket - batch_size_)
                            .copy_(io->static_in.narrow(0, 0, 1).expand(
                                {batch_bucket - batch_size_, getNumInputChannels(), getInputChannelHeight(), getInputChannelWidth()}));
                    }
                }

                auto it = cg_cache_.find(cg_key);
                if (it != cg_cache_.end()) {
                    it->second->graph->replay();
                } else {
                    auto run_model_once = [&]() {
                        torch::Tensor model_in = (precision_mode_ == SpPrecisionMode::kBF16Pure)
                                                     ? io->static_in.to(torch::kBFloat16)
                                                     : io->static_in;
                        return network_.get_method("forward_with_counts")(
                                           std::vector<torch::jit::IValue>{model_in, p_act, f_own_act, f_ene_act})
                            .toGenericDict();
                    };

                    // Warm up on non-default capture stream (cuBLAS/SDPA workspaces + TorchScript ProfilingExecutor)
                    torch::cuda::synchronize(dev_idx);
                    {
                        auto warm_out = run_model_once();
                        for (int w = 1; w < 3; ++w) {
                            warm_out = run_model_once();
                        }

                        // Allocate static outputs once per batch_bucket; never reallocate in-place (prevents UAF in earlier graphs).
                        auto ensure_static_out = [&](torch::Tensor& dst, const torch::Tensor& sample, const char* name) {
                            if (!dst.defined()) {
                                dst = torch::empty(sample.sizes(), torch::TensorOptions().dtype(torch::kFloat32).device(getDevice()));
                            } else if (dst.sizes() != sample.sizes() || dst.scalar_type() != torch::kFloat32) {
                                throw std::runtime_error(std::string("CUDA Graph static output shape/dtype mismatch for ") + name);
                            }
                        };
                        ensure_static_out(io->static_policy, warm_out.at("policy").toTensor(), "policy");
                        ensure_static_out(io->static_policy_logit, warm_out.at("policy_logit").toTensor(), "policy_logit");
                        ensure_static_out(io->static_value, warm_out.at("value").toTensor(), "value");
                        if (hasPctHead()) {
                            ensure_static_out(io->static_pct_feat, warm_out.at("pct_feat").toTensor(), "pct_feat");
                        }
                        if (isMultiselect()) {
                            ensure_static_out(io->static_ms_feat, warm_out.at("ms_feat").toTensor(), "ms_feat");
                        }
                    }
                    cg_stream_->synchronize();

                    auto entry = std::make_shared<CudaGraphEntry>();
                    entry->graph = std::make_unique<at::cuda::CUDAGraph>();
                    entry->io = io;
                    bool in_capture = false;
                    try {
                        entry->graph->capture_begin(cg_pool_, cudaStreamCaptureModeThreadLocal);
                        in_capture = true;
                        {
                            auto cap_out = run_model_once();
                            io->static_policy.copy_(cap_out.at("policy").toTensor());
                            io->static_policy_logit.copy_(cap_out.at("policy_logit").toTensor());
                            io->static_value.copy_(cap_out.at("value").toTensor());
                            if (hasPctHead()) { io->static_pct_feat.copy_(cap_out.at("pct_feat").toTensor()); }
                            if (isMultiselect()) { io->static_ms_feat.copy_(cap_out.at("ms_feat").toTensor()); }
                        } // release all pool-allocated intermediates BEFORE capture_end()
                        in_capture = false;
                        entry->graph->capture_end();
                        entry->graph->replay();
                    } catch (...) {
                        if (in_capture) {
                            try {
                                entry->graph->capture_end();
                            } catch (...) {
                            }
                        }
                        try {
                            entry->graph->reset();
                        } catch (...) {
                        }
                        throw;
                    }
                    cg_cache_.emplace(cg_key, std::move(entry));
                }

                if (need_policy) {
                    copy_to_host(io->static_policy.narrow(0, 0, batch_size_), buffers->policy, buffers->policy_cap, policy_size);
                    assert(buffers->policy.numel() == batch_size_ * policy_size);
                }
                copy_to_host(io->static_policy_logit.narrow(0, 0, batch_size_), buffers->policy_logits, buffers->policy_logits_cap, policy_size);
                copy_to_host(io->static_value.narrow(0, 0, batch_size_), buffers->value, buffers->value_cap, discrete_value_size);
                assert(buffers->policy_logits.numel() == batch_size_ * policy_size);
                assert(buffers->value.numel() == batch_size_ * discrete_value_size);

                if (hasPctHead()) {
                    copy_to_host(io->static_pct_feat.narrow(0, 0, batch_size_), buffers->pct_feat, buffers->pct_feat_cap, static_cast<int64_t>(pct_feat_stride));
                    assert(buffers->pct_feat.numel() == static_cast<int64_t>(batch_size_) * static_cast<int64_t>(pct_feat_stride));
                    pct_feat_ptr = buffers->pct_feat.data_ptr<float>();
                }
                if (isMultiselect()) {
                    copy_to_host(io->static_ms_feat.narrow(0, 0, batch_size_), buffers->ms_feat, buffers->ms_feat_cap, static_cast<int64_t>(ms_feat_stride));
                    assert(buffers->ms_feat.numel() == static_cast<int64_t>(batch_size_) * static_cast<int64_t>(ms_feat_stride));
                    ms_feat_ptr = buffers->ms_feat.data_ptr<float>();
                }
                cg_done = true;
            } catch (const std::exception& e) {
                cg_abort = true;
                std::cerr << "[AlphaZeroNetwork] Warning: CUDA Graph execution failed (falling back to eager): "
                          << e.what() << std::endl;
            } catch (...) {
                cg_abort = true;
                std::cerr << "[AlphaZeroNetwork] Warning: CUDA Graph execution failed with unknown exception (falling back to eager)."
                          << std::endl;
            }
            if (cg_abort) {
                // Ensure capture stream is exited cleanly and free all dead graph pools/IO buffers before eager fallback.
                if (cg_stream_.has_value()) {
                    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(cg_stream_->stream(), &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
                        cudaGraph_t leaked = nullptr;
                        if (cudaStreamEndCapture(cg_stream_->stream(), &leaked) == cudaSuccess && leaked) {
                            cudaGraphDestroy(leaked);
                        }
                    }
                }
                (void)cudaGetLastError();
                cg_capture_failed_ = true;
                clearCudaGraphs();
                pct_feat_ptr = nullptr;
                ms_feat_ptr = nullptr;
            }
        }
#endif
        if (!cg_done) {
            torch::Tensor batch_input;
            if (overflow_inputs_.empty()) {
                if (use_pinned && pinned_input_.defined()) {
                    batch_input = pinned_input_.narrow(0, 0, batch_size_).to(getDevice(), /*non_blocking=*/true);
                } else {
                    batch_input = torch::from_blob(
                                      input_data_ptr_,
                                      {batch_size_, getNumInputChannels(), getInputChannelHeight(), getInputChannelWidth()},
                                      torch::kFloat32)
                                      .to(getDevice());
                }
            } else {
                torch::Tensor base = (use_pinned && pinned_input_.defined())
                                         ? pinned_input_.narrow(0, 0, input_capacity_)
                                         : torch::from_blob(
                                               input_data_ptr_,
                                               {input_capacity_, getNumInputChannels(), getInputChannelHeight(), getInputChannelWidth()},
                                               torch::kFloat32);
                std::vector<torch::Tensor> parts;
                parts.reserve(1 + overflow_inputs_.size());
                parts.push_back(base);
                parts.insert(parts.end(), overflow_inputs_.begin(), overflow_inputs_.end());
                batch_input = torch::cat(parts).to(getDevice());
            }
            if (precision_mode_ == SpPrecisionMode::kBF16Pure) {
                batch_input = batch_input.to(torch::kBFloat16);
            }

            c10::Dict<torch::jit::IValue, torch::jit::IValue> forward_result = [&]() {
                if (use_zero_sync) {
                    return network_.get_method("forward_with_counts")(
                                       std::vector<torch::jit::IValue>{batch_input, p_act, f_own_act, f_ene_act})
                        .toGenericDict();
                }
                return network_.forward(std::vector<torch::jit::IValue>{batch_input}).toGenericDict();
            }();

            if (need_policy) {
                copy_to_host(forward_result.at("policy").toTensor(), buffers->policy, buffers->policy_cap, policy_size);
                assert(buffers->policy.numel() == batch_size_ * policy_size);
            }
            copy_to_host(forward_result.at("policy_logit").toTensor(), buffers->policy_logits, buffers->policy_logits_cap, policy_size);
            copy_to_host(forward_result.at("value").toTensor(), buffers->value, buffers->value_cap, discrete_value_size);
            assert(buffers->policy_logits.numel() == batch_size_ * policy_size);
            assert(buffers->value.numel() == batch_size_ * discrete_value_size);

            if (hasPctHead()) {
                copy_to_host(forward_result.at("pct_feat").toTensor(), buffers->pct_feat, buffers->pct_feat_cap, static_cast<int64_t>(pct_feat_stride));
                assert(buffers->pct_feat.numel() == static_cast<int64_t>(batch_size_) * static_cast<int64_t>(pct_feat_stride));
                pct_feat_ptr = buffers->pct_feat.data_ptr<float>();
            }
            if (isMultiselect()) {
                copy_to_host(forward_result.at("ms_feat").toTensor(), buffers->ms_feat, buffers->ms_feat_cap, static_cast<int64_t>(ms_feat_stride));
                assert(buffers->ms_feat.numel() == static_cast<int64_t>(batch_size_) * static_cast<int64_t>(ms_feat_stride));
                ms_feat_ptr = buffers->ms_feat.data_ptr<float>();
            }
        }
        const bool synced = gpu_lock.release();
        if (use_pinned && !synced) {
            torch::cuda::synchronize(getDevice().index());
        }

        const float* policy_ptr = need_policy ? buffers->policy.data_ptr<float>() : nullptr;
        const float* logits_ptr = buffers->policy_logits.data_ptr<float>();
        const float* value_ptr = buffers->value.data_ptr<float>();
        std::vector<std::shared_ptr<NetworkOutput>> network_outputs;
        network_outputs.reserve(batch_size_);
        for (int i = 0; i < batch_size_; ++i) {
            float val = 0.0f;
            if (discrete_value_size == 1) {
                val = value_ptr[i];
            } else {
                int start_value = -discrete_value_size / 2;
                val = std::accumulate(value_ptr + i * discrete_value_size,
                                      value_ptr + (i + 1) * discrete_value_size,
                                      0.0f,
                                      [&start_value](const float& sum, const float& value) { return sum + value * start_value++; });
                val = utils::invertValue(val);
            }
            FloatView policy_view = need_policy
                                        ? FloatView(policy_ptr + static_cast<size_t>(i) * static_cast<size_t>(policy_size), static_cast<size_t>(policy_size))
                                        : FloatView();
            FloatView logits_view(logits_ptr + static_cast<size_t>(i) * static_cast<size_t>(policy_size), static_cast<size_t>(policy_size));
            FloatView pct_view = pct_feat_ptr
                                     ? FloatView(pct_feat_ptr + static_cast<size_t>(i) * pct_feat_stride, pct_feat_stride)
                                     : FloatView();
            FloatView ms_view = ms_feat_ptr
                                    ? FloatView(ms_feat_ptr + static_cast<size_t>(i) * ms_feat_stride, ms_feat_stride)
                                    : FloatView();
            network_outputs.emplace_back(std::make_shared<AlphaZeroNetworkOutput>(val, policy_view, logits_view, buffers, pct_view, ms_view));
        }

        clear();
        return network_outputs;
    }

    inline int getBatchSize() const { return batch_size_; }

protected:
    static bool isEnvFlagTrue(const char* name)
    {
        const char* v = std::getenv(name);
        if (!v || !v[0]) { return false; }
        std::string s(v);
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return (s == "1" || s == "true" || s == "yes" || s == "on");
    }

    static std::string deriveSiblingOnnxPath(const std::string& pt_path)
    {
        if (pt_path.size() >= 3 && pt_path.compare(pt_path.size() - 3, 3, ".pt") == 0) {
            return pt_path.substr(0, pt_path.size() - 3) + ".onnx";
        }
        return pt_path + ".onnx";
    }

    static std::string deriveNofleetOnnxPath(const std::string& onnx_path)
    {
        if (onnx_path.size() >= 5 && onnx_path.compare(onnx_path.size() - 5, 5, ".onnx") == 0) {
            return onnx_path.substr(0, onnx_path.size() - 5) + ".nofleet.onnx";
        }
        return onnx_path + ".nofleet.onnx";
    }

    static void softmaxRow(const float* logits, float* probs, int n)
    {
        if (n <= 0) { return; }
        float max_v = logits[0];
        for (int i = 1; i < n; ++i) {
            if (logits[i] > max_v) { max_v = logits[i]; }
        }
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            const float e = std::exp(logits[i] - max_v);
            probs[i] = e;
            sum += static_cast<double>(e);
        }
        const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : (1.0f / static_cast<float>(n));
        for (int i = 0; i < n; ++i) { probs[i] *= inv; }
    }

    void resetOrtState()
    {
        ort_enabled_ = false;
        ort_has_redirect_ = false;
        ort_f_in_ch_ = 20;
        ort_fleet_path_.clear();
        ort_nofleet_path_.clear();
        ort_fleet_out_names_.clear();
        ort_nofleet_out_names_.clear();
#ifdef MINIZERO_USE_ONNXRUNTIME
        ort_session_fleet_.reset();
        ort_session_nofleet_.reset();
#endif
    }

#ifdef MINIZERO_USE_ONNXRUNTIME
    static Ort::Env& getOrtEnv()
    {
        // Immortal singleton avoids static destruction-order UAF with Ort::Session / ORT internals on process exit.
        static Ort::Env* env = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "minizero_galcon");
        return *env;
    }

    static std::vector<std::string> getSessionInputNames(const Ort::Session& sess)
    {
        Ort::AllocatorWithDefaultOptions alloc;
        const size_t n = sess.GetInputCount();
        std::vector<std::string> names;
        names.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            auto ptr = sess.GetInputNameAllocated(i, alloc);
            names.emplace_back(ptr.get());
        }
        return names;
    }

    static std::vector<std::string> getSessionOutputNames(const Ort::Session& sess)
    {
        Ort::AllocatorWithDefaultOptions alloc;
        const size_t n = sess.GetOutputCount();
        std::vector<std::string> names;
        names.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            auto ptr = sess.GetOutputNameAllocated(i, alloc);
            names.emplace_back(ptr.get());
        }
        return names;
    }

    static void validateTensorTypeInfo(
        const Ort::TypeInfo& ti,
        const char* kind,
        const std::string& name,
        const std::vector<int64_t>& expected_dims)
    {
        if (ti.GetONNXType() != ONNX_TYPE_TENSOR) {
            throw std::runtime_error(std::string("ONNX ") + kind + " '" + name + "' is not a tensor");
        }
        const auto tsi = ti.GetTensorTypeAndShapeInfo();
        if (tsi.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::runtime_error(std::string("ONNX ") + kind + " '" + name + "' is not float32");
        }
        const auto shape = tsi.GetShape();
        if (shape.size() != expected_dims.size()) {
            throw std::runtime_error(std::string("ONNX ") + kind + " '" + name + "' rank mismatch");
        }
        for (size_t i = 0; i < expected_dims.size(); ++i) {
            if (expected_dims[i] < 0) {
                if (shape[i] >= 0) {
                    throw std::runtime_error(std::string("ONNX ") + kind + " '" + name + "' expected dynamic axis " + std::to_string(i));
                }
            } else if (shape[i] != expected_dims[i]) {
                throw std::runtime_error(std::string("ONNX ") + kind + " '" + name + "' dim " + std::to_string(i) + " mismatch");
            }
        }
    }

    static void validateRuntimeOutputTensor(
        const Ort::Value& val,
        const std::string& name,
        std::initializer_list<int64_t> expected_dims)
    {
        if (!val.IsTensor()) {
            throw std::runtime_error("ONNX runtime output '" + name + "' is not a tensor");
        }
        const auto tsi = val.GetTensorTypeAndShapeInfo();
        if (tsi.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::runtime_error("ONNX runtime output '" + name + "' is not float32");
        }
        const auto shape = tsi.GetShape();
        if (shape.size() != expected_dims.size()) {
            throw std::runtime_error("ONNX runtime output '" + name + "' rank mismatch");
        }
        size_t expected_numel = 1;
        size_t idx = 0;
        for (int64_t d : expected_dims) {
            if (shape[idx] != d || d < 0) {
                throw std::runtime_error("ONNX runtime output '" + name + "' shape mismatch on axis " + std::to_string(idx));
            }
            expected_numel *= static_cast<size_t>(d);
            ++idx;
        }
        if (tsi.GetElementCount() != expected_numel) {
            throw std::runtime_error("ONNX runtime output '" + name + "' element count mismatch");
        }
    }

    void validateOrtSessionSchema(
        const Ort::Session& sess,
        bool with_fleets,
        int ent_ch,
        bool has_redirect,
        const std::vector<std::string>& exp_out_names,
        int& out_f_in_ch) const
    {
        const auto in_names = getSessionInputNames(sess);
        const std::vector<std::string> exp_in_names = with_fleets
                                                          ? std::vector<std::string>{"p_raw", "f_raw", "turn_sign"}
                                                          : std::vector<std::string>{"p_raw", "turn_sign"};
        if (in_names != exp_in_names) {
            throw std::runtime_error(with_fleets ? "Unexpected ONNX fleet input names" : "Unexpected ONNX nofleet input names");
        }
        validateTensorTypeInfo(sess.GetInputTypeInfo(0), "input", "p_raw", {-1, -1, ent_ch});
        if (with_fleets) {
            const auto f_ti = sess.GetInputTypeInfo(1);
            if (f_ti.GetONNXType() != ONNX_TYPE_TENSOR) {
                throw std::runtime_error("ONNX input 'f_raw' is not a tensor");
            }
            const auto f_tsi = f_ti.GetTensorTypeAndShapeInfo();
            if (f_tsi.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                throw std::runtime_error("ONNX input 'f_raw' is not float32");
            }
            const auto f_shape = f_tsi.GetShape();
            if (f_shape.size() != 3 || f_shape[0] >= 0 || f_shape[1] >= 0 || f_shape[2] < 20 || f_shape[2] > ent_ch) {
                throw std::runtime_error("ONNX input 'f_raw' shape/channel mismatch");
            }
            out_f_in_ch = static_cast<int>(f_shape[2]);
            validateTensorTypeInfo(sess.GetInputTypeInfo(2), "input", "turn_sign", {-1, 1});
        } else {
            validateTensorTypeInfo(sess.GetInputTypeInfo(1), "input", "turn_sign", {-1, 1});
        }

        const auto out_names = getSessionOutputNames(sess);
        if (out_names != exp_out_names) {
            throw std::runtime_error(with_fleets ? "ONNX fleet output names do not match .pt model schema"
                                                 : "ONNX nofleet output names do not match .pt model schema");
        }
        if (is_multiselect_) {
            validateTensorTypeInfo(sess.GetOutputTypeInfo(0), "output", "policy_logit_act", {-1, -1});
            validateTensorTypeInfo(sess.GetOutputTypeInfo(1), "output", "value", {-1, 1});
            validateTensorTypeInfo(sess.GetOutputTypeInfo(2), "output", "h_global", {-1, ms_d_model_});
            validateTensorTypeInfo(sess.GetOutputTypeInfo(3), "output", "h_p", {-1, -1, ms_d_model_});
            if (with_fleets) {
                validateTensorTypeInfo(sess.GetOutputTypeInfo(4), "output", "h_f", {-1, -1, ms_d_model_});
            }
        } else {
            validateTensorTypeInfo(sess.GetOutputTypeInfo(0), "output", "pass_logit", {-1, 1});
            validateTensorTypeInfo(sess.GetOutputTypeInfo(1), "output", "send_act", {-1, -1, -1});
            validateTensorTypeInfo(sess.GetOutputTypeInfo(2), "output", "value", {-1, 1});
            size_t next_idx = 3;
            if (with_fleets && has_redirect) {
                validateTensorTypeInfo(sess.GetOutputTypeInfo(next_idx++), "output", "redir_act", {-1, -1, -1});
            }
            if (hasPctHead()) {
                validateTensorTypeInfo(sess.GetOutputTypeInfo(next_idx++), "output", "p_pol", {-1, -1, pct_feat_channels_});
            }
        }
    }

    static bool checkOrRecordOrtOverridePairing(const std::string& override_path, const std::string& nn_file_name, std::string& out_initial_pt)
    {
        static std::mutex mtx;
        static std::unordered_map<std::string, std::string> pairing;
        std::lock_guard<std::mutex> lock(mtx);
        auto it = pairing.find(override_path);
        if (it == pairing.end()) {
            pairing.emplace(override_path, nn_file_name);
            out_initial_pt = nn_file_name;
            return true;
        }
        out_initial_pt = it->second;
        return (it->second == nn_file_name);
    }

    void tryLoadOrtSessions(const std::string& nn_file_name, int gpu_id)
    {
        if (gpu_id >= 0 || !has_forward_with_counts_ || isEnvFlagTrue("MINIZERO_DISABLE_ORT")) {
            return;
        }
        const int ent_ch = getNumInputChannels() - 2;
        if (ent_ch < 20 || getInputChannelWidth() != 1 || getDiscreteValueSize() != 1 ||
            entity_max_planets_ <= 0 || entity_max_fleets_per_side_ < 0) {
            return;
        }
        const bool has_redirect = (!is_multiselect_) &&
                                  (pair_action_size_ > 1 + entity_max_planets_ * entity_max_planets_);
        const int expected_policy_size = is_multiselect_
                                             ? (1 + entity_max_planets_)
                                             : (1 + entity_max_planets_ * entity_max_planets_ +
                                                (has_redirect ? entity_max_fleets_per_side_ * entity_max_planets_ : 0));
        if (getPairActionSize() != expected_policy_size) {
            return;
        }
        if (is_multiselect_ && ms_d_model_ <= 0) {
            return;
        }
        if (hasPctHead() && (!pct_is_entity_ || pct_feat_channels_ <= 0 ||
                             getHiddenChannelHeight() != entity_max_planets_ || getHiddenChannelWidth() != 1)) {
            return;
        }

        std::string fleet_path;
        bool explicit_override = false;
        if (const char* override_path = std::getenv("MINIZERO_ORT_MODEL"); override_path && override_path[0]) {
            const std::string ovr_str(override_path);
            std::string initial_pt;
            if (!ort_override_initial_pt_.empty() && ort_override_initial_pt_ != nn_file_name) {
                initial_pt = ort_override_initial_pt_;
                std::cerr << "[AlphaZeroNetwork] Warning: ignoring MINIZERO_ORT_MODEL='" << ovr_str
                          << "' on reload to different checkpoint '" << nn_file_name
                          << "' (originally paired with '" << initial_pt
                          << "') to prevent trunk/head weight mixing; checking sibling .onnx instead." << std::endl;
                fleet_path = deriveSiblingOnnxPath(nn_file_name);
            } else if (!checkOrRecordOrtOverridePairing(ovr_str, nn_file_name, initial_pt)) {
                std::cerr << "[AlphaZeroNetwork] Warning: ignoring MINIZERO_ORT_MODEL='" << ovr_str
                          << "' on reload to different checkpoint '" << nn_file_name
                          << "' (originally paired with '" << initial_pt
                          << "') to prevent trunk/head weight mixing; checking sibling .onnx instead." << std::endl;
                fleet_path = deriveSiblingOnnxPath(nn_file_name);
            } else {
                ort_override_initial_pt_ = nn_file_name;
                fleet_path = ovr_str;
                explicit_override = true;
            }
        } else {
            fleet_path = deriveSiblingOnnxPath(nn_file_name);
        }

        std::error_code ec;
        if (!std::filesystem::is_regular_file(fleet_path, ec)) {
            if (explicit_override) {
                std::cerr << "[AlphaZeroNetwork] Warning: MINIZERO_ORT_MODEL='" << fleet_path
                          << "' not found; falling back to LibTorch." << std::endl;
            }
            return;
        }
        std::string nofleet_path = deriveNofleetOnnxPath(fleet_path);
        const bool has_nofleet_file = std::filesystem::is_regular_file(nofleet_path, ec);

        std::string loading_path = fleet_path;
        try {
            Ort::SessionOptions opts;
            opts.SetIntraOpNumThreads(1);
            opts.SetInterOpNumThreads(1);
            opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            opts.EnableCpuMemArena();
            opts.EnableMemPattern();
            opts.AddConfigEntry("session.intra_op.allow_spinning", "0");

            std::vector<std::string> exp_fleet_out;
            std::vector<std::string> exp_nofleet_out;
            if (is_multiselect_) {
                exp_fleet_out = {"policy_logit_act", "value", "h_global", "h_p", "h_f"};
                exp_nofleet_out = {"policy_logit_act", "value", "h_global", "h_p"};
            } else {
                exp_fleet_out = {"pass_logit", "send_act", "value"};
                exp_nofleet_out = {"pass_logit", "send_act", "value"};
                if (has_redirect) {
                    exp_fleet_out.push_back("redir_act");
                }
                if (hasPctHead()) {
                    exp_fleet_out.push_back("p_pol");
                    exp_nofleet_out.push_back("p_pol");
                }
            }

            loading_path = fleet_path;
            auto sess_fleet = std::make_unique<Ort::Session>(getOrtEnv(), fleet_path.c_str(), opts);
            int f_in_ch = 20;
            validateOrtSessionSchema(*sess_fleet, /*with_fleets=*/true, ent_ch, has_redirect, exp_fleet_out, f_in_ch);

            std::unique_ptr<Ort::Session> sess_nofleet;
            if (has_nofleet_file) {
                loading_path = nofleet_path;
                sess_nofleet = std::make_unique<Ort::Session>(getOrtEnv(), nofleet_path.c_str(), opts);
                int unused_f_ch = 0;
                validateOrtSessionSchema(*sess_nofleet, /*with_fleets=*/false, ent_ch, has_redirect, exp_nofleet_out, unused_f_ch);
            }

            ort_mem_info_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            ort_session_fleet_ = std::move(sess_fleet);
            ort_session_nofleet_ = std::move(sess_nofleet);
            ort_fleet_path_ = fleet_path;
            ort_nofleet_path_ = has_nofleet_file ? nofleet_path : "";
            ort_fleet_out_names_ = std::move(exp_fleet_out);
            ort_nofleet_out_names_ = std::move(exp_nofleet_out);
            ort_has_redirect_ = has_redirect;
            ort_f_in_ch_ = f_in_ch;
            ort_enabled_ = true;

            if (isEnvFlagTrue("MINIZERO_ORT_VERBOSE")) {
                std::cerr << "[AlphaZeroNetwork] ONNX Runtime CPU enabled: " << ort_fleet_path_
                          << (ort_nofleet_path_.empty() ? " (no .nofleet.onnx; 0-fleet uses LibTorch)" : (" + " + ort_nofleet_path_))
                          << std::endl;
            }
        } catch (const std::exception& e) {
            std::cerr << "[AlphaZeroNetwork] Warning: failed to load ONNX Runtime model '" << loading_path
                      << "' (" << e.what() << "); falling back to LibTorch." << std::endl;
            resetOrtState();
        }
    }

    std::vector<std::shared_ptr<NetworkOutput>> forwardOrt(
        bool need_policy,
        Ort::Session* sess,
        int p_act,
        int f_own_act,
        int f_ene_act)
    {
        struct ClearGuard {
            AlphaZeroNetwork* self;
            ~ClearGuard() { self->clear(); }
        } clear_guard{this};

        const int bsz = batch_size_;
        const int c_in = getNumInputChannels();
        const int h_in = getInputChannelHeight();
        const int ent_ch = c_in - 2;
        const int p_max = entity_max_planets_;
        const int f_side = entity_max_fleets_per_side_;
        const int f_act = f_own_act + f_ene_act;
        const bool has_fleets = (f_act > 0);
        const int f_in_ch = ort_f_in_ch_;
        const int policy_size = getPairActionSize();
        const int discrete_value_size = getDiscreteValueSize();

        if (bsz <= 0 || p_act < 1 || p_act > p_max || f_own_act < 0 || f_own_act > f_side ||
            f_ene_act < 0 || f_ene_act > f_side || ent_ch < 20 || f_in_ch < 20 || f_in_ch > ent_ch) {
            throw std::runtime_error("Invalid ORT entity batch bounds");
        }

        // 1. Pack compact (p_raw[B, P_act, ent_ch], [f_raw[B, F_act, f_in_ch]], turn_sign[B, 1])
        ort_p_raw_.resize(static_cast<size_t>(bsz) * static_cast<size_t>(p_act) * static_cast<size_t>(ent_ch));
        ort_turn_sign_.resize(static_cast<size_t>(bsz));
        if (has_fleets) {
            ort_f_raw_.resize(static_cast<size_t>(bsz) * static_cast<size_t>(f_act) * static_cast<size_t>(f_in_ch));
        }

        auto get_sample_src = [&](int b) -> const float* {
            return (b < input_capacity_)
                       ? (input_data_ptr_ + static_cast<size_t>(b) * static_cast<size_t>(feature_size_))
                       : overflow_inputs_[b - input_capacity_].data_ptr<float>();
        };

        for (int b = 0; b < bsz; ++b) {
            const float* src = get_sample_src(b);
            ort_turn_sign_[static_cast<size_t>(b)] =
                src[static_cast<size_t>(c_in - 2) * static_cast<size_t>(h_in)] -
                src[static_cast<size_t>(c_in - 1) * static_cast<size_t>(h_in)];

            float* p_dst = ort_p_raw_.data() + static_cast<size_t>(b) * static_cast<size_t>(p_act) * static_cast<size_t>(ent_ch);
            for (int c = 0; c < ent_ch; ++c) {
                const float* c_ptr = src + static_cast<size_t>(c) * static_cast<size_t>(h_in);
                for (int p = 0; p < p_act; ++p) {
                    p_dst[static_cast<size_t>(p) * static_cast<size_t>(ent_ch) + static_cast<size_t>(c)] = c_ptr[p];
                }
            }

            if (has_fleets) {
                float* f_dst = ort_f_raw_.data() + static_cast<size_t>(b) * static_cast<size_t>(f_act) * static_cast<size_t>(f_in_ch);
                for (int c = 0; c < f_in_ch; ++c) {
                    const float* c_ptr = src + static_cast<size_t>(c) * static_cast<size_t>(h_in);
                    const float* own_ptr = c_ptr + p_max;
                    for (int s = 0; s < f_own_act; ++s) {
                        f_dst[static_cast<size_t>(s) * static_cast<size_t>(f_in_ch) + static_cast<size_t>(c)] = own_ptr[s];
                    }
                    const float* ene_ptr = own_ptr + f_side;
                    for (int e = 0; e < f_ene_act; ++e) {
                        f_dst[static_cast<size_t>(f_own_act + e) * static_cast<size_t>(f_in_ch) + static_cast<size_t>(c)] = ene_ptr[e];
                    }
                }
            }
        }

        // 2. Execute ORT session synchronously on calling thread
        int64_t p_shape[3] = {bsz, p_act, ent_ch};
        int64_t f_shape[3] = {bsz, f_act, f_in_ch};
        int64_t t_shape[2] = {bsz, 1};

        std::vector<Ort::Value> ort_inputs;
        ort_inputs.reserve(has_fleets ? 3 : 2);
        ort_inputs.push_back(Ort::Value::CreateTensor<float>(ort_mem_info_, ort_p_raw_.data(), ort_p_raw_.size(), p_shape, 3));
        if (has_fleets) {
            ort_inputs.push_back(Ort::Value::CreateTensor<float>(ort_mem_info_, ort_f_raw_.data(), ort_f_raw_.size(), f_shape, 3));
        }
        ort_inputs.push_back(Ort::Value::CreateTensor<float>(ort_mem_info_, ort_turn_sign_.data(), ort_turn_sign_.size(), t_shape, 2));

        static const char* kFleetInNames[3] = {"p_raw", "f_raw", "turn_sign"};
        static const char* kNofleetInNames[2] = {"p_raw", "turn_sign"};
        const auto& out_name_strs = has_fleets ? ort_fleet_out_names_ : ort_nofleet_out_names_;
        const char* out_names[8];
        const size_t n_out = out_name_strs.size();
        assert(n_out <= 8);
        for (size_t i = 0; i < n_out; ++i) { out_names[i] = out_name_strs[i].c_str(); }

        auto ort_outputs = sess->Run(
            Ort::RunOptions{nullptr},
            has_fleets ? kFleetInNames : kNofleetInNames,
            ort_inputs.data(),
            ort_inputs.size(),
            out_names,
            n_out);

        if (ort_outputs.size() != n_out) {
            throw std::runtime_error("ONNX runtime output count mismatch");
        }

        // 3. Validate runtime output shapes & unpack into pooled AlphaZeroBatchBuffers
        auto buffers = acquireOutputBuffers(/*use_pool=*/true);
        const size_t pct_feat_stride = hasPctHead()
                                           ? (static_cast<size_t>(pct_is_entity_ ? (pct_feat_channels_ + 4) : pct_feat_channels_) *
                                              static_cast<size_t>(getHiddenChannelHeight()) *
                                              static_cast<size_t>(getHiddenChannelWidth()))
                                           : 0;
        const size_t ms_feat_stride = isMultiselect()
                                          ? (static_cast<size_t>(1 + p_max + f_side) *
                                             static_cast<size_t>(ms_d_model_ + 4))
                                          : 0;

        buffers->cpu_policy_logits.resize(static_cast<size_t>(bsz) * static_cast<size_t>(policy_size));
        if (need_policy) {
            buffers->cpu_policy.resize(static_cast<size_t>(bsz) * static_cast<size_t>(policy_size));
        }
        buffers->cpu_value.resize(static_cast<size_t>(bsz) * static_cast<size_t>(discrete_value_size));

        const float* pct_feat_ptr = nullptr;
        const float* ms_feat_ptr = nullptr;

        if (is_multiselect_) {
            const int act_len = 1 + p_act;
            if (act_len > policy_size) {
                throw std::runtime_error("ONNX multiselect policy_logit_act exceeds policy_size");
            }
            validateRuntimeOutputTensor(ort_outputs[0], "policy_logit_act", {bsz, act_len});
            validateRuntimeOutputTensor(ort_outputs[1], "value", {bsz, discrete_value_size});
            validateRuntimeOutputTensor(ort_outputs[2], "h_global", {bsz, ms_d_model_});
            validateRuntimeOutputTensor(ort_outputs[3], "h_p", {bsz, p_act, ms_d_model_});
            if (has_fleets) {
                validateRuntimeOutputTensor(ort_outputs[4], "h_f", {bsz, f_act, ms_d_model_});
            }

            const float* logit_act_ptr = ort_outputs[0].GetTensorData<float>();
            const float* val_out_ptr = ort_outputs[1].GetTensorData<float>();
            const float* h_glob_ptr = ort_outputs[2].GetTensorData<float>();
            const float* h_p_ptr = ort_outputs[3].GetTensorData<float>();
            const float* h_f_ptr = has_fleets ? ort_outputs[4].GetTensorData<float>() : nullptr;

            std::memcpy(buffers->cpu_value.data(), val_out_ptr, buffers->cpu_value.size() * sizeof(float));

            for (int b = 0; b < bsz; ++b) {
                float* dst_l = buffers->cpu_policy_logits.data() + static_cast<size_t>(b) * static_cast<size_t>(policy_size);
                std::memcpy(dst_l, logit_act_ptr + static_cast<size_t>(b) * static_cast<size_t>(act_len), static_cast<size_t>(act_len) * sizeof(float));
                for (int j = act_len; j < policy_size; ++j) { dst_l[j] = -1.0e4f; }
                if (need_policy) {
                    softmaxRow(dst_l, buffers->cpu_policy.data() + static_cast<size_t>(b) * static_cast<size_t>(policy_size), policy_size);
                }
            }

            buffers->cpu_ms_feat.resize(static_cast<size_t>(bsz) * ms_feat_stride);
            std::memset(buffers->cpu_ms_feat.data(), 0, buffers->cpu_ms_feat.size() * sizeof(float));
            const int d = ms_d_model_;
            const int row_stride = d + 4;
            for (int b = 0; b < bsz; ++b) {
                const float* src = get_sample_src(b);
                const float* ch0 = src;
                const float* ch1 = src + static_cast<size_t>(h_in);
                const float* ch2 = src + static_cast<size_t>(2) * static_cast<size_t>(h_in);
                const float* ch8 = src + static_cast<size_t>(8) * static_cast<size_t>(h_in);
                float* ms_b = buffers->cpu_ms_feat.data() + static_cast<size_t>(b) * ms_feat_stride;

                // Row 0: h_global
                std::memcpy(ms_b, h_glob_ptr + static_cast<size_t>(b) * static_cast<size_t>(d), static_cast<size_t>(d) * sizeof(float));

                // Rows 1 .. p_act: planets
                const float* hp_b = h_p_ptr + static_cast<size_t>(b) * static_cast<size_t>(p_act) * static_cast<size_t>(d);
                for (int i = 0; i < p_act; ++i) {
                    float* row = ms_b + static_cast<size_t>(1 + i) * static_cast<size_t>(row_stride);
                    std::memcpy(row, hp_b + static_cast<size_t>(i) * static_cast<size_t>(d), static_cast<size_t>(d) * sizeof(float));
                    row[d] = (ch0[i] > 0.5f) ? 1.0f : 0.0f;
                    row[d + 1] = ch1[i];
                    row[d + 2] = ch2[i];
                    row[d + 3] = ch8[i];
                }

                // Rows 1 + p_max .. 1 + p_max + f_own_act - 1: own fleets
                if (f_own_act > 0 && h_f_ptr != nullptr) {
                    const float* hf_b = h_f_ptr + static_cast<size_t>(b) * static_cast<size_t>(f_act) * static_cast<size_t>(d);
                    for (int s = 0; s < f_own_act; ++s) {
                        float* row = ms_b + static_cast<size_t>(1 + p_max + s) * static_cast<size_t>(row_stride);
                        std::memcpy(row, hf_b + static_cast<size_t>(s) * static_cast<size_t>(d), static_cast<size_t>(d) * sizeof(float));
                        const int off = p_max + s;
                        row[d] = (ch0[off] > 0.5f) ? 1.0f : 0.0f;
                        row[d + 1] = ch1[off];
                        row[d + 2] = ch2[off];
                        row[d + 3] = ch8[off];
                    }
                }
            }
            ms_feat_ptr = buffers->cpu_ms_feat.data();
        } else {
            validateRuntimeOutputTensor(ort_outputs[0], "pass_logit", {bsz, 1});
            validateRuntimeOutputTensor(ort_outputs[1], "send_act", {bsz, p_act, p_act});
            validateRuntimeOutputTensor(ort_outputs[2], "value", {bsz, discrete_value_size});
            const float* pass_ptr = ort_outputs[0].GetTensorData<float>();
            const float* send_ptr = ort_outputs[1].GetTensorData<float>();
            const float* val_out_ptr = ort_outputs[2].GetTensorData<float>();
            size_t next_idx = 3;
            const float* redir_ptr = nullptr;
            if (has_fleets && ort_has_redirect_) {
                validateRuntimeOutputTensor(ort_outputs[next_idx], "redir_act", {bsz, f_act, p_act});
                redir_ptr = ort_outputs[next_idx++].GetTensorData<float>();
            }
            const float* p_pol_ptr = nullptr;
            if (hasPctHead()) {
                validateRuntimeOutputTensor(ort_outputs[next_idx], "p_pol", {bsz, p_act, pct_feat_channels_});
                p_pol_ptr = ort_outputs[next_idx++].GetTensorData<float>();
            }

            std::memcpy(buffers->cpu_value.data(), val_out_ptr, buffers->cpu_value.size() * sizeof(float));
            std::fill(buffers->cpu_policy_logits.begin(), buffers->cpu_policy_logits.end(), -1.0e4f);

            const size_t send_off = 1;
            const size_t redir_off = 1 + static_cast<size_t>(p_max) * static_cast<size_t>(p_max);
            for (int b = 0; b < bsz; ++b) {
                float* dst_l = buffers->cpu_policy_logits.data() + static_cast<size_t>(b) * static_cast<size_t>(policy_size);
                dst_l[0] = pass_ptr[b];
                const float* sb = send_ptr + static_cast<size_t>(b) * static_cast<size_t>(p_act) * static_cast<size_t>(p_act);
                for (int i = 0; i < p_act; ++i) {
                    std::memcpy(dst_l + send_off + static_cast<size_t>(i) * static_cast<size_t>(p_max),
                                sb + static_cast<size_t>(i) * static_cast<size_t>(p_act),
                                static_cast<size_t>(p_act) * sizeof(float));
                }
                if (redir_ptr != nullptr && f_own_act > 0) {
                    const float* rb = redir_ptr + static_cast<size_t>(b) * static_cast<size_t>(f_act) * static_cast<size_t>(p_act);
                    for (int s = 0; s < f_own_act; ++s) {
                        std::memcpy(dst_l + redir_off + static_cast<size_t>(s) * static_cast<size_t>(p_max),
                                    rb + static_cast<size_t>(s) * static_cast<size_t>(p_act),
                                    static_cast<size_t>(p_act) * sizeof(float));
                    }
                }
                if (need_policy) {
                    softmaxRow(dst_l, buffers->cpu_policy.data() + static_cast<size_t>(b) * static_cast<size_t>(policy_size), policy_size);
                }
            }

            if (hasPctHead() && p_pol_ptr != nullptr) {
                buffers->cpu_pct_feat.resize(static_cast<size_t>(bsz) * pct_feat_stride);
                std::memset(buffers->cpu_pct_feat.data(), 0, buffers->cpu_pct_feat.size() * sizeof(float));
                const int c_p = pct_feat_channels_;
                for (int b = 0; b < bsz; ++b) {
                    const float* src = get_sample_src(b);
                    const float* ch0 = src;
                    const float* ch1 = src + static_cast<size_t>(h_in);
                    const float* ch2 = src + static_cast<size_t>(2) * static_cast<size_t>(h_in);
                    const float* ch8 = src + static_cast<size_t>(8) * static_cast<size_t>(h_in);
                    float* dst_p = buffers->cpu_pct_feat.data() + static_cast<size_t>(b) * pct_feat_stride;
                    const float* pp_b = p_pol_ptr + static_cast<size_t>(b) * static_cast<size_t>(p_act) * static_cast<size_t>(c_p);
                    for (int i = 0; i < p_act; ++i) {
                        const float* row = pp_b + static_cast<size_t>(i) * static_cast<size_t>(c_p);
                        for (int c = 0; c < c_p; ++c) {
                            dst_p[static_cast<size_t>(c) * static_cast<size_t>(p_max) + static_cast<size_t>(i)] = row[c];
                        }
                        dst_p[static_cast<size_t>(c_p) * static_cast<size_t>(p_max) + static_cast<size_t>(i)] = (ch0[i] > 0.5f) ? 1.0f : 0.0f;
                        dst_p[static_cast<size_t>(c_p + 1) * static_cast<size_t>(p_max) + static_cast<size_t>(i)] = ch1[i];
                        dst_p[static_cast<size_t>(c_p + 2) * static_cast<size_t>(p_max) + static_cast<size_t>(i)] = ch2[i];
                        dst_p[static_cast<size_t>(c_p + 3) * static_cast<size_t>(p_max) + static_cast<size_t>(i)] = ch8[i];
                    }
                }
                pct_feat_ptr = buffers->cpu_pct_feat.data();
            }
        }

        const float* policy_ptr = need_policy ? buffers->cpu_policy.data() : nullptr;
        const float* logits_ptr = buffers->cpu_policy_logits.data();
        const float* value_ptr = buffers->cpu_value.data();
        std::vector<std::shared_ptr<NetworkOutput>> network_outputs;
        network_outputs.reserve(static_cast<size_t>(bsz));
        for (int i = 0; i < bsz; ++i) {
            float val = value_ptr[i];
            FloatView policy_view = need_policy
                                        ? FloatView(policy_ptr + static_cast<size_t>(i) * static_cast<size_t>(policy_size), static_cast<size_t>(policy_size))
                                        : FloatView();
            FloatView logits_view(logits_ptr + static_cast<size_t>(i) * static_cast<size_t>(policy_size), static_cast<size_t>(policy_size));
            FloatView pct_view = pct_feat_ptr
                                     ? FloatView(pct_feat_ptr + static_cast<size_t>(i) * pct_feat_stride, pct_feat_stride)
                                     : FloatView();
            FloatView ms_view = ms_feat_ptr
                                    ? FloatView(ms_feat_ptr + static_cast<size_t>(i) * ms_feat_stride, ms_feat_stride)
                                    : FloatView();
            network_outputs.emplace_back(std::make_shared<AlphaZeroNetworkOutput>(val, policy_view, logits_view, buffers, pct_view, ms_view));
        }

        return network_outputs;
    }
#else
    void tryLoadOrtSessions(const std::string& /*nn_file_name*/, int /*gpu_id*/) {}
#endif

    std::shared_ptr<AlphaZeroBatchBuffers> acquireOutputBuffers(bool use_pool)
    {
        if (!use_pool) {
            return std::make_shared<AlphaZeroBatchBuffers>();
        }
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& buf : output_buffer_pool_) {
            if (buf.use_count() == 1) {
                return buf;
            }
        }
        auto fresh = std::make_shared<AlphaZeroBatchBuffers>();
        if (output_buffer_pool_.size() < 4) {
            output_buffer_pool_.push_back(fresh);
        }
        return fresh;
    }

    virtual void clear()
    {
        batch_size_ = 0;
        overflow_inputs_.clear();
    }

    int batch_size_;
    int feature_size_;
    int input_capacity_;
    float* input_data_ptr_;
    int num_send_pcts_;
    int pair_action_size_;
    int pct_feat_channels_;
    int pct_hidden_dim_;
    bool pct_is_entity_;
    bool is_multiselect_;
    int ms_d_model_;
    int ms_hidden_dim_;
    int ms_h_pad_;
    int ms_pct_pad_;
    int ms_mix_components_;
    bool has_forward_with_counts_;
    int entity_max_planets_;
    int entity_max_fleets_per_side_;
    bool ort_enabled_;
    bool ort_has_redirect_;
    int ort_f_in_ch_;
    std::string ort_fleet_path_;
    std::string ort_nofleet_path_;
    std::string ort_override_initial_pt_;
    std::vector<std::string> ort_fleet_out_names_;
    std::vector<std::string> ort_nofleet_out_names_;
    std::vector<float> ort_p_raw_;
    std::vector<float> ort_f_raw_;
    std::vector<float> ort_turn_sign_;
#ifdef MINIZERO_USE_ONNXRUNTIME
    Ort::MemoryInfo ort_mem_info_{nullptr};
    std::unique_ptr<Ort::Session> ort_session_fleet_;
    std::unique_ptr<Ort::Session> ort_session_nofleet_;
#endif
    std::vector<float> pct_src_w_;
    std::vector<float> pct_dst_w_;
    std::vector<float> pct_glob_w_;
    std::vector<float> pct_glob_b_;
    std::vector<float> pct_rel_embed_;
    std::vector<float> pct_edge_w_;
    std::vector<float> pct_out_w_;
    std::vector<float> pct_out_b_;
    std::vector<float> ms_sel_own_w_;
    std::vector<float> ms_sel_tgt_w_;
    std::vector<float> ms_sel_tgt_b_;
    std::vector<float> ms_sel_prod_w_;
    std::vector<float> ms_sel_extra_w_;
    std::vector<float> ms_sel_out_w_;
    std::vector<float> ms_sel_out_b_;
    float ms_sel_fleet_bias_;
    std::vector<float> ms_sel_fleet_bias_vec_;
    std::vector<float> ms_mix_p_w_;
    std::vector<float> ms_mix_g_w_;
    std::vector<float> ms_mix_g_b_;
    std::vector<float> ms_mix_out_w_;
    std::vector<float> ms_mix_out_b_;
    std::vector<float> ms_pct_glob_w_;
    std::vector<float> ms_pct_tgt_w_;
    std::vector<float> ms_pct_tgt_b_;
    std::vector<float> ms_pct_sel_w_;
    std::vector<float> ms_pct_out_w_;
    std::vector<float> ms_pct_out_b_;
    std::vector<float> ms_sel_own_w_T_;
    std::vector<float> ms_sel_tgt_w_T_;
    std::vector<float> ms_sel_tgt_b_pad_;
    std::vector<float> ms_sel_prod_w_T_;
    std::vector<float> ms_sel_extra_w_T_;
    std::vector<float> ms_sel_out_w_T4_;
    std::vector<float> ms_mix_p_w_T_;
    std::vector<float> ms_mix_g_w_T_;
    std::vector<float> ms_mix_g_b_pad_;
    std::vector<float> ms_pct_glob_w_T_;
    std::vector<float> ms_pct_tgt_w_T_;
    std::vector<float> ms_pct_tgt_b_pad_;
    std::vector<float> ms_pct_sel_w_T_;
    std::vector<float> ms_pct_out_w_T_;
    std::vector<float> ms_pct_out_b_pad_;
#if MINIZERO_HAVE_CUDA_GRAPHS
    struct CudaGraphKey {
        int batch_bucket;
        int p_act;
        int f_own_act;
        int f_ene_act;

        bool operator==(const CudaGraphKey& o) const noexcept
        {
            return batch_bucket == o.batch_bucket &&
                   p_act == o.p_act &&
                   f_own_act == o.f_own_act &&
                   f_ene_act == o.f_ene_act;
        }
    };

    struct CudaGraphKeyHash {
        size_t operator()(const CudaGraphKey& k) const noexcept
        {
            size_t h = static_cast<size_t>(k.batch_bucket);
            h = h * 1315423911ULL ^ static_cast<size_t>(k.p_act);
            h = h * 1315423911ULL ^ static_cast<size_t>(k.f_own_act);
            h = h * 1315423911ULL ^ static_cast<size_t>(k.f_ene_act);
            return h;
        }
    };

    struct CudaGraphIOBuffers {
        torch::Tensor static_in;
        torch::Tensor static_policy;
        torch::Tensor static_policy_logit;
        torch::Tensor static_value;
        torch::Tensor static_pct_feat;
        torch::Tensor static_ms_feat;
    };

    struct CudaGraphEntry {
        std::unique_ptr<at::cuda::CUDAGraph> graph;
        std::shared_ptr<CudaGraphIOBuffers> io;
    };
#endif

    SpPrecisionMode precision_mode_;
    int sm_major_;
    int sm_minor_;
    bool cuda_graphs_enabled_;
    int cg_min_batch_;
    int cg_max_batch_;
    int cg_max_graphs_;
    bool cg_capture_failed_;
#if MINIZERO_HAVE_CUDA_GRAPHS
    bool cg_has_pool_;
    c10::cuda::MempoolId_t cg_pool_;
    std::optional<at::cuda::CUDAStream> cg_stream_;
    std::unordered_map<int, std::shared_ptr<CudaGraphIOBuffers>> cg_io_by_batch_;
    std::unordered_map<CudaGraphKey, std::shared_ptr<CudaGraphEntry>, CudaGraphKeyHash> cg_cache_;
#endif

    std::mutex mutex_;
    std::vector<float> input_buffer_;
    torch::Tensor pinned_input_;
    std::vector<std::shared_ptr<AlphaZeroBatchBuffers>> output_buffer_pool_;
    std::vector<torch::Tensor> overflow_inputs_;

    const int kReserved_batch_size = 4096;
};

} // namespace minizero::network
