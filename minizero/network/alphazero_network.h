#pragma once

#include "configuration.h"
#include "gpu_lock.h"
#include "network.h"
#include "utils.h"
#include <ATen/autocast_mode.h>
#include <torch/cuda.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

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
    struct CudaBf16AutocastGuard {
        bool active_;
        bool prev_enabled_;
        at::ScalarType prev_dtype_;

        explicit CudaBf16AutocastGuard(bool enable)
            : active_(enable), prev_enabled_(false), prev_dtype_(at::kFloat)
        {
            if (active_) {
                prev_enabled_ = at::autocast::is_autocast_enabled(at::kCUDA);
                prev_dtype_ = at::autocast::get_autocast_dtype(at::kCUDA);
                at::autocast::set_autocast_dtype(at::kCUDA, at::kBFloat16);
                at::autocast::set_autocast_enabled(at::kCUDA, true);
                at::autocast::increment_nesting();
            }
        }

        ~CudaBf16AutocastGuard()
        {
            if (active_) {
                if (at::autocast::decrement_nesting() == 0) {
                    at::autocast::clear_cache();
                }
                at::autocast::set_autocast_enabled(at::kCUDA, prev_enabled_);
                at::autocast::set_autocast_dtype(at::kCUDA, prev_dtype_);
            }
        }
    };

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
        ms_mix_components_ = 1;
        ms_sel_fleet_bias_ = 0.0f;
        has_forward_with_counts_ = false;
        entity_max_planets_ = 0;
        entity_max_fleets_per_side_ = 0;
        clear();
    }

    void loadModel(const std::string& nn_file_name, const int gpu_id) override
    {
        assert(batch_size_ == 0); // should avoid loading model when batch size is not 0
        Network::loadModel(nn_file_name, gpu_id);
        feature_size_ = getNumInputChannels() * getInputChannelHeight() * getInputChannelWidth();
        input_capacity_ = std::max(64, std::min(kReserved_batch_size, config::zero_num_parallel_games + 16));
        const bool use_pinned = getDevice().is_cuda() && pinnedTransferEnabled();
        if (use_pinned) {
            const std::vector<int64_t> target_sizes = {
                input_capacity_, getNumInputChannels(), getInputChannelHeight(), getInputChannelWidth()};
            if (!pinned_input_.defined() || !pinned_input_.is_pinned() ||
                pinned_input_.sizes() != c10::IntArrayRef(target_sizes)) {
                ScopedGpuProcessLock gpu_lock(getDevice());
                pinned_input_ = torch::empty(
                    target_sizes,
                    torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU).pinned_memory(true));
            }
            input_buffer_.clear();
            input_buffer_.shrink_to_fit();
            input_data_ptr_ = pinned_input_.data_ptr<float>();
        } else {
            pinned_input_ = torch::Tensor();
            output_buffer_pool_.clear();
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
        clear();
    }

    inline bool hasPctHead() const { return !is_multiselect_ && num_send_pcts_ > 1; }
    inline bool isMultiselect() const { return is_multiselect_; }
    inline int getMultiselectMixComponents() const { return ms_mix_components_; }
    inline int getNumSendPcts() const { return num_send_pcts_; }
    inline int getPairActionSize() const { return (is_multiselect_ || num_send_pcts_ > 1) ? pair_action_size_ : getActionSize(); }
    inline int getPctFeatChannels() const { return pct_feat_channels_; }
    inline int getPctHiddenDim() const { return pct_hidden_dim_; }
    inline int getEntityMaxPlanets() const { return entity_max_planets_; }
    inline int getEntityMaxFleetsPerSide() const { return entity_max_fleets_per_side_; }

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
    __attribute__((target("avx2,fma")))
    static void evalMultiselectSelLogitsCoreAVX2(
        const float* __restrict__ base,
        int d, int h_dim, int stride, int p_max, int f_side,
        int target_idx, uint64_t legal_pmask, uint64_t legal_fmask,
        const float* __restrict__ tgt_w, const float* __restrict__ tgt_b,
        const float* __restrict__ own_w, const float* __restrict__ prod_w,
        const float* __restrict__ extra_w,
        const float* __restrict__ out_w, float out_b, float fleet_bias,
        float* __restrict__ out_p, float* __restrict__ out_f)
    {
        const float* __restrict__ t_row = base + static_cast<size_t>(1 + target_idx) * static_cast<size_t>(stride);
        const float tx = t_row[d + 1];
        const float ty = t_row[d + 2];
        const float tr = t_row[d + 3];

        alignas(32) float tgt_proj[256];
        alignas(32) float exw0[256], exw1[256], exw2[256], exw3[256];
        alignas(32) float eff_w_T[256 * 256];

        for (int h = 0; h < h_dim; ++h) {
            const float* __restrict__ tw = tgt_w + static_cast<size_t>(h) * static_cast<size_t>(d);
            const float* __restrict__ ow = own_w + static_cast<size_t>(h) * static_cast<size_t>(d);
            const float* __restrict__ pw = prod_w + static_cast<size_t>(h) * static_cast<size_t>(d);
            const float* __restrict__ exw = extra_w + static_cast<size_t>(h) * 4;
            exw0[h] = exw[0];
            exw1[h] = exw[1];
            exw2[h] = exw[2];
            exw3[h] = exw[3];
            float acc = tgt_b[h];
            for (int c = 0; c < d; ++c) {
                const float tc = t_row[c];
                acc += tw[c] * tc;
                eff_w_T[static_cast<size_t>(c) * static_cast<size_t>(h_dim) + static_cast<size_t>(h)] = ow[c] + pw[c] * tc;
            }
            tgt_proj[h] = acc;
        }

        auto score_entity = [&](const float* __restrict__ e_row, float is_fleet) -> float {
            const float dx = e_row[d + 1] - tx;
            const float dy = e_row[d + 2] - ty;
            const float dist = std::sqrt(dx * dx + dy * dy + 1e-12f);
            const float flight = std::max(0.0f, 4.0f * dist - e_row[d + 3] - tr);
            const float log_eta = std::log1p(flight) / 3.0f;
            const float inv_eta = 1.0f / (1.0f + 0.5f * flight);

            alignas(32) float acc[256];
            for (int h = 0; h < h_dim; ++h) {
                acc[h] = tgt_proj[h] + exw0[h] * dist + exw1[h] * log_eta + exw2[h] * inv_eta + exw3[h] * is_fleet;
            }
            for (int c = 0; c < d; ++c) {
                const float ec = e_row[c];
                const float* __restrict__ col = eff_w_T + static_cast<size_t>(c) * static_cast<size_t>(h_dim);
                for (int h = 0; h < h_dim; ++h) {
                    acc[h] += col[h] * ec;
                }
            }
            float out_val = out_b + is_fleet * fleet_bias;
            for (int h = 0; h < h_dim; ++h) {
                if (acc[h] > 0.0f) { out_val += out_w[h] * acc[h]; }
            }
            return out_val;
        };

        const int p_limit = std::min(p_max, 64);
        for (int i = 0; i < p_limit; ++i) {
            if ((legal_pmask & (1ULL << static_cast<unsigned>(i))) == 0ULL) { continue; }
            out_p[i] = score_entity(base + static_cast<size_t>(1 + i) * static_cast<size_t>(stride), 0.0f);
        }
        const int f_limit = std::min(f_side, 64);
        for (int s = 0; s < f_limit; ++s) {
            if ((legal_fmask & (1ULL << static_cast<unsigned>(s))) == 0ULL) { continue; }
            out_f[s] = score_entity(base + static_cast<size_t>(1 + p_max + s) * static_cast<size_t>(stride), 1.0f);
        }
    }
#endif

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
        assert(d <= 256 && h_dim <= 256);
        assert(target_idx >= 0 && target_idx < p_max);

        out_p_logits.assign(static_cast<size_t>(p_max), 0.0f);
        out_f_logits.assign(static_cast<size_t>(f_side), 0.0f);

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
        static const bool has_avx2_fma = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"));
        if (has_avx2_fma) {
            evalMultiselectSelLogitsCoreAVX2(
                ms_feat.data(), d, h_dim, stride, p_max, f_side,
                target_idx, legal_pmask, legal_fmask,
                ms_sel_tgt_w_.data(), ms_sel_tgt_b_.data(),
                ms_sel_own_w_.data(), ms_sel_prod_w_.data(),
                ms_sel_extra_w_.data(),
                ms_sel_out_w_.data(), ms_sel_out_b_[0], ms_sel_fleet_bias_,
                out_p_logits.data(), out_f_logits.data());
            return;
        }
#endif

        const float* base = ms_feat.data();
        const float* t_row = base + static_cast<size_t>(1 + target_idx) * static_cast<size_t>(stride);
        const float tx = t_row[d + 1];
        const float ty = t_row[d + 2];
        const float tr = t_row[d + 3];

        float tgt_proj[256];
        float exw0[256], exw1[256], exw2[256], exw3[256];
        float eff_w_T[256 * 256];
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
            out_p_logits[static_cast<size_t>(i)] = score_entity(e_row, 0.0f);
        }
        const int f_limit = std::min(f_side, 64);
        for (int s = 0; s < f_limit; ++s) {
            if ((legal_fmask & (1ULL << static_cast<unsigned>(s))) == 0ULL) { continue; }
            const float* e_row = base + static_cast<size_t>(1 + p_max + s) * static_cast<size_t>(stride);
            out_f_logits[static_cast<size_t>(s)] = score_entity(e_row, 1.0f);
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
        assert(d <= 256 && h_dim <= 256 && M >= 1 && M <= 16);
        assert(target_idx >= 0 && target_idx < p_max);

        out_p_logits_m.assign(static_cast<size_t>(M * p_max), 0.0f);
        out_f_logits_m.assign(static_cast<size_t>(M * f_side), 0.0f);
        out_mix_logpi.assign(static_cast<size_t>(M), 0.0);

        const float* base = ms_feat.data();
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
            for (int m = 0; m < M; ++m) { out_mix_logpi[static_cast<size_t>(m)] = raw_m[m] - log_z; }
        }

        // 2. Shared target projection & per-entity scoring into M components
        float tgt_proj[256];
        float exw0[256], exw1[256], exw2[256], exw3[256];
        float eff_w_T[256 * 256];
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
            score_entity_m(e_row, 0.0f, out_p_logits_m.data(), i, p_max);
        }
        const int f_limit = std::min(f_side, 64);
        for (int s = 0; s < f_limit; ++s) {
            if ((legal_fmask & (1ULL << static_cast<unsigned>(s))) == 0ULL) { continue; }
            const float* e_row = base + static_cast<size_t>(1 + p_max + s) * static_cast<size_t>(stride);
            score_entity_m(e_row, 1.0f, out_f_logits_m.data(), s, f_side);
        }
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
        assert(d <= 256 && h_dim <= 256);
        assert(target_idx >= 0 && target_idx < p_max);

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
        int p_act = 1;
        int f_own_act = 0;
        int f_ene_act = 0;
        if (use_zero_sync) {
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

        // Acquire cross-process GPU execution lock strictly around H2D + forward + D2H + single sync
        ScopedGpuProcessLock gpu_lock(getDevice());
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

        static const bool sp_bf16_env = []() {
            const char* v = std::getenv("MINIZERO_SP_BF16");
            return v && (std::string(v) == "1" || std::string(v) == "true");
        }();
        c10::Dict<torch::jit::IValue, torch::jit::IValue> forward_result = [&]() {
            CudaBf16AutocastGuard bf16_guard(sp_bf16_env && config::nn_use_bf16 && is_cuda);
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

        const float* pct_feat_ptr = nullptr;
        if (hasPctHead()) {
            copy_to_host(forward_result.at("pct_feat").toTensor(), buffers->pct_feat, buffers->pct_feat_cap, static_cast<int64_t>(pct_feat_stride));
            assert(buffers->pct_feat.numel() == static_cast<int64_t>(batch_size_) * static_cast<int64_t>(pct_feat_stride));
            pct_feat_ptr = buffers->pct_feat.data_ptr<float>();
        }

        const float* ms_feat_ptr = nullptr;
        if (isMultiselect()) {
            copy_to_host(forward_result.at("ms_feat").toTensor(), buffers->ms_feat, buffers->ms_feat_cap, static_cast<int64_t>(ms_feat_stride));
            assert(buffers->ms_feat.numel() == static_cast<int64_t>(batch_size_) * static_cast<int64_t>(ms_feat_stride));
            ms_feat_ptr = buffers->ms_feat.data_ptr<float>();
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
    int ms_mix_components_;
    bool has_forward_with_counts_;
    int entity_max_planets_;
    int entity_max_fleets_per_side_;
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
    std::mutex mutex_;
    std::vector<float> input_buffer_;
    torch::Tensor pinned_input_;
    std::vector<std::shared_ptr<AlphaZeroBatchBuffers>> output_buffer_pool_;
    std::vector<torch::Tensor> overflow_inputs_;

    const int kReserved_batch_size = 4096;
};

} // namespace minizero::network
