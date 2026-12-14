#include "data_loader.h"
#include "configuration.h"
#include "environment.h"
#include "random.h"
#include "rotation.h"
#include <algorithm>
#include <fstream>
#include <utility>

namespace minizero::learner {

using namespace minizero;
using namespace minizero::utils;

ReplayBuffer::ReplayBuffer()
{
    num_data_ = 0;
    game_priority_sum_ = 0.0f;
    game_priorities_.clear();
    position_priorities_.clear();
    env_loaders_.clear();
    game_priority_cdf_.clear();
    data_ranges_.clear();
    position_priority_cdfs_.clear();
}

void ReplayBuffer::addData(const EnvironmentLoader& env_loader)
{
    std::pair<int, int> data_range = env_loader.getDataRange();
    std::deque<float> position_priorities(data_range.second + 1, 0.0f);
    float game_priority = 0.0f;
    for (int i = data_range.first; i <= data_range.second; ++i) {
        position_priorities[i] = std::pow((config::learner_use_per ? env_loader.getPriority(i) : 1.0f), config::learner_per_alpha);
        game_priority += position_priorities[i];
    }

    std::lock_guard<std::mutex> lock(mutex_);

    // add new data to replay buffer
    num_data_ += (data_range.second - data_range.first + 1);
    position_priorities_.push_back(position_priorities);
    game_priorities_.push_back(game_priority);
    env_loaders_.push_back(env_loader);

    // remove old data if replay buffer is full
    const size_t replay_buffer_max_size = config::zero_replay_buffer * config::zero_num_games_per_iteration;
    while (position_priorities_.size() > replay_buffer_max_size) {
        data_range = env_loaders_.front().getDataRange();
        num_data_ -= (data_range.second - data_range.first + 1);
        position_priorities_.pop_front();
        game_priorities_.pop_front();
        env_loaders_.pop_front();
    }
}

void ReplayBuffer::rebuildSamplingCache()
{
    const size_t n_games = game_priorities_.size();
    game_priority_cdf_.resize(n_games);
    data_ranges_.resize(n_games);
    double total = 0.0;
    for (size_t i = 0; i < n_games; ++i) {
        total += static_cast<double>(game_priorities_[i]);
        game_priority_cdf_[i] = total;
        data_ranges_[i] = env_loaders_[i].getDataRange();
    }
    game_priority_sum_ = static_cast<float>(total);

    if (config::learner_use_per) {
        position_priority_cdfs_.resize(n_games);
        for (size_t i = 0; i < n_games; ++i) {
            const auto& pos_p = position_priorities_[i];
            auto& cdf = position_priority_cdfs_[i];
            cdf.resize(pos_p.size());
            double psum = 0.0;
            for (size_t j = 0; j < pos_p.size(); ++j) {
                psum += static_cast<double>(pos_p[j]);
                cdf[j] = psum;
            }
        }
    } else {
        position_priority_cdfs_.clear();
    }
}

std::pair<int, int> ReplayBuffer::sampleEnvAndPos()
{
    if (game_priority_cdf_.empty()) {
        int env_id = sampleIndex(game_priorities_);
        int pos_id = sampleIndex(position_priorities_[env_id]);
        return {env_id, pos_id};
    }

    int env_id = sampleCdf(game_priority_cdf_);
    int pos_id = 0;
    if (!config::learner_use_per) {
        const auto& range = data_ranges_[env_id];
        const int span = range.second - range.first + 1;
        pos_id = range.first + (span > 1 ? static_cast<int>(Random::randInt() % static_cast<unsigned int>(span)) : 0);
    } else {
        pos_id = sampleCdf(position_priority_cdfs_[env_id]);
    }
    return {env_id, pos_id};
}

int ReplayBuffer::sampleCdf(const std::vector<double>& cdf)
{
    double total = cdf.back();
    if (total <= 0.0) { return 0; }
    std::uniform_real_distribution<double> dis(0.0, total);
    double u = dis(Random::generator_);
    auto it = std::upper_bound(cdf.begin(), cdf.end(), u);
    size_t idx = static_cast<size_t>(it - cdf.begin());
    if (idx >= cdf.size()) { idx = cdf.size() - 1; }
    return static_cast<int>(idx);
}

int ReplayBuffer::sampleIndex(const std::deque<float>& weight)
{
    std::discrete_distribution<> dis(weight.begin(), weight.end());
    return dis(Random::generator_);
}

float ReplayBuffer::getLossScale(const std::pair<int, int>& p)
{
    if (!config::learner_use_per) { return 1.0f; }

    // calculate importance sampling ratio
    int env_id = p.first, pos = p.second;
    float prob = position_priorities_[env_id][pos] / game_priority_sum_;
    return std::pow((num_data_ * prob), (-config::learner_per_init_beta));
}

std::string DataLoaderSharedData::getNextEnvString()
{
    std::lock_guard<std::mutex> lock(mutex_);
    std::string env_string = "";
    if (!env_strings_.empty()) {
        env_string = env_strings_.front();
        env_strings_.pop_front();
    }
    return env_string;
}

int DataLoaderSharedData::getNextBatchIndex(int count)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (batch_index_ >= config::learner_batch_size) { return config::learner_batch_size; }
    const int idx = batch_index_;
    batch_index_ = std::min(config::learner_batch_size, batch_index_ + std::max(1, count));
    return idx;
}

void DataLoaderThread::initialize()
{
    int seed = config::program_auto_seed ? std::random_device()() : config::program_seed + id_;
    Random::seed(seed);
}

void DataLoaderThread::runJob()
{
    if (getSharedData()->is_loading_data_) {
        while (addEnvironmentLoader()) {}
    } else {
        while (sampleData()) {}
    }
}

bool DataLoaderThread::addEnvironmentLoader()
{
    std::string env_string = getSharedData()->getNextEnvString();
    if (env_string.empty()) { return false; }

    EnvironmentLoader env_loader;
    if (env_loader.loadFromString(env_string)) { getSharedData()->replay_buffer_.addData(env_loader); }
    return true;
}

bool DataLoaderThread::sampleData()
{
#if GALCON
    if (config::learner_paired_simultaneous_ticks &&
        config::env_galcon_simultaneous_moves &&
        config::nn_type_name == "alphazero") {
        int batch_index = getSharedData()->getNextBatchIndex(2);
        if (batch_index >= config::learner_batch_size) { return false; }
        if (batch_index + 1 < config::learner_batch_size) {
            setAlphaZeroTrainingDataPair(batch_index, batch_index + 1);
        } else {
            setAlphaZeroTrainingData(batch_index);
        }
        return true;
    }
#endif
    int batch_index = getSharedData()->getNextBatchIndex(1);
    if (batch_index >= config::learner_batch_size) { return false; }

    if (config::nn_type_name == "alphazero") {
        setAlphaZeroTrainingData(batch_index);
    } else if (config::nn_type_name == "muzero") {
        setMuZeroTrainingData(batch_index);
    } else {
        return false; // should not be here
    }

    return true;
}

void DataLoaderThread::writeAlphaZeroPolicy(int batch_index, const EnvironmentLoader& env_loader, int pos, Rotation rotation)
{
    auto data_ptr = getSharedData()->getDataPtr();
#if GALCON
    const bool use_ms = config::env_galcon_enable_multiselect && data_ptr->ms_cand_tgt_ != nullptr;
    if (use_ms) {
        const int max_planets = env::galcon::GalconEnv::computeMaxPlanets();
        const int pol_size = env_loader.getPairPolicySize(); // 1 + max_planets
        const int max_cands = data_ptr->ms_max_cands_;
        float* pol_dst = data_ptr->policy_ + static_cast<size_t>(batch_index) * static_cast<size_t>(pol_size);
        std::fill_n(pol_dst, pol_size, 0.0f);

        int32_t* tgt_dst = data_ptr->ms_cand_tgt_ + static_cast<size_t>(batch_index) * static_cast<size_t>(max_cands);
        int32_t* pct_dst = data_ptr->ms_cand_pct_ + static_cast<size_t>(batch_index) * static_cast<size_t>(max_cands);
        uint64_t* pm_dst = data_ptr->ms_cand_pmask_ + static_cast<size_t>(batch_index) * static_cast<size_t>(max_cands);
        uint64_t* fm_dst = data_ptr->ms_cand_fmask_ + static_cast<size_t>(batch_index) * static_cast<size_t>(max_cands);
        float* w_dst = data_ptr->ms_cand_weight_ + static_cast<size_t>(batch_index) * static_cast<size_t>(max_cands);
        std::fill_n(tgt_dst, max_cands, -1);
        std::fill_n(pct_dst, max_cands, 0);
        std::fill_n(pm_dst, max_cands, 0ULL);
        std::fill_n(fm_dst, max_cands, 0ULL);
        std::fill_n(w_dst, max_cands, 0.0f);

        std::vector<env::galcon::GalconEnvLoader::MultiselectPolicyEntry> entries;
        env_loader.getSparseMultiselectPolicy(pos, entries);

        std::vector<env::galcon::GalconEnvLoader::MultiselectPolicyEntry> non_pass;
        non_pass.reserve(entries.size());
        for (const auto& e : entries) {
            if (e.prob <= 0.0f) { continue; }
            if (e.target_idx < 0) {
                pol_dst[0] += e.prob;
            } else if (e.target_idx < max_planets) {
                pol_dst[1 + e.target_idx] += e.prob;
                non_pass.push_back(e);
            }
        }
        if (static_cast<int>(non_pass.size()) > max_cands) {
            std::partial_sort(non_pass.begin(), non_pass.begin() + max_cands, non_pass.end(),
                              [](const auto& a, const auto& b) { return a.prob > b.prob; });
            non_pass.resize(static_cast<size_t>(max_cands));
        }
        for (size_t k = 0; k < non_pass.size(); ++k) {
            tgt_dst[k] = static_cast<int32_t>(non_pass[k].target_idx);
            pct_dst[k] = static_cast<int32_t>(non_pass[k].pct_idx);
            pm_dst[k] = non_pass[k].planet_mask;
            fm_dst[k] = non_pass[k].fleet_mask;
            w_dst[k] = non_pass[k].prob;
        }
        return;
    }

    if (config::env_galcon_num_send_pcts > 1 && data_ptr->pct_pair_idx_ != nullptr) {
        const int num_pcts = config::env_galcon_num_send_pcts;
        const int cells = env::galcon::GalconEnv::computeNumSlots();
        const int pair_count = cells * cells;
        const int redir_count = env::galcon::GalconEnv::computeRedirActionCount();
        const int send_block = num_pcts * pair_count;
        const int pair_policy_size = env_loader.getPairPolicySize();
        const int max_pairs = data_ptr->pct_max_pairs_;

        float* pair_pol_dst = data_ptr->policy_ + static_cast<size_t>(batch_index) * static_cast<size_t>(pair_policy_size);
        std::fill_n(pair_pol_dst, pair_policy_size, 0.0f);

        int* idx_dst = data_ptr->pct_pair_idx_ + static_cast<size_t>(batch_index) * static_cast<size_t>(max_pairs);
        float* weight_dst = data_ptr->pct_pair_weight_ + static_cast<size_t>(batch_index) * static_cast<size_t>(max_pairs);
        float* target_dst = data_ptr->pct_target_ + static_cast<size_t>(batch_index) * static_cast<size_t>(max_pairs) * static_cast<size_t>(num_pcts);
        std::fill_n(idx_dst, max_pairs, 0);
        std::fill_n(weight_dst, max_pairs, 0.0f);
        std::fill_n(target_dst, static_cast<size_t>(max_pairs) * static_cast<size_t>(num_pcts), 0.0f);

        std::vector<std::pair<int, float>> sparse_entries;
        env_loader.getSparsePolicy(pos, rotation, sparse_entries);

        struct ActivePair {
            int rem;
            float marginal;
            std::vector<float> pct_probs;
        };
        std::vector<ActivePair> active_pairs;
        active_pairs.reserve(sparse_entries.size());

        for (const auto& kv : sparse_entries) {
            const int act_id = kv.first;
            const float prob = kv.second;
            if (act_id == 0) {
                pair_pol_dst[0] += prob;
            } else {
                const int offset = act_id - 1;
                if (offset < send_block) {
                    const int layer = offset / pair_count;
                    const int rem = offset % pair_count;
                    pair_pol_dst[1 + rem] += prob;
                    auto it = std::find_if(active_pairs.begin(), active_pairs.end(), [rem](const ActivePair& ap) {
                        return ap.rem == rem;
                    });
                    if (it == active_pairs.end()) {
                        active_pairs.push_back({rem, prob, std::vector<float>(static_cast<size_t>(num_pcts), 0.0f)});
                        active_pairs.back().pct_probs[layer] = prob;
                    } else {
                        it->marginal += prob;
                        it->pct_probs[layer] += prob;
                    }
                } else if (config::env_galcon_enable_fleet_redirection) {
                    const int rem = offset - send_block;
                    if (rem >= 0 && rem < redir_count) {
                        pair_pol_dst[1 + pair_count + rem] += prob;
                    }
                }
            }
        }

        if (static_cast<int>(active_pairs.size()) > max_pairs) {
            std::partial_sort(active_pairs.begin(), active_pairs.begin() + max_pairs, active_pairs.end(),
                              [](const auto& a, const auto& b) { return a.marginal > b.marginal; });
            active_pairs.resize(static_cast<size_t>(max_pairs));
        }

        for (size_t m = 0; m < active_pairs.size(); ++m) {
            const auto& ap = active_pairs[m];
            if (ap.marginal <= 0.0f) { continue; }
            idx_dst[m] = ap.rem;
            weight_dst[m] = ap.marginal;
            const float inv_m = 1.0f / ap.marginal;
            float* row = target_dst + m * static_cast<size_t>(num_pcts);
            for (int k = 0; k < num_pcts; ++k) { row[k] = ap.pct_probs[k] * inv_m; }
        }
        return;
    }
#endif

    std::vector<float> policy = env_loader.getPolicy(pos, rotation);
    std::copy(policy.begin(), policy.end(), data_ptr->policy_ + policy.size() * batch_index);
}

void DataLoaderThread::setAlphaZeroTrainingDataPair(int batch_index_a, int batch_index_b)
{
#if GALCON
    std::pair<int, int> p = getSharedData()->replay_buffer_.sampleEnvAndPos();
    const int env_id = p.first;
    const int pos = p.second;
    const EnvironmentLoader& env_loader = getSharedData()->replay_buffer_.env_loaders_[env_id];
    const auto range = (static_cast<size_t>(env_id) < getSharedData()->replay_buffer_.data_ranges_.size())
                           ? getSharedData()->replay_buffer_.data_ranges_[env_id]
                           : env_loader.getDataRange();
    const auto& action_pairs = env_loader.getActionPairs();
    const int pos_a = (pos / 2) * 2;
    const int pos_b = pos_a + 1;
    if (pos_a < range.first || pos_b > range.second || pos_b >= static_cast<int>(action_pairs.size()) ||
        action_pairs[pos_a].first.getPlayer() != env::Player::kPlayer1 ||
        action_pairs[pos_b].first.getPlayer() != env::Player::kPlayer2) {
        setAlphaZeroTrainingData(batch_index_a);
        setAlphaZeroTrainingData(batch_index_b);
        return;
    }

    const Rotation rotation = static_cast<Rotation>(Random::randInt() % static_cast<int>(Rotation::kRotateSize));
    const float loss_scale_a = getSharedData()->replay_buffer_.getLossScale({env_id, pos_a});
    const float loss_scale_b = getSharedData()->replay_buffer_.getLossScale({env_id, pos_b});
    auto data_ptr = getSharedData()->getDataPtr();

    const bool use_ms = config::env_galcon_enable_multiselect && data_ptr->ms_cand_tgt_ != nullptr;
    const bool with_aux = (data_ptr->aux_own_ != nullptr && data_ptr->aux_prod_share_ != nullptr);
    std::vector<float> features_a, features_b;
    if (use_ms) {
        std::vector<int8_t> aux_own_a, aux_own_b;
        std::vector<float> aux_prod_a, aux_prod_b;
        uint64_t lp_a = 0ULL, lf_a = 0ULL, lp_b = 0ULL, lf_b = 0ULL;
        std::vector<int32_t> ft_a, ft_b;
        env_loader.getPairedFeaturesAndMultiselectLegalMasks(
            pos_a, pos_b, rotation,
            features_a, aux_own_a, aux_prod_a, lp_a, lf_a, ft_a,
            features_b, aux_own_b, aux_prod_b, lp_b, lf_b, ft_b,
            with_aux);
        if (with_aux) {
            std::copy(aux_own_a.begin(), aux_own_a.end(), data_ptr->aux_own_ + aux_own_a.size() * static_cast<size_t>(batch_index_a));
            std::copy(aux_prod_a.begin(), aux_prod_a.end(), data_ptr->aux_prod_share_ + aux_prod_a.size() * static_cast<size_t>(batch_index_a));
            std::copy(aux_own_b.begin(), aux_own_b.end(), data_ptr->aux_own_ + aux_own_b.size() * static_cast<size_t>(batch_index_b));
            std::copy(aux_prod_b.begin(), aux_prod_b.end(), data_ptr->aux_prod_share_ + aux_prod_b.size() * static_cast<size_t>(batch_index_b));
        }
        data_ptr->ms_legal_pmask_[batch_index_a] = lp_a;
        data_ptr->ms_legal_fmask_[batch_index_a] = lf_a;
        data_ptr->ms_legal_pmask_[batch_index_b] = lp_b;
        data_ptr->ms_legal_fmask_[batch_index_b] = lf_b;
        const int f_side = env::galcon::GalconEnv::computeMaxFleetsPerSide();
        int32_t* ft_dst_a = data_ptr->ms_fleet_tgt_ + static_cast<size_t>(batch_index_a) * static_cast<size_t>(f_side);
        std::fill_n(ft_dst_a, f_side, -1);
        for (int s = 0; s < std::min(f_side, static_cast<int>(ft_a.size())); ++s) { ft_dst_a[s] = ft_a[static_cast<size_t>(s)]; }
        int32_t* ft_dst_b = data_ptr->ms_fleet_tgt_ + static_cast<size_t>(batch_index_b) * static_cast<size_t>(f_side);
        std::fill_n(ft_dst_b, f_side, -1);
        for (int s = 0; s < std::min(f_side, static_cast<int>(ft_b.size())); ++s) { ft_dst_b[s] = ft_b[static_cast<size_t>(s)]; }
    } else if (with_aux) {
        std::vector<int8_t> aux_own_a, aux_own_b;
        std::vector<float> aux_prod_a, aux_prod_b;
        env_loader.getFeaturesAndAuxTargets(pos_a, rotation, features_a, aux_own_a, aux_prod_a);
        env_loader.getFeaturesAndAuxTargets(pos_b, rotation, features_b, aux_own_b, aux_prod_b);
        std::copy(aux_own_a.begin(), aux_own_a.end(), data_ptr->aux_own_ + aux_own_a.size() * static_cast<size_t>(batch_index_a));
        std::copy(aux_prod_a.begin(), aux_prod_a.end(), data_ptr->aux_prod_share_ + aux_prod_a.size() * static_cast<size_t>(batch_index_a));
        std::copy(aux_own_b.begin(), aux_own_b.end(), data_ptr->aux_own_ + aux_own_b.size() * static_cast<size_t>(batch_index_b));
        std::copy(aux_prod_b.begin(), aux_prod_b.end(), data_ptr->aux_prod_share_ + aux_prod_b.size() * static_cast<size_t>(batch_index_b));
    } else {
        features_a = env_loader.getFeatures(pos_a, rotation);
        features_b = env_loader.getFeatures(pos_b, rotation);
    }

    const std::vector<float> value_a = env_loader.getValue(pos_a);
    const std::vector<float> value_b = env_loader.getValue(pos_b);

    data_ptr->loss_scale_[batch_index_a] = loss_scale_a;
    data_ptr->sampled_index_[2 * batch_index_a] = env_id;
    data_ptr->sampled_index_[2 * batch_index_a + 1] = pos_a;
    std::copy(features_a.begin(), features_a.end(), data_ptr->features_ + features_a.size() * static_cast<size_t>(batch_index_a));
    std::copy(value_a.begin(), value_a.end(), data_ptr->value_ + value_a.size() * static_cast<size_t>(batch_index_a));
    writeAlphaZeroPolicy(batch_index_a, env_loader, pos_a, rotation);

    data_ptr->loss_scale_[batch_index_b] = loss_scale_b;
    data_ptr->sampled_index_[2 * batch_index_b] = env_id;
    data_ptr->sampled_index_[2 * batch_index_b + 1] = pos_b;
    std::copy(features_b.begin(), features_b.end(), data_ptr->features_ + features_b.size() * static_cast<size_t>(batch_index_b));
    std::copy(value_b.begin(), value_b.end(), data_ptr->value_ + value_b.size() * static_cast<size_t>(batch_index_b));
    writeAlphaZeroPolicy(batch_index_b, env_loader, pos_b, rotation);
#else
    setAlphaZeroTrainingData(batch_index_a);
    setAlphaZeroTrainingData(batch_index_b);
#endif
}

void DataLoaderThread::setAlphaZeroTrainingData(int batch_index)
{
    // random pickup one position
    std::pair<int, int> p = getSharedData()->replay_buffer_.sampleEnvAndPos();
    int env_id = p.first, pos = p.second;

    // AlphaZero training data
    const EnvironmentLoader& env_loader = getSharedData()->replay_buffer_.env_loaders_[env_id];
    Rotation rotation = static_cast<Rotation>(Random::randInt() % static_cast<int>(Rotation::kRotateSize));
    float loss_scale = getSharedData()->replay_buffer_.getLossScale(p);
    auto data_ptr = getSharedData()->getDataPtr();
    std::vector<float> features;
#if GALCON
    const bool use_ms = config::env_galcon_enable_multiselect && data_ptr->ms_cand_tgt_ != nullptr;
    const bool with_aux = (data_ptr->aux_own_ != nullptr && data_ptr->aux_prod_share_ != nullptr);
    if (use_ms) {
        std::vector<int8_t> aux_own;
        std::vector<float> aux_prod_share;
        uint64_t legal_planets = 0ULL;
        uint64_t legal_fleets = 0ULL;
        std::vector<int32_t> fleet_targets;
        env_loader.getFeaturesAndMultiselectLegalMasks(
            pos, rotation, features, aux_own, aux_prod_share, with_aux,
            legal_planets, legal_fleets, fleet_targets);
        if (with_aux) {
            std::copy(aux_own.begin(), aux_own.end(), data_ptr->aux_own_ + aux_own.size() * static_cast<size_t>(batch_index));
            std::copy(aux_prod_share.begin(), aux_prod_share.end(), data_ptr->aux_prod_share_ + aux_prod_share.size() * static_cast<size_t>(batch_index));
        }
        data_ptr->ms_legal_pmask_[batch_index] = legal_planets;
        data_ptr->ms_legal_fmask_[batch_index] = legal_fleets;
        const int f_side = env::galcon::GalconEnv::computeMaxFleetsPerSide();
        int32_t* ft_dst = data_ptr->ms_fleet_tgt_ + static_cast<size_t>(batch_index) * static_cast<size_t>(f_side);
        std::fill_n(ft_dst, f_side, -1);
        const int n_copy = std::min(f_side, static_cast<int>(fleet_targets.size()));
        for (int s = 0; s < n_copy; ++s) { ft_dst[s] = fleet_targets[static_cast<size_t>(s)]; }
    } else if (with_aux) {
        std::vector<int8_t> aux_own;
        std::vector<float> aux_prod_share;
        env_loader.getFeaturesAndAuxTargets(pos, rotation, features, aux_own, aux_prod_share);
        std::copy(aux_own.begin(), aux_own.end(), data_ptr->aux_own_ + aux_own.size() * static_cast<size_t>(batch_index));
        std::copy(aux_prod_share.begin(), aux_prod_share.end(), data_ptr->aux_prod_share_ + aux_prod_share.size() * static_cast<size_t>(batch_index));
    } else {
        features = env_loader.getFeatures(pos, rotation);
    }
#else
    features = env_loader.getFeatures(pos, rotation);
#endif
    std::vector<float> value = env_loader.getValue(pos);

    data_ptr->loss_scale_[batch_index] = loss_scale;
    data_ptr->sampled_index_[2 * batch_index] = p.first;
    data_ptr->sampled_index_[2 * batch_index + 1] = p.second;
    std::copy(features.begin(), features.end(), data_ptr->features_ + features.size() * batch_index);
    std::copy(value.begin(), value.end(), data_ptr->value_ + value.size() * batch_index);
    writeAlphaZeroPolicy(batch_index, env_loader, pos, rotation);
}

void DataLoaderThread::setMuZeroTrainingData(int batch_index)
{
    // random pickup one position
    std::pair<int, int> p = getSharedData()->replay_buffer_.sampleEnvAndPos();
    int env_id = p.first, pos = p.second;

    // MuZero training data
    const EnvironmentLoader& env_loader = getSharedData()->replay_buffer_.env_loaders_[env_id];
    Rotation rotation = static_cast<Rotation>(Random::randInt() % static_cast<int>(Rotation::kRotateSize));
    float loss_scale = getSharedData()->replay_buffer_.getLossScale(p);
    std::vector<float> features = env_loader.getFeatures(pos, rotation);
    std::vector<float> action_features, policy, value, reward, tmp;
    for (int step = 0; step <= config::learner_muzero_unrolling_step; ++step) {
        // action features
        if (step < config::learner_muzero_unrolling_step) {
            tmp = env_loader.getActionFeatures(pos + step, rotation);
            action_features.insert(action_features.end(), tmp.begin(), tmp.end());
        }

        // policy
        tmp = env_loader.getPolicy(pos + step, rotation);
        policy.insert(policy.end(), tmp.begin(), tmp.end());

        // value
        tmp = env_loader.getValue(pos + step);
        value.insert(value.end(), tmp.begin(), tmp.end());

        // reward
        if (step < config::learner_muzero_unrolling_step) {
            tmp = env_loader.getReward(pos + step);
            reward.insert(reward.end(), tmp.begin(), tmp.end());
        }
    }

    // write data to data_ptr
    getSharedData()->getDataPtr()->loss_scale_[batch_index] = loss_scale;
    getSharedData()->getDataPtr()->sampled_index_[2 * batch_index] = p.first;
    getSharedData()->getDataPtr()->sampled_index_[2 * batch_index + 1] = p.second;
    std::copy(features.begin(), features.end(), getSharedData()->getDataPtr()->features_ + features.size() * batch_index);
    std::copy(action_features.begin(), action_features.end(), getSharedData()->getDataPtr()->action_features_ + action_features.size() * batch_index);
    std::copy(policy.begin(), policy.end(), getSharedData()->getDataPtr()->policy_ + policy.size() * batch_index);
    std::copy(value.begin(), value.end(), getSharedData()->getDataPtr()->value_ + value.size() * batch_index);
    std::copy(reward.begin(), reward.end(), getSharedData()->getDataPtr()->reward_ + reward.size() * batch_index);
}

DataLoader::DataLoader(const std::string& conf_file_name)
{
    env::setUpEnv();
    config::ConfigureLoader cl;
    config::setConfiguration(cl);
    cl.loadFromFile(conf_file_name);
}

void DataLoader::initialize()
{
    createSlaveThreads(config::learner_num_thread);
    getSharedData()->createDataPtr();
}

void DataLoader::loadDataFromFile(const std::string& file_name)
{
    finishSampleData();
    std::ifstream fin(file_name, std::ifstream::in);
    for (std::string content; std::getline(fin, content);) { getSharedData()->env_strings_.push_back(content); }

    getSharedData()->is_loading_data_ = true;
    for (auto& t : slave_threads_) { t->start(); }
    for (auto& t : slave_threads_) { t->finish(); }
    getSharedData()->replay_buffer_.rebuildSamplingCache();
}

void DataLoader::startSampleData()
{
    finishSampleData();
    getSharedData()->is_loading_data_ = false;
    getSharedData()->batch_index_ = 0;
    is_sampling_ = true;
    for (auto& t : slave_threads_) { t->start(); }
}

void DataLoader::finishSampleData()
{
    if (!is_sampling_) { return; }
    for (auto& t : slave_threads_) { t->finish(); }
    is_sampling_ = false;
}

void DataLoader::sampleData()
{
    startSampleData();
    finishSampleData();
}

void DataLoader::updatePriority(int* sampled_index, float* batch_values)
{
    finishSampleData();
    // TODO: use multiple threads
    for (int batch_index = 0; batch_index < config::learner_batch_size; ++batch_index) {
        int env_id = sampled_index[2 * batch_index];
        int pos_id = sampled_index[2 * batch_index + 1];

        EnvironmentLoader& env_loader = getSharedData()->replay_buffer_.env_loaders_[env_id];
        for (int step = 0; step <= config::learner_muzero_unrolling_step; ++step) {
            float new_value = utils::invertValue(batch_values[step * config::learner_batch_size + batch_index]);
            env_loader.setActionPairInfo(pos_id + step, "V", std::to_string(new_value));
        }
        getSharedData()->replay_buffer_.position_priorities_[env_id][pos_id] = std::pow(env_loader.getPriority(pos_id), config::learner_per_alpha);
    }

    // recalculate priority to correct floating number error (TODO: speedup this)
    for (size_t i = 0; i < getSharedData()->replay_buffer_.game_priorities_.size(); ++i) {
        getSharedData()->replay_buffer_.game_priorities_[i] = std::accumulate(getSharedData()->replay_buffer_.position_priorities_[i].begin(), getSharedData()->replay_buffer_.position_priorities_[i].end(), 0.0f);
    }
    getSharedData()->replay_buffer_.rebuildSamplingCache();
}

} // namespace minizero::learner
