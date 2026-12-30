#include "zero_actor.h"
#include "random.h"
#include "time_system.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace minizero::actor {

using namespace minizero;
using namespace network;

#if GALCON
namespace {

inline bool isSimStateCacheEnabled()
{
    static const bool env_disabled = []() {
        const char* v = std::getenv("MINIZERO_DISABLE_SIMSTATE_CACHE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return !env_disabled && config::actor_use_simstate_cache;
}

} // namespace
#endif

void MCTSSearchData::clear()
{
    search_info_ = "";
    selected_node_ = nullptr;
    node_path_.clear();
}

void ZeroActor::clearNodeStateCache(bool release_excess /*= false*/)
{
#if GALCON
    for (uint32_t idx : cached_node_indices_) {
        node_state_slices_[idx].size = 0;
    }
    cached_node_indices_.clear();
    node_state_arena_.clear();
    const size_t cap_limit = release_excess ? (8u << 20) : (16u << 20);
    if (node_state_arena_.capacity() > cap_limit) {
        node_state_arena_.shrink_to_fit();
    }
    std::fill(leaf_env_synced_.begin(), leaf_env_synced_.end(), static_cast<uint8_t>(0));
#else
    (void)release_excess;
#endif
}

void ZeroActor::setEnvironment(const Environment& env)
{
    BaseActor::setEnvironment(env);
    std::fill(leaf_env_valid_.begin(), leaf_env_valid_.end(), static_cast<uint8_t>(0));
    clearNodeStateCache(/*release_excess=*/false);
}

void ZeroActor::reset()
{
    BaseActor::reset();
    has_staged_sim_action_ = false;
    staged_sim_action_info_.clear();
    active_leaf_env_slot_ = 0;
    std::fill(leaf_env_valid_.begin(), leaf_env_valid_.end(), static_cast<uint8_t>(0));
    clearNodeStateCache(/*release_excess=*/true);
    enable_resign_ = (utils::Random::randReal() < config::zero_disable_resign_ratio ? false : true);
}

bool ZeroActor::commitSearchAction()
{
    std::fill(leaf_env_valid_.begin(), leaf_env_valid_.end(), static_cast<uint8_t>(0));
    clearNodeStateCache(/*release_excess=*/false);
#if GALCON
    if (env_.isSimultaneousMoves()) {
        if (!has_staged_sim_action_) {
            if (isResign()) { return true; }
            staged_sim_action_ = getSearchAction();
            staged_sim_action_info_ = getActionInfo();
            has_staged_sim_action_ = true;
            env_.setTurn(env::getNextPlayer(env_.getTurn(), env_.getNumPlayer()));
            return false;
        }
        if (isResign()) {
            has_staged_sim_action_ = false;
            staged_sim_action_info_.clear();
            return true;
        }
        const Action second_action = getSearchAction();
        const auto second_info = getActionInfo();
        const Action first_action = staged_sim_action_;
        const auto first_info = std::move(staged_sim_action_info_);
        has_staged_sim_action_ = false;
        staged_sim_action_info_.clear();

        // Commit both independently-searched actions onto the same pre-tick state
        env_.setTurn(first_action.getPlayer());
        const bool ok1 = env_.act(first_action);
        assert(ok1);
        (void)ok1;
        action_info_history_.resize(env_.getActionHistory().size());
        action_info_history_.back() = first_info;

        const bool ok2 = env_.act(second_action);
        assert(ok2);
        (void)ok2;
        action_info_history_.resize(env_.getActionHistory().size());
        action_info_history_.back() = second_info;
        return true;
    }
#endif
    return BaseActor::commitSearchAction();
}

void ZeroActor::resetSearch()
{
    BaseActor::resetSearch();
    mcts_search_data_.clear();
    active_leaf_env_slot_ = 0;
    std::fill(leaf_env_valid_.begin(), leaf_env_valid_.end(), static_cast<uint8_t>(0));
    clearNodeStateCache(/*release_excess=*/false);
    const bool pcr_active = config::actor_use_playout_cap_randomization &&
                            (config::actor_use_gumbel_noise || config::actor_use_dirichlet_noise);
    if (pcr_active) {
        is_full_search_ = (utils::Random::randReal() < config::actor_pcr_full_search_prob);
        const int full_sims = (config::actor_pcr_full_simulations > 0) ? config::actor_pcr_full_simulations : config::actor_num_simulation;
        const int fast_sims = std::max(1, config::actor_pcr_fast_simulations);
        current_num_simulation_ = is_full_search_ ? full_sims : fast_sims;
        current_sampled_action_size_ = is_full_search_
                                           ? (config::actor_pcr_full_sampled_action_size > 0 ? config::actor_pcr_full_sampled_action_size : config::actor_sampled_action_size)
                                           : (config::actor_pcr_fast_sampled_action_size > 0 ? config::actor_pcr_fast_sampled_action_size : config::actor_sampled_action_size);
        current_gumbel_sample_size_ = is_full_search_
                                          ? (config::actor_pcr_full_gumbel_sample_size > 0 ? config::actor_pcr_full_gumbel_sample_size : config::actor_gumbel_sample_size)
                                          : (config::actor_pcr_fast_gumbel_sample_size > 0 ? config::actor_pcr_fast_gumbel_sample_size : config::actor_gumbel_sample_size);
        current_use_root_noise_ = is_full_search_ || config::actor_pcr_fast_root_noise;
    } else {
        is_full_search_ = true;
        current_num_simulation_ = config::actor_num_simulation;
        current_sampled_action_size_ = config::actor_sampled_action_size;
        current_gumbel_sample_size_ = config::actor_gumbel_sample_size;
        current_use_root_noise_ = true;
    }
    getMCTS()->setMaxSimulation(current_num_simulation_);
    getMCTS()->setGumbelSampleSize(current_gumbel_sample_size_);
    getMCTS()->setRewardDiscount(env_.getRewardDiscount());
    getMCTS()->getRootNode()->setAction(Action(-1, env::getPreviousPlayer(env_.getTurn(), env_.getNumPlayer())));
}

Action ZeroActor::think(bool with_play /*= false*/, bool display_board /*= false*/)
{
    resetSearch();
    boost::posix_time::ptime start_ptime = utils::TimeSystem::getLocalTime();
    while (!isSearchDone()) {
        step();
        int spent_million_second = (utils::TimeSystem::getLocalTime() - start_ptime).total_milliseconds();
        if (config::actor_mcts_think_time_limit > 0 && spent_million_second >= config::actor_mcts_think_time_limit * 1000) { break; }
    }
    handleSearchDone();
    if (with_play) { act(getSearchAction()); }
    if (display_board) { std::cerr << env_.toString() << mcts_search_data_.search_info_ << std::endl; }
    return getSearchAction();
}

void ZeroActor::beforeNNEvaluation()
{
    mcts_search_data_.node_path_ = selection();
    if (alphazero_network_) {
        const size_t slot = static_cast<size_t>(active_leaf_env_slot_);
        if (slot >= leaf_env_cache_.size()) {
            leaf_env_cache_.resize(slot + 1);
            leaf_env_valid_.resize(slot + 1, static_cast<uint8_t>(0));
            leaf_env_is_opp_turn_.resize(slot + 1, static_cast<uint8_t>(0));
            leaf_env_node_.resize(slot + 1, nullptr);
#if GALCON
            leaf_env_synced_.resize(slot + 1, static_cast<uint8_t>(0));
#endif
        }
        const MCTSNode* leaf_node = mcts_search_data_.node_path_.back();
        const bool opp_policy = getMCTS()->needsOppPolicy(leaf_node);
#if GALCON
        getEnvironmentTransitionInto(mcts_search_data_.node_path_, leaf_env_cache_[slot], /*copy_root_legal_mask=*/!opp_policy, &leaf_env_synced_[slot]);
#else
        getEnvironmentTransitionInto(mcts_search_data_.node_path_, leaf_env_cache_[slot], /*copy_root_legal_mask=*/!opp_policy);
#endif
        if (opp_policy) {
#if GALCON
            leaf_env_cache_[slot]->setTurnNoMask(env::getNextPlayer(leaf_env_cache_[slot]->getTurn(), leaf_env_cache_[slot]->getNumPlayer()));
#else
            leaf_env_cache_[slot]->setTurn(env::getNextPlayer(leaf_env_cache_[slot]->getTurn(), leaf_env_cache_[slot]->getNumPlayer()));
#endif
        }
        leaf_env_valid_[slot] = static_cast<uint8_t>(1);
        leaf_env_is_opp_turn_[slot] = static_cast<uint8_t>(opp_policy ? 1 : 0);
        leaf_env_node_[slot] = leaf_node;
        const Environment& env_transition = *leaf_env_cache_[slot];
        feature_rotation_ = config::actor_use_random_rotation_features ? static_cast<utils::Rotation>(utils::Random::randInt() % static_cast<int>(utils::Rotation::kRotateSize)) : utils::Rotation::kRotationNone;
        nn_evaluation_batch_id_ = alphazero_network_->pushBack(env_transition.getFeatures(feature_rotation_));
    } else if (muzero_network_) {
        if (getMCTS()->getNumSimulation() == 0) { // initial inference for root node
            nn_evaluation_batch_id_ = muzero_network_->pushBackInitialData(env_.getFeatures());
        } else { // for non-root nodes
            const std::vector<MCTSNode*>& node_path = mcts_search_data_.node_path_;
            MCTSNode* leaf_node = node_path.back();
            MCTSNode* parent_node = node_path[node_path.size() - 2];
            assert(parent_node && parent_node->getHiddenStateDataIndex() != -1);
            const std::vector<float>& hidden_state = getMCTS()->getTreeHiddenStateData().getData(parent_node->getHiddenStateDataIndex()).hidden_state_;
            nn_evaluation_batch_id_ = muzero_network_->pushBackRecurrentData(hidden_state, env_.getActionFeatures(leaf_node->getAction()));
        }
    } else {
        assert(false);
    }
}

void ZeroActor::afterNNEvaluation(const std::shared_ptr<NetworkOutput>& network_output, bool defer_search_done_handling /*= false*/)
{
    const std::vector<MCTSNode*>& node_path = mcts_search_data_.node_path_;
    MCTSNode* leaf_node = node_path.back();
    if (alphazero_network_) {
        const size_t slot = static_cast<size_t>(active_leaf_env_slot_);
        const bool opp_policy = getMCTS()->needsOppPolicy(leaf_node);
        Environment* env_ptr = nullptr;
        std::unique_ptr<Environment> fallback_env;
        if (slot < leaf_env_cache_.size() && leaf_env_valid_[slot] && leaf_env_cache_[slot] &&
            leaf_env_node_[slot] == leaf_node &&
            static_cast<bool>(leaf_env_is_opp_turn_[slot]) == opp_policy) {
            env_ptr = leaf_env_cache_[slot].get();
            leaf_env_valid_[slot] = static_cast<uint8_t>(0);
        } else {
            if (slot < leaf_env_cache_.size()) {
#if GALCON
                getEnvironmentTransitionInto(node_path, leaf_env_cache_[slot], /*copy_root_legal_mask=*/!opp_policy, &leaf_env_synced_[slot]);
#else
                getEnvironmentTransitionInto(node_path, leaf_env_cache_[slot], /*copy_root_legal_mask=*/!opp_policy);
#endif
                env_ptr = leaf_env_cache_[slot].get();
                leaf_env_valid_[slot] = static_cast<uint8_t>(0);
            } else {
                getEnvironmentTransitionInto(node_path, fallback_env, /*copy_root_legal_mask=*/!opp_policy, nullptr);
                env_ptr = fallback_env.get();
            }
            if (opp_policy) {
#if GALCON
                env_ptr->setTurnNoMask(env::getNextPlayer(env_ptr->getTurn(), env_ptr->getNumPlayer()));
#else
                env_ptr->setTurn(env::getNextPlayer(env_ptr->getTurn(), env_ptr->getNumPlayer()));
#endif
            }
        }
        Environment& env_transition = *env_ptr;
        if (opp_policy) {
#if GALCON
            env_transition.ensureLegalMask();
#endif
            std::shared_ptr<AlphaZeroNetworkOutput> alphazero_output = std::static_pointer_cast<AlphaZeroNetworkOutput>(network_output);
            getMCTS()->storeOppCandidates(leaf_node, calculateAlphaZeroActionPolicy(env_transition, alphazero_output, feature_rotation_, /*is_root=*/false));
            return;
        }
        if (!env_transition.isTerminal()) {
#if GALCON
            env_transition.ensureLegalMask();
#endif
            std::shared_ptr<AlphaZeroNetworkOutput> alphazero_output = std::static_pointer_cast<AlphaZeroNetworkOutput>(network_output);
            bool children_half_ply = false;
#if GALCON
            children_half_ply = env_transition.isSimultaneousMoves() && !env_transition.hasPendingAction();
#endif
            getMCTS()->expand(leaf_node, calculateAlphaZeroActionPolicy(env_transition, alphazero_output, feature_rotation_, leaf_node == getMCTS()->getRootNode()), children_half_ply);
            getMCTS()->backup(node_path, alphazero_output->value_, env_transition.getReward());
        } else {
            getMCTS()->backup(node_path, env_transition.getEvalScore(), env_transition.getReward());
        }
    } else if (muzero_network_) {
        std::shared_ptr<MuZeroNetworkOutput> muzero_output = std::static_pointer_cast<MuZeroNetworkOutput>(network_output);
        getMCTS()->expand(leaf_node, calculateMuZeroActionPolicy(leaf_node, muzero_output));
        getMCTS()->backup(node_path, muzero_output->value_, muzero_output->reward_);
        leaf_node->setHiddenStateDataIndex(getMCTS()->getTreeHiddenStateData().store(HiddenStateData(muzero_output->hidden_state_.data(), muzero_output->hidden_state_.size())));
    } else {
        assert(false);
    }
    if (leaf_node == getMCTS()->getRootNode()) { addNoiseToNodeChildren(leaf_node); }
    if (config::actor_use_gumbel) { gumbel_zero_.sequentialHalving(getMCTS()); }
    if (!defer_search_done_handling && isSearchDone()) { handleSearchDone(); }
}

void ZeroActor::setNetwork(const std::shared_ptr<network::Network>& network)
{
    assert(network);
    alphazero_network_ = nullptr;
    muzero_network_ = nullptr;
    if (network->getNetworkTypeName() == "alphazero") {
        alphazero_network_ = std::static_pointer_cast<AlphaZeroNetwork>(network);
    } else if (network->getNetworkTypeName() == "muzero" || network->getNetworkTypeName() == "muzero_atari") {
        muzero_network_ = std::static_pointer_cast<MuZeroNetwork>(network);
    } else {
        assert(false);
    }
    assert((alphazero_network_ && !muzero_network_) || (!alphazero_network_ && muzero_network_));
}

std::vector<std::pair<std::string, std::string>> ZeroActor::getActionInfo() const
{
    // ignore recording mcts action info if there is no search
    if (getMCTS()->getRootNode()->getCount() > 0) {
        if (!is_full_search_) {
            std::vector<std::pair<std::string, std::string>> action_info;
            action_info.push_back({"V", getMCTSValue()});
            action_info.push_back({"R", getEnvReward()});
            action_info.push_back({"PS", "0"});
            return action_info;
        }
        return BaseActor::getActionInfo();
    }
    return {};
}

std::string ZeroActor::getEnvReward() const
{
    std::ostringstream oss;
    oss << env_.getReward();
    return oss.str();
}

void ZeroActor::step()
{
    assert(alphazero_network_ || muzero_network_);
    int num_simulation = getMCTS()->getNumSimulation();
    int num_simulation_left = std::max(1, getMCTS()->getMaxSimulation() + 1 - num_simulation);
    int batch_size = std::min(config::actor_mcts_think_batch_size,
                              (num_simulation > 0) ? num_simulation_left : 1 /* initial inference for root node */);
    assert(batch_size > 0);

    std::vector<std::tuple<int, utils::Rotation, decltype(mcts_search_data_.node_path_)>> batch_queries; // batch id, rotation, search path
    for (int batch_id = 0; batch_id < batch_size; batch_id++) {
        active_leaf_env_slot_ = batch_id;
        beforeNNEvaluation();
        assert(nn_evaluation_batch_id_ == batch_id);
        const bool is_opp_fetch = getMCTS()->needsOppPolicy(mcts_search_data_.node_path_.back());
        if (is_opp_fetch || mcts_search_data_.node_path_.back()->getVirtualLoss() == 0) {
            batch_queries.emplace_back(nn_evaluation_batch_id_, feature_rotation_, mcts_search_data_.node_path_);
        }
        if (is_opp_fetch) { break; }
        for (auto node : mcts_search_data_.node_path_) { node->addVirtualLoss(); }
    }
    std::vector<std::shared_ptr<NetworkOutput>> network_output;
    if (alphazero_network_) {
        network_output = alphazero_network_->forward(/*need_policy=*/!config::actor_use_sampled_actions);
    } else if (num_simulation == 0) {
        network_output = muzero_network_->initialInference(/*need_policy=*/!config::actor_use_sampled_actions, /*need_logits=*/true);
    } else {
        const bool need_policy = !config::actor_use_sampled_actions || config::actor_sampled_with_replacement;
        const bool need_logits = !config::actor_use_sampled_actions || !config::actor_sampled_with_replacement;
        network_output = muzero_network_->recurrentInference(need_policy, need_logits);
    }
    for (auto& query : batch_queries) {
        nn_evaluation_batch_id_ = std::get<0>(query);
        active_leaf_env_slot_ = nn_evaluation_batch_id_;
        feature_rotation_ = std::get<1>(query);
        mcts_search_data_.node_path_ = std::get<2>(query);
        afterNNEvaluation(network_output[nn_evaluation_batch_id_], true);
        auto virtual_loss = mcts_search_data_.node_path_.back()->getVirtualLoss();
        if (virtual_loss > 0) {
            for (auto node : mcts_search_data_.node_path_) { node->removeVirtualLoss(virtual_loss); }
        }
    }
    active_leaf_env_slot_ = 0;
    std::fill(leaf_env_valid_.begin(), leaf_env_valid_.end(), static_cast<uint8_t>(0));
}

void ZeroActor::handleSearchDone()
{
    mcts_search_data_.selected_node_ = decideActionNode();
    const Action action = getSearchAction();
    std::ostringstream oss;
    oss << "model file name: " << config::nn_file_name << std::endl
        << utils::TimeSystem::getTimeString("[Y/m/d H:i:s.f] ")
        << "move number: " << env_.getActionHistory().size()
        << ", action: " << action.toConsoleString()
        << " (" << action.getActionID() << ")"
        << ", reward: " << env_.getReward()
        << ", player: " << env::playerToChar(action.getPlayer());
    if (config::actor_mcts_value_rescale) { oss << ", value bound: (" << getMCTS()->getTreeValueBound().begin()->first << ", " << getMCTS()->getTreeValueBound().rbegin()->first << ")"; }
    oss << std::endl
        << "  root node info: " << getMCTS()->getRootNode()->toString() << std::endl
        << "action node info: " << mcts_search_data_.selected_node_->toString() << std::endl;
    mcts_search_data_.search_info_ = oss.str();
}

MCTSNode* ZeroActor::decideActionNode()
{
    if (config::actor_use_gumbel) {
        return gumbel_zero_.decideActionNode(getMCTS());
    } else {
        if (config::actor_select_action_by_count) {
            return getMCTS()->selectChildByMaxCount(getMCTS()->getRootNode());
        } else if (config::actor_select_action_by_softmax_count) {
            return getMCTS()->selectChildBySoftmaxCount(getMCTS()->getRootNode(), config::actor_select_action_softmax_temperature);
        }

        assert(false);
        return nullptr;
    }
}

void ZeroActor::addNoiseToNodeChildren(MCTSNode* node)
{
    assert(node && node->getNumChildren() > 0);
    if (!current_use_root_noise_) { return; }
    if (config::actor_use_dirichlet_noise) {
        const float epsilon = config::actor_dirichlet_noise_epsilon;
        std::vector<float> dirichlet_noise = utils::Random::randDirichlet(config::actor_dirichlet_noise_alpha, node->getNumChildren());
        for (int i = 0; i < node->getNumChildren(); ++i) {
            MCTSNode* child = node->getChild(i);
            child->setPolicyNoise(dirichlet_noise[i]);
            child->setPolicy((1 - epsilon) * child->getPolicy() + epsilon * dirichlet_noise[i]);
        }
    } else if (config::actor_use_gumbel_noise) {
        std::vector<float> gumbel_noise = utils::Random::randGumbel(node->getNumChildren());
        for (int i = 0; i < node->getNumChildren(); ++i) {
            MCTSNode* child = node->getChild(i);
            child->setPolicyNoise(gumbel_noise[i]);
            child->setPolicyLogit(child->getPolicyLogit() + gumbel_noise[i]);
        }
    }
}

std::vector<MCTS::ActionCandidate> ZeroActor::sampleActionCandidates(network::FloatView raw_logits, const std::vector<Action>* candidate_actions, env::Player fallback_turn, bool is_root, network::FloatView precomputed_pi /*= network::FloatView()*/) const
{
    const size_t num_candidates = !raw_logits.empty() ? raw_logits.size() : precomputed_pi.size();
    assert(num_candidates > 0);
    assert(!candidate_actions || candidate_actions->size() == num_candidates);
    assert(precomputed_pi.empty() || precomputed_pi.size() == num_candidates);
    auto make_action = [&](size_t idx) -> Action {
        return candidate_actions ? (*candidate_actions)[idx] : Action(static_cast<int>(idx), fallback_turn);
    };

    // Apply root proposal temperature only when exploration noise is enabled (eval & noise-free PCR fast plies stay at tau=1.0)
    const bool explore_root = is_root && current_use_root_noise_ && (config::actor_use_gumbel_noise || config::actor_use_dirichlet_noise);
    const bool use_root_temp = explore_root && config::actor_sampled_root_temperature > 0.0f && std::abs(config::actor_sampled_root_temperature - 1.0f) > 1e-6f;
    const int base_samples = (current_sampled_action_size_ > 0) ? current_sampled_action_size_ : config::actor_sampled_action_size;
    const bool use_root_k = is_root && config::actor_sampled_root_action_size > 0 && (explore_root || (config::actor_sampled_root_apply_without_noise && current_sampled_action_size_ <= 0));
    const int num_samples = std::max(1, use_root_k ? std::max(base_samples, config::actor_sampled_root_action_size) : base_samples);
    std::vector<MCTS::ActionCandidate> action_candidates;

    // Fast path for unmasked interior MuZero nodes with replacement: reuse precomputed softmax pi directly
    // (beta == pi so IS correction is 1.0 and empirical prior is simply count / num_samples).
    if (config::actor_sampled_with_replacement && !use_root_temp && !precomputed_pi.empty()) {
        std::discrete_distribution<size_t> dist(precomputed_pi.begin(), precomputed_pi.end());
        std::vector<size_t> drawn(static_cast<size_t>(num_samples));
        for (int s = 0; s < num_samples; ++s) { drawn[static_cast<size_t>(s)] = dist(utils::Random::generator_); }
        std::sort(drawn.begin(), drawn.end());

        action_candidates.reserve(std::min<size_t>(num_candidates, static_cast<size_t>(num_samples)));
        for (size_t k = 0; k < drawn.size();) {
            const size_t idx = drawn[k];
            size_t cnt = 1;
            while (k + cnt < drawn.size() && drawn[k + cnt] == idx) { ++cnt; }
            const float prior = static_cast<float>(static_cast<double>(cnt) / static_cast<double>(num_samples));
            const float logit = std::log(std::max(prior, 1e-12f));
            action_candidates.emplace_back(make_action(idx), prior, logit);
            k += cnt;
        }
        sort(action_candidates.begin(), action_candidates.end(), [](const MCTS::ActionCandidate& lhs, const MCTS::ActionCandidate& rhs) {
            return lhs.policy_ > rhs.policy_;
        });
        return action_candidates;
    }

    assert(raw_logits.size() == num_candidates);

    float max_logit = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < num_candidates; ++i) { max_logit = std::max(max_logit, raw_logits[i]); }

    std::vector<float> log_pi(num_candidates);
    std::vector<float> pi(num_candidates);
    double sum_exp_pi = 0.0;
    for (size_t i = 0; i < num_candidates; ++i) { sum_exp_pi += std::exp(static_cast<double>(raw_logits[i] - max_logit)); }
    const double log_z_pi = static_cast<double>(max_logit) + std::log(sum_exp_pi);
    for (size_t i = 0; i < num_candidates; ++i) {
        log_pi[i] = static_cast<float>(static_cast<double>(raw_logits[i]) - log_z_pi);
        pi[i] = std::exp(log_pi[i]);
    }

    std::vector<float> log_beta_storage;
    std::vector<float> beta_storage;
    if (use_root_temp) {
        log_beta_storage.resize(num_candidates);
        beta_storage.resize(num_candidates);
        const double inv_temp = 1.0 / static_cast<double>(config::actor_sampled_root_temperature);
        double max_scaled = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < num_candidates; ++i) { max_scaled = std::max(max_scaled, static_cast<double>(raw_logits[i]) * inv_temp); }
        double sum_exp_beta = 0.0;
        for (size_t i = 0; i < num_candidates; ++i) { sum_exp_beta += std::exp(static_cast<double>(raw_logits[i]) * inv_temp - max_scaled); }
        const double log_z_beta = max_scaled + std::log(sum_exp_beta);
        for (size_t i = 0; i < num_candidates; ++i) {
            log_beta_storage[i] = static_cast<float>(static_cast<double>(raw_logits[i]) * inv_temp - log_z_beta);
            beta_storage[i] = std::exp(log_beta_storage[i]);
        }
    }
    const std::vector<float>& log_beta = use_root_temp ? log_beta_storage : log_pi;
    const std::vector<float>& beta = use_root_temp ? beta_storage : pi;

    if (config::actor_sampled_with_replacement) {
        // Hubert et al. (2021) i.i.d. sampling with replacement + exact IS-corrected empirical prior.
        // Using log(prior) as policy_logit avoids double-counting pi_theta in Gumbel Sequential
        // Halving and completed-Q targets since actions are already drawn proportionally to beta.
        std::discrete_distribution<size_t> dist(beta.begin(), beta.end());
        std::vector<size_t> drawn(static_cast<size_t>(num_samples));
        for (int s = 0; s < num_samples; ++s) { drawn[static_cast<size_t>(s)] = dist(utils::Random::generator_); }
        std::sort(drawn.begin(), drawn.end());

        std::vector<size_t> selected_indices;
        selected_indices.reserve(std::min<size_t>(num_candidates, static_cast<size_t>(num_samples)));
        std::vector<double> log_weights;
        log_weights.reserve(selected_indices.capacity());
        double max_log_w = -std::numeric_limits<double>::infinity();
        for (size_t k = 0; k < drawn.size();) {
            const size_t idx = drawn[k];
            size_t cnt = 1;
            while (k + cnt < drawn.size() && drawn[k + cnt] == idx) { ++cnt; }
            const double emp_freq = static_cast<double>(cnt) / static_cast<double>(num_samples);
            const double log_w = std::log(emp_freq) + (use_root_temp ? (static_cast<double>(log_pi[idx]) - static_cast<double>(log_beta[idx])) : 0.0);
            selected_indices.push_back(idx);
            log_weights.push_back(log_w);
            max_log_w = std::max(max_log_w, log_w);
            k += cnt;
        }

        double sum_w = 0.0;
        std::vector<double> weights(selected_indices.size());
        for (size_t k = 0; k < selected_indices.size(); ++k) {
            weights[k] = std::exp(log_weights[k] - max_log_w);
            sum_w += weights[k];
        }

        action_candidates.reserve(selected_indices.size());
        for (size_t k = 0; k < selected_indices.size(); ++k) {
            const size_t idx = selected_indices[k];
            const float prior = static_cast<float>(weights[k] / sum_w);
            const float logit = std::log(std::max(prior, 1e-12f));
            action_candidates.emplace_back(make_action(idx), prior, logit);
        }
    } else {
        // Without-replacement Gumbel-Top-K sampling (or deterministic Top-K at noise-free root eval).
        const size_t num_draw = std::min<size_t>(num_candidates, static_cast<size_t>(num_samples));
        std::vector<size_t> order(num_candidates);
        std::iota(order.begin(), order.end(), 0);
        if (num_draw < num_candidates) {
            if (is_root && !config::actor_use_gumbel_noise && !config::actor_use_dirichlet_noise) {
                std::partial_sort(order.begin(), order.begin() + num_draw, order.end(), [&](size_t a, size_t b) {
                    return raw_logits[a] > raw_logits[b];
                });
            } else {
                const std::vector<float> gumbel = utils::Random::randGumbel(static_cast<int>(num_candidates));
                std::partial_sort(order.begin(), order.begin() + num_draw, order.end(), [&](size_t a, size_t b) {
                    return (log_beta[a] + gumbel[a]) > (log_beta[b] + gumbel[b]);
                });
            }
            order.resize(num_draw);
        }

        double sum_pi = 0.0;
        for (size_t idx : order) { sum_pi += static_cast<double>(pi[idx]); }
        action_candidates.reserve(order.size());
        for (size_t idx : order) {
            const float prior = (sum_pi > 0.0) ? static_cast<float>(static_cast<double>(pi[idx]) / sum_pi) : (1.0f / static_cast<float>(order.size()));
            const float logit = std::log(std::max(prior, 1e-12f));
            action_candidates.emplace_back(make_action(idx), prior, logit);
        }
    }

    sort(action_candidates.begin(), action_candidates.end(), [](const MCTS::ActionCandidate& lhs, const MCTS::ActionCandidate& rhs) {
        return lhs.policy_ > rhs.policy_;
    });
    return action_candidates;
}

std::vector<MCTS::ActionCandidate> ZeroActor::calculateAlphaZeroActionPolicy(const Environment& env_transition, const std::shared_ptr<network::AlphaZeroNetworkOutput>& alphazero_output, const utils::Rotation& rotation, bool is_root /*= false*/)
{
    assert(alphazero_network_);
#if GALCON
    if (alphazero_network_->isMultiselect()) {
        const int num_pcts = alphazero_network_->getNumSendPcts();
        const int p_max = alphazero_network_->getEntityMaxPlanets();
        const int f_side = alphazero_network_->getEntityMaxFleetsPerSide();
        const std::vector<int> legal_targets = env_transition.getLegalPairActions();
        if (legal_targets.empty()) {
            std::cerr << "[WARN] multiselect legal_targets empty! done=" << env_transition.isTerminal()
                      << " is_root=" << is_root
                      << " turn=" << static_cast<int>(env_transition.getTurn())
                      << " hist=" << env_transition.getActionHistory().size() << std::endl;
            std::vector<MCTS::ActionCandidate> fallback;
            fallback.emplace_back(Action::makeMultiselect(env_transition.getTurn(), -1, 0, 0ULL, 0ULL), 1.0f, 0.0f);
            return fallback;
        }

        const size_t num_targets = legal_targets.size();
        std::vector<float> raw_tgt_logits(num_targets);
        float max_tgt_logit = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < num_targets; ++i) {
            const float logit = alphazero_output->policy_logits_[legal_targets[i]];
            raw_tgt_logits[i] = logit;
            if (logit > max_tgt_logit) { max_tgt_logit = logit; }
        }

        std::vector<float> log_pi_tgt(num_targets);
        std::vector<float> pi_tgt(num_targets);
        double sum_exp_pi = 0.0;
        for (size_t i = 0; i < num_targets; ++i) { sum_exp_pi += std::exp(static_cast<double>(raw_tgt_logits[i] - max_tgt_logit)); }
        const double log_z_pi = static_cast<double>(max_tgt_logit) + std::log(sum_exp_pi);
        for (size_t i = 0; i < num_targets; ++i) {
            log_pi_tgt[i] = static_cast<float>(static_cast<double>(raw_tgt_logits[i]) - log_z_pi);
            pi_tgt[i] = std::exp(log_pi_tgt[i]);
        }

        const bool use_root_temp = is_root && current_use_root_noise_ && (config::actor_use_gumbel_noise || config::actor_use_dirichlet_noise) && config::actor_sampled_root_temperature > 0.0f && std::abs(config::actor_sampled_root_temperature - 1.0f) > 1e-6f;
        const double inv_temp = use_root_temp ? (1.0 / static_cast<double>(config::actor_sampled_root_temperature)) : 1.0;

        std::vector<float> log_beta_tgt_storage;
        std::vector<float> beta_tgt_storage;
        if (use_root_temp) {
            log_beta_tgt_storage.resize(num_targets);
            beta_tgt_storage.resize(num_targets);
            double max_s = -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < num_targets; ++i) { max_s = std::max(max_s, static_cast<double>(raw_tgt_logits[i]) * inv_temp); }
            double sum_s = 0.0;
            for (size_t i = 0; i < num_targets; ++i) { sum_s += std::exp(static_cast<double>(raw_tgt_logits[i]) * inv_temp - max_s); }
            const double log_z_beta = max_s + std::log(sum_s);
            for (size_t i = 0; i < num_targets; ++i) {
                log_beta_tgt_storage[i] = static_cast<float>(static_cast<double>(raw_tgt_logits[i]) * inv_temp - log_z_beta);
                beta_tgt_storage[i] = std::exp(log_beta_tgt_storage[i]);
            }
        }
        const std::vector<float>& log_beta_tgt = use_root_temp ? log_beta_tgt_storage : log_pi_tgt;
        const std::vector<float>& beta_tgt = use_root_temp ? beta_tgt_storage : pi_tgt;

        struct CachedSel {
            bool ready = false;
            int draw_count = 0;
            int num_mix = 1;
            int best_mix = 0;
            uint64_t legal_pmask = 0ULL;
            uint64_t legal_fmask = 0ULL;
            int n_legal = 0;
            std::vector<double> mix_logpi;
            std::vector<double> mix_probs;
            std::vector<float> p_logits;
            std::vector<float> f_logits;
            std::vector<std::pair<uint64_t, uint64_t>> seen_masks;
        };
        std::vector<CachedSel> sel_cache(num_targets);

        // Compute base legal planet/fleet masks and sorted fleet targets once per leaf node
        // instead of re-sorting all fleets on every distinct sampled target.
        bool base_legal_ready = false;
        uint64_t base_pmask = 0ULL;
        uint64_t base_fmask = 0ULL;
        int32_t base_fleet_tgts[64];

        auto ensure_sel = [&](size_t tgt_pos) -> CachedSel& {
            CachedSel& entry = sel_cache[tgt_pos];
            if (entry.ready) { return entry; }
            const int tgt_idx = legal_targets[tgt_pos] - 1;
            if (!base_legal_ready) {
                env_transition.getBaseLegalMultiselectState(base_pmask, base_fmask, base_fleet_tgts);
                base_legal_ready = true;
            }
            entry.legal_pmask = (tgt_idx >= 0 && tgt_idx < 64) ? (base_pmask & ~(1ULL << static_cast<unsigned>(tgt_idx))) : base_pmask;
            uint64_t fmask = base_fmask;
            uint64_t rem_f = fmask;
            while (rem_f) {
                const unsigned s = static_cast<unsigned>(__builtin_ctzll(rem_f));
                rem_f &= (rem_f - 1ULL);
                if (base_fleet_tgts[s] == tgt_idx) { fmask &= ~(1ULL << s); }
            }
            entry.legal_fmask = fmask;
            entry.num_mix = alphazero_network_->getMultiselectMixComponents();
            if (entry.num_mix > 1) {
                alphazero_network_->evalMultiselectMixLogits(
                    alphazero_output->ms_feat_, tgt_idx, entry.legal_pmask, entry.legal_fmask,
                    entry.mix_logpi, entry.p_logits, entry.f_logits);
                entry.mix_probs.resize(static_cast<size_t>(entry.num_mix));
                entry.best_mix = 0;
                for (int m = 0; m < entry.num_mix; ++m) {
                    entry.mix_probs[static_cast<size_t>(m)] = std::exp(entry.mix_logpi[static_cast<size_t>(m)]);
                    if (entry.mix_logpi[static_cast<size_t>(m)] > entry.mix_logpi[static_cast<size_t>(entry.best_mix)]) {
                        entry.best_mix = m;
                    }
                }
            } else {
                entry.best_mix = 0;
                entry.mix_logpi.assign(1, 0.0);
                entry.mix_probs.assign(1, 1.0);
                alphazero_network_->evalMultiselectSelLogits(
                    alphazero_output->ms_feat_, tgt_idx, entry.legal_pmask, entry.legal_fmask,
                    entry.p_logits, entry.f_logits);
            }
            int cnt = 0;
            const int p_lim = std::min(p_max, 64);
            for (int i = 0; i < p_lim; ++i) {
                if (entry.legal_pmask & (1ULL << static_cast<unsigned>(i))) { ++cnt; }
            }
            const int f_lim = std::min(f_side, 64);
            for (int s = 0; s < f_lim; ++s) {
                if (entry.legal_fmask & (1ULL << static_cast<unsigned>(s))) { ++cnt; }
            }
            entry.n_legal = std::max(1, cnt);
            entry.ready = true;
            return entry;
        };

        auto log_sigmoid = [](double x) -> double {
            return (x >= 0.0) ? (-std::log1p(std::exp(-x))) : (x - std::log1p(std::exp(x)));
        };

        auto compute_mean_bern_logp = [&](const CachedSel& sel, uint64_t pmask, uint64_t fmask) -> double {
            const int p_lim = std::min(p_max, 64);
            const int f_lim = std::min(f_side, 64);
            if (sel.num_mix <= 1) {
                double sum_lp = 0.0;
                for (int i = 0; i < p_lim; ++i) {
                    const uint64_t bit = 1ULL << static_cast<unsigned>(i);
                    if ((sel.legal_pmask & bit) == 0ULL) { continue; }
                    const double l = static_cast<double>(sel.p_logits[static_cast<size_t>(i)]);
                    sum_lp += (pmask & bit) ? log_sigmoid(l) : log_sigmoid(-l);
                }
                for (int s = 0; s < f_lim; ++s) {
                    const uint64_t bit = 1ULL << static_cast<unsigned>(s);
                    if ((sel.legal_fmask & bit) == 0ULL) { continue; }
                    const double l = static_cast<double>(sel.f_logits[static_cast<size_t>(s)]);
                    sum_lp += (fmask & bit) ? log_sigmoid(l) : log_sigmoid(-l);
                }
                return sum_lp / static_cast<double>(sel.n_legal);
            }
            // Exact non-empty Bernoulli mixture log-probability: logsumexp_m(log pi_m + log P_Bern+^(m)(S | d))
            double comp_lp[16];
            double max_c = -std::numeric_limits<double>::infinity();
            for (int m = 0; m < sel.num_mix; ++m) {
                const float* p_row = sel.p_logits.data() + static_cast<size_t>(m * p_max);
                const float* f_row = sel.f_logits.data() + static_cast<size_t>(m * f_side);
                double sum_raw = 0.0;
                double sum_empty = 0.0;
                for (int i = 0; i < p_lim; ++i) {
                    const uint64_t bit = 1ULL << static_cast<unsigned>(i);
                    if ((sel.legal_pmask & bit) == 0ULL) { continue; }
                    const double l = static_cast<double>(p_row[i]);
                    const double lo = log_sigmoid(-l);
                    sum_empty += lo;
                    sum_raw += (pmask & bit) ? log_sigmoid(l) : lo;
                }
                for (int s = 0; s < f_lim; ++s) {
                    const uint64_t bit = 1ULL << static_cast<unsigned>(s);
                    if ((sel.legal_fmask & bit) == 0ULL) { continue; }
                    const double l = static_cast<double>(f_row[s]);
                    const double lo = log_sigmoid(-l);
                    sum_empty += lo;
                    sum_raw += (fmask & bit) ? log_sigmoid(l) : lo;
                }
                const double log_p_empty = std::min(sum_empty, -1e-7);
                const double log_p_nonempty = std::log(std::max(1e-12, -std::expm1(log_p_empty)));
                const double v = sel.mix_logpi[static_cast<size_t>(m)] + (sum_raw - log_p_nonempty);
                comp_lp[m] = v;
                if (v > max_c) { max_c = v; }
            }
            double sum_e = 0.0;
            for (int m = 0; m < sel.num_mix; ++m) { sum_e += std::exp(comp_lp[m] - max_c); }
            return (max_c + std::log(sum_e)) / static_cast<double>(sel.n_legal);
        };

        auto fallback_best_entity = [&](const CachedSel& sel, int comp_m, uint64_t& pmask, uint64_t& fmask) {
            const float* p_row = sel.p_logits.data() + static_cast<size_t>(comp_m * p_max);
            const float* f_row = sel.f_logits.data() + static_cast<size_t>(comp_m * f_side);
            float best_l = -std::numeric_limits<float>::infinity();
            bool best_is_fleet = false;
            int best_idx = -1;
            const int p_lim = std::min(p_max, 64);
            for (int i = 0; i < p_lim; ++i) {
                if ((sel.legal_pmask & (1ULL << static_cast<unsigned>(i))) == 0ULL) { continue; }
                if (p_row[i] > best_l) {
                    best_l = p_row[i];
                    best_is_fleet = false;
                    best_idx = i;
                }
            }
            const int f_lim = std::min(f_side, 64);
            for (int s = 0; s < f_lim; ++s) {
                if ((sel.legal_fmask & (1ULL << static_cast<unsigned>(s))) == 0ULL) { continue; }
                if (f_row[s] > best_l) {
                    best_l = f_row[s];
                    best_is_fleet = true;
                    best_idx = s;
                }
            }
            if (best_idx >= 0) {
                if (best_is_fleet) {
                    fmask |= (1ULL << static_cast<unsigned>(best_idx));
                } else {
                    pmask |= (1ULL << static_cast<unsigned>(best_idx));
                }
            }
        };

        std::vector<float> raw_pct;
        auto pick_pct = [&](int tgt_idx, uint64_t pmask, bool greedy, double pct_inv_temp, int& out_pct_idx, double& out_log_pi_pct) {
            if (pmask == 0ULL || num_pcts <= 1) {
                out_pct_idx = 0;
                out_log_pi_pct = 0.0;
                return;
            }
            const int min_pct = env_transition.getMinLegalPctIdxForPlanetMask(pmask);
            alphazero_network_->evalMultiselectPctLogits(alphazero_output->ms_feat_, tgt_idx, pmask, raw_pct);
            const int legal_cnt = std::max(1, num_pcts - min_pct);
            float max_l = -std::numeric_limits<float>::infinity();
            int best_k = 0;
            for (int k = 0; k < legal_cnt; ++k) {
                if (raw_pct[static_cast<size_t>(min_pct + k)] > max_l) {
                    max_l = raw_pct[static_cast<size_t>(min_pct + k)];
                    best_k = k;
                }
            }
            double sum_e = 0.0;
            for (int k = 0; k < legal_cnt; ++k) {
                sum_e += std::exp(static_cast<double>(raw_pct[static_cast<size_t>(min_pct + k)] - max_l));
            }
            const double log_z = static_cast<double>(max_l) + std::log(sum_e);

            if (greedy) {
                out_pct_idx = min_pct + best_k;
                out_log_pi_pct = static_cast<double>(raw_pct[static_cast<size_t>(out_pct_idx)]) - log_z;
                return;
            }
            std::vector<double> beta_p(static_cast<size_t>(legal_cnt));
            double max_s = -std::numeric_limits<double>::infinity();
            for (int k = 0; k < legal_cnt; ++k) {
                max_s = std::max(max_s, static_cast<double>(raw_pct[static_cast<size_t>(min_pct + k)]) * pct_inv_temp);
            }
            for (int k = 0; k < legal_cnt; ++k) {
                beta_p[static_cast<size_t>(k)] = std::exp(static_cast<double>(raw_pct[static_cast<size_t>(min_pct + k)]) * pct_inv_temp - max_s);
            }
            std::discrete_distribution<int> pct_dist(beta_p.begin(), beta_p.end());
            const int chosen_k = pct_dist(utils::Random::generator_);
            out_pct_idx = min_pct + chosen_k;
            out_log_pi_pct = static_cast<double>(raw_pct[static_cast<size_t>(out_pct_idx)]) - log_z;
        };

        const bool allow_joint = env_transition.isMultiselectAllowJoint();
        const double inv_mask_temp_cfg = 1.0 / static_cast<double>(std::max(1e-3f, config::actor_multiselect_mask_temp));
        auto enforce_joint = [&](const CachedSel& sel, int comp_m, uint64_t& pmask, uint64_t& fmask, bool greedy_draw) {
            if (allow_joint || pmask == 0ULL || fmask == 0ULL) { return; }
            const float* p_row = sel.p_logits.data() + static_cast<size_t>(comp_m * p_max);
            const float* f_row = sel.f_logits.data() + static_cast<size_t>(comp_m * f_side);
            float best_p = -std::numeric_limits<float>::infinity();
            const int p_lim = std::min(p_max, 64);
            for (int i = 0; i < p_lim; ++i) {
                if ((pmask & (1ULL << static_cast<unsigned>(i))) && p_row[i] > best_p) {
                    best_p = p_row[i];
                }
            }
            float best_f = -std::numeric_limits<float>::infinity();
            const int f_lim = std::min(f_side, 64);
            for (int f = 0; f < f_lim; ++f) {
                if ((fmask & (1ULL << static_cast<unsigned>(f))) && f_row[f] > best_f) {
                    best_f = f_row[f];
                }
            }
            bool pick_fleets = false;
            if (greedy_draw) {
                pick_fleets = (best_f > best_p);
            } else {
                const double pf = 1.0 / (1.0 + std::exp(-static_cast<double>(best_f - best_p) * inv_mask_temp_cfg));
                pick_fleets = (utils::Random::randReal() < pf);
            }
            if (pick_fleets) {
                pmask = 0ULL;
            } else {
                fmask = 0ULL;
            }
        };

        // Fast deterministic raw-policy path (e.g., eval --simulations 0)
        if (config::actor_num_simulation <= 1 && !use_root_temp && !config::actor_use_gumbel_noise && !config::actor_use_dirichlet_noise) {
            size_t best_pos = 0;
            for (size_t i = 1; i < num_targets; ++i) {
                if (raw_tgt_logits[i] > raw_tgt_logits[best_pos]) { best_pos = i; }
            }
            const int tid = legal_targets[best_pos];
            Action best_act;
            if (tid == 0) {
                best_act = Action::makeMultiselect(env_transition.getTurn(), -1, 0, 0ULL, 0ULL);
            } else {
                const int t = tid - 1;
                const CachedSel& sel = ensure_sel(best_pos);
                const int comp_m = sel.best_mix;
                const float* p_row = sel.p_logits.data() + static_cast<size_t>(comp_m * p_max);
                const float* f_row = sel.f_logits.data() + static_cast<size_t>(comp_m * f_side);
                uint64_t pmask = 0ULL, fmask = 0ULL;
                const int p_lim = std::min(p_max, 64);
                for (int i = 0; i < p_lim; ++i) {
                    const uint64_t bit = 1ULL << static_cast<unsigned>(i);
                    if ((sel.legal_pmask & bit) && p_row[i] > 0.0f) { pmask |= bit; }
                }
                const int f_lim = std::min(f_side, 64);
                for (int s = 0; s < f_lim; ++s) {
                    const uint64_t bit = 1ULL << static_cast<unsigned>(s);
                    if ((sel.legal_fmask & bit) && f_row[s] > 0.0f) { fmask |= bit; }
                }
                enforce_joint(sel, comp_m, pmask, fmask, /*greedy_draw=*/true);
                if (pmask == 0ULL && fmask == 0ULL) { fallback_best_entity(sel, comp_m, pmask, fmask); }
                int pct_idx = 0;
                double dummy_lp = 0.0;
                pick_pct(t, pmask, /*greedy=*/true, 1.0, pct_idx, dummy_lp);
                best_act = Action::makeMultiselect(env_transition.getTurn(), static_cast<int16_t>(t), static_cast<int8_t>(pct_idx), pmask, fmask);
            }
            std::vector<MCTS::ActionCandidate> out;
            out.emplace_back(best_act, 1.0f, 0.0f);
            return out;
        }

        const bool explore_root = is_root && current_use_root_noise_ && (config::actor_use_gumbel_noise || config::actor_use_dirichlet_noise);
        const int base_samples = (current_sampled_action_size_ > 0) ? current_sampled_action_size_ : config::actor_sampled_action_size;
        const bool use_root_k = is_root && config::actor_sampled_root_action_size > 0 && (explore_root || (config::actor_sampled_root_apply_without_noise && current_sampled_action_size_ <= 0));
        const int num_samples = std::max(1, use_root_k ? std::max(base_samples, config::actor_sampled_root_action_size) : base_samples);
        const double inv_mask_temp = explore_root ? inv_mask_temp_cfg : 1.0;
        const double inv_pct_temp = (explore_root && config::actor_multiselect_pct_temp > 0.0f)
                                        ? (1.0 / static_cast<double>(std::max(1e-3f, config::actor_multiselect_pct_temp)))
                                        : inv_temp;
        const bool greedy_first = config::actor_multiselect_greedy_first_draw || !explore_root;
        const bool greedy_first_pct = (config::actor_multiselect_greedy_first_draw && config::actor_multiselect_greedy_first_pct) || !explore_root;
        const bool flip_on_collision = explore_root && config::actor_multiselect_flip_on_collision;
        const double w_mask = static_cast<double>(config::actor_multiselect_mask_prior_weight);
        const double w_pct = static_cast<double>(config::actor_multiselect_pct_prior_weight);
        std::discrete_distribution<size_t> tgt_dist(beta_tgt.begin(), beta_tgt.end());

        auto has_seen_mask = [](const std::vector<std::pair<uint64_t, uint64_t>>& seen, uint64_t pm, uint64_t fm) -> bool {
            for (const auto& kv : seen) {
                if (kv.first == pm && kv.second == fm) { return true; }
            }
            return false;
        };

        auto try_flip_borderline_entity = [&](const CachedSel& sel, int comp_m, uint64_t& pmask, uint64_t& fmask) {
            const float* p_row = sel.p_logits.data() + static_cast<size_t>(comp_m * p_max);
            const float* f_row = sel.f_logits.data() + static_cast<size_t>(comp_m * f_side);
            struct FlipCand {
                uint64_t pm;
                uint64_t fm;
                double lw;
            };
            std::vector<FlipCand> cands;
            const int p_lim = std::min(p_max, 64);
            const int f_lim = std::min(f_side, 64);
            cands.reserve(static_cast<size_t>(sel.n_legal));
            double max_lw = -std::numeric_limits<double>::infinity();

            for (int i = 0; i < p_lim; ++i) {
                const uint64_t bit = 1ULL << static_cast<unsigned>(i);
                if ((sel.legal_pmask & bit) == 0ULL) { continue; }
                const uint64_t new_pm = pmask ^ bit;
                const uint64_t new_fm = fmask;
                if (new_pm == 0ULL && new_fm == 0ULL) { continue; }
                if (!allow_joint && new_pm != 0ULL && new_fm != 0ULL) { continue; }
                if (has_seen_mask(sel.seen_masks, new_pm, new_fm)) { continue; }
                const double lw = -std::abs(static_cast<double>(p_row[i])) * inv_mask_temp;
                cands.push_back({new_pm, new_fm, lw});
                if (lw > max_lw) { max_lw = lw; }
            }
            for (int f = 0; f < f_lim; ++f) {
                const uint64_t bit = 1ULL << static_cast<unsigned>(f);
                if ((sel.legal_fmask & bit) == 0ULL) { continue; }
                const uint64_t new_pm = pmask;
                const uint64_t new_fm = fmask ^ bit;
                if (new_pm == 0ULL && new_fm == 0ULL) { continue; }
                if (!allow_joint && new_pm != 0ULL && new_fm != 0ULL) { continue; }
                if (has_seen_mask(sel.seen_masks, new_pm, new_fm)) { continue; }
                const double lw = -std::abs(static_cast<double>(f_row[f])) * inv_mask_temp;
                cands.push_back({new_pm, new_fm, lw});
                if (lw > max_lw) { max_lw = lw; }
            }
            if (cands.empty()) { return; }
            std::vector<double> w(cands.size());
            for (size_t i = 0; i < cands.size(); ++i) {
                w[i] = std::exp(cands[i].lw - max_lw);
            }
            std::discrete_distribution<size_t> flip_dist(w.begin(), w.end());
            const size_t pick = flip_dist(utils::Random::generator_);
            pmask = cands[pick].pm;
            fmask = cands[pick].fm;
        };

        struct DrawnMS {
            size_t tgt_pos;
            int16_t tgt_idx;
            int8_t pct_idx;
            uint64_t pmask;
            uint64_t fmask;
            double within_score;
        };
        std::vector<DrawnMS> draws;
        draws.reserve(static_cast<size_t>(num_samples));

        const int prop_mode = config::actor_multiselect_prop_draw_mode;
        const bool use_prop_draw = !explore_root && !use_root_temp &&
                                   (prop_mode == 1 || prop_mode == 2 ||
                                    (is_root && (prop_mode == 3 || prop_mode == 4)));
        std::vector<size_t> prop_tpos;
        if (use_prop_draw) {
            const bool use_webster = (prop_mode == 2 || prop_mode == 4);
            prop_tpos.resize(static_cast<size_t>(num_samples), 0);
            std::vector<int> alloc_cnt(num_targets, 0);
            for (int s = 0; s < num_samples; ++s) {
                size_t best_j = 0;
                double best_sc = -1.0;
                for (size_t j = 0; j < num_targets; ++j) {
                    const double denom = use_webster ? (2.0 * static_cast<double>(alloc_cnt[j]) + 1.0)
                                                     : (static_cast<double>(alloc_cnt[j]) + 1.0);
                    const double sc = static_cast<double>(pi_tgt[j]) / denom;
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_j = j;
                    }
                }
                ++alloc_cnt[best_j];
                prop_tpos[static_cast<size_t>(s)] = best_j;
            }
        }

        for (int s = 0; s < num_samples; ++s) {
            const size_t tgt_pos = use_prop_draw ? prop_tpos[static_cast<size_t>(s)] : tgt_dist(utils::Random::generator_);
            const int tid = legal_targets[tgt_pos];
            if (tid == 0) {
                draws.push_back({tgt_pos, -1, 0, 0ULL, 0ULL, 0.0});
                continue;
            }
            const int t = tid - 1;
            CachedSel& sel = ensure_sel(tgt_pos);
            uint64_t pmask = 0ULL;
            uint64_t fmask = 0ULL;
            const bool greedy_draw = (sel.draw_count == 0) && greedy_first;
            const bool greedy_pct_draw = (sel.draw_count == 0) && greedy_first_pct;
            int comp_m = sel.best_mix;
            if (!greedy_draw && sel.num_mix > 1) {
                std::discrete_distribution<int> mix_dist(sel.mix_probs.begin(), sel.mix_probs.end());
                comp_m = mix_dist(utils::Random::generator_);
            }
            const float* p_row = sel.p_logits.data() + static_cast<size_t>(comp_m * p_max);
            const float* f_row = sel.f_logits.data() + static_cast<size_t>(comp_m * f_side);
            const int p_lim = std::min(p_max, 64);
            const int f_lim = std::min(f_side, 64);

            if (greedy_draw) {
                for (int i = 0; i < p_lim; ++i) {
                    const uint64_t bit = 1ULL << static_cast<unsigned>(i);
                    if ((sel.legal_pmask & bit) && p_row[i] > 0.0f) { pmask |= bit; }
                }
                for (int f = 0; f < f_lim; ++f) {
                    const uint64_t bit = 1ULL << static_cast<unsigned>(f);
                    if ((sel.legal_fmask & bit) && f_row[f] > 0.0f) { fmask |= bit; }
                }
            } else {
                for (int i = 0; i < p_lim; ++i) {
                    const uint64_t bit = 1ULL << static_cast<unsigned>(i);
                    if ((sel.legal_pmask & bit) == 0ULL) { continue; }
                    const double prob = 1.0 / (1.0 + std::exp(-static_cast<double>(p_row[i]) * inv_mask_temp));
                    if (utils::Random::randReal() < prob) { pmask |= bit; }
                }
                for (int f = 0; f < f_lim; ++f) {
                    const uint64_t bit = 1ULL << static_cast<unsigned>(f);
                    if ((sel.legal_fmask & bit) == 0ULL) { continue; }
                    const double prob = 1.0 / (1.0 + std::exp(-static_cast<double>(f_row[f]) * inv_mask_temp));
                    if (utils::Random::randReal() < prob) { fmask |= bit; }
                }
            }
            enforce_joint(sel, comp_m, pmask, fmask, greedy_draw);
            if (pmask == 0ULL && fmask == 0ULL) { fallback_best_entity(sel, comp_m, pmask, fmask); }
            if (flip_on_collision && !sel.seen_masks.empty() && has_seen_mask(sel.seen_masks, pmask, fmask)) {
                try_flip_borderline_entity(sel, comp_m, pmask, fmask);
            }
            if (flip_on_collision && !has_seen_mask(sel.seen_masks, pmask, fmask)) {
                sel.seen_masks.emplace_back(pmask, fmask);
            }

            int pct_idx = 0;
            double log_pi_pct = 0.0;
            pick_pct(t, pmask, greedy_pct_draw, inv_pct_temp, pct_idx, log_pi_pct);
            ++sel.draw_count;

            const double mean_bern_lp = compute_mean_bern_logp(sel, pmask, fmask);
            const double within_score = w_mask * mean_bern_lp + w_pct * log_pi_pct;
            draws.push_back({tgt_pos, static_cast<int16_t>(t), static_cast<int8_t>(pct_idx), pmask, fmask, within_score});
        }

        // Group draws by target, then deduplicate (pct_idx, pmask, fmask) within each target.
        // Target budget W_t = (N_t / K) * (pi_tgt / beta_tgt) preserves exact target-level
        // prior mass with zero length-bias against PASS and zero multi-mask target inflation.
        std::sort(draws.begin(), draws.end(), [](const DrawnMS& a, const DrawnMS& b) {
            return std::tie(a.tgt_pos, a.pct_idx, a.pmask, a.fmask) < std::tie(b.tgt_pos, b.pct_idx, b.pmask, b.fmask);
        });

        struct UniqueCand {
            Action action;
            double log_w;
        };
        std::vector<UniqueCand> uniques;
        uniques.reserve(draws.size());
        double max_log_w = -std::numeric_limits<double>::infinity();

        for (size_t i = 0; i < draws.size();) {
            const size_t tpos = draws[i].tgt_pos;
            size_t t_end = i;
            while (t_end < draws.size() && draws[t_end].tgt_pos == tpos) { ++t_end; }
            const size_t n_t = t_end - i;
            const double log_W_t = use_prop_draw
                                       ? static_cast<double>(log_pi_tgt[tpos])
                                       : (std::log(static_cast<double>(n_t) / static_cast<double>(num_samples)) +
                                          (use_root_temp ? (static_cast<double>(log_pi_tgt[tpos]) - static_cast<double>(log_beta_tgt[tpos])) : 0.0));

            struct SubCand {
                int16_t tgt_idx;
                int8_t pct_idx;
                uint64_t pmask;
                uint64_t fmask;
                double s_val;
            };
            std::vector<SubCand> subs;
            double max_s = -std::numeric_limits<double>::infinity();
            for (size_t k = i; k < t_end;) {
                size_t cnt = 1;
                while (k + cnt < t_end &&
                       draws[k + cnt].pct_idx == draws[k].pct_idx &&
                       draws[k + cnt].pmask == draws[k].pmask &&
                       draws[k + cnt].fmask == draws[k].fmask) {
                    ++cnt;
                }
                const double s_val = std::log(static_cast<double>(cnt)) + draws[k].within_score;
                subs.push_back({draws[k].tgt_idx, draws[k].pct_idx, draws[k].pmask, draws[k].fmask, s_val});
                if (s_val > max_s) { max_s = s_val; }
                k += cnt;
            }
            double sum_exp_s = 0.0;
            for (const auto& sc : subs) { sum_exp_s += std::exp(sc.s_val - max_s); }
            const double log_z_s = max_s + std::log(sum_exp_s);
            for (const auto& sc : subs) {
                const double lw = log_W_t + (sc.s_val - log_z_s);
                uniques.push_back({Action::makeMultiselect(env_transition.getTurn(), sc.tgt_idx, sc.pct_idx, sc.pmask, sc.fmask), lw});
                if (lw > max_log_w) { max_log_w = lw; }
            }
            i = t_end;
        }

        double sum_w = 0.0;
        std::vector<double> weights(uniques.size());
        for (size_t k = 0; k < uniques.size(); ++k) {
            weights[k] = std::exp(uniques[k].log_w - max_log_w);
            sum_w += weights[k];
        }

        std::vector<MCTS::ActionCandidate> action_candidates;
        action_candidates.reserve(uniques.size());
        for (size_t k = 0; k < uniques.size(); ++k) {
            const float prior = static_cast<float>(weights[k] / sum_w);
            const float logit = std::log(std::max(prior, 1e-12f));
            action_candidates.emplace_back(uniques[k].action, prior, logit);
        }
        sort(action_candidates.begin(), action_candidates.end(), [](const MCTS::ActionCandidate& lhs, const MCTS::ActionCandidate& rhs) {
            return lhs.policy_ > rhs.policy_;
        });
        return action_candidates;
    }

    if (alphazero_network_->hasPctHead()) {
        const int num_pcts = alphazero_network_->getNumSendPcts();
        const int grid_cells = env_transition.getGridCells();
        const int pair_count = env_transition.getPairActionCount();
        const std::vector<int> legal_pairs = env_transition.getLegalPairActions();
        assert(!legal_pairs.empty());

        const size_t num_pairs = legal_pairs.size();
        std::vector<float> raw_pair_logits(num_pairs);
        float max_pair_logit = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < num_pairs; ++i) {
            const int rot_pair_id = env_transition.getRotatePairAction(legal_pairs[i], rotation);
            const float logit = alphazero_output->policy_logits_[rot_pair_id];
            raw_pair_logits[i] = logit;
            if (logit > max_pair_logit) { max_pair_logit = logit; }
        }

        std::vector<float> log_pi_pair(num_pairs);
        std::vector<float> pi_pair(num_pairs);
        double sum_exp_pi = 0.0;
        for (size_t i = 0; i < num_pairs; ++i) { sum_exp_pi += std::exp(static_cast<double>(raw_pair_logits[i] - max_pair_logit)); }
        const double log_z_pi = static_cast<double>(max_pair_logit) + std::log(sum_exp_pi);
        for (size_t i = 0; i < num_pairs; ++i) {
            log_pi_pair[i] = static_cast<float>(static_cast<double>(raw_pair_logits[i]) - log_z_pi);
            pi_pair[i] = std::exp(log_pi_pair[i]);
        }

        const bool use_root_temp = is_root && current_use_root_noise_ && (config::actor_use_gumbel_noise || config::actor_use_dirichlet_noise) && config::actor_sampled_root_temperature > 0.0f && std::abs(config::actor_sampled_root_temperature - 1.0f) > 1e-6f;
        const double inv_temp = use_root_temp ? (1.0 / static_cast<double>(config::actor_sampled_root_temperature)) : 1.0;

        std::vector<float> log_beta_pair_storage;
        std::vector<float> beta_pair_storage;
        if (use_root_temp) {
            log_beta_pair_storage.resize(num_pairs);
            beta_pair_storage.resize(num_pairs);
            double max_s = -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < num_pairs; ++i) { max_s = std::max(max_s, static_cast<double>(raw_pair_logits[i]) * inv_temp); }
            double sum_s = 0.0;
            for (size_t i = 0; i < num_pairs; ++i) { sum_s += std::exp(static_cast<double>(raw_pair_logits[i]) * inv_temp - max_s); }
            const double log_z_beta = max_s + std::log(sum_s);
            for (size_t i = 0; i < num_pairs; ++i) {
                log_beta_pair_storage[i] = static_cast<float>(static_cast<double>(raw_pair_logits[i]) * inv_temp - log_z_beta);
                beta_pair_storage[i] = std::exp(log_beta_pair_storage[i]);
            }
        }
        const std::vector<float>& log_beta_pair = use_root_temp ? log_beta_pair_storage : log_pi_pair;
        const std::vector<float>& beta_pair = use_root_temp ? beta_pair_storage : pi_pair;

        std::vector<float> glob_proj;
        alphazero_network_->computePctGlobalProj(alphazero_output->pct_feat_, glob_proj);

        struct CachedPctDist {
            bool ready = false;
            int min_pct = 0;
            std::vector<float> log_pi;
            std::vector<float> log_beta;
            std::vector<float> beta;
        };
        std::vector<CachedPctDist> pct_cache(num_pairs);
        std::vector<float> raw_pct;

        auto ensure_pct = [&](size_t pair_idx) -> const CachedPctDist& {
            CachedPctDist& entry = pct_cache[pair_idx];
            if (entry.ready) { return entry; }
            const int rem = legal_pairs[pair_idx] - 1;
            const int src = rem / grid_cells;
            const int dst = rem % grid_cells;
            const int min_pct = env_transition.getMinLegalPctIdx(src);
            assert(min_pct >= 0 && min_pct < num_pcts);
            const int rot_src = env_transition.getRotatePosition(src, rotation);
            const int rot_dst = env_transition.getRotatePosition(dst, rotation);
            alphazero_network_->evalPctLogits(alphazero_output->pct_feat_, glob_proj, rot_src, rot_dst, raw_pct);

            const int legal_cnt = num_pcts - min_pct;
            entry.min_pct = min_pct;
            entry.log_pi.resize(static_cast<size_t>(legal_cnt));
            float max_l = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < legal_cnt; ++k) { max_l = std::max(max_l, raw_pct[min_pct + k]); }
            double sum_e = 0.0;
            for (int k = 0; k < legal_cnt; ++k) { sum_e += std::exp(static_cast<double>(raw_pct[min_pct + k] - max_l)); }
            const double log_z = static_cast<double>(max_l) + std::log(sum_e);
            for (int k = 0; k < legal_cnt; ++k) {
                entry.log_pi[k] = static_cast<float>(static_cast<double>(raw_pct[min_pct + k]) - log_z);
            }

            if (use_root_temp) {
                entry.log_beta.resize(static_cast<size_t>(legal_cnt));
                entry.beta.resize(static_cast<size_t>(legal_cnt));
                double max_s = -std::numeric_limits<double>::infinity();
                for (int k = 0; k < legal_cnt; ++k) { max_s = std::max(max_s, static_cast<double>(raw_pct[min_pct + k]) * inv_temp); }
                double sum_s = 0.0;
                for (int k = 0; k < legal_cnt; ++k) { sum_s += std::exp(static_cast<double>(raw_pct[min_pct + k]) * inv_temp - max_s); }
                const double log_zb = max_s + std::log(sum_s);
                for (int k = 0; k < legal_cnt; ++k) {
                    entry.log_beta[k] = static_cast<float>(static_cast<double>(raw_pct[min_pct + k]) * inv_temp - log_zb);
                    entry.beta[k] = std::exp(entry.log_beta[k]);
                }
            } else {
                entry.log_beta = entry.log_pi;
                entry.beta.resize(static_cast<size_t>(legal_cnt));
                for (int k = 0; k < legal_cnt; ++k) { entry.beta[k] = std::exp(entry.log_pi[k]); }
            }
            entry.ready = true;
            return entry;
        };

        // Fast two-stage i.i.d. sampling with replacement + exact chain-rule IS correction.
        if (config::actor_use_sampled_actions && config::actor_sampled_with_replacement) {
            const bool explore_root = is_root && current_use_root_noise_ && (config::actor_use_gumbel_noise || config::actor_use_dirichlet_noise);
            const int base_samples = (current_sampled_action_size_ > 0) ? current_sampled_action_size_ : config::actor_sampled_action_size;
            const bool use_root_k = is_root && config::actor_sampled_root_action_size > 0 && (explore_root || (config::actor_sampled_root_apply_without_noise && current_sampled_action_size_ <= 0));
            const int num_samples = std::max(1, use_root_k ? std::max(base_samples, config::actor_sampled_root_action_size) : base_samples);
            std::discrete_distribution<size_t> pair_dist(beta_pair.begin(), beta_pair.end());

            struct DrawnAction {
                int action_id;
                double log_pi;
                double log_beta;
            };
            std::vector<DrawnAction> draws;
            draws.reserve(static_cast<size_t>(num_samples));

            for (int s = 0; s < num_samples; ++s) {
                const size_t pair_idx = pair_dist(utils::Random::generator_);
                const int pair_id = legal_pairs[pair_idx];
                if (pair_id == 0) {
                    draws.push_back({0, static_cast<double>(log_pi_pair[pair_idx]), static_cast<double>(log_beta_pair[pair_idx])});
                } else if (pair_id > pair_count) {
                    const int rem = pair_id - 1 - pair_count;
                    const int full_id = 1 + num_pcts * pair_count + rem;
                    draws.push_back({full_id, static_cast<double>(log_pi_pair[pair_idx]), static_cast<double>(log_beta_pair[pair_idx])});
                } else {
                    const int rem = pair_id - 1;
                    const CachedPctDist& pd = ensure_pct(pair_idx);
                    std::discrete_distribution<int> pct_dist(pd.beta.begin(), pd.beta.end());
                    const int offset = pct_dist(utils::Random::generator_);
                    const int pct_idx = pd.min_pct + offset;
                    const int full_id = 1 + pct_idx * pair_count + rem;
                    const double lp = static_cast<double>(log_pi_pair[pair_idx]) + static_cast<double>(pd.log_pi[offset]);
                    const double lb = static_cast<double>(log_beta_pair[pair_idx]) + static_cast<double>(pd.log_beta[offset]);
                    draws.push_back({full_id, lp, lb});
                }
            }

            std::sort(draws.begin(), draws.end(), [](const DrawnAction& a, const DrawnAction& b) {
                return a.action_id < b.action_id;
            });

            std::vector<int> unique_ids;
            std::vector<double> log_weights;
            unique_ids.reserve(draws.size());
            log_weights.reserve(draws.size());
            double max_log_w = -std::numeric_limits<double>::infinity();
            for (size_t k = 0; k < draws.size();) {
                const int aid = draws[k].action_id;
                size_t cnt = 1;
                while (k + cnt < draws.size() && draws[k + cnt].action_id == aid) { ++cnt; }
                const double emp_freq = static_cast<double>(cnt) / static_cast<double>(num_samples);
                const double log_w = std::log(emp_freq) + (use_root_temp ? (draws[k].log_pi - draws[k].log_beta) : 0.0);
                unique_ids.push_back(aid);
                log_weights.push_back(log_w);
                if (log_w > max_log_w) { max_log_w = log_w; }
                k += cnt;
            }

            double sum_w = 0.0;
            std::vector<double> weights(unique_ids.size());
            for (size_t k = 0; k < unique_ids.size(); ++k) {
                weights[k] = std::exp(log_weights[k] - max_log_w);
                sum_w += weights[k];
            }

            std::vector<MCTS::ActionCandidate> action_candidates;
            action_candidates.reserve(unique_ids.size());
            for (size_t k = 0; k < unique_ids.size(); ++k) {
                const float prior = static_cast<float>(weights[k] / sum_w);
                const float logit = std::log(std::max(prior, 1e-12f));
                action_candidates.emplace_back(Action(unique_ids[k], env_transition.getTurn()), prior, logit);
            }
            sort(action_candidates.begin(), action_candidates.end(), [](const MCTS::ActionCandidate& lhs, const MCTS::ActionCandidate& rhs) {
                return lhs.policy_ > rhs.policy_;
            });
            return action_candidates;
        }

        // Exact joint enumeration over all legal (pair, pct) actions (non-sampled or without-replacement)
        std::vector<Action> joint_actions;
        std::vector<float> joint_log_pi;
        joint_actions.reserve(num_pairs * static_cast<size_t>(num_pcts));
        joint_log_pi.reserve(num_pairs * static_cast<size_t>(num_pcts));
        for (size_t i = 0; i < num_pairs; ++i) {
            const int pair_id = legal_pairs[i];
            if (pair_id == 0) {
                joint_actions.emplace_back(0, env_transition.getTurn());
                joint_log_pi.push_back(log_pi_pair[i]);
            } else if (pair_id > pair_count) {
                const int rem = pair_id - 1 - pair_count;
                joint_actions.emplace_back(1 + num_pcts * pair_count + rem, env_transition.getTurn());
                joint_log_pi.push_back(log_pi_pair[i]);
            } else {
                const int rem = pair_id - 1;
                const CachedPctDist& pd = ensure_pct(i);
                for (size_t k = 0; k < pd.log_pi.size(); ++k) {
                    const int pct_idx = pd.min_pct + static_cast<int>(k);
                    joint_actions.emplace_back(1 + pct_idx * pair_count + rem, env_transition.getTurn());
                    joint_log_pi.push_back(log_pi_pair[i] + pd.log_pi[k]);
                }
            }
        }
        if (config::actor_use_sampled_actions) {
            return sampleActionCandidates(joint_log_pi, &joint_actions, env_transition.getTurn(), is_root);
        }
        std::vector<MCTS::ActionCandidate> action_candidates;
        action_candidates.reserve(joint_actions.size());
        for (size_t i = 0; i < joint_actions.size(); ++i) {
            action_candidates.emplace_back(joint_actions[i], std::exp(joint_log_pi[i]), joint_log_pi[i]);
        }
        sort(action_candidates.begin(), action_candidates.end(), [](const MCTS::ActionCandidate& lhs, const MCTS::ActionCandidate& rhs) {
            return lhs.policy_ > rhs.policy_;
        });
        return action_candidates;
    }
#endif
    if (!config::actor_use_sampled_actions) {
        std::vector<MCTS::ActionCandidate> action_candidates;
        for (size_t action_id = 0; action_id < alphazero_output->policy_.size(); ++action_id) {
            Action action(action_id, env_transition.getTurn());
            if (!env_transition.isLegalAction(action)) { continue; }
            int rotated_id = env_transition.getRotateAction(action_id, rotation);
            action_candidates.push_back(MCTS::ActionCandidate(action, alphazero_output->policy_[rotated_id], alphazero_output->policy_logits_[rotated_id]));
        }
        sort(action_candidates.begin(), action_candidates.end(), [](const MCTS::ActionCandidate& lhs, const MCTS::ActionCandidate& rhs) {
            return lhs.policy_ > rhs.policy_;
        });
        return action_candidates;
    }

    // Sampled AlphaZero: collect legal actions and masked legal logits
    const std::vector<Action> legal_actions = env_transition.getLegalActions();
    assert(!legal_actions.empty());
    std::vector<float> raw_logits(legal_actions.size());
    for (size_t i = 0; i < legal_actions.size(); ++i) {
        const int rotated_id = env_transition.getRotateAction(legal_actions[i].getActionID(), rotation);
        raw_logits[i] = alphazero_output->policy_logits_[rotated_id];
    }
    return sampleActionCandidates(raw_logits, &legal_actions, env_transition.getTurn(), is_root);
}

std::vector<MCTS::ActionCandidate> ZeroActor::calculateMuZeroActionPolicy(MCTSNode* leaf_node, const std::shared_ptr<network::MuZeroNetworkOutput>& muzero_output)
{
    assert(muzero_network_);
    const bool is_root = (leaf_node == getMCTS()->getRootNode());
    const env::Player turn = leaf_node->getAction().nextPlayer();
    if (!config::actor_use_sampled_actions) {
        std::vector<MCTS::ActionCandidate> action_candidates;
        for (size_t action_id = 0; action_id < muzero_output->policy_.size(); ++action_id) {
            const Action action(action_id, turn);
            if (is_root && !env_.isLegalAction(action)) { continue; }
            action_candidates.push_back(MCTS::ActionCandidate(action, muzero_output->policy_[action_id], muzero_output->policy_logits_[action_id]));
        }
        sort(action_candidates.begin(), action_candidates.end(), [](const MCTS::ActionCandidate& lhs, const MCTS::ActionCandidate& rhs) {
            return lhs.policy_ > rhs.policy_;
        });
        return action_candidates;
    }

    // Sampled MuZero: mask to exact legal actions at root; sample over full action space at interior latent nodes
    if (is_root) {
        const std::vector<Action> legal_actions = env_.getLegalActions();
        assert(!legal_actions.empty());
        std::vector<float> raw_logits(legal_actions.size());
        for (size_t i = 0; i < legal_actions.size(); ++i) {
            raw_logits[i] = muzero_output->policy_logits_[legal_actions[i].getActionID()];
        }
        return sampleActionCandidates(raw_logits, &legal_actions, turn, /*is_root=*/true);
    }

    return sampleActionCandidates(muzero_output->policy_logits_, nullptr, turn, /*is_root=*/false, muzero_output->policy_);
}

Environment ZeroActor::getEnvironmentTransition(const std::vector<MCTSNode*>& node_path)
{
    Environment env = env_;
#if GALCON
    if (config::actor_mcts_ignore_timeout) { env.setIgnoreTimeout(true); }
#endif
    for (size_t i = 1; i < node_path.size(); ++i) { env.act(node_path[i]->getAction()); }
    return env;
}

void ZeroActor::getEnvironmentTransitionInto(const std::vector<MCTSNode*>& node_path, std::unique_ptr<Environment>& slot_env, bool copy_root_legal_mask /*= false*/, uint8_t* slot_synced /*= nullptr*/)
{
#if GALCON
    const bool has_pending = env_.hasPendingAction();
    const bool use_cache = isSimStateCacheEnabled() && !has_pending && node_path.size() > 1;
    const bool profile_cache = __builtin_expect(Environment::isSimStateCacheProfileEnabled(), 0);
    const MCTSNode* root = getMCTS()->getRootNode();

    auto node_index_of = [&](const MCTSNode* node) -> uint32_t {
        assert(root != nullptr && node != nullptr);
        const ptrdiff_t diff = node - root;
        assert(diff >= 0 && static_cast<uint64_t>(diff) <= tree_node_size_);
        return static_cast<uint32_t>(diff);
    };

    auto try_cache_node = [&](const MCTSNode* node, const Environment& env_state) {
        if (!use_cache || !node || node == root || node->isHalfPly() || env_state.hasPendingAction()) { return; }
        const uint32_t idx = node_index_of(node);
        if (idx < node_state_slices_.size() && node_state_slices_[idx].size > 0) { return; }
        const size_t needed = env_state.compactSearchStateSize();
        if (needed == 0) { return; }
        const size_t offset = node_state_arena_.size();
        if (offset + needed > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) { return; }
        if (node_state_arena_.capacity() == 0) { node_state_arena_.reserve(65536); }
        node_state_arena_.resize(offset + needed);
        size_t written = 0;
        if (profile_cache) {
            const auto t0 = std::chrono::steady_clock::now();
            written = env_state.saveCompactSearchState(node_state_arena_.data() + offset, needed);
            const uint64_t dt_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
            Environment::recordSimStateCacheSave(dt_ns, written, node_state_arena_.size());
        } else {
            written = env_state.saveCompactSearchState(node_state_arena_.data() + offset, needed);
        }
        assert(written == needed);
        if (written != needed) {
            node_state_arena_.resize(offset);
            return;
        }
        if (idx >= node_state_slices_.size()) {
            node_state_slices_.resize(static_cast<size_t>(idx) + 1);
        }
        node_state_slices_[idx] = NodeStateSlice{static_cast<uint32_t>(offset), static_cast<uint32_t>(written)};
        cached_node_indices_.push_back(idx);
    };

    size_t cached_pos = 0;
    NodeStateSlice hit_slice{0, 0};
    if (use_cache && !node_state_slices_.empty()) {
        for (size_t i = node_path.size() - 1; i >= 1; --i) {
            const MCTSNode* n = node_path[i];
            if (n->isHalfPly()) { continue; }
            const uint32_t idx = node_index_of(n);
            if (idx < node_state_slices_.size() && node_state_slices_[idx].size > 0) {
                cached_pos = i;
                hit_slice = node_state_slices_[idx];
                break;
            }
        }
    }

    size_t replay_start = 1;
    uint64_t restore_ns = 0;
    bool cache_hit = false;
    const bool effective_ignore_timeout = config::actor_mcts_ignore_timeout || env_.getIgnoreTimeout();
    if (cached_pos > 0) {
        const bool is_synced = (slot_env != nullptr) && (slot_synced != nullptr) && (*slot_synced != 0);
        if (!is_synced) {
            if (!slot_env) {
                slot_env = std::make_unique<Environment>(Environment::cloneForSearch(env_, /*copy_legal_mask=*/false));
            } else {
                slot_env->copyForSearchFrom(env_, /*copy_legal_mask=*/false);
            }
            if (slot_synced) { *slot_synced = static_cast<uint8_t>(1); }
        }
        bool ok_restore = false;
        if (profile_cache) {
            const auto t0 = std::chrono::steady_clock::now();
            ok_restore = slot_env->restoreCompactSearchState(
                node_state_arena_.data() + hit_slice.offset,
                static_cast<size_t>(hit_slice.size));
            restore_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        } else {
            ok_restore = slot_env->restoreCompactSearchState(
                node_state_arena_.data() + hit_slice.offset,
                static_cast<size_t>(hit_slice.size));
        }
        assert(ok_restore);
        if (ok_restore) {
            slot_env->setIgnoreTimeout(effective_ignore_timeout);
            replay_start = cached_pos + 1;
            cache_hit = true;
        } else {
            slot_env->copyForSearchFrom(env_, /*copy_legal_mask=*/false);
            slot_env->setIgnoreTimeout(effective_ignore_timeout);
            replay_start = 1;
        }
    } else {
        const bool need_mask = has_pending || (copy_root_legal_mask && (node_path.size() == 1));
        if (!slot_env) {
            slot_env = std::make_unique<Environment>(Environment::cloneForSearch(env_, need_mask));
        } else {
            slot_env->copyForSearchFrom(env_, need_mask);
        }
        slot_env->setIgnoreTimeout(effective_ignore_timeout);
        if (slot_synced) { *slot_synced = static_cast<uint8_t>(1); }
        replay_start = 1;
    }

    if (profile_cache && node_path.size() > 1) {
        const uint64_t total_plies = static_cast<uint64_t>(node_path.size() - 1);
        const uint64_t replayed = static_cast<uint64_t>(node_path.size() - replay_start);
        Environment::recordSimStateCacheLookup(cache_hit, restore_ns, replayed, total_plies - replayed);
    }

    if (has_pending) {
        for (size_t i = replay_start; i < node_path.size(); ++i) { slot_env->act(node_path[i]->getAction()); }
    } else {
        for (size_t i = replay_start; i < node_path.size(); ++i) {
            const bool ok = slot_env->actFastReplaySearch(node_path[i]->getAction());
            assert(ok);
            (void)ok;
            if (use_cache && !node_path[i]->isHalfPly()) {
                try_cache_node(node_path[i], *slot_env);
            }
        }
    }
#else
    (void)copy_root_legal_mask;
    (void)slot_synced;
    if (!slot_env) {
        slot_env = std::make_unique<Environment>(env_);
    } else {
        *slot_env = env_;
    }
    for (size_t i = 1; i < node_path.size(); ++i) { slot_env->act(node_path[i]->getAction()); }
#endif
}

} // namespace minizero::actor
