#include "zero_actor.h"
#include "random.h"
#include "time_system.h"
#include <algorithm>
#include <cmath>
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

void MCTSSearchData::clear()
{
    search_info_ = "";
    selected_node_ = nullptr;
    node_path_.clear();
}

void ZeroActor::reset()
{
    BaseActor::reset();
    enable_resign_ = (utils::Random::randReal() < config::zero_disable_resign_ratio ? false : true);
}

void ZeroActor::resetSearch()
{
    BaseActor::resetSearch();
    mcts_search_data_.clear();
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
        Environment env_transition = getEnvironmentTransition(mcts_search_data_.node_path_);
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
        Environment env_transition = getEnvironmentTransition(node_path);
        if (!env_transition.isTerminal()) {
            std::shared_ptr<AlphaZeroNetworkOutput> alphazero_output = std::static_pointer_cast<AlphaZeroNetworkOutput>(network_output);
            getMCTS()->expand(leaf_node, calculateAlphaZeroActionPolicy(env_transition, alphazero_output, feature_rotation_, leaf_node == getMCTS()->getRootNode()));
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
    if (getMCTS()->getRootNode()->getCount() > 0) { return BaseActor::getActionInfo(); }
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
    int num_simulation_left = config::actor_num_simulation + 1 - num_simulation;
    int batch_size = std::min(config::actor_mcts_think_batch_size,
                              (alphazero_network_ || num_simulation > 0) ? num_simulation_left : 1 /* initial inference for root node */);
    assert(batch_size > 0);

    std::vector<std::tuple<int, utils::Rotation, decltype(mcts_search_data_.node_path_)>> batch_queries; // batch id, rotation, search path
    for (int batch_id = 0; batch_id < batch_size; batch_id++) {
        beforeNNEvaluation();
        assert(nn_evaluation_batch_id_ == batch_id);
        if (mcts_search_data_.node_path_.back()->getVirtualLoss() == 0) {
            batch_queries.emplace_back(nn_evaluation_batch_id_, feature_rotation_, mcts_search_data_.node_path_);
        }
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
        feature_rotation_ = std::get<1>(query);
        mcts_search_data_.node_path_ = std::get<2>(query);
        afterNNEvaluation(network_output[nn_evaluation_batch_id_], true);
        auto virtual_loss = mcts_search_data_.node_path_.back()->getVirtualLoss();
        for (auto node : mcts_search_data_.node_path_) { node->removeVirtualLoss(virtual_loss); }
    }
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

    // Apply root proposal temperature only when exploration noise is enabled (eval stays at tau=1.0)
    const bool use_root_temp = is_root && (config::actor_use_gumbel_noise || config::actor_use_dirichlet_noise) && config::actor_sampled_root_temperature > 0.0f && std::abs(config::actor_sampled_root_temperature - 1.0f) > 1e-6f;
    const int num_samples = std::max(1, config::actor_sampled_action_size);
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
    for (size_t i = 1; i < node_path.size(); ++i) { env.act(node_path[i]->getAction()); }
    return env;
}

} // namespace minizero::actor
