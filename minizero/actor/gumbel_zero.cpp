#include "gumbel_zero.h"
#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace minizero::actor {

std::string GumbelZero::getMCTSPolicy(const std::shared_ptr<MCTS>& mcts) const
{
    // calculate value for non-visisted nodes
    const float discount = mcts->getRewardDiscount();
    float pi_sum = 0.0f, q_sum = 0.0f;
    for (int i = 0; i < mcts->getRootNode()->getNumChildren(); ++i) {
        MCTSNode* child = mcts->getRootNode()->getChild(i);
        if (child->getCount() == 0) { continue; }
        float value = child->getNormalizedMean(mcts->getTreeValueBound(), discount);
        pi_sum += child->getPolicy();
        q_sum += child->getPolicy() * value;
    }
    float value_pi = mcts->getRootNode()->getValue();
    if (config::actor_mcts_value_rescale) {
        if (mcts->getTreeValueBound().size() < 2) {
            value_pi = 1.0f;
        } else {
            const float value_lower_bound = mcts->getTreeValueBound().begin()->first;
            const float value_upper_bound = mcts->getTreeValueBound().rbegin()->first;
            value_pi = (value_pi - value_lower_bound) / (value_upper_bound - value_lower_bound);
            value_pi = fmin(1, fmax(-1, 2 * value_pi - 1));
        }
    }
    value_pi = (mcts->getRootNode()->getChild(0)->getAction().getPlayer() == env::charToPlayer(config::actor_mcts_value_flipping_player) ? -value_pi : value_pi);
    const int max_sim = std::max(1, mcts->getMaxSimulation());
    float non_visited_node_value = (pi_sum > 0.0f)
                                       ? 1.0f / (1 + max_sim) * (value_pi + (max_sim / pi_sum) * q_sum)
                                       : value_pi;

    // calculate completed Q-values
#if GALCON
    if (config::env_galcon_enable_multiselect) {
        std::vector<std::pair<std::string, float>> new_logits;
        new_logits.reserve(static_cast<size_t>(mcts->getRootNode()->getNumChildren()));
        float max_logit = -std::numeric_limits<float>::max();
        float max_child_count = 0;
        for (int i = 0; i < mcts->getRootNode()->getNumChildren(); ++i) { max_child_count = fmax(max_child_count, mcts->getRootNode()->getChild(i)->getCount()); }
        for (int i = 0; i < mcts->getRootNode()->getNumChildren(); ++i) {
            MCTSNode* child = mcts->getRootNode()->getChild(i);
            float value = (child->getCount() == 0 ? non_visited_node_value : child->getNormalizedMean(mcts->getTreeValueBound(), discount));
            float logit_without_noise = child->getPolicyLogit() - child->getPolicyNoise();
            float score = logit_without_noise + (config::actor_gumbel_sigma_visit_c + max_child_count) * config::actor_gumbel_sigma_scale_c * value;
            new_logits.emplace_back(child->getAction().toConsoleString(), score);
            max_logit = fmax(max_logit, score);
        }

        std::sort(new_logits.begin(), new_logits.end(), [](const auto& a, const auto& b) {
            return a.second > b.second;
        });
        const size_t max_entries = static_cast<size_t>(std::max(8, mcts->getGumbelSampleSize()));
        if (new_logits.size() > max_entries) { new_logits.resize(max_entries); }

        std::ostringstream oss;
        bool first = true;
        for (auto& logit : new_logits) {
            logit.second = logit.second - max_logit;
            if (logit.second < -7.0f) { continue; }
            if (!first) { oss << ","; }
            first = false;
            oss << logit.first << ":" << exp(logit.second);
        }
        return oss.str();
    }
#endif
    std::unordered_map<int, float> new_logits;
    float max_logit = -std::numeric_limits<float>::max();
    float max_child_count = 0;
    for (int i = 0; i < mcts->getRootNode()->getNumChildren(); ++i) { max_child_count = fmax(max_child_count, mcts->getRootNode()->getChild(i)->getCount()); }
    for (int i = 0; i < mcts->getRootNode()->getNumChildren(); ++i) {
        MCTSNode* child = mcts->getRootNode()->getChild(i);
        float value = (child->getCount() == 0 ? non_visited_node_value : child->getNormalizedMean(mcts->getTreeValueBound(), discount));
        float logit_without_noise = child->getPolicyLogit() - child->getPolicyNoise();
        float score = logit_without_noise + (config::actor_gumbel_sigma_visit_c + max_child_count) * config::actor_gumbel_sigma_scale_c * value;
        new_logits.insert({child->getAction().getActionID(), score});
        max_logit = fmax(max_logit, score);
    }

    // return normalized completed Q-values
    std::ostringstream oss;
    for (auto& logit : new_logits) {
        logit.second = logit.second - max_logit;
        if (logit.second < -38)
            continue;
        oss << (oss.str().empty() ? "" : ",")
            << logit.first << ":" << exp(logit.second);
    }
    return oss.str();
}

MCTSNode* GumbelZero::decideActionNode(const std::shared_ptr<MCTS>& mcts)
{
    if (config::actor_select_action_by_count) {
        assert(candidates_.size() > 0);
        sortCandidatesByScore(mcts);
        return candidates_[0];
    } else if (config::actor_select_action_by_softmax_count) {
        return mcts->selectChildBySoftmaxCount(mcts->getRootNode(), config::actor_select_action_softmax_temperature);
    }

    assert(false);
    return nullptr;
}

std::vector<MCTSNode*> GumbelZero::selection(const std::shared_ptr<MCTS>& mcts)
{
    std::vector<MCTSNode*> node_path;
    MCTSNode* root = mcts->getRootNode();
    if (mcts->getNumSimulation() == 0 || mcts->needsOppPolicy(root)) {
        node_path = mcts->select();
    } else if (config::actor_gumbel_root_use_eq14) {
        MCTSNode* chosen = mcts->selectChildByGumbelCompletedQ(root, nullptr);
        node_path = mcts->selectFromNode(chosen, root);
        node_path.insert(node_path.begin(), root);
    } else {
        assert(candidates_.size() > 0);
        sort(candidates_.begin(), candidates_.end(), [](const MCTSNode* lhs, const MCTSNode* rhs) {
            return (lhs->getCountWithVirtualLoss() < rhs->getCountWithVirtualLoss() ||
                    (lhs->getCountWithVirtualLoss() == rhs->getCountWithVirtualLoss() && lhs->getPolicyLogit() > rhs->getPolicyLogit()));
        });
        node_path = mcts->selectFromNode(candidates_[0], root);
        node_path.insert(node_path.begin(), root);
    }
    return node_path;
}

namespace {
int clampToPowerOfTwo(int v)
{
    if (v <= 1) { return 1; }
    int p = 1;
    while (p <= v / 2) { p <<= 1; }
    return p;
}
} // namespace

void GumbelZero::sequentialHalving(const std::shared_ptr<MCTS>& mcts)
{
    if (config::actor_gumbel_root_use_eq14) {
        if (mcts->getNumSimulation() == 1) {
            candidates_.clear();
            for (int i = 0; i < mcts->getRootNode()->getNumChildren(); ++i) { candidates_.push_back(mcts->getRootNode()->getChild(i)); }
        }
        return;
    }
    const int max_sim = std::max(1, mcts->getMaxSimulation());
    // Sequential halving divides sample_size_ by 2 until 2 remain; clamping m to a
    // power of 2 guarantees exact integer halving rounds (preventing e.g. 24->12->6->3->1
    // from collapsing to a single locked candidate mid-search and wasting remaining sims).
    const int gumbel_m = clampToPowerOfTwo(std::max(1, mcts->getGumbelSampleSize()));
    if (mcts->getNumSimulation() == 1) {
        // collect candidates
        candidates_.clear();
        for (int i = 0; i < mcts->getRootNode()->getNumChildren(); ++i) { candidates_.push_back(mcts->getRootNode()->getChild(i)); }
        sort(candidates_.begin(), candidates_.end(), [](const MCTSNode* lhs, const MCTSNode* rhs) { return lhs->getPolicyLogit() > rhs->getPolicyLogit(); });
        if (static_cast<int>(candidates_.size()) > gumbel_m) { candidates_.resize(gumbel_m); }
        sample_size_ = gumbel_m;
        simulation_budget_ = std::max(1.0, std::floor(max_sim / (std::log2(std::max(2, gumbel_m)) * sample_size_)));
    } else {
        bool all_candidates_reach_budget = true;
        for (auto node : candidates_) {
            if (node->getCount() >= simulation_budget_) { continue; }
            all_candidates_reach_budget = false;
            break;
        }

        if (all_candidates_reach_budget) {
            int next_budget = std::floor(max_sim / (std::log2(std::max(2, gumbel_m)) * sample_size_ / 2));
            if (next_budget > 0 && sample_size_ > 2) {
                sample_size_ = std::max(2, sample_size_ / 2);
                sortCandidatesByScore(mcts);
                if (static_cast<int>(candidates_.size()) > sample_size_) { candidates_.resize(sample_size_); }
                simulation_budget_ = candidates_[0]->getCount() + next_budget;
            }
        }
    }
}

void GumbelZero::sortCandidatesByScore(const std::shared_ptr<MCTS>& mcts)
{
    assert(!candidates_.empty());
    float max_child_count = 0;
    for (int i = 0; i < mcts->getRootNode()->getNumChildren(); ++i) { max_child_count = fmax(max_child_count, mcts->getRootNode()->getChild(i)->getCount()); }
    auto& tree_value_bound = mcts->getTreeValueBound();
    const float discount = mcts->getRewardDiscount();
    sort(candidates_.begin(), candidates_.end(), [&](const MCTSNode* lhs, const MCTSNode* rhs) {
        float min_value = -std::numeric_limits<float>::max();
        float lhs_value = lhs->getNormalizedMean(tree_value_bound, discount);
        float lhs_score = lhs->getPolicyLogit() + (config::actor_gumbel_sigma_visit_c + max_child_count) * config::actor_gumbel_sigma_scale_c * lhs_value;
        lhs_score = (lhs->getCount() > 0 ? lhs_score : min_value);
        float rhs_value = rhs->getNormalizedMean(tree_value_bound, discount);
        float rhs_score = rhs->getPolicyLogit() + (config::actor_gumbel_sigma_visit_c + max_child_count) * config::actor_gumbel_sigma_scale_c * rhs_value;
        rhs_score = (rhs->getCount() > 0 ? rhs_score : min_value);
        return lhs_score > rhs_score;
    });
}

} // namespace minizero::actor
