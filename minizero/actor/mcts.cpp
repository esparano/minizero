#include "mcts.h"

namespace minizero::actor {

void MCTSNode::reset()
{
    num_children_ = 0;
    hidden_state_data_index_ = -1;
    opp_cache_idx_ = -1;
    is_half_ply_ = false;
    mean_ = 0.0f;
    count_ = 0.0f;
    virtual_loss_ = 0.0f;
    policy_ = 0.0f;
    policy_logit_ = 0.0f;
    policy_noise_ = 0.0f;
    value_ = 0.0f;
    reward_ = 0.0f;
    first_child_ = nullptr;
}

void MCTSNode::add(float value, float weight /* = 1.0f */)
{
    if (count_ + weight <= 0) {
        reset();
    } else {
        count_ += weight;
        mean_ += weight * (value - mean_) / count_;
    }
}

void MCTSNode::remove(float value, float weight /* = 1.0f */)
{
    if (count_ - weight <= 0) {
        reset();
    } else {
        count_ -= weight;
        mean_ -= weight * (value - mean_) / count_;
    }
}

float MCTSNode::getNormalizedMean(const std::map<float, int>& tree_value_bound, float reward_discount /* = config::actor_mcts_reward_discount */) const
{
    float value = reward_ + getEdgeDiscount(reward_discount) * mean_;
    if (config::actor_mcts_value_rescale) {
        if (tree_value_bound.size() < 2) { return 1.0f; }
        const float value_lower_bound = tree_value_bound.begin()->first;
        const float value_upper_bound = tree_value_bound.rbegin()->first;
        value = (value - value_lower_bound) / (value_upper_bound - value_lower_bound);
        value = fmin(1, fmax(-1, 2 * value - 1)); // normalize to [-1, 1]
    }
    value = (action_.getPlayer() == env::charToPlayer(config::actor_mcts_value_flipping_player) ? -value : value); // flip value according to player
    value = (value * count_ - virtual_loss_) / getCountWithVirtualLoss();    // value with virtual loss
    return value;
}

float MCTSNode::getNormalizedPUCTScore(int total_simulation, const std::map<float, int>& tree_value_bound, float init_q_value /* = -1.0f */, float reward_discount /* = config::actor_mcts_reward_discount */) const
{
    float puct_bias = config::actor_mcts_puct_init + log((1 + total_simulation + config::actor_mcts_puct_base) / config::actor_mcts_puct_base);
    float value_u = (puct_bias * getPolicy() * sqrt(total_simulation)) / (1 + getCountWithVirtualLoss());
    float value_q = (getCountWithVirtualLoss() == 0 ? init_q_value : getNormalizedMean(tree_value_bound, reward_discount));
    return value_u + value_q;
}

std::string MCTSNode::toString() const
{
    std::ostringstream oss;
    oss.precision(4);
    oss << std::fixed << "p = " << policy_
        << ", p_logit = " << policy_logit_
        << ", p_noise = " << policy_noise_
        << ", v = " << value_
        << ", r = " << reward_
        << ", mean = " << mean_
        << ", count = " << count_;
    return oss.str();
}

void MCTS::reset()
{
    Tree::reset();
    max_simulation_ = config::actor_num_simulation;
    gumbel_sample_size_ = config::actor_gumbel_sample_size;
    tree_hidden_state_data_.reset();
    tree_value_bound_.clear();
    tree_opp_candidates_.clear();
}

bool MCTS::isResign(const MCTSNode* selected_node) const
{
    float root_win_rate = getRootNode()->getNormalizedMean(tree_value_bound_, reward_discount_);
    float action_win_rate = selected_node->getNormalizedMean(tree_value_bound_, reward_discount_);
    return (-root_win_rate < config::actor_resign_threshold && action_win_rate < config::actor_resign_threshold);
}

MCTSNode* MCTS::selectChildByMaxCount(const MCTSNode* node) const
{
    assert(node && !node->isLeaf());
    float max_count = 0.0f;
    MCTSNode* selected = nullptr;
    for (int i = 0; i < node->getNumChildren(); ++i) {
        MCTSNode* child = node->getChild(i);
        if (child->getCount() <= max_count) { continue; }
        max_count = child->getCount();
        selected = child;
    }
    assert(selected != nullptr);
    return selected;
}

MCTSNode* MCTS::selectChildBySoftmaxCount(const MCTSNode* node, float temperature /* = 1.0f */, float value_threshold /* = 0.1f */) const
{
    assert(node && !node->isLeaf());
    MCTSNode* selected = nullptr;
    MCTSNode* best_child = selectChildByMaxCount(node);
    float best_mean = best_child->getNormalizedMean(tree_value_bound_, reward_discount_);
    float sum = 0.0f;
    for (int i = 0; i < node->getNumChildren(); ++i) {
        MCTSNode* child = node->getChild(i);
        float count = std::pow(child->getCount(), 1 / temperature);
        float mean = child->getNormalizedMean(tree_value_bound_, reward_discount_);
        if (count == 0 || (mean < best_mean - value_threshold)) { continue; }
        sum += count;
        float rand = utils::Random::randReal(sum);
        if (selected == nullptr || rand < count) { selected = child; }
    }
    assert(selected != nullptr);
    return selected;
}

std::string MCTS::getSearchDistributionString() const
{
    const MCTSNode* root = getRootNode();
    std::ostringstream oss;
    for (int i = 0; i < root->getNumChildren(); ++i) {
        MCTSNode* child = root->getChild(i);
        if (child->getCount() == 0) { continue; }
        oss << (oss.str().empty() ? "" : ",");
#if GALCON
        if (config::env_galcon_enable_multiselect) {
            oss << child->getAction().toConsoleString() << ":" << child->getCount();
            continue;
        }
#endif
        oss << child->getAction().getActionID() << ":" << child->getCount();
    }
    return oss.str();
}

std::vector<MCTSNode*> MCTS::selectFromNode(MCTSNode* start_node, MCTSNode* parent_node /*= nullptr*/)
{
    assert(start_node);
    MCTSNode* node = start_node;
    MCTSNode* parent = parent_node;
    std::vector<MCTSNode*> node_path{node};
    while (true) {
        if (node->isHalfPly() && node->isLeaf()) {
            assert(parent && parent->getOppCacheIdx() >= 0);
            expand(node, tree_opp_candidates_[parent->getOppCacheIdx()], /*children_are_half_ply=*/false);
        }
        if (node->isLeaf() || needsOppPolicy(node)) { break; }
        const MCTSNode* cur_parent = parent;
        parent = node;
        if (config::actor_use_gumbel && config::actor_gumbel_use_non_root_selection) {
            node = selectChildByGumbelCompletedQ(node, cur_parent);
        } else {
            node = selectChildByPUCTScore(node);
        }
        node_path.push_back(node);
    }
    return node_path;
}

void MCTS::expand(MCTSNode* leaf_node, const std::vector<ActionCandidate>& action_candidates, bool children_are_half_ply /*= false*/)
{
    assert(leaf_node && action_candidates.size() > 0);
    leaf_node->setFirstChild(allocateNodes(action_candidates.size()));
    leaf_node->setNumChildren(action_candidates.size());
    for (size_t i = 0; i < action_candidates.size(); ++i) {
        const auto& candidate = action_candidates[i];
        MCTSNode* child = leaf_node->getChild(i);
        child->reset();
        child->setAction(candidate.action_);
        child->setPolicy(candidate.policy_);
        child->setPolicyLogit(candidate.policy_logit_);
        child->setHalfPly(children_are_half_ply);
    }
}

void MCTS::backup(const std::vector<MCTSNode*>& node_path, const float value, const float reward /* = 0.0f */)
{
    assert(node_path.size() > 0);
    float updated_value = value;
    node_path.back()->setValue(value);
    node_path.back()->setReward(reward);
    for (int i = static_cast<int>(node_path.size() - 1); i >= 0; --i) {
        MCTSNode* node = node_path[i];
        const float discount = node->getEdgeDiscount(reward_discount_);
        float old_mean = node->getReward() + discount * node->getMean();
        node->add(updated_value);
        updateTreeValueBound(old_mean, node->getReward() + discount * node->getMean());
        updated_value = node->getReward() + discount * updated_value;
    }
}

MCTSNode* MCTS::selectChildByGumbelCompletedQ(const MCTSNode* node, const MCTSNode* parent /*= nullptr*/) const
{
    assert(node && !node->isLeaf());
    const int n_children = node->getNumChildren();
    if (n_children == 1) { return node->getChild(0); }

    // Node's own NN value (half-ply shares parent's exact pre-tick board state)
    float value_pi = (node->isHalfPly() && parent != nullptr) ? parent->getValue() : node->getValue();
    if (config::actor_mcts_value_rescale) {
        if (tree_value_bound_.size() < 2) {
            value_pi = 1.0f;
        } else {
            const float lo = tree_value_bound_.begin()->first;
            const float hi = tree_value_bound_.rbegin()->first;
            value_pi = (value_pi - lo) / (hi - lo);
            value_pi = fmin(1.0f, fmax(-1.0f, 2.0f * value_pi - 1.0f));
        }
    }
    const bool flip = (node->getChild(0)->getAction().getPlayer() == env::charToPlayer(config::actor_mcts_value_flipping_player));
    if (flip) { value_pi = -value_pi; }

    float sum_n = 0.0f;
    float max_n = 0.0f;
    float pi_sum = 0.0f;
    float q_sum = 0.0f;
    for (int i = 0; i < n_children; ++i) {
        const MCTSNode* child = node->getChild(i);
        const float n_i = child->getCountWithVirtualLoss();
        sum_n += n_i;
        if (n_i > max_n) { max_n = n_i; }
        if (n_i > 0.0f) {
            const float q_i = child->getNormalizedMean(tree_value_bound_, reward_discount_);
            pi_sum += child->getPolicy();
            q_sum += child->getPolicy() * q_i;
        }
    }

    const float v_mix = (pi_sum > 1e-8f && sum_n > 0.0f)
                            ? (value_pi + (sum_n / pi_sum) * q_sum) / (1.0f + sum_n)
                            : value_pi;
    const bool is_root = (node == getRootNode());
    const float scale_c = (!is_root && config::actor_gumbel_non_root_sigma_scale_c > 0.0f)
                              ? config::actor_gumbel_non_root_sigma_scale_c
                              : config::actor_gumbel_sigma_scale_c;
    const float sigma_mult = (config::actor_gumbel_sigma_visit_c + max_n) * scale_c;

    // Completed-Q improved policy: pi_completed = softmax(logit + sigma(completedQ))
    std::vector<float> scores(static_cast<size_t>(n_children));
    float max_score = -std::numeric_limits<float>::max();
    for (int i = 0; i < n_children; ++i) {
        const MCTSNode* child = node->getChild(i);
        const float n_i = child->getCountWithVirtualLoss();
        const float completed_q = (n_i > 0.0f)
                                      ? child->getNormalizedMean(tree_value_bound_, reward_discount_)
                                      : v_mix;
        const float s = child->getPolicyLogit() + sigma_mult * completed_q;
        scores[static_cast<size_t>(i)] = s;
        if (s > max_score) { max_score = s; }
    }

    float sum_exp = 0.0f;
    for (int i = 0; i < n_children; ++i) {
        const float w = std::exp(scores[static_cast<size_t>(i)] - max_score);
        scores[static_cast<size_t>(i)] = w;
        sum_exp += w;
    }
    const float inv_sum_exp = 1.0f / std::max(sum_exp, 1e-12f);
    const float inv_denom = 1.0f / (1.0f + sum_n);

    // Danihelka et al. (2022) Eq. 14: argmax_a [pi_completed(a) - N(a) / (1 + sum_b N(b))]
    MCTSNode* selected = nullptr;
    float best_gap = std::numeric_limits<float>::lowest();
    float best_policy = std::numeric_limits<float>::lowest();
    for (int i = 0; i < n_children; ++i) {
        MCTSNode* child = node->getChild(i);
        const float pi_c = scores[static_cast<size_t>(i)] * inv_sum_exp;
        const float gap = pi_c - child->getCountWithVirtualLoss() * inv_denom;
        if (gap < best_gap || (gap == best_gap && child->getPolicy() <= best_policy)) { continue; }
        best_gap = gap;
        best_policy = child->getPolicy();
        selected = child;
    }
    assert(selected != nullptr);
    return selected;
}

MCTSNode* MCTS::selectChildByPUCTScore(const MCTSNode* node) const
{
    assert(node && !node->isLeaf());
    MCTSNode* selected = nullptr;
    int total_simulation = node->getCountWithVirtualLoss() - 1;
    float init_q_value = calculateInitQValue(node);
    float best_score = std::numeric_limits<float>::lowest(), best_policy = std::numeric_limits<float>::lowest();
    for (int i = 0; i < node->getNumChildren(); ++i) {
        MCTSNode* child = node->getChild(i);
        float score = child->getNormalizedPUCTScore(total_simulation, tree_value_bound_, init_q_value, reward_discount_);
        if (score < best_score || (score == best_score && child->getPolicy() <= best_policy)) { continue; }
        best_score = score;
        best_policy = child->getPolicy();
        selected = child;
    }
    assert(selected != nullptr);
    return selected;
}

float MCTS::calculateInitQValue(const MCTSNode* node) const
{
    // init Q value = avg Q value of all visited children + one loss
    assert(node && !node->isLeaf());
    float sum_of_win = 0.0f, sum = 0.0f;
    for (int i = 0; i < node->getNumChildren(); ++i) {
        MCTSNode* child = node->getChild(i);
        if (child->getCountWithVirtualLoss() == 0) { continue; }
        sum_of_win += child->getNormalizedMean(tree_value_bound_, reward_discount_);
        sum += 1;
    }
#if ATARI
    // explore more in Atari games (TODO: check if this method also performs better in board games)
    return (sum > 0 ? sum_of_win / sum : 1.0f);
#else
    return (sum_of_win - 1) / (sum + 1);
#endif
}

void MCTS::updateTreeValueBound(float old_value, float new_value)
{
    if (!config::actor_mcts_value_rescale) { return; }
    if (tree_value_bound_.count(old_value)) {
        assert(tree_value_bound_[old_value] > 0);
        --tree_value_bound_[old_value];
        if (tree_value_bound_[old_value] == 0) { tree_value_bound_.erase(old_value); }
    }
    ++tree_value_bound_[new_value];
}

} // namespace minizero::actor
