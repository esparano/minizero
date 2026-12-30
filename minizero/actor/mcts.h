#pragma once

#include "configuration.h"
#include "environment.h"
#include "random.h"
#include "search.h"
#include "tree.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace minizero::actor {

class MCTSNode : public TreeNode {
public:
    MCTSNode() { reset(); }

    void reset() override;
    virtual void add(float value, float weight = 1.0f);
    virtual void remove(float value, float weight = 1.0f);
    virtual float getNormalizedMean(const std::map<float, int>& tree_value_bound, float reward_discount = config::actor_mcts_reward_discount) const;
    virtual float getNormalizedPUCTScore(int total_simulation, const std::map<float, int>& tree_value_bound, float init_q_value = -1.0f, float reward_discount = config::actor_mcts_reward_discount) const;
    std::string toString() const override;
    bool displayInTreeLog() const override { return count_ > 0; }

    // setter
    inline void setHiddenStateDataIndex(int hidden_state_data_index) { hidden_state_data_index_ = hidden_state_data_index; }
    inline void setMean(float mean) { mean_ = mean; }
    inline void setCount(float count) { count_ = count; }
    inline void addVirtualLoss(float num = 1.0f) { virtual_loss_ += num; }
    inline void removeVirtualLoss(float num = 1.0f) { virtual_loss_ -= num; }
    inline void setPolicy(float policy) { policy_ = policy; }
    inline void setPolicyLogit(float policy_logit) { policy_logit_ = policy_logit; }
    inline void setPolicyNoise(float policy_noise) { policy_noise_ = policy_noise; }
    inline void setValue(float value) { value_ = value; }
    inline void setReward(float reward) { reward_ = reward; }
    inline void setFirstChild(MCTSNode* first_child) { TreeNode::setFirstChild(first_child); }
    inline void setHalfPly(bool is_half_ply) { is_half_ply_ = is_half_ply; }
    inline void setOppCacheIdx(int idx) { opp_cache_idx_ = idx; }

    // getter
    inline int getHiddenStateDataIndex() const { return hidden_state_data_index_; }
    inline float getMean() const { return mean_; }
    inline float getCount() const { return count_; }
    inline float getCountWithVirtualLoss() const { return count_ + virtual_loss_; }
    inline float getVirtualLoss() const { return virtual_loss_; }
    inline float getPolicy() const { return policy_; }
    inline float getPolicyLogit() const { return policy_logit_; }
    inline float getPolicyNoise() const { return policy_noise_; }
    inline float getValue() const { return value_; }
    inline float getReward() const { return reward_; }
    inline bool isHalfPly() const { return is_half_ply_; }
    inline int getOppCacheIdx() const { return opp_cache_idx_; }
    inline float getEdgeDiscount(float base_discount = config::actor_mcts_reward_discount) const { return is_half_ply_ ? 1.0f : base_discount; }
    inline virtual MCTSNode* getChild(int index) const override { return (index < num_children_ ? static_cast<MCTSNode*>(first_child_) + index : nullptr); }

protected:
    int hidden_state_data_index_;
    int opp_cache_idx_;
    bool is_half_ply_;
    float mean_;
    float count_;
    float virtual_loss_;
    float policy_;
    float policy_logit_;
    float policy_noise_;
    float value_;
    float reward_;
};

class HiddenStateData {
public:
    HiddenStateData(const std::vector<float>& hidden_state)
        : hidden_state_(hidden_state) {}
    HiddenStateData(const float* data, size_t size)
        : hidden_state_(data, data + size) {}
    std::vector<float> hidden_state_;
};
typedef TreeData<HiddenStateData> TreeHiddenStateData;

class MCTS : public Tree, public Search {
public:
    class ActionCandidate {
    public:
        Action action_;
        float policy_;
        float policy_logit_;
        ActionCandidate(const Action& action, const float& policy, const float& policy_logit)
            : action_(action), policy_(policy), policy_logit_(policy_logit) {}
    };

    MCTS(uint64_t tree_node_size)
        : Tree(tree_node_size), reward_discount_(config::actor_mcts_reward_discount) {}
    ~MCTS() override
    {
        delete[] static_cast<MCTSNode*>(nodes_);
        nodes_ = nullptr;
    }

    void reset() override;
    virtual bool isResign(const MCTSNode* selected_node) const;
    inline std::pair<float, float> getResignValues(const MCTSNode* selected_node) const
    {
        const MCTSNode* root = getRootNode();
        float root_mover_val = (root && root->getCount() > 0) ? -root->getNormalizedMean(tree_value_bound_, reward_discount_) : 0.0f;
        float action_val = (selected_node && selected_node->getCount() > 0) ? selected_node->getNormalizedMean(tree_value_bound_, reward_discount_) : root_mover_val;
        return {root_mover_val, action_val};
    }
    virtual MCTSNode* selectChildByMaxCount(const MCTSNode* node) const;
    virtual MCTSNode* selectChildBySoftmaxCount(const MCTSNode* node, float temperature = 1.0f, float value_threshold = 0.1f) const;
    virtual MCTSNode* selectChildByGumbelCompletedQ(const MCTSNode* node, const MCTSNode* parent = nullptr) const;
    virtual std::string getSearchDistributionString() const;
    virtual std::vector<MCTSNode*> select() { return selectFromNode(getRootNode()); }
    virtual std::vector<MCTSNode*> selectFromNode(MCTSNode* start_node, MCTSNode* parent_node = nullptr);
    virtual void expand(MCTSNode* leaf_node, const std::vector<ActionCandidate>& action_candidates, bool children_are_half_ply = false);
    virtual void backup(const std::vector<MCTSNode*>& node_path, const float value, const float reward = 0.0f);
    inline bool needsOppPolicy(const MCTSNode* node) const
    {
        return node && !node->isLeaf() && !node->isHalfPly() && node->getChild(0)->isHalfPly() && node->getOppCacheIdx() < 0;
    }
    inline int storeOppCandidates(MCTSNode* node, const std::vector<ActionCandidate>& candidates)
    {
        assert(node && !node->isHalfPly());
        const int idx = static_cast<int>(tree_opp_candidates_.size());
        tree_opp_candidates_.push_back(candidates);
        node->setOppCacheIdx(idx);
        return idx;
    }

    inline MCTSNode* allocateNodes(int size) { return static_cast<MCTSNode*>(Tree::allocateNodes(size)); }
    inline int getNumSimulation() const { return getRootNode()->getCount(); }
    inline bool reachMaximumSimulation() const { return (getNumSimulation() >= max_simulation_ + 1); }
    inline void setMaxSimulation(int max_sim) { max_simulation_ = std::max(1, max_sim); }
    inline int getMaxSimulation() const { return max_simulation_; }
    inline void setGumbelSampleSize(int sample_size) { gumbel_sample_size_ = std::max(1, sample_size); }
    inline int getGumbelSampleSize() const { return gumbel_sample_size_; }
    inline MCTSNode* getRootNode() { return static_cast<MCTSNode*>(Tree::getRootNode()); }
    inline const MCTSNode* getRootNode() const { return static_cast<const MCTSNode*>(Tree::getRootNode()); }
    inline TreeHiddenStateData& getTreeHiddenStateData() { return tree_hidden_state_data_; }
    inline const TreeHiddenStateData& getTreeHiddenStateData() const { return tree_hidden_state_data_; }
    inline std::map<float, int>& getTreeValueBound() { return tree_value_bound_; }
    inline const std::map<float, int>& getTreeValueBound() const { return tree_value_bound_; }
    inline void setRewardDiscount(float discount) { reward_discount_ = discount; }
    inline float getRewardDiscount() const { return reward_discount_; }

protected:
    TreeNode* createTreeNodes(uint64_t tree_node_size) override { return new MCTSNode[tree_node_size]; }
    TreeNode* getNodeIndex(int index) override { return getRootNode() + index; }

    virtual MCTSNode* selectChildByPUCTScore(const MCTSNode* node) const;
    virtual float calculateInitQValue(const MCTSNode* node) const;
    virtual void updateTreeValueBound(float old_value, float new_value);

    float reward_discount_;
    int max_simulation_ = 50;
    int gumbel_sample_size_ = 16;
    std::map<float, int> tree_value_bound_;
    TreeHiddenStateData tree_hidden_state_data_;
    std::vector<std::vector<ActionCandidate>> tree_opp_candidates_;
};

} // namespace minizero::actor
