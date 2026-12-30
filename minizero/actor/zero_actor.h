#pragma once

#include "alphazero_network.h"
#include "base_actor.h"
#include "gumbel_zero.h"
#include "mcts.h"
#include "muzero_network.h"
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace minizero::actor {

class MCTSSearchData {
public:
    std::string search_info_;
    MCTSNode* selected_node_;
    std::vector<MCTSNode*> node_path_;
    void clear();
};

class ZeroActor : public BaseActor {
public:
    ZeroActor(uint64_t tree_node_size)
        : has_staged_sim_action_(false),
          tree_node_size_(tree_node_size)
    {
        alphazero_network_ = nullptr;
        muzero_network_ = nullptr;
    }

    void reset() override;
    void resetSearch() override;
    bool commitSearchAction() override;
    void setEnvironment(const Environment& env) override;
    Action think(bool with_play = false, bool display_board = false) override;
    void beforeNNEvaluation() override;
    void afterNNEvaluation(const std::shared_ptr<network::NetworkOutput>& network_output, bool defer_search_done_handling = false) override;
    bool isSearchDone() const override { return getMCTS()->reachMaximumSimulation(); }
    Action getSearchAction() const override { return mcts_search_data_.selected_node_->getAction(); }
    bool isResign() const override { return enable_resign_ && !env_.getActionHistory().empty() && getMCTS()->isResign(mcts_search_data_.selected_node_); }
    std::pair<float, float> getLastResignValues() const override { return getMCTS()->getResignValues(mcts_search_data_.selected_node_); }
    std::string getSearchInfo() const override { return mcts_search_data_.search_info_; }
    void setNetwork(const std::shared_ptr<network::Network>& network) override;
    std::shared_ptr<Search> createSearch() override { return std::make_shared<MCTS>(tree_node_size_); }
    std::shared_ptr<MCTS> getMCTS() { return std::static_pointer_cast<MCTS>(search_); }
    const std::shared_ptr<MCTS> getMCTS() const { return std::static_pointer_cast<MCTS>(search_); }
    std::string getMCTSPolicy() const override { return (config::actor_use_gumbel ? gumbel_zero_.getMCTSPolicy(getMCTS()) : getMCTS()->getSearchDistributionString()); }
    std::string getMCTSValue() const override { return std::to_string(getMCTS()->getRootNode()->getMean()); }

protected:
    std::vector<std::pair<std::string, std::string>> getActionInfo() const override;
    std::string getEnvReward() const override;

    virtual void step();
    virtual void handleSearchDone();
    virtual MCTSNode* decideActionNode();
    virtual void addNoiseToNodeChildren(MCTSNode* node);
    virtual std::vector<MCTSNode*> selection() { return (config::actor_use_gumbel ? gumbel_zero_.selection(getMCTS()) : getMCTS()->select()); }

    std::vector<MCTS::ActionCandidate> sampleActionCandidates(network::FloatView raw_logits, const std::vector<Action>* candidate_actions, env::Player fallback_turn, bool is_root, network::FloatView precomputed_pi = network::FloatView()) const;
    std::vector<MCTS::ActionCandidate> calculateAlphaZeroActionPolicy(const Environment& env_transition, const std::shared_ptr<network::AlphaZeroNetworkOutput>& alphazero_output, const utils::Rotation& rotation, bool is_root = false);
    std::vector<MCTS::ActionCandidate> calculateMuZeroActionPolicy(MCTSNode* leaf_node, const std::shared_ptr<network::MuZeroNetworkOutput>& muzero_output);
    virtual Environment getEnvironmentTransition(const std::vector<MCTSNode*>& node_path);
    virtual void getEnvironmentTransitionInto(const std::vector<MCTSNode*>& node_path, std::unique_ptr<Environment>& slot_env, bool copy_root_legal_mask = false, uint8_t* slot_synced = nullptr);
    void clearNodeStateCache(bool release_excess = false);

    bool enable_resign_;
    bool is_full_search_ = true;
    int current_num_simulation_ = 0;
    int current_sampled_action_size_ = 0;
    int current_gumbel_sample_size_ = 0;
    bool current_use_root_noise_ = true;
    bool has_staged_sim_action_;
    Action staged_sim_action_;
    std::vector<std::pair<std::string, std::string>> staged_sim_action_info_;
    GumbelZero gumbel_zero_;
    uint64_t tree_node_size_;
    MCTSSearchData mcts_search_data_;
    utils::Rotation feature_rotation_;
    int active_leaf_env_slot_ = 0;
    std::vector<std::unique_ptr<Environment>> leaf_env_cache_;
    std::vector<uint8_t> leaf_env_valid_;
    std::vector<uint8_t> leaf_env_is_opp_turn_;
    std::vector<const MCTSNode*> leaf_env_node_;
#if GALCON
    struct NodeStateSlice {
        uint32_t offset = 0;
        uint32_t size = 0;
    };
    std::vector<uint8_t> leaf_env_synced_;
    std::vector<uint8_t> node_state_arena_;
    std::vector<NodeStateSlice> node_state_slices_;
    std::vector<uint32_t> cached_node_indices_;
#endif
    std::shared_ptr<network::AlphaZeroNetwork> alphazero_network_;
    std::shared_ptr<network::MuZeroNetwork> muzero_network_;
};

} // namespace minizero::actor
