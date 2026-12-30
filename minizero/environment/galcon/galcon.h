#pragma once

#include "base_env.h"
#include "configuration.h"
#include "sim_core_api.h"
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace minizero::env::galcon {

const std::string kGalconName = "galcon";
const int kGalconNumPlayer = 2;

class GalconAction : public BaseAction {
public:
    GalconAction() : BaseAction() {}
    GalconAction(int action_id, Player player) : BaseAction(action_id, player) {}
    GalconAction(const std::vector<std::string>& action_string_args);

    static GalconAction makeMultiselect(Player player, int16_t target_idx, int8_t pct_idx, uint64_t planet_mask, uint64_t fleet_mask);
    static bool parseMultiselectToken(const std::string& tok, int16_t& out_target_idx, int8_t& out_pct_idx, uint64_t& out_planet_mask, uint64_t& out_fleet_mask);

    inline bool isMultiselect() const { return is_multiselect_; }
    inline int16_t getMsTargetIdx() const { return ms_target_idx_; }
    inline int8_t getMsPctIdx() const { return ms_pct_idx_; }
    inline uint64_t getMsPlanetMask() const { return ms_planet_mask_; }
    inline uint64_t getMsFleetMask() const { return ms_fleet_mask_; }
    inline bool sameMultiselect(const GalconAction& o) const
    {
        return is_multiselect_ == o.is_multiselect_ &&
               ms_target_idx_ == o.ms_target_idx_ &&
               ms_pct_idx_ == o.ms_pct_idx_ &&
               ms_planet_mask_ == o.ms_planet_mask_ &&
               ms_fleet_mask_ == o.ms_fleet_mask_;
    }

    inline Player nextPlayer() const override { return getNextPlayer(getPlayer(), kGalconNumPlayer); }
    std::string toConsoleString() const override;

private:
    bool is_multiselect_ = false;
    int16_t ms_target_idx_ = -1;
    int8_t ms_pct_idx_ = 0;
    uint64_t ms_planet_mask_ = 0ULL;
    uint64_t ms_fleet_mask_ = 0ULL;
};

struct GalconPlanetInit {
    int32_t id;
    int32_t owner;
    double ships;
    double x;
    double y;
    double production;
    double radius;
    int32_t flags = 0;
    double region = 0.0;
};

class GalconEnv : public BaseEnv<GalconAction> {
public:
    GalconEnv();
    GalconEnv(const GalconEnv& other);
    GalconEnv& operator=(const GalconEnv& other);
    GalconEnv(GalconEnv&& other) noexcept;
    GalconEnv& operator=(GalconEnv&& other) noexcept;
    ~GalconEnv() override;

    void reset() override;
    void reset(uint32_t map_seed);
    void resetWithPlanets(const std::vector<GalconPlanetInit>& planets, uint32_t map_seed = 0, double half_x = 0.0, double half_y = 0.0);

    bool act(const GalconAction& action) override;
    bool actFastReplay(const GalconAction& action);
    bool actFastReplaySearch(const GalconAction& action);
    // Search-only lightweight clones omit map-gen config (game_mode_pool_/map_generator_) and history
    // (actions_/observations_); do not call reset() on a search clone.
    static GalconEnv cloneForSearch(const GalconEnv& other, bool copy_legal_mask = false);
    void copyForSearchFrom(const GalconEnv& other, bool copy_legal_mask = false);
    // Compact active-slice dynamic-state snapshot for MCTS internal-node caching.
    // Target GalconEnv must already share static episode/map state (via cloneForSearch / copyForSearchFrom).
    // Valid only on full-ply states (!hasPendingAction()).
    size_t compactSearchStateSize() const;
    size_t saveCompactSearchState(uint8_t* dst, size_t cap) const;
    bool restoreCompactSearchState(const uint8_t* src, size_t len);
    static bool isSimStateCacheProfileEnabled();
    static void recordSimStateCacheLookup(bool hit, uint64_t restore_ns, uint64_t replay_plies, uint64_t skipped_plies);
    static void recordSimStateCacheSave(uint64_t save_ns, uint64_t bytes, uint64_t arena_bytes);
    static void dumpSimStateCacheProfile();
    bool act(const std::vector<std::string>& action_string_args) override;
    bool actWithExactSendRatio(Player player, int32_t src_cell, int32_t dst_cell, double ratio);
    bool actEntitySendWithExactRatio(Player player, int32_t src_idx, int32_t dst_idx, double ratio);
    bool actRedirectByFleetId(Player player, int32_t fleet_id, int32_t dst_idx);
    bool stepSimultaneous(const std::vector<std::string>& p1_tokens, const std::vector<std::string>& p2_tokens);
    bool stepSimultaneousWithDt(const std::vector<std::string>& p1_tokens, const std::vector<std::string>& p2_tokens, double step_dt, int step_substeps, bool advance_step_count = true);
    void setTurn(Player p) override;
    void setTurnNoMask(Player p);
    inline void ensureLegalMask() const
    {
        if (legal_mask_dirty_) { updateLegalMask(); }
    }
    inline void setIgnoreTimeout(bool ignore) { ignore_timeout_ = ignore; }
    inline bool getIgnoreTimeout() const { return ignore_timeout_; }
    std::vector<GalconAction> getLegalActions() const override;
    bool isLegalAction(const GalconAction& action) const override;
    std::vector<int> getLegalPairActions() const;
    int getMinLegalPctIdx(int src_cell) const;
    int getRotatePairAction(int pair_action_id, utils::Rotation rotation) const;
    bool isTerminal() const override { return done_; }
    float getReward() const override { return 0.0f; }
    float getRewardDiscount() const override { return episode_gamma_; }
    float getEvalScore(bool is_resign = false) const override;
    std::vector<float> getFeatures(utils::Rotation rotation = utils::Rotation::kRotationNone) const override;
    std::vector<float> getActionFeatures(const GalconAction& action, utils::Rotation rotation = utils::Rotation::kRotationNone) const override;

    inline int getNumInputChannels() const override { return obs_channels_ + 2; }
    inline int getInputChannelHeight() const override { return is_entity_mode_ ? entity_tokens_ : grid_height_; }
    inline int getInputChannelWidth() const override { return is_entity_mode_ ? 1 : grid_width_; }
    inline int getHiddenChannelHeight() const override { return is_entity_mode_ ? max_planets_ : grid_height_; }
    inline int getHiddenChannelWidth() const override { return is_entity_mode_ ? 1 : grid_width_; }
    inline int getNumActionFeatureChannels() const override { return enable_fleet_redirection_ ? 4 : 2; }
    inline int getPolicySize() const override { return total_num_actions_; }
    inline int getDiscreteValueSize() const override { return 1; }
    inline int getNumPlayer() const override { return kGalconNumPlayer; }
    inline std::string name() const override
    {
        if (is_entity_mode_) {
            const std::string suffix = enable_multiselect_ ? "_ms" : "";
            if (min_planets_ > 0 && max_planets_gen_ > min_planets_) {
                return kGalconName + "_entity_" + std::to_string(min_planets_) + "to" + std::to_string(max_planets_gen_) + "p_p" + std::to_string(max_planets_) + "_f" + std::to_string(max_fleets_per_side_) + suffix;
            }
            return kGalconName + "_entity_" + std::to_string(num_planets_) + "p_p" + std::to_string(max_planets_) + "_f" + std::to_string(max_fleets_per_side_) + suffix;
        }
        return kGalconName + "_" + std::to_string(num_planets_) + "p_" + std::to_string(grid_width_) + "x" + std::to_string(grid_height_);
    }
    std::string toString() const override;

    int getRotatePosition(int position, utils::Rotation rotation) const override;
    int getRotateAction(int action_id, utils::Rotation rotation) const override;

    inline uint32_t getMapSeed() const { return map_seed_; }
    inline int getStepCount() const { return step_count_; }
    inline int getEpisodeMaxSteps() const { return episode_max_steps_; }
    inline double getEpisodeHalfX() const { return episode_half_x_; }
    inline double getEpisodeHalfY() const { return episode_half_y_; }
    inline bool isEntityMode() const { return is_entity_mode_; }
    inline int getMaxPlanets() const { return max_planets_; }
    inline int getMaxFleetsPerSide() const { return max_fleets_per_side_; }
    inline int getGridWidth() const { return grid_width_; }
    inline int getGridHeight() const { return grid_height_; }
    inline int getGridCells() const { return grid_cells_; }
    inline int getPairActionCount() const { return pair_action_count_; }
    inline int getRedirActionCount() const { return redir_action_count_; }
    inline int getPairPolicySize() const { return pair_policy_size_; }
    inline int getNumSendPcts() const { return num_send_pcts_; }
    inline double getSendRatioForPctIdx(int pct_idx) const
    {
        return (num_send_pcts_ <= 1) ? send_ratio_ : (static_cast<double>(pct_idx + 1) / static_cast<double>(num_send_pcts_));
    }
    inline int getObsChannels() const { return obs_channels_; }
    inline bool isMultiselectEnabled() const { return enable_multiselect_; }
    inline bool isSimultaneousMoves() const { return simultaneous_moves_; }
    inline bool hasPendingAction() const { return has_pending_action_; }
    inline bool isMultiselect() const { return enable_multiselect_; }
    inline bool isMultiselectAllowJoint() const { return multiselect_allow_joint_; }
    inline bool isG3Rules() const { return is_g3_rules_; }
    inline bool isMctsFastSpawn() const { return mcts_fast_spawn_; }
    inline bool usesG3FleetSpawn() const { return sim_state_ && sim_get_use_g3_fleet_spawn(sim_state_) != 0; }
    inline int32_t getActiveGameMode() const { return active_game_mode_; }
    inline const SimState* getSimState() const { return sim_state_; }
    std::vector<int32_t> getSortedFriendlyFleetIds(int32_t player) const;
    int getNumActivePlanets() const;
    void getLegalMultiselectMasks(int32_t target_idx, uint64_t& out_planet_mask, uint64_t& out_fleet_mask) const;
    void getLegalMultiselectMasksForPlayer(int32_t player, int32_t target_idx, uint64_t& out_planet_mask, uint64_t& out_fleet_mask) const;
    void getBaseLegalMultiselectState(uint64_t& out_base_planet_mask, uint64_t& out_base_fleet_mask, int32_t out_fleet_targets[64]) const;
    int getMinLegalPctIdxForPlanetMask(uint64_t planet_mask) const;
    void getMultiselectGeometry(int32_t target_idx, std::vector<float>& out_dist, std::vector<float>& out_already_tgt) const;

    static void setUpEnv();
    static bool isEntityObsMode();
    static int computeMaxPlanets();
    static int computeMaxFleetsPerSide();
    static int computeNumSlots();
    static int computeRedirActionCount();
    static int computeGridWidth();
    static int computeGridHeight();

private:
    struct FleetSnapshot {
        int32_t id;
        int32_t owner;
        int32_t src_id;
        int32_t tgt_idx;
        double ships;
        double cx;
        double cy;
        double radius;
        double eta_sec;
        double region;
    };

    void initConfig();
    int32_t resolveGameModeForSeed(uint32_t seed) const;
    double computeSendShips(double ships, double ratio) const;
    bool canSendPair(int32_t cur_player, int32_t src_idx, int32_t dst_idx,
                     const int32_t* p_owner, const int32_t* p_flags,
                     const double* p_region, const int32_t* player_team) const;
    bool canRedirectTo(int32_t cur_player, double fl_region_val, int32_t fl_tgt_idx, int32_t dst_idx,
                       const int32_t* p_owner, const int32_t* p_flags,
                       const double* p_region, const int32_t* player_team) const;
    void resolveEpisodeMapSpec(uint32_t seed, int& out_num_planets, double& out_half_x, double& out_half_y, double& out_neutral_max_cost) const;
    void generateAndSettleMap(uint32_t seed, int32_t game_mode, std::vector<GalconPlanetInit>& out_planets, double& out_half_x, double& out_half_y) const;
    void applyAction(int action_id, int32_t cur_player);
    void applyGalconAction(const GalconAction& action, int32_t cur_player);
    void applyMultiselectAction(const GalconAction& action, int32_t cur_player);
    void applySendWithRatio(int32_t src_cell, int32_t dst_cell, int32_t cur_player, double ratio);
    void applyEntitySendWithRatio(int32_t src_idx, int32_t dst_idx, int32_t cur_player, double ratio);
    void collectSortedFleets(int32_t cur_player, std::vector<FleetSnapshot>& out_friendly, std::vector<FleetSnapshot>& out_enemy, bool need_enemy = true) const;
    std::vector<float> getEntityFeatures(utils::Rotation rotation) const;
    void applyOrderToken(const std::string& tok, int32_t cur_player);
    void commitPendingPair(Player cur_player_enum, const GalconAction& cur_action, bool cur_exact, int32_t cur_src_cell, int32_t cur_dst_cell, double cur_ratio, bool profile_step = false);
    void clearPendingAction();
    void updateTerminalState();
    void updateLegalMask() const;
    int32_t worldToCell(double x, double y) const;
    int32_t findPlanetIdxAtCell(int32_t cell, int32_t owner_filter = -1) const;
    utils::Rotation effectiveRotation(utils::Rotation rotation) const;
    static void rotateUnitCoords(utils::Rotation rotation, float u, float v, float& out_u, float& out_v);
    static void rotateSignedCoords(utils::Rotation rotation, float x, float y, float& out_x, float& out_y);

    bool is_entity_mode_;
    int max_planets_;
    int max_fleets_per_side_;
    int entity_tokens_;
    int num_planets_;
    int min_planets_;
    int max_planets_gen_;
    double min_density_;
    double max_density_;
    double min_aspect_ratio_;
    double max_aspect_ratio_;
    bool dynamic_horizon_;
    bool dynamic_gamma_;
    int max_episode_steps_;
    int physics_substeps_;
    int fleet_top_k_;
    int landing_bucket_mode_;
    int feature_version_ = 1;
    float timeout_margin_base_ = -1.0f;
    float timeout_reward_ = 1.0f;
    bool timeout_is_draw_ = false;
    bool is_g3_rules_ = false;
    bool mcts_fast_spawn_ = false;
    std::vector<int32_t> game_mode_pool_;
    int32_t active_game_mode_ = SIM_MODE_CLASSIC;
    std::string map_generator_ = "auto";
    double mode_clock_ = 0.0;
    bool use_mode_timer_ = false;
    bool enable_fleet_redirection_;
    bool enable_multiselect_;
    bool multiselect_allow_joint_ = false;
    bool simultaneous_moves_;
    int num_send_pcts_;
    int grid_width_;
    int grid_height_;
    int grid_cells_;
    int pair_action_count_;
    int redir_action_count_;
    int pair_policy_size_;
    int total_num_actions_;
    int obs_channels_;

    double grid_square_size_;
    double grid_max_x_;
    double grid_max_y_;
    double tick_seconds_;
    double fleet_speed_;
    double send_ratio_;
    double min_send_ships_;
    double home_distance_fraction_;
    double neutral_min_cost_;
    double neutral_max_cost_;
    double neutral_min_production_;
    double neutral_max_production_;
    double max_expected_ships_;
    double max_expected_production_;
    double max_fleet_radius_;
    double max_expected_eta_;

    struct CalibObsEntry {
        float r_phys;
        float perp;
        float t_mult;
    };
    struct MapCalibGeom {
        int np = 0;
        std::vector<float> raw_dist_v2; // surface-to-surface distance (for v2/v6/v7 nearby planet buckets)
        std::vector<float> raw_d;       // surface-to-surface minus 2*kShipRadius
        std::vector<float> d_nom;       // nominal 20-ship directed distance for tunnel routing
        std::vector<float> d_small;     // 1-ship trickle directed distance (with v5 det/lag scale)
        std::vector<float> p_rad;
        std::vector<std::vector<CalibObsEntry>> obs_lists;
    };

    GalconEnv(const GalconEnv& other, bool for_search, bool copy_legal_mask);

    std::vector<double> bucket_lowers_;
    std::vector<double> bucket_uppers_;
    std::shared_ptr<const MapCalibGeom> cached_calib_geom_;
    uint64_t config_generation_ = 0;

    SimState* sim_state_;
    uint32_t map_seed_;
    double episode_half_x_;
    double episode_half_y_;
    int episode_max_steps_;
    float episode_gamma_;
    int step_count_;
    int32_t next_fleet_id_;
    bool done_;
    Player winner_;
    float terminal_score_;
    bool ignore_timeout_ = false;
    bool has_pending_action_;
    Player pending_player_;
    int pending_action_id_;
    GalconAction pending_action_;
    bool pending_has_exact_ratio_;
    int32_t pending_src_cell_;
    int32_t pending_dst_cell_;
    double pending_exact_ratio_;
    mutable std::vector<int8_t> pair_legal_mask_;
    mutable std::vector<int8_t> cell_min_legal_pct_;
    mutable bool legal_mask_dirty_ = false;
};

class GalconEnvLoader : public BaseEnvLoader<GalconAction, GalconEnv> {
public:
    struct MultiselectPolicyEntry {
        int16_t target_idx = -1; // -1 = PASS, 0..P-1 = target planet
        int8_t pct_idx = 0;
        uint64_t planet_mask = 0ULL;
        uint64_t fleet_mask = 0ULL;
        float prob = 0.0f;
    };

    void reset() override;
    bool loadFromString(const std::string& content) override;
    std::string toString() const override;
    void loadFromEnvironment(const GalconEnv& env, const std::vector<std::vector<std::pair<std::string, std::string>>>& action_info_history = {}) override;
    std::vector<float> getFeatures(const int pos, utils::Rotation rotation = utils::Rotation::kRotationNone) const override;
    void getFeaturesAndAuxTargets(const int pos, utils::Rotation rotation, std::vector<float>& out_features, std::vector<int8_t>& out_aux_own, std::vector<float>& out_aux_prod_share) const;
    void getFeaturesAndMultiselectLegalMasks(const int pos, utils::Rotation rotation, std::vector<float>& out_features, std::vector<int8_t>& out_aux_own, std::vector<float>& out_aux_prod_share, bool with_aux, uint64_t& out_legal_planets, uint64_t& out_legal_fleets, std::vector<int32_t>& out_fleet_targets) const;
    void getPairedFeaturesAndMultiselectLegalMasks(
        const int pos_a,
        const int pos_b,
        utils::Rotation rotation,
        std::vector<float>& out_features_a,
        std::vector<int8_t>& out_aux_own_a,
        std::vector<float>& out_aux_prod_share_a,
        uint64_t& out_legal_planets_a,
        uint64_t& out_legal_fleets_a,
        std::vector<int32_t>& out_fleet_targets_a,
        std::vector<float>& out_features_b,
        std::vector<int8_t>& out_aux_own_b,
        std::vector<float>& out_aux_prod_share_b,
        uint64_t& out_legal_planets_b,
        uint64_t& out_legal_fleets_b,
        std::vector<int32_t>& out_fleet_targets_b,
        bool with_aux) const;
    std::vector<float> getActionFeatures(const int pos, utils::Rotation rotation = utils::Rotation::kRotationNone) const override;
    std::vector<float> getValue(const int pos) const override;
    inline std::vector<float> getReward(const int pos) const override
    {
        (void)pos;
        return {0.0f};
    }
    inline std::string name() const override
    {
        if (GalconEnv::isEntityObsMode()) {
            const std::string suffix = config::env_galcon_enable_multiselect ? "_ms" : "";
            if (config::env_galcon_min_planets > 0 && config::env_galcon_max_planets_gen > config::env_galcon_min_planets) {
                return kGalconName + "_entity_" + std::to_string(config::env_galcon_min_planets) + "to" + std::to_string(config::env_galcon_max_planets_gen) + "p_p" + std::to_string(GalconEnv::computeMaxPlanets()) + "_f" + std::to_string(GalconEnv::computeMaxFleetsPerSide()) + suffix;
            }
            return kGalconName + "_entity_" + std::to_string(config::env_galcon_num_planets) + "p_p" + std::to_string(GalconEnv::computeMaxPlanets()) + "_f" + std::to_string(GalconEnv::computeMaxFleetsPerSide()) + suffix;
        }
        return kGalconName + "_" + std::to_string(config::env_galcon_num_planets) + "p_" + std::to_string(GalconEnv::computeGridWidth()) + "x" + std::to_string(GalconEnv::computeGridHeight());
    }
    int getPolicySize() const override;
    int getPairPolicySize() const;
    void getSparsePolicy(const int pos, utils::Rotation rotation, std::vector<std::pair<int, float>>& out_entries) const;
    void getSparseMultiselectPolicy(const int pos, std::vector<MultiselectPolicyEntry>& out_entries) const;
    int getRotatePosition(int position, utils::Rotation rotation) const override;
    int getRotateAction(int action_id, utils::Rotation rotation) const override;

    uint32_t getMapSeed() const;
    inline float getEpisodeGamma() const { return episode_gamma_; }

private:
    float episode_gamma_ = 1.0f;
};

} // namespace minizero::env::galcon
