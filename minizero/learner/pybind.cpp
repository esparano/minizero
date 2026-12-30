#include "configuration.h"
#include "data_loader.h"
#include "environment.h"
#include <cassert>
#include <memory>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
using namespace minizero;

std::shared_ptr<Environment> kEnvInstance;

namespace {

bool env_set_up = false;

// Environment constructors bake in config values seeded by Environment::setUpEnv()
// (e.g. env_board_size), so it must have run before the first construction.
void ensureEnvSetUp()
{
    if (env_set_up) { return; }
    minizero::env::setUpEnv();
    env_set_up = true;
}

void bindDataLoader(py::module_& m);

minizero::env::Player playerFromInt(int player)
{
    assert(player == static_cast<int>(minizero::env::Player::kPlayer1) ||
           player == static_cast<int>(minizero::env::Player::kPlayer2));
    return static_cast<minizero::env::Player>(player);
}

utils::Rotation rotationFromInt(int rotation)
{
    assert(rotation >= 0 && rotation < static_cast<int>(utils::Rotation::kRotateSize));
    return static_cast<utils::Rotation>(rotation);
}

std::vector<int> getActionIDs(const std::vector<Action>& actions)
{
    std::vector<int> action_ids;
    action_ids.reserve(actions.size());
    for (const auto& action : actions) { action_ids.push_back(action.getActionID()); }
    return action_ids;
}

std::vector<py::ssize_t> getInputShape(const Environment& env)
{
    return {env.getNumInputChannels(), env.getInputChannelHeight(), env.getInputChannelWidth()};
}

std::vector<py::ssize_t> getActionFeatureShape(const Environment& env)
{
    return {env.getNumActionFeatureChannels(), env.getHiddenChannelHeight(), env.getHiddenChannelWidth()};
}

std::vector<std::pair<int, int>> getActionHistory(const Environment& env)
{
    std::vector<std::pair<int, int>> action_history;
    action_history.reserve(env.getActionHistory().size());
    for (const auto& action : env.getActionHistory()) {
        action_history.emplace_back(action.getActionID(), static_cast<int>(action.getPlayer()));
    }
    return action_history;
}

} // namespace

Environment& getEnvInstance()
{
    // NOTE: unlike the Environment binding, this fallback can construct before setUpEnv() runs.
    // It is safe today because module getters are only used after load_config_file; a future
    // change could route this through ensureEnvSetUp() to make the invariant hold everywhere.
    if (!kEnvInstance) { kEnvInstance = std::make_shared<Environment>(); }
    return *kEnvInstance;
}

PYBIND11_MODULE(minizero_py, m)
{
    m.def("load_config_file", [](std::string file_name) {
        minizero::env::setUpEnv();
        env_set_up = true;
        minizero::config::ConfigureLoader cl;
        minizero::config::setConfiguration(cl);
        bool success = cl.loadFromFile(file_name);
        if (success) { kEnvInstance = std::make_shared<Environment>(); }
        return success;
    });
    m.def("load_config_string", [](std::string conf_str) {
        ensureEnvSetUp();
        minizero::config::ConfigureLoader cl;
        minizero::config::setConfiguration(cl);
        bool success = cl.loadFromString(conf_str);
        if (success) { kEnvInstance = std::make_shared<Environment>(); }
        return success;
    });
    m.def("use_gumbel", []() { return config::actor_use_gumbel; });
    m.def("use_sampled_actions", []() { return config::actor_use_sampled_actions; });
    m.def("get_sampled_action_size", []() { return config::actor_sampled_action_size; });
    m.def("sampled_with_replacement", []() { return config::actor_sampled_with_replacement; });
    m.def("get_sampled_root_temperature", []() { return config::actor_sampled_root_temperature; });
    m.def("use_playout_cap_randomization", []() { return config::actor_use_playout_cap_randomization; });
    m.def("get_pcr_full_search_prob", []() { return config::actor_pcr_full_search_prob; });
    m.def("get_pcr_fast_simulations", []() { return config::actor_pcr_fast_simulations; });
    m.def("get_pcr_full_simulations", []() { return config::actor_pcr_full_simulations; });
    m.def("get_pcr_full_sampled_action_size", []() { return config::actor_pcr_full_sampled_action_size; });
    m.def("get_pcr_full_gumbel_sample_size", []() { return config::actor_pcr_full_gumbel_sample_size; });
    m.def("get_pcr_fast_sampled_action_size", []() { return config::actor_pcr_fast_sampled_action_size; });
    m.def("get_pcr_fast_gumbel_sample_size", []() { return config::actor_pcr_fast_gumbel_sample_size; });
    m.def("get_zero_replay_buffer", []() { return config::zero_replay_buffer; });
    m.def("get_zero_replay_buffer_max", []() { return config::zero_replay_buffer_max; });
    m.def("get_zero_replay_buffer_growth_rate", []() { return config::zero_replay_buffer_growth_rate; });
    m.def("get_zero_replay_buffer_offset", []() { return config::zero_replay_buffer_offset; });
    m.def("get_effective_replay_buffer", [](int iteration) { return config::getEffectiveReplayBuffer(iteration); });
    m.def("use_per", []() { return config::learner_use_per; });
    m.def("get_learner_paired_simultaneous_ticks", []() { return config::learner_paired_simultaneous_ticks; });
    m.def("get_training_step", []() { return config::learner_training_step; });
    m.def("get_training_display_step", []() { return config::learner_training_display_step; });
    m.def("get_batch_size", []() { return config::learner_batch_size; });
    m.def("get_muzero_unrolling_step", []() { return config::learner_muzero_unrolling_step; });
    m.def("get_n_step_return", []() { return config::learner_n_step_return; });
    m.def("get_optimizer", []() { return config::learner_optimizer; });
    m.def("get_learning_rate", []() { return config::learner_learning_rate; });
    m.def("get_learner_lr_schedule", []() { return config::learner_lr_schedule; });
    m.def("get_momentum", []() { return config::learner_momentum; });
    m.def("get_weight_decay", []() { return config::learner_weight_decay; });
    m.def("get_value_loss_scale", []() { return config::learner_value_loss_scale; });
    m.def("get_aux_ownership_loss_scale", []() { return config::learner_aux_ownership_loss_scale; });
    m.def("get_aux_prod_share_loss_scale", []() { return config::learner_aux_prod_share_loss_scale; });
    m.def("get_multiselect_sel_loss_scale", []() { return config::learner_multiselect_sel_loss_scale; });
    m.def("get_multiselect_pct_loss_scale", []() { return config::learner_multiselect_pct_loss_scale; });
    m.def("get_nn_multiselect_hidden_dim", []() { return config::nn_multiselect_hidden_dim; });
    m.def("get_nn_multiselect_mix_components", []() { return config::nn_multiselect_mix_components; });
    m.def("get_game_name", []() { return getEnvInstance().name(); });
    m.def("get_nn_num_input_channels", []() { return getEnvInstance().getNumInputChannels(); });
    m.def("get_nn_input_channel_height", []() { return getEnvInstance().getInputChannelHeight(); });
    m.def("get_nn_input_channel_width", []() { return getEnvInstance().getInputChannelWidth(); });
    m.def("get_nn_num_hidden_channels", []() { return config::nn_num_hidden_channels; });
    m.def("get_nn_hidden_channel_height", []() { return getEnvInstance().getHiddenChannelHeight(); });
    m.def("get_nn_hidden_channel_width", []() { return getEnvInstance().getHiddenChannelWidth(); });
    m.def("get_nn_num_action_feature_channels", []() { return getEnvInstance().getNumActionFeatureChannels(); });
    m.def("get_nn_num_blocks", []() { return config::nn_num_blocks; });
    m.def("get_nn_action_size", []() { return getEnvInstance().getPolicySize(); });
    m.def("get_nn_num_value_hidden_channels", []() { return config::nn_num_value_hidden_channels; });
    m.def("get_nn_discrete_value_size", []() { return kEnvInstance->getDiscreteValueSize(); });
    m.def("get_nn_type_name", []() { return config::nn_type_name; });
    m.def("get_nn_norm_type", []() { return config::nn_norm_type; });
    m.def("get_nn_block_type", []() { return config::nn_block_type; });
    m.def("get_nn_policy_head_type", []() { return config::nn_policy_head_type; });
    m.def("get_nn_policy_head_embed_dim", []() { return config::nn_policy_head_embed_dim; });
    m.def("get_nn_pct_head_hidden_dim", []() { return config::nn_pct_head_hidden_dim; });
    m.def("get_nn_entity_slice_mode", []() { return config::nn_entity_slice_mode; });
    m.def("get_nn_use_bf16", []() { return config::nn_use_bf16; });
    m.def("get_nn_use_wdl_value_head", []() { return config::nn_use_wdl_value_head; });
    m.def("get_nn_num_value_bins", []() { return config::nn_num_value_bins; });
    m.def("get_nn_value_hl_gauss_sigma_ratio", []() { return config::nn_value_hl_gauss_sigma_ratio; });
    m.def("get_nn_margin_utility_weight", []() { return config::nn_margin_utility_weight; });
    m.def("get_learner_torch_compile", []() { return config::learner_torch_compile; });
    m.def("get_learner_ema_decay", []() { return config::learner_ema_decay; });
    m.def("get_learner_ema_use_warmup", []() { return config::learner_ema_use_warmup; });
    m.def("get_learner_ema_export_as_pt", []() { return config::learner_ema_export_as_pt; });
#if GALCON
    m.def("get_nn_num_send_pcts", []() { return getEnvInstance().getNumSendPcts(); });
    m.def("get_nn_pair_action_size", []() { return getEnvInstance().getPairPolicySize(); });
    m.def("get_env_galcon_obs_mode", []() { return config::env_galcon_obs_mode; });
    m.def("get_env_galcon_feature_version", []() { return config::env_galcon_feature_version; });
    m.def("get_env_galcon_max_planets", []() { return env::galcon::GalconEnv::computeMaxPlanets(); });
    m.def("get_env_galcon_max_fleets_per_side", []() { return env::galcon::GalconEnv::computeMaxFleetsPerSide(); });
    m.def("get_env_galcon_enable_multiselect", []() { return config::env_galcon_enable_multiselect; });
    m.def("get_env_galcon_multiselect_allow_joint", []() { return config::env_galcon_multiselect_allow_joint; });
    m.def("is_simultaneous_moves", []() { return config::env_galcon_simultaneous_moves; });
    m.def("get_env_galcon_timeout_is_draw", []() { return config::env_galcon_timeout_is_draw; });
    m.def("get_env_galcon_timeout_reward", []() { return config::env_galcon_timeout_reward; });
    m.def("get_env_galcon_mcts_fast_spawn", []() { return config::env_galcon_mcts_fast_spawn; });
#else
    m.def("get_nn_num_send_pcts", []() { return 1; });
    m.def("get_nn_pair_action_size", []() { return getEnvInstance().getPolicySize(); });
    m.def("get_env_galcon_obs_mode", []() { return std::string("grid"); });
    m.def("get_env_galcon_feature_version", []() { return 1; });
    m.def("get_env_galcon_max_planets", []() { return 64; });
    m.def("get_env_galcon_max_fleets_per_side", []() { return 50; });
    m.def("get_env_galcon_enable_multiselect", []() { return false; });
    m.def("is_simultaneous_moves", []() { return false; });
    m.def("get_env_galcon_timeout_is_draw", []() { return false; });
    m.def("get_env_galcon_timeout_reward", []() { return 1.0f; });
    m.def("get_env_galcon_mcts_fast_spawn", []() { return false; });
#endif
    m.def("get_grad_clip_value", []() { return config::learner_grad_clip_value; });

    py::class_<Environment>(m, "Environment", "MiniZero environment for the compiled GAME_TYPE.")
        .def(py::init([]() {
            ensureEnvSetUp();
            auto env = std::make_unique<Environment>();
            env->reset(); // stochastic env constructors do not set up the initial position
            return env;
        }))
        .def("reset", [](Environment& env) { env.reset(); })
        .def(
            "act",
            [](Environment& env, int action_id) {
                return env.act(Action(action_id, env.getTurn()));
            },
            py::arg("action_id"))
        .def("legal_actions", [](const Environment& env) { return getActionIDs(env.getLegalActions()); })
        .def(
            "is_legal_action",
            [](const Environment& env, int action_id) {
                return env.isLegalAction(Action(action_id, env.getTurn()));
            },
            py::arg("action_id"))
        .def(
            "is_legal_action",
            [](const Environment& env, int action_id, int player) {
                return env.isLegalAction(Action(action_id, playerFromInt(player)));
            },
            py::arg("action_id"),
            py::arg("player"))
        .def("is_terminal", &Environment::isTerminal)
        .def("turn", [](const Environment& env) { return static_cast<int>(env.getTurn()); })
        .def("reward", &Environment::getReward)
        .def("eval_score", &Environment::getEvalScore, py::arg("is_resign") = false)
        .def(
            "features",
            [](const Environment& env, int rotation) {
                const std::vector<float> features = env.getFeatures(rotationFromInt(rotation));
                return py::array_t<float>(getInputShape(env), features.data());
            },
            py::arg("rotation") = 0)
        .def(
            "action_features",
            [](const Environment& env, int action_id, int rotation) {
                const std::vector<float> action_features = env.getActionFeatures(Action(action_id, env.getTurn()), rotationFromInt(rotation));
                return py::array_t<float>(getActionFeatureShape(env), action_features.data());
            },
            py::arg("action_id"),
            py::arg("rotation") = 0)
        .def("action_history", &getActionHistory)
        .def("name", &Environment::name)
        .def("policy_size", &Environment::getPolicySize)
        .def("num_players", &Environment::getNumPlayer)
        .def("input_shape", &getInputShape)
        .def("action_feature_shape", &getActionFeatureShape)
        .def(
            "hidden_shape",
            [](const Environment& env) {
                return std::vector<int>{
                    config::nn_num_hidden_channels,
                    env.getHiddenChannelHeight(),
                    env.getHiddenChannelWidth()};
            })
        .def("discrete_value_size", &Environment::getDiscreteValueSize)
        .def("to_string", &Environment::toString)
        .def("__str__", &Environment::toString)
        .def("rotate_position", [](const Environment& env, int pos, int rotation) { return env.getRotatePosition(pos, rotationFromInt(rotation)); }, py::arg("pos"), py::arg("rotation"))
        .def("rotate_action", [](const Environment& env, int action_id, int rotation) { return env.getRotateAction(action_id, rotationFromInt(rotation)); }, py::arg("action_id"), py::arg("rotation"))
#if GALCON
        .def("reset_seed", [](Environment& env, uint32_t seed) { env.reset(seed); }, py::arg("seed"))
        .def("reset_with_planets", [](Environment& env,
                                      const std::vector<int32_t>& p_id,
                                      const std::vector<int32_t>& p_owner,
                                      const std::vector<double>& p_ships,
                                      const std::vector<double>& p_x,
                                      const std::vector<double>& p_y,
                                      const std::vector<double>& p_prod,
                                      const std::vector<double>& p_radius,
                                      uint32_t seed) {
            std::vector<minizero::env::galcon::GalconPlanetInit> planets;
            planets.reserve(p_id.size());
            for (size_t i = 0; i < p_id.size(); ++i) {
                planets.push_back({p_id[i], p_owner[i], p_ships[i], p_x[i], p_y[i], p_prod[i], p_radius[i]});
            }
            env.resetWithPlanets(planets, seed);
        }, py::arg("p_id"), py::arg("p_owner"), py::arg("p_ships"), py::arg("p_x"), py::arg("p_y"), py::arg("p_prod"), py::arg("p_radius"), py::arg("seed") = 0)
        .def("map_seed", &Environment::getMapSeed)
        .def("step_count", &Environment::getStepCount)
        .def("episode_max_steps", &Environment::getEpisodeMaxSteps)
        .def("episode_half_x", &Environment::getEpisodeHalfX)
        .def("episode_half_y", &Environment::getEpisodeHalfY)
        .def("reward_discount", &Environment::getRewardDiscount)
        .def("obs_channels", &Environment::getObsChannels)
        .def("num_send_pcts", &Environment::getNumSendPcts)
        .def("pair_policy_size", &Environment::getPairPolicySize)
        .def("legal_pair_actions", &Environment::getLegalPairActions)
        .def("min_legal_pct_idx", &Environment::getMinLegalPctIdx, py::arg("src_cell"))
        .def("is_entity_mode", &Environment::isEntityMode)
        .def("is_multiselect", &Environment::isMultiselect)
        .def("is_multiselect_allow_joint", &Environment::isMultiselectAllowJoint)
        .def("legal_multiselect_masks", [](const Environment& env, int target_idx) {
            uint64_t pm = 0ULL, fm = 0ULL;
            env.getLegalMultiselectMasks(static_cast<int32_t>(target_idx), pm, fm);
            return std::make_pair(pm, fm);
        }, py::arg("target_idx"))
        .def("min_legal_pct_for_planet_mask", &Environment::getMinLegalPctIdxForPlanetMask, py::arg("planet_mask"))
        .def("max_planets", &Environment::getMaxPlanets)
        .def("max_fleets_per_side", &Environment::getMaxFleetsPerSide)
        .def("sorted_friendly_fleet_ids", [](const Environment& env, int player) {
            return env.getSortedFriendlyFleetIds(static_cast<int32_t>(player));
        }, py::arg("player"))
        .def("is_simultaneous_moves", &Environment::isSimultaneousMoves)
        .def("is_g3_rules", &Environment::isG3Rules)
        .def("is_mcts_fast_spawn", &Environment::isMctsFastSpawn)
        .def("uses_g3_fleet_spawn", &Environment::usesG3FleetSpawn)
        .def("copy", [](const Environment& env) { return Environment(env); })
        .def("assign_from", [](Environment& env, const Environment& other) { env = other; }, py::arg("other"))
        .def("copy_for_search_from", &Environment::copyForSearchFrom, py::arg("other"), py::arg("copy_legal_mask") = false)
        .def("has_pending_action", &Environment::hasPendingAction)
        .def("set_turn", [](Environment& env, int player) { env.setTurn(playerFromInt(player)); }, py::arg("player"))
        .def("set_ignore_timeout", &Environment::setIgnoreTimeout, py::arg("ignore"))
        .def("get_ignore_timeout", &Environment::getIgnoreTimeout)
        .def("step_simultaneous", &Environment::stepSimultaneous, py::arg("p1_tokens"), py::arg("p2_tokens"))
        .def("step_simultaneous_dt", &Environment::stepSimultaneousWithDt, py::arg("p1_tokens"), py::arg("p2_tokens"), py::arg("step_dt"), py::arg("step_substeps"), py::arg("advance_step_count") = true)
        .def("act_str", [](Environment& env, int player, const std::string& tok) {
            std::string p_str = (player == 1) ? "B" : "W";
            return env.act(std::vector<std::string>{p_str, tok});
        }, py::arg("player"), py::arg("token"))
        .def("get_planets", [](const Environment& env) {
            SimStateView view;
            sim_get_state_view(env.getSimState(), &view);
            py::list out;
            for (int32_t i = 0; i < view.n_planets; ++i) {
                py::dict d;
                d["id"] = view.p_id[i];
                d["owner"] = view.p_owner[i];
                d["ships"] = view.p_ships[i];
                d["x"] = view.p_x[i];
                d["y"] = view.p_y[i];
                d["production"] = view.p_prod[i];
                d["radius"] = view.p_radius[i];
                out.append(d);
            }
            return out;
        })
        .def("get_fleets", [](const Environment& env, bool include_units) {
            SimStateView view;
            sim_get_state_view(env.getSimState(), &view);
            py::list out;
            if (view.n_fleets > 0) {
                std::vector<int32_t> fid(view.n_fleets), fown(view.n_fleets), fsrc(view.n_fleets), ftgt(view.n_fleets), fus(view.n_fleets), fuc(view.n_fleets);
                std::vector<double> fsh(view.n_fleets), fcx(view.n_fleets), fcy(view.n_fleets), frad(view.n_fleets);
                sim_read_fleets(env.getSimState(), fid.data(), fown.data(), fsrc.data(), ftgt.data(), fus.data(), fuc.data(), fsh.data(), fcx.data(), fcy.data(), frad.data());
                std::vector<double> ux, uy, uhx, uhy;
                int32_t n_units = 0;
                if (include_units) {
                    int32_t meta[7] = {0};
                    sim_get_meta(env.getSimState(), meta);
                    n_units = meta[5];
                    if (n_units > 0) {
                        ux.resize(static_cast<size_t>(n_units));
                        uy.resize(static_cast<size_t>(n_units));
                        uhx.resize(static_cast<size_t>(n_units));
                        uhy.resize(static_cast<size_t>(n_units));
                        sim_read_units(env.getSimState(), ux.data(), uy.data());
                        sim_read_unit_headings(env.getSimState(), uhx.data(), uhy.data());
                    }
                }
                for (int32_t f = 0; f < view.n_fleets; ++f) {
                    py::dict d;
                    d["id"] = fid[f];
                    d["owner"] = fown[f];
                    d["source"] = fsrc[f];
                    d["target_idx"] = ftgt[f];
                    d["target_id"] = (ftgt[f] >= 0 && ftgt[f] < view.n_planets) ? view.p_id[ftgt[f]] : -1;
                    d["ships"] = fsh[f];
                    d["x"] = fcx[f];
                    d["y"] = fcy[f];
                    d["radius"] = frad[f];
                    d["num_units"] = fuc[f];
                    if (include_units && fuc[f] > 0 && fus[f] >= 0 && (fus[f] + fuc[f]) <= n_units) {
                        py::list u_list;
                        py::list h_list;
                        for (int32_t k = 0; k < fuc[f]; ++k) {
                            const size_t idx = static_cast<size_t>(fus[f] + k);
                            py::list xy;
                            xy.append(ux[idx]);
                            xy.append(uy[idx]);
                            u_list.append(xy);
                            py::list hxy;
                            hxy.append(uhx[idx]);
                            hxy.append(uhy[idx]);
                            h_list.append(hxy);
                        }
                        d["units"] = u_list;
                        d["unit_headings"] = h_list;
                    }
                    out.append(d);
                }
            }
            return out;
        }, py::arg("include_units") = true)
        .def(
            "clone_for_search", [](const Environment& env, bool copy_legal_mask) {
                return Environment::cloneForSearch(env, copy_legal_mask);
            },
            py::arg("copy_legal_mask") = false,
            "Lightweight search-only clone omitting map-gen config and action/obs history; do not call reset() on a search clone.")
        .def("save_compact_search_state", [](const Environment& env) {
            const size_t sz = env.compactSearchStateSize();
            if (sz == 0) { return py::bytes(""); }
            std::string buf(sz, '\0');
            const size_t written = env.saveCompactSearchState(reinterpret_cast<uint8_t*>(&buf[0]), sz);
            buf.resize(written);
            return py::bytes(buf);
        })
        .def("restore_compact_search_state", [](Environment& env, py::bytes data) {
            std::string buf = data;
            return env.restoreCompactSearchState(reinterpret_cast<const uint8_t*>(buf.data()), buf.size());
        }, py::arg("data"))
#endif
        ; // NOLINT(whitespace/semicolon)

    bindDataLoader(m);
}

namespace {

void bindDataLoader(py::module_& m)
{
    py::class_<learner::DataLoader>(m, "DataLoader")
        .def(py::init<std::string>())
        .def("initialize", &learner::DataLoader::initialize)
        .def("load_data_from_file", &learner::DataLoader::loadDataFromFile, py::call_guard<py::gil_scoped_release>())
        .def(
            "update_priority", [](learner::DataLoader& data_loader, py::array_t<int>& sampled_index, py::array_t<float>& batch_values) {
                auto sampled_index_buf = sampled_index.request();
                auto batch_values_buf = batch_values.request();
                py::gil_scoped_release release;
                data_loader.updatePriority(static_cast<int*>(sampled_index_buf.ptr), static_cast<float*>(batch_values_buf.ptr));
            })
        .def(
            "start_sample_data", [](learner::DataLoader& data_loader, py::array_t<float>& features, py::array_t<float>& action_features, py::array_t<float>& policy, py::array_t<float>& value, py::array_t<float>& reward, py::array_t<float>& loss_scale, py::array_t<int>& sampled_index) {
                // Caller must keep the backing numpy buffers alive and untouched until finish_sample_data().
                auto data_ptr = data_loader.getSharedData()->getDataPtr();
                data_ptr->features_ = static_cast<float*>(features.request().ptr);
                data_ptr->action_features_ = static_cast<float*>(action_features.request().ptr);
                data_ptr->policy_ = static_cast<float*>(policy.request().ptr);
                data_ptr->value_ = static_cast<float*>(value.request().ptr);
                data_ptr->reward_ = static_cast<float*>(reward.request().ptr);
                data_ptr->loss_scale_ = static_cast<float*>(loss_scale.request().ptr);
                data_ptr->sampled_index_ = static_cast<int*>(sampled_index.request().ptr);
                data_ptr->pct_pair_idx_ = nullptr;
                data_ptr->pct_pair_weight_ = nullptr;
                data_ptr->pct_target_ = nullptr;
                data_ptr->pct_max_pairs_ = 0;
                data_ptr->aux_own_ = nullptr;
                data_ptr->aux_prod_share_ = nullptr;
                data_ptr->ms_cand_tgt_ = nullptr;
                data_ptr->ms_max_cands_ = 0;
                data_loader.startSampleData();
            })
        .def(
            "start_sample_data_pct", [](learner::DataLoader& data_loader, py::array_t<float>& features, py::array_t<float>& action_features, py::array_t<float>& policy, py::array_t<float>& value, py::array_t<float>& reward, py::array_t<float>& loss_scale, py::array_t<int>& sampled_index, py::array_t<int>& pct_pair_idx, py::array_t<float>& pct_pair_weight, py::array_t<float>& pct_target, int pct_max_pairs) {
                auto data_ptr = data_loader.getSharedData()->getDataPtr();
                data_ptr->features_ = static_cast<float*>(features.request().ptr);
                data_ptr->action_features_ = static_cast<float*>(action_features.request().ptr);
                data_ptr->policy_ = static_cast<float*>(policy.request().ptr);
                data_ptr->value_ = static_cast<float*>(value.request().ptr);
                data_ptr->reward_ = static_cast<float*>(reward.request().ptr);
                data_ptr->loss_scale_ = static_cast<float*>(loss_scale.request().ptr);
                data_ptr->sampled_index_ = static_cast<int*>(sampled_index.request().ptr);
                data_ptr->pct_pair_idx_ = static_cast<int*>(pct_pair_idx.request().ptr);
                data_ptr->pct_pair_weight_ = static_cast<float*>(pct_pair_weight.request().ptr);
                data_ptr->pct_target_ = static_cast<float*>(pct_target.request().ptr);
                data_ptr->pct_max_pairs_ = pct_max_pairs;
                data_ptr->aux_own_ = nullptr;
                data_ptr->aux_prod_share_ = nullptr;
                data_ptr->ms_cand_tgt_ = nullptr;
                data_ptr->ms_max_cands_ = 0;
                data_loader.startSampleData();
            })
        .def(
            "start_sample_data_pct_aux", [](learner::DataLoader& data_loader, py::array_t<float>& features, py::array_t<float>& action_features, py::array_t<float>& policy, py::array_t<float>& value, py::array_t<float>& reward, py::array_t<float>& loss_scale, py::array_t<int>& sampled_index, py::array_t<int>& pct_pair_idx, py::array_t<float>& pct_pair_weight, py::array_t<float>& pct_target, int pct_max_pairs, py::array_t<int8_t>& aux_own, py::array_t<float>& aux_prod_share) {
                auto data_ptr = data_loader.getSharedData()->getDataPtr();
                data_ptr->features_ = static_cast<float*>(features.request().ptr);
                data_ptr->action_features_ = static_cast<float*>(action_features.request().ptr);
                data_ptr->policy_ = static_cast<float*>(policy.request().ptr);
                data_ptr->value_ = static_cast<float*>(value.request().ptr);
                data_ptr->reward_ = static_cast<float*>(reward.request().ptr);
                data_ptr->loss_scale_ = static_cast<float*>(loss_scale.request().ptr);
                data_ptr->sampled_index_ = static_cast<int*>(sampled_index.request().ptr);
                data_ptr->pct_pair_idx_ = static_cast<int*>(pct_pair_idx.request().ptr);
                data_ptr->pct_pair_weight_ = static_cast<float*>(pct_pair_weight.request().ptr);
                data_ptr->pct_target_ = static_cast<float*>(pct_target.request().ptr);
                data_ptr->pct_max_pairs_ = pct_max_pairs;
                data_ptr->aux_own_ = static_cast<int8_t*>(aux_own.request().ptr);
                data_ptr->aux_prod_share_ = static_cast<float*>(aux_prod_share.request().ptr);
                data_ptr->ms_cand_tgt_ = nullptr;
                data_ptr->ms_max_cands_ = 0;
                data_loader.startSampleData();
            })
        .def(
            "start_sample_data_ms", [](learner::DataLoader& data_loader, py::array_t<float>& features, py::array_t<float>& action_features, py::array_t<float>& policy, py::array_t<float>& value, py::array_t<float>& reward, py::array_t<float>& loss_scale, py::array_t<int>& sampled_index, py::array_t<int32_t>& ms_cand_tgt, py::array_t<int32_t>& ms_cand_pct, py::array_t<uint64_t>& ms_cand_pmask, py::array_t<uint64_t>& ms_cand_fmask, py::array_t<float>& ms_cand_weight, py::array_t<uint64_t>& ms_legal_pmask, py::array_t<uint64_t>& ms_legal_fmask, py::array_t<int32_t>& ms_fleet_tgt, int ms_max_cands) {
                auto data_ptr = data_loader.getSharedData()->getDataPtr();
                data_ptr->features_ = static_cast<float*>(features.request().ptr);
                data_ptr->action_features_ = static_cast<float*>(action_features.request().ptr);
                data_ptr->policy_ = static_cast<float*>(policy.request().ptr);
                data_ptr->value_ = static_cast<float*>(value.request().ptr);
                data_ptr->reward_ = static_cast<float*>(reward.request().ptr);
                data_ptr->loss_scale_ = static_cast<float*>(loss_scale.request().ptr);
                data_ptr->sampled_index_ = static_cast<int*>(sampled_index.request().ptr);
                data_ptr->pct_pair_idx_ = nullptr;
                data_ptr->pct_pair_weight_ = nullptr;
                data_ptr->pct_target_ = nullptr;
                data_ptr->pct_max_pairs_ = 0;
                data_ptr->aux_own_ = nullptr;
                data_ptr->aux_prod_share_ = nullptr;
                data_ptr->ms_cand_tgt_ = static_cast<int32_t*>(ms_cand_tgt.request().ptr);
                data_ptr->ms_cand_pct_ = static_cast<int32_t*>(ms_cand_pct.request().ptr);
                data_ptr->ms_cand_pmask_ = static_cast<uint64_t*>(ms_cand_pmask.request().ptr);
                data_ptr->ms_cand_fmask_ = static_cast<uint64_t*>(ms_cand_fmask.request().ptr);
                data_ptr->ms_cand_weight_ = static_cast<float*>(ms_cand_weight.request().ptr);
                data_ptr->ms_legal_pmask_ = static_cast<uint64_t*>(ms_legal_pmask.request().ptr);
                data_ptr->ms_legal_fmask_ = static_cast<uint64_t*>(ms_legal_fmask.request().ptr);
                data_ptr->ms_fleet_tgt_ = static_cast<int32_t*>(ms_fleet_tgt.request().ptr);
                data_ptr->ms_max_cands_ = ms_max_cands;
                data_loader.startSampleData();
            })
        .def(
            "start_sample_data_ms_aux", [](learner::DataLoader& data_loader, py::array_t<float>& features, py::array_t<float>& action_features, py::array_t<float>& policy, py::array_t<float>& value, py::array_t<float>& reward, py::array_t<float>& loss_scale, py::array_t<int>& sampled_index, py::array_t<int32_t>& ms_cand_tgt, py::array_t<int32_t>& ms_cand_pct, py::array_t<uint64_t>& ms_cand_pmask, py::array_t<uint64_t>& ms_cand_fmask, py::array_t<float>& ms_cand_weight, py::array_t<uint64_t>& ms_legal_pmask, py::array_t<uint64_t>& ms_legal_fmask, py::array_t<int32_t>& ms_fleet_tgt, int ms_max_cands, py::array_t<int8_t>& aux_own, py::array_t<float>& aux_prod_share) {
                auto data_ptr = data_loader.getSharedData()->getDataPtr();
                data_ptr->features_ = static_cast<float*>(features.request().ptr);
                data_ptr->action_features_ = static_cast<float*>(action_features.request().ptr);
                data_ptr->policy_ = static_cast<float*>(policy.request().ptr);
                data_ptr->value_ = static_cast<float*>(value.request().ptr);
                data_ptr->reward_ = static_cast<float*>(reward.request().ptr);
                data_ptr->loss_scale_ = static_cast<float*>(loss_scale.request().ptr);
                data_ptr->sampled_index_ = static_cast<int*>(sampled_index.request().ptr);
                data_ptr->pct_pair_idx_ = nullptr;
                data_ptr->pct_pair_weight_ = nullptr;
                data_ptr->pct_target_ = nullptr;
                data_ptr->pct_max_pairs_ = 0;
                data_ptr->aux_own_ = static_cast<int8_t*>(aux_own.request().ptr);
                data_ptr->aux_prod_share_ = static_cast<float*>(aux_prod_share.request().ptr);
                data_ptr->ms_cand_tgt_ = static_cast<int32_t*>(ms_cand_tgt.request().ptr);
                data_ptr->ms_cand_pct_ = static_cast<int32_t*>(ms_cand_pct.request().ptr);
                data_ptr->ms_cand_pmask_ = static_cast<uint64_t*>(ms_cand_pmask.request().ptr);
                data_ptr->ms_cand_fmask_ = static_cast<uint64_t*>(ms_cand_fmask.request().ptr);
                data_ptr->ms_cand_weight_ = static_cast<float*>(ms_cand_weight.request().ptr);
                data_ptr->ms_legal_pmask_ = static_cast<uint64_t*>(ms_legal_pmask.request().ptr);
                data_ptr->ms_legal_fmask_ = static_cast<uint64_t*>(ms_legal_fmask.request().ptr);
                data_ptr->ms_fleet_tgt_ = static_cast<int32_t*>(ms_fleet_tgt.request().ptr);
                data_ptr->ms_max_cands_ = ms_max_cands;
                data_loader.startSampleData();
            })
        .def(
            "finish_sample_data", [](learner::DataLoader& data_loader) {
                py::gil_scoped_release release;
                data_loader.finishSampleData();
            })
        .def(
            "sample_data", [](learner::DataLoader& data_loader, py::array_t<float>& features, py::array_t<float>& action_features, py::array_t<float>& policy, py::array_t<float>& value, py::array_t<float>& reward, py::array_t<float>& loss_scale, py::array_t<int>& sampled_index) {
                // Acquire buffer views while holding the GIL (PyObject_GetBuffer/PyBuffer_Release
                // are CPython C-API calls), then release the GIL for the C++ worker threads.
                auto features_buf = features.request();
                auto action_features_buf = action_features.request();
                auto policy_buf = policy.request();
                auto value_buf = value.request();
                auto reward_buf = reward.request();
                auto loss_scale_buf = loss_scale.request();
                auto sampled_index_buf = sampled_index.request();
                auto data_ptr = data_loader.getSharedData()->getDataPtr();
                data_ptr->features_ = static_cast<float*>(features_buf.ptr);
                data_ptr->action_features_ = static_cast<float*>(action_features_buf.ptr);
                data_ptr->policy_ = static_cast<float*>(policy_buf.ptr);
                data_ptr->value_ = static_cast<float*>(value_buf.ptr);
                data_ptr->reward_ = static_cast<float*>(reward_buf.ptr);
                data_ptr->loss_scale_ = static_cast<float*>(loss_scale_buf.ptr);
                data_ptr->sampled_index_ = static_cast<int*>(sampled_index_buf.ptr);
                data_ptr->pct_pair_idx_ = nullptr;
                data_ptr->pct_pair_weight_ = nullptr;
                data_ptr->pct_target_ = nullptr;
                data_ptr->pct_max_pairs_ = 0;
                data_ptr->aux_own_ = nullptr;
                data_ptr->aux_prod_share_ = nullptr;
                data_ptr->ms_cand_tgt_ = nullptr;
                data_ptr->ms_max_cands_ = 0;
                py::gil_scoped_release release;
                data_loader.sampleData();
            })
        .def(
            "sample_data_pct", [](learner::DataLoader& data_loader, py::array_t<float>& features, py::array_t<float>& action_features, py::array_t<float>& policy, py::array_t<float>& value, py::array_t<float>& reward, py::array_t<float>& loss_scale, py::array_t<int>& sampled_index, py::array_t<int>& pct_pair_idx, py::array_t<float>& pct_pair_weight, py::array_t<float>& pct_target, int pct_max_pairs) {
                auto features_buf = features.request();
                auto action_features_buf = action_features.request();
                auto policy_buf = policy.request();
                auto value_buf = value.request();
                auto reward_buf = reward.request();
                auto loss_scale_buf = loss_scale.request();
                auto sampled_index_buf = sampled_index.request();
                auto pct_idx_buf = pct_pair_idx.request();
                auto pct_w_buf = pct_pair_weight.request();
                auto pct_t_buf = pct_target.request();
                auto data_ptr = data_loader.getSharedData()->getDataPtr();
                data_ptr->features_ = static_cast<float*>(features_buf.ptr);
                data_ptr->action_features_ = static_cast<float*>(action_features_buf.ptr);
                data_ptr->policy_ = static_cast<float*>(policy_buf.ptr);
                data_ptr->value_ = static_cast<float*>(value_buf.ptr);
                data_ptr->reward_ = static_cast<float*>(reward_buf.ptr);
                data_ptr->loss_scale_ = static_cast<float*>(loss_scale_buf.ptr);
                data_ptr->sampled_index_ = static_cast<int*>(sampled_index_buf.ptr);
                data_ptr->pct_pair_idx_ = static_cast<int*>(pct_idx_buf.ptr);
                data_ptr->pct_pair_weight_ = static_cast<float*>(pct_w_buf.ptr);
                data_ptr->pct_target_ = static_cast<float*>(pct_t_buf.ptr);
                data_ptr->pct_max_pairs_ = pct_max_pairs;
                data_ptr->aux_own_ = nullptr;
                data_ptr->aux_prod_share_ = nullptr;
                data_ptr->ms_cand_tgt_ = nullptr;
                data_ptr->ms_max_cands_ = 0;
                py::gil_scoped_release release;
                data_loader.sampleData();
            })
        .def(
            "sample_data_pct_aux", [](learner::DataLoader& data_loader, py::array_t<float>& features, py::array_t<float>& action_features, py::array_t<float>& policy, py::array_t<float>& value, py::array_t<float>& reward, py::array_t<float>& loss_scale, py::array_t<int>& sampled_index, py::array_t<int>& pct_pair_idx, py::array_t<float>& pct_pair_weight, py::array_t<float>& pct_target, int pct_max_pairs, py::array_t<int8_t>& aux_own, py::array_t<float>& aux_prod_share) {
                auto features_buf = features.request();
                auto action_features_buf = action_features.request();
                auto policy_buf = policy.request();
                auto value_buf = value.request();
                auto reward_buf = reward.request();
                auto loss_scale_buf = loss_scale.request();
                auto sampled_index_buf = sampled_index.request();
                auto pct_idx_buf = pct_pair_idx.request();
                auto pct_w_buf = pct_pair_weight.request();
                auto pct_t_buf = pct_target.request();
                auto aux_own_buf = aux_own.request();
                auto aux_prod_buf = aux_prod_share.request();
                auto data_ptr = data_loader.getSharedData()->getDataPtr();
                data_ptr->features_ = static_cast<float*>(features_buf.ptr);
                data_ptr->action_features_ = static_cast<float*>(action_features_buf.ptr);
                data_ptr->policy_ = static_cast<float*>(policy_buf.ptr);
                data_ptr->value_ = static_cast<float*>(value_buf.ptr);
                data_ptr->reward_ = static_cast<float*>(reward_buf.ptr);
                data_ptr->loss_scale_ = static_cast<float*>(loss_scale_buf.ptr);
                data_ptr->sampled_index_ = static_cast<int*>(sampled_index_buf.ptr);
                data_ptr->pct_pair_idx_ = static_cast<int*>(pct_idx_buf.ptr);
                data_ptr->pct_pair_weight_ = static_cast<float*>(pct_w_buf.ptr);
                data_ptr->pct_target_ = static_cast<float*>(pct_t_buf.ptr);
                data_ptr->pct_max_pairs_ = pct_max_pairs;
                data_ptr->aux_own_ = static_cast<int8_t*>(aux_own_buf.ptr);
                data_ptr->aux_prod_share_ = static_cast<float*>(aux_prod_buf.ptr);
                data_ptr->ms_cand_tgt_ = nullptr;
                data_ptr->ms_max_cands_ = 0;
                py::gil_scoped_release release;
                data_loader.sampleData();
            })
        .def(
            "sample_data_ms", [](learner::DataLoader& data_loader, py::array_t<float>& features, py::array_t<float>& action_features, py::array_t<float>& policy, py::array_t<float>& value, py::array_t<float>& reward, py::array_t<float>& loss_scale, py::array_t<int>& sampled_index, py::array_t<int32_t>& ms_cand_tgt, py::array_t<int32_t>& ms_cand_pct, py::array_t<uint64_t>& ms_cand_pmask, py::array_t<uint64_t>& ms_cand_fmask, py::array_t<float>& ms_cand_weight, py::array_t<uint64_t>& ms_legal_pmask, py::array_t<uint64_t>& ms_legal_fmask, py::array_t<int32_t>& ms_fleet_tgt, int ms_max_cands) {
                auto features_buf = features.request();
                auto action_features_buf = action_features.request();
                auto policy_buf = policy.request();
                auto value_buf = value.request();
                auto reward_buf = reward.request();
                auto loss_scale_buf = loss_scale.request();
                auto sampled_index_buf = sampled_index.request();
                auto ms_tgt_buf = ms_cand_tgt.request();
                auto ms_pct_buf = ms_cand_pct.request();
                auto ms_pm_buf = ms_cand_pmask.request();
                auto ms_fm_buf = ms_cand_fmask.request();
                auto ms_w_buf = ms_cand_weight.request();
                auto ms_lp_buf = ms_legal_pmask.request();
                auto ms_lf_buf = ms_legal_fmask.request();
                auto ms_ft_buf = ms_fleet_tgt.request();
                auto data_ptr = data_loader.getSharedData()->getDataPtr();
                data_ptr->features_ = static_cast<float*>(features_buf.ptr);
                data_ptr->action_features_ = static_cast<float*>(action_features_buf.ptr);
                data_ptr->policy_ = static_cast<float*>(policy_buf.ptr);
                data_ptr->value_ = static_cast<float*>(value_buf.ptr);
                data_ptr->reward_ = static_cast<float*>(reward_buf.ptr);
                data_ptr->loss_scale_ = static_cast<float*>(loss_scale_buf.ptr);
                data_ptr->sampled_index_ = static_cast<int*>(sampled_index_buf.ptr);
                data_ptr->pct_pair_idx_ = nullptr;
                data_ptr->pct_pair_weight_ = nullptr;
                data_ptr->pct_target_ = nullptr;
                data_ptr->pct_max_pairs_ = 0;
                data_ptr->aux_own_ = nullptr;
                data_ptr->aux_prod_share_ = nullptr;
                data_ptr->ms_cand_tgt_ = static_cast<int32_t*>(ms_tgt_buf.ptr);
                data_ptr->ms_cand_pct_ = static_cast<int32_t*>(ms_pct_buf.ptr);
                data_ptr->ms_cand_pmask_ = static_cast<uint64_t*>(ms_pm_buf.ptr);
                data_ptr->ms_cand_fmask_ = static_cast<uint64_t*>(ms_fm_buf.ptr);
                data_ptr->ms_cand_weight_ = static_cast<float*>(ms_w_buf.ptr);
                data_ptr->ms_legal_pmask_ = static_cast<uint64_t*>(ms_lp_buf.ptr);
                data_ptr->ms_legal_fmask_ = static_cast<uint64_t*>(ms_lf_buf.ptr);
                data_ptr->ms_fleet_tgt_ = static_cast<int32_t*>(ms_ft_buf.ptr);
                data_ptr->ms_max_cands_ = ms_max_cands;
                py::gil_scoped_release release;
                data_loader.sampleData();
            })
        .def(
            "sample_data_ms_aux", [](learner::DataLoader& data_loader, py::array_t<float>& features, py::array_t<float>& action_features, py::array_t<float>& policy, py::array_t<float>& value, py::array_t<float>& reward, py::array_t<float>& loss_scale, py::array_t<int>& sampled_index, py::array_t<int32_t>& ms_cand_tgt, py::array_t<int32_t>& ms_cand_pct, py::array_t<uint64_t>& ms_cand_pmask, py::array_t<uint64_t>& ms_cand_fmask, py::array_t<float>& ms_cand_weight, py::array_t<uint64_t>& ms_legal_pmask, py::array_t<uint64_t>& ms_legal_fmask, py::array_t<int32_t>& ms_fleet_tgt, int ms_max_cands, py::array_t<int8_t>& aux_own, py::array_t<float>& aux_prod_share) {
                auto features_buf = features.request();
                auto action_features_buf = action_features.request();
                auto policy_buf = policy.request();
                auto value_buf = value.request();
                auto reward_buf = reward.request();
                auto loss_scale_buf = loss_scale.request();
                auto sampled_index_buf = sampled_index.request();
                auto ms_tgt_buf = ms_cand_tgt.request();
                auto ms_pct_buf = ms_cand_pct.request();
                auto ms_pm_buf = ms_cand_pmask.request();
                auto ms_fm_buf = ms_cand_fmask.request();
                auto ms_w_buf = ms_cand_weight.request();
                auto ms_lp_buf = ms_legal_pmask.request();
                auto ms_lf_buf = ms_legal_fmask.request();
                auto ms_ft_buf = ms_fleet_tgt.request();
                auto aux_own_buf = aux_own.request();
                auto aux_prod_buf = aux_prod_share.request();
                auto data_ptr = data_loader.getSharedData()->getDataPtr();
                data_ptr->features_ = static_cast<float*>(features_buf.ptr);
                data_ptr->action_features_ = static_cast<float*>(action_features_buf.ptr);
                data_ptr->policy_ = static_cast<float*>(policy_buf.ptr);
                data_ptr->value_ = static_cast<float*>(value_buf.ptr);
                data_ptr->reward_ = static_cast<float*>(reward_buf.ptr);
                data_ptr->loss_scale_ = static_cast<float*>(loss_scale_buf.ptr);
                data_ptr->sampled_index_ = static_cast<int*>(sampled_index_buf.ptr);
                data_ptr->pct_pair_idx_ = nullptr;
                data_ptr->pct_pair_weight_ = nullptr;
                data_ptr->pct_target_ = nullptr;
                data_ptr->pct_max_pairs_ = 0;
                data_ptr->aux_own_ = static_cast<int8_t*>(aux_own_buf.ptr);
                data_ptr->aux_prod_share_ = static_cast<float*>(aux_prod_buf.ptr);
                data_ptr->ms_cand_tgt_ = static_cast<int32_t*>(ms_tgt_buf.ptr);
                data_ptr->ms_cand_pct_ = static_cast<int32_t*>(ms_pct_buf.ptr);
                data_ptr->ms_cand_pmask_ = static_cast<uint64_t*>(ms_pm_buf.ptr);
                data_ptr->ms_cand_fmask_ = static_cast<uint64_t*>(ms_fm_buf.ptr);
                data_ptr->ms_cand_weight_ = static_cast<float*>(ms_w_buf.ptr);
                data_ptr->ms_legal_pmask_ = static_cast<uint64_t*>(ms_lp_buf.ptr);
                data_ptr->ms_legal_fmask_ = static_cast<uint64_t*>(ms_lf_buf.ptr);
                data_ptr->ms_fleet_tgt_ = static_cast<int32_t*>(ms_ft_buf.ptr);
                data_ptr->ms_max_cands_ = ms_max_cands;
                py::gil_scoped_release release;
                data_loader.sampleData();
            });
}

} // namespace
