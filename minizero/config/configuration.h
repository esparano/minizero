#pragma once

#include "configure_loader.h"
#include <string>

namespace minizero::config {

// program parameters
extern int program_seed;
extern bool program_auto_seed;
extern bool program_quiet;
extern bool program_use_color_message;

// actor parameters
extern int actor_num_simulation;
extern float actor_mcts_puct_base;
extern float actor_mcts_puct_init;
extern float actor_mcts_reward_discount;
extern int actor_mcts_think_batch_size;
extern float actor_mcts_think_time_limit;
extern bool actor_mcts_value_rescale;
extern char actor_mcts_value_flipping_player;
extern bool actor_select_action_by_count;
extern bool actor_select_action_by_softmax_count;
extern float actor_select_action_softmax_temperature;
extern bool actor_select_action_softmax_temperature_decay;
extern bool actor_use_random_rotation_features;
extern bool actor_use_dirichlet_noise;
extern float actor_dirichlet_noise_alpha;
extern float actor_dirichlet_noise_epsilon;
extern bool actor_use_gumbel;
extern bool actor_use_gumbel_noise;
extern int actor_gumbel_sample_size;
extern float actor_gumbel_sigma_visit_c;
extern float actor_gumbel_sigma_scale_c;
extern bool actor_use_sampled_actions;
extern int actor_sampled_action_size;
extern int actor_sampled_root_action_size;
extern bool actor_sampled_with_replacement;
extern float actor_sampled_root_temperature;
extern float actor_multiselect_mask_temp;
extern float actor_multiselect_pct_temp;
extern bool actor_multiselect_greedy_first_draw;
extern bool actor_multiselect_flip_on_collision;
extern float actor_multiselect_mask_prior_weight;
extern float actor_multiselect_pct_prior_weight;
extern bool actor_use_playout_cap_randomization;
extern float actor_pcr_full_search_prob;
extern int actor_pcr_fast_simulations;
extern int actor_pcr_full_simulations;
extern int actor_pcr_full_sampled_action_size;
extern int actor_pcr_full_gumbel_sample_size;
extern bool actor_pcr_fast_root_noise;
extern float actor_resign_threshold;

// zero parameters
extern int zero_num_threads;
extern int zero_num_parallel_games;
extern int zero_server_port;
extern std::string zero_training_directory;
extern int zero_num_games_per_iteration;
extern int zero_start_iteration;
extern int zero_end_iteration;
extern int zero_current_iteration;
extern int zero_replay_buffer;
extern float zero_disable_resign_ratio;
extern int zero_actor_intermediate_sequence_length;
extern std::string zero_actor_ignored_command;
extern bool zero_server_accept_different_model_games;
extern bool zero_server_overlap_sp_op;
extern int zero_display_latest_games;

// learner parameters
extern bool learner_use_per;
extern float learner_per_alpha;
extern float learner_per_init_beta;
extern bool learner_per_beta_anneal;
extern int learner_training_step;
extern int learner_training_display_step;
extern int learner_batch_size;
extern int learner_muzero_unrolling_step;
extern int learner_n_step_return;
extern std::string learner_optimizer;
extern float learner_learning_rate;
extern float learner_momentum;
extern float learner_weight_decay;
extern float learner_value_loss_scale;
extern float learner_aux_ownership_loss_scale;
extern float learner_aux_prod_share_loss_scale;
extern float learner_multiselect_sel_loss_scale;
extern float learner_multiselect_pct_loss_scale;
extern float learner_grad_clip_value;
extern int learner_num_thread;
extern std::string learner_torch_compile;

// network parameters
extern std::string nn_file_name;
extern int nn_num_blocks;
extern int nn_num_hidden_channels;
extern int nn_num_value_hidden_channels;
extern std::string nn_type_name;
extern std::string nn_norm_type;
extern std::string nn_block_type;
extern std::string nn_policy_head_type;
extern int nn_policy_head_embed_dim;
extern int nn_pct_head_hidden_dim;
extern int nn_multiselect_hidden_dim;
extern std::string nn_entity_slice_mode;
extern bool nn_use_bf16;

// environment parameters
extern int env_board_size;

// environment parameters for specific game
extern std::string env_atari_rom_dir;
extern std::string env_atari_name;
extern bool env_conhex_use_swap_rule;
extern int env_galcon_num_planets;
extern float env_galcon_grid_square_size;
extern float env_galcon_grid_max_x;
extern float env_galcon_grid_max_y;
extern int env_galcon_max_episode_steps;
extern float env_galcon_tick_seconds;
extern float env_galcon_fleet_speed;
extern float env_galcon_send_ratio;
extern int env_galcon_num_send_pcts;
extern float env_galcon_min_send_ships;
extern float env_galcon_home_distance_fraction;
extern float env_galcon_neutral_min_cost;
extern float env_galcon_neutral_max_cost;
extern float env_galcon_neutral_min_production;
extern float env_galcon_neutral_max_production;
extern int env_galcon_fleet_top_k;
extern int env_galcon_physics_substeps;
extern bool env_galcon_enable_fleet_redirection;
extern bool env_galcon_enable_multiselect;
extern bool env_galcon_multiselect_allow_joint;
extern bool env_galcon_simultaneous_moves;
extern int env_galcon_map_seed;
extern int env_galcon_landing_buckets;
extern std::string env_galcon_obs_mode;
extern int env_galcon_max_planets;
extern int env_galcon_max_fleets_per_side;
extern int env_galcon_min_planets;
extern int env_galcon_max_planets_gen;
extern float env_galcon_min_density;
extern float env_galcon_max_density;
extern float env_galcon_min_aspect_ratio;
extern float env_galcon_max_aspect_ratio;
extern bool env_galcon_dynamic_horizon;
extern bool env_galcon_dynamic_gamma;
extern int env_galcon_feature_version;
extern float env_go_komi;
extern std::string env_go_ko_rule;
extern std::string env_go_scoring_rule;
extern std::string env_gomoku_rule;
extern bool env_gomoku_exactly_five_stones;
extern bool env_havannah_use_swap_rule;
extern bool env_hex_use_swap_rule;
extern bool env_killallgo_use_seki;
extern int env_rubiks_scramble_rotate;
extern int env_surakarta_no_capture_plies;
extern int env_tetris_block_puzzle_num_holding_block;
extern int env_tetris_block_puzzle_num_preview_holding_block;

void setConfiguration(ConfigureLoader& cl);

} // namespace minizero::config
