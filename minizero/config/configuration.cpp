#include "configuration.h"
#include <algorithm>
#include <cmath>
#include <string>

namespace minizero::config {

// program parameters
int program_seed = 0;
bool program_auto_seed = false;
bool program_quiet = false;
bool program_use_color_message = true;

// actor parameters
int actor_num_simulation = 50;
float actor_mcts_puct_base = 19652;
float actor_mcts_puct_init = 1.25;
float actor_mcts_reward_discount = 1.0f;
int actor_mcts_think_batch_size = 1;
float actor_mcts_think_time_limit = 0;
bool actor_mcts_ignore_timeout = true;
bool actor_use_simstate_cache = true;
bool actor_mcts_value_rescale = false;
char actor_mcts_value_flipping_player = 'W';
bool actor_select_action_by_count = false;
bool actor_select_action_by_softmax_count = true;
float actor_select_action_softmax_temperature = 1.0f;
bool actor_select_action_softmax_temperature_decay = false;
bool actor_use_random_rotation_features = true;
bool actor_use_dirichlet_noise = true;
float actor_dirichlet_noise_alpha = 0.03f;
float actor_dirichlet_noise_epsilon = 0.25f;
bool actor_use_gumbel = false;
bool actor_use_gumbel_noise = false;
int actor_gumbel_sample_size = 16;
float actor_gumbel_sigma_visit_c = 50;
float actor_gumbel_sigma_scale_c = 1;
bool actor_gumbel_use_non_root_selection = false;
float actor_gumbel_non_root_sigma_scale_c = 1.0f;
bool actor_gumbel_root_use_eq14 = false;
bool actor_use_sampled_actions = false;
int actor_sampled_action_size = 8;
int actor_sampled_root_action_size = 0;
bool actor_sampled_root_apply_without_noise = false;
bool actor_sampled_with_replacement = true;
float actor_sampled_root_temperature = 1.0f;
float actor_multiselect_mask_temp = 1.0f;
float actor_multiselect_pct_temp = 0.0f;
bool actor_multiselect_greedy_first_draw = true;
bool actor_multiselect_greedy_first_pct = true;
bool actor_multiselect_flip_on_collision = false;
float actor_multiselect_mask_prior_weight = 0.35f;
float actor_multiselect_pct_prior_weight = 0.35f;
int actor_multiselect_prop_draw_mode = 0;
bool actor_use_playout_cap_randomization = false;
float actor_pcr_full_search_prob = 0.25f;
int actor_pcr_fast_simulations = 24;
int actor_pcr_full_simulations = 128;
int actor_pcr_full_sampled_action_size = 0;
int actor_pcr_full_gumbel_sample_size = 0;
int actor_pcr_fast_sampled_action_size = 0;
int actor_pcr_fast_gumbel_sample_size = 0;
bool actor_pcr_fast_root_noise = false;
float actor_resign_threshold = -0.9f;

// zero parameters
int zero_num_threads = 4;
int zero_num_parallel_games = 32;
int zero_server_port = 9999;
std::string zero_training_directory = "";
int zero_num_games_per_iteration = 2000;
int zero_start_iteration = 0;
int zero_end_iteration = 100;
int zero_current_iteration = 0;
int zero_replay_buffer = 40;
int zero_replay_buffer_max = 600;
float zero_replay_buffer_growth_rate = 0.20f;
float zero_replay_buffer_offset = 20.0f;

int getEffectiveReplayBuffer(int iteration)
{
    const int base_rb = std::max(1, zero_replay_buffer);
    if (zero_replay_buffer_max <= base_rb) { return base_rb; }
    const int raw = static_cast<int>(std::lround(zero_replay_buffer_offset + zero_replay_buffer_growth_rate * static_cast<float>(iteration)));
    return std::max(base_rb, std::min(zero_replay_buffer_max, raw));
}
float zero_disable_resign_ratio = 0.1;
int zero_actor_intermediate_sequence_length = 0;
std::string zero_actor_ignored_command = "reset_actors";
bool zero_server_accept_different_model_games = true;
bool zero_server_overlap_sp_op = true;
int zero_display_latest_games = 0;

// learner parameters
bool learner_use_per = false;
bool learner_paired_simultaneous_ticks = true;
float learner_per_alpha = 1.0f;
float learner_per_init_beta = 1.0f;
bool learner_per_beta_anneal = true;
int learner_training_step = 100;
int learner_training_display_step = 100;
int learner_batch_size = 256;
int learner_muzero_unrolling_step = 5;
int learner_n_step_return = 0;
std::string learner_optimizer = "AdamW";
float learner_learning_rate = 0.0003f;
std::string learner_lr_schedule = "";
float learner_momentum = 0.9;
float learner_weight_decay = 0.01f;
float learner_value_loss_scale = 1.0f;
float learner_aux_ownership_loss_scale = 0.2f;
float learner_aux_prod_share_loss_scale = 0.05f;
float learner_multiselect_sel_loss_scale = 1.0f;
float learner_multiselect_pct_loss_scale = 0.5f;
float learner_grad_clip_value = 0.0f;
int learner_num_thread = 8;
std::string learner_torch_compile = "";
float learner_ema_decay = 0.0f;
bool learner_ema_use_warmup = true;
bool learner_ema_export_as_pt = false;

// network parameters
std::string nn_file_name = "";
int nn_num_blocks = 1;
int nn_num_hidden_channels = 256;
int nn_num_value_hidden_channels = 256;
std::string nn_type_name = "alphazero";
std::string nn_norm_type = "BN";
std::string nn_block_type = "resnet";
std::string nn_policy_head_type = "flat";
int nn_policy_head_embed_dim = 32;
int nn_pct_head_hidden_dim = 64;
int nn_multiselect_hidden_dim = 80;
int nn_multiselect_mix_components = 1;
std::string nn_entity_slice_mode = "legacy";
bool nn_use_bf16 = false;
bool nn_use_wdl_value_head = false;
int nn_num_value_bins = 1;
float nn_value_hl_gauss_sigma_ratio = 0.75f;
float nn_margin_utility_weight = 0.0f;

// environment parameters
int env_board_size = 0;
std::string env_atari_rom_dir = "/opt/atari57/";
std::string env_atari_name = "ms_pacman";
bool env_conhex_use_swap_rule = true;
int env_galcon_num_planets = 6;
float env_galcon_grid_square_size = 25.0f;
float env_galcon_grid_max_x = 100.0f;
float env_galcon_grid_max_y = 100.0f;
int env_galcon_max_episode_steps = 100;
float env_galcon_tick_seconds = 0.25f;
float env_galcon_fleet_speed = 40.0f;
float env_galcon_send_ratio = 0.5f;
int env_galcon_num_send_pcts = 1;
float env_galcon_min_send_ships = 1.0f;
float env_galcon_home_distance_fraction = 0.8f;
float env_galcon_neutral_min_cost = 0.0f;
float env_galcon_neutral_max_cost = 10.0f;
float env_galcon_neutral_min_production = 15.0f;
float env_galcon_neutral_max_production = 100.0f;
int env_galcon_fleet_top_k = 3;
int env_galcon_physics_substeps = 5;
bool env_galcon_enable_fleet_redirection = false;
bool env_galcon_enable_multiselect = false;
bool env_galcon_multiselect_allow_joint = true;
bool env_galcon_simultaneous_moves = true;
int env_galcon_map_seed = -1;
int env_galcon_landing_buckets = 7;
std::string env_galcon_obs_mode = "grid";
int env_galcon_max_planets = 64;
int env_galcon_max_fleets_per_side = 50;
int env_galcon_min_planets = 0;
int env_galcon_max_planets_gen = 0;
float env_galcon_min_density = 0.0f;
float env_galcon_max_density = 0.0f;
float env_galcon_min_aspect_ratio = 0.0f;
float env_galcon_max_aspect_ratio = 0.0f;
bool env_galcon_dynamic_horizon = false;
bool env_galcon_dynamic_gamma = false;
int env_galcon_feature_version = 1;
float env_galcon_timeout_margin_base = -1.0f;
float env_galcon_timeout_reward = 1.0f;
bool env_galcon_timeout_is_draw = false;
std::string env_galcon_rules_profile = "g2";
std::string env_galcon_game_mode = "classic";
std::string env_galcon_map_generator = "auto";
float env_galcon_mode_clock = 0.0f;
bool env_galcon_use_mode_timer = false;
bool env_galcon_mcts_fast_spawn = false;
float env_go_komi = 7.5;
std::string env_go_ko_rule = "positional";
std::string env_go_scoring_rule = "tromp_taylor";
std::string env_gomoku_rule = "standard";
bool env_gomoku_exactly_five_stones = true;
bool env_havannah_use_swap_rule = true;
bool env_hex_use_swap_rule = true;
bool env_killallgo_use_seki = false;
int env_rubiks_scramble_rotate = 5;
int env_surakarta_no_capture_plies = 50;
int env_tetris_block_puzzle_num_holding_block = 3;
int env_tetris_block_puzzle_num_preview_holding_block = 0;

void setConfiguration(ConfigureLoader& cl)
{
    // program parameters
    cl.addParameter("program_seed", program_seed, "assign a program seed", "Program");
    cl.addParameter("program_auto_seed", program_auto_seed, "true for assigning a random seed automatically", "Program");
    cl.addParameter("program_quiet", program_quiet, "true for silencing the error message", "Program");
    cl.addParameter("program_use_color_message", program_use_color_message, "true for enabling color message output", "Program");

    // actor parameters
    cl.addParameter("actor_num_simulation", actor_num_simulation, "simulation number of MCTS", "Actor");
    cl.addParameter("actor_mcts_puct_base", actor_mcts_puct_base, "hyperparameter for puct_bias in the PUCT formula of MCTS, determining the level of exploration", "Actor"); // ref: AZ, Sec. Methods
    cl.addParameter("actor_mcts_puct_init", actor_mcts_puct_init, "hyperparameter for puct_bias in the PUCT formula of MCTS", "Actor");                                       // ref: AZ, Sec. Methods
    cl.addParameter("actor_mcts_reward_discount", actor_mcts_reward_discount, "discount factor for calculating Q values", "Actor");                                           // ref: MZ, Sec. Methods
    cl.addParameter("actor_mcts_value_rescale", actor_mcts_value_rescale, "true for games whose rewards are not bounded in [-1, 1], e.g., Atari games", "Actor");             // ref: MZ
    cl.addParameter("actor_mcts_think_batch_size", actor_mcts_think_batch_size, "the MCTS selection batch size; only works when running console", "Actor");
    cl.addParameter("actor_mcts_think_time_limit", actor_mcts_think_time_limit, "the MCTS time limit in seconds, 0 represents disabling time limit (only uses actor_num_simulation); only works when running console", "Actor");
    cl.addParameter("actor_mcts_ignore_timeout", actor_mcts_ignore_timeout, "true to ignore episode max-step timeout inside MCTS search rollouts so MCTS only terminates on true elimination (outer game still truncates at max steps)", "Actor");
    cl.addParameter("actor_use_simstate_cache", actor_use_simstate_cache, "true to cache compact active-slice SimState snapshots on MCTS full-ply internal nodes (overridable via MINIZERO_DISABLE_SIMSTATE_CACHE=1)", "Actor");
    cl.addParameter("actor_select_action_by_count", actor_select_action_by_count, "true for selecting the action by the maximum MCTS count; should not be true together with actor_select_action_by_softmax_count", "Actor");
    cl.addParameter("actor_select_action_by_softmax_count", actor_select_action_by_softmax_count, "true for selecting the action by the propotion of MCTS count; should not be true together with actor_select_action_by_count", "Actor");
    cl.addParameter("actor_select_action_softmax_temperature", actor_select_action_softmax_temperature, "the softmax temperature when using actor_select_action_by_softmax_count", "Actor");
    cl.addParameter("actor_select_action_softmax_temperature_decay", actor_select_action_softmax_temperature_decay, "true for decaying the temperature based on training iteration; set 1, 0.5, and 0.25 for 0%-50%, 50%-75%, and 75%-100% of total iterations, respectively", "Actor"); // ref: MZ
    cl.addParameter("actor_use_random_rotation_features", actor_use_random_rotation_features, "true for randomly rotating input features; only supports in alphazero", "Actor");
    cl.addParameter("actor_use_dirichlet_noise", actor_use_dirichlet_noise, "true for adding dirchlet noise to the policy", "Actor");                                          // ref: AZ, Sec. Methods
    cl.addParameter("actor_dirichlet_noise_alpha", actor_dirichlet_noise_alpha, "hyperparameter for dirchlet noise, usually (1 / sqrt(number of actions))", "Actor");          // ref: AZ, Sec. Methods
    cl.addParameter("actor_dirichlet_noise_epsilon", actor_dirichlet_noise_epsilon, "hyperparameter for dirchlet noise", "Actor");                                             // ref: AZ, Sec. Methods
    cl.addParameter("actor_use_gumbel", actor_use_gumbel, "true for enabling Gumbel Zero", "Actor");                                                                           // ref: GZ, Sec. 3
    cl.addParameter("actor_use_gumbel_noise", actor_use_gumbel_noise, "true for adding Gumbel noise to the policy", "Actor");                                                  // ref: GZ, Sec. 3
    cl.addParameter("actor_gumbel_sample_size", actor_gumbel_sample_size, "hyperparameter for Gumbel Zero; the number of sampled actions", "Actor");                           // ref: GZ, Sec. 3
    cl.addParameter("actor_gumbel_sigma_visit_c", actor_gumbel_sigma_visit_c, "hyperparameter for the monotonically increasing transformation sigma in Gumbel Zero", "Actor"); // ref: GZ, Sec. 3.4
    cl.addParameter("actor_gumbel_sigma_scale_c", actor_gumbel_sigma_scale_c, "hyperparameter for the monotonically increasing transformation sigma in Gumbel Zero", "Actor"); // ref: GZ, Sec. 3.4
    cl.addParameter("actor_gumbel_use_non_root_selection", actor_gumbel_use_non_root_selection, "true to use Gumbel MuZero Eq. 14 completed-Q deterministic selection at non-root interior nodes instead of PUCT", "Actor");
    cl.addParameter("actor_gumbel_non_root_sigma_scale_c", actor_gumbel_non_root_sigma_scale_c, "sigma scale c for non-root Gumbel Eq. 14 selection (<=0 inherits actor_gumbel_sigma_scale_c)", "Actor");
    cl.addParameter("actor_gumbel_root_use_eq14", actor_gumbel_root_use_eq14, "true to use anytime Gumbel Eq. 14 completed-Q selection at root instead of fixed-budget Sequential Halving (ideal for noise-free eval <=50 sims & Ponder)", "Actor");
    cl.addParameter("actor_use_sampled_actions", actor_use_sampled_actions, "true for enabling Sampled MCTS (Sampled AlphaZero / Sampled MuZero: expand at most K sampled actions per node)", "Actor");
    cl.addParameter("actor_sampled_action_size", actor_sampled_action_size, "number of action draws K per expanded node when actor_use_sampled_actions is true", "Actor");
    cl.addParameter("actor_sampled_root_action_size", actor_sampled_root_action_size, "optional root action draw count K_root when root exploration noise is enabled (0 = use actor_sampled_action_size)", "Actor");
    cl.addParameter("actor_sampled_root_apply_without_noise", actor_sampled_root_apply_without_noise, "true to also apply actor_sampled_root_action_size at noise-free eval roots (decouples K_root from K_interior during eval; PCR fast plies with explicit K override still use K_fast)", "Actor");
    cl.addParameter("actor_sampled_with_replacement", actor_sampled_with_replacement, "true for Hubert et al. i.i.d. draws with replacement and empirical/IS prior; false for without-replacement Gumbel-Top-K", "Actor");
    cl.addParameter("actor_sampled_root_temperature", actor_sampled_root_temperature, "root proposal temperature for sampled actions when exploration noise is enabled (uses exact IS correction)", "Actor");
    cl.addParameter("actor_multiselect_mask_temp", actor_multiselect_mask_temp, "Bernoulli mask exploration temperature on stochastic target samples in multiselect mode", "Actor");
    cl.addParameter("actor_multiselect_pct_temp", actor_multiselect_pct_temp, "send-percentage exploration temperature on stochastic root samples in multiselect mode (0 = inherit actor_sampled_root_temperature)", "Actor");
    cl.addParameter("actor_multiselect_greedy_first_draw", actor_multiselect_greedy_first_draw, "true to use deterministic argmax mask and pct on first draw of each target (legacy); false to sample mask and pct stochastically on all training root draws", "Actor");
    cl.addParameter("actor_multiselect_greedy_first_pct", actor_multiselect_greedy_first_pct, "when actor_multiselect_greedy_first_draw is true, false disables deterministic argmax pct on draw 0 of each target at exploration roots so pct is always sampled stochastically", "Actor");
    cl.addParameter("actor_multiselect_flip_on_collision", actor_multiselect_flip_on_collision, "true to toggle one borderline legal entity when a repeat root draw collides with an already-sampled mask for the same target", "Actor");
    cl.addParameter("actor_multiselect_mask_prior_weight", actor_multiselect_mask_prior_weight, "weight on length-normalized Bernoulli mask log-prob in Gumbel multiselect prior", "Actor");
    cl.addParameter("actor_multiselect_pct_prior_weight", actor_multiselect_pct_prior_weight, "weight on send-percentage log-prob in Gumbel multiselect prior", "Actor");
    cl.addParameter("actor_multiselect_prop_draw_mode", actor_multiselect_prop_draw_mode, "deterministic proportional target apportionment for noise-free multiselect draws (0=random i.i.d., 1=D'Hondt all nodes, 2=Webster all nodes, 3=D'Hondt root-only, 4=Webster root-only)", "Actor");
    cl.addParameter("actor_use_playout_cap_randomization", actor_use_playout_cap_randomization, "true for KataGo playout cap randomization (alternates deep full-search plies with fast value-only plies when exploration noise is enabled)", "Actor");
    cl.addParameter("actor_pcr_full_search_prob", actor_pcr_full_search_prob, "probability of running a full-search ply (which trains policy + pct + value + aux) under playout cap randomization", "Actor");
    cl.addParameter("actor_pcr_fast_simulations", actor_pcr_fast_simulations, "MCTS simulation count on fast (value/aux-only, policy-masked) plies under playout cap randomization", "Actor");
    cl.addParameter("actor_pcr_full_simulations", actor_pcr_full_simulations, "MCTS simulation count on full-search plies under playout cap randomization (0 uses actor_num_simulation)", "Actor");
    cl.addParameter("actor_pcr_full_sampled_action_size", actor_pcr_full_sampled_action_size, "optional override for sampled action count K on full-search plies (0 uses actor_sampled_action_size)", "Actor");
    cl.addParameter("actor_pcr_full_gumbel_sample_size", actor_pcr_full_gumbel_sample_size, "optional override for Gumbel sample size m on full-search plies (0 uses actor_gumbel_sample_size)", "Actor");
    cl.addParameter("actor_pcr_fast_sampled_action_size", actor_pcr_fast_sampled_action_size, "optional override for sampled action count K on fast plies (0 uses actor_sampled_action_size)", "Actor");
    cl.addParameter("actor_pcr_fast_gumbel_sample_size", actor_pcr_fast_gumbel_sample_size, "optional override for Gumbel sample size m on fast plies (0 uses actor_gumbel_sample_size)", "Actor");
    cl.addParameter("actor_pcr_fast_root_noise", actor_pcr_fast_root_noise, "true to keep root exploration noise and root proposal temp on fast plies (false = KataGo default, cleaner value rollouts)", "Actor");
    cl.addParameter("actor_resign_threshold", actor_resign_threshold, "the threshold determining when to resign in the actor", "Actor");                                       // ref: AG, Sec. Methods

    // zero parameters
    cl.addParameter("zero_num_threads", zero_num_threads, "the number of threads that the zero server uses for zero training", "Zero");
    cl.addParameter("zero_num_parallel_games", zero_num_parallel_games, "the number of games to be run in parallel for zero training", "Zero");
    cl.addParameter("zero_server_port", zero_server_port, "the port number to host the server; workers should connect to this port number", "Zero");
    cl.addParameter("zero_training_directory", zero_training_directory, "the output directory name for storing training results", "Zero");
    cl.addParameter("zero_num_games_per_iteration", zero_num_games_per_iteration, "the nunmber of games to play in each iteration", "Zero");
    cl.addParameter("zero_start_iteration", zero_start_iteration, "the first iteration of training; usually 1 unless continuing with previous training", "Zero");
    cl.addParameter("zero_end_iteration", zero_end_iteration, "the last iteration of training", "Zero");
    cl.addParameter("zero_current_iteration", zero_current_iteration, "the current iteration of training; set by the zero server, not intended to be edited manually", "Zero");
    cl.addParameter("zero_replay_buffer", zero_replay_buffer, "hyperparameter for replay buffer; replay buffer stores (zero_replay_buffer x zero_num_games_per_iteration) games/sequences (acts as W_min when zero_replay_buffer_max > zero_replay_buffer)", "Zero");
    cl.addParameter("zero_replay_buffer_max", zero_replay_buffer_max, "max expanding replay buffer window in iterations (<= zero_replay_buffer disables expanding window)", "Zero");
    cl.addParameter("zero_replay_buffer_growth_rate", zero_replay_buffer_growth_rate, "linear growth slope per iteration for expanding replay window: clamp(round(offset + growth_rate * iter), zero_replay_buffer, zero_replay_buffer_max)", "Zero");
    cl.addParameter("zero_replay_buffer_offset", zero_replay_buffer_offset, "intercept offset for expanding replay window formula", "Zero");
    cl.addParameter("zero_disable_resign_ratio", zero_disable_resign_ratio, "the probability to keep playing when the winrate is below actor_resign_threshold", "Zero");                                                       // ref: AZ, Sec. Methods
    cl.addParameter("zero_actor_intermediate_sequence_length", zero_actor_intermediate_sequence_length, "the max sequence length when running self-play; usually 0 (unlimited) for board games, 200 for atari games", "Zero"); // ref: MZ
    cl.addParameter("zero_actor_ignored_command", zero_actor_ignored_command, "the commands to ignore by the actor; format: command1 command2 ...", "Zero");
    cl.addParameter("zero_server_accept_different_model_games", zero_server_accept_different_model_games, "true for accepting self-play games generated by out-of-date model", "Zero");
    cl.addParameter("zero_server_overlap_sp_op", zero_server_overlap_sp_op, "true for overlapping self-play and optimization (capped at 1-iteration lag)", "Zero");
    cl.addParameter("zero_display_latest_games", zero_display_latest_games, "the number of latest games to display statistics in log; 0 to disable", "Zero");

    // learner parameters
    cl.addParameter("learner_use_per", learner_use_per, "true for enabling Prioritized Experience Replay", "Learner");                                                              // ref: PER
    cl.addParameter("learner_paired_simultaneous_ticks", learner_paired_simultaneous_ticks, "true for sampling paired (P1, P2) plies of the same simultaneous tick into adjacent batch slots", "Learner");
    cl.addParameter("learner_per_alpha", learner_per_alpha, "hyperparameter for PER that controlls the probability of sampling transition", "Learner");                             // ref: PER, Sec. 3.3
    cl.addParameter("learner_per_init_beta", learner_per_init_beta, "hyperparameter for PER that sets the initial beta value of linearly annealing", "Learner");                    // ref: PER, Sec. 3.4
    cl.addParameter("learner_per_beta_anneal", learner_per_beta_anneal, "hyperparameter for PER that enables linearly anneal beta based on current training iteration", "Learner"); // ref: PER, Sec. 3.4
    cl.addParameter("learner_training_step", learner_training_step, "the number of training steps for updating the model in each iteration", "Learner");
    cl.addParameter("learner_training_display_step", learner_training_display_step, "the training step interval to display training information", "Learner");
    cl.addParameter("learner_batch_size", learner_batch_size, "the batch size for training", "Learner");
    cl.addParameter("learner_muzero_unrolling_step", learner_muzero_unrolling_step, "the number of steps to unroll for muzero training", "Learner");                                // ref: MZ
    cl.addParameter("learner_n_step_return", learner_n_step_return, "the number of steps to calculate the n-step value; usually 0 for board games, 10 for atari games", "Learner"); // ref: MZ
    cl.addParameter("learner_optimizer", learner_optimizer, "the type of optimizer, support SGD, Adam, AdamW", "Learner");
    cl.addParameter("learner_learning_rate", learner_learning_rate, "hyperparameter for learning rate; usually 0.02 for sgd, 0.001 for adam and adamw", "Learner");
    cl.addParameter("learner_lr_schedule", learner_lr_schedule, "optional piecewise-constant LR schedule (e.g. 'iter/1600@1e-4,2000@3e-5' or 'step/160000@1e-4,200000@3e-5'; empty = constant learner_learning_rate)", "Learner");
    cl.addParameter("learner_momentum", learner_momentum, "hyperparameter for momentum; only for sgd", "Learner");
    cl.addParameter("learner_weight_decay", learner_weight_decay, "hyperparameter for weight decay; usually 0.0001 for sgd, 0 for adam, 0.01 for adamw", "Learner");
    cl.addParameter("learner_value_loss_scale", learner_value_loss_scale, "hyperparameter for scaling of the value loss", "Learner");
    cl.addParameter("learner_aux_ownership_loss_scale", learner_aux_ownership_loss_scale, "loss weight for training-only 3s/7s/12s per-planet ownership auxiliary head (0 disables)", "Learner");
    cl.addParameter("learner_aux_prod_share_loss_scale", learner_aux_prod_share_loss_scale, "loss weight for training-only 3s/7s/12s future production share auxiliary head (0 disables)", "Learner");
    cl.addParameter("learner_multiselect_sel_loss_scale", learner_multiselect_sel_loss_scale, "loss weight for multiselect per-entity Bernoulli mask BCE loss", "Learner");
    cl.addParameter("learner_multiselect_pct_loss_scale", learner_multiselect_pct_loss_scale, "loss weight for multiselect send-percentage cross-entropy loss", "Learner");
    cl.addParameter("learner_grad_clip_value", learner_grad_clip_value, "global gradient norm clip threshold (0 disables clipping)", "Learner");
    cl.addParameter("learner_num_thread", learner_num_thread, "the number of threads for training", "Learner");
    cl.addParameter("learner_torch_compile", learner_torch_compile, "optional torch.compile mode for OP on CUDA: empty, default, or reduce-overhead", "Learner");
    cl.addParameter("learner_ema_decay", learner_ema_decay, "exponential moving average (EMA) weight decay (<=0 disables; e.g. 0.999 for ~1k-step moving average, clamped < 1.0)", "Learner");
    cl.addParameter("learner_ema_use_warmup", learner_ema_use_warmup, "true to warm up EMA decay via min(decay, (1 + n) / (10 + n)) where n is EMA update count", "Learner");
    cl.addParameter("learner_ema_export_as_pt", learner_ema_export_as_pt, "false saves live to weight_iter_N.pt and EMA to weight_iter_N_ema.pt; true saves EMA to weight_iter_N.pt and live to weight_iter_N_live.pt", "Learner");

    // network parameters
    cl.addParameter("nn_file_name", nn_file_name, "the file name of model weights", "Network");
    cl.addParameter("nn_num_blocks", nn_num_blocks, "hyperparameter for the model; the number of the residual blocks", "Network");                                                  // ref: AGZ
    cl.addParameter("nn_num_hidden_channels", nn_num_hidden_channels, "hyperparameter for the model; the size of the hidden channels in residual blocks", "Network");               // ref: AGZ
    cl.addParameter("nn_num_value_hidden_channels", nn_num_value_hidden_channels, "hyperparameter for the model; the size of the hidden channels in the value network", "Network"); // ref: AGZ
    cl.addParameter("nn_type_name", nn_type_name, "the type of training algorithm and network: alphazero/muzero", "Network");
    cl.addParameter("nn_norm_type", nn_norm_type, "spatial normalization type: BN, LN, or GN", "Network");
    cl.addParameter("nn_block_type", nn_block_type, "block architecture: resnet, global_pool, se, entity_transformer, entity_transformer_fast, or entity_transformer_unified", "Network");
    cl.addParameter("nn_policy_head_type", nn_policy_head_type, "policy head architecture: flat or factored_spatial", "Network");
    cl.addParameter("nn_policy_head_embed_dim", nn_policy_head_embed_dim, "embedding dim for factored_spatial policy head", "Network");
    cl.addParameter("nn_pct_head_hidden_dim", nn_pct_head_hidden_dim, "hidden dim for conditional send-percentage policy head", "Network");
    cl.addParameter("nn_multiselect_hidden_dim", nn_multiselect_hidden_dim, "hidden dim for multiselect target/selection/pct policy MLPs", "Network");
    cl.addParameter("nn_multiselect_mix_components", nn_multiselect_mix_components, "number of per-target Bernoulli mixture components for multiselect mask head (1=unimodal, 2=tf_mix2, 4=tf_mix4)", "Network");
    cl.addParameter("nn_entity_slice_mode", nn_entity_slice_mode, "entity transformer slicing mode: legacy (GPU->CPU sync), exact (CPU zero-sync), or bucket (CPU zero-sync bucketed shapes)", "Network");
    cl.addParameter("nn_use_bf16", nn_use_bf16, "enable CUDA BF16 autocast for SP inference and OP forward pass (CPU stays FP32)", "Network");
    cl.addParameter("nn_use_wdl_value_head", nn_use_wdl_value_head, "use 3-class Win/Draw/Loss cross-entropy value head (outputs [loss, draw, win] logits; scalar value = P(W) - P(L))", "Network");
    cl.addParameter("nn_num_value_bins", nn_num_value_bins, "number of categorical value bins on [-1, 1] for HL-Gauss KL value head (1 = disabled/legacy scalar tanh MSE; e.g. 21 = 21-bin HL-Gauss categorical value head)", "Network");
    cl.addParameter("nn_value_hl_gauss_sigma_ratio", nn_value_hl_gauss_sigma_ratio, "HL-Gauss target smoothing sigma / bin_width ratio for categorical value head (default 0.75 per Farebrother et al. 2024)", "Network");
    cl.addParameter("nn_margin_utility_weight", nn_margin_utility_weight, "KataGo-style auxiliary production-margin utility blend weight in [0, 1] added to value output (0.0 = disabled; e.g. 0.05 blends 5% 12s prod-share margin into scalar value)", "Network");

    // environment parameters
    cl.addParameter("env_board_size", env_board_size, "the size of board", "Environment");
#if ATARI
    cl.addParameter("env_atari_rom_dir", env_atari_rom_dir, "the file path of the atari rom", "Environment");
    cl.addParameter("env_atari_name", env_atari_name, "the atari game to play; supported 57 atari games:\n"
                                                      "#\talien amidar assault asterix asteroids atlantis bank_heist battle_zone beam_rider berzerk\n"
                                                      "#\tbowling boxing breakout centipede chopper_command crazy_climber defender demon_attack double_dunk enduro\n"
                                                      "#\tfishing_derby freeway frostbite gopher gravitar hero ice_hockey jamesbond kangaroo krull\n"
                                                      "#\tkung_fu_master montezuma_revenge ms_pacman name_this_game phoenix pitfall pong private_eye qbert riverraid\n"
                                                      "#\troad_runner robotank seaquest skiing solaris space_invaders star_gunner surround tennis time_pilot\n"
                                                      "#\ttutankham up_n_down venture video_pinball wizard_of_wor yars_revenge zaxxon",
                    "Environment");
#elif CONHEX
    cl.addParameter("env_conhex_use_swap_rule", env_conhex_use_swap_rule, "the swap rule in ConHex", "Environment");
#elif GALCON
    cl.addParameter("env_galcon_num_planets", env_galcon_num_planets, "total planets on mirrored Galcon map (must be even >= 2)", "Environment");
    cl.addParameter("env_galcon_grid_square_size", env_galcon_grid_square_size, "world units per grid cell", "Environment");
    cl.addParameter("env_galcon_grid_max_x", env_galcon_grid_max_x, "half-width of Galcon map in world units", "Environment");
    cl.addParameter("env_galcon_grid_max_y", env_galcon_grid_max_y, "half-height of Galcon map in world units", "Environment");
    cl.addParameter("env_galcon_max_episode_steps", env_galcon_max_episode_steps, "maximum ticks per Galcon game", "Environment");
    cl.addParameter("env_galcon_tick_seconds", env_galcon_tick_seconds, "seconds per simulation tick", "Environment");
    cl.addParameter("env_galcon_fleet_speed", env_galcon_fleet_speed, "fleet travel speed in world units/sec", "Environment");
    cl.addParameter("env_galcon_send_ratio", env_galcon_send_ratio, "fraction of planet ships launched per send (used when env_galcon_num_send_pcts=1)", "Environment");
    cl.addParameter("env_galcon_num_send_pcts", env_galcon_num_send_pcts, "number of uniform send percentage increments (1 = fixed env_galcon_send_ratio; 20 = 5%..100% in 5% steps)", "Environment");
    cl.addParameter("env_galcon_min_send_ships", env_galcon_min_send_ships, "minimum ships required to launch a fleet", "Environment");
    cl.addParameter("env_galcon_home_distance_fraction", env_galcon_home_distance_fraction, "home planet distance fraction along map ellipse", "Environment");
    cl.addParameter("env_galcon_neutral_min_cost", env_galcon_neutral_min_cost, "minimum initial ships on neutral planets", "Environment");
    cl.addParameter("env_galcon_neutral_max_cost", env_galcon_neutral_max_cost, "maximum initial ships on neutral planets", "Environment");
    cl.addParameter("env_galcon_neutral_min_production", env_galcon_neutral_min_production, "minimum production on neutral planets", "Environment");
    cl.addParameter("env_galcon_neutral_max_production", env_galcon_neutral_max_production, "maximum production on neutral planets", "Environment");
    cl.addParameter("env_galcon_fleet_top_k", env_galcon_fleet_top_k, "top-k fleets per cell per side encoded individually", "Environment");
    cl.addParameter("env_galcon_physics_substeps", env_galcon_physics_substeps, "20 Hz physics substeps per tick", "Environment");
    cl.addParameter("env_galcon_enable_fleet_redirection", env_galcon_enable_fleet_redirection, "enable mid-flight fleet redirection actions", "Environment");
    cl.addParameter("env_galcon_enable_multiselect", env_galcon_enable_multiselect, "enable target-first multi-select composite actions (select subset of friendly planets and fleets -> 1 target per tick)", "Environment");
    cl.addParameter("env_galcon_multiselect_allow_joint", env_galcon_multiselect_allow_joint, "true = allow selecting both friendly planets and fleets simultaneously in one move; false = planets-only OR fleets-only per move", "Environment");
    cl.addParameter("env_galcon_simultaneous_moves", env_galcon_simultaneous_moves, "enable simultaneous-move 0.25s ticks (both players act on same pre-tick state)", "Environment");
    cl.addParameter("env_galcon_map_seed", env_galcon_map_seed, "fixed map seed (>=0) or -1 for random map per episode", "Environment");
    cl.addParameter("env_galcon_landing_buckets", env_galcon_landing_buckets, "number of landing ETA buckets (10, 7, or 3)", "Environment");
    cl.addParameter("env_galcon_obs_mode", env_galcon_obs_mode, "Galcon observation/action mode: grid or entity", "Environment");
    cl.addParameter("env_galcon_max_planets", env_galcon_max_planets, "maximum planet slots in entity mode (default 64)", "Environment");
    cl.addParameter("env_galcon_max_fleets_per_side", env_galcon_max_fleets_per_side, "maximum tracked fleet slots per side in entity mode (default 50)", "Environment");
    cl.addParameter("env_galcon_min_planets", env_galcon_min_planets, "minimum sampled planet count per episode (0 = fixed env_galcon_num_planets)", "Environment");
    cl.addParameter("env_galcon_max_planets_gen", env_galcon_max_planets_gen, "maximum sampled planet count per episode (0 = fixed env_galcon_num_planets)", "Environment");
    cl.addParameter("env_galcon_min_density", env_galcon_min_density, "minimum area per planet in u^2/planet (0 = fixed grid_max_x/y)", "Environment");
    cl.addParameter("env_galcon_max_density", env_galcon_max_density, "maximum area per planet in u^2/planet (0 = fixed grid_max_x/y)", "Environment");
    cl.addParameter("env_galcon_min_aspect_ratio", env_galcon_min_aspect_ratio, "minimum map aspect ratio W/H (0 = fixed grid_max_x/y)", "Environment");
    cl.addParameter("env_galcon_max_aspect_ratio", env_galcon_max_aspect_ratio, "maximum map aspect ratio W/H (0 = fixed grid_max_x/y)", "Environment");
    cl.addParameter("env_galcon_dynamic_horizon", env_galcon_dynamic_horizon, "compute per-episode max ticks dynamically from farthest planet pair D_max", "Environment");
    cl.addParameter("env_galcon_dynamic_gamma", env_galcon_dynamic_gamma, "compute per-episode horizon-matched discount gamma = 0.60^(1/T_max)", "Environment");
    cl.addParameter("env_galcon_feature_version", env_galcon_feature_version, "entity observation schema: 1=36ch legacy (no step_frac), 2=63ch v2_core (J_fixed nearf + nearby planets), 3=65ch v2_dfull (+2ch 0.25*asinh DiscreteFlow FullAttack), 4=78ch v4 (+E12 PlanetTimeline +I localFA/surplus +K obs edge), 5=88ch v5 (+12-bucket DiscreteFlow 0.5s FullAttack timeline), 6=74ch v6 (v2_core + E12 PlanetTimeline + safe_surplus + K obs edge, no FullAttack)", "Environment");
    cl.addParameter("env_galcon_timeout_margin_base", env_galcon_timeout_margin_base, "prod-share margin timeout reward base in [0, 1] (<0 disables and uses flat +-env_galcon_timeout_reward; e.g. 0.15 yields sign*(0.15 + 0.85*|2*prod_share - 1|), paying +-1.0 on 0-planet floating)", "Environment");
    cl.addParameter("env_galcon_timeout_reward", env_galcon_timeout_reward, "flat timeout winner reward magnitude in [0, 1] when env_galcon_timeout_is_draw=false and env_galcon_timeout_margin_base<0 (default 1.0 = legacy +-1.0; e.g. 0.5 pays +-0.5 on timeout while real conquest and 3.0s elimination still pay +-1.0)", "Environment");
    cl.addParameter("env_galcon_timeout_is_draw", env_galcon_timeout_is_draw, "if true, hitting env_galcon_max_episode_steps ends in a 0.0 draw instead of awarding a production-based timeout win (real conquest and 3.0s single-owner elimination still pay +-1.0)", "Environment");
    cl.addParameter("env_galcon_rules_profile", env_galcon_rules_profile, "Galcon physics/rules profile: g2 (or g2_classic, default) or g3 (or g3_standard)", "Environment");
    cl.addParameter("env_galcon_game_mode", env_galcon_game_mode, "Galcon official game mode(s): classic, elim, ffa, zap, king, teams, empires, divide, comma-separated pool, or all", "Environment");
    cl.addParameter("env_galcon_map_generator", env_galcon_map_generator, "Galcon map generator: auto, legacy, philgen3_asym, philgen3_sym, philgen3_fair_asym, saand, or classic_g3", "Environment");
    cl.addParameter("env_galcon_mode_clock", env_galcon_mode_clock, "mode clock override in seconds (0 = mode official default: 10s Zap, 15s King, 30s Divide)", "Environment");
    cl.addParameter("env_galcon_use_mode_timer", env_galcon_use_mode_timer, "if true, set episode_max_steps from official mode timer (90s Elim, 120s Divide, 180s FFA/Zap/King/Teams/Empires)", "Environment");
    cl.addParameter("env_galcon_mcts_fast_spawn", env_galcon_mcts_fast_spawn, "if true, flip use_g3_fleet_spawn=0 ONLY on internal MCTS lookahead clones (cloneForSearch/copyForSearchFrom) while keeping 100% exact G3 spawn on the outer real environment (default false)", "Environment");
#elif GO
    cl.addParameter("env_go_komi", env_go_komi, "the komi in Go", "Environment");
    cl.addParameter("env_go_ko_rule", env_go_ko_rule, "the ko rules in Go: positional (only consider stones), situational (consider stones and the turn)", "Environment");
    cl.addParameter("env_go_scoring_rule", env_go_scoring_rule, "the scoring rules in Go: tromp_taylor (area scoring), benson (unconditionally alive stones)", "Environment");
#elif GOMOKU
    cl.addParameter("env_gomoku_rule", env_gomoku_rule, "the opening rule in Gomoku: standard (standard Gomoku rule), outer_open (restricted first Black move)", "Environment");
    cl.addParameter("env_gomoku_exactly_five_stones", env_gomoku_exactly_five_stones, "true for standard Gomoku; false for freestyle Gomoku (allow winning with more than five stones, i.e., an overline)", "Environment");
#elif HAVANNAH
    cl.addParameter("env_havannah_use_swap_rule", env_havannah_use_swap_rule, "true for enabling swap rule in Havannah", "Environment");
#elif HEX
    cl.addParameter("env_hex_use_swap_rule", env_hex_use_swap_rule, "the swap rule in Hex", "Environment");
#elif KILLALLGO
    cl.addParameter("env_killallgo_ko_rule", env_go_ko_rule, "the ko rules in Killall-Go: positional (only consider stones), situational (consider stones and the turn)", "Environment");
    cl.addParameter("env_killallgo_use_seki", env_killallgo_use_seki, "true for enabling seki", "Environment");
#elif RUBIKS
    cl.addParameter("env_rubiks_scramble_rotate", env_rubiks_scramble_rotate, "the number random rotations from the initial state of a rubik's cube", "Enviroment");
#elif SURAKARTA
    cl.addParameter("env_surakarta_no_capture_plies", env_surakarta_no_capture_plies, "game is over if playing this plies without capture", "Environment");
#elif TETRISBLOCKPUZZLE
    cl.addParameter("env_tetris_block_puzzle_num_holding_block", env_tetris_block_puzzle_num_holding_block, "number of holding block", "Environment");
    cl.addParameter("env_tetris_block_puzzle_num_preview_holding_block", env_tetris_block_puzzle_num_preview_holding_block, "number of preview holding block", "Environment");
#endif

    // references
    // [AZ] A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play
    // [MZ] Mastering Atari, Go, chess and shogi by planning with a learned model
    // [GZ] Policy improvement by planning with Gumbel
    // [AG] Mastering the game of Go with deep neural networks and tree search
    // [AGZ] Mastering the game of Go without human knowledge
    // [PER] Prioritized Experience Replay
}

} // namespace minizero::config
