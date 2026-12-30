#pragma once

#include <cstdint>

// C ABI declarations for galcon-bot-arena/galcon_bot_arena/sim/sim_core.cpp.
// Linked directly against galcon-bot-arena's sim_core.cpp compiled with
// -ffp-contract=off for bit-exact IEEE-754 float64 parity.

struct SimState;

struct SimStateView {
    int32_t tick;
    int32_t max_ticks;
    int32_t done;
    int32_t winner;
    int32_t n_planets;
    int32_t n_fleets;
    double tick_dt;
    double fleet_speed;
    double prod_divisor;
    const int32_t* p_id;
    const int32_t* p_owner;
    const double* p_ships;
    const double* p_x;
    const double* p_y;
    const double* p_prod;
    const double* p_radius;
    const int32_t* fl_target_idx;
    const int32_t* fl_owner;
    const double* fl_ships;
    const double* fl_cx;
    const double* fl_cy;
};

constexpr int32_t SIM_MODE_CLASSIC = 0;
constexpr int32_t SIM_MODE_ELIM = 1;
constexpr int32_t SIM_MODE_FFA = 2;
constexpr int32_t SIM_MODE_ZAP = 3;
constexpr int32_t SIM_MODE_KING = 4;
constexpr int32_t SIM_MODE_TEAMS = 5;
constexpr int32_t SIM_MODE_EMPIRES = 6;
constexpr int32_t SIM_MODE_DIVIDE = 7;

constexpr int32_t SIM_FLAG_SHIELD = (1 << 10);
constexpr int32_t SIM_FLAG_NO_ENEMY_TARGET = (1 << 11);
constexpr int32_t SIM_MAX_PLAYERS = 16;

namespace g3_modes {
struct ModeView;
} // namespace g3_modes

extern "C" {

SimState* sim_create(
    int32_t n_planets,
    const int32_t* p_id,
    const int32_t* p_owner,
    const double* p_ships,
    const double* p_x,
    const double* p_y,
    const double* p_prod,
    const double* p_radius,
    double width,
    double height,
    double fleet_speed,
    double tick_dt,
    int32_t max_ticks,
    int32_t substeps,
    double ship_radius,
    double sep_stiffness,
    double max_sep_push,
    int32_t sep_mode,
    int32_t allow_redirect,
    double obstacle_escape_eps,
    double turn_rate,
    double turn_min_speed_factor);

void sim_destroy(SimState* st);
SimState* sim_clone(const SimState* src);
void sim_copy_into(const SimState* src, SimState* dst);
int32_t sim_compact_size(const SimState* st);
int32_t sim_save_compact(const SimState* st, void* dst_buf, int32_t buf_cap);
int32_t sim_load_compact(SimState* dst, const void* src_buf, int32_t src_len);

int32_t sim_update_planets(
    SimState* st,
    int32_t n_planets,
    const int32_t* p_id,
    const int32_t* p_owner,
    const double* p_ships,
    const double* p_x,
    const double* p_y,
    const double* p_prod,
    const double* p_radius,
    double fleet_speed,
    double tick_dt,
    int32_t substeps,
    int32_t clear_fleets);

int32_t sim_spawn_fleet_exact(
    SimState* st,
    int32_t owner,
    int32_t src_idx,
    int32_t dst_idx,
    double ships_to_send,
    int32_t fleet_id,
    double* out_cx,
    double* out_cy,
    double* out_radius,
    int32_t* out_num_units);

int32_t sim_set_fleet_target_by_id(SimState* st, int32_t fleet_id, int32_t dst_idx);
int32_t sim_step_ticks(SimState* st, int32_t n_ticks);
void sim_get_meta(const SimState* st, int32_t* out_meta);
void sim_get_state_view(const SimState* st, SimStateView* out);

void sim_read_fleets(
    const SimState* st,
    int32_t* out_id,
    int32_t* out_owner,
    int32_t* out_source_id,
    int32_t* out_target_idx,
    int32_t* out_unit_start,
    int32_t* out_unit_count,
    double* out_ships,
    double* out_cx,
    double* out_cy,
    double* out_radius);

void sim_read_units(const SimState* st, double* out_ux, double* out_uy);
void sim_read_unit_headings(const SimState* st, double* out_uhx, double* out_uhy);

int32_t sim_encode_obs_and_mask(
    const SimState* st,
    int32_t cur_player,
    int32_t grid_width,
    int32_t grid_height,
    double grid_max_x,
    double grid_max_y,
    double grid_square_size,
    int32_t fleet_top_k,
    double max_expected_ships,
    double max_expected_production,
    double max_fleet_radius,
    double max_expected_eta,
    double send_ratio,
    double min_send_ships,
    int32_t enable_fleet_redirection,
    int32_t n_buckets,
    const double* bucket_lowers,
    const double* bucket_uppers,
    float* out_obs,
    int8_t* out_mask);

void sim_set_rules_mode(SimState* st, int32_t rules_mode);
void sim_set_rules_flags(
    SimState* st,
    int32_t rules_mode,
    int32_t use_tangent_slide,
    int32_t use_g3_fleet_spawn,
    int32_t exact_float_sends,
    int32_t use_item_table_cap,
    int32_t tick_rate_correction,
    double fleet_radius_base,
    double stuck_jitter_seconds,
    double ship_sep_dist);
void sim_set_use_g3_fleet_spawn(SimState* st, int32_t use_g3_fleet_spawn);
int32_t sim_get_use_g3_fleet_spawn(const SimState* st);
void sim_set_single_owner_end_seconds(SimState* st, double seconds);
double sim_get_single_owner_end_seconds(const SimState* st);
void sim_set_player_teams(SimState* st, const int32_t* teams, int32_t n);
void sim_get_player_teams(const SimState* st, int32_t* out_teams, int32_t n);
void sim_set_planet_flags(SimState* st, const int32_t* flags, int32_t n);
void sim_get_planet_flags(const SimState* st, int32_t* out_flags, int32_t n);
void sim_set_planet_region(SimState* st, const double* regions, int32_t n);
void sim_get_planet_region(const SimState* st, double* out_regions, int32_t n);
void sim_set_fleet_regions(SimState* st, const double* regions, int32_t n);
void sim_get_fleet_regions(const SimState* st, double* out_regions, int32_t n);
int32_t sim_can_send(const SimState* st, int32_t pid, int32_t src_id, int32_t dst_id);
int32_t sim_can_redirect(const SimState* st, int32_t pid, int32_t fleet_id, int32_t dst_id);
int32_t sim_send_order_f(SimState* st, int32_t player, int32_t src_id, int32_t dst_id, double percent);
int32_t sim_generate_g3_map(
    int32_t mode,
    uint64_t seed,
    int32_t num_players,
    int32_t num_planets,
    int32_t centered,
    const int32_t* player_teams,
    int32_t max_out_planets,
    int32_t* out_id,
    int32_t* out_owner,
    double* out_ships,
    double* out_x,
    double* out_y,
    double* out_prod,
    double* out_radius,
    int32_t* out_flags,
    double* out_region,
    double* out_bounds_xywh,
    int32_t* out_hill_idx,
    int32_t* out_player_teams);
void sim_set_game_mode(
    SimState* st,
    int32_t mode,
    double mode_clock,
    double mode_timer,
    uint64_t rng_seed,
    const int32_t* player_teams,
    int32_t num_players);
void sim_get_mode_view(const SimState* st, g3_modes::ModeView* out);

} // extern "C"
