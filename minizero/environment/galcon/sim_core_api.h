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

} // extern "C"
