#include "galcon.h"
#include "g3_modes.hpp"
#include "random.h"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace minizero::env::galcon {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kShipRadius = 6.0;
constexpr double kSepStiffness = 1.0;
constexpr double kMaxSepPush = 6.0;
constexpr int32_t kSepModePerShipCap = 1;
constexpr double kObstacleEscapeEps = 0.0;
constexpr double kShipTurnRate = kPi * 40.0 / 32.0;
constexpr double kShipTurnMinSpeedFactor = 1.0;
constexpr double kPlanetsSettlePadding = 8.0 + 0.70710678118654752440; // 8 + sqrt(0.5)
constexpr int kMaxSettleAttempts = 100;
constexpr int32_t kSimMaxTicksSentinel = 1000000;

inline double g2PlanetRadius(double production)
{
    return std::max(12.0, (production * 12.0 / 5.0 + 168.0) / 17.0);
}

inline double g3PlanetRadius(double production)
{
    return std::sqrt(std::max(0.0, 36.0 + 5.4 * production));
}

inline std::string trimLower(const std::string& raw)
{
    size_t s = 0;
    while (s < raw.size() && std::isspace(static_cast<unsigned char>(raw[s]))) { ++s; }
    size_t e = raw.size();
    while (e > s && std::isspace(static_cast<unsigned char>(raw[e - 1]))) { --e; }
    std::string out;
    out.reserve(e - s);
    for (size_t i = s; i < e; ++i) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
    }
    return out;
}

inline int32_t parseGameModeToken(const std::string& tok)
{
    if (tok == "elim") { return SIM_MODE_ELIM; }
    if (tok == "ffa") { return SIM_MODE_FFA; }
    if (tok == "zap") { return SIM_MODE_ZAP; }
    if (tok == "king") { return SIM_MODE_KING; }
    if (tok == "teams") { return SIM_MODE_TEAMS; }
    if (tok == "empires") { return SIM_MODE_EMPIRES; }
    if (tok == "divide") { return SIM_MODE_DIVIDE; }
    return SIM_MODE_CLASSIC;
}

inline const char* gameModeName(int32_t mode)
{
    switch (mode) {
        case SIM_MODE_ELIM: return "elim";
        case SIM_MODE_FFA: return "ffa";
        case SIM_MODE_ZAP: return "zap";
        case SIM_MODE_KING: return "king";
        case SIM_MODE_TEAMS: return "teams";
        case SIM_MODE_EMPIRES: return "empires";
        case SIM_MODE_DIVIDE: return "divide";
        default: return "classic";
    }
}

inline double officialModeTimerSeconds(int32_t mode)
{
    switch (mode) {
        case SIM_MODE_ELIM: return 90.0;
        case SIM_MODE_DIVIDE: return 120.0;
        case SIM_MODE_FFA:
        case SIM_MODE_ZAP:
        case SIM_MODE_KING:
        case SIM_MODE_TEAMS:
        case SIM_MODE_EMPIRES: return 180.0;
        default: return 0.0;
    }
}

inline bool parseMapStyleOverride(const std::string& gen, g3_mapgen::MapStyle& out_style)
{
    if (gen == "philgen3_asym") {
        out_style = g3_mapgen::MapStyle::Asymmetric;
        return true;
    }
    if (gen == "philgen3_sym") {
        out_style = g3_mapgen::MapStyle::Symmetric;
        return true;
    }
    if (gen == "philgen3_fair_asym") {
        out_style = g3_mapgen::MapStyle::FairAsymmetric;
        return true;
    }
    if (gen == "saand") {
        out_style = g3_mapgen::MapStyle::Saand;
        return true;
    }
    if (gen == "classic_g3") {
        out_style = g3_mapgen::MapStyle::Classic;
        return true;
    }
    return false;
}

inline g3_modes::GeneratedModeMap generateG3ModeMapWithStyle(
    int32_t mode,
    uint64_t seed,
    int32_t num_players,
    int32_t num_planets,
    g3_mapgen::MapStyle style_override)
{
    const std::string mname = g3_modes::mode_name_from_id(mode);
    g3_mapgen::PresetConfig cfg = (mode == SIM_MODE_CLASSIC)
                                      ? g3_mapgen::g3_preset("elim", num_players > 0 ? num_players : 2)
                                      : g3_mapgen::g3_preset(mname, num_players > 0 ? num_players : -1);
    cfg.map_style = style_override;
    if (num_planets > 0) { cfg.planets = num_planets; }
    cfg.centered = true;

    const int32_t np = cfg.players;
    std::vector<g3_mapgen::PlayerSpec> players;
    players.reserve(static_cast<size_t>(np));
    std::vector<int32_t> pteams(g3_modes::MAX_PLAYERS, 0);
    for (int32_t i = 0; i < np; ++i) {
        const int32_t pid = i + 1;
        const int32_t tm = (cfg.teams == 2) ? ((i < np / 2) ? 1 : 2) : pid;
        players.push_back({pid, tm});
        if (pid < g3_modes::MAX_PLAYERS) { pteams[static_cast<size_t>(pid)] = tm; }
    }

    auto gmap = g3_mapgen::g3_generate_map(cfg, seed, nullptr, &players);
    g3_modes::GeneratedModeMap out;
    out.bounds = gmap.bounds;
    out.planets = std::move(gmap.planets);
    out.player_teams = std::move(pteams);

    g3_mapgen::PCG rng(seed);
    if (mode == SIM_MODE_ZAP || mode == SIM_MODE_KING) {
        g3_mapgen::PlanetSpec hill;
        hill.id = static_cast<int>(out.planets.size()) + 1;
        hill.x = out.bounds.x + out.bounds.w / 2.0;
        hill.y = out.bounds.y + out.bounds.h / 2.0;
        hill.owner = 0;
        const double real_r = g3_mapgen::g3_hill_radius();
        hill.radius = real_r * g3_modes::HILL_SETTLE_RADIUS_SCALE;
        if (mode == SIM_MODE_ZAP) {
            hill.production = g3_modes::ZAP_HILL_PROD;
            hill.ships = std::round(rng.float64() * 50.0);
        } else {
            hill.production = 0.0;
            hill.ships = 0.0;
        }
        out.hill_idx = static_cast<int32_t>(out.planets.size());
        out.planets.push_back(hill);
        if (!cfg.skip_settle) { g3_mapgen::g3_settle(out.planets, out.bounds, rng); }
        out.planets[static_cast<size_t>(out.hill_idx)].radius = real_r;
    }

    const size_t n_pl = out.planets.size();
    out.flags.assign(n_pl, 0);
    out.regions.assign(n_pl, 0.0);

    if (mode == SIM_MODE_EMPIRES) {
        for (size_t i = 0; i < n_pl; ++i) {
            if (out.planets[i].owner > 0) {
                out.flags[i] |= (g3_modes::FLAG_SHIELD | g3_modes::FLAG_NO_ENEMY_TARGET);
            }
        }
    }

    if (mode == SIM_MODE_DIVIDE) {
        int32_t owners[g3_modes::MAX_PLAYERS]{};
        double sum_x[g3_modes::MAX_PLAYERS]{};
        int32_t cnt_o[g3_modes::MAX_PLAYERS]{};
        int32_t n_own = 0;
        for (size_t i = 0; i < n_pl; ++i) {
            const int32_t o = out.planets[i].owner;
            if (o <= 0) { continue; }
            int32_t slot = -1;
            for (int32_t k = 0; k < n_own; ++k) {
                if (owners[k] == o) {
                    slot = k;
                    break;
                }
            }
            if (slot < 0 && n_own < g3_modes::MAX_PLAYERS) {
                slot = n_own++;
                owners[slot] = o;
            }
            if (slot >= 0) {
                sum_x[slot] += out.planets[i].x;
                cnt_o[slot]++;
            }
        }
        if (n_own == 2 && cnt_o[0] == cnt_o[1]) {
            if (owners[1] < owners[0]) {
                std::swap(owners[0], owners[1]);
                std::swap(sum_x[0], sum_x[1]);
            }
            int32_t left = owners[0], right = owners[1];
            if (sum_x[1] < sum_x[0]) {
                left = owners[1];
                right = owners[0];
            }
            const double cx = out.bounds.x + out.bounds.w / 2.0;
            const double cy = out.bounds.y + out.bounds.h / 2.0;
            struct PairCand {
                int32_t a, b;
                double cost;
            };
            std::vector<int32_t> ids(n_pl);
            for (size_t i = 0; i < n_pl; ++i) { ids[i] = static_cast<int32_t>(i); }
            std::sort(ids.begin(), ids.end(), [&](int32_t i, int32_t j) {
                return out.planets[static_cast<size_t>(i)].id < out.planets[static_cast<size_t>(j)].id;
            });
            std::vector<PairCand> cands;
            for (size_t ii = 0; ii < ids.size(); ++ii) {
                for (size_t jj = ii + 1; jj < ids.size(); ++jj) {
                    const int32_t ia = ids[ii], ib = ids[jj];
                    const int32_t oa = out.planets[static_cast<size_t>(ia)].owner;
                    const int32_t ob = out.planets[static_cast<size_t>(ib)].owner;
                    const bool match = (oa == 0 || ob == 0)
                                           ? (oa == ob)
                                           : ((oa == left && ob == right) || (oa == right && ob == left));
                    if (!match) { continue; }
                    const double dx = out.planets[static_cast<size_t>(ia)].x + out.planets[static_cast<size_t>(ib)].x - 2.0 * cx;
                    const double dy = out.planets[static_cast<size_t>(ia)].y + out.planets[static_cast<size_t>(ib)].y - 2.0 * cy;
                    cands.push_back({ia, ib, std::sqrt(dx * dx + dy * dy)});
                }
            }
            std::sort(cands.begin(), cands.end(), [&](const PairCand& p1, const PairCand& p2) {
                if (p1.cost != p2.cost) { return p1.cost < p2.cost; }
                if (out.planets[static_cast<size_t>(p1.a)].id != out.planets[static_cast<size_t>(p2.a)].id) {
                    return out.planets[static_cast<size_t>(p1.a)].id < out.planets[static_cast<size_t>(p2.a)].id;
                }
                return out.planets[static_cast<size_t>(p1.b)].id < out.planets[static_cast<size_t>(p2.b)].id;
            });
            std::vector<uint8_t> used(n_pl, 0);
            std::vector<std::pair<int32_t, int32_t>> pairs;
            for (auto c : cands) {
                if (used[static_cast<size_t>(c.a)] || used[static_cast<size_t>(c.b)]) { continue; }
                used[static_cast<size_t>(c.a)] = used[static_cast<size_t>(c.b)] = 1;
                if (out.planets[static_cast<size_t>(c.b)].owner == left ||
                    (out.planets[static_cast<size_t>(c.a)].owner == 0 && out.planets[static_cast<size_t>(c.b)].x < out.planets[static_cast<size_t>(c.a)].x)) {
                    std::swap(c.a, c.b);
                }
                pairs.push_back({c.a, c.b});
            }
            std::vector<int32_t> prizes;
            for (int32_t i : ids) {
                if (!used[static_cast<size_t>(i)]) { prizes.push_back(i); }
            }
            double gap = g3_modes::DIVIDE_HALF_GAP;
            for (int32_t pi : prizes) {
                gap = std::max(gap, g3_modes::DIVIDE_HALF_GAP + out.planets[static_cast<size_t>(pi)].radius);
            }
            std::vector<g3_mapgen::PlanetSpec> sources;
            sources.reserve(pairs.size());
            for (const auto& pr : pairs) {
                g3_mapgen::PlanetSpec sp = out.planets[static_cast<size_t>(pr.first)];
                if (sp.x > cx) {
                    sp.x = 2.0 * cx - sp.x;
                    sp.y = 2.0 * cy - sp.y;
                }
                sources.push_back(sp);
            }
            g3_mapgen::Bounds left_bounds{out.bounds.x - gap, out.bounds.y, out.bounds.w / 2.0, out.bounds.h};
            g3_mapgen::g3_settle(sources, left_bounds, rng);
            for (size_t k = 0; k < pairs.size(); ++k) {
                const size_t ia = static_cast<size_t>(pairs[k].first);
                const size_t ib = static_cast<size_t>(pairs[k].second);
                out.planets[ia].x = sources[k].x;
                out.planets[ia].y = sources[k].y;
                out.planets[ia].production = sources[k].production;
                out.planets[ia].ships = sources[k].ships;
                out.regions[ia] = g3_modes::DIVIDE_LANE_STRIDE;

                out.planets[ib].x = 2.0 * cx - sources[k].x;
                out.planets[ib].y = 2.0 * cy - sources[k].y;
                if (out.planets[ib].owner == 0) {
                    out.planets[ib].production = sources[k].production;
                    out.planets[ib].ships = sources[k].ships;
                    out.planets[ib].radius = sources[k].radius;
                }
                out.regions[ib] = 2.0 * g3_modes::DIVIDE_LANE_STRIDE;
            }
            for (int32_t pi : prizes) {
                const size_t idx = static_cast<size_t>(pi);
                out.planets[idx].x = cx;
                out.planets[idx].y = cy;
                out.regions[idx] = 0.0;
            }
        }
    }

    for (size_t i = 0; i < n_pl; ++i) { out.planets[i].id = static_cast<int>(i) + 1; }
    return out;
}

inline int effectivePhysicalUnits(double ships)
{
    if (ships <= 1.5) { return 1; }
    const int a = static_cast<int>(ships);
    const int b = static_cast<int>(std::sqrt(17.0 * ships));
    return std::max(1, std::min(a, b));
}

// Calibrated Galcon 2 multi-unit directed flight-distance & DiscreteFlow FullAttack parameters
// (validated against 240 unseen 20 Hz GalconSim scenarios across 6p..34p: -44% MAE, -54% MinMAE, 97.4% OwnAcc).
constexpr float kFaSizeLagSu = 0.15f;
constexpr float kFaSizeLagRsrc = 16.4f;
constexpr float kFaSizePadSu = 3.51f;
constexpr float kFaAsymDetour = 1.048f;
constexpr float kFaAsymTSlope = 0.763f;
constexpr float kFaSmallPeak = 1.41f;
constexpr float kFaSmallDecay = 4.17f;
constexpr float kFaMaxCorridorPad = 36.0f;
constexpr float kFaFlowDetMult = 0.55f;
constexpr float kFaFlowLagMult = 0.40f;
constexpr float kFaFlowFrontSu = 8.0f;
constexpr float kFaFlowTailSu = 12.0f;
constexpr float kFaFlowFrontObs = 0.60f;
constexpr float kFaFlowTailObs = 3.00f;
constexpr float kFaRelayCostSec = 0.15f;

inline double round2(double v)
{
    return std::round(v * 100.0) / 100.0;
}

int computeValidatedGridCells(double grid_max, double grid_square_size, const char* axis_param_name)
{
    if (!(grid_square_size > 0.0) || !std::isfinite(grid_square_size)) {
        std::ostringstream oss;
        oss << "env_galcon_grid_square_size must be finite and > 0 (got " << grid_square_size << ")";
        throw std::invalid_argument(oss.str());
    }
    if (!(grid_max > 0.0) || !std::isfinite(grid_max)) {
        std::ostringstream oss;
        oss << axis_param_name << " must be finite and > 0 (got " << grid_max << ")";
        throw std::invalid_argument(oss.str());
    }
    const double span = 2.0 * grid_max;
    const double cells_exact = span / grid_square_size;
    const double cells_rounded = std::round(cells_exact);
    const double tol = 1e-5 * std::max(1.0, std::abs(cells_rounded));
    if (cells_rounded < 1.0 || std::abs(cells_exact - cells_rounded) > tol) {
        std::ostringstream oss;
        oss << "2 * " << axis_param_name << " (" << span
            << ") must be an exact positive integer multiple of env_galcon_grid_square_size ("
            << grid_square_size << "), got ratio " << cells_exact
            << " (partial trailing grid cells break reflection/rotation symmetry)";
        throw std::invalid_argument(oss.str());
    }
    return static_cast<int>(cells_rounded);
}

struct GalconEnvCompactHeader {
    uint32_t magic;
    int32_t step_count;
    int32_t next_fleet_id;
    int32_t winner;
    float terminal_score;
    uint8_t turn;
    uint8_t done;
    uint16_t reserved;
};
static_assert(sizeof(GalconEnvCompactHeader) == 24, "GalconEnvCompactHeader must be 24 bytes");
constexpr uint32_t kGalconEnvCompactMagic = 0x47454E56u; // "GENV"

struct SimStateCacheProfileCounters {
    std::atomic<uint64_t> sim_step_calls{0};
    std::atomic<uint64_t> sim_step_ns{0};
    std::atomic<uint64_t> cache_hits{0};
    std::atomic<uint64_t> cache_misses{0};
    std::atomic<uint64_t> cache_saves{0};
    std::atomic<uint64_t> cache_save_ns{0};
    std::atomic<uint64_t> cache_restore_ns{0};
    std::atomic<uint64_t> cache_saved_bytes{0};
    std::atomic<uint64_t> replay_plies{0};
    std::atomic<uint64_t> skipped_plies{0};
    std::atomic<uint64_t> peak_arena_bytes{0};
    std::atomic<bool> dumped{false};
};

SimStateCacheProfileCounters& getSimStateCacheProfile()
{
    static SimStateCacheProfileCounters counters;
    return counters;
}

inline void stepSimOneTickProfiled(SimState* st)
{
    if (__builtin_expect(GalconEnv::isSimStateCacheProfileEnabled(), 0)) {
        const auto t0 = std::chrono::steady_clock::now();
        sim_step_ticks(st, 1);
        const uint64_t dt_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        auto& c = getSimStateCacheProfile();
        c.sim_step_calls.fetch_add(1, std::memory_order_relaxed);
        c.sim_step_ns.fetch_add(dt_ns, std::memory_order_relaxed);
        return;
    }
    sim_step_ticks(st, 1);
}

} // namespace

GalconAction GalconAction::makeMultiselect(Player player, int16_t target_idx, int8_t pct_idx, uint64_t planet_mask, uint64_t fleet_mask)
{
    GalconAction a;
    a.player_ = player;
    a.is_multiselect_ = true;
    if (target_idx < 0 || (planet_mask == 0ULL && fleet_mask == 0ULL)) {
        a.action_id_ = 0;
        a.ms_target_idx_ = -1;
        a.ms_pct_idx_ = 0;
        a.ms_planet_mask_ = 0ULL;
        a.ms_fleet_mask_ = 0ULL;
    } else {
        const int num_pcts = std::max(1, config::env_galcon_num_send_pcts);
        const int clamped_pct = std::max(0, std::min(num_pcts - 1, static_cast<int>(pct_idx)));
        a.action_id_ = 1 + static_cast<int>(target_idx);
        a.ms_target_idx_ = target_idx;
        a.ms_pct_idx_ = static_cast<int8_t>(planet_mask != 0ULL ? clamped_pct : 0);
        a.ms_planet_mask_ = planet_mask;
        a.ms_fleet_mask_ = fleet_mask;
    }
    return a;
}

bool GalconAction::parseMultiselectToken(const std::string& tok, int16_t& out_target_idx, int8_t& out_pct_idx, uint64_t& out_planet_mask, uint64_t& out_fleet_mask)
{
    if (tok == "PASS" || tok == "pass" || tok == "0") {
        out_target_idx = -1;
        out_pct_idx = 0;
        out_planet_mask = 0ULL;
        out_fleet_mask = 0ULL;
        return true;
    }
    // Format: MS<target_idx>_<pct_int>_<hex_planet_mask>_<hex_fleet_mask>
    if (tok.size() < 7 || (tok[0] != 'M' && tok[0] != 'm') || (tok[1] != 'S' && tok[1] != 's')) {
        return false;
    }
    const size_t u1 = tok.find('_', 2);
    if (u1 == std::string::npos) { return false; }
    const size_t u2 = tok.find('_', u1 + 1);
    if (u2 == std::string::npos) { return false; }
    const size_t u3 = tok.find('_', u2 + 1);
    if (u3 == std::string::npos) { return false; }
    try {
        const int target = std::stoi(tok.substr(2, u1 - 2));
        const int pct_int = std::stoi(tok.substr(u1 + 1, u2 - u1 - 1));
        const uint64_t pmask = std::stoull(tok.substr(u2 + 1, u3 - u2 - 1), nullptr, 16);
        const uint64_t fmask = std::stoull(tok.substr(u3 + 1), nullptr, 16);
        const int num_pcts = std::max(1, config::env_galcon_num_send_pcts);
        int pct_idx = (num_pcts <= 1) ? 0 : (static_cast<int>(std::llround(static_cast<double>(pct_int) * static_cast<double>(num_pcts) / 100.0)) - 1);
        pct_idx = std::max(0, std::min(num_pcts - 1, pct_idx));
        if (target < 0 || (pmask == 0ULL && fmask == 0ULL)) {
            out_target_idx = -1;
            out_pct_idx = 0;
            out_planet_mask = 0ULL;
            out_fleet_mask = 0ULL;
        } else {
            out_target_idx = static_cast<int16_t>(target);
            out_pct_idx = static_cast<int8_t>(pmask != 0ULL ? pct_idx : 0);
            out_planet_mask = pmask;
            out_fleet_mask = fmask;
        }
        return true;
    } catch (...) {
        return false;
    }
}

GalconAction::GalconAction(const std::vector<std::string>& action_string_args)
{
    assert(action_string_args.size() == 2);
    assert(action_string_args[0].size() == 1);
    player_ = charToPlayer(action_string_args[0][0]);
    assert(static_cast<int>(player_) > 0 && static_cast<int>(player_) <= kGalconNumPlayer);

    const std::string& tok = action_string_args[1];
    if (tok == "PASS" || tok == "pass" || tok == "0") {
        action_id_ = 0;
        is_multiselect_ = config::env_galcon_enable_multiselect;
        ms_target_idx_ = -1;
        ms_pct_idx_ = 0;
        ms_planet_mask_ = 0ULL;
        ms_fleet_mask_ = 0ULL;
        return;
    }

    if (tok.size() >= 7 && (tok[0] == 'M' || tok[0] == 'm') && (tok[1] == 'S' || tok[1] == 's')) {
        int16_t tgt = -1;
        int8_t pct = 0;
        uint64_t pmask = 0ULL;
        uint64_t fmask = 0ULL;
        if (parseMultiselectToken(tok, tgt, pct, pmask, fmask)) {
            *this = makeMultiselect(player_, tgt, pct, pmask, fmask);
            return;
        }
    }

    // Accept entity tokens "PS<src>-><dst>[@<pct>]" / "PR<slot>-><dst>"
    if (tok.size() >= 4 && (tok[0] == 'P' || tok[0] == 'p') &&
        (tok[1] == 'S' || tok[1] == 's' || tok[1] == 'R' || tok[1] == 'r') &&
        tok.find("->") != std::string::npos) {
        const bool is_redir = (tok[1] == 'R' || tok[1] == 'r');
        const size_t arrow = tok.find("->");
        const int src = std::stoi(tok.substr(2, arrow - 2));
        std::string dst_part = tok.substr(arrow + 2);
        double pct_val = -1.0;
        const size_t at_pos = dst_part.find('@');
        if (at_pos != std::string::npos) {
            pct_val = std::stod(dst_part.substr(at_pos + 1));
            dst_part = dst_part.substr(0, at_pos);
        }
        const int dst = std::stoi(dst_part);
        const int slots = GalconEnv::computeNumSlots();
        const int pair_count = slots * slots;
        const int num_pcts = std::max(1, config::env_galcon_num_send_pcts);
        if (is_redir) {
            action_id_ = 1 + num_pcts * pair_count + src * slots + dst;
        } else if (num_pcts == 1) {
            action_id_ = 1 + src * slots + dst;
        } else {
            int pct_idx = (pct_val >= 0.0)
                              ? (static_cast<int>(std::llround(pct_val * static_cast<double>(num_pcts) / 100.0)) - 1)
                              : (static_cast<int>(std::llround(static_cast<double>(config::env_galcon_send_ratio) * static_cast<double>(num_pcts))) - 1);
            pct_idx = std::max(0, std::min(num_pcts - 1, pct_idx));
            action_id_ = 1 + pct_idx * pair_count + src * slots + dst;
        }
        return;
    }

    // Accept numeric action_id directly or formatted "S<sx>,<sy>-><dx>,<dy>[@<pct>]" / "R<sx>,<sy>-><dx>,<dy>"
    if ((tok[0] == 'S' || tok[0] == 's' || tok[0] == 'R' || tok[0] == 'r') && tok.find("->") != std::string::npos) {
        const bool is_redir = (tok[0] == 'R' || tok[0] == 'r');
        const size_t arrow = tok.find("->");
        const std::string src_part = tok.substr(1, arrow - 1);
        std::string dst_part = tok.substr(arrow + 2);
        double pct_val = -1.0;
        const size_t at_pos = dst_part.find('@');
        if (at_pos != std::string::npos) {
            pct_val = std::stod(dst_part.substr(at_pos + 1));
            dst_part = dst_part.substr(0, at_pos);
        }
        const size_t sc = src_part.find(',');
        const size_t dc = dst_part.find(',');
        assert(sc != std::string::npos && dc != std::string::npos);
        const int sx = std::stoi(src_part.substr(0, sc));
        const int sy = std::stoi(src_part.substr(sc + 1));
        const int dx = std::stoi(dst_part.substr(0, dc));
        const int dy = std::stoi(dst_part.substr(dc + 1));
        const int w = GalconEnv::computeGridWidth();
        const int h = GalconEnv::computeGridHeight();
        const int cells = w * h;
        const int src_cell = sy * w + sx;
        const int dst_cell = dy * w + dx;
        const int pair_count = cells * cells;
        const int num_pcts = std::max(1, config::env_galcon_num_send_pcts);
        if (is_redir) {
            action_id_ = 1 + num_pcts * pair_count + src_cell * cells + dst_cell;
        } else if (num_pcts == 1) {
            action_id_ = 1 + src_cell * cells + dst_cell;
        } else {
            int pct_idx = (pct_val >= 0.0)
                              ? (static_cast<int>(std::llround(pct_val * static_cast<double>(num_pcts) / 100.0)) - 1)
                              : (static_cast<int>(std::llround(static_cast<double>(config::env_galcon_send_ratio) * static_cast<double>(num_pcts))) - 1);
            pct_idx = std::max(0, std::min(num_pcts - 1, pct_idx));
            action_id_ = 1 + pct_idx * pair_count + src_cell * cells + dst_cell;
        }
    } else {
        action_id_ = std::stoi(tok);
    }
}

std::string GalconAction::toConsoleString() const
{
    if (is_multiselect_) {
        if (ms_target_idx_ < 0 || (ms_planet_mask_ == 0ULL && ms_fleet_mask_ == 0ULL)) { return "PASS"; }
        const int num_pcts = std::max(1, config::env_galcon_num_send_pcts);
        const int pct_int = (num_pcts <= 1)
                                ? static_cast<int>(std::llround(static_cast<double>(config::env_galcon_send_ratio) * 100.0))
                                : static_cast<int>(std::llround(static_cast<double>(ms_pct_idx_ + 1) * 100.0 / static_cast<double>(num_pcts)));
        std::ostringstream oss;
        oss << "MS" << ms_target_idx_ << "_" << pct_int << "_" << std::hex << ms_planet_mask_ << "_" << ms_fleet_mask_;
        return oss.str();
    }
    if (action_id_ == 0) { return "PASS"; }
    const int num_pcts = std::max(1, config::env_galcon_num_send_pcts);
    if (GalconEnv::isEntityObsMode()) {
        const int slots = GalconEnv::computeMaxPlanets();
        const int pair_count = slots * slots;
        const int send_block = num_pcts * pair_count;
        const int offset = action_id_ - 1;
        std::ostringstream oss;
        if (offset >= send_block) {
            const int rem = offset - send_block;
            const int fleet_slot = rem / slots;
            const int dst = rem % slots;
            oss << "PR" << fleet_slot << "->" << dst;
        } else {
            const int layer = offset / pair_count;
            const int rem = offset % pair_count;
            const int src = rem / slots;
            const int dst = rem % slots;
            oss << "PS" << src << "->" << dst;
            if (num_pcts > 1) {
                const int pct_int = static_cast<int>(std::llround(static_cast<double>(layer + 1) * 100.0 / static_cast<double>(num_pcts)));
                oss << "@" << pct_int;
            }
        }
        return oss.str();
    }
    const int w = GalconEnv::computeGridWidth();
    const int h = GalconEnv::computeGridHeight();
    const int cells = w * h;
    const int pair_count = cells * cells;
    const int offset = action_id_ - 1;
    const int layer = offset / pair_count;
    const int rem = offset % pair_count;
    const bool is_redir = (layer >= num_pcts);
    const char prefix = is_redir ? 'R' : 'S';
    const int src_cell = rem / cells;
    const int dst_cell = rem % cells;
    const int sx = src_cell % w;
    const int sy = src_cell / w;
    const int dx = dst_cell % w;
    const int dy = dst_cell / w;
    std::ostringstream oss;
    oss << prefix << sx << "," << sy << "->" << dx << "," << dy;
    if (!is_redir && num_pcts > 1) {
        const int pct_int = static_cast<int>(std::llround(static_cast<double>(layer + 1) * 100.0 / static_cast<double>(num_pcts)));
        oss << "@" << pct_int;
    }
    return oss.str();
}

bool GalconEnv::isEntityObsMode()
{
    return config::env_galcon_obs_mode == "entity";
}

int GalconEnv::computeMaxPlanets()
{
    return std::max(2, std::min(64, config::env_galcon_max_planets));
}

int GalconEnv::computeMaxFleetsPerSide()
{
    return std::max(1, config::env_galcon_max_fleets_per_side);
}

int GalconEnv::computeNumSlots()
{
    return isEntityObsMode() ? computeMaxPlanets() : (computeGridWidth() * computeGridHeight());
}

int GalconEnv::computeRedirActionCount()
{
    if (isEntityObsMode()) {
        return computeMaxFleetsPerSide() * computeMaxPlanets();
    }
    const int cells = computeGridWidth() * computeGridHeight();
    return cells * cells;
}

int GalconEnv::computeGridWidth()
{
    return computeValidatedGridCells(
        static_cast<double>(config::env_galcon_grid_max_x),
        static_cast<double>(config::env_galcon_grid_square_size),
        "env_galcon_grid_max_x");
}

int GalconEnv::computeGridHeight()
{
    return computeValidatedGridCells(
        static_cast<double>(config::env_galcon_grid_max_y),
        static_cast<double>(config::env_galcon_grid_square_size),
        "env_galcon_grid_max_y");
}

void GalconEnv::setUpEnv()
{
    config::env_galcon_grid_square_size = 25.0f;
    config::env_galcon_grid_max_x = 100.0f;
    config::env_galcon_grid_max_y = 100.0f;
    config::env_galcon_enable_multiselect = false;
    config::env_galcon_multiselect_allow_joint = true;
    config::env_board_size = 8;
}

void GalconEnv::initConfig()
{
    is_entity_mode_ = isEntityObsMode();
    max_planets_ = computeMaxPlanets();
    max_fleets_per_side_ = computeMaxFleetsPerSide();
    entity_tokens_ = max_planets_ + 2 * max_fleets_per_side_;

    num_planets_ = config::env_galcon_num_planets;
    min_planets_ = config::env_galcon_min_planets;
    max_planets_gen_ = std::min(max_planets_, config::env_galcon_max_planets_gen);
    min_density_ = static_cast<double>(config::env_galcon_min_density);
    max_density_ = static_cast<double>(config::env_galcon_max_density);
    min_aspect_ratio_ = static_cast<double>(config::env_galcon_min_aspect_ratio);
    max_aspect_ratio_ = static_cast<double>(config::env_galcon_max_aspect_ratio);
    dynamic_horizon_ = config::env_galcon_dynamic_horizon;
    dynamic_gamma_ = config::env_galcon_dynamic_gamma;
    max_episode_steps_ = config::env_galcon_max_episode_steps;
    physics_substeps_ = std::max(1, config::env_galcon_physics_substeps);
    fleet_top_k_ = config::env_galcon_fleet_top_k;
    landing_bucket_mode_ = config::env_galcon_landing_buckets;
    feature_version_ = config::env_galcon_feature_version;
    timeout_margin_base_ = config::env_galcon_timeout_margin_base;
    timeout_reward_ = config::env_galcon_timeout_reward;
    timeout_is_draw_ = config::env_galcon_timeout_is_draw;
    {
        const std::string rp = trimLower(config::env_galcon_rules_profile);
        is_g3_rules_ = (rp == "g3" || rp == "g3_standard");
    }
    game_mode_pool_.clear();
    {
        std::istringstream iss(config::env_galcon_game_mode);
        std::string item;
        while (std::getline(iss, item, ',')) {
            const std::string tok = trimLower(item);
            if (tok.empty()) { continue; }
            if (tok == "all") {
                game_mode_pool_.push_back(SIM_MODE_ELIM);
                game_mode_pool_.push_back(SIM_MODE_FFA);
                game_mode_pool_.push_back(SIM_MODE_ZAP);
                game_mode_pool_.push_back(SIM_MODE_KING);
                game_mode_pool_.push_back(SIM_MODE_TEAMS);
                game_mode_pool_.push_back(SIM_MODE_EMPIRES);
                game_mode_pool_.push_back(SIM_MODE_DIVIDE);
            } else {
                game_mode_pool_.push_back(parseGameModeToken(tok));
            }
        }
        if (game_mode_pool_.empty()) { game_mode_pool_.push_back(SIM_MODE_CLASSIC); }
        active_game_mode_ = game_mode_pool_[0];
    }
    map_generator_ = trimLower(config::env_galcon_map_generator);
    if (map_generator_.empty()) { map_generator_ = "auto"; }
    mode_clock_ = static_cast<double>(std::max(0.0f, config::env_galcon_mode_clock));
    use_mode_timer_ = config::env_galcon_use_mode_timer;
    mcts_fast_spawn_ = config::env_galcon_mcts_fast_spawn;
    enable_fleet_redirection_ = config::env_galcon_enable_fleet_redirection;
    enable_multiselect_ = is_entity_mode_ && config::env_galcon_enable_multiselect;
    multiselect_allow_joint_ = config::env_galcon_multiselect_allow_joint;
    simultaneous_moves_ = config::env_galcon_simultaneous_moves;
    num_send_pcts_ = std::max(1, config::env_galcon_num_send_pcts);

    grid_square_size_ = static_cast<double>(config::env_galcon_grid_square_size);
    grid_max_x_ = static_cast<double>(config::env_galcon_grid_max_x);
    grid_max_y_ = static_cast<double>(config::env_galcon_grid_max_y);
    tick_seconds_ = static_cast<double>(config::env_galcon_tick_seconds);
    fleet_speed_ = static_cast<double>(config::env_galcon_fleet_speed);
    send_ratio_ = static_cast<double>(config::env_galcon_send_ratio);
    min_send_ships_ = static_cast<double>(config::env_galcon_min_send_ships);
    home_distance_fraction_ = static_cast<double>(config::env_galcon_home_distance_fraction);
    neutral_min_cost_ = static_cast<double>(config::env_galcon_neutral_min_cost);
    neutral_max_cost_ = static_cast<double>(config::env_galcon_neutral_max_cost);
    neutral_min_production_ = static_cast<double>(config::env_galcon_neutral_min_production);
    neutral_max_production_ = static_cast<double>(config::env_galcon_neutral_max_production);
    max_expected_ships_ = 250.0;
    max_expected_production_ = 100.0;
    max_fleet_radius_ = 500.0;
    max_expected_eta_ = 20.0;

    if (landing_bucket_mode_ == 10) {
        // 10 granular ETA buckets covering 6p..48p flight horizons (0.5s .. 15s+)
        bucket_lowers_ = {0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 11.0, 15.0};
        bucket_uppers_ = {0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 11.0, 15.0, std::numeric_limits<double>::infinity()};
    } else if (landing_bucket_mode_ == 3) {
        bucket_lowers_ = {0.0, 1.0, 2.0};
        bucket_uppers_ = {1.0, 2.0, std::numeric_limits<double>::infinity()};
    } else {
        // Default full 7 landing buckets matching Phase 1 Galcon build
        bucket_lowers_ = {0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0};
        bucket_uppers_ = {1.0, 2.0, 4.0, 6.0, 8.0, 10.0, std::numeric_limits<double>::infinity()};
    }

    episode_half_x_ = grid_max_x_;
    episode_half_y_ = grid_max_y_;
    episode_max_steps_ = max_episode_steps_;
    episode_gamma_ = config::actor_mcts_reward_discount;

    if (is_entity_mode_) {
        // Keep grid_width_/grid_height_ best-effort for optional grid-token interoperability
        if (grid_square_size_ > 0.0 && grid_max_x_ > 0.0 && grid_max_y_ > 0.0) {
            grid_width_ = std::max(1, static_cast<int>(std::llround((2.0 * grid_max_x_) / grid_square_size_)));
            grid_height_ = std::max(1, static_cast<int>(std::llround((2.0 * grid_max_y_) / grid_square_size_)));
        } else {
            grid_width_ = 8;
            grid_height_ = 8;
        }
        grid_cells_ = max_planets_;
        pair_action_count_ = max_planets_ * max_planets_;
        redir_action_count_ = max_fleets_per_side_ * max_planets_;
        if (enable_multiselect_) {
            pair_policy_size_ = 1 + max_planets_;
            total_num_actions_ = 1 + max_planets_;
        } else {
            pair_policy_size_ = 1 + pair_action_count_ + (enable_fleet_redirection_ ? redir_action_count_ : 0);
            total_num_actions_ = 1 + num_send_pcts_ * pair_action_count_ + (enable_fleet_redirection_ ? redir_action_count_ : 0);
        }
        // Entity obs_channels_:
        //   v1 (legacy, no step_frac): max(20, 16 + 2 * n_buckets) = 36
        //   v2 (v2_core):              63 (scale + per-owner + 4-slice inc / J_fixed nearby fleets [7b] + nearby planets [6b])
        //   v3 (v2_dfull):             65 (v2_core + 2ch 0.25*asinh DiscreteFlow FullAttack [min_net, end_net])
        //   v4 (v4):                   78 (v2_dfull + E1/E2 6-bin PlanetTimeline [65..74] + I localFA 3s/6s & safe_surplus [75..77]; pairs with K obs edge in PyTorch)
        //   v5 (v5):                   88 (v4 + 12-bucket DiscreteFlow 0.5s FullAttack timeline [76..87], safe_surplus at [75]; pairs with K obs edge)
        //   v6 (v6):                   74 (v2_core [0..62] + 1.0x PlanetTimeline [63..72] + cur_player safe_surplus [73]; pairs with 1.0x K obs edge)
        //   v7 (v7):                   74 (v6 with 100% player-symmetric owner-relative ch 63 tl_min, ch 66 first_hostile_eta, ch 73 safe_surplus)
        if (feature_version_ == 2) {
            obs_channels_ = 63;
        } else if (feature_version_ == 3) {
            obs_channels_ = 65;
        } else if (feature_version_ == 4) {
            obs_channels_ = 78;
        } else if (feature_version_ == 5) {
            obs_channels_ = 88;
        } else if (feature_version_ == 6 || feature_version_ == 7) {
            obs_channels_ = 74;
        } else {
            obs_channels_ = std::max(20, 16 + 2 * static_cast<int>(bucket_lowers_.size()));
        }
    } else {
        grid_width_ = computeValidatedGridCells(grid_max_x_, grid_square_size_, "env_galcon_grid_max_x");
        grid_height_ = computeValidatedGridCells(grid_max_y_, grid_square_size_, "env_galcon_grid_max_y");
        grid_cells_ = grid_width_ * grid_height_;
        pair_action_count_ = grid_cells_ * grid_cells_;
        redir_action_count_ = pair_action_count_;
        pair_policy_size_ = enable_fleet_redirection_ ? (2 * pair_action_count_ + 1) : (pair_action_count_ + 1);
        total_num_actions_ = 1 + (num_send_pcts_ + (enable_fleet_redirection_ ? 1 : 0)) * pair_action_count_;

        const int fleet_slot_per_side = fleet_top_k_ + 1;
        const int fleet_channels = 2 * fleet_slot_per_side * 5;
        const int landing_channels = static_cast<int>(bucket_lowers_.size()) * 4;
        obs_channels_ = 8 + fleet_channels + landing_channels;
    }
    static std::atomic<uint64_t> g_next_config_generation{1};
    config_generation_ = g_next_config_generation.fetch_add(1, std::memory_order_relaxed);
}

GalconEnv::GalconEnv()
    : BaseEnv<GalconAction>(),
      sim_state_(nullptr),
      map_seed_(0),
      step_count_(0),
      next_fleet_id_(0),
      done_(false),
      winner_(Player::kPlayerNone),
      terminal_score_(0.0f),
      ignore_timeout_(false),
      has_pending_action_(false),
      pending_player_(Player::kPlayerNone),
      pending_action_id_(0),
      pending_has_exact_ratio_(false),
      pending_src_cell_(-1),
      pending_dst_cell_(-1),
      pending_exact_ratio_(0.0)
{
    initConfig();
    reset();
}

GalconEnv::GalconEnv(const GalconEnv& other)
    : BaseEnv<GalconAction>(other),
      is_entity_mode_(other.is_entity_mode_),
      max_planets_(other.max_planets_),
      max_fleets_per_side_(other.max_fleets_per_side_),
      entity_tokens_(other.entity_tokens_),
      num_planets_(other.num_planets_),
      min_planets_(other.min_planets_),
      max_planets_gen_(other.max_planets_gen_),
      min_density_(other.min_density_),
      max_density_(other.max_density_),
      min_aspect_ratio_(other.min_aspect_ratio_),
      max_aspect_ratio_(other.max_aspect_ratio_),
      dynamic_horizon_(other.dynamic_horizon_),
      dynamic_gamma_(other.dynamic_gamma_),
      max_episode_steps_(other.max_episode_steps_),
      physics_substeps_(other.physics_substeps_),
      fleet_top_k_(other.fleet_top_k_),
      landing_bucket_mode_(other.landing_bucket_mode_),
      feature_version_(other.feature_version_),
      timeout_margin_base_(other.timeout_margin_base_),
      timeout_reward_(other.timeout_reward_),
      timeout_is_draw_(other.timeout_is_draw_),
      is_g3_rules_(other.is_g3_rules_),
      mcts_fast_spawn_(other.mcts_fast_spawn_),
      game_mode_pool_(other.game_mode_pool_),
      active_game_mode_(other.active_game_mode_),
      map_generator_(other.map_generator_),
      mode_clock_(other.mode_clock_),
      use_mode_timer_(other.use_mode_timer_),
      enable_fleet_redirection_(other.enable_fleet_redirection_),
      enable_multiselect_(other.enable_multiselect_),
      multiselect_allow_joint_(other.multiselect_allow_joint_),
      simultaneous_moves_(other.simultaneous_moves_),
      num_send_pcts_(other.num_send_pcts_),
      grid_width_(other.grid_width_),
      grid_height_(other.grid_height_),
      grid_cells_(other.grid_cells_),
      pair_action_count_(other.pair_action_count_),
      redir_action_count_(other.redir_action_count_),
      pair_policy_size_(other.pair_policy_size_),
      total_num_actions_(other.total_num_actions_),
      obs_channels_(other.obs_channels_),
      grid_square_size_(other.grid_square_size_),
      grid_max_x_(other.grid_max_x_),
      grid_max_y_(other.grid_max_y_),
      tick_seconds_(other.tick_seconds_),
      fleet_speed_(other.fleet_speed_),
      send_ratio_(other.send_ratio_),
      min_send_ships_(other.min_send_ships_),
      home_distance_fraction_(other.home_distance_fraction_),
      neutral_min_cost_(other.neutral_min_cost_),
      neutral_max_cost_(other.neutral_max_cost_),
      neutral_min_production_(other.neutral_min_production_),
      neutral_max_production_(other.neutral_max_production_),
      max_expected_ships_(other.max_expected_ships_),
      max_expected_production_(other.max_expected_production_),
      max_fleet_radius_(other.max_fleet_radius_),
      max_expected_eta_(other.max_expected_eta_),
      bucket_lowers_(other.bucket_lowers_),
      bucket_uppers_(other.bucket_uppers_),
      cached_calib_geom_(other.cached_calib_geom_),
      config_generation_(other.config_generation_),
      sim_state_(other.sim_state_ ? sim_clone(other.sim_state_) : nullptr),
      map_seed_(other.map_seed_),
      episode_half_x_(other.episode_half_x_),
      episode_half_y_(other.episode_half_y_),
      episode_max_steps_(other.episode_max_steps_),
      episode_gamma_(other.episode_gamma_),
      step_count_(other.step_count_),
      next_fleet_id_(other.next_fleet_id_),
      done_(other.done_),
      winner_(other.winner_),
      terminal_score_(other.terminal_score_),
      ignore_timeout_(other.ignore_timeout_),
      has_pending_action_(other.has_pending_action_),
      pending_player_(other.pending_player_),
      pending_action_id_(other.pending_action_id_),
      pending_action_(other.pending_action_),
      pending_has_exact_ratio_(other.pending_has_exact_ratio_),
      pending_src_cell_(other.pending_src_cell_),
      pending_dst_cell_(other.pending_dst_cell_),
      pending_exact_ratio_(other.pending_exact_ratio_),
      pair_legal_mask_(other.pair_legal_mask_),
      cell_min_legal_pct_(other.cell_min_legal_pct_),
      legal_mask_dirty_(other.legal_mask_dirty_)
{
}

GalconEnv::GalconEnv(const GalconEnv& other, bool /*for_search*/, bool copy_legal_mask)
    : BaseEnv<GalconAction>(),
      is_entity_mode_(other.is_entity_mode_),
      max_planets_(other.max_planets_),
      max_fleets_per_side_(other.max_fleets_per_side_),
      entity_tokens_(other.entity_tokens_),
      num_planets_(other.num_planets_),
      min_planets_(other.min_planets_),
      max_planets_gen_(other.max_planets_gen_),
      min_density_(other.min_density_),
      max_density_(other.max_density_),
      min_aspect_ratio_(other.min_aspect_ratio_),
      max_aspect_ratio_(other.max_aspect_ratio_),
      dynamic_horizon_(other.dynamic_horizon_),
      dynamic_gamma_(other.dynamic_gamma_),
      max_episode_steps_(other.max_episode_steps_),
      physics_substeps_(other.physics_substeps_),
      fleet_top_k_(other.fleet_top_k_),
      landing_bucket_mode_(other.landing_bucket_mode_),
      feature_version_(other.feature_version_),
      timeout_margin_base_(other.timeout_margin_base_),
      timeout_reward_(other.timeout_reward_),
      timeout_is_draw_(other.timeout_is_draw_),
      is_g3_rules_(other.is_g3_rules_),
      mcts_fast_spawn_(other.mcts_fast_spawn_),
      active_game_mode_(other.active_game_mode_),
      mode_clock_(other.mode_clock_),
      use_mode_timer_(other.use_mode_timer_),
      enable_fleet_redirection_(other.enable_fleet_redirection_),
      enable_multiselect_(other.enable_multiselect_),
      multiselect_allow_joint_(other.multiselect_allow_joint_),
      simultaneous_moves_(other.simultaneous_moves_),
      num_send_pcts_(other.num_send_pcts_),
      grid_width_(other.grid_width_),
      grid_height_(other.grid_height_),
      grid_cells_(other.grid_cells_),
      pair_action_count_(other.pair_action_count_),
      redir_action_count_(other.redir_action_count_),
      pair_policy_size_(other.pair_policy_size_),
      total_num_actions_(other.total_num_actions_),
      obs_channels_(other.obs_channels_),
      grid_square_size_(other.grid_square_size_),
      grid_max_x_(other.grid_max_x_),
      grid_max_y_(other.grid_max_y_),
      tick_seconds_(other.tick_seconds_),
      fleet_speed_(other.fleet_speed_),
      send_ratio_(other.send_ratio_),
      min_send_ships_(other.min_send_ships_),
      home_distance_fraction_(other.home_distance_fraction_),
      neutral_min_cost_(other.neutral_min_cost_),
      neutral_max_cost_(other.neutral_max_cost_),
      neutral_min_production_(other.neutral_min_production_),
      neutral_max_production_(other.neutral_max_production_),
      max_expected_ships_(other.max_expected_ships_),
      max_expected_production_(other.max_expected_production_),
      max_fleet_radius_(other.max_fleet_radius_),
      max_expected_eta_(other.max_expected_eta_),
      bucket_lowers_(other.bucket_lowers_),
      bucket_uppers_(other.bucket_uppers_),
      cached_calib_geom_(other.cached_calib_geom_),
      config_generation_(other.config_generation_),
      sim_state_(other.sim_state_ ? sim_clone(other.sim_state_) : nullptr),
      map_seed_(other.map_seed_),
      episode_half_x_(other.episode_half_x_),
      episode_half_y_(other.episode_half_y_),
      episode_max_steps_(other.episode_max_steps_),
      episode_gamma_(other.episode_gamma_),
      step_count_(other.step_count_),
      next_fleet_id_(other.next_fleet_id_),
      done_(other.done_),
      winner_(other.winner_),
      terminal_score_(other.terminal_score_),
      ignore_timeout_(other.ignore_timeout_),
      has_pending_action_(other.has_pending_action_),
      pending_player_(other.pending_player_),
      pending_action_id_(other.pending_action_id_),
      pending_action_(other.pending_action_),
      pending_has_exact_ratio_(other.pending_has_exact_ratio_),
      pending_src_cell_(other.pending_src_cell_),
      pending_dst_cell_(other.pending_dst_cell_),
      pending_exact_ratio_(other.pending_exact_ratio_),
      legal_mask_dirty_(copy_legal_mask ? other.legal_mask_dirty_ : true)
{
    turn_ = other.turn_;
    if (mcts_fast_spawn_ && sim_state_) {
        sim_set_use_g3_fleet_spawn(sim_state_, 0);
    }
    if (copy_legal_mask) {
        pair_legal_mask_ = other.pair_legal_mask_;
        cell_min_legal_pct_ = other.cell_min_legal_pct_;
    }
}

GalconEnv GalconEnv::cloneForSearch(const GalconEnv& other, bool copy_legal_mask)
{
    return GalconEnv(other, /*for_search=*/true, copy_legal_mask);
}

void GalconEnv::copyForSearchFrom(const GalconEnv& other, bool copy_legal_mask)
{
    if (this == &other) { return; }
    turn_ = other.turn_;
    if (!actions_.empty()) { actions_.clear(); }
    if (!observations_.empty()) { observations_.clear(); }
    if (config_generation_ != other.config_generation_) {
        is_entity_mode_ = other.is_entity_mode_;
        max_planets_ = other.max_planets_;
        max_fleets_per_side_ = other.max_fleets_per_side_;
        entity_tokens_ = other.entity_tokens_;
        num_planets_ = other.num_planets_;
        min_planets_ = other.min_planets_;
        max_planets_gen_ = other.max_planets_gen_;
        min_density_ = other.min_density_;
        max_density_ = other.max_density_;
        min_aspect_ratio_ = other.min_aspect_ratio_;
        max_aspect_ratio_ = other.max_aspect_ratio_;
        dynamic_horizon_ = other.dynamic_horizon_;
        dynamic_gamma_ = other.dynamic_gamma_;
        max_episode_steps_ = other.max_episode_steps_;
        physics_substeps_ = other.physics_substeps_;
        fleet_top_k_ = other.fleet_top_k_;
        landing_bucket_mode_ = other.landing_bucket_mode_;
        feature_version_ = other.feature_version_;
        timeout_margin_base_ = other.timeout_margin_base_;
        timeout_reward_ = other.timeout_reward_;
        timeout_is_draw_ = other.timeout_is_draw_;
        is_g3_rules_ = other.is_g3_rules_;
        mcts_fast_spawn_ = other.mcts_fast_spawn_;
        mode_clock_ = other.mode_clock_;
        use_mode_timer_ = other.use_mode_timer_;
        enable_fleet_redirection_ = other.enable_fleet_redirection_;
        enable_multiselect_ = other.enable_multiselect_;
        multiselect_allow_joint_ = other.multiselect_allow_joint_;
        simultaneous_moves_ = other.simultaneous_moves_;
        num_send_pcts_ = other.num_send_pcts_;
        grid_width_ = other.grid_width_;
        grid_height_ = other.grid_height_;
        grid_cells_ = other.grid_cells_;
        pair_action_count_ = other.pair_action_count_;
        redir_action_count_ = other.redir_action_count_;
        pair_policy_size_ = other.pair_policy_size_;
        total_num_actions_ = other.total_num_actions_;
        obs_channels_ = other.obs_channels_;
        grid_square_size_ = other.grid_square_size_;
        grid_max_x_ = other.grid_max_x_;
        grid_max_y_ = other.grid_max_y_;
        tick_seconds_ = other.tick_seconds_;
        fleet_speed_ = other.fleet_speed_;
        send_ratio_ = other.send_ratio_;
        min_send_ships_ = other.min_send_ships_;
        home_distance_fraction_ = other.home_distance_fraction_;
        neutral_min_cost_ = other.neutral_min_cost_;
        neutral_max_cost_ = other.neutral_max_cost_;
        neutral_min_production_ = other.neutral_min_production_;
        neutral_max_production_ = other.neutral_max_production_;
        max_expected_ships_ = other.max_expected_ships_;
        max_expected_production_ = other.max_expected_production_;
        max_fleet_radius_ = other.max_fleet_radius_;
        max_expected_eta_ = other.max_expected_eta_;
        bucket_lowers_ = other.bucket_lowers_;
        bucket_uppers_ = other.bucket_uppers_;
        config_generation_ = other.config_generation_;
    }
    active_game_mode_ = other.active_game_mode_;
    if (cached_calib_geom_.get() != other.cached_calib_geom_.get()) {
        cached_calib_geom_ = other.cached_calib_geom_;
    }
    if (other.sim_state_) {
        if (sim_state_) {
            sim_copy_into(other.sim_state_, sim_state_);
        } else {
            sim_state_ = sim_clone(other.sim_state_);
        }
        if (mcts_fast_spawn_) {
            sim_set_use_g3_fleet_spawn(sim_state_, 0);
        }
    } else if (sim_state_) {
        sim_destroy(sim_state_);
        sim_state_ = nullptr;
    }
    map_seed_ = other.map_seed_;
    episode_half_x_ = other.episode_half_x_;
    episode_half_y_ = other.episode_half_y_;
    episode_max_steps_ = other.episode_max_steps_;
    episode_gamma_ = other.episode_gamma_;
    step_count_ = other.step_count_;
    next_fleet_id_ = other.next_fleet_id_;
    done_ = other.done_;
    winner_ = other.winner_;
    terminal_score_ = other.terminal_score_;
    ignore_timeout_ = other.ignore_timeout_;
    has_pending_action_ = other.has_pending_action_;
    pending_player_ = other.pending_player_;
    pending_action_id_ = other.pending_action_id_;
    pending_action_ = other.pending_action_;
    pending_has_exact_ratio_ = other.pending_has_exact_ratio_;
    pending_src_cell_ = other.pending_src_cell_;
    pending_dst_cell_ = other.pending_dst_cell_;
    pending_exact_ratio_ = other.pending_exact_ratio_;
    if (copy_legal_mask) {
        pair_legal_mask_ = other.pair_legal_mask_;
        cell_min_legal_pct_ = other.cell_min_legal_pct_;
        legal_mask_dirty_ = other.legal_mask_dirty_;
    } else {
        legal_mask_dirty_ = true;
    }
}

bool GalconEnv::isSimStateCacheProfileEnabled()
{
    static const bool enabled = []() {
        const char* v = std::getenv("MINIZERO_PROFILE_SIMSTATE_CACHE");
        const bool on = (v != nullptr && v[0] != '\0' && v[0] != '0');
        if (on) { std::atexit(&GalconEnv::dumpSimStateCacheProfile); }
        return on;
    }();
    return enabled;
}

void GalconEnv::recordSimStateCacheLookup(bool hit, uint64_t restore_ns, uint64_t replay_plies, uint64_t skipped_plies)
{
    auto& c = getSimStateCacheProfile();
    if (hit) {
        c.cache_hits.fetch_add(1, std::memory_order_relaxed);
        c.cache_restore_ns.fetch_add(restore_ns, std::memory_order_relaxed);
    } else {
        c.cache_misses.fetch_add(1, std::memory_order_relaxed);
    }
    c.replay_plies.fetch_add(replay_plies, std::memory_order_relaxed);
    c.skipped_plies.fetch_add(skipped_plies, std::memory_order_relaxed);
}

void GalconEnv::recordSimStateCacheSave(uint64_t save_ns, uint64_t bytes, uint64_t arena_bytes)
{
    auto& c = getSimStateCacheProfile();
    c.cache_saves.fetch_add(1, std::memory_order_relaxed);
    c.cache_save_ns.fetch_add(save_ns, std::memory_order_relaxed);
    c.cache_saved_bytes.fetch_add(bytes, std::memory_order_relaxed);
    uint64_t cur = c.peak_arena_bytes.load(std::memory_order_relaxed);
    while (arena_bytes > cur && !c.peak_arena_bytes.compare_exchange_weak(cur, arena_bytes, std::memory_order_relaxed)) {}
}

void GalconEnv::dumpSimStateCacheProfile()
{
    auto& c = getSimStateCacheProfile();
    if (c.dumped.exchange(true, std::memory_order_relaxed)) { return; }
    const uint64_t steps = c.sim_step_calls.load(std::memory_order_relaxed);
    const double step_ms = static_cast<double>(c.sim_step_ns.load(std::memory_order_relaxed)) * 1e-6;
    const uint64_t hits = c.cache_hits.load(std::memory_order_relaxed);
    const uint64_t misses = c.cache_misses.load(std::memory_order_relaxed);
    const uint64_t saves = c.cache_saves.load(std::memory_order_relaxed);
    const double save_ms = static_cast<double>(c.cache_save_ns.load(std::memory_order_relaxed)) * 1e-6;
    const double restore_ms = static_cast<double>(c.cache_restore_ns.load(std::memory_order_relaxed)) * 1e-6;
    const uint64_t saved_bytes = c.cache_saved_bytes.load(std::memory_order_relaxed);
    const uint64_t rep_plies = c.replay_plies.load(std::memory_order_relaxed);
    const uint64_t skip_plies = c.skipped_plies.load(std::memory_order_relaxed);
    const uint64_t peak_arena = c.peak_arena_bytes.load(std::memory_order_relaxed);
    const double avg_bytes = (saves > 0) ? (static_cast<double>(saved_bytes) / static_cast<double>(saves)) : 0.0;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "[SIMSTATE_CACHE_PROFILE] sim_step_calls=" << steps
        << " sim_step_ms=" << step_ms
        << " cache_hits=" << hits
        << " cache_misses=" << misses
        << " cache_saves=" << saves
        << " avg_snap_bytes=" << std::setprecision(1) << avg_bytes
        << " peak_actor_arena_bytes=" << peak_arena
        << " save_ms=" << std::setprecision(2) << save_ms
        << " restore_ms=" << restore_ms
        << " replay_plies=" << rep_plies
        << " skipped_plies=" << skip_plies << "\n";
    std::fputs(oss.str().c_str(), stderr);
    std::fflush(stderr);
}

size_t GalconEnv::compactSearchStateSize() const
{
    if (!sim_state_ || has_pending_action_) { return 0; }
    const int32_t sim_sz = sim_compact_size(sim_state_);
    if (sim_sz <= 0) { return 0; }
    return sizeof(GalconEnvCompactHeader) + static_cast<size_t>(sim_sz);
}

size_t GalconEnv::saveCompactSearchState(uint8_t* dst, size_t cap) const
{
    assert(sim_state_ != nullptr);
    assert(!has_pending_action_);
    if (!sim_state_ || has_pending_action_ || !dst || cap < sizeof(GalconEnvCompactHeader)) { return 0; }
    GalconEnvCompactHeader hdr;
    hdr.magic = kGalconEnvCompactMagic;
    hdr.step_count = static_cast<int32_t>(step_count_);
    hdr.next_fleet_id = next_fleet_id_;
    hdr.winner = static_cast<int32_t>(winner_);
    hdr.terminal_score = terminal_score_;
    hdr.turn = static_cast<uint8_t>(turn_);
    hdr.done = done_ ? 1u : 0u;
    hdr.reserved = 0u;
    std::memcpy(dst, &hdr, sizeof(hdr));
    const size_t rem_cap = cap - sizeof(hdr);
    const int32_t sim_cap = static_cast<int32_t>(std::min<size_t>(rem_cap, static_cast<size_t>(std::numeric_limits<int32_t>::max())));
    const int32_t sim_written = sim_save_compact(sim_state_, dst + sizeof(hdr), sim_cap);
    if (sim_written <= 0) { return 0; }
    return sizeof(hdr) + static_cast<size_t>(sim_written);
}

bool GalconEnv::restoreCompactSearchState(const uint8_t* src, size_t len)
{
    assert(sim_state_ != nullptr);
    if (!sim_state_ || !src || len <= sizeof(GalconEnvCompactHeader)) { return false; }
    GalconEnvCompactHeader hdr;
    std::memcpy(&hdr, src, sizeof(hdr));
    if (hdr.magic != kGalconEnvCompactMagic) { return false; }
    if (hdr.step_count < 0 || hdr.done > 1u) { return false; }
    if (hdr.turn != static_cast<uint8_t>(Player::kPlayer1) && hdr.turn != static_cast<uint8_t>(Player::kPlayer2)) { return false; }
    if (hdr.winner < static_cast<int32_t>(Player::kPlayerNone) || hdr.winner > static_cast<int32_t>(Player::kPlayer2)) { return false; }
    const size_t rem_len = len - sizeof(hdr);
    if (rem_len > static_cast<size_t>(std::numeric_limits<int32_t>::max())) { return false; }
    const int32_t sim_len = static_cast<int32_t>(rem_len);
    const int32_t sim_read = sim_load_compact(sim_state_, src + sizeof(hdr), sim_len);
    if (sim_read != sim_len) { return false; }
    step_count_ = static_cast<int>(hdr.step_count);
    next_fleet_id_ = hdr.next_fleet_id;
    winner_ = static_cast<Player>(hdr.winner);
    terminal_score_ = hdr.terminal_score;
    turn_ = static_cast<Player>(hdr.turn);
    done_ = (hdr.done != 0u);
    clearPendingAction();
    legal_mask_dirty_ = true;
    return true;
}

GalconEnv& GalconEnv::operator=(const GalconEnv& other)
{
    if (this == &other) { return *this; }
    BaseEnv<GalconAction>::operator=(other);
    is_entity_mode_ = other.is_entity_mode_;
    max_planets_ = other.max_planets_;
    max_fleets_per_side_ = other.max_fleets_per_side_;
    entity_tokens_ = other.entity_tokens_;
    num_planets_ = other.num_planets_;
    min_planets_ = other.min_planets_;
    max_planets_gen_ = other.max_planets_gen_;
    min_density_ = other.min_density_;
    max_density_ = other.max_density_;
    min_aspect_ratio_ = other.min_aspect_ratio_;
    max_aspect_ratio_ = other.max_aspect_ratio_;
    dynamic_horizon_ = other.dynamic_horizon_;
    dynamic_gamma_ = other.dynamic_gamma_;
    max_episode_steps_ = other.max_episode_steps_;
    physics_substeps_ = other.physics_substeps_;
    fleet_top_k_ = other.fleet_top_k_;
    landing_bucket_mode_ = other.landing_bucket_mode_;
    feature_version_ = other.feature_version_;
    timeout_margin_base_ = other.timeout_margin_base_;
    timeout_reward_ = other.timeout_reward_;
    timeout_is_draw_ = other.timeout_is_draw_;
    is_g3_rules_ = other.is_g3_rules_;
    mcts_fast_spawn_ = other.mcts_fast_spawn_;
    game_mode_pool_ = other.game_mode_pool_;
    active_game_mode_ = other.active_game_mode_;
    map_generator_ = other.map_generator_;
    mode_clock_ = other.mode_clock_;
    use_mode_timer_ = other.use_mode_timer_;
    enable_fleet_redirection_ = other.enable_fleet_redirection_;
    enable_multiselect_ = other.enable_multiselect_;
    multiselect_allow_joint_ = other.multiselect_allow_joint_;
    simultaneous_moves_ = other.simultaneous_moves_;
    num_send_pcts_ = other.num_send_pcts_;
    grid_width_ = other.grid_width_;
    grid_height_ = other.grid_height_;
    grid_cells_ = other.grid_cells_;
    pair_action_count_ = other.pair_action_count_;
    redir_action_count_ = other.redir_action_count_;
    pair_policy_size_ = other.pair_policy_size_;
    total_num_actions_ = other.total_num_actions_;
    obs_channels_ = other.obs_channels_;
    grid_square_size_ = other.grid_square_size_;
    grid_max_x_ = other.grid_max_x_;
    grid_max_y_ = other.grid_max_y_;
    tick_seconds_ = other.tick_seconds_;
    fleet_speed_ = other.fleet_speed_;
    send_ratio_ = other.send_ratio_;
    min_send_ships_ = other.min_send_ships_;
    home_distance_fraction_ = other.home_distance_fraction_;
    neutral_min_cost_ = other.neutral_min_cost_;
    neutral_max_cost_ = other.neutral_max_cost_;
    neutral_min_production_ = other.neutral_min_production_;
    neutral_max_production_ = other.neutral_max_production_;
    max_expected_ships_ = other.max_expected_ships_;
    max_expected_production_ = other.max_expected_production_;
    max_fleet_radius_ = other.max_fleet_radius_;
    max_expected_eta_ = other.max_expected_eta_;
    bucket_lowers_ = other.bucket_lowers_;
    bucket_uppers_ = other.bucket_uppers_;
    cached_calib_geom_ = other.cached_calib_geom_;
    config_generation_ = other.config_generation_;
    if (other.sim_state_) {
        if (sim_state_) {
            sim_copy_into(other.sim_state_, sim_state_);
        } else {
            sim_state_ = sim_clone(other.sim_state_);
        }
    } else if (sim_state_) {
        sim_destroy(sim_state_);
        sim_state_ = nullptr;
    }
    map_seed_ = other.map_seed_;
    episode_half_x_ = other.episode_half_x_;
    episode_half_y_ = other.episode_half_y_;
    episode_max_steps_ = other.episode_max_steps_;
    episode_gamma_ = other.episode_gamma_;
    step_count_ = other.step_count_;
    next_fleet_id_ = other.next_fleet_id_;
    done_ = other.done_;
    winner_ = other.winner_;
    terminal_score_ = other.terminal_score_;
    ignore_timeout_ = other.ignore_timeout_;
    has_pending_action_ = other.has_pending_action_;
    pending_player_ = other.pending_player_;
    pending_action_id_ = other.pending_action_id_;
    pending_action_ = other.pending_action_;
    pending_has_exact_ratio_ = other.pending_has_exact_ratio_;
    pending_src_cell_ = other.pending_src_cell_;
    pending_dst_cell_ = other.pending_dst_cell_;
    pending_exact_ratio_ = other.pending_exact_ratio_;
    pair_legal_mask_ = other.pair_legal_mask_;
    cell_min_legal_pct_ = other.cell_min_legal_pct_;
    legal_mask_dirty_ = other.legal_mask_dirty_;
    return *this;
}

GalconEnv::GalconEnv(GalconEnv&& other) noexcept
    : BaseEnv<GalconAction>(std::move(other)),
      is_entity_mode_(other.is_entity_mode_),
      max_planets_(other.max_planets_),
      max_fleets_per_side_(other.max_fleets_per_side_),
      entity_tokens_(other.entity_tokens_),
      num_planets_(other.num_planets_),
      min_planets_(other.min_planets_),
      max_planets_gen_(other.max_planets_gen_),
      min_density_(other.min_density_),
      max_density_(other.max_density_),
      min_aspect_ratio_(other.min_aspect_ratio_),
      max_aspect_ratio_(other.max_aspect_ratio_),
      dynamic_horizon_(other.dynamic_horizon_),
      dynamic_gamma_(other.dynamic_gamma_),
      max_episode_steps_(other.max_episode_steps_),
      physics_substeps_(other.physics_substeps_),
      fleet_top_k_(other.fleet_top_k_),
      landing_bucket_mode_(other.landing_bucket_mode_),
      feature_version_(other.feature_version_),
      timeout_margin_base_(other.timeout_margin_base_),
      timeout_reward_(other.timeout_reward_),
      timeout_is_draw_(other.timeout_is_draw_),
      is_g3_rules_(other.is_g3_rules_),
      mcts_fast_spawn_(other.mcts_fast_spawn_),
      game_mode_pool_(std::move(other.game_mode_pool_)),
      active_game_mode_(other.active_game_mode_),
      map_generator_(std::move(other.map_generator_)),
      mode_clock_(other.mode_clock_),
      use_mode_timer_(other.use_mode_timer_),
      enable_fleet_redirection_(other.enable_fleet_redirection_),
      enable_multiselect_(other.enable_multiselect_),
      multiselect_allow_joint_(other.multiselect_allow_joint_),
      simultaneous_moves_(other.simultaneous_moves_),
      num_send_pcts_(other.num_send_pcts_),
      grid_width_(other.grid_width_),
      grid_height_(other.grid_height_),
      grid_cells_(other.grid_cells_),
      pair_action_count_(other.pair_action_count_),
      redir_action_count_(other.redir_action_count_),
      pair_policy_size_(other.pair_policy_size_),
      total_num_actions_(other.total_num_actions_),
      obs_channels_(other.obs_channels_),
      grid_square_size_(other.grid_square_size_),
      grid_max_x_(other.grid_max_x_),
      grid_max_y_(other.grid_max_y_),
      tick_seconds_(other.tick_seconds_),
      fleet_speed_(other.fleet_speed_),
      send_ratio_(other.send_ratio_),
      min_send_ships_(other.min_send_ships_),
      home_distance_fraction_(other.home_distance_fraction_),
      neutral_min_cost_(other.neutral_min_cost_),
      neutral_max_cost_(other.neutral_max_cost_),
      neutral_min_production_(other.neutral_min_production_),
      neutral_max_production_(other.neutral_max_production_),
      max_expected_ships_(other.max_expected_ships_),
      max_expected_production_(other.max_expected_production_),
      max_fleet_radius_(other.max_fleet_radius_),
      max_expected_eta_(other.max_expected_eta_),
      bucket_lowers_(std::move(other.bucket_lowers_)),
      bucket_uppers_(std::move(other.bucket_uppers_)),
      cached_calib_geom_(std::move(other.cached_calib_geom_)),
      config_generation_(other.config_generation_),
      sim_state_(other.sim_state_),
      map_seed_(other.map_seed_),
      episode_half_x_(other.episode_half_x_),
      episode_half_y_(other.episode_half_y_),
      episode_max_steps_(other.episode_max_steps_),
      episode_gamma_(other.episode_gamma_),
      step_count_(other.step_count_),
      next_fleet_id_(other.next_fleet_id_),
      done_(other.done_),
      winner_(other.winner_),
      terminal_score_(other.terminal_score_),
      ignore_timeout_(other.ignore_timeout_),
      has_pending_action_(other.has_pending_action_),
      pending_player_(other.pending_player_),
      pending_action_id_(other.pending_action_id_),
      pending_action_(other.pending_action_),
      pending_has_exact_ratio_(other.pending_has_exact_ratio_),
      pending_src_cell_(other.pending_src_cell_),
      pending_dst_cell_(other.pending_dst_cell_),
      pending_exact_ratio_(other.pending_exact_ratio_),
      pair_legal_mask_(std::move(other.pair_legal_mask_)),
      cell_min_legal_pct_(std::move(other.cell_min_legal_pct_)),
      legal_mask_dirty_(other.legal_mask_dirty_)
{
    other.sim_state_ = nullptr;
}

GalconEnv& GalconEnv::operator=(GalconEnv&& other) noexcept
{
    if (this == &other) { return *this; }
    if (sim_state_) { sim_destroy(sim_state_); }
    BaseEnv<GalconAction>::operator=(std::move(other));
    is_entity_mode_ = other.is_entity_mode_;
    max_planets_ = other.max_planets_;
    max_fleets_per_side_ = other.max_fleets_per_side_;
    entity_tokens_ = other.entity_tokens_;
    num_planets_ = other.num_planets_;
    min_planets_ = other.min_planets_;
    max_planets_gen_ = other.max_planets_gen_;
    min_density_ = other.min_density_;
    max_density_ = other.max_density_;
    min_aspect_ratio_ = other.min_aspect_ratio_;
    max_aspect_ratio_ = other.max_aspect_ratio_;
    dynamic_horizon_ = other.dynamic_horizon_;
    dynamic_gamma_ = other.dynamic_gamma_;
    max_episode_steps_ = other.max_episode_steps_;
    physics_substeps_ = other.physics_substeps_;
    fleet_top_k_ = other.fleet_top_k_;
    landing_bucket_mode_ = other.landing_bucket_mode_;
    feature_version_ = other.feature_version_;
    timeout_margin_base_ = other.timeout_margin_base_;
    timeout_reward_ = other.timeout_reward_;
    timeout_is_draw_ = other.timeout_is_draw_;
    is_g3_rules_ = other.is_g3_rules_;
    mcts_fast_spawn_ = other.mcts_fast_spawn_;
    game_mode_pool_ = std::move(other.game_mode_pool_);
    active_game_mode_ = other.active_game_mode_;
    map_generator_ = std::move(other.map_generator_);
    mode_clock_ = other.mode_clock_;
    use_mode_timer_ = other.use_mode_timer_;
    enable_fleet_redirection_ = other.enable_fleet_redirection_;
    enable_multiselect_ = other.enable_multiselect_;
    multiselect_allow_joint_ = other.multiselect_allow_joint_;
    simultaneous_moves_ = other.simultaneous_moves_;
    num_send_pcts_ = other.num_send_pcts_;
    grid_width_ = other.grid_width_;
    grid_height_ = other.grid_height_;
    grid_cells_ = other.grid_cells_;
    pair_action_count_ = other.pair_action_count_;
    redir_action_count_ = other.redir_action_count_;
    pair_policy_size_ = other.pair_policy_size_;
    total_num_actions_ = other.total_num_actions_;
    obs_channels_ = other.obs_channels_;
    grid_square_size_ = other.grid_square_size_;
    grid_max_x_ = other.grid_max_x_;
    grid_max_y_ = other.grid_max_y_;
    tick_seconds_ = other.tick_seconds_;
    fleet_speed_ = other.fleet_speed_;
    send_ratio_ = other.send_ratio_;
    min_send_ships_ = other.min_send_ships_;
    home_distance_fraction_ = other.home_distance_fraction_;
    neutral_min_cost_ = other.neutral_min_cost_;
    neutral_max_cost_ = other.neutral_max_cost_;
    neutral_min_production_ = other.neutral_min_production_;
    neutral_max_production_ = other.neutral_max_production_;
    max_expected_ships_ = other.max_expected_ships_;
    max_expected_production_ = other.max_expected_production_;
    max_fleet_radius_ = other.max_fleet_radius_;
    max_expected_eta_ = other.max_expected_eta_;
    bucket_lowers_ = std::move(other.bucket_lowers_);
    bucket_uppers_ = std::move(other.bucket_uppers_);
    cached_calib_geom_ = std::move(other.cached_calib_geom_);
    config_generation_ = other.config_generation_;
    sim_state_ = other.sim_state_;
    other.sim_state_ = nullptr;
    map_seed_ = other.map_seed_;
    episode_half_x_ = other.episode_half_x_;
    episode_half_y_ = other.episode_half_y_;
    episode_max_steps_ = other.episode_max_steps_;
    episode_gamma_ = other.episode_gamma_;
    step_count_ = other.step_count_;
    next_fleet_id_ = other.next_fleet_id_;
    done_ = other.done_;
    winner_ = other.winner_;
    terminal_score_ = other.terminal_score_;
    ignore_timeout_ = other.ignore_timeout_;
    has_pending_action_ = other.has_pending_action_;
    pending_player_ = other.pending_player_;
    pending_action_id_ = other.pending_action_id_;
    pending_action_ = other.pending_action_;
    pending_has_exact_ratio_ = other.pending_has_exact_ratio_;
    pending_src_cell_ = other.pending_src_cell_;
    pending_dst_cell_ = other.pending_dst_cell_;
    pending_exact_ratio_ = other.pending_exact_ratio_;
    pair_legal_mask_ = std::move(other.pair_legal_mask_);
    cell_min_legal_pct_ = std::move(other.cell_min_legal_pct_);
    legal_mask_dirty_ = other.legal_mask_dirty_;
    return *this;
}

GalconEnv::~GalconEnv()
{
    if (sim_state_) {
        sim_destroy(sim_state_);
        sim_state_ = nullptr;
    }
}

void GalconEnv::resolveEpisodeMapSpec(uint32_t seed, int& out_num_planets, double& out_half_x, double& out_half_y, double& out_neutral_max_cost) const
{
    out_num_planets = num_planets_;
    out_half_x = grid_max_x_;
    out_half_y = grid_max_y_;
    out_neutral_max_cost = neutral_max_cost_;

    const bool var_planets = (min_planets_ > 0 && max_planets_gen_ > min_planets_);
    const bool var_density = (min_density_ > 0.0 && max_density_ >= min_density_);
    const bool var_aspect = (min_aspect_ratio_ > 0.0 && max_aspect_ratio_ >= min_aspect_ratio_);
    if (!var_planets && !var_density && !var_aspect) { return; }

    std::mt19937 spec_rng(seed ^ 0x9E3779B9u);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    if (var_planets) {
        const int lo = std::max(2, (min_planets_ / 2) * 2);
        const int hi = std::max(lo, std::min(max_planets_, (max_planets_gen_ / 2) * 2));
        const double log_p = std::log(static_cast<double>(lo)) + u01(spec_rng) * (std::log(static_cast<double>(hi)) - std::log(static_cast<double>(lo)));
        int sampled = static_cast<int>(std::llround(std::exp(log_p) / 2.0)) * 2;
        out_num_planets = std::max(lo, std::min(hi, sampled));
    }

    if (var_density || var_aspect || var_planets) {
        const double density = var_density
            ? (min_density_ + (max_density_ - min_density_) * u01(spec_rng))
            : 9800.0;
        double ar = var_aspect
            ? (min_aspect_ratio_ + (max_aspect_ratio_ - min_aspect_ratio_) * u01(spec_rng))
            : 1.5;
        if (u01(spec_rng) < 0.5) {
            ar = 1.0 / std::max(1e-3, ar);
        }
        const double area = density * static_cast<double>(out_num_planets);
        const double width = std::max(200.0, std::sqrt(area * ar));
        const double height = std::max(200.0, std::sqrt(area / ar));
        out_half_x = 0.5 * width;
        out_half_y = 0.5 * height;
    }

    if (var_planets && neutral_max_cost_ > 10.0) {
        const double u_cost = u01(spec_rng);
        if (out_num_planets <= 8) {
            // Mix 6p-style light neutrals (0..10) and fuller G2 neutrals (0..45)
            out_neutral_max_cost = (u_cost < 0.5) ? 10.0 : (10.0 + (neutral_max_cost_ - 10.0) * u01(spec_rng));
        } else {
            // Standard G2 0..45 neutrals on larger maps with occasional lighter maps
            out_neutral_max_cost = (u_cost < 0.85) ? neutral_max_cost_ : (10.0 + (neutral_max_cost_ - 10.0) * u01(spec_rng));
        }
    }
}

int32_t GalconEnv::resolveGameModeForSeed(uint32_t seed) const
{
    if (game_mode_pool_.empty()) { return SIM_MODE_CLASSIC; }
    if (game_mode_pool_.size() == 1) { return game_mode_pool_[0]; }
    std::mt19937 mode_rng(seed ^ 0x517cc1b7u);
    return game_mode_pool_[static_cast<size_t>(mode_rng() % static_cast<uint32_t>(game_mode_pool_.size()))];
}

double GalconEnv::computeSendShips(double ships, double ratio) const
{
    const double clamped = std::max(0.0, std::min(1.0, ratio));
    const double scaled = ships * clamped;
    const double raw = (ships < scaled) ? ships : scaled;
    return is_g3_rules_ ? raw : std::floor(raw);
}

bool GalconEnv::canSendPair(
    int32_t cur_player,
    int32_t src_idx,
    int32_t dst_idx,
    const int32_t* p_owner,
    const int32_t* p_flags,
    const double* p_region,
    const int32_t* player_team) const
{
    if (src_idx == dst_idx) { return false; }
    if (p_owner[src_idx] != cur_player) { return false; }
    if (p_region[src_idx] != p_region[dst_idx]) { return false; }
    if ((p_flags[dst_idx] & SIM_FLAG_NO_ENEMY_TARGET) != 0) {
        const int32_t src_team = (cur_player > 0 && cur_player < SIM_MAX_PLAYERS) ? player_team[cur_player] : cur_player;
        const int32_t dst_own = p_owner[dst_idx];
        const int32_t dst_team = (dst_own > 0 && dst_own < SIM_MAX_PLAYERS) ? player_team[dst_own] : dst_own;
        if (src_team != dst_team) { return false; }
    }
    return true;
}

bool GalconEnv::canRedirectTo(
    int32_t cur_player,
    double fl_region_val,
    int32_t fl_tgt_idx,
    int32_t dst_idx,
    const int32_t* p_owner,
    const int32_t* p_flags,
    const double* p_region,
    const int32_t* player_team) const
{
    if (fl_tgt_idx == dst_idx) { return false; }
    if (fl_region_val != p_region[dst_idx]) { return false; }
    if ((p_flags[dst_idx] & SIM_FLAG_NO_ENEMY_TARGET) != 0) {
        const int32_t src_team = (cur_player > 0 && cur_player < SIM_MAX_PLAYERS) ? player_team[cur_player] : cur_player;
        const int32_t dst_own = p_owner[dst_idx];
        const int32_t dst_team = (dst_own > 0 && dst_own < SIM_MAX_PLAYERS) ? player_team[dst_own] : dst_own;
        if (src_team != dst_team) { return false; }
    }
    return true;
}

void GalconEnv::generateAndSettleMap(uint32_t seed, int32_t game_mode, std::vector<GalconPlanetInit>& out_planets, double& out_half_x, double& out_half_y) const
{
    const bool use_legacy = (map_generator_ == "legacy") ||
                            (!is_g3_rules_ && game_mode == SIM_MODE_CLASSIC && map_generator_ == "auto");
    if (!use_legacy) {
        int ep_num_planets = num_planets_;
        double dummy_hx = grid_max_x_;
        double dummy_hy = grid_max_y_;
        double dummy_cost = neutral_max_cost_;
        if (min_planets_ > 0 && max_planets_gen_ > min_planets_) {
            resolveEpisodeMapSpec(seed, ep_num_planets, dummy_hx, dummy_hy, dummy_cost);
        }
        const int cap_limit = std::min(max_planets_, 64);
        const int hill_extra = (game_mode == SIM_MODE_ZAP || game_mode == SIM_MODE_KING) ? 1 : 0;
        int gen_planets = ep_num_planets;
        if (gen_planets > 0) {
            gen_planets = std::max(2, std::min(gen_planets, cap_limit - hill_extra));
        }

        g3_mapgen::MapStyle style_override = g3_mapgen::MapStyle::Asymmetric;
        const bool has_style_override = (map_generator_ != "auto") && parseMapStyleOverride(map_generator_, style_override);

        out_planets.clear();
        if (has_style_override) {
            auto gmap = generateG3ModeMapWithStyle(
                game_mode, static_cast<uint64_t>(seed), kGalconNumPlayer, gen_planets, style_override);
            const size_t np = gmap.planets.size();
            assert(np > 0 && np <= 64);
            out_planets.reserve(np);
            for (size_t i = 0; i < np; ++i) {
                const auto& pl = gmap.planets[i];
                out_planets.push_back({
                    pl.id,
                    pl.owner,
                    pl.ships,
                    pl.x,
                    pl.y,
                    pl.production,
                    pl.radius,
                    gmap.flags[i],
                    gmap.regions[i],
                });
            }
            out_half_x = 0.5 * gmap.bounds.w;
            out_half_y = 0.5 * gmap.bounds.h;
        } else {
            int32_t out_id[64], out_owner[64], out_flags[64];
            double out_ships[64], out_x[64], out_y[64], out_prod[64], out_radius[64], out_region[64];
            double bounds_xywh[4] = {0.0, 0.0, 2.0 * grid_max_x_, 2.0 * grid_max_y_};
            int32_t hill_idx = -1;
            const int32_t np = sim_generate_g3_map(
                game_mode,
                static_cast<uint64_t>(seed),
                kGalconNumPlayer,
                gen_planets,
                1 /* centered */,
                nullptr,
                64,
                out_id,
                out_owner,
                out_ships,
                out_x,
                out_y,
                out_prod,
                out_radius,
                out_flags,
                out_region,
                bounds_xywh,
                &hill_idx,
                nullptr);
            assert(np > 0 && np <= 64);
            out_planets.reserve(static_cast<size_t>(np));
            for (int32_t i = 0; i < np; ++i) {
                out_planets.push_back({
                    out_id[i],
                    out_owner[i],
                    out_ships[i],
                    out_x[i],
                    out_y[i],
                    out_prod[i],
                    out_radius[i],
                    out_flags[i],
                    out_region[i],
                });
            }
            out_half_x = 0.5 * bounds_xywh[2];
            out_half_y = 0.5 * bounds_xywh[3];
        }
        return;
    }

    int ep_num_planets = num_planets_;
    double ep_neutral_max_cost = neutral_max_cost_;
    resolveEpisodeMapSpec(seed, ep_num_planets, out_half_x, out_half_y, ep_neutral_max_cost);
    assert(ep_num_planets >= 2 && ep_num_planets % 2 == 0);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    const double angle = u01(rng) * 2.0 * kPi;
    const double home_x = out_half_x * home_distance_fraction_ * std::cos(angle);
    const double home_y = out_half_y * home_distance_fraction_ * std::sin(angle);
    const double home_rad = is_g3_rules_ ? g3PlanetRadius(100.0) : 24.0;

    out_planets.clear();
    out_planets.reserve(static_cast<size_t>(ep_num_planets));
    out_planets.push_back({0, 1, 100.0, home_x, home_y, 100.0, home_rad});
    out_planets.push_back({1, 2, 100.0, -home_x, -home_y, 100.0, home_rad});

    const int neutral_pairs = (ep_num_planets - 2) / 2;
    int32_t next_id = 2;
    for (int k = 0; k < neutral_pairs; ++k) {
        const double x = -out_half_x + (2.0 * out_half_x) * u01(rng);
        const double y = -out_half_y + (2.0 * out_half_y) * u01(rng);
        const double ships = neutral_min_cost_ + (ep_neutral_max_cost - neutral_min_cost_) * u01(rng);
        const double prod = neutral_min_production_ + (neutral_max_production_ - neutral_min_production_) * u01(rng);
        const double rad = is_g3_rules_ ? g3PlanetRadius(prod) : g2PlanetRadius(prod);
        out_planets.push_back({next_id++, 0, ships, x, y, prod, rad});
        out_planets.push_back({next_id++, 0, ships, -x, -y, prod, rad});
    }

    // Settle planets symmetrically to guarantee min surface gap (2 * planets_settle_padding)
    const double min_gap = 2.0 * kPlanetsSettlePadding;
    std::mt19937 settle_rng(seed);
    const size_t n = out_planets.size();

    for (size_t i = 0; i < n; i += 2) {
        auto& p = out_planets[i];
        const double margin = p.radius + kShipRadius;
        p.x = std::max(-out_half_x + margin, std::min(out_half_x - margin, p.x));
        p.y = std::max(-out_half_y + margin, std::min(out_half_y - margin, p.y));
        out_planets[i + 1].x = -p.x;
        out_planets[i + 1].y = -p.y;
    }

    std::vector<double> disp_x(n, 0.0);
    std::vector<double> disp_y(n, 0.0);
    for (int attempt = 0; attempt < kMaxSettleAttempts; ++attempt) {
        bool moved = false;
        for (size_t i = 0; i < n; i += 2) {
            double dx_total = 0.0;
            double dy_total = 0.0;
            const auto& p_i = out_planets[i];
            for (size_t j = 0; j < n; ++j) {
                if (j == i) { continue; }
                const auto& p_j = out_planets[j];
                const double dx = p_i.x - p_j.x;
                const double dy = p_i.y - p_j.y;
                const double dist = std::hypot(dx, dy);
                const double min_dist = p_i.radius + p_j.radius + min_gap;
                if (dist < min_dist) {
                    const double overlap = min_dist - dist;
                    double ux = 1.0, uy = 0.0;
                    if (dist < 1e-4) {
                        const double rand_ang = u01(settle_rng) * 2.0 * kPi;
                        ux = std::cos(rand_ang);
                        uy = std::sin(rand_ang);
                    } else {
                        ux = dx / dist;
                        uy = dy / dist;
                    }
                    const double step = 0.5 * overlap + 0.01;
                    dx_total += ux * step;
                    dy_total += uy * step;
                    moved = true;
                }
            }
            disp_x[i] = dx_total;
            disp_y[i] = dy_total;
        }
        if (!moved) { break; }
        for (size_t i = 0; i < n; i += 2) {
            auto& p = out_planets[i];
            p.x += disp_x[i];
            p.y += disp_y[i];
            const double margin = p.radius + kShipRadius;
            p.x = std::max(-out_half_x + margin, std::min(out_half_x - margin, p.x));
            p.y = std::max(-out_half_y + margin, std::min(out_half_y - margin, p.y));
            out_planets[i + 1].x = -p.x;
            out_planets[i + 1].y = -p.y;
        }
    }
}

void GalconEnv::reset()
{
    uint32_t seed = 0;
    if (config::env_galcon_map_seed >= 0) {
        seed = static_cast<uint32_t>(config::env_galcon_map_seed);
    } else {
        seed = static_cast<uint32_t>(utils::Random::randInt() & 0x7FFFFFFF);
    }
    reset(seed);
}

void GalconEnv::reset(uint32_t map_seed)
{
    active_game_mode_ = resolveGameModeForSeed(map_seed);
    std::vector<GalconPlanetInit> planets;
    double ep_half_x = grid_max_x_;
    double ep_half_y = grid_max_y_;
    generateAndSettleMap(map_seed, active_game_mode_, planets, ep_half_x, ep_half_y);
    resetWithPlanets(planets, map_seed, ep_half_x, ep_half_y);
}

void GalconEnv::resetWithPlanets(const std::vector<GalconPlanetInit>& planets, uint32_t map_seed, double half_x, double half_y)
{
    active_game_mode_ = resolveGameModeForSeed(map_seed);
    std::vector<GalconPlanetInit> sorted = planets;
    std::sort(sorted.begin(), sorted.end(), [](const GalconPlanetInit& a, const GalconPlanetInit& b) {
        return a.id < b.id;
    });

    const int32_t np = static_cast<int32_t>(sorted.size());
    assert(np > 0 && np <= 64);

    double max_abs_x = 0.0;
    double max_abs_y = 0.0;
    double d_max = 0.0;
    std::vector<int32_t> p_id(np), p_owner(np), p_flags(np);
    std::vector<double> p_ships(np), p_x(np), p_y(np), p_prod(np), p_radius(np), p_region(np);
    for (int32_t i = 0; i < np; ++i) {
        p_id[i] = sorted[i].id;
        p_owner[i] = sorted[i].owner;
        p_ships[i] = sorted[i].ships;
        p_x[i] = sorted[i].x;
        p_y[i] = sorted[i].y;
        p_prod[i] = sorted[i].production;
        p_radius[i] = sorted[i].radius;
        p_flags[i] = sorted[i].flags;
        p_region[i] = sorted[i].region;
        max_abs_x = std::max(max_abs_x, std::abs(p_x[i]) + p_radius[i] + kShipRadius);
        max_abs_y = std::max(max_abs_y, std::abs(p_y[i]) + p_radius[i] + kShipRadius);
        for (int32_t j = 0; j < i; ++j) {
            const double d = std::hypot(p_x[i] - p_x[j], p_y[i] - p_y[j]);
            if (d > d_max) { d_max = d; }
        }
    }

    episode_half_x_ = (half_x > 0.0) ? half_x : std::max(grid_max_x_, max_abs_x);
    episode_half_y_ = (half_y > 0.0) ? half_y : std::max(grid_max_y_, max_abs_y);
    const double mode_timer_sec = use_mode_timer_ ? officialModeTimerSeconds(active_game_mode_) : 0.0;
    if (use_mode_timer_ && mode_timer_sec > 0.0) {
        episode_max_steps_ = std::max(1, static_cast<int>(std::llround(mode_timer_sec / std::max(1e-6, tick_seconds_))));
    } else if (dynamic_horizon_) {
        const double step_dist = std::max(1e-6, fleet_speed_ * tick_seconds_);
        const double t_cross = d_max / step_dist;
        episode_max_steps_ = std::max(80, std::min(600, static_cast<int>(std::llround(4.5 * t_cross + 2.0 * static_cast<double>(np)))));
    } else {
        episode_max_steps_ = max_episode_steps_;
    }
    if (dynamic_gamma_) {
        episode_gamma_ = static_cast<float>(std::pow(0.60, 1.0 / static_cast<double>(std::max(1, episode_max_steps_))));
    } else {
        episode_gamma_ = config::actor_mcts_reward_discount;
    }

    if (sim_state_) {
        const int32_t rc = sim_update_planets(
            sim_state_, np, p_id.data(), p_owner.data(), p_ships.data(),
            p_x.data(), p_y.data(), p_prod.data(), p_radius.data(),
            fleet_speed_, tick_seconds_, physics_substeps_, 1 /* clear_fleets */);
        assert(rc == 0);
        (void)rc;
    } else {
        sim_state_ = sim_create(
            np, p_id.data(), p_owner.data(), p_ships.data(),
            p_x.data(), p_y.data(), p_prod.data(), p_radius.data(),
            2.0 * episode_half_x_, 2.0 * episode_half_y_,
            fleet_speed_, tick_seconds_, kSimMaxTicksSentinel, physics_substeps_,
            kShipRadius, kSepStiffness, kMaxSepPush, kSepModePerShipCap,
            enable_fleet_redirection_ ? 1 : 0, kObstacleEscapeEps,
            kShipTurnRate, kShipTurnMinSpeedFactor);
        assert(sim_state_ != nullptr);
    }

    sim_set_rules_mode(sim_state_, is_g3_rules_ ? 1 : 0);
    sim_set_single_owner_end_seconds(sim_state_, 3.0);
    sim_set_planet_flags(sim_state_, p_flags.data(), np);
    sim_set_planet_region(sim_state_, p_region.data(), np);
    sim_set_game_mode(
        sim_state_,
        active_game_mode_,
        mode_clock_,
        mode_timer_sec,
        static_cast<uint64_t>(map_seed),
        nullptr,
        kGalconNumPlayer);

    map_seed_ = map_seed;
    // Cache static planet-to-planet surface distances and calibrated directed obstacle corridors once per map.
    // Stored behind a shared_ptr<const MapCalibGeom> so MCTS GalconEnv clones do zero geometry copies.
    auto cgeom = std::make_shared<MapCalibGeom>();
    cgeom->np = np;
    cgeom->raw_dist_v2.assign(static_cast<size_t>(np) * static_cast<size_t>(np), 0.0f);
    cgeom->raw_d.assign(static_cast<size_t>(np) * static_cast<size_t>(np), 0.0f);
    cgeom->d_nom.assign(static_cast<size_t>(np) * static_cast<size_t>(np), 0.0f);
    cgeom->d_small.assign(static_cast<size_t>(np) * static_cast<size_t>(np), 0.0f);
    cgeom->p_rad.resize(static_cast<size_t>(np));
    cgeom->obs_lists.assign(static_cast<size_t>(np) * static_cast<size_t>(np), {});
    for (int32_t i = 0; i < np; ++i) {
        cgeom->p_rad[static_cast<size_t>(i)] = static_cast<float>(p_radius[i]);
    }
    for (int32_t i = 0; i < np; ++i) {
        for (int32_t j = 0; j < np; ++j) {
            if (i == j) { continue; }
            const double dx = p_x[j] - p_x[i];
            const double dy = p_y[j] - p_y[i];
            const double cc = std::hypot(dx, dy);
            const size_t idx_ij = static_cast<size_t>(i) * static_cast<size_t>(np) + static_cast<size_t>(j);
            const float raw_d_v2 = static_cast<float>(std::max(0.0, cc - p_radius[i] - p_radius[j]));
            const float raw_d_calib = static_cast<float>(std::max(0.0, cc - p_radius[i] - p_radius[j] - 2.0 * kShipRadius));
            cgeom->raw_dist_v2[idx_ij] = raw_d_v2;
            cgeom->raw_d[idx_ij] = raw_d_calib;

            auto& olist = cgeom->obs_lists[idx_ij];
            if (cc > 1e-3) {
                const double inv_cc = 1.0 / cc;
                const double min_proj = p_radius[i] * 0.5;
                const double max_proj = cc - p_radius[j] * 0.5;
                for (int32_t k = 0; k < np; ++k) {
                    if (k == i || k == j) { continue; }
                    const double wx = p_x[k] - p_x[i];
                    const double wy = p_y[k] - p_y[i];
                    const double proj = (wx * dx + wy * dy) * inv_cc;
                    const double perp = std::abs(wx * dy - wy * dx) * inv_cc;
                    if (proj > min_proj && proj < max_proj) {
                        const float r_phys = static_cast<float>(p_radius[k] + kShipRadius);
                        if (perp < r_phys + kFaMaxCorridorPad) {
                            const float t_mult = std::max(0.2f, 1.0f + kFaAsymTSlope * (static_cast<float>(proj * inv_cc) - 0.5f));
                            olist.push_back({r_phys, static_cast<float>(perp), t_mult});
                        }
                    }
                }
            }

            const float asym_detour = is_g3_rules_ ? (0.45f * kFaAsymDetour) : kFaAsymDetour;
            const float small_peak = is_g3_rules_ ? (0.25f * kFaSmallPeak) : kFaSmallPeak;
            auto eval_dir = [&](double sh, float lag_m, float det_m) -> float {
                const int u = effectivePhysicalUnits(sh);
                float lag = 0.0f, pad = 0.0f, small_w = 1.0f;
                if (u > 1) {
                    const float su = std::sqrt(static_cast<float>(u - 1));
                    lag = (kFaSizeLagSu + kFaSizeLagRsrc / std::max(10.0f, cgeom->p_rad[static_cast<size_t>(i)])) * su;
                    pad = kFaSizePadSu * su;
                    small_w = (u <= 14) ? std::exp(-static_cast<float>(u - 1) / kFaSmallDecay) : 0.0f;
                }
                float det = 0.0f;
                for (const auto& o : olist) {
                    const float r_eff = o.r_phys + pad;
                    if (o.perp < r_eff) { det += asym_detour * o.r_phys * (1.0f - o.perp / r_eff) * o.t_mult; }
                    if (small_w > 1e-3f && o.perp < o.r_phys) {
                        const float pen0 = 1.0f - o.perp / o.r_phys;
                        det += small_peak * small_w * o.r_phys * (pen0 * pen0 * pen0);
                    }
                }
                return raw_d_calib + lag_m * lag + det_m * det;
            };
            cgeom->d_nom[idx_ij] = eval_dir(20.0, 1.0f, 1.0f);
            cgeom->d_small[idx_ij] = eval_dir(1.0, kFaFlowLagMult, kFaFlowDetMult);
        }
    }
    cached_calib_geom_ = std::move(cgeom);
    turn_ = Player::kPlayer1;
    actions_.clear();
    observations_.clear();
    step_count_ = 0;
    next_fleet_id_ = np;
    done_ = false;
    winner_ = Player::kPlayerNone;
    terminal_score_ = 0.0f;
    ignore_timeout_ = false;
    clearPendingAction();

    updateLegalMask();
}

void GalconEnv::clearPendingAction()
{
    has_pending_action_ = false;
    pending_player_ = Player::kPlayerNone;
    pending_action_id_ = 0;
    pending_action_ = GalconAction();
    pending_has_exact_ratio_ = false;
    pending_src_cell_ = -1;
    pending_dst_cell_ = -1;
    pending_exact_ratio_ = 0.0;
}

void GalconEnv::setTurn(Player p)
{
    assert(!has_pending_action_ || p == turn_);
    turn_ = p;
    if (sim_state_) { updateLegalMask(); }
}

void GalconEnv::setTurnNoMask(Player p)
{
    assert(!has_pending_action_ || p == turn_);
    turn_ = p;
    legal_mask_dirty_ = true;
}

int32_t GalconEnv::worldToCell(double x, double y) const
{
    int32_t gx = static_cast<int32_t>(std::floor((x + grid_max_x_) / grid_square_size_));
    if (gx < 0) {
        gx = 0;
    } else if (gx >= grid_width_) {
        gx = grid_width_ - 1;
    }
    int32_t gy = static_cast<int32_t>(std::floor((y + grid_max_y_) / grid_square_size_));
    if (gy < 0) {
        gy = 0;
    } else if (gy >= grid_height_) {
        gy = grid_height_ - 1;
    }
    return gy * grid_width_ + gx;
}

int32_t GalconEnv::findPlanetIdxAtCell(int32_t cell, int32_t owner_filter) const
{
    SimStateView view;
    sim_get_state_view(sim_state_, &view);
    for (int32_t i = 0; i < view.n_planets; ++i) {
        if (owner_filter >= 0 && view.p_owner[i] != owner_filter) { continue; }
        if (worldToCell(view.p_x[i], view.p_y[i]) == cell) { return i; }
    }
    return -1;
}

void GalconEnv::applyEntitySendWithRatio(int32_t src_idx, int32_t dst_idx, int32_t cur_player, double ratio)
{
    SimStateView view;
    sim_get_state_view(sim_state_, &view);
    if (src_idx < 0 || src_idx >= view.n_planets || dst_idx < 0 || dst_idx >= view.n_planets || src_idx == dst_idx) { return; }
    if (view.p_owner[src_idx] != cur_player) { return; }
    if (!sim_can_send(sim_state_, cur_player, view.p_id[src_idx], view.p_id[dst_idx])) { return; }
    const double ships = view.p_ships[src_idx];
    if (ships <= 0.0) { return; }
    const double to_send = computeSendShips(ships, ratio);
    if (to_send < min_send_ships_ || to_send <= 0.0) { return; }

    const int32_t rc = sim_spawn_fleet_exact(
        sim_state_, cur_player, src_idx, dst_idx, to_send, next_fleet_id_,
        nullptr, nullptr, nullptr, nullptr);
    if (rc == 0) { ++next_fleet_id_; }
}

void GalconEnv::collectSortedFleets(int32_t cur_player, std::vector<FleetSnapshot>& out_friendly, std::vector<FleetSnapshot>& out_enemy, bool need_enemy) const
{
    out_friendly.clear();
    out_enemy.clear();
    if (!sim_state_) { return; }
    SimStateView view;
    sim_get_state_view(sim_state_, &view);
    if (view.n_fleets <= 0) { return; }

    constexpr int32_t kMaxStackFleets = 512;
    int32_t st_id[kMaxStackFleets], st_owner[kMaxStackFleets], st_src[kMaxStackFleets],
        st_tgt[kMaxStackFleets], st_us[kMaxStackFleets], st_uc[kMaxStackFleets];
    double st_ships[kMaxStackFleets], st_cx[kMaxStackFleets], st_cy[kMaxStackFleets],
        st_rad[kMaxStackFleets], st_reg[kMaxStackFleets];
    std::vector<int32_t> hv_id, hv_owner, hv_src, hv_tgt, hv_us, hv_uc;
    std::vector<double> hv_ships, hv_cx, hv_cy, hv_rad, hv_reg;
    int32_t* fl_id = st_id;
    int32_t* fl_owner = st_owner;
    int32_t* fl_src = st_src;
    int32_t* fl_tgt = st_tgt;
    int32_t* fl_us = st_us;
    int32_t* fl_uc = st_uc;
    double* fl_ships = st_ships;
    double* fl_cx = st_cx;
    double* fl_cy = st_cy;
    double* fl_rad = st_rad;
    double* fl_reg = st_reg;
    if (view.n_fleets > kMaxStackFleets) {
        hv_id.resize(view.n_fleets);
        hv_owner.resize(view.n_fleets);
        hv_src.resize(view.n_fleets);
        hv_tgt.resize(view.n_fleets);
        hv_us.resize(view.n_fleets);
        hv_uc.resize(view.n_fleets);
        hv_ships.resize(view.n_fleets);
        hv_cx.resize(view.n_fleets);
        hv_cy.resize(view.n_fleets);
        hv_rad.resize(view.n_fleets);
        hv_reg.resize(view.n_fleets, 0.0);
        fl_id = hv_id.data();
        fl_owner = hv_owner.data();
        fl_src = hv_src.data();
        fl_tgt = hv_tgt.data();
        fl_us = hv_us.data();
        fl_uc = hv_uc.data();
        fl_ships = hv_ships.data();
        fl_cx = hv_cx.data();
        fl_cy = hv_cy.data();
        fl_rad = hv_rad.data();
        fl_reg = hv_reg.data();
    } else {
        std::memset(st_reg, 0, static_cast<size_t>(view.n_fleets) * sizeof(double));
    }

    sim_read_fleets(sim_state_, fl_id, fl_owner, fl_src, fl_tgt,
                    fl_us, fl_uc, fl_ships, fl_cx, fl_cy, fl_rad);
    sim_get_fleet_regions(sim_state_, fl_reg, view.n_fleets);

    const double speed = std::max(1e-6, fleet_speed_);
    out_friendly.reserve(static_cast<size_t>(view.n_fleets));
    if (need_enemy) { out_enemy.reserve(static_cast<size_t>(view.n_fleets)); }
    for (int32_t f = 0; f < view.n_fleets; ++f) {
        const bool is_fr = (fl_owner[f] == cur_player);
        if (!is_fr && !need_enemy) { continue; }
        double eta_sec = 0.0;
        const int32_t tgt = fl_tgt[f];
        if (tgt >= 0 && tgt < view.n_planets) {
            const double dist = std::hypot(view.p_x[tgt] - fl_cx[f], view.p_y[tgt] - fl_cy[f]);
            eta_sec = std::max(0.0, dist - view.p_radius[tgt] - kShipRadius) / speed;
        }
        FleetSnapshot snap{fl_id[f], fl_owner[f], fl_src[f], fl_tgt[f], fl_ships[f], fl_cx[f], fl_cy[f], fl_rad[f], eta_sec, fl_reg[f]};
        if (is_fr) {
            out_friendly.push_back(snap);
        } else {
            out_enemy.push_back(snap);
        }
    }

    auto cmp_ships = [](const FleetSnapshot& a, const FleetSnapshot& b) {
        if (a.ships != b.ships) { return a.ships > b.ships; }
        return a.id < b.id;
    };
    auto cmp_urgency = [](const FleetSnapshot& a, const FleetSnapshot& b) {
        const double ua = a.ships / (a.eta_sec + 1.0);
        const double ub = b.ships / (b.eta_sec + 1.0);
        if (ua != ub) { return ua > ub; }
        if (a.ships != b.ships) { return a.ships > b.ships; }
        return a.id < b.id;
    };
    auto rank_side = [&](std::vector<FleetSnapshot>& vec) {
        std::sort(vec.begin(), vec.end(), cmp_ships);
        // When a side exceeds max_fleets_per_side_ (50), reserve 35 largest + 15 most urgent
        if (static_cast<int>(vec.size()) > max_fleets_per_side_) {
            const int n_largest = std::min(35, max_fleets_per_side_);
            if (n_largest < max_fleets_per_side_) {
                std::sort(vec.begin() + n_largest, vec.end(), cmp_urgency);
            }
            vec.resize(static_cast<size_t>(max_fleets_per_side_));
        }
    };
    rank_side(out_friendly);
    if (need_enemy) { rank_side(out_enemy); }
}

std::vector<int32_t> GalconEnv::getSortedFriendlyFleetIds(int32_t player) const
{
    std::vector<FleetSnapshot> fr, en;
    collectSortedFleets(player, fr, en, /*need_enemy=*/false);
    std::vector<int32_t> ids;
    ids.reserve(fr.size());
    for (const auto& f : fr) { ids.push_back(f.id); }
    return ids;
}

void GalconEnv::applySendWithRatio(int32_t src_cell, int32_t dst_cell, int32_t cur_player, double ratio)
{
    const int32_t dst_idx = findPlanetIdxAtCell(dst_cell, -1);
    if (dst_idx < 0) { return; }
    const int32_t src_idx = findPlanetIdxAtCell(src_cell, cur_player);
    if (src_idx < 0 || src_idx == dst_idx) { return; }
    applyEntitySendWithRatio(src_idx, dst_idx, cur_player, ratio);
}

void GalconEnv::applyAction(int action_id, int32_t cur_player)
{
    if (action_id <= 0 || action_id >= total_num_actions_) { return; }

    const int offset = action_id - 1;
    const int send_block = num_send_pcts_ * pair_action_count_;
    const bool is_redirect = (offset >= send_block);
    if (is_redirect && !enable_fleet_redirection_) { return; }

    if (is_entity_mode_) {
        if (is_redirect) {
            const int rem = offset - send_block;
            if (rem < 0 || rem >= redir_action_count_) { return; }
            const int32_t fleet_slot = rem / max_planets_;
            const int32_t dst_idx = rem % max_planets_;
            SimStateView view;
            sim_get_state_view(sim_state_, &view);
            if (dst_idx < 0 || dst_idx >= view.n_planets) { return; }
            std::vector<FleetSnapshot> fr, en;
            collectSortedFleets(cur_player, fr, en, /*need_enemy=*/false);
            if (fleet_slot < 0 || fleet_slot >= static_cast<int32_t>(fr.size())) { return; }
            const int32_t fid = fr[static_cast<size_t>(fleet_slot)].id;
            if (sim_can_redirect(sim_state_, cur_player, fid, view.p_id[dst_idx])) {
                sim_set_fleet_target_by_id(sim_state_, fid, dst_idx);
            }
            return;
        }
        const int layer = offset / pair_action_count_;
        const int rem = offset % pair_action_count_;
        const int32_t src_idx = rem / max_planets_;
        const int32_t dst_idx = rem % max_planets_;
        applyEntitySendWithRatio(src_idx, dst_idx, cur_player, getSendRatioForPctIdx(layer));
        return;
    }

    const int layer = offset / pair_action_count_;
    const int rem = is_redirect ? (offset - send_block) : (offset % pair_action_count_);
    const int32_t src_cell = rem / grid_cells_;
    const int32_t dst_cell = rem % grid_cells_;

    if (is_redirect) {
        const int32_t dst_idx = findPlanetIdxAtCell(dst_cell, -1);
        if (dst_idx < 0) { return; }
        SimStateView view;
        sim_get_state_view(sim_state_, &view);
        if (view.n_fleets <= 0) { return; }
        std::vector<int32_t> fl_id(view.n_fleets), fl_owner(view.n_fleets), fl_src(view.n_fleets),
            fl_tgt(view.n_fleets), fl_us(view.n_fleets), fl_uc(view.n_fleets);
        std::vector<double> fl_ships(view.n_fleets), fl_cx(view.n_fleets), fl_cy(view.n_fleets), fl_rad(view.n_fleets);
        sim_read_fleets(sim_state_, fl_id.data(), fl_owner.data(), fl_src.data(), fl_tgt.data(),
                        fl_us.data(), fl_uc.data(), fl_ships.data(), fl_cx.data(), fl_cy.data(), fl_rad.data());
        for (int32_t f = 0; f < view.n_fleets; ++f) {
            if (fl_owner[f] != cur_player) { continue; }
            if (worldToCell(fl_cx[f], fl_cy[f]) == src_cell &&
                sim_can_redirect(sim_state_, cur_player, fl_id[f], view.p_id[dst_idx])) {
                sim_set_fleet_target_by_id(sim_state_, fl_id[f], dst_idx);
            }
        }
        return;
    }

    // Planet send action with layer-specific percentage
    applySendWithRatio(src_cell, dst_cell, cur_player, getSendRatioForPctIdx(layer));
}

void GalconEnv::updateTerminalState()
{
    SimStateView view;
    sim_get_state_view(sim_state_, &view);

    if (view.done != 0) {
        done_ = true;
        if (view.winner == 1) {
            winner_ = Player::kPlayer1;
            terminal_score_ = 1.0f;
        } else if (view.winner == 2) {
            winner_ = Player::kPlayer2;
            terminal_score_ = -1.0f;
        } else {
            winner_ = Player::kPlayerNone;
            terminal_score_ = 0.0f;
        }
        return;
    }

    bool p1_alive = false;
    bool p2_alive = false;
    double p1_prod = 0.0, p2_prod = 0.0;
    double p1_ships = 0.0, p2_ships = 0.0;

    for (int32_t i = 0; i < view.n_planets; ++i) {
        const int32_t own = view.p_owner[i];
        if (own == 1) {
            p1_alive = true;
            p1_prod += view.p_prod[i];
            p1_ships += view.p_ships[i];
        } else if (own == 2) {
            p2_alive = true;
            p2_prod += view.p_prod[i];
            p2_ships += view.p_ships[i];
        }
    }
    for (int32_t f = 0; f < view.n_fleets; ++f) {
        const int32_t own = view.fl_owner[f];
        if (own == 1) {
            p1_alive = true;
            p1_ships += view.fl_ships[f];
        } else if (own == 2) {
            p2_alive = true;
            p2_ships += view.fl_ships[f];
        }
    }

    if (p1_alive && !p2_alive) {
        done_ = true;
        winner_ = Player::kPlayer1;
        terminal_score_ = 1.0f;
    } else if (p2_alive && !p1_alive) {
        done_ = true;
        winner_ = Player::kPlayer2;
        terminal_score_ = -1.0f;
    } else if (!p1_alive && !p2_alive) {
        done_ = true;
        winner_ = Player::kPlayerNone;
        terminal_score_ = 0.0f;
    } else if (!ignore_timeout_ && step_count_ >= episode_max_steps_) {
        done_ = true;
        if (timeout_is_draw_) {
            winner_ = Player::kPlayerNone;
            terminal_score_ = 0.0f;
        } else {
            const double p1_prod_r = round2(p1_prod);
            const double p2_prod_r = round2(p2_prod);
            const double p1_ships_r = round2(p1_ships);
            const double p2_ships_r = round2(p2_ships);

            bool decided_by_empires = false;
            double emp_a1 = 0.0, emp_a2 = 0.0;
            if (active_game_mode_ == SIM_MODE_EMPIRES) {
                g3_modes::ModeView mv;
                sim_get_mode_view(sim_state_, &mv);
                emp_a1 = mv.empires_area_scores[1];
                emp_a2 = mv.empires_area_scores[2];
                if (std::max(emp_a1, emp_a2) > 1.0) {
                    decided_by_empires = true;
                    if (emp_a1 > emp_a2) {
                        winner_ = Player::kPlayer1;
                    } else if (emp_a2 > emp_a1) {
                        winner_ = Player::kPlayer2;
                    } else if (p1_ships_r > p2_ships_r) {
                        winner_ = Player::kPlayer1;
                    } else if (p2_ships_r > p1_ships_r) {
                        winner_ = Player::kPlayer2;
                    } else {
                        winner_ = Player::kPlayerNone;
                    }
                }
            }
            if (!decided_by_empires) {
                if (p1_prod_r > p2_prod_r) {
                    winner_ = Player::kPlayer1;
                } else if (p2_prod_r > p1_prod_r) {
                    winner_ = Player::kPlayer2;
                } else if (p1_ships_r > p2_ships_r) {
                    winner_ = Player::kPlayer1;
                } else if (p2_ships_r > p1_ships_r) {
                    winner_ = Player::kPlayer2;
                } else {
                    winner_ = Player::kPlayerNone;
                }
            }
            if (winner_ == Player::kPlayerNone) {
                terminal_score_ = 0.0f;
            } else if (timeout_margin_base_ < 0.0f) {
                const float mag = std::max(0.0f, std::min(1.0f, timeout_reward_));
                terminal_score_ = (winner_ == Player::kPlayer1) ? mag : -mag;
            } else {
                const double base = std::max(0.0, std::min(1.0, static_cast<double>(timeout_margin_base_)));
                double margin = 0.0;
                if (decided_by_empires) {
                    const double tot_area = emp_a1 + emp_a2;
                    if (emp_a1 != emp_a2 && tot_area > 0.0) {
                        margin = std::abs(emp_a1 - emp_a2) / tot_area;
                    } else if (p1_ships_r != p2_ships_r && (p1_ships_r + p2_ships_r) > 0.0 && base == 0.0) {
                        margin = std::abs(p1_ships_r - p2_ships_r) / (p1_ships_r + p2_ships_r);
                    }
                } else {
                    const double tot_prod = p1_prod_r + p2_prod_r;
                    if (p1_prod_r != p2_prod_r && tot_prod > 0.0) {
                        margin = std::abs(p1_prod_r - p2_prod_r) / tot_prod;
                    } else if (p1_ships_r != p2_ships_r && (p1_ships_r + p2_ships_r) > 0.0 && base == 0.0) {
                        margin = std::abs(p1_ships_r - p2_ships_r) / (p1_ships_r + p2_ships_r);
                    }
                }
                const double mag = std::max(0.0, std::min(1.0, base + (1.0 - base) * margin));
                terminal_score_ = static_cast<float>((winner_ == Player::kPlayer1 ? 1.0 : -1.0) * mag);
            }
        }
    } else {
        done_ = false;
        winner_ = Player::kPlayerNone;
        terminal_score_ = 0.0f;
    }
}

void GalconEnv::updateLegalMask() const
{
    legal_mask_dirty_ = false;
    pair_legal_mask_.assign(static_cast<size_t>(pair_policy_size_), 0);
    cell_min_legal_pct_.assign(static_cast<size_t>(grid_cells_), static_cast<int8_t>(-1));
    if (done_ || !sim_state_) { return; }
    const int32_t cur_player = (turn_ == Player::kPlayer1 ? 1 : 2);

    if (is_entity_mode_) {
        pair_legal_mask_[0] = 1; // PASS is always legal
        SimStateView view;
        sim_get_state_view(sim_state_, &view);
        const int32_t np = std::min(view.n_planets, static_cast<int32_t>(max_planets_));
        int32_t p_flags[64]{};
        double p_region[64]{};
        int32_t player_team[SIM_MAX_PLAYERS]{};
        if (np > 0) {
            sim_get_planet_flags(sim_state_, p_flags, np);
            sim_get_planet_region(sim_state_, p_region, np);
        }
        sim_get_player_teams(sim_state_, player_team, SIM_MAX_PLAYERS);

        if (enable_multiselect_) {
            for (int32_t i = 0; i < np; ++i) {
                if (view.p_owner[i] != cur_player) { continue; }
                const double ships = view.p_ships[i];
                if (ships <= 0.0) { continue; }
                int min_pct = -1;
                for (int k = 0; k < num_send_pcts_; ++k) {
                    const double to_send = computeSendShips(ships, getSendRatioForPctIdx(k));
                    if (to_send >= min_send_ships_ && to_send > 0.0) {
                        min_pct = k;
                        break;
                    }
                }
                if (min_pct >= 0) {
                    cell_min_legal_pct_[static_cast<size_t>(i)] = static_cast<int8_t>(min_pct);
                    for (int32_t j = 0; j < np; ++j) {
                        if (canSendPair(cur_player, i, j, view.p_owner, p_flags, p_region, player_team)) {
                            pair_legal_mask_[static_cast<size_t>(1 + j)] = 1;
                        }
                    }
                }
            }
            if (enable_fleet_redirection_ && view.n_fleets > 0) {
                std::vector<FleetSnapshot> fr, en;
                collectSortedFleets(cur_player, fr, en, /*need_enemy=*/false);
                const int32_t n_slots = std::min(static_cast<int32_t>(fr.size()), std::min(static_cast<int32_t>(max_fleets_per_side_), 64));
                for (int32_t s = 0; s < n_slots; ++s) {
                    const auto& fl = fr[static_cast<size_t>(s)];
                    for (int32_t j = 0; j < np; ++j) {
                        if (canRedirectTo(cur_player, fl.region, fl.tgt_idx, j, view.p_owner, p_flags, p_region, player_team)) {
                            pair_legal_mask_[static_cast<size_t>(1 + j)] = 1;
                        }
                    }
                }
            }
            return;
        }
        for (int32_t i = 0; i < np; ++i) {
            if (view.p_owner[i] != cur_player) { continue; }
            const double ships = view.p_ships[i];
            if (ships <= 0.0) { continue; }
            int min_pct = -1;
            for (int k = 0; k < num_send_pcts_; ++k) {
                const double to_send = computeSendShips(ships, getSendRatioForPctIdx(k));
                if (to_send >= min_send_ships_ && to_send > 0.0) {
                    min_pct = k;
                    break;
                }
            }
            if (min_pct >= 0) {
                cell_min_legal_pct_[static_cast<size_t>(i)] = static_cast<int8_t>(min_pct);
                for (int32_t j = 0; j < np; ++j) {
                    if (!canSendPair(cur_player, i, j, view.p_owner, p_flags, p_region, player_team)) { continue; }
                    pair_legal_mask_[static_cast<size_t>(1 + i * max_planets_ + j)] = 1;
                }
            }
        }
        if (enable_fleet_redirection_ && view.n_fleets > 0) {
            std::vector<FleetSnapshot> fr, en;
            collectSortedFleets(cur_player, fr, en, /*need_enemy=*/false);
            const int32_t n_slots = std::min(static_cast<int32_t>(fr.size()), static_cast<int32_t>(max_fleets_per_side_));
            for (int32_t s = 0; s < n_slots; ++s) {
                const auto& fl = fr[static_cast<size_t>(s)];
                for (int32_t j = 0; j < np; ++j) {
                    if (!canRedirectTo(cur_player, fl.region, fl.tgt_idx, j, view.p_owner, p_flags, p_region, player_team)) { continue; }
                    pair_legal_mask_[static_cast<size_t>(1 + pair_action_count_ + s * max_planets_ + j)] = 1;
                }
            }
        }
        return;
    }

    if (is_g3_rules_ || active_game_mode_ != SIM_MODE_CLASSIC) {
        pair_legal_mask_[0] = 1;
        SimStateView view;
        sim_get_state_view(sim_state_, &view);
        const int32_t np = view.n_planets;
        int32_t p_flags[64]{};
        double p_region[64]{};
        int32_t player_team[SIM_MAX_PLAYERS]{};
        if (np > 0) {
            sim_get_planet_flags(sim_state_, p_flags, np);
            sim_get_planet_region(sim_state_, p_region, np);
        }
        sim_get_player_teams(sim_state_, player_team, SIM_MAX_PLAYERS);

        std::vector<int32_t> cell_tgt_idx(static_cast<size_t>(grid_cells_), -1);
        std::vector<int32_t> cell_fr_idx(static_cast<size_t>(grid_cells_), -1);
        std::vector<int32_t> tgt_cells;
        std::vector<int32_t> src_cells;
        for (int32_t i = 0; i < np; ++i) {
            const int32_t cell = worldToCell(view.p_x[i], view.p_y[i]);
            if (cell_tgt_idx[static_cast<size_t>(cell)] < 0) {
                cell_tgt_idx[static_cast<size_t>(cell)] = i;
                tgt_cells.push_back(cell);
            }
            if (view.p_owner[i] == cur_player) {
                if (cell_fr_idx[static_cast<size_t>(cell)] < 0) {
                    cell_fr_idx[static_cast<size_t>(cell)] = i;
                }
                const double ships = view.p_ships[i];
                if (ships > 0.0) {
                    int min_pct = -1;
                    for (int k = 0; k < num_send_pcts_; ++k) {
                        const double to_send = computeSendShips(ships, getSendRatioForPctIdx(k));
                        if (to_send >= min_send_ships_ && to_send > 0.0) {
                            min_pct = k;
                            break;
                        }
                    }
                    if (min_pct >= 0) {
                        if (cell_min_legal_pct_[static_cast<size_t>(cell)] < 0) {
                            src_cells.push_back(cell);
                        }
                        if (cell_min_legal_pct_[static_cast<size_t>(cell)] < 0 || min_pct < cell_min_legal_pct_[static_cast<size_t>(cell)]) {
                            cell_min_legal_pct_[static_cast<size_t>(cell)] = static_cast<int8_t>(min_pct);
                        }
                    }
                }
            }
        }
        for (int32_t sc : src_cells) {
            const int32_t si = cell_fr_idx[static_cast<size_t>(sc)];
            if (si < 0) { continue; }
            for (int32_t tc : tgt_cells) {
                const int32_t di = cell_tgt_idx[static_cast<size_t>(tc)];
                if (di >= 0 && canSendPair(cur_player, si, di, view.p_owner, p_flags, p_region, player_team)) {
                    pair_legal_mask_[static_cast<size_t>(1 + sc * grid_cells_ + tc)] = 1;
                }
            }
        }
        if (enable_fleet_redirection_ && view.n_fleets > 0) {
            std::vector<int32_t> fl_id(view.n_fleets), fl_owner(view.n_fleets), fl_src(view.n_fleets),
                fl_tgt(view.n_fleets), fl_us(view.n_fleets), fl_uc(view.n_fleets);
            std::vector<double> fl_ships(view.n_fleets), fl_cx(view.n_fleets), fl_cy(view.n_fleets), fl_rad(view.n_fleets), fl_reg(view.n_fleets, 0.0);
            sim_read_fleets(sim_state_, fl_id.data(), fl_owner.data(), fl_src.data(), fl_tgt.data(),
                            fl_us.data(), fl_uc.data(), fl_ships.data(), fl_cx.data(), fl_cy.data(), fl_rad.data());
            sim_get_fleet_regions(sim_state_, fl_reg.data(), view.n_fleets);
            for (int32_t f = 0; f < view.n_fleets; ++f) {
                if (fl_owner[f] != cur_player) { continue; }
                const int32_t sc = worldToCell(fl_cx[f], fl_cy[f]);
                for (int32_t tc : tgt_cells) {
                    const int32_t di = cell_tgt_idx[static_cast<size_t>(tc)];
                    if (di >= 0 && canRedirectTo(cur_player, fl_reg[f], fl_tgt[f], di, view.p_owner, p_flags, p_region, player_team)) {
                        pair_legal_mask_[static_cast<size_t>(1 + pair_action_count_ + sc * grid_cells_ + tc)] = 1;
                    }
                }
            }
        }
        return;
    }

    // When num_send_pcts_ > 1, a (src, dst) pair is legal iff at least 100% can send >= min_send_ships_.
    const double mask_ratio = (num_send_pcts_ > 1) ? 1.0 : send_ratio_;
    const int32_t rc = sim_encode_obs_and_mask(
        sim_state_, cur_player,
        grid_width_, grid_height_,
        grid_max_x_, grid_max_y_, grid_square_size_,
        fleet_top_k_,
        max_expected_ships_, max_expected_production_, max_fleet_radius_, max_expected_eta_,
        mask_ratio, min_send_ships_,
        enable_fleet_redirection_ ? 1 : 0,
        static_cast<int32_t>(bucket_lowers_.size()),
        bucket_lowers_.data(), bucket_uppers_.data(),
        nullptr /* out_obs */,
        pair_legal_mask_.data());
    assert(rc == 0);
    (void)rc;

    SimStateView view;
    sim_get_state_view(sim_state_, &view);
    for (int32_t i = 0; i < view.n_planets; ++i) {
        if (view.p_owner[i] != cur_player) { continue; }
        const double ships = view.p_ships[i];
        if (ships <= 0.0) { continue; }
        int min_pct = -1;
        for (int k = 0; k < num_send_pcts_; ++k) {
            const double ratio = getSendRatioForPctIdx(k);
            const double scaled = ships * ratio;
            const double to_send = std::floor(ships < scaled ? ships : scaled);
            if (to_send >= min_send_ships_ && to_send > 0.0) {
                min_pct = k;
                break;
            }
        }
        if (min_pct >= 0) {
            const int32_t cell = worldToCell(view.p_x[i], view.p_y[i]);
            if (cell_min_legal_pct_[cell] < 0 || min_pct < cell_min_legal_pct_[cell]) {
                cell_min_legal_pct_[cell] = static_cast<int8_t>(min_pct);
            }
        }
    }
}

void GalconEnv::applyMultiselectAction(const GalconAction& action, int32_t cur_player)
{
    const int32_t tgt = static_cast<int32_t>(action.getMsTargetIdx());
    const uint64_t pmask = action.getMsPlanetMask();
    const uint64_t fmask = action.getMsFleetMask();
    if (tgt < 0 || (pmask == 0ULL && fmask == 0ULL) || !sim_state_) { return; }

    SimStateView view;
    sim_get_state_view(sim_state_, &view);
    if (tgt >= view.n_planets) { return; }

    // Snapshot pre-tick friendly fleets BEFORE spawning new planet fleets (matches observation & WaffleNN)
    std::vector<FleetSnapshot> fr, en;
    if (enable_fleet_redirection_ && fmask != 0ULL && view.n_fleets > 0) {
        collectSortedFleets(cur_player, fr, en, /*need_enemy=*/false);
    }

    if (pmask != 0ULL) {
        const double ratio = getSendRatioForPctIdx(static_cast<int>(action.getMsPctIdx()));
        const int32_t np = std::min(view.n_planets, std::min(static_cast<int32_t>(max_planets_), 64));
        for (int32_t i = 0; i < np; ++i) {
            if (i == tgt) { continue; }
            if ((pmask & (1ULL << static_cast<unsigned>(i))) != 0ULL) {
                applyEntitySendWithRatio(i, tgt, cur_player, ratio);
            }
        }
    }

    if (enable_fleet_redirection_ && fmask != 0ULL && !fr.empty()) {
        const int32_t n_slots = std::min(static_cast<int32_t>(fr.size()), std::min(static_cast<int32_t>(max_fleets_per_side_), 64));
        for (int32_t s = 0; s < n_slots; ++s) {
            if ((fmask & (1ULL << static_cast<unsigned>(s))) != 0ULL && fr[static_cast<size_t>(s)].tgt_idx != tgt &&
                sim_can_redirect(sim_state_, cur_player, fr[static_cast<size_t>(s)].id, view.p_id[tgt])) {
                sim_set_fleet_target_by_id(sim_state_, fr[static_cast<size_t>(s)].id, tgt);
            }
        }
    }
}

void GalconEnv::applyGalconAction(const GalconAction& action, int32_t cur_player)
{
    if (action.isMultiselect()) {
        applyMultiselectAction(action, cur_player);
    } else if (action.getActionID() > 0) {
        applyAction(action.getActionID(), cur_player);
    }
}

void GalconEnv::commitPendingPair(Player cur_player_enum, const GalconAction& cur_action, bool cur_exact, int32_t cur_src_cell, int32_t cur_dst_cell, double cur_ratio, bool profile_step /*= false*/)
{
    assert(has_pending_action_);
    const int32_t pending_p = (pending_player_ == Player::kPlayer1 ? 1 : 2);
    const int32_t cur_p = (cur_player_enum == Player::kPlayer1 ? 1 : 2);
    assert(pending_p != cur_p);

    auto exec_pending = [&]() {
        if (pending_has_exact_ratio_) {
            applySendWithRatio(pending_src_cell_, pending_dst_cell_, pending_p, pending_exact_ratio_);
        } else {
            applyGalconAction(pending_action_, pending_p);
        }
    };
    auto exec_current = [&]() {
        if (cur_exact) {
            applySendWithRatio(cur_src_cell, cur_dst_cell, cur_p, cur_ratio);
        } else {
            applyGalconAction(cur_action, cur_p);
        }
    };

    // Always execute in deterministic P1-then-P2 order so physics and fleet IDs
    // are bit-identical regardless of which player buffered first (P1 tree vs P2 tree).
    if (pending_player_ == Player::kPlayer1) {
        exec_pending();
        exec_current();
    } else {
        exec_current();
        exec_pending();
    }
    clearPendingAction();

    if (profile_step) {
        stepSimOneTickProfiled(sim_state_);
    } else {
        sim_step_ticks(sim_state_, 1);
    }
    ++step_count_;
    updateTerminalState();
}

void GalconEnv::applyOrderToken(const std::string& raw_tok, int32_t cur_player)
{
    size_t start = 0;
    while (start < raw_tok.size() && (raw_tok[start] == ' ' || raw_tok[start] == '\t' || raw_tok[start] == '\r' || raw_tok[start] == '\n')) { ++start; }
    size_t end = raw_tok.size();
    while (end > start && (raw_tok[end - 1] == ' ' || raw_tok[end - 1] == '\t' || raw_tok[end - 1] == '\r' || raw_tok[end - 1] == '\n')) { --end; }
    if (start >= end) { return; }
    const std::string tok = raw_tok.substr(start, end - start);
    if (tok == "PASS" || tok == "pass" || tok == "0" || tok == "-") { return; }

    // MiniZero multi-select composite token: "MS<target>_<pct>_<hex_pmask>_<hex_fmask>"
    if (tok.size() >= 7 && (tok[0] == 'M' || tok[0] == 'm') && (tok[1] == 'S' || tok[1] == 's')) {
        int16_t tgt = -1;
        int8_t pct = 0;
        uint64_t pmask = 0ULL;
        uint64_t fmask = 0ULL;
        if (GalconAction::parseMultiselectToken(tok, tgt, pct, pmask, fmask)) {
            const Player p_enum = (cur_player == 1 ? Player::kPlayer1 : Player::kPlayer2);
            applyMultiselectAction(GalconAction::makeMultiselect(p_enum, tgt, pct, pmask, fmask), cur_player);
            return;
        }
    }

    // Native galcon-bot-arena planet-ID send: "AS<src_pid>-><dst_pid>@<pct>" (exact G2 rounding)
    if (tok.size() > 4 && (tok[0] == 'A' || tok[0] == 'a') && (tok[1] == 'S' || tok[1] == 's') && tok.find("->") != std::string::npos) {
        const size_t arrow = tok.find("->");
        const int32_t src_pid = std::stoi(tok.substr(2, arrow - 2));
        std::string rest = tok.substr(arrow + 2);
        double pct_val = 50.0;
        const size_t at_pos = rest.find('@');
        if (at_pos != std::string::npos) {
            pct_val = std::stod(rest.substr(at_pos + 1));
            rest = rest.substr(0, at_pos);
        }
        const int32_t dst_pid = std::stoi(rest);
        if (src_pid == dst_pid) { return; }

        SimStateView view;
        sim_get_state_view(sim_state_, &view);
        int32_t src_idx = -1;
        int32_t dst_idx = -1;
        for (int32_t i = 0; i < view.n_planets; ++i) {
            if (view.p_id[i] == src_pid) { src_idx = i; }
            if (view.p_id[i] == dst_pid) { dst_idx = i; }
        }
        if (src_idx < 0 || dst_idx < 0 || src_idx == dst_idx) { return; }
        if (view.p_owner[src_idx] != cur_player) { return; }
        if (!sim_can_send(sim_state_, cur_player, src_pid, dst_pid)) { return; }
        const double ships = view.p_ships[src_idx];
        if (ships < 1.0 - 1e-9) { return; }
        double to_send = 0.0;
        if (is_g3_rules_) {
            const double pct_clamped_f = std::max(0.0, std::min(100.0, pct_val));
            to_send = std::min(ships, ships * (pct_clamped_f / 100.0));
        } else {
            const int pct_clamped = std::max(1, std::min(100, static_cast<int>(std::llround(pct_val))));
            // Exact Galcon 2 / GalconSim.apply_orders send rounding: min(ships, floor(ships * pct/100 + 0.5))
            to_send = std::min(ships, std::floor(ships * (static_cast<double>(pct_clamped) / 100.0) + 0.5));
        }
        if (to_send < 1.0 - 1e-9) { return; }
        const int32_t rc = sim_spawn_fleet_exact(
            sim_state_, cur_player, src_idx, dst_idx, to_send, next_fleet_id_,
            nullptr, nullptr, nullptr, nullptr);
        if (rc == 0) { ++next_fleet_id_; }
        return;
    }

    // MiniZero entity-mode planet-index send: "PS<src_idx>-><dst_idx>[@<pct>]" (MiniZero floor rounding)
    if (tok.size() > 4 && (tok[0] == 'P' || tok[0] == 'p') && (tok[1] == 'S' || tok[1] == 's') && tok.find("->") != std::string::npos) {
        const size_t arrow = tok.find("->");
        const int32_t src_idx = std::stoi(tok.substr(2, arrow - 2));
        std::string rest = tok.substr(arrow + 2);
        double pct_val = send_ratio_ * 100.0;
        const size_t at_pos = rest.find('@');
        if (at_pos != std::string::npos) {
            pct_val = std::stod(rest.substr(at_pos + 1));
            rest = rest.substr(0, at_pos);
        }
        const int32_t dst_idx = std::stoi(rest);
        applyEntitySendWithRatio(src_idx, dst_idx, cur_player, pct_val / 100.0);
        return;
    }

    // MiniZero entity-mode fleet-slot redirect: "PR<fleet_slot>-><dst_idx>"
    if (tok.size() > 4 && (tok[0] == 'P' || tok[0] == 'p') && (tok[1] == 'R' || tok[1] == 'r') && tok.find("->") != std::string::npos) {
        if (!enable_fleet_redirection_) { return; }
        const size_t arrow = tok.find("->");
        const int32_t fleet_slot = std::stoi(tok.substr(2, arrow - 2));
        const int32_t dst_idx = std::stoi(tok.substr(arrow + 2));
        SimStateView view;
        sim_get_state_view(sim_state_, &view);
        if (dst_idx < 0 || dst_idx >= view.n_planets || view.n_fleets <= 0) { return; }
        std::vector<FleetSnapshot> fr, en;
        collectSortedFleets(cur_player, fr, en, /*need_enemy=*/false);
        if (fleet_slot < 0 || fleet_slot >= static_cast<int32_t>(fr.size())) { return; }
        const int32_t fid = fr[static_cast<size_t>(fleet_slot)].id;
        if (sim_can_redirect(sim_state_, cur_player, fid, view.p_id[dst_idx])) {
            sim_set_fleet_target_by_id(sim_state_, fid, dst_idx);
        }
        return;
    }

    // Native galcon-bot-arena fleet-ID redirect: "FR<fleet_id>-><dst_pid>"
    if (tok.size() > 4 && (tok[0] == 'F' || tok[0] == 'f') && (tok[1] == 'R' || tok[1] == 'r') && tok.find("->") != std::string::npos) {
        if (!enable_fleet_redirection_) { return; }
        const size_t arrow = tok.find("->");
        const int32_t fleet_id = std::stoi(tok.substr(2, arrow - 2));
        const int32_t dst_pid = std::stoi(tok.substr(arrow + 2));

        SimStateView view;
        sim_get_state_view(sim_state_, &view);
        int32_t dst_idx = -1;
        for (int32_t i = 0; i < view.n_planets; ++i) {
            if (view.p_id[i] == dst_pid) {
                dst_idx = i;
                break;
            }
        }
        if (dst_idx < 0 || view.n_fleets <= 0) { return; }
        std::vector<int32_t> fl_id(view.n_fleets), fl_owner(view.n_fleets), fl_src(view.n_fleets),
            fl_tgt(view.n_fleets), fl_us(view.n_fleets), fl_uc(view.n_fleets);
        std::vector<double> fl_ships(view.n_fleets), fl_cx(view.n_fleets), fl_cy(view.n_fleets), fl_rad(view.n_fleets);
        sim_read_fleets(sim_state_, fl_id.data(), fl_owner.data(), fl_src.data(), fl_tgt.data(),
                        fl_us.data(), fl_uc.data(), fl_ships.data(), fl_cx.data(), fl_cy.data(), fl_rad.data());
        for (int32_t f = 0; f < view.n_fleets; ++f) {
            if (fl_id[f] == fleet_id && fl_owner[f] == cur_player && fl_tgt[f] != dst_idx &&
                sim_can_redirect(sim_state_, cur_player, fleet_id, dst_pid)) {
                sim_set_fleet_target_by_id(sim_state_, fleet_id, dst_idx);
                break;
            }
        }
        return;
    }

    // MiniZero cell-based send with explicit @<pct>: "S<sx>,<sy>-><dx>,<dy>@<pct>"
    if ((tok[0] == 'S' || tok[0] == 's') && tok.find("->") != std::string::npos && tok.find('@') != std::string::npos) {
        const size_t arrow = tok.find("->");
        const std::string src_part = tok.substr(1, arrow - 1);
        const std::string rest = tok.substr(arrow + 2);
        const size_t at_pos = rest.find('@');
        const std::string dst_part = rest.substr(0, at_pos);
        const double pct_val = std::stod(rest.substr(at_pos + 1));
        const size_t sc = src_part.find(',');
        const size_t dc = dst_part.find(',');
        if (sc != std::string::npos && dc != std::string::npos) {
            const int sx = std::stoi(src_part.substr(0, sc));
            const int sy = std::stoi(src_part.substr(sc + 1));
            const int dx = std::stoi(dst_part.substr(0, dc));
            const int dy = std::stoi(dst_part.substr(dc + 1));
            const int32_t src_cell = sy * grid_width_ + sx;
            const int32_t dst_cell = dy * grid_width_ + dx;
            applySendWithRatio(src_cell, dst_cell, cur_player, pct_val / 100.0);
            return;
        }
    }

    // Standard MiniZero action token ("S...", "R...", or numeric action_id)
    const GalconAction parsed({cur_player == 1 ? "B" : "W", tok});
    if (parsed.getActionID() > 0) { applyAction(parsed.getActionID(), cur_player); }
}

bool GalconEnv::stepSimultaneousWithDt(
    const std::vector<std::string>& p1_tokens,
    const std::vector<std::string>& p2_tokens,
    double step_dt,
    int step_substeps,
    bool advance_step_count)
{
    if (done_ || has_pending_action_ || !sim_state_) { return false; }
    for (const auto& tok : p1_tokens) { applyOrderToken(tok, 1); }
    for (const auto& tok : p2_tokens) { applyOrderToken(tok, 2); }
    const bool override_dt = (step_dt > 0.0 && step_substeps > 0 &&
                              (std::abs(step_dt - tick_seconds_) > 1e-9 || step_substeps != physics_substeps_));
    if (override_dt) {
        SimStateView v0;
        sim_get_state_view(sim_state_, &v0);
        const int32_t np = v0.n_planets;
        std::vector<int32_t> p_id(v0.p_id, v0.p_id + np);
        std::vector<int32_t> p_own(v0.p_owner, v0.p_owner + np);
        std::vector<double> p_ships(v0.p_ships, v0.p_ships + np);
        std::vector<double> p_x(v0.p_x, v0.p_x + np);
        std::vector<double> p_y(v0.p_y, v0.p_y + np);
        std::vector<double> p_prod(v0.p_prod, v0.p_prod + np);
        std::vector<double> p_rad(v0.p_radius, v0.p_radius + np);
        sim_update_planets(sim_state_, np, p_id.data(), p_own.data(), p_ships.data(),
                           p_x.data(), p_y.data(), p_prod.data(), p_rad.data(),
                           fleet_speed_, step_dt, step_substeps, /*clear_fleets=*/0);
        sim_step_ticks(sim_state_, 1);
        SimStateView v1;
        sim_get_state_view(sim_state_, &v1);
        const int32_t np1 = v1.n_planets;
        p_id.assign(v1.p_id, v1.p_id + np1);
        p_own.assign(v1.p_owner, v1.p_owner + np1);
        p_ships.assign(v1.p_ships, v1.p_ships + np1);
        p_x.assign(v1.p_x, v1.p_x + np1);
        p_y.assign(v1.p_y, v1.p_y + np1);
        p_prod.assign(v1.p_prod, v1.p_prod + np1);
        p_rad.assign(v1.p_radius, v1.p_radius + np1);
        sim_update_planets(sim_state_, np1, p_id.data(), p_own.data(), p_ships.data(),
                           p_x.data(), p_y.data(), p_prod.data(), p_rad.data(),
                           fleet_speed_, tick_seconds_, physics_substeps_, /*clear_fleets=*/0);
    } else {
        sim_step_ticks(sim_state_, 1);
    }
    if (advance_step_count) { ++step_count_; }
    updateTerminalState();
    turn_ = Player::kPlayer1;
    updateLegalMask();
    return true;
}

bool GalconEnv::stepSimultaneous(const std::vector<std::string>& p1_tokens, const std::vector<std::string>& p2_tokens)
{
    return stepSimultaneousWithDt(p1_tokens, p2_tokens, tick_seconds_, physics_substeps_, true);
}

bool GalconEnv::act(const GalconAction& action)
{
    if (!isLegalAction(action)) { return false; }
    actions_.push_back(action);

    if (simultaneous_moves_) {
        if (!has_pending_action_) {
            has_pending_action_ = true;
            pending_player_ = action.getPlayer();
            pending_action_id_ = action.getActionID();
            pending_action_ = action;
            pending_has_exact_ratio_ = false;
            pending_src_cell_ = -1;
            pending_dst_cell_ = -1;
            pending_exact_ratio_ = 0.0;
            turn_ = action.nextPlayer();
            updateLegalMask();
            return true;
        }
        commitPendingPair(action.getPlayer(), action, false, -1, -1, 0.0);
        turn_ = action.nextPlayer();
        updateLegalMask();
        return true;
    }

    const int32_t cur_player = (action.getPlayer() == Player::kPlayer1 ? 1 : 2);
    applyGalconAction(action, cur_player);

    sim_step_ticks(sim_state_, 1);
    ++step_count_;
    updateTerminalState();

    turn_ = action.nextPlayer();
    updateLegalMask();
    return true;
}

bool GalconEnv::actFastReplay(const GalconAction& action)
{
    // Replay-only fast path for GalconEnvLoader (skips redundant per-ply isLegalAction + updateLegalMask).
    if (done_ || action.getPlayer() != turn_) { return false; }
    actions_.push_back(action);

    if (simultaneous_moves_) {
        if (!has_pending_action_) {
            has_pending_action_ = true;
            pending_player_ = action.getPlayer();
            pending_action_id_ = action.getActionID();
            pending_action_ = action;
            pending_has_exact_ratio_ = false;
            pending_src_cell_ = -1;
            pending_dst_cell_ = -1;
            pending_exact_ratio_ = 0.0;
            turn_ = action.nextPlayer();
            legal_mask_dirty_ = true;
            return true;
        }
        commitPendingPair(action.getPlayer(), action, false, -1, -1, 0.0);
        turn_ = action.nextPlayer();
        legal_mask_dirty_ = true;
        return true;
    }

    const int32_t cur_player = (action.getPlayer() == Player::kPlayer1 ? 1 : 2);
    applyGalconAction(action, cur_player);

    sim_step_ticks(sim_state_, 1);
    ++step_count_;
    updateTerminalState();

    turn_ = action.nextPlayer();
    legal_mask_dirty_ = true;
    return true;
}

bool GalconEnv::actFastReplaySearch(const GalconAction& action)
{
    // Fast MCTS tree-replay path: skips redundant isLegalAction, actions_ history growth, and per-ply updateLegalMask.
    if (done_ || action.getPlayer() != turn_) { return false; }

    if (simultaneous_moves_) {
        if (!has_pending_action_) {
            has_pending_action_ = true;
            pending_player_ = action.getPlayer();
            pending_action_id_ = action.getActionID();
            pending_action_ = action;
            pending_has_exact_ratio_ = false;
            pending_src_cell_ = -1;
            pending_dst_cell_ = -1;
            pending_exact_ratio_ = 0.0;
            turn_ = action.nextPlayer();
            legal_mask_dirty_ = true;
            return true;
        }
        commitPendingPair(action.getPlayer(), action, false, -1, -1, 0.0, /*profile_step=*/true);
        turn_ = action.nextPlayer();
        legal_mask_dirty_ = true;
        return true;
    }

    const int32_t cur_player = (action.getPlayer() == Player::kPlayer1 ? 1 : 2);
    applyGalconAction(action, cur_player);

    stepSimOneTickProfiled(sim_state_);
    ++step_count_;
    updateTerminalState();

    turn_ = action.nextPlayer();
    legal_mask_dirty_ = true;
    return true;
}

bool GalconEnv::actWithExactSendRatio(Player player, int32_t src_cell, int32_t dst_cell, double ratio)
{
    if (done_ || player != turn_) { return false; }
    if (src_cell < 0 || src_cell >= grid_cells_ || dst_cell < 0 || dst_cell >= grid_cells_) { return false; }
    const int32_t cur_player = (player == Player::kPlayer1 ? 1 : 2);
    const int32_t src_idx = findPlanetIdxAtCell(src_cell, cur_player);
    const int32_t dst_idx = findPlanetIdxAtCell(dst_cell, -1);
    if (src_idx < 0 || dst_idx < 0 || src_idx == dst_idx) { return false; }

    SimStateView view;
    sim_get_state_view(sim_state_, &view);
    if (!sim_can_send(sim_state_, cur_player, view.p_id[src_idx], view.p_id[dst_idx])) { return false; }
    const double ships = view.p_ships[src_idx];
    const double clamped_ratio = std::max(0.0, std::min(1.0, ratio));
    const double to_send = computeSendShips(ships, clamped_ratio);
    if (to_send < min_send_ships_ || to_send <= 0.0) { return false; }

    int recorded_id = 1 + src_cell * grid_cells_ + dst_cell;
    if (num_send_pcts_ > 1) {
        int pct_idx = static_cast<int>(std::llround(clamped_ratio * static_cast<double>(num_send_pcts_))) - 1;
        pct_idx = std::max(0, std::min(num_send_pcts_ - 1, pct_idx));
        recorded_id = 1 + pct_idx * pair_action_count_ + src_cell * grid_cells_ + dst_cell;
    }
    actions_.emplace_back(recorded_id, player);

    if (simultaneous_moves_) {
        if (!has_pending_action_) {
            has_pending_action_ = true;
            pending_player_ = player;
            pending_action_id_ = recorded_id;
            pending_action_ = GalconAction(recorded_id, player);
            pending_has_exact_ratio_ = true;
            pending_src_cell_ = src_cell;
            pending_dst_cell_ = dst_cell;
            pending_exact_ratio_ = clamped_ratio;
            turn_ = getNextPlayer(player, kGalconNumPlayer);
            updateLegalMask();
            return true;
        }
        commitPendingPair(player, GalconAction(recorded_id, player), true, src_cell, dst_cell, clamped_ratio);
        turn_ = getNextPlayer(player, kGalconNumPlayer);
        updateLegalMask();
        return true;
    }

    applySendWithRatio(src_cell, dst_cell, cur_player, clamped_ratio);

    sim_step_ticks(sim_state_, 1);
    ++step_count_;
    updateTerminalState();

    turn_ = getNextPlayer(player, kGalconNumPlayer);
    updateLegalMask();
    return true;
}

bool GalconEnv::actEntitySendWithExactRatio(Player player, int32_t src_idx, int32_t dst_idx, double ratio)
{
    if (done_ || player != turn_) { return false; }
    SimStateView view;
    sim_get_state_view(sim_state_, &view);
    if (src_idx < 0 || src_idx >= view.n_planets || dst_idx < 0 || dst_idx >= view.n_planets || src_idx == dst_idx) { return false; }
    const int32_t cur_player = (player == Player::kPlayer1 ? 1 : 2);
    if (view.p_owner[src_idx] != cur_player) { return false; }
    if (!sim_can_send(sim_state_, cur_player, view.p_id[src_idx], view.p_id[dst_idx])) { return false; }

    const double ships = view.p_ships[src_idx];
    const double clamped_ratio = std::max(0.0, std::min(1.0, ratio));
    const double to_send = computeSendShips(ships, clamped_ratio);
    if (to_send < min_send_ships_ || to_send <= 0.0) { return false; }

    int recorded_id = 0;
    if (is_entity_mode_) {
        if (src_idx < max_planets_ && dst_idx < max_planets_) {
            int pct_idx = 0;
            if (num_send_pcts_ > 1) {
                pct_idx = static_cast<int>(std::llround(clamped_ratio * static_cast<double>(num_send_pcts_))) - 1;
                pct_idx = std::max(0, std::min(num_send_pcts_ - 1, pct_idx));
            }
            recorded_id = 1 + pct_idx * pair_action_count_ + src_idx * max_planets_ + dst_idx;
        }
    } else {
        const int32_t src_cell = worldToCell(view.p_x[src_idx], view.p_y[src_idx]);
        const int32_t dst_cell = worldToCell(view.p_x[dst_idx], view.p_y[dst_idx]);
        int pct_idx = 0;
        if (num_send_pcts_ > 1) {
            pct_idx = static_cast<int>(std::llround(clamped_ratio * static_cast<double>(num_send_pcts_))) - 1;
            pct_idx = std::max(0, std::min(num_send_pcts_ - 1, pct_idx));
        }
        recorded_id = 1 + pct_idx * pair_action_count_ + src_cell * grid_cells_ + dst_cell;
    }

    actions_.emplace_back(recorded_id, player);
    applyEntitySendWithRatio(src_idx, dst_idx, cur_player, clamped_ratio);

    sim_step_ticks(sim_state_, 1);
    ++step_count_;
    updateTerminalState();

    turn_ = getNextPlayer(player, kGalconNumPlayer);
    updateLegalMask();
    return true;
}

bool GalconEnv::actRedirectByFleetId(Player player, int32_t fleet_id, int32_t dst_idx)
{
    if (done_ || player != turn_ || !enable_fleet_redirection_) { return false; }
    SimStateView view;
    sim_get_state_view(sim_state_, &view);
    if (dst_idx < 0 || dst_idx >= view.n_planets) { return false; }
    const int32_t cur_player = (player == Player::kPlayer1 ? 1 : 2);
    std::vector<FleetSnapshot> fr, en;
    collectSortedFleets(cur_player, fr, en, /*need_enemy=*/false);
    int32_t found_slot = -1;
    for (size_t i = 0; i < fr.size(); ++i) {
        if (fr[i].id == fleet_id) {
            found_slot = static_cast<int32_t>(i);
            break;
        }
    }
    if (found_slot < 0) { return false; }
    if (!sim_can_redirect(sim_state_, cur_player, fleet_id, view.p_id[dst_idx])) { return false; }
    int recorded_id = 0;
    if (is_entity_mode_ && found_slot < max_fleets_per_side_ && dst_idx < max_planets_) {
        recorded_id = 1 + num_send_pcts_ * pair_action_count_ + found_slot * max_planets_ + dst_idx;
    }
    actions_.emplace_back(recorded_id, player);
    sim_set_fleet_target_by_id(sim_state_, fleet_id, dst_idx);

    sim_step_ticks(sim_state_, 1);
    ++step_count_;
    updateTerminalState();

    turn_ = getNextPlayer(player, kGalconNumPlayer);
    updateLegalMask();
    return true;
}

bool GalconEnv::act(const std::vector<std::string>& action_string_args)
{
    if (action_string_args.size() == 2 && action_string_args[0].size() == 1) {
        const Player player = charToPlayer(action_string_args[0][0]);
        const std::string& tok = action_string_args[1];
        // Cross-mode entity tokens: "PS<src>-><dst>[@<pct>]", "PR<slot>-><dst>", "PF<fleet_id>-><dst>"
        if (tok.size() >= 4 && (tok[0] == 'P' || tok[0] == 'p') && tok.find("->") != std::string::npos) {
            const char kind = tok[1];
            const size_t arrow = tok.find("->");
            const int src_num = std::stoi(tok.substr(2, arrow - 2));
            std::string dst_part = tok.substr(arrow + 2);
            double pct_val = -1.0;
            const size_t at_pos = dst_part.find('@');
            if (at_pos != std::string::npos) {
                pct_val = std::stod(dst_part.substr(at_pos + 1));
                dst_part = dst_part.substr(0, at_pos);
            }
            const int dst_idx = std::stoi(dst_part);
            if (kind == 'S' || kind == 's') {
                const double ratio = (pct_val >= 0.0) ? (pct_val / 100.0) : send_ratio_;
                return actEntitySendWithExactRatio(player, src_num, dst_idx, ratio);
            }
            if (kind == 'F' || kind == 'f') {
                return actRedirectByFleetId(player, src_num, dst_idx);
            }
            if (kind == 'R' || kind == 'r') {
                if (is_entity_mode_) {
                    return act(GalconAction(action_string_args));
                }
                // Translate entity slot redirect into grid-mode env
                const int32_t cur_player = (player == Player::kPlayer1 ? 1 : 2);
                std::vector<FleetSnapshot> fr, en;
                collectSortedFleets(cur_player, fr, en, /*need_enemy=*/false);
                if (src_num < 0 || src_num >= static_cast<int>(fr.size())) { return false; }
                return actRedirectByFleetId(player, fr[static_cast<size_t>(src_num)].id, dst_idx);
            }
        }
        // Cross-mode grid tokens: "S<sx>,<sy>-><dx>,<dy>[@<pct>]" or "R<sx>,<sy>-><dx>,<dy>"
        if ((tok[0] == 'S' || tok[0] == 's' || tok[0] == 'R' || tok[0] == 'r') && tok.find("->") != std::string::npos) {
            const bool is_redir = (tok[0] == 'R' || tok[0] == 'r');
            const size_t arrow = tok.find("->");
            const std::string src_part = tok.substr(1, arrow - 1);
            std::string dst_part = tok.substr(arrow + 2);
            double pct_val = -1.0;
            const size_t at_pos = dst_part.find('@');
            if (at_pos != std::string::npos) {
                pct_val = std::stod(dst_part.substr(at_pos + 1));
                dst_part = dst_part.substr(0, at_pos);
            }
            const size_t sc = src_part.find(',');
            const size_t dc = dst_part.find(',');
            if (sc != std::string::npos && dc != std::string::npos) {
                const int sx = std::stoi(src_part.substr(0, sc));
                const int sy = std::stoi(src_part.substr(sc + 1));
                const int dx = std::stoi(dst_part.substr(0, dc));
                const int dy = std::stoi(dst_part.substr(dc + 1));
                const int32_t src_cell = sy * grid_width_ + sx;
                const int32_t dst_cell = dy * grid_width_ + dx;
                if (!is_redir && (pct_val >= 0.0 || is_entity_mode_)) {
                    const double ratio = (pct_val >= 0.0) ? (pct_val / 100.0) : send_ratio_;
                    if (is_entity_mode_) {
                        const int32_t cur_player = (player == Player::kPlayer1 ? 1 : 2);
                        const int32_t src_idx = findPlanetIdxAtCell(src_cell, cur_player);
                        const int32_t dst_idx = findPlanetIdxAtCell(dst_cell, -1);
                        return actEntitySendWithExactRatio(player, src_idx, dst_idx, ratio);
                    }
                    return actWithExactSendRatio(player, src_cell, dst_cell, ratio);
                }
                if (is_redir && is_entity_mode_) {
                    // Apply grid-style cell redirect faithfully in entity-mode env (for cross-mode H2H vs grid CNN)
                    if (done_ || player != turn_ || !enable_fleet_redirection_) { return false; }
                    const int32_t cur_player = (player == Player::kPlayer1 ? 1 : 2);
                    const int32_t dst_idx = findPlanetIdxAtCell(dst_cell, -1);
                    if (dst_idx < 0) { return false; }
                    SimStateView view;
                    sim_get_state_view(sim_state_, &view);
                    std::vector<FleetSnapshot> fr, en;
                    collectSortedFleets(cur_player, fr, en, /*need_enemy=*/false);
                    bool any = false;
                    for (const auto& f : fr) {
                        if (worldToCell(f.cx, f.cy) == src_cell &&
                            sim_can_redirect(sim_state_, cur_player, f.id, view.p_id[dst_idx])) {
                            sim_set_fleet_target_by_id(sim_state_, f.id, dst_idx);
                            any = true;
                        }
                    }
                    if (!any) { return false; }
                    actions_.emplace_back(0, player);
                    sim_step_ticks(sim_state_, 1);
                    ++step_count_;
                    updateTerminalState();
                    turn_ = getNextPlayer(player, kGalconNumPlayer);
                    updateLegalMask();
                    return true;
                }
            }
        }
    }
    return act(GalconAction(action_string_args));
}

std::vector<int> GalconEnv::getLegalPairActions() const
{
    std::vector<int> legal;
    if (done_) { return legal; }
    ensureLegalMask();
    legal.reserve(64);
    for (int id = 0; id < pair_policy_size_; ++id) {
        if (pair_legal_mask_[id]) { legal.push_back(id); }
    }
    return legal;
}

int GalconEnv::getMinLegalPctIdx(int src_cell) const
{
    if (src_cell < 0 || src_cell >= grid_cells_) { return -1; }
    ensureLegalMask();
    return static_cast<int>(cell_min_legal_pct_[src_cell]);
}

int GalconEnv::getRotatePairAction(int pair_action_id, utils::Rotation rotation) const
{
    assert(pair_action_id >= 0 && pair_action_id < pair_policy_size_);
    if (pair_action_id == 0 || is_entity_mode_) { return pair_action_id; }
    const int offset = pair_action_id - 1;
    const int layer = offset / pair_action_count_;
    const int rem = offset % pair_action_count_;
    const int src = rem / grid_cells_;
    const int dst = rem % grid_cells_;
    const int rot_src = getRotatePosition(src, rotation);
    const int rot_dst = getRotatePosition(dst, rotation);
    return 1 + layer * pair_action_count_ + rot_src * grid_cells_ + rot_dst;
}

int GalconEnv::getNumActivePlanets() const
{
    if (!sim_state_) { return 0; }
    SimStateView view;
    sim_get_state_view(sim_state_, &view);
    return std::min(static_cast<int>(view.n_planets), max_planets_);
}

void GalconEnv::getLegalMultiselectMasksForPlayer(int32_t cur_player, int32_t target_idx, uint64_t& out_planet_mask, uint64_t& out_fleet_mask) const
{
    out_planet_mask = 0ULL;
    out_fleet_mask = 0ULL;
    if (done_ || !sim_state_) { return; }
    SimStateView view;
    sim_get_state_view(sim_state_, &view);
    const int32_t np = std::min(view.n_planets, std::min(static_cast<int32_t>(max_planets_), 64));
    if (target_idx < 0 || target_idx >= np) { return; }

    int32_t p_flags[64]{};
    double p_region[64]{};
    int32_t player_team[SIM_MAX_PLAYERS]{};
    sim_get_planet_flags(sim_state_, p_flags, np);
    sim_get_planet_region(sim_state_, p_region, np);
    sim_get_player_teams(sim_state_, player_team, SIM_MAX_PLAYERS);

    const double max_ratio = (num_send_pcts_ > 1) ? 1.0 : send_ratio_;
    for (int32_t i = 0; i < np; ++i) {
        if (!canSendPair(cur_player, i, target_idx, view.p_owner, p_flags, p_region, player_team)) { continue; }
        const double ships = view.p_ships[i];
        if (ships <= 0.0) { continue; }
        const double to_send = computeSendShips(ships, max_ratio);
        if (to_send >= min_send_ships_ && to_send > 0.0) {
            out_planet_mask |= (1ULL << static_cast<unsigned>(i));
        }
    }

    if (enable_fleet_redirection_ && view.n_fleets > 0) {
        std::vector<FleetSnapshot> fr, en;
        collectSortedFleets(cur_player, fr, en, /*need_enemy=*/false);
        const int32_t n_slots = std::min(static_cast<int32_t>(fr.size()), std::min(static_cast<int32_t>(max_fleets_per_side_), 64));
        for (int32_t s = 0; s < n_slots; ++s) {
            const auto& fl = fr[static_cast<size_t>(s)];
            if (canRedirectTo(cur_player, fl.region, fl.tgt_idx, target_idx, view.p_owner, p_flags, p_region, player_team)) {
                out_fleet_mask |= (1ULL << static_cast<unsigned>(s));
            }
        }
    }
}

void GalconEnv::getLegalMultiselectMasks(int32_t target_idx, uint64_t& out_planet_mask, uint64_t& out_fleet_mask) const
{
    const int32_t cur_player = (turn_ == Player::kPlayer1 ? 1 : 2);
    getLegalMultiselectMasksForPlayer(cur_player, target_idx, out_planet_mask, out_fleet_mask);
}

void GalconEnv::getBaseLegalMultiselectState(uint64_t& out_base_planet_mask, uint64_t& out_base_fleet_mask, int32_t out_fleet_targets[64]) const
{
    out_base_planet_mask = 0ULL;
    out_base_fleet_mask = 0ULL;
    for (int i = 0; i < 64; ++i) { out_fleet_targets[i] = -1; }
    if (done_ || !sim_state_) { return; }
    const int32_t cur_player = (turn_ == Player::kPlayer1 ? 1 : 2);
    SimStateView view;
    sim_get_state_view(sim_state_, &view);
    const int32_t np = std::min(view.n_planets, std::min(static_cast<int32_t>(max_planets_), 64));
    int32_t p_flags[64]{};
    double p_region[64]{};
    int32_t player_team[SIM_MAX_PLAYERS]{};
    if (np > 0) {
        sim_get_planet_flags(sim_state_, p_flags, np);
        sim_get_planet_region(sim_state_, p_region, np);
    }
    sim_get_player_teams(sim_state_, player_team, SIM_MAX_PLAYERS);

    const double max_ratio = (num_send_pcts_ > 1) ? 1.0 : send_ratio_;
    for (int32_t i = 0; i < np; ++i) {
        if (view.p_owner[i] != cur_player) { continue; }
        const double ships = view.p_ships[i];
        if (ships <= 0.0) { continue; }
        const double to_send = computeSendShips(ships, max_ratio);
        if (to_send >= min_send_ships_ && to_send > 0.0) {
            bool has_tgt = (active_game_mode_ == SIM_MODE_CLASSIC);
            if (!has_tgt) {
                for (int32_t j = 0; j < np; ++j) {
                    if (canSendPair(cur_player, i, j, view.p_owner, p_flags, p_region, player_team)) {
                        has_tgt = true;
                        break;
                    }
                }
            }
            if (has_tgt) {
                out_base_planet_mask |= (1ULL << static_cast<unsigned>(i));
            }
        }
    }
    if (enable_fleet_redirection_ && view.n_fleets > 0) {
        std::vector<FleetSnapshot> fr, en;
        collectSortedFleets(cur_player, fr, en, /*need_enemy=*/false);
        const int32_t n_slots = std::min(static_cast<int32_t>(fr.size()), std::min(static_cast<int32_t>(max_fleets_per_side_), 64));
        for (int32_t s = 0; s < n_slots; ++s) {
            const auto& fl = fr[static_cast<size_t>(s)];
            bool has_tgt = (active_game_mode_ == SIM_MODE_CLASSIC);
            if (!has_tgt) {
                for (int32_t j = 0; j < np; ++j) {
                    if (canRedirectTo(cur_player, fl.region, fl.tgt_idx, j, view.p_owner, p_flags, p_region, player_team)) {
                        has_tgt = true;
                        break;
                    }
                }
            }
            if (has_tgt) {
                out_base_fleet_mask |= (1ULL << static_cast<unsigned>(s));
                out_fleet_targets[s] = fl.tgt_idx;
            }
        }
    }
}

int GalconEnv::getMinLegalPctIdxForPlanetMask(uint64_t planet_mask) const
{
    if (planet_mask == 0ULL || num_send_pcts_ <= 1) { return 0; }
    ensureLegalMask();
    int min_pct = num_send_pcts_;
    const int limit = std::min(grid_cells_, 64);
    for (int i = 0; i < limit; ++i) {
        if ((planet_mask & (1ULL << static_cast<unsigned>(i))) == 0ULL) { continue; }
        const int mp = static_cast<int>(cell_min_legal_pct_[static_cast<size_t>(i)]);
        if (mp >= 0 && mp < min_pct) { min_pct = mp; }
    }
    return (min_pct < num_send_pcts_) ? min_pct : 0;
}

void GalconEnv::getMultiselectGeometry(int32_t target_idx, std::vector<float>& out_dist, std::vector<float>& out_already_tgt) const
{
    const int total = max_planets_ + max_fleets_per_side_;
    out_dist.assign(static_cast<size_t>(total), 0.0f);
    out_already_tgt.assign(static_cast<size_t>(total), 0.0f);
    if (!sim_state_ || target_idx < 0) { return; }
    SimStateView view;
    sim_get_state_view(sim_state_, &view);
    const int32_t np = std::min(view.n_planets, static_cast<int32_t>(max_planets_));
    if (target_idx >= np) { return; }

    const double tx = view.p_x[target_idx];
    const double ty = view.p_y[target_idx];
    const double inv_scale = 1.0 / std::max(1.0, 2.0 * std::max(episode_half_x_, episode_half_y_));
    for (int32_t i = 0; i < np; ++i) {
        const double dx = view.p_x[i] - tx;
        const double dy = view.p_y[i] - ty;
        out_dist[static_cast<size_t>(i)] = static_cast<float>(std::hypot(dx, dy) * inv_scale);
        out_already_tgt[static_cast<size_t>(i)] = (i == target_idx) ? 1.0f : 0.0f;
    }

    const int32_t cur_player = (turn_ == Player::kPlayer1 ? 1 : 2);
    if (view.n_fleets > 0) {
        std::vector<FleetSnapshot> fr, en;
        collectSortedFleets(cur_player, fr, en, /*need_enemy=*/false);
        const int32_t n_slots = std::min(static_cast<int32_t>(fr.size()), static_cast<int32_t>(max_fleets_per_side_));
        for (int32_t s = 0; s < n_slots; ++s) {
            const double dx = fr[static_cast<size_t>(s)].cx - tx;
            const double dy = fr[static_cast<size_t>(s)].cy - ty;
            out_dist[static_cast<size_t>(max_planets_ + s)] = static_cast<float>(std::hypot(dx, dy) * inv_scale);
            out_already_tgt[static_cast<size_t>(max_planets_ + s)] = (fr[static_cast<size_t>(s)].tgt_idx == target_idx) ? 1.0f : 0.0f;
        }
    }
}

std::vector<GalconAction> GalconEnv::getLegalActions() const
{
    std::vector<GalconAction> legal;
    if (done_) { return legal; }
    ensureLegalMask();
    if (enable_multiselect_) {
        legal.push_back(GalconAction::makeMultiselect(turn_, -1, 0, 0ULL, 0ULL));
        const int np = getNumActivePlanets();
        const int default_pct = (num_send_pcts_ <= 1) ? 0 : (num_send_pcts_ / 2 - 1);
        for (int j = 0; j < np; ++j) {
            if (!pair_legal_mask_[static_cast<size_t>(1 + j)]) { continue; }
            uint64_t pmask = 0ULL, fmask = 0ULL;
            getLegalMultiselectMasks(j, pmask, fmask);
            if (multiselect_allow_joint_) {
                if (pmask != 0ULL || fmask != 0ULL) {
                    const int pct = std::max(default_pct, getMinLegalPctIdxForPlanetMask(pmask));
                    legal.push_back(GalconAction::makeMultiselect(turn_, static_cast<int16_t>(j), static_cast<int8_t>(pct), pmask, fmask));
                }
            } else {
                if (pmask != 0ULL) {
                    const int pct = std::max(default_pct, getMinLegalPctIdxForPlanetMask(pmask));
                    legal.push_back(GalconAction::makeMultiselect(turn_, static_cast<int16_t>(j), static_cast<int8_t>(pct), pmask, 0ULL));
                }
                if (fmask != 0ULL) {
                    legal.push_back(GalconAction::makeMultiselect(turn_, static_cast<int16_t>(j), 0, 0ULL, fmask));
                }
            }
        }
        return legal;
    }
    if (num_send_pcts_ == 1) {
        legal.reserve(64);
        for (int id = 0; id < pair_policy_size_; ++id) {
            if (pair_legal_mask_[id]) { legal.emplace_back(id, turn_); }
        }
        return legal;
    }

    legal.reserve(static_cast<size_t>(num_send_pcts_) * 32 + 16);
    if (pair_legal_mask_[0]) { legal.emplace_back(0, turn_); }
    for (int rem = 0; rem < pair_action_count_; ++rem) {
        if (!pair_legal_mask_[1 + rem]) { continue; }
        const int src_cell = rem / grid_cells_;
        const int min_pct = static_cast<int>(cell_min_legal_pct_[src_cell]);
        if (min_pct < 0) { continue; }
        for (int k = min_pct; k < num_send_pcts_; ++k) {
            legal.emplace_back(1 + k * pair_action_count_ + rem, turn_);
        }
    }
    if (enable_fleet_redirection_) {
        for (int rem = 0; rem < redir_action_count_; ++rem) {
            if (pair_legal_mask_[1 + pair_action_count_ + rem]) {
                legal.emplace_back(1 + num_send_pcts_ * pair_action_count_ + rem, turn_);
            }
        }
    }
    return legal;
}

bool GalconEnv::isLegalAction(const GalconAction& action) const
{
    if (done_) { return false; }
    if (action.getPlayer() != turn_) { return false; }
    ensureLegalMask();
    if (enable_multiselect_ || action.isMultiselect()) {
        if (action.getActionID() == 0 && (!action.isMultiselect() || action.getMsTargetIdx() < 0)) {
            return pair_legal_mask_[0] != 0;
        }
        if (!action.isMultiselect()) { return false; }
        const int tgt = static_cast<int>(action.getMsTargetIdx());
        const uint64_t pmask = action.getMsPlanetMask();
        const uint64_t fmask = action.getMsFleetMask();
        if (tgt < 0 || (pmask == 0ULL && fmask == 0ULL)) { return pair_legal_mask_[0] != 0; }
        if (!multiselect_allow_joint_ && pmask != 0ULL && fmask != 0ULL) { return false; }
        if (tgt >= getNumActivePlanets()) { return false; }
        uint64_t legal_p = 0ULL, legal_f = 0ULL;
        getLegalMultiselectMasks(tgt, legal_p, legal_f);
        if ((pmask & ~legal_p) != 0ULL) { return false; }
        if ((fmask & ~legal_f) != 0ULL) { return false; }
        if (pmask != 0ULL) {
            const int pct = static_cast<int>(action.getMsPctIdx());
            if (pct < 0 || pct >= num_send_pcts_) { return false; }
            if (pct < getMinLegalPctIdxForPlanetMask(pmask)) { return false; }
        }
        return true;
    }
    const int id = action.getActionID();
    if (id < 0 || id >= total_num_actions_) { return false; }
    if (id == 0) { return pair_legal_mask_[0] != 0; }
    const int offset = id - 1;
    const int send_block = num_send_pcts_ * pair_action_count_;
    if (offset < send_block) {
        const int layer = offset / pair_action_count_;
        const int rem = offset % pair_action_count_;
        if (!pair_legal_mask_[1 + rem]) { return false; }
        const int src_cell = rem / grid_cells_;
        const int min_pct = static_cast<int>(cell_min_legal_pct_[src_cell]);
        return (min_pct >= 0 && layer >= min_pct);
    }
    if (enable_fleet_redirection_) {
        const int rem = offset - send_block;
        if (rem >= 0 && rem < redir_action_count_) {
            return pair_legal_mask_[1 + pair_action_count_ + rem] != 0;
        }
    }
    return false;
}

float GalconEnv::getEvalScore(bool is_resign) const
{
    if (is_resign) {
        Player result = getNextPlayer(turn_, kGalconNumPlayer);
        switch (result) {
            case Player::kPlayer1: return 1.0f;
            case Player::kPlayer2: return -1.0f;
            default: return 0.0f;
        }
    }
    return done_ ? terminal_score_ : 0.0f;
}

utils::Rotation GalconEnv::effectiveRotation(utils::Rotation rotation) const
{
    if (grid_width_ == grid_height_) { return rotation; }
    // Restrict rectangular grids to the 4 axis-aligned X/Y reflections
    switch (rotation) {
        case utils::Rotation::kRotationNone:
        case utils::Rotation::kRotation90:
            return utils::Rotation::kRotationNone;
        case utils::Rotation::kRotation180:
        case utils::Rotation::kRotation270:
            return utils::Rotation::kRotation180;
        case utils::Rotation::kHorizontalRotation:
        case utils::Rotation::kHorizontalRotation90:
            return utils::Rotation::kHorizontalRotation;
        case utils::Rotation::kHorizontalRotation180:
        case utils::Rotation::kHorizontalRotation270:
            return utils::Rotation::kHorizontalRotation180;
        default:
            return utils::Rotation::kRotationNone;
    }
}

void GalconEnv::rotateUnitCoords(utils::Rotation rotation, float u, float v, float& out_u, float& out_v)
{
    switch (rotation) {
        case utils::Rotation::kRotationNone:
            out_u = u;
            out_v = v;
            break;
        case utils::Rotation::kRotation90:
            out_u = v;
            out_v = 1.0f - u;
            break;
        case utils::Rotation::kRotation180:
            out_u = 1.0f - u;
            out_v = 1.0f - v;
            break;
        case utils::Rotation::kRotation270:
            out_u = 1.0f - v;
            out_v = u;
            break;
        case utils::Rotation::kHorizontalRotation:
            out_u = u;
            out_v = 1.0f - v;
            break;
        case utils::Rotation::kHorizontalRotation90:
            out_u = 1.0f - v;
            out_v = 1.0f - u;
            break;
        case utils::Rotation::kHorizontalRotation180:
            out_u = 1.0f - u;
            out_v = v;
            break;
        case utils::Rotation::kHorizontalRotation270:
            out_u = v;
            out_v = u;
            break;
        default:
            out_u = u;
            out_v = v;
            break;
    }
}

void GalconEnv::rotateSignedCoords(utils::Rotation rotation, float x, float y, float& out_x, float& out_y)
{
    switch (rotation) {
        case utils::Rotation::kRotationNone:
            out_x = x;
            out_y = y;
            break;
        case utils::Rotation::kRotation90:
            out_x = y;
            out_y = -x;
            break;
        case utils::Rotation::kRotation180:
            out_x = -x;
            out_y = -y;
            break;
        case utils::Rotation::kRotation270:
            out_x = -y;
            out_y = x;
            break;
        case utils::Rotation::kHorizontalRotation:
            out_x = x;
            out_y = -y;
            break;
        case utils::Rotation::kHorizontalRotation90:
            out_x = -y;
            out_y = -x;
            break;
        case utils::Rotation::kHorizontalRotation180:
            out_x = -x;
            out_y = y;
            break;
        case utils::Rotation::kHorizontalRotation270:
            out_x = y;
            out_y = x;
            break;
        default:
            out_x = x;
            out_y = y;
            break;
    }
}

int GalconEnv::getRotatePosition(int position, utils::Rotation rotation) const
{
    assert(position >= 0 && position < grid_cells_);
    if (is_entity_mode_) { return position; }
    const utils::Rotation eff = effectiveRotation(rotation);
    if (grid_width_ == grid_height_) {
        return utils::getPositionByRotating(eff, position, grid_width_);
    }
    const int x = position % grid_width_;
    const int y = position / grid_width_;
    int rx = x;
    int ry = y;
    switch (eff) {
        case utils::Rotation::kRotationNone:
            break;
        case utils::Rotation::kRotation180:
            rx = grid_width_ - 1 - x;
            ry = grid_height_ - 1 - y;
            break;
        case utils::Rotation::kHorizontalRotation:
            ry = grid_height_ - 1 - y;
            break;
        case utils::Rotation::kHorizontalRotation180:
            rx = grid_width_ - 1 - x;
            break;
        default:
            break;
    }
    return ry * grid_width_ + rx;
}

int GalconEnv::getRotateAction(int action_id, utils::Rotation rotation) const
{
    assert(action_id >= 0 && action_id < total_num_actions_);
    if (action_id == 0 || is_entity_mode_) { return action_id; }
    const int offset = action_id - 1;
    const int layer = offset / pair_action_count_;
    const int rem = offset % pair_action_count_;
    const int src = rem / grid_cells_;
    const int dst = rem % grid_cells_;
    const int rot_src = getRotatePosition(src, rotation);
    const int rot_dst = getRotatePosition(dst, rotation);
    return 1 + layer * pair_action_count_ + rot_src * grid_cells_ + rot_dst;
}

std::vector<float> GalconEnv::getEntityFeatures(utils::Rotation rotation) const
{
    const int total_ch = getNumInputChannels(); // 30 + 2 = 32
    const int n_tok = entity_tokens_;           // max_planets_ + 2 * max_fleets_per_side_
    std::vector<float> features(static_cast<size_t>(total_ch) * static_cast<size_t>(n_tok), 0.0f);
    if (!sim_state_) { return features; }

    auto set = [&](int ch, int tok, float val) {
        features[static_cast<size_t>(ch) * static_cast<size_t>(n_tok) + static_cast<size_t>(tok)] = val;
    };

    const int32_t cur_player = (turn_ == Player::kPlayer1 ? 1 : 2);
    const int32_t opp_player = 3 - cur_player;
    SimStateView view;
    sim_get_state_view(sim_state_, &view);
    const int32_t np = std::min(view.n_planets, static_cast<int32_t>(max_planets_));

    std::vector<FleetSnapshot> fr_fleets, en_fleets;
    collectSortedFleets(cur_player, fr_fleets, en_fleets);

    double total_all_ships = 0.0, total_my_ships = 0.0, total_en_ships = 0.0;
    double total_all_prod = 0.0, total_my_prod = 0.0, total_en_prod = 0.0;
    for (int32_t i = 0; i < np; ++i) {
        total_all_ships += view.p_ships[i];
        total_all_prod += view.p_prod[i];
        if (view.p_owner[i] == cur_player) {
            total_my_ships += view.p_ships[i];
            total_my_prod += view.p_prod[i];
        } else if (view.p_owner[i] == opp_player) {
            total_en_ships += view.p_ships[i];
            total_en_prod += view.p_prod[i];
        }
    }

    const bool is_v2_plus = (feature_version_ >= 2 && feature_version_ <= 7);
    const bool is_v4_plus = (feature_version_ >= 4 && feature_version_ <= 7);
    const bool is_v5 = (feature_version_ == 5);
    const bool is_v6 = (feature_version_ == 6);
    const bool is_v7 = (feature_version_ == 7);
    const bool is_v6_or_7 = (is_v6 || is_v7);
    const int n_buckets = is_v2_plus ? 0 : static_cast<int>(bucket_lowers_.size());
    std::vector<double> inc_fr(static_cast<size_t>(np) * static_cast<size_t>(n_buckets), 0.0);
    std::vector<double> inc_en(static_cast<size_t>(np) * static_cast<size_t>(n_buckets), 0.0);
    const double speed = std::max(1e-6, fleet_speed_);
    const double pos_scale = 1.0 / (4.0 * speed);

    auto accumulate_fleets = [&](const std::vector<FleetSnapshot>& fls, bool is_friendly) {
        for (const auto& f : fls) {
            total_all_ships += f.ships;
            if (is_friendly) {
                total_my_ships += f.ships;
            } else {
                total_en_ships += f.ships;
            }
            if (!is_v2_plus && f.tgt_idx >= 0 && f.tgt_idx < np) {
                const double dx = view.p_x[f.tgt_idx] - f.cx;
                const double dy = view.p_y[f.tgt_idx] - f.cy;
                const double dist = std::hypot(dx, dy);
                const double eta = std::max(0.0, dist - view.p_radius[f.tgt_idx] - kShipRadius) / speed;
                for (int b = 0; b < n_buckets; ++b) {
                    if (eta >= bucket_lowers_[static_cast<size_t>(b)] && eta < bucket_uppers_[static_cast<size_t>(b)]) {
                        if (is_friendly) {
                            inc_fr[static_cast<size_t>(f.tgt_idx) * static_cast<size_t>(n_buckets) + static_cast<size_t>(b)] += f.ships;
                        } else {
                            inc_en[static_cast<size_t>(f.tgt_idx) * static_cast<size_t>(n_buckets) + static_cast<size_t>(b)] += f.ships;
                        }
                        break;
                    }
                }
            }
        }
    };
    accumulate_fleets(fr_fleets, true);
    accumulate_fleets(en_fleets, false);

    const float inv_all_ships = static_cast<float>(1.0 / std::max(total_all_ships, 1.0));
    const float inv_all_prod = static_cast<float>(1.0 / std::max(total_all_prod, 1.0));
    const float my_ships_share = static_cast<float>(total_my_ships / std::max(total_my_ships + total_en_ships, 1.0));
    const float my_prod_share = static_cast<float>(total_my_prod / std::max(total_my_prod + total_en_prod, 1.0));
    // Channel 9: permanently 0.0f in v1 (step_frac disabled); repurposed as total_player_ships_log in v2/v3.
    const float num_planets_log = static_cast<float>(std::log(static_cast<double>(std::max(2, np))) / std::log(64.0));
    const float total_player_ships_log = static_cast<float>(std::log1p((total_my_ships + total_en_ships) / 100.0) / 3.0);
    const float total_player_prod_log = static_cast<float>(std::log1p((total_my_prod + total_en_prod) / 200.0) / 3.0);

    // Planet tokens: 0 .. np - 1
    for (int32_t i = 0; i < np; ++i) {
        float rx = 0.0f, ry = 0.0f;
        rotateSignedCoords(rotation, static_cast<float>(view.p_x[i] * pos_scale), static_cast<float>(view.p_y[i] * pos_scale), rx, ry);
        const int32_t own = view.p_owner[i];
        const double ships = std::max(0.0, view.p_ships[i]);
        const double prod = std::max(0.0, view.p_prod[i]);
        const double wall_clear = std::max(0.0, std::min(episode_half_x_ - std::abs(view.p_x[i]), episode_half_y_ - std::abs(view.p_y[i]))) / speed;
        const float ships_log_v = static_cast<float>(std::log1p(ships / 25.0) / 3.0);
        const float prod_v = static_cast<float>(prod / 100.0);

        set(0, i, 1.0f);
        set(1, i, rx);
        set(2, i, ry);
        set(3, i, (own == cur_player) ? 1.0f : 0.0f);
        set(4, i, (own == opp_player) ? 1.0f : 0.0f);
        set(5, i, (own == 0) ? 1.0f : 0.0f);
        set(6, i, ships_log_v);
        set(7, i, static_cast<float>(ships) * inv_all_ships);
        set(8, i, static_cast<float>(view.p_radius[i] / speed));
        set(9, i, is_v2_plus ? total_player_ships_log : 0.0f);
        set(10, i, prod_v);
        set(11, i, static_cast<float>(prod) * inv_all_prod);
        set(12, i, my_ships_share);
        set(13, i, my_prod_share);
        set(14, i, num_planets_log);
        set(15, i, static_cast<float>(std::log1p(wall_clear) / 3.0));
        if (!is_v2_plus) {
            for (int b = 0; b < n_buckets; ++b) {
                set(16 + b, i, static_cast<float>(std::log1p(inc_fr[static_cast<size_t>(i) * static_cast<size_t>(n_buckets) + static_cast<size_t>(b)] / 25.0) / 3.0));
                set(16 + n_buckets + b, i, static_cast<float>(std::log1p(inc_en[static_cast<size_t>(i) * static_cast<size_t>(n_buckets) + static_cast<size_t>(b)] / 25.0) / 3.0));
            }
        } else {
            // Compact v2_core channels 16..22: global prod scale + per-owner planet ships & prod
            set(16, i, total_player_prod_log);
            set(17, i, (own == cur_player) ? ships_log_v : 0.0f);
            set(18, i, (own == opp_player) ? ships_log_v : 0.0f);
            set(19, i, (own == 0) ? ships_log_v : 0.0f);
            set(20, i, (own == cur_player) ? prod_v : 0.0f);
            set(21, i, (own == opp_player) ? prod_v : 0.0f);
            set(22, i, (own == 0) ? prod_v : 0.0f);
        }
    }

    if (is_v2_plus) {
        // Compact v2_core bucket layout:
        //   ch 23..29: 4-slice inc_friendly[0..6]       [0, 0.25, 0.75, 1.5, 3, 5, 8, inf)
        //   ch 30..36: 4-slice inc_enemy[0..6]
        //   ch 37..43: 4-slice nearby_fleet_friendly[0..6]
        //   ch 44..50: 4-slice nearby_fleet_enemy[0..6]
        //   ch 51..56: nearby_planet_friendly[0..5]     [0, 1, 2, 3.5, 5.5, 8, inf)
        //   ch 57..62: nearby_planet_enemy[0..5]
        static constexpr double kSliceOff[4] = {-0.75, -0.25, 0.25, 0.85};
        static constexpr double kSliceWt[4] = {0.20, 0.30, 0.30, 0.20};
        auto find_fb7 = [](double t) -> int {
            if (t < 0.25) { return 0; }
            if (t < 0.75) { return 1; }
            if (t < 1.50) { return 2; }
            if (t < 3.00) { return 3; }
            if (t < 5.00) { return 4; }
            if (t < 8.00) { return 5; }
            return 6;
        };
        auto find_pb6 = [](double t) -> int {
            if (t < 1.0) { return 0; }
            if (t < 2.0) { return 1; }
            if (t < 3.5) { return 2; }
            if (t < 5.5) { return 3; }
            if (t < 8.0) { return 4; }
            return 5;
        };

        double inc4_fr[64 * 7];
        double inc4_en[64 * 7];
        double near_f_fr[64 * 7];
        double near_f_en[64 * 7];
        double near_p_fr[64 * 6];
        double near_p_en[64 * 6];
        double en_2s_threat[64];
        double fr_2s_threat[64];
        std::memset(inc4_fr, 0, static_cast<size_t>(np) * 7 * sizeof(double));
        std::memset(inc4_en, 0, static_cast<size_t>(np) * 7 * sizeof(double));
        std::memset(near_f_fr, 0, static_cast<size_t>(np) * 7 * sizeof(double));
        std::memset(near_f_en, 0, static_cast<size_t>(np) * 7 * sizeof(double));
        std::memset(near_p_fr, 0, static_cast<size_t>(np) * 6 * sizeof(double));
        std::memset(near_p_en, 0, static_cast<size_t>(np) * 6 * sizeof(double));
        std::memset(en_2s_threat, 0, static_cast<size_t>(np) * sizeof(double));
        std::memset(fr_2s_threat, 0, static_cast<size_t>(np) * sizeof(double));

        const bool has_cache = (cached_calib_geom_ && cached_calib_geom_->np == np && cached_calib_geom_->raw_dist_v2.size() == static_cast<size_t>(np) * static_cast<size_t>(np));
        auto get_raw_d = [&](int32_t i, int32_t j) -> float {
            if (has_cache) { return cached_calib_geom_->raw_dist_v2[static_cast<size_t>(i) * static_cast<size_t>(np) + static_cast<size_t>(j)]; }
            const double dx = view.p_x[j] - view.p_x[i];
            const double dy = view.p_y[j] - view.p_y[i];
            const double d = std::sqrt(dx * dx + dy * dy);
            return static_cast<float>(std::max(0.0, d - view.p_radius[i] - view.p_radius[j]));
        };

        const double inv_speed = 1.0 / speed;
        for (int32_t i = 0; i < np; ++i) {
            const int32_t own = view.p_owner[i];
            if (own != cur_player && own != opp_player) { continue; }
            const double sh = std::max(0.0, view.p_ships[i]);
            if (sh <= 0.0) { continue; }
            double* dst = (own == cur_player) ? near_p_fr : near_p_en;
            for (int32_t j = 0; j < np; ++j) {
                if (i == j) { continue; }
                const int b = find_pb6(static_cast<double>(get_raw_d(i, j)) * inv_speed);
                dst[static_cast<size_t>(j) * 6 + static_cast<size_t>(b)] += sh;
            }
        }

        const double inv_turn_rate = 1.0 / kShipTurnRate;
        auto accum_v2_fleets = [&](const std::vector<FleetSnapshot>& fls, bool is_fr) {
            double* near_arr = is_fr ? near_f_fr : near_f_en;
            double* inc_arr = is_fr ? inc4_fr : inc4_en;
            for (const auto& f : fls) {
                if (f.ships <= 0.0) { continue; }
                double hx = 0.0, hy = 0.0;
                bool has_heading = false;
                if (f.tgt_idx >= 0 && f.tgt_idx < np) {
                    const double tdx = view.p_x[f.tgt_idx] - f.cx;
                    const double tdy = view.p_y[f.tgt_idx] - f.cy;
                    const double td2 = tdx * tdx + tdy * tdy;
                    if (td2 > 1e-12) {
                        const double inv_td = 1.0 / std::sqrt(td2);
                        hx = tdx * inv_td;
                        hy = tdy * inv_td;
                        has_heading = true;
                    }
                }
                const double r_t = std::max(0.0, f.radius) * inv_speed;
                const bool multi = (f.ships >= 3.0 && f.radius > 1.5);
                for (int32_t j = 0; j < np; ++j) {
                    const double dx = view.p_x[j] - f.cx;
                    const double dy = view.p_y[j] - f.cy;
                    const double d = std::sqrt(dx * dx + dy * dy);
                    double turn_dt = 0.0;
                    if (has_heading && j != f.tgt_idx && d > 1e-6) {
                        const double cos_a = std::max(-1.0, std::min(1.0, (hx * dx + hy * dy) / d));
                        if (cos_a < 0.999999) {
                            const double theta = std::acos(cos_a);
                            const double sin_a = std::sqrt(std::max(0.0, 1.0 - cos_a * cos_a));
                            // Exact constant-speed circular-arc net delay: (theta - sin(theta)) / omega
                            turn_dt = std::max(0.0, theta - sin_a) * inv_turn_rate;
                        }
                    }
                    const double raw_eta_mid = std::max(0.0, d - view.p_radius[j] - kShipRadius) * inv_speed;
                    const double eff_mid_eta = raw_eta_mid + turn_dt * std::min(1.0, raw_eta_mid * 2.0);
                    if (eff_mid_eta < 2.0 && (!is_v6_or_7 || f.tgt_idx != j)) {
                        if (is_fr) {
                            fr_2s_threat[static_cast<size_t>(j)] += f.ships;
                        } else {
                            en_2s_threat[static_cast<size_t>(j)] += f.ships;
                        }
                    }
                    if (multi) {
                        for (int s = 0; s < 4; ++s) {
                            const double raw_e = std::max(0.0, raw_eta_mid + kSliceOff[s] * r_t);
                            // Taper turn_dt linearly to 0 as raw_e -> 0 so touching/surrounding ships snap instantaneously (<0.25s).
                            const double e_near = raw_e + turn_dt * std::min(1.0, raw_e * 2.0);
                            const double w = f.ships * kSliceWt[s];
                            near_arr[static_cast<size_t>(j) * 7 + static_cast<size_t>(find_fb7(e_near))] += w;
                            if (j == f.tgt_idx) { inc_arr[static_cast<size_t>(j) * 7 + static_cast<size_t>(find_fb7(raw_e))] += w; }
                        }
                    } else {
                        near_arr[static_cast<size_t>(j) * 7 + static_cast<size_t>(find_fb7(eff_mid_eta))] += f.ships;
                        if (j == f.tgt_idx) { inc_arr[static_cast<size_t>(j) * 7 + static_cast<size_t>(find_fb7(raw_eta_mid))] += f.ships; }
                    }
                }
            }
        };
        accum_v2_fleets(fr_fleets, true);
        accum_v2_fleets(en_fleets, false);

        for (int32_t i = 0; i < np; ++i) {
            const size_t base7 = static_cast<size_t>(i) * 7;
            for (int b = 0; b < 7; ++b) {
                const double v0 = inc4_fr[base7 + static_cast<size_t>(b)];
                const double v1 = inc4_en[base7 + static_cast<size_t>(b)];
                const double v2 = near_f_fr[base7 + static_cast<size_t>(b)];
                const double v3 = near_f_en[base7 + static_cast<size_t>(b)];
                if (v0 > 0.0) { set(23 + b, i, static_cast<float>(std::log1p(v0 * 0.04) / 3.0)); }
                if (v1 > 0.0) { set(30 + b, i, static_cast<float>(std::log1p(v1 * 0.04) / 3.0)); }
                if (v2 > 0.0) { set(37 + b, i, static_cast<float>(std::log1p(v2 * 0.04) / 3.0)); }
                if (v3 > 0.0) { set(44 + b, i, static_cast<float>(std::log1p(v3 * 0.04) / 3.0)); }
            }
            const size_t base6 = static_cast<size_t>(i) * 6;
            for (int b = 0; b < 6; ++b) {
                const double p0 = near_p_fr[base6 + static_cast<size_t>(b)];
                const double p1 = near_p_en[base6 + static_cast<size_t>(b)];
                if (p0 > 0.0) { set(51 + b, i, static_cast<float>(std::log1p(p0 * 0.04) / 3.0)); }
                if (p1 > 0.0) { set(57 + b, i, static_cast<float>(std::log1p(p1 * 0.04) / 3.0)); }
            }
        }

        if (feature_version_ >= 3 && feature_version_ <= 5) {
            // Perfected DiscreteFlow 0.25s tunnel-tree FullAttack (v3/v4/v5):
            //   - Computes exact 0.5-second granularity target net ships over [0.5s .. 12.0s] (24 bins) + min_net + end_net.
            //   - Validated on 240 unseen real 20 Hz GalconSim scenarios (6p..34p): -44% MAE, -54% MinMAE, 97.4% OwnAcc, ~153 us/20p state.
            //   - v3: ch 63..64 (min_net, end_net)
            //   - v4: ch 63..64 (min_net, end_net) + ch 75..76 (3.0s, 6.0s)
            //   - v5: ch 63..64 (min_net, end_net) + ch 76..87 (12-bucket FullAttack net-ships timeline pooled from exact 0.5s output)
            static constexpr int kFaTicks = 48; // 12.0s at 0.25s
            static constexpr int kFaBins = 24;  // 0.5s .. 12.0s
            static constexpr float kFaTickSec = 0.25f;
            static constexpr float kProdDiv = 50.0f;
            const float inv_tick_dist = 1.0f / (static_cast<float>(speed) * kFaTickSec);
            const float prod_per_tick = kFaTickSec / kProdDiv;
            const float relay_dist = kFaRelayCostSec * static_cast<float>(speed);

            const MapCalibGeom* cg = (cached_calib_geom_ && cached_calib_geom_->np == np) ? cached_calib_geom_.get() : nullptr;

            const float asym_detour = is_g3_rules_ ? (0.45f * kFaAsymDetour) : kFaAsymDetour;
            const float small_peak = is_g3_rules_ ? (0.25f * kFaSmallPeak) : kFaSmallPeak;
            auto eval_dir_parts = [&](int32_t i, int32_t j, double sh, float& out_raw, float& out_lag, float& out_det) {
                if (i == j) {
                    out_raw = out_lag = out_det = 0.0f;
                    return;
                }
                const size_t ij = static_cast<size_t>(i) * static_cast<size_t>(np) + static_cast<size_t>(j);
                out_raw = cg ? cg->raw_d[ij] : static_cast<float>(std::max(0.0, static_cast<double>(get_raw_d(i, j)) - 2.0 * kShipRadius));
                const int u = effectivePhysicalUnits(sh);
                out_lag = 0.0f;
                float pad = 0.0f;
                float small_w = 1.0f;
                if (u > 1) {
                    const float su = std::sqrt(static_cast<float>(u - 1));
                    const float ri = cg ? cg->p_rad[static_cast<size_t>(i)] : static_cast<float>(view.p_radius[i]);
                    out_lag = (kFaSizeLagSu + kFaSizeLagRsrc / std::max(10.0f, ri)) * su;
                    pad = kFaSizePadSu * su;
                    small_w = (u <= 14) ? std::exp(-static_cast<float>(u - 1) / kFaSmallDecay) : 0.0f;
                }
                out_det = 0.0f;
                if (cg) {
                    for (const auto& o : cg->obs_lists[ij]) {
                        const float r_eff = o.r_phys + pad;
                        if (o.perp < r_eff) { out_det += asym_detour * o.r_phys * (1.0f - o.perp / r_eff) * o.t_mult; }
                        if (small_w > 1e-3f && o.perp < o.r_phys) {
                            const float pen0 = 1.0f - o.perp / o.r_phys;
                            out_det += small_peak * small_w * o.r_phys * (pen0 * pen0 * pen0);
                        }
                    }
                }
            };

            // Build strict owner-only shortest-path tunnel next-hop matrices once for all np targets
            std::vector<float> dist_my(static_cast<size_t>(np) * static_cast<size_t>(np), 0.0f);
            std::vector<float> dist_en(static_cast<size_t>(np) * static_cast<size_t>(np), 0.0f);
            std::vector<int32_t> nh_my(static_cast<size_t>(np) * static_cast<size_t>(np), -1);
            std::vector<int32_t> nh_en(static_cast<size_t>(np) * static_cast<size_t>(np), -1);
            for (int32_t i = 0; i < np; ++i) {
                for (int32_t j = 0; j < np; ++j) {
                    if (i == j) { continue; }
                    const size_t ij = static_cast<size_t>(i) * static_cast<size_t>(np) + static_cast<size_t>(j);
                    const float d = cg ? cg->d_nom[ij] : get_raw_d(i, j);
                    dist_my[ij] = d;
                    dist_en[ij] = d;
                    nh_my[ij] = j;
                    nh_en[ij] = j;
                }
            }
            for (int32_t k = 0; k < np; ++k) {
                const int32_t ko = view.p_owner[k];
                if (ko != cur_player && ko != opp_player) { continue; }
                auto& dist = (ko == cur_player) ? dist_my : dist_en;
                auto& nh = (ko == cur_player) ? nh_my : nh_en;
                for (int32_t i = 0; i < np; ++i) {
                    if (i == k) { continue; }
                    const size_t ik_idx = static_cast<size_t>(i) * static_cast<size_t>(np) + static_cast<size_t>(k);
                    const float ik = dist[ik_idx] + relay_dist;
                    const int32_t first_hop = nh[ik_idx];
                    for (int32_t j = 0; j < np; ++j) {
                        if (j == k || j == i) { continue; }
                        const size_t ij = static_cast<size_t>(i) * static_cast<size_t>(np) + static_cast<size_t>(j);
                        const float via = ik + dist[static_cast<size_t>(k) * static_cast<size_t>(np) + static_cast<size_t>(j)];
                        if (via < dist[ij]) {
                            dist[ij] = via;
                            nh[ij] = first_hop;
                        }
                    }
                }
            }

            // Precompute fleet unit headings once for J_fixed redirect turn delay
            struct FaFleetInfo {
                const FleetSnapshot* f;
                double hx;
                double hy;
                bool has_heading;
                int8_t own; // +1 = cur_player, -1 = opp_player
            };
            std::vector<FaFleetInfo> fa_fleets;
            fa_fleets.reserve(fr_fleets.size() + en_fleets.size());
            auto collect_fa_fl = [&](const std::vector<FleetSnapshot>& fls, int8_t own) {
                for (const auto& f : fls) {
                    if (f.ships <= 0.0) { continue; }
                    double hx = 0.0, hy = 0.0;
                    bool hh = false;
                    if (f.tgt_idx >= 0 && f.tgt_idx < np) {
                        const double tdx = view.p_x[f.tgt_idx] - f.cx;
                        const double tdy = view.p_y[f.tgt_idx] - f.cy;
                        const double td = std::hypot(tdx, tdy);
                        if (td > 1e-6) {
                            hx = tdx / td;
                            hy = tdy / td;
                            hh = true;
                        }
                    }
                    fa_fleets.push_back({&f, hx, hy, hh, own});
                }
            };
            collect_fa_fl(fr_fleets, 1);
            collect_fa_fl(en_fleets, -1);

            float arr_p[64][kFaTicks + 1];
            float arr_t_my[kFaTicks + 1];
            float arr_t_en[kFaTicks + 1];
            float p_ships_sim[64];
            float p_prod_tick[64];
            float p_small_ticks[64];
            int8_t p_own_sim[64];
            int32_t p_dst[64];
            int32_t active_senders[64];

            auto deposit = [](float* arr, float exact_tick, float amount) {
                if (amount <= 0.0f) { return; }
                const float u = exact_tick - 0.5f;
                if (u <= 0.0f) {
                    arr[0] += amount;
                    return;
                }
                const int k0 = static_cast<int>(std::floor(u));
                const float frac = u - static_cast<float>(k0);
                if (k0 < kFaTicks) { arr[k0] += amount * (1.0f - frac); }
                if (k0 + 1 < kFaTicks) { arr[k0 + 1] += amount * frac; }
            };

            for (int32_t t = 0; t < np; ++t) {
                std::memset(arr_t_my, 0, sizeof(arr_t_my));
                std::memset(arr_t_en, 0, sizeof(arr_t_en));
                int32_t n_senders = 0;
                for (int32_t i = 0; i < np; ++i) {
                    p_ships_sim[i] = static_cast<float>(std::max(0.0, view.p_ships[i]));
                    p_prod_tick[i] = static_cast<float>(std::max(0.0, view.p_prod[i])) * prod_per_tick;
                    const int32_t o = view.p_owner[i];
                    p_own_sim[i] = (o == cur_player) ? 1 : (o == opp_player ? -1 : 0);
                    if (i != t && p_own_sim[i] != 0) {
                        std::memset(arr_p[i], 0, sizeof(arr_p[i]));
                        const size_t it = static_cast<size_t>(i) * static_cast<size_t>(np) + static_cast<size_t>(t);
                        int32_t dst = (p_own_sim[i] == 1) ? nh_my[it] : nh_en[it];
                        if (dst < 0 || dst == i) { dst = t; }
                        p_dst[i] = dst;
                        const size_t idst = static_cast<size_t>(i) * static_cast<size_t>(np) + static_cast<size_t>(dst);
                        p_small_ticks[i] = (cg ? cg->d_small[idst] : get_raw_d(i, dst)) * inv_tick_dist;
                        active_senders[n_senders++] = i;
                    }
                }

                // Deposit mid-flight fleets onto target t (calibrated obstacle detour + J_fixed turn delay + bell spread)
                for (const auto& fi : fa_fleets) {
                    const FleetSnapshot& f = *fi.f;
                    float* dst_arr = (fi.own == 1) ? arr_t_my : arr_t_en;
                    const double vx = view.p_x[t] - f.cx;
                    const double vy = view.p_y[t] - f.cy;
                    const double seg_len = std::hypot(vx, vy);
                    const double raw_d = std::max(0.0, seg_len - view.p_radius[t] - kShipRadius);
                    const double raw_eta = raw_d / speed;
                    double obs_d = 0.0;
                    if (seg_len > 1e-6) {
                        const double ux = vx / seg_len;
                        const double uy = vy / seg_len;
                        const double max_proj = seg_len - view.p_radius[t] * 0.5;
                        const int u_cnt = effectivePhysicalUnits(f.ships);
                        const double su = (u_cnt > 1) ? std::sqrt(static_cast<double>(u_cnt - 1)) : 0.0;
                        const double pad = static_cast<double>(kFaSizePadSu) * su;
                        const double small_w = (u_cnt <= 14) ? std::exp(-static_cast<double>(u_cnt - 1) / static_cast<double>(kFaSmallDecay)) : 0.0;
                        for (int32_t k = 0; k < np; ++k) {
                            if (k == t) { continue; }
                            const double wx = view.p_x[k] - f.cx;
                            const double wy = view.p_y[k] - f.cy;
                            const double proj = wx * ux + wy * uy;
                            if (proj <= 0.0 || proj >= max_proj) { continue; }
                            const double perp = std::abs(wx * uy - wy * ux);
                            const double r_phys = view.p_radius[k] + kShipRadius;
                            const double r_eff = r_phys + pad;
                            if (perp < r_eff) {
                                const double t_mult = std::max(0.2, 1.0 + static_cast<double>(kFaAsymTSlope) * (proj / seg_len - 0.5));
                                obs_d += static_cast<double>(asym_detour) * r_phys * (1.0 - perp / r_eff) * t_mult;
                            }
                            if (small_w > 1e-3 && perp < r_phys) {
                                const double pen = 1.0 - perp / r_phys;
                                obs_d += static_cast<double>(small_peak) * small_w * r_phys * pen * pen * pen;
                            }
                        }
                    }
                    double turn_d = 0.0;
                    if (fi.has_heading && f.tgt_idx != t && seg_len > 1e-6) {
                        const double cos_a = std::max(-1.0, std::min(1.0, (fi.hx * vx + fi.hy * vy) / seg_len));
                        const double theta = std::acos(cos_a);
                        const double turn_dt = std::max(0.0, theta - std::sin(theta)) / kShipTurnRate;
                        turn_d = (turn_dt * std::min(1.0, raw_eta / 0.5)) * speed;
                    }
                    const float r = static_cast<float>(f.radius);
                    const float d_mid = static_cast<float>(raw_d + static_cast<double>(kFaFlowDetMult) * obs_d + turn_d + 0.14 * r);
                    const float hf_d = static_cast<float>(1.96 * r + 0.87 * obs_d);
                    const float ht_d = static_cast<float>(2.01 * r + 1.98 * obs_d);
                    const float s = static_cast<float>(f.ships);
                    if (f.ships >= 4.0 && (hf_d > 1.5f || ht_d > 1.5f)) {
                        deposit(dst_arr, std::max(0.0f, d_mid - 0.65f * hf_d) * inv_tick_dist, 0.25f * s);
                        deposit(dst_arr, d_mid * inv_tick_dist, 0.50f * s);
                        deposit(dst_arr, (d_mid + 0.85f * ht_d) * inv_tick_dist, 0.25f * s);
                    } else {
                        deposit(dst_arr, d_mid * inv_tick_dist, s);
                    }
                }

                // Run 48-tick (12.0s) discrete 0.25s tunnel-tree flow & record 24 x 0.5s net-ship bins
                int cur_owner = p_own_sim[t];
                float cur_ships = p_ships_sim[t];
                const float t_prod_tick = p_prod_tick[t];
                bool ever_my = (cur_owner == 1);
                float min_net = ever_my ? cur_ships : std::numeric_limits<float>::infinity();
                float fa_05s[kFaBins];
                int bin_idx = 0;

                for (int tk = 0; tk < kFaTicks; ++tk) {
                    for (int32_t s_idx = 0; s_idx < n_senders; ++s_idx) {
                        const int32_t i = active_senders[s_idx];
                        const float sh = p_ships_sim[i];
                        if (sh >= 1.0f) {
                            const float to_send = std::floor(sh);
                            p_ships_sim[i] = sh - to_send;
                            const int32_t dst = p_dst[i];
                            float* dst_arr = (dst == t) ? ((p_own_sim[i] == 1) ? arr_t_my : arr_t_en) : arr_p[dst];
                            if (to_send < 2.5f) {
                                deposit(dst_arr, static_cast<float>(tk) + p_small_ticks[i], to_send);
                            } else {
                                float raw_d, lag_d, det_d;
                                eval_dir_parts(i, dst, to_send, raw_d, lag_d, det_d);
                                const float d_mid = raw_d + kFaFlowLagMult * lag_d + kFaFlowDetMult * det_d;
                                const int u = effectivePhysicalUnits(to_send);
                                if (d_mid > 1e-3f && u >= 3 && to_send >= 6.0f) {
                                    const float su = std::sqrt(static_cast<float>(u - 1));
                                    const float hf = std::min(d_mid * 0.45f, kFaFlowFrontSu * su + kFaFlowFrontObs * det_d);
                                    const float ht = kFaFlowTailSu * su + kFaFlowTailObs * det_d;
                                    const float base = static_cast<float>(tk);
                                    deposit(dst_arr, base + std::max(0.0f, d_mid - 0.85f * hf) * inv_tick_dist, 0.12f * to_send);
                                    deposit(dst_arr, base + std::max(0.0f, d_mid - 0.35f * hf) * inv_tick_dist, 0.26f * to_send);
                                    deposit(dst_arr, base + d_mid * inv_tick_dist, 0.28f * to_send);
                                    deposit(dst_arr, base + (d_mid + 0.50f * ht) * inv_tick_dist, 0.22f * to_send);
                                    deposit(dst_arr, base + (d_mid + 1.15f * ht) * inv_tick_dist, 0.12f * to_send);
                                } else {
                                    deposit(dst_arr, static_cast<float>(tk) + d_mid * inv_tick_dist, to_send);
                                }
                            }
                        }
                    }
                    for (int32_t s_idx = 0; s_idx < n_senders; ++s_idx) {
                        const int32_t i = active_senders[s_idx];
                        p_ships_sim[i] += p_prod_tick[i] + arr_p[i][tk];
                    }
                    const float a_my = arr_t_my[tk];
                    const float a_en = arr_t_en[tk];
                    if (cur_owner != 0) {
                        float signed_s = (cur_owner == 1) ? cur_ships : -cur_ships;
                        const float half_p = (cur_owner == 1) ? (0.5f * t_prod_tick) : (-0.5f * t_prod_tick);
                        signed_s += half_p + (a_my - a_en);
                        if (signed_s > 0.0f) {
                            cur_owner = 1;
                            cur_ships = signed_s + 0.5f * t_prod_tick;
                        } else if (signed_s < 0.0f) {
                            cur_owner = -1;
                            cur_ships = -signed_s + 0.5f * t_prod_tick;
                        } else {
                            cur_ships = 0.5f * t_prod_tick;
                        }
                    } else {
                        const float tot = a_my + a_en;
                        if (tot >= cur_ships) {
                            const float rem = (tot > 1e-6f) ? std::max(0.0f, 1.0f - cur_ships / tot) : 0.0f;
                            const float net = a_my - a_en;
                            if (net >= 0.0f) {
                                cur_owner = 1;
                                cur_ships = net * rem + t_prod_tick * rem;
                            } else {
                                cur_owner = -1;
                                cur_ships = (-net) * rem + t_prod_tick * rem;
                            }
                        } else {
                            cur_ships -= tot;
                        }
                    }
                    const float signed_now = (cur_owner == 1) ? cur_ships : (cur_owner == -1 ? -cur_ships : 0.0f);
                    if (cur_owner == 1) {
                        ever_my = true;
                        if (cur_ships < min_net) { min_net = cur_ships; }
                    } else if (ever_my && signed_now < min_net) {
                        min_net = signed_now;
                    }
                    if ((tk + 1) % 2 == 0 && bin_idx < kFaBins) {
                        fa_05s[bin_idx++] = signed_now;
                    }
                }

                const float end_net = fa_05s[kFaBins - 1];
                const float final_min_net = ever_my ? min_net : end_net;
                set(63, t, static_cast<float>(0.25 * std::asinh(final_min_net / 25.0) / 3.0));
                set(64, t, static_cast<float>(0.25 * std::asinh(end_net / 25.0) / 3.0));
                if (feature_version_ == 4) {
                    set(75, t, static_cast<float>(0.25 * std::asinh(fa_05s[5] / 25.0) / 3.0));  // 3.0s
                    set(76, t, static_cast<float>(0.25 * std::asinh(fa_05s[11] / 25.0) / 3.0)); // 6.0s
                } else if (is_v5) {
                    // Feed detailed 24 x 0.5s FullAttack net-ships trajectory into 12 calibrated buckets (ch 76..87):
                    //   [0.5], [1.0], [1.5], [2.0], [2.5], [3.0], [3.5..4.0], [4.5..5.0], [5.5..6.0],
                    //   [6.5..7.5], [8.0..9.5], [10.0..12.0]s
                    static constexpr int kFaBucketRanges[12][2] = {
                        {0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6},
                        {6, 8}, {8, 10}, {10, 12}, {12, 15}, {15, 19}, {19, 24},
                    };
                    for (int b = 0; b < 12; ++b) {
                        const int lo = kFaBucketRanges[b][0];
                        const int hi = kFaBucketRanges[b][1];
                        double acc = 0.0;
                        for (int k = lo; k < hi; ++k) {
                            acc += 0.25 * std::asinh(static_cast<double>(fa_05s[k]) / 25.0) / 3.0;
                        }
                        set(76 + b, t, static_cast<float>(acc / static_cast<double>(hi - lo)));
                    }
                }
            }
        }

        if (is_v4_plus) {
            // v4/v5 channels 65..74 (E1/E2 exact do-nothing PlanetTimeline + 6-bin net trajectory) + safe sendable surplus (ch 77 in v4, ch 75 in v5)
            struct TlArr {
                float eta;
                float ships;
                int8_t owner; // +1 = cur_player, -1 = opp_player
            };
            static constexpr float kTrajT[6] = {0.5f, 1.0f, 2.0f, 3.5f, 6.0f, 10.0f};
            static constexpr float kProdPerSecScale = 1.0f / 50.0f;
            std::vector<std::vector<TlArr>> tl_by_planet(static_cast<size_t>(np));
            auto push_tl = [&](const std::vector<FleetSnapshot>& fls, int8_t own) {
                for (const auto& f : fls) {
                    if (f.ships <= 0.0 || f.tgt_idx < 0 || f.tgt_idx >= np) { continue; }
                    const double d = std::hypot(view.p_x[f.tgt_idx] - f.cx, view.p_y[f.tgt_idx] - f.cy);
                    const double eta_mid = std::max(0.0, d - view.p_radius[f.tgt_idx] - kShipRadius) / speed;
                    const double r_t = std::max(0.0, f.radius) / speed;
                    if (f.ships >= 3.0 && f.radius > 1.5) {
                        for (int s = 0; s < 4; ++s) {
                            const float e = static_cast<float>(std::max(0.0, eta_mid + kSliceOff[s] * r_t));
                            tl_by_planet[static_cast<size_t>(f.tgt_idx)].push_back({e, static_cast<float>(f.ships * kSliceWt[s]), own});
                        }
                    } else {
                        tl_by_planet[static_cast<size_t>(f.tgt_idx)].push_back({static_cast<float>(eta_mid), static_cast<float>(f.ships), own});
                    }
                }
            };
            push_tl(fr_fleets, 1);
            push_tl(en_fleets, -1);

            for (int32_t t = 0; t < np; ++t) {
                auto& arr = tl_by_planet[static_cast<size_t>(t)];
                std::sort(arr.begin(), arr.end(), [](const TlArr& a, const TlArr& b) { return a.eta < b.eta; });
                const int32_t t_own_raw = view.p_owner[t];
                const int init_owner = (t_own_raw == cur_player) ? 1 : (t_own_raw == opp_player ? -1 : 0);
                int cur_owner = init_owner;
                float cur_ships = static_cast<float>(std::max(0.0, view.p_ships[t]));
                const float prod_ps = static_cast<float>(std::max(0.0, view.p_prod[t])) * kProdPerSecScale;
                float cur_t = 0.0f;
                bool ever_my = (cur_owner == 1);
                float min_net = ever_my ? cur_ships : std::numeric_limits<float>::infinity();
                bool ever_en = (cur_owner == -1);
                float min_net_en = ever_en ? cur_ships : std::numeric_limits<float>::infinity();
                int first_cap_owner = init_owner;
                float first_en = 1e9f;
                float first_fr = 1e9f;
                float traj[6] = {0, 0, 0, 0, 0, 0};
                int next_k = 0;

                auto cur_signed = [&]() -> float {
                    return (cur_owner == 1) ? cur_ships : (cur_owner == -1 ? -cur_ships : 0.0f);
                };
                auto record_min = [&]() {
                    if (cur_owner == 1) {
                        ever_my = true;
                        if (cur_ships < min_net) { min_net = cur_ships; }
                    } else if (ever_my) {
                        const float neg = -cur_ships;
                        if (neg < min_net) { min_net = neg; }
                    }
                    if (cur_owner == -1) {
                        ever_en = true;
                        if (cur_ships < min_net_en) { min_net_en = cur_ships; }
                    } else if (ever_en) {
                        const float neg = -cur_ships;
                        if (neg < min_net_en) { min_net_en = neg; }
                    }
                    if (first_cap_owner == 0 && cur_owner != 0) {
                        first_cap_owner = cur_owner;
                    }
                };
                auto adv_to = [&](float target_t) {
                    while (next_k < 6 && kTrajT[next_k] <= target_t) {
                        const float dt = kTrajT[next_k] - cur_t;
                        if (dt > 1e-5f && cur_owner != 0) { cur_ships += prod_ps * dt; }
                        cur_t = kTrajT[next_k];
                        traj[next_k] = cur_signed();
                        ++next_k;
                    }
                    const float dt = target_t - cur_t;
                    if (dt > 1e-5f && cur_owner != 0) { cur_ships += prod_ps * dt; }
                    cur_t = target_t;
                };

                for (const auto& a : arr) {
                    if (a.owner == -1 && a.eta < first_en) { first_en = a.eta; }
                    if (a.owner == 1 && a.eta < first_fr) { first_fr = a.eta; }
                    adv_to(a.eta);
                    if (cur_owner == 0) {
                        if (a.ships >= cur_ships) {
                            cur_ships = a.ships - cur_ships;
                            cur_owner = a.owner;
                        } else {
                            cur_ships -= a.ships;
                        }
                    } else if (cur_owner == a.owner) {
                        cur_ships += a.ships;
                    } else {
                        if (a.ships > cur_ships) {
                            cur_ships = a.ships - cur_ships;
                            cur_owner = a.owner;
                        } else {
                            cur_ships -= a.ships;
                        }
                    }
                    record_min();
                }
                const float end_t_sim = cur_t;
                const float neu_rem = (cur_owner == 0) ? cur_ships : 0.0f;
                const float end_net = (cur_owner == 1) ? cur_ships : -cur_ships;
                float tl_min = ever_my ? min_net : end_net;
                float first_hostile = first_en;
                if (is_v7) {
                    // 100% player-symmetric owner-relative timeline min & hostile ETA
                    if (init_owner == 1) {
                        tl_min = min_net;
                        first_hostile = first_en;
                    } else if (init_owner == -1) {
                        tl_min = -min_net_en;
                        first_hostile = first_fr;
                    } else {
                        tl_min = (first_cap_owner == 1) ? min_net : ((first_cap_owner == -1) ? -min_net_en : 0.0f);
                        first_hostile = std::min(first_en, first_fr);
                    }
                }
                if (next_k < 6) {
                    adv_to(std::max(end_t_sim, kTrajT[5]));
                    while (next_k < 6) {
                        traj[next_k] = cur_signed();
                        ++next_k;
                    }
                }
                const int tl_base = is_v6_or_7 ? 63 : 65;
                // v6/v7 match ships_log / v2_core scale (1.0x); v4/v5 retain legacy 0.25x damping for checkpoint compatibility
                const double tl_scale = is_v6_or_7 ? 1.0 : 0.25;
                set(tl_base + 0, t, static_cast<float>(tl_scale * std::asinh(tl_min / 25.0) / 3.0));
                set(tl_base + 1, t, static_cast<float>(tl_scale * std::asinh(end_net / 25.0) / 3.0));
                set(tl_base + 2, t, static_cast<float>(tl_scale * std::log1p(neu_rem / 25.0) / 3.0));
                set(tl_base + 3, t, (first_hostile < 1e8f) ? static_cast<float>(tl_scale * std::exp(-first_hostile / 4.0)) : 0.0f);
                for (int k = 0; k < 6; ++k) {
                    set(tl_base + 4 + k, t, static_cast<float>(tl_scale * std::asinh(traj[k] / 25.0) / 3.0));
                }
                // safe sendable surplus: ch 77 in v4, ch 75 in v5, ch 73 in v6/v7
                // v6: cur_player planets only; v7: owner-relative for BOTH cur_player and opp_player planets (+ = safe surplus, - = threatened deficit)
                float surplus = 0.0f;
                if (t_own_raw == cur_player) {
                    const float base_safe = std::min(static_cast<float>(std::max(0.0, view.p_ships[t])), std::max(0.0f, min_net));
                    surplus = static_cast<float>(tl_scale * std::asinh((base_safe - en_2s_threat[static_cast<size_t>(t)]) / 25.0) / 3.0);
                } else if (is_v7 && t_own_raw == opp_player) {
                    const float base_safe = std::min(static_cast<float>(std::max(0.0, view.p_ships[t])), std::max(0.0f, min_net_en));
                    surplus = static_cast<float>(tl_scale * std::asinh((base_safe - fr_2s_threat[static_cast<size_t>(t)]) / 25.0) / 3.0);
                }
                const int surplus_ch = is_v6_or_7 ? 73 : (is_v5 ? 75 : 77);
                set(surplus_ch, t, surplus);
            }
        }
    }

    auto write_fleet_block = [&](const std::vector<FleetSnapshot>& fls, int tok_offset, bool is_friendly) {
        const int n_write = std::min(static_cast<int>(fls.size()), max_fleets_per_side_);
        for (int s = 0; s < n_write; ++s) {
            const auto& f = fls[static_cast<size_t>(s)];
            const int tok = tok_offset + s;
            float rx = 0.0f, ry = 0.0f;
            rotateSignedCoords(rotation, static_cast<float>(f.cx * pos_scale), static_cast<float>(f.cy * pos_scale), rx, ry);

            float vx = 0.0f, vy = 0.0f;
            double eta = 0.0;
            int32_t tgt = (f.tgt_idx >= 0 && f.tgt_idx < np) ? f.tgt_idx : 0;
            int32_t tgt_own = 0;
            double tgt_ships = 0.0;
            if (f.tgt_idx >= 0 && f.tgt_idx < np) {
                const double dx = view.p_x[tgt] - f.cx;
                const double dy = view.p_y[tgt] - f.cy;
                const double dist = std::hypot(dx, dy);
                if (dist > 1e-6) {
                    rotateSignedCoords(rotation, static_cast<float>(dx / dist), static_cast<float>(dy / dist), vx, vy);
                }
                eta = std::max(0.0, dist - view.p_radius[tgt] - kShipRadius) / speed;
                tgt_own = view.p_owner[tgt];
                tgt_ships = view.p_ships[tgt];
            }

            const double ships = std::max(0.0, f.ships);
            set(0, tok, 1.0f);
            set(1, tok, rx);
            set(2, tok, ry);
            set(3, tok, is_friendly ? 1.0f : 0.0f);
            set(4, tok, is_friendly ? 0.0f : 1.0f);
            set(5, tok, is_v2_plus ? total_player_prod_log : 0.0f);
            set(6, tok, static_cast<float>(std::log1p(ships / 25.0) / 3.0));
            set(7, tok, static_cast<float>(ships) * inv_all_ships);
            set(8, tok, static_cast<float>(f.radius / speed));
            set(9, tok, is_v2_plus ? total_player_ships_log : 0.0f);
            set(10, tok, vx);
            set(11, tok, vy);
            set(12, tok, static_cast<float>(std::log1p(eta) / 3.0));
            set(13, tok, static_cast<float>(tgt));
            set(14, tok, (tgt_own == cur_player) ? 1.0f : 0.0f);
            set(15, tok, (tgt_own == opp_player) ? 1.0f : 0.0f);
            set(16, tok, (tgt_own == 0) ? 1.0f : 0.0f);
            set(17, tok, static_cast<float>(std::tanh((ships - tgt_ships) / 50.0)));
            set(18, tok, my_ships_share);
            set(19, tok, my_prod_share);
        }
    };
    write_fleet_block(fr_fleets, max_planets_, true);
    write_fleet_block(en_fleets, max_planets_ + max_fleets_per_side_, false);

    // Append MiniZero turn-indicator planes (ch 30 = P1, ch 31 = P2)
    const float is_p1 = (turn_ == Player::kPlayer1) ? 1.0f : 0.0f;
    const float is_p2 = (turn_ == Player::kPlayer2) ? 1.0f : 0.0f;
    float* p1_plane = features.data() + static_cast<size_t>(obs_channels_) * static_cast<size_t>(n_tok);
    float* p2_plane = features.data() + static_cast<size_t>(obs_channels_ + 1) * static_cast<size_t>(n_tok);
    std::fill(p1_plane, p1_plane + n_tok, is_p1);
    std::fill(p2_plane, p2_plane + n_tok, is_p2);

    return features;
}

std::vector<float> GalconEnv::getFeatures(utils::Rotation rotation) const
{
    if (is_entity_mode_) {
        return getEntityFeatures(rotation);
    }
    const int total_ch = getNumInputChannels();
    std::vector<float> features(static_cast<size_t>(total_ch) * static_cast<size_t>(grid_cells_), 0.0f);
    if (!sim_state_) { return features; }

    const int32_t cur_player = (turn_ == Player::kPlayer1 ? 1 : 2);
    const utils::Rotation eff = effectiveRotation(rotation);

    if (eff == utils::Rotation::kRotationNone) {
        const int32_t rc = sim_encode_obs_and_mask(
            sim_state_, cur_player,
            grid_width_, grid_height_,
            grid_max_x_, grid_max_y_, grid_square_size_,
            fleet_top_k_,
            max_expected_ships_, max_expected_production_, max_fleet_radius_, max_expected_eta_,
            send_ratio_, min_send_ships_,
            enable_fleet_redirection_ ? 1 : 0,
            static_cast<int32_t>(bucket_lowers_.size()),
            bucket_lowers_.data(), bucket_uppers_.data(),
            features.data(),
            nullptr /* out_mask */);
        assert(rc == 0);
    (void)rc;
    } else {
        std::vector<float> raw(static_cast<size_t>(obs_channels_) * static_cast<size_t>(grid_cells_), 0.0f);
        const int32_t rc = sim_encode_obs_and_mask(
            sim_state_, cur_player,
            grid_width_, grid_height_,
            grid_max_x_, grid_max_y_, grid_square_size_,
            fleet_top_k_,
            max_expected_ships_, max_expected_production_, max_fleet_radius_, max_expected_eta_,
            send_ratio_, min_send_ships_,
            enable_fleet_redirection_ ? 1 : 0,
            static_cast<int32_t>(bucket_lowers_.size()),
            bucket_lowers_.data(), bucket_uppers_.data(),
            raw.data(),
            nullptr /* out_mask */);
        assert(rc == 0);
    (void)rc;

        const utils::Rotation inv_rot = utils::reversed_rotation[static_cast<int>(eff)];
        std::vector<int> src_map(static_cast<size_t>(grid_cells_));
        for (int pos = 0; pos < grid_cells_; ++pos) {
            src_map[pos] = getRotatePosition(pos, inv_rot);
        }

        for (int c = 0; c < obs_channels_; ++c) {
            const float* src_plane = raw.data() + static_cast<size_t>(c) * grid_cells_;
            float* dst_plane = features.data() + static_cast<size_t>(c) * grid_cells_;
            for (int pos = 0; pos < grid_cells_; ++pos) {
                dst_plane[pos] = src_plane[src_map[pos]];
            }
        }

        // Transform planet local (x, y) coordinates on occupied planet cells
        for (int pos = 0; pos < grid_cells_; ++pos) {
            const float planet_occ =
                features[2 * grid_cells_ + pos] + features[3 * grid_cells_ + pos] +
                features[4 * grid_cells_ + pos] + features[5 * grid_cells_ + pos] +
                features[6 * grid_cells_ + pos] + features[7 * grid_cells_ + pos];
            if (planet_occ > 0.0f) {
                float nu = 0.0f, nv = 0.0f;
                rotateUnitCoords(eff, features[0 * grid_cells_ + pos], features[1 * grid_cells_ + pos], nu, nv);
                features[0 * grid_cells_ + pos] = nu;
                features[1 * grid_cells_ + pos] = nv;
            }
        }

        // Transform fleet target (tx, ty) normalized coordinates on occupied fleet slots
        const int num_fleet_slots = 2 * (fleet_top_k_ + 1);
        for (int s = 0; s < num_fleet_slots; ++s) {
            const int base = 8 + s * 5;
            for (int pos = 0; pos < grid_cells_; ++pos) {
                if (features[(base + 3) * grid_cells_ + pos] > 0.0f) {
                    float nu = 0.0f, nv = 0.0f;
                    rotateUnitCoords(eff, features[(base + 0) * grid_cells_ + pos], features[(base + 1) * grid_cells_ + pos], nu, nv);
                    features[(base + 0) * grid_cells_ + pos] = nu;
                    features[(base + 1) * grid_cells_ + pos] = nv;
                }
            }
        }
    }

    // Append MiniZero turn-indicator planes (ch obs_channels_ = P1, ch obs_channels_+1 = P2)
    const float is_p1 = (turn_ == Player::kPlayer1) ? 1.0f : 0.0f;
    const float is_p2 = (turn_ == Player::kPlayer2) ? 1.0f : 0.0f;
    float* p1_plane = features.data() + static_cast<size_t>(obs_channels_) * grid_cells_;
    float* p2_plane = features.data() + static_cast<size_t>(obs_channels_ + 1) * grid_cells_;
    std::fill(p1_plane, p1_plane + grid_cells_, is_p1);
    std::fill(p2_plane, p2_plane + grid_cells_, is_p2);

    return features;
}

std::vector<float> GalconEnv::getActionFeatures(const GalconAction& action, utils::Rotation rotation) const
{
    const int n_ch = getNumActionFeatureChannels();
    std::vector<float> feat(static_cast<size_t>(n_ch) * static_cast<size_t>(grid_cells_), 0.0f);
    const int rot_id = getRotateAction(action.getActionID(), rotation);
    if (rot_id > 0) {
        const int offset = rot_id - 1;
        const int layer = offset / pair_action_count_;
        const int rem = offset % pair_action_count_;
        const int src = rem / grid_cells_;
        const int dst = rem % grid_cells_;
        const int ch_base = (layer >= num_send_pcts_) ? 2 : 0;
        if (ch_base + 1 < n_ch) {
            feat[ch_base * grid_cells_ + src] = 1.0f;
            feat[(ch_base + 1) * grid_cells_ + dst] = 1.0f;
        }
    }
    return feat;
}

std::string GalconEnv::toString() const
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "Galcon(seed=" << map_seed_
        << ", step=" << step_count_ << "/" << episode_max_steps_
        << ", gamma=" << episode_gamma_
        << ", turn=" << playerToChar(turn_)
        << (simultaneous_moves_ ? ", sim=1" : "");
    if (is_g3_rules_ || active_game_mode_ != SIM_MODE_CLASSIC) {
        oss << ", rules=" << (is_g3_rules_ ? "g3" : "g2")
            << ", mode=" << gameModeName(active_game_mode_);
    }
    oss << ", done=" << (done_ ? 1 : 0)
        << ", winner=" << playerToChar(winner_) << ")\n";
    if (!sim_state_) { return oss.str(); }
    SimStateView view;
    sim_get_state_view(sim_state_, &view);
    oss << "Planets (" << view.n_planets << "):\n";
    for (int32_t i = 0; i < view.n_planets; ++i) {
        const int32_t cell = worldToCell(view.p_x[i], view.p_y[i]);
        oss << "  p" << view.p_id[i]
            << " own=" << view.p_owner[i]
            << " ships=" << view.p_ships[i]
            << " prod=" << view.p_prod[i]
            << " pos=(" << view.p_x[i] << "," << view.p_y[i] << ")"
            << " cell=(" << (cell % grid_width_) << "," << (cell / grid_width_) << ")\n";
    }
    oss << "Fleets (" << view.n_fleets << "):\n";
    for (int32_t f = 0; f < view.n_fleets; ++f) {
        oss << "  f" << f
            << " own=" << view.fl_owner[f]
            << " ships=" << view.fl_ships[f]
            << " tgt=" << view.fl_target_idx[f]
            << " pos=(" << view.fl_cx[f] << "," << view.fl_cy[f] << ")\n";
    }
    return oss.str();
}

void GalconEnvLoader::reset()
{
    BaseEnvLoader<GalconAction, GalconEnv>::reset();
    episode_gamma_ = config::actor_mcts_reward_discount;
}

std::string GalconEnvLoader::toString() const
{
    std::ostringstream oss;
    oss << "(;";
    for (const auto& t : tags_) { oss << t.first << "[" << escapeSGFString(t.second) << "]"; }
    for (const auto& p : action_pairs_) {
        oss << ";" << playerToChar(p.first.getPlayer()) << "[";
        if (p.first.isMultiselect() || config::env_galcon_enable_multiselect) {
            oss << p.first.toConsoleString();
        } else {
            oss << p.first.getActionID();
        }
        oss << "]";
        for (const auto& info : p.second) { oss << info.first << "[" << escapeSGFString(info.second) << "]"; }
    }
    oss << ")";
    return oss.str();
}

bool GalconEnvLoader::loadFromString(const std::string& content)
{
    reset();
    sgf_content_ = content;
    std::string key, value;
    int state = '(';
    bool accept_move = false;
    bool escape_next = false;
    int board_size = minizero::config::env_board_size;
    for (char c : content) {
        switch (state) {
            case '(':
                if (!accept_move) {
                    accept_move = (c == '(');
                } else {
                    state = (c == ';') ? c : 'x';
                    accept_move = false;
                }
                break;
            case ';':
                if (c == ';') {
                    accept_move = true;
                } else if (c == '[' || c == ')') {
                    state = c;
                } else if (std::isgraph(c)) {
                    key += c;
                }
                break;
            case '[':
                if (c == '\\' && !escape_next) {
                    escape_next = true;
                } else if (c != ']' || escape_next) {
                    value += c;
                    escape_next = false;
                } else {
                    if (accept_move) {
                        const bool is_ms_tok = (value == "PASS" || value == "pass" ||
                                                (value.size() >= 7 && (value[0] == 'M' || value[0] == 'm') && (value[1] == 'S' || value[1] == 's')));
                        if (is_ms_tok || config::env_galcon_enable_multiselect) {
                            action_pairs_.emplace_back().first = GalconAction({key, value});
                        } else {
                            int action_id = value.size() && std::isdigit(value[0]) ? std::stoi(value) : minizero::utils::SGFLoader::sgfStringToActionID(value, board_size);
                            action_pairs_.emplace_back().first = GalconAction(action_id, charToPlayer(key[0]));
                        }
                        accept_move = false;
                    } else if (action_pairs_.size()) {
                        action_pairs_.back().second[key] = std::move(value);
                    } else {
                        if (key == "SZ") { board_size = std::stoi(value); }
                        tags_[key] = std::move(value);
                    }
                    key.clear();
                    value.clear();
                    state = ';';
                }
                break;
            case ')':
                break;
        }
    }
    const bool ok = (state == ')');
    if (ok && config::env_galcon_dynamic_gamma) {
        GalconEnv env;
        env.reset(getMapSeed());
        episode_gamma_ = env.getRewardDiscount();
    } else {
        episode_gamma_ = config::actor_mcts_reward_discount;
    }
    return ok;
}

void GalconEnvLoader::loadFromEnvironment(const GalconEnv& env, const std::vector<std::vector<std::pair<std::string, std::string>>>& action_info_history)
{
    BaseEnvLoader<GalconAction, GalconEnv>::loadFromEnvironment(env, action_info_history);
    addTag("SD", std::to_string(env.getMapSeed()));
    addTag("SZ", std::to_string(env.getGridWidth()));
    episode_gamma_ = env.getRewardDiscount();
}

uint32_t GalconEnvLoader::getMapSeed() const
{
    const std::string sd = getTag("SD");
    if (sd.empty()) { return 0; }
    return static_cast<uint32_t>(std::stoul(sd));
}

std::vector<float> GalconEnvLoader::getValue(const int pos) const
{
    const float ret = getReturn();
    const float discount = config::env_galcon_dynamic_gamma ? episode_gamma_ : config::actor_mcts_reward_discount;
    if (discount >= 1.0f || ret == 0.0f) { return {ret}; }
    int steps_to_end = 0;
    if (config::env_galcon_simultaneous_moves) {
        const int total_ticks = (static_cast<int>(action_pairs_.size()) + 1) / 2;
        const int tick = std::max(0, pos) / 2;
        steps_to_end = std::max(0, total_ticks - tick);
    } else {
        steps_to_end = std::max(0, static_cast<int>(action_pairs_.size()) - pos);
    }
    const double scale = std::pow(static_cast<double>(discount), steps_to_end);
    return {static_cast<float>(static_cast<double>(ret) * scale)};
}

std::vector<float> GalconEnvLoader::getFeatures(const int pos, utils::Rotation rotation) const
{
    GalconEnv env;
    env.reset(getMapSeed());
    const int limit = std::min(pos, static_cast<int>(action_pairs_.size()));
    for (int i = 0; i < limit; ++i) {
        const bool ok = env.actFastReplay(action_pairs_[i].first);
        assert(ok);
        (void)ok;
    }
    return env.getFeatures(rotation);
}

void GalconEnvLoader::getFeaturesAndAuxTargets(
    const int pos,
    utils::Rotation rotation,
    std::vector<float>& out_features,
    std::vector<int8_t>& out_aux_own,
    std::vector<float>& out_aux_prod_share) const
{
    static constexpr int kAuxHorizons = 3;
    const int max_planets = GalconEnv::computeMaxPlanets();
    out_aux_own.assign(static_cast<size_t>(max_planets) * static_cast<size_t>(kAuxHorizons), static_cast<int8_t>(-1));
    out_aux_prod_share.assign(static_cast<size_t>(kAuxHorizons), 0.5f);

    GalconEnv env;
    env.reset(getMapSeed());
    const int total_actions = static_cast<int>(action_pairs_.size());
    const int limit = std::min(pos, total_actions);
    int idx = 0;
    for (; idx < limit; ++idx) {
        const bool ok = env.actFastReplay(action_pairs_[idx].first);
        assert(ok);
        (void)ok;
    }
    out_features = env.getFeatures(rotation);

    const int32_t cur_player = (env.getTurn() == Player::kPlayer1) ? 1 : 2;
    const int32_t opp_player = 3 - cur_player;
    const int start_step = env.getStepCount();
    const double dt = std::max(1e-3, static_cast<double>(config::env_galcon_tick_seconds));
    const int horizon_ticks[kAuxHorizons] = {
        std::max(1, static_cast<int>(std::lround(3.0 / dt))),
        std::max(1, static_cast<int>(std::lround(7.0 / dt))),
        std::max(1, static_cast<int>(std::lround(12.0 / dt))),
    };

    for (int h = 0; h < kAuxHorizons; ++h) {
        const int target_step = start_step + horizon_ticks[h];
        while (idx < total_actions && !env.isTerminal() && env.getStepCount() < target_step) {
            const bool ok = env.actFastReplay(action_pairs_[idx].first);
            assert(ok);
            (void)ok;
            ++idx;
        }
        const SimState* st = env.getSimState();
        if (!st) { continue; }
        SimStateView view;
        sim_get_state_view(st, &view);
        const int np = std::min(static_cast<int>(view.n_planets), max_planets);
        double my_prod = 0.0;
        double en_prod = 0.0;
        for (int p = 0; p < np; ++p) {
            const int32_t own = view.p_owner[p];
            int8_t cls = 2; // neutral
            if (own == cur_player) {
                cls = 0;
                my_prod += std::max(0.0, view.p_prod[p]);
            } else if (own == opp_player) {
                cls = 1;
                en_prod += std::max(0.0, view.p_prod[p]);
            }
            out_aux_own[static_cast<size_t>(p) * static_cast<size_t>(kAuxHorizons) + static_cast<size_t>(h)] = cls;
        }
        const double total_owned_prod = my_prod + en_prod;
        out_aux_prod_share[static_cast<size_t>(h)] = (total_owned_prod > 1e-6) ? static_cast<float>(my_prod / total_owned_prod) : 0.5f;
    }
}

std::vector<float> GalconEnvLoader::getActionFeatures(const int pos, utils::Rotation rotation) const
{
    const int w = GalconEnv::computeGridWidth();
    const int h = GalconEnv::computeGridHeight();
    const int cells = w * h;
    const int pair_count = cells * cells;
    const int num_pcts = std::max(1, config::env_galcon_num_send_pcts);
    const int n_ch = config::env_galcon_enable_fleet_redirection ? 4 : 2;
    std::vector<float> feat(static_cast<size_t>(n_ch) * static_cast<size_t>(cells), 0.0f);
    if (pos < static_cast<int>(action_pairs_.size())) {
        const int rot_id = getRotateAction(action_pairs_[pos].first.getActionID(), rotation);
        if (rot_id > 0) {
            const int offset = rot_id - 1;
            const int layer = offset / pair_count;
            const int rem = offset % pair_count;
            const int src = rem / cells;
            const int dst = rem % cells;
            const int ch_base = (layer >= num_pcts) ? 2 : 0;
            if (ch_base + 1 < n_ch) {
                feat[ch_base * cells + src] = 1.0f;
                feat[(ch_base + 1) * cells + dst] = 1.0f;
            }
        }
    }
    return feat;
}

void GalconEnvLoader::getFeaturesAndMultiselectLegalMasks(
    const int pos,
    utils::Rotation rotation,
    std::vector<float>& out_features,
    std::vector<int8_t>& out_aux_own,
    std::vector<float>& out_aux_prod_share,
    bool with_aux,
    uint64_t& out_legal_planets,
    uint64_t& out_legal_fleets,
    std::vector<int32_t>& out_fleet_targets) const
{
    static constexpr int kAuxHorizons = 3;
    const int max_planets = GalconEnv::computeMaxPlanets();
    const int max_fleets = GalconEnv::computeMaxFleetsPerSide();
    if (with_aux) {
        out_aux_own.assign(static_cast<size_t>(max_planets) * static_cast<size_t>(kAuxHorizons), static_cast<int8_t>(-1));
        out_aux_prod_share.assign(static_cast<size_t>(kAuxHorizons), 0.5f);
    }
    out_legal_planets = 0ULL;
    out_legal_fleets = 0ULL;
    out_fleet_targets.assign(static_cast<size_t>(max_fleets), -1);

    GalconEnv env;
    env.reset(getMapSeed());
    const int total_actions = static_cast<int>(action_pairs_.size());
    const int limit = std::min(pos, total_actions);
    int idx = 0;
    for (; idx < limit; ++idx) {
        const bool ok = env.actFastReplay(action_pairs_[idx].first);
        assert(ok);
        (void)ok;
    }
    out_features = env.getFeatures(rotation);

    const int32_t cur_player = (env.getTurn() == Player::kPlayer1) ? 1 : 2;
    const SimState* st0 = env.getSimState();
    if (st0) {
        SimStateView view;
        sim_get_state_view(st0, &view);
        const int32_t np = std::min(view.n_planets, std::min(static_cast<int32_t>(max_planets), 64));
        const double max_ratio = (config::env_galcon_num_send_pcts > 1) ? 1.0 : static_cast<double>(config::env_galcon_send_ratio);
        const double min_ships = static_cast<double>(config::env_galcon_min_send_ships);
        const bool g3_exact = env.isG3Rules();
        for (int32_t i = 0; i < np; ++i) {
            if (view.p_owner[i] != cur_player) { continue; }
            const double ships = view.p_ships[i];
            const double raw_send = std::min(ships, ships * max_ratio);
            const double eff_send = g3_exact ? raw_send : std::floor(raw_send);
            if (eff_send >= min_ships && ships > 0.0) {
                out_legal_planets |= (1ULL << static_cast<unsigned>(i));
            }
        }
        if (config::env_galcon_enable_fleet_redirection && view.n_fleets > 0) {
            std::vector<int32_t> fl_id(view.n_fleets), fl_owner(view.n_fleets), fl_src(view.n_fleets),
                fl_tgt(view.n_fleets), fl_us(view.n_fleets), fl_uc(view.n_fleets);
            std::vector<double> fl_ships(view.n_fleets), fl_cx(view.n_fleets), fl_cy(view.n_fleets), fl_rad(view.n_fleets);
            sim_read_fleets(st0, fl_id.data(), fl_owner.data(), fl_src.data(), fl_tgt.data(),
                            fl_us.data(), fl_uc.data(), fl_ships.data(), fl_cx.data(), fl_cy.data(), fl_rad.data());
            struct FlItem { double ships; int32_t id; int32_t tgt; };
            std::vector<FlItem> fr;
            for (int32_t f = 0; f < view.n_fleets; ++f) {
                if (fl_owner[f] == cur_player) { fr.push_back({fl_ships[f], fl_id[f], fl_tgt[f]}); }
            }
            std::sort(fr.begin(), fr.end(), [](const FlItem& a, const FlItem& b) {
                if (a.ships != b.ships) { return a.ships > b.ships; }
                return a.id < b.id;
            });
            const int32_t n_slots = std::min(static_cast<int32_t>(fr.size()), std::min(static_cast<int32_t>(max_fleets), 64));
            for (int32_t s = 0; s < n_slots; ++s) {
                out_legal_fleets |= (1ULL << static_cast<unsigned>(s));
                out_fleet_targets[static_cast<size_t>(s)] = fr[static_cast<size_t>(s)].tgt;
            }
        }
    }

    if (!with_aux) { return; }

    const int32_t opp_player = 3 - cur_player;
    const int start_step = env.getStepCount();
    const double dt = std::max(1e-3, static_cast<double>(config::env_galcon_tick_seconds));
    const int horizon_ticks[kAuxHorizons] = {
        std::max(1, static_cast<int>(std::lround(3.0 / dt))),
        std::max(1, static_cast<int>(std::lround(7.0 / dt))),
        std::max(1, static_cast<int>(std::lround(12.0 / dt))),
    };

    for (int h = 0; h < kAuxHorizons; ++h) {
        const int target_step = start_step + horizon_ticks[h];
        while (idx < total_actions && !env.isTerminal() && env.getStepCount() < target_step) {
            const bool ok = env.actFastReplay(action_pairs_[idx].first);
            assert(ok);
            (void)ok;
            ++idx;
        }
        const SimState* st = env.getSimState();
        if (!st) { continue; }
        SimStateView view;
        sim_get_state_view(st, &view);
        const int np = std::min(static_cast<int>(view.n_planets), max_planets);
        double my_prod = 0.0;
        double en_prod = 0.0;
        for (int p = 0; p < np; ++p) {
            const int32_t own = view.p_owner[p];
            int8_t cls = 2;
            if (own == cur_player) {
                cls = 0;
                my_prod += std::max(0.0, view.p_prod[p]);
            } else if (own == opp_player) {
                cls = 1;
                en_prod += std::max(0.0, view.p_prod[p]);
            }
            out_aux_own[static_cast<size_t>(p) * static_cast<size_t>(kAuxHorizons) + static_cast<size_t>(h)] = cls;
        }
        const double total_owned_prod = my_prod + en_prod;
        out_aux_prod_share[static_cast<size_t>(h)] = (total_owned_prod > 1e-6) ? static_cast<float>(my_prod / total_owned_prod) : 0.5f;
    }
}

void GalconEnvLoader::getPairedFeaturesAndMultiselectLegalMasks(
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
    bool with_aux) const
{
    static constexpr int kAuxHorizons = 3;
    const int max_planets = GalconEnv::computeMaxPlanets();
    const int max_fleets = GalconEnv::computeMaxFleetsPerSide();
    if (with_aux) {
        out_aux_own_a.assign(static_cast<size_t>(max_planets) * static_cast<size_t>(kAuxHorizons), static_cast<int8_t>(-1));
        out_aux_prod_share_a.assign(static_cast<size_t>(kAuxHorizons), 0.5f);
        out_aux_own_b.assign(static_cast<size_t>(max_planets) * static_cast<size_t>(kAuxHorizons), static_cast<int8_t>(-1));
        out_aux_prod_share_b.assign(static_cast<size_t>(kAuxHorizons), 0.5f);
    }
    out_legal_planets_a = 0ULL;
    out_legal_fleets_a = 0ULL;
    out_fleet_targets_a.assign(static_cast<size_t>(max_fleets), -1);
    out_legal_planets_b = 0ULL;
    out_legal_fleets_b = 0ULL;
    out_fleet_targets_b.assign(static_cast<size_t>(max_fleets), -1);

    auto extract_legal_masks = [max_planets, max_fleets](
                                   const SimState* st0,
                                   int32_t cur_player,
                                   bool g3_exact,
                                   uint64_t& out_lp,
                                   uint64_t& out_lf,
                                   std::vector<int32_t>& out_ft) {
        if (!st0) { return; }
        SimStateView view;
        sim_get_state_view(st0, &view);
        const int32_t np = std::min(view.n_planets, std::min(static_cast<int32_t>(max_planets), 64));
        const double max_ratio = (config::env_galcon_num_send_pcts > 1) ? 1.0 : static_cast<double>(config::env_galcon_send_ratio);
        const double min_ships = static_cast<double>(config::env_galcon_min_send_ships);
        for (int32_t i = 0; i < np; ++i) {
            if (view.p_owner[i] != cur_player) { continue; }
            const double ships = view.p_ships[i];
            const double raw_send = std::min(ships, ships * max_ratio);
            const double eff_send = g3_exact ? raw_send : std::floor(raw_send);
            if (eff_send >= min_ships && ships > 0.0) {
                out_lp |= (1ULL << static_cast<unsigned>(i));
            }
        }
        if (config::env_galcon_enable_fleet_redirection && view.n_fleets > 0) {
            std::vector<int32_t> fl_id(view.n_fleets), fl_owner(view.n_fleets), fl_src(view.n_fleets),
                fl_tgt(view.n_fleets), fl_us(view.n_fleets), fl_uc(view.n_fleets);
            std::vector<double> fl_ships(view.n_fleets), fl_cx(view.n_fleets), fl_cy(view.n_fleets), fl_rad(view.n_fleets);
            sim_read_fleets(st0, fl_id.data(), fl_owner.data(), fl_src.data(), fl_tgt.data(),
                            fl_us.data(), fl_uc.data(), fl_ships.data(), fl_cx.data(), fl_cy.data(), fl_rad.data());
            struct FlItem { double ships; int32_t id; int32_t tgt; };
            std::vector<FlItem> fr;
            for (int32_t f = 0; f < view.n_fleets; ++f) {
                if (fl_owner[f] == cur_player) { fr.push_back({fl_ships[f], fl_id[f], fl_tgt[f]}); }
            }
            std::sort(fr.begin(), fr.end(), [](const FlItem& a, const FlItem& b) {
                if (a.ships != b.ships) { return a.ships > b.ships; }
                return a.id < b.id;
            });
            const int32_t n_slots = std::min(static_cast<int32_t>(fr.size()), std::min(static_cast<int32_t>(max_fleets), 64));
            for (int32_t s = 0; s < n_slots; ++s) {
                out_lf |= (1ULL << static_cast<unsigned>(s));
                out_ft[static_cast<size_t>(s)] = fr[static_cast<size_t>(s)].tgt;
            }
        }
    };

    GalconEnv env;
    env.reset(getMapSeed());
    const int total_actions = static_cast<int>(action_pairs_.size());
    const int limit_a = std::min(pos_a, total_actions);
    const int limit_b = std::min(pos_b, total_actions);
    int idx = 0;
    for (; idx < limit_a; ++idx) {
        const bool ok = env.actFastReplay(action_pairs_[idx].first);
        assert(ok);
        (void)ok;
    }
    out_features_a = env.getFeatures(rotation);
    const int32_t cur_player_a = (env.getTurn() == Player::kPlayer1) ? 1 : 2;
    extract_legal_masks(env.getSimState(), cur_player_a, env.isG3Rules(), out_legal_planets_a, out_legal_fleets_a, out_fleet_targets_a);

    for (; idx < limit_b; ++idx) {
        const bool ok = env.actFastReplay(action_pairs_[idx].first);
        assert(ok);
        (void)ok;
    }
    out_features_b = env.getFeatures(rotation);
    const int32_t cur_player_b = (env.getTurn() == Player::kPlayer1) ? 1 : 2;
    extract_legal_masks(env.getSimState(), cur_player_b, env.isG3Rules(), out_legal_planets_b, out_legal_fleets_b, out_fleet_targets_b);

    if (!with_aux) { return; }

    const int32_t opp_player_a = 3 - cur_player_a;
    const int32_t opp_player_b = 3 - cur_player_b;
    const int start_step = env.getStepCount();
    const double dt = std::max(1e-3, static_cast<double>(config::env_galcon_tick_seconds));
    const int horizon_ticks[kAuxHorizons] = {
        std::max(1, static_cast<int>(std::lround(3.0 / dt))),
        std::max(1, static_cast<int>(std::lround(7.0 / dt))),
        std::max(1, static_cast<int>(std::lround(12.0 / dt))),
    };

    for (int h = 0; h < kAuxHorizons; ++h) {
        const int target_step = start_step + horizon_ticks[h];
        while (idx < total_actions && !env.isTerminal() && env.getStepCount() < target_step) {
            const bool ok = env.actFastReplay(action_pairs_[idx].first);
            assert(ok);
            (void)ok;
            ++idx;
        }
        const SimState* st = env.getSimState();
        if (!st) { continue; }
        SimStateView view;
        sim_get_state_view(st, &view);
        const int np = std::min(static_cast<int>(view.n_planets), max_planets);
        double my_prod_a = 0.0, en_prod_a = 0.0;
        double my_prod_b = 0.0, en_prod_b = 0.0;
        for (int p = 0; p < np; ++p) {
            const int32_t own = view.p_owner[p];
            const double prod = std::max(0.0, view.p_prod[p]);
            int8_t cls_a = 2;
            if (own == cur_player_a) {
                cls_a = 0;
                my_prod_a += prod;
            } else if (own == opp_player_a) {
                cls_a = 1;
                en_prod_a += prod;
            }
            int8_t cls_b = 2;
            if (own == cur_player_b) {
                cls_b = 0;
                my_prod_b += prod;
            } else if (own == opp_player_b) {
                cls_b = 1;
                en_prod_b += prod;
            }
            const size_t off = static_cast<size_t>(p) * static_cast<size_t>(kAuxHorizons) + static_cast<size_t>(h);
            out_aux_own_a[off] = cls_a;
            out_aux_own_b[off] = cls_b;
        }
        const double total_a = my_prod_a + en_prod_a;
        const double total_b = my_prod_b + en_prod_b;
        out_aux_prod_share_a[static_cast<size_t>(h)] = (total_a > 1e-6) ? static_cast<float>(my_prod_a / total_a) : 0.5f;
        out_aux_prod_share_b[static_cast<size_t>(h)] = (total_b > 1e-6) ? static_cast<float>(my_prod_b / total_b) : 0.5f;
    }
}

int GalconEnvLoader::getPolicySize() const
{
    if (GalconEnv::isEntityObsMode() && config::env_galcon_enable_multiselect) {
        return 1 + GalconEnv::computeMaxPlanets();
    }
    const int slots = GalconEnv::computeNumSlots();
    const int pair_count = slots * slots;
    const int redir_count = GalconEnv::computeRedirActionCount();
    const int num_pcts = std::max(1, config::env_galcon_num_send_pcts);
    return 1 + num_pcts * pair_count + (config::env_galcon_enable_fleet_redirection ? redir_count : 0);
}

int GalconEnvLoader::getPairPolicySize() const
{
    if (GalconEnv::isEntityObsMode() && config::env_galcon_enable_multiselect) {
        return 1 + GalconEnv::computeMaxPlanets();
    }
    const int slots = GalconEnv::computeNumSlots();
    const int pair_count = slots * slots;
    const int redir_count = GalconEnv::computeRedirActionCount();
    return 1 + pair_count + (config::env_galcon_enable_fleet_redirection ? redir_count : 0);
}

void GalconEnvLoader::getSparseMultiselectPolicy(const int pos, std::vector<MultiselectPolicyEntry>& out_entries) const
{
    out_entries.clear();
    if (pos >= static_cast<int>(action_pairs_.size())) { return; }
    const auto ps_it = action_pairs_[pos].second.find("PS");
    if (ps_it != action_pairs_[pos].second.end() && ps_it->second == "0") { return; }
    const auto it = action_pairs_[pos].second.find("P");
    const std::string policy_distribution = (it != action_pairs_[pos].second.end()) ? it->second : "";
    if (policy_distribution.empty()) {
        const auto& a = action_pairs_[pos].first;
        out_entries.push_back({a.getMsTargetIdx(), a.getMsPctIdx(), a.getMsPlanetMask(), a.getMsFleetMask(), 1.0f});
        return;
    }
    std::string tmp;
    float total = 0.0f;
    std::istringstream iss(policy_distribution);
    while (std::getline(iss, tmp, ',')) {
        const size_t colon = tmp.find(':');
        if (colon == std::string::npos) { continue; }
        const std::string tok = tmp.substr(0, colon);
        const float count = std::stof(tmp.substr(colon + 1));
        if (count <= 0.0f) { continue; }
        int16_t tgt = -1;
        int8_t pct = 0;
        uint64_t pmask = 0ULL;
        uint64_t fmask = 0ULL;
        if (!GalconAction::parseMultiselectToken(tok, tgt, pct, pmask, fmask)) { continue; }
        out_entries.push_back({tgt, pct, pmask, fmask, count});
        total += count;
    }
    if (total > 0.0f) {
        const float inv = 1.0f / total;
        for (auto& e : out_entries) { e.prob *= inv; }
    }
}

void GalconEnvLoader::getSparsePolicy(const int pos, utils::Rotation rotation, std::vector<std::pair<int, float>>& out_entries) const
{
    out_entries.clear();
    if (pos >= static_cast<int>(action_pairs_.size())) { return; }
    const auto ps_it = action_pairs_[pos].second.find("PS");
    if (ps_it != action_pairs_[pos].second.end() && ps_it->second == "0") { return; }
    const auto it = action_pairs_[pos].second.find("P");
    const std::string policy_distribution = (it != action_pairs_[pos].second.end()) ? it->second : "";
    if (policy_distribution.empty()) {
        out_entries.emplace_back(getRotateAction(action_pairs_[pos].first.getActionID(), rotation), 1.0f);
        return;
    }
    std::string tmp;
    float total = 0.0f;
    std::istringstream iss(policy_distribution);
    while (std::getline(iss, tmp, ',')) {
        const size_t colon = tmp.find(':');
        if (colon == std::string::npos) { continue; }
        const int rot_action = getRotateAction(std::stoi(tmp.substr(0, colon)), rotation);
        const float count = std::stof(tmp.substr(colon + 1));
        if (count <= 0.0f) { continue; }
        out_entries.emplace_back(rot_action, count);
        total += count;
    }
    if (total > 0.0f) {
        const float inv = 1.0f / total;
        for (auto& kv : out_entries) { kv.second *= inv; }
    }
}

int GalconEnvLoader::getRotatePosition(int position, utils::Rotation rotation) const
{
    if (GalconEnv::isEntityObsMode()) { return position; }
    const int w = GalconEnv::computeGridWidth();
    const int h = GalconEnv::computeGridHeight();
    if (w == h) {
        return utils::getPositionByRotating(rotation, position, w);
    }
    const int x = position % w;
    const int y = position / w;
    int rx = x;
    int ry = y;
    switch (rotation) {
        case utils::Rotation::kRotationNone:
        case utils::Rotation::kRotation90:
            break;
        case utils::Rotation::kRotation180:
        case utils::Rotation::kRotation270:
            rx = w - 1 - x;
            ry = h - 1 - y;
            break;
        case utils::Rotation::kHorizontalRotation:
        case utils::Rotation::kHorizontalRotation90:
            ry = h - 1 - y;
            break;
        case utils::Rotation::kHorizontalRotation180:
        case utils::Rotation::kHorizontalRotation270:
            rx = w - 1 - x;
            break;
        default:
            break;
    }
    return ry * w + rx;
}

int GalconEnvLoader::getRotateAction(int action_id, utils::Rotation rotation) const
{
    if (action_id == 0 || GalconEnv::isEntityObsMode()) { return action_id; }
    const int cells = GalconEnv::computeGridWidth() * GalconEnv::computeGridHeight();
    const int pair_count = cells * cells;
    const int offset = action_id - 1;
    const int layer = offset / pair_count;
    const int rem = offset % pair_count;
    const int src = rem / cells;
    const int dst = rem % cells;
    return 1 + layer * pair_count + getRotatePosition(src, rotation) * cells + getRotatePosition(dst, rotation);
}

} // namespace minizero::env::galcon
