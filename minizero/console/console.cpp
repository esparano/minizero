#include "console.h"
#include "configuration.h"
#include "create_actor.h"
#include "create_network.h"
#include "sgf_loader.h"
#include "time_system.h"
#include <algorithm>
#include <climits>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <ATen/Parallel.h>
#include <torch/cuda.h>
#include <utility>

namespace minizero::console {

using namespace network;

Console::Console()
    : network_(nullptr),
      actor_(nullptr)
{
    RegisterFunction("gogui-analyze_commands", this, &Console::cmdGoguiAnalyzeCommands);
    RegisterFunction("list_commands", this, &Console::cmdListCommands);
    RegisterFunction("name", this, &Console::cmdName);
    RegisterFunction("version", this, &Console::cmdVersion);
    RegisterFunction("protocol_version", this, &Console::cmdProtocalVersion);
    RegisterFunction("clear_board", this, &Console::cmdClearBoard);
    RegisterFunction("showboard", this, &Console::cmdShowBoard);
    RegisterFunction("play", this, &Console::cmdPlay);
    RegisterFunction("boardsize", this, &Console::cmdBoardSize);
    RegisterFunction("genmove", this, &Console::cmdGenmove);
    RegisterFunction("reg_genmove", this, &Console::cmdGenmove);
    RegisterFunction("final_score", this, &Console::cmdFinalScore);
    RegisterFunction("pv", this, &Console::cmdPV);
    RegisterFunction("pv_string", this, &Console::cmdPVString);
    RegisterFunction("last_value", this, &Console::cmdLastValue);
    RegisterFunction("eval_value", this, &Console::cmdEvalValue);
    RegisterFunction("game_string", this, &Console::cmdGameString);
    RegisterFunction("load_model", this, &Console::cmdLoadModel);
    RegisterFunction("get_conf_str", this, &Console::cmdGetConfigString);
    RegisterFunction("load_game", this, &Console::cmdLoadGame);
#if GALCON
    RegisterFunction("set_seed", this, &Console::cmdSetSeed);
    RegisterFunction("step_sim", this, &Console::cmdStepSim);
    RegisterFunction("step_sim_dt", this, &Console::cmdStepSimDt);
#endif
}

void Console::initialize()
{
    if (!network_) {
        const int gpu_id = (torch::cuda::device_count() > 0 ? 0 : -1);
        if (gpu_id == -1) { at::set_num_threads(1); }
        network_ = createNetwork(config::nn_file_name, gpu_id);
    }
    if (!actor_) {
        int effective_max_sim = config::actor_num_simulation;
        int effective_max_k = config::actor_sampled_action_size;
        if (config::actor_sampled_root_action_size > 0) {
            effective_max_k = std::max(effective_max_k, config::actor_sampled_root_action_size);
        }
        if (config::actor_use_playout_cap_randomization) {
            effective_max_sim = std::max({effective_max_sim, config::actor_pcr_full_simulations, config::actor_pcr_fast_simulations});
            if (config::actor_pcr_full_sampled_action_size > 0) {
                effective_max_k = std::max(effective_max_k, config::actor_pcr_full_sampled_action_size);
            }
            if (config::actor_pcr_fast_sampled_action_size > 0) {
                effective_max_k = std::max(effective_max_k, config::actor_pcr_fast_sampled_action_size);
            }
        }
        uint64_t max_branch = (config::actor_use_sampled_actions && effective_max_k > 0)
                                  ? std::min<uint64_t>(network_->getActionSize(), static_cast<uint64_t>(effective_max_k))
                                  : static_cast<uint64_t>(network_->getActionSize());
        uint64_t tree_node_size = static_cast<uint64_t>(effective_max_sim + 1) * max_branch;
#if GALCON
        if (config::env_galcon_simultaneous_moves) {
            tree_node_size = static_cast<uint64_t>(effective_max_sim + 2) * 2 * max_branch;
        }
#endif
        actor_ = actor::createActor(tree_node_size, network_);
    }
    actor_->setNetwork(network_);

    // forward the network several times to warmup since the first few forwards requires some initialization time
    const int num_warmup_forward = 3;
    if (network_->getNetworkTypeName() == "alphazero") {
        std::shared_ptr<network::AlphaZeroNetwork> alphazero_network = std::static_pointer_cast<network::AlphaZeroNetwork>(network_);
        for (int i = 0; i < num_warmup_forward; ++i) {
            for (int j = 0; j < config::actor_mcts_think_batch_size; ++j) { alphazero_network->pushBack(actor_->getEnvironment().getFeatures()); }
            alphazero_network->forward();
        }
    } else if (network_->getNetworkTypeName() == "muzero" || network_->getNetworkTypeName() == "muzero_atari") {
        std::shared_ptr<network::MuZeroNetwork> muzero_network = std::static_pointer_cast<network::MuZeroNetwork>(network_);
        for (int i = 0; i < num_warmup_forward; ++i) {
            for (int j = 0; j < config::actor_mcts_think_batch_size; ++j) { muzero_network->pushBackInitialData(actor_->getEnvironment().getFeatures()); }
            muzero_network->initialInference();
        }
    } else {
        assert(false); // should not be here
    }
}

void Console::executeCommand(std::string command)
{
    if (!network_ || !actor_) { initialize(); }
    if (command.back() == '\r') { command.pop_back(); }
    if (command.empty()) { return; }

    // parse command to args
    std::stringstream ss(command);
    std::string tmp;
    std::vector<std::string> args;
    while (std::getline(ss, tmp, ' ')) { args.push_back(tmp); }

    // save command id if first argument is a number
    command_id_ = "";
    if (!args[0].empty() && args[0].find_first_not_of("0123456789") == std::string::npos) {
        command_id_ = args[0];
        args.erase(args.begin());
    }

    // execute function
    if (function_map_.count(args[0]) == 0) { return reply(ConsoleResponse::kFail, "Unknown command: " + command); }
    (*function_map_[args[0]])(args);
}

void Console::cmdGoguiAnalyzeCommands(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 1, 1)) { return; }
    std::string registered_cmd = "sboard/policy_value/pv\n";
    reply(console::ConsoleResponse::kSuccess, registered_cmd);
}

void Console::cmdListCommands(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 1, 1)) { return; }
    std::ostringstream oss;
    for (const auto& command : function_map_) { oss << command.first << std::endl; }
    reply(ConsoleResponse::kSuccess, oss.str());
}

void Console::cmdName(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 1, 1)) { return; }
    reply(ConsoleResponse::kSuccess, "minizero");
}

void Console::cmdVersion(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 1, 1)) { return; }
    reply(ConsoleResponse::kSuccess, "1.0");
}

void Console::cmdProtocalVersion(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 1, 1)) { return; }
    reply(ConsoleResponse::kSuccess, "2");
}

void Console::cmdClearBoard(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 1, 1)) { return; }
    actor_->reset();
    reply(ConsoleResponse::kSuccess, "");
}

void Console::cmdShowBoard(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 1, 1)) { return; }
    reply(ConsoleResponse::kSuccess, "\n" + actor_->getEnvironment().toString());
}

void Console::cmdPlay(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 3, INT_MAX)) { return; }
    std::string action_string = args[2];
    std::vector<std::string> act_args;
    for (unsigned int i = 1; i < args.size(); i++) { act_args.push_back(args[i]); }
    if (!actor_->act(act_args) && !actor_->isEnvTerminal()) { return reply(ConsoleResponse::kFail, "Invalid action: \"" + action_string + "\""); }
    reply(ConsoleResponse::kSuccess, "");
}

void Console::cmdBoardSize(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 2, 2)) { return; }
    minizero::config::env_board_size = stoi(args[1]);
    initialize();
    reply(ConsoleResponse::kSuccess, "\n" + actor_->getEnvironment().toString());
}

void Console::cmdGenmove(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 2, 2)) { return; }

    if (actor_->isEnvTerminal()) { return reply(ConsoleResponse::kSuccess, "PASS"); }
    actor_->getEnvironment().setTurn(minizero::env::charToPlayer(args[1].c_str()[0]));
    boost::posix_time::ptime start_ptime = utils::TimeSystem::getLocalTime();
    const Action action = actor_->think((args[0] == "genmove" ? true : false), true);
    std::cerr << "Spent Time = " << (utils::TimeSystem::getLocalTime() - start_ptime).total_milliseconds() / 1000.0f << " (s)" << std::endl;
    if (actor_->isResign()) { return reply(ConsoleResponse::kSuccess, "Resign"); }

    reply(ConsoleResponse::kSuccess, action.toConsoleString());
}

void Console::cmdFinalScore(const std::vector<std::string>& args)
{
    reply(ConsoleResponse::kSuccess, std::to_string(actor_->getEvalScore()));
}

void Console::cmdPV(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 1, 1)) { return; }

    float value;
    std::vector<float> policy;
    utils::Rotation rotation = config::actor_use_random_rotation_features ? static_cast<utils::Rotation>(utils::Random::randInt() % static_cast<int>(utils::Rotation::kRotateSize)) : utils::Rotation::kRotationNone;
    calculatePolicyValue(policy, value, rotation);

    const Environment& env_transition = actor_->getEnvironment();
    std::vector<std::pair<std::string, float>> sorted_policy;
    for (size_t action_id = 0; action_id < policy.size(); ++action_id) {
        Action action(action_id, env_transition.getTurn());
        if (!env_transition.isLegalAction(action)) { continue; }
        sorted_policy.push_back(make_pair(action.toConsoleString(), policy[action_id]));
    }

    std::ostringstream oss;
    std::sort(sorted_policy.begin(), sorted_policy.end(), [](const std::pair<std::string, float>& a, const std::pair<std::string, float>& b) { return (a.second > b.second); });
    oss << "[rotation] " << utils::getRotationString(rotation) << std::endl;
    oss << "[policy] ";
    for (size_t i = 0; i < sorted_policy.size(); i++) { oss << sorted_policy[i].first << ": " << std::fixed << std::setprecision(3) << sorted_policy[i].second << " "; }
    oss << std::endl;
    oss << "[value] " << value << std::endl;
    std::cerr << oss.str() << std::endl;

    // for GUI
    oss.str("");
    oss.clear();
    int board_size = minizero::config::env_board_size;
    oss << std::endl;
    for (int row = board_size - 1; row >= 0; row--) {
        for (int col = 0; col < board_size; col++) {
            int action_id = row * board_size + col;
            oss << (env_transition.isLegalAction(Action(action_id, env_transition.getTurn())) ? std::to_string(policy[action_id] * 100).substr(0, 4) + "%" : "\"\"") << " ";
        }
        oss << std::endl;
    }

    reply(ConsoleResponse::kSuccess, oss.str());
}

void Console::cmdPVString(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 1, 1)) { return; }

    float value;
    std::vector<float> policy;
    utils::Rotation rotation = config::actor_use_random_rotation_features ? static_cast<utils::Rotation>(utils::Random::randInt() % static_cast<int>(utils::Rotation::kRotateSize)) : utils::Rotation::kRotationNone;
    calculatePolicyValue(policy, value, rotation);

    std::ostringstream oss;
    oss << std::endl;
    oss << "[value] " << value << std::endl;
    const Environment& env_transition = actor_->getEnvironment();
    for (size_t action_id = 0; action_id < policy.size(); ++action_id) {
        Action action(action_id, env_transition.getTurn());
        if (!env_transition.isLegalAction(action)) { continue; }
        oss << action.toConsoleString() << " " << std::to_string(policy[action_id] * 100).substr(0, 4) << " ";
    }
    reply(ConsoleResponse::kSuccess, oss.str());
}

void Console::cmdLastValue(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 1, 1)) { return; }
    const auto vals = actor_->getLastResignValues();
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(5) << vals.first << " " << vals.second;
    reply(ConsoleResponse::kSuccess, oss.str());
}

void Console::cmdEvalValue(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 1, 2)) { return; }
    Environment& env = actor_->getEnvironment();
    const env::Player saved_turn = env.getTurn();
    env::Player target_turn = saved_turn;
    if (args.size() == 2) {
        target_turn = env::charToPlayer(args[1].c_str()[0]);
        env.setTurn(target_turn);
    }
    float raw_value = 0.0f;
    std::vector<float> policy;
    calculatePolicyValue(policy, raw_value, utils::Rotation::kRotationNone);
    env.setTurn(saved_turn);

    const float own_value = (target_turn == env::charToPlayer(config::actor_mcts_value_flipping_player)) ? -raw_value : raw_value;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(5) << own_value;
    reply(ConsoleResponse::kSuccess, oss.str());
}

void Console::cmdGameString(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 1, 1)) { return; }
    EnvironmentLoader env_loader;
    const Environment& env_transition = actor_->getEnvironment();
    env_loader.loadFromEnvironment(env_transition);
    reply(ConsoleResponse::kSuccess, env_loader.toString());
}

void Console::cmdLoadModel(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 2, 2)) { return; }
    minizero::config::nn_file_name = args[1];
    network_ = nullptr;
    initialize();
    reply(ConsoleResponse::kSuccess, "");
}

void Console::cmdGetConfigString(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 2, 2)) { return; }
    std::ostringstream oss;
    config::ConfigureLoader cl;
    config::setConfiguration(cl);
    oss << std::endl;
    for (auto& conf_key : utils::stringToVector(args[1], ":")) { oss << cl.getConfig(conf_key); }
    reply(ConsoleResponse::kSuccess, oss.str());
}

void Console::cmdLoadGame(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 2, 2)) { return; }

    EnvironmentLoader env_loader;
    if (!env_loader.loadFromFile(args[1])) { return reply(ConsoleResponse::kFail, "Failed to load SGF file"); }

    if (!env_loader.getTag("SZ").empty()) {
        int board_size = std::stoi(env_loader.getTag("SZ"));
        if (board_size != config::env_board_size) {
            config::env_board_size = board_size;
            network_ = nullptr;
            actor_ = nullptr;
            initialize();
        }
    }

    actor_->reset();
    if (!env_loader.getTag("SD").empty()) { // environment requires specific seed
#if ATARI || PUZZLE2048 || TETRISBLOCKPUZZLE
        actor_->getEnvironment().reset(std::stoi(env_loader.getTag("SD")));
#elif RUBIKS
        actor_->getEnvironment().reset(std::stoi(env_loader.getTag("SD")), std::stoi(env_loader.getTag("SC")));
#else
        return reply(ConsoleResponse::kFail, "Failed to set environment seed");
#endif
    }

    const auto& action_pairs = env_loader.getActionPairs();
    for (size_t i = 0; i < action_pairs.size(); ++i) {
        const Action& act = action_pairs[i].first;
        bool ok = actor_->act(act);
        if (!ok) {
            std::ostringstream oss;
            oss << "Invalid SGF action at move " << (i + 1) << ": " << act.toConsoleString();
            return reply(ConsoleResponse::kFail, oss.str());
        }
    }

    reply(ConsoleResponse::kSuccess, "\n" + actor_->getEnvironment().toString());
}

void Console::calculatePolicyValue(std::vector<float>& policy, float& value, utils::Rotation rotation /* = utils::Rotation::kRotationNone */)
{
    if (network_->getNetworkTypeName() == "alphazero") {
        std::shared_ptr<network::AlphaZeroNetwork> alphazero_network = std::static_pointer_cast<network::AlphaZeroNetwork>(network_);
        int index = alphazero_network->pushBack(actor_->getEnvironment().getFeatures(rotation));
        std::shared_ptr<NetworkOutput> network_output = alphazero_network->forward()[index];
        std::shared_ptr<minizero::network::AlphaZeroNetworkOutput> zero_output = std::static_pointer_cast<minizero::network::AlphaZeroNetworkOutput>(network_output);
        value = zero_output->value_;
        policy.clear();
        for (size_t action_id = 0; action_id < zero_output->policy_.size(); ++action_id) {
            int rotated_id = actor_->getEnvironment().getRotateAction(action_id, rotation);
            policy.push_back(zero_output->policy_[rotated_id]);
        }
    } else if (network_->getNetworkTypeName() == "muzero" || network_->getNetworkTypeName() == "muzero_atari") {
        std::shared_ptr<network::MuZeroNetwork> muzero_network = std::static_pointer_cast<network::MuZeroNetwork>(network_);
        int index = muzero_network->pushBackInitialData(actor_->getEnvironment().getFeatures());
        std::shared_ptr<NetworkOutput> network_output = muzero_network->initialInference()[index];
        std::shared_ptr<minizero::network::MuZeroNetworkOutput> zero_output = std::static_pointer_cast<minizero::network::MuZeroNetworkOutput>(network_output);
        policy.assign(zero_output->policy_.begin(), zero_output->policy_.end());
        value = zero_output->value_;
    } else {
        assert(false); // should not be here
    }
}

bool Console::checkArgument(const std::vector<std::string>& args, int min_argc, int max_argc)
{
    int size = args.size();
    if (size >= min_argc && size <= max_argc) { return true; }

    std::ostringstream oss;
    oss << "command requires ";
    if (min_argc == max_argc) {
        oss << "exactly " << min_argc << " argument" << (min_argc == 1 ? "" : "s");
    } else {
        oss << min_argc << " to " << max_argc << " arguments";
    }

    reply(ConsoleResponse::kFail, oss.str());
    return false;
}

void Console::reply(ConsoleResponse response, const std::string& reply)
{
    std::cout << static_cast<char>(response) << command_id_ << " " << reply << "\n\n";
}

#if GALCON
void Console::cmdSetSeed(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 2, 2)) { return; }
    const uint32_t seed = static_cast<uint32_t>(std::stoul(args[1]));
    actor_->reset();
    actor_->getEnvironment().reset(seed);
    actor_->resetSearch();
    reply(ConsoleResponse::kSuccess, "");
}

void Console::cmdStepSim(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 3, 3)) { return; }
    auto split_orders = [](const std::string& raw) -> std::vector<std::string> {
        std::vector<std::string> out;
        if (raw.empty() || raw == "-" || raw == "PASS" || raw == "pass" || raw == "0") { return out; }
        std::stringstream ss(raw);
        std::string item;
        while (std::getline(ss, item, ';')) {
            if (!item.empty()) { out.push_back(item); }
        }
        return out;
    };
    const std::vector<std::string> p1_orders = split_orders(args[1]);
    const std::vector<std::string> p2_orders = split_orders(args[2]);
    if (!actor_->getEnvironment().stepSimultaneous(p1_orders, p2_orders) && !actor_->isEnvTerminal()) {
        return reply(ConsoleResponse::kFail, "Failed to step simultaneous tick");
    }
    reply(ConsoleResponse::kSuccess, "");
}

void Console::cmdStepSimDt(const std::vector<std::string>& args)
{
    if (!checkArgument(args, 6, 6)) { return; }
    const double step_dt = std::stod(args[1]);
    const int step_substeps = std::stoi(args[2]);
    const bool advance_step = (std::stoi(args[3]) != 0);
    auto split_orders = [](const std::string& raw) -> std::vector<std::string> {
        std::vector<std::string> out;
        if (raw.empty() || raw == "-" || raw == "PASS" || raw == "pass" || raw == "0") { return out; }
        std::stringstream ss(raw);
        std::string item;
        while (std::getline(ss, item, ';')) {
            if (!item.empty()) { out.push_back(item); }
        }
        return out;
    };
    const std::vector<std::string> p1_orders = split_orders(args[4]);
    const std::vector<std::string> p2_orders = split_orders(args[5]);
    if (!actor_->getEnvironment().stepSimultaneousWithDt(p1_orders, p2_orders, step_dt, step_substeps, advance_step) && !actor_->isEnvTerminal()) {
        return reply(ConsoleResponse::kFail, "Failed to step simultaneous sub-tick");
    }
    reply(ConsoleResponse::kSuccess, "");
}
#endif

} // namespace minizero::console
