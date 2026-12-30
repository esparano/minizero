#include "actor_group.h"
#include "configuration.h"
#include "create_actor.h"
#include "create_network.h"
#include "random.h"
#include <algorithm>
#include <chrono>
#include <thread>
#include <unistd.h>
#include <iostream>
#include <memory>
#include <string>
#include <ATen/Parallel.h>
#include <torch/cuda.h>
#include <utility>

namespace minizero::actor {

using namespace network;
using namespace utils;

int ThreadSharedData::getAvailableActorIndex()
{
    std::lock_guard lock(mutex_);
    return (actor_index_ < static_cast<int>(actors_.size()) ? actor_index_++ : actors_.size());
}

void ThreadSharedData::outputGame(const std::shared_ptr<BaseActor>& actor)
{
    int game_length = actor->getEnvironment().getActionHistory().size();
    std::pair<int, int> data_range = calculateTrainingDataRange(actor);

    std::ostringstream oss;
    bool is_terminal = (config::zero_actor_intermediate_sequence_length == 0 || actor->isEnvTerminal());
    oss << "SelfPlay "
        << (is_terminal ? "true" : "false") << " "                                                                         // is terminal
        << (data_range.second - data_range.first + 1) << " "                                                               // data length
        << game_length << " "                                                                                              // game length
        << actor->getEnvironment().getEvalScore(!actor->isEnvTerminal()) << " "                                            // return
        << actor->getRecord({{"DLEN", std::to_string(data_range.first) + "-" + std::to_string(data_range.second)}}) << " " // game record
        << "#";                                                                                                            // end mark for a valid game

    if (!is_terminal) {
        // delete action info history if not complete record to save memory
        auto& action_info_history = actor->getActionInfoHistory();
        for (int i = data_range.first; i <= data_range.second; ++i) {
            action_info_history[i].clear();
            action_info_history[i].shrink_to_fit();
        }
    }

    std::lock_guard lock(mutex_);
    std::cout << oss.str() << std::endl;
}

std::pair<int, int> ThreadSharedData::calculateTrainingDataRange(const std::shared_ptr<BaseActor>& actor)
{
    int game_length = actor->getEnvironment().getActionHistory().size();
    int data_start = 0, data_end = game_length - 1;
    if (config::zero_actor_intermediate_sequence_length > 0) {
        data_end = std::max(0, (actor->getEnvironment().isTerminal() ? data_end : data_end - config::learner_muzero_unrolling_step - config::learner_n_step_return));
        data_start = std::max(0, (actor->getEnvironment().isTerminal() ? data_end - data_end % config::zero_actor_intermediate_sequence_length : data_end + 1 - config::zero_actor_intermediate_sequence_length));
        if (actor->getEnvironment().isTerminal() && (data_end % config::zero_actor_intermediate_sequence_length < config::learner_muzero_unrolling_step + config::learner_n_step_return)) {
            data_start = std::max(0, data_start - config::zero_actor_intermediate_sequence_length);
        }
    }
    return {data_start, data_end};
}

void SlaveThread::initialize()
{
    int seed = config::program_auto_seed ? std::random_device()() : config::program_seed + id_;
    Random::seed(seed);
}

void SlaveThread::runJob()
{
    if (getSharedData()->do_cpu_job_) {
        while (doCPUJob()) {}
    } else {
        doGPUJob();
    }
}

bool SlaveThread::doCPUJob()
{
    size_t actor_id = getSharedData()->getAvailableActorIndex();
    if (actor_id >= getSharedData()->actors_.size()) { return false; }

    std::shared_ptr<BaseActor>& actor = getSharedData()->actors_[actor_id];
    int network_id = actor_id % getSharedData()->networks_.size();
    int network_output_id = actor->getNNEvaluationBatchIndex();
    if (network_output_id >= 0) {
        assert(network_output_id < static_cast<int>(getSharedData()->network_outputs_[network_id].size()));
        actor->afterNNEvaluation(getSharedData()->network_outputs_[network_id][network_output_id]);
        if (actor->isSearchDone()) { handleSearchDone(actor_id); }
    }
    actor->beforeNNEvaluation();
    return true;
}

void SlaveThread::doGPUJob()
{
    if (id_ >= static_cast<int>(getSharedData()->networks_.size())) { return; }

    std::shared_ptr<Network>& network = getSharedData()->networks_[id_];
    if (network->getNetworkTypeName() == "alphazero") {
        std::shared_ptr<AlphaZeroNetwork> az_network = std::static_pointer_cast<AlphaZeroNetwork>(network);
        const bool need_policy = !config::actor_use_sampled_actions;
        if (az_network->getBatchSize() > 0) { getSharedData()->network_outputs_[id_] = az_network->forward(need_policy); }
    } else if (network->getNetworkTypeName() == "muzero" || network->getNetworkTypeName() == "muzero_atari") {
        std::shared_ptr<MuZeroNetwork> muzero_network = std::static_pointer_cast<MuZeroNetwork>(network);
        if (muzero_network->getInitialInputBatchSize() > 0) {
            const bool need_policy = !config::actor_use_sampled_actions;
            getSharedData()->network_outputs_[id_] = muzero_network->initialInference(need_policy, /*need_logits=*/true);
        } else if (muzero_network->getRecurrentInputBatchSize() > 0) {
            const bool need_policy = !config::actor_use_sampled_actions || config::actor_sampled_with_replacement;
            const bool need_logits = !config::actor_use_sampled_actions || !config::actor_sampled_with_replacement;
            getSharedData()->network_outputs_[id_] = muzero_network->recurrentInference(need_policy, need_logits);
        }
    }
}

void SlaveThread::handleSearchDone(int actor_id)
{
    assert(actor_id >= 0 && actor_id < static_cast<int>(getSharedData()->actors_.size()) && getSharedData()->actors_[actor_id]->isSearchDone());

    std::shared_ptr<BaseActor>& actor = getSharedData()->actors_[actor_id];
    const bool committed = actor->commitSearchAction();
    if (!committed) {
        actor->resetSearch();
        return;
    }
    bool is_endgame = (actor->isResign() || actor->isEnvTerminal());
    bool display_game = (actor_id == 0 && (config::actor_num_simulation >= 50 || (config::actor_num_simulation < 50 && is_endgame)));
    if (display_game) { std::cerr << actor->getEnvironment().toString() << actor->getSearchInfo() << std::endl; }
    if (is_endgame) {
        getSharedData()->outputGame(actor);
        actor->reset();
    } else {
        int game_length = actor->getEnvironment().getActionHistory().size();
        int sequence_length = config::zero_actor_intermediate_sequence_length;
        if (sequence_length > 0 && game_length >= sequence_length && (game_length - config::learner_n_step_return - config::learner_muzero_unrolling_step) % sequence_length == 0) { getSharedData()->outputGame(actor); }
        actor->resetSearch();
    }
}

void ActorGroup::run()
{
    initialize();
    while (true) {
        handleCommand();

        if (!running_) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        getSharedData()->actor_index_ = 0;
        for (auto& t : slave_threads_) { t->start(); }
        for (auto& t : slave_threads_) { t->finish(); }
        getSharedData()->do_cpu_job_ = !getSharedData()->do_cpu_job_;
    }
}

void ActorGroup::initialize()
{
    int num_threads = std::max({1, static_cast<int>(torch::cuda::device_count()), config::zero_num_threads});
    createSlaveThreads(num_threads);
    createNeuralNetworks();
    createActors();
    running_ = false;
    getSharedData()->do_cpu_job_ = true;

    // create one thread to handle I/O
    commands_.clear();
    thread_groups_.create_thread(boost::bind(&ActorGroup::handleIO, this));

    // initialize ignored command
    std::vector<std::string> ignored_commands = utils::stringToVector(config::zero_actor_ignored_command);
    for (const auto& command : ignored_commands) { ignored_commands_.insert(command); }
}

void ActorGroup::createNeuralNetworks()
{
    const int gpu_count = static_cast<int>(torch::cuda::device_count());
    if (gpu_count == 0) {
        // Avoid LibTorch OpenMP oversubscription on small conv batches; instead run one
        // single-threaded CPU network per worker thread in parallel.
        at::set_num_threads(1);
        int num_networks = std::min(std::max(1, config::zero_num_threads), config::zero_num_parallel_games);
        getSharedData()->networks_.resize(num_networks);
        getSharedData()->network_outputs_.resize(num_networks);
        for (int i = 0; i < num_networks; ++i) {
            getSharedData()->networks_[i] = createNetwork(config::nn_file_name, -1);
        }
        return;
    }
    int num_networks = std::min(gpu_count, config::zero_num_parallel_games);
    assert(num_networks > 0);
    getSharedData()->networks_.resize(num_networks);
    getSharedData()->network_outputs_.resize(num_networks);
    for (int gpu_id = 0; gpu_id < num_networks; ++gpu_id) {
        getSharedData()->networks_[gpu_id] = createNetwork(config::nn_file_name, gpu_id);
    }
}

void ActorGroup::createActors()
{
    assert(getSharedData()->networks_.size() > 0);
    std::shared_ptr<Network>& network = getSharedData()->networks_[0];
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
                              ? std::min<uint64_t>(network->getActionSize(), static_cast<uint64_t>(effective_max_k))
                              : static_cast<uint64_t>(network->getActionSize());
    uint64_t tree_node_size = static_cast<uint64_t>(effective_max_sim + 1) * max_branch;
#if GALCON
    if (config::env_galcon_simultaneous_moves) {
        tree_node_size = static_cast<uint64_t>(effective_max_sim + 2) * 2 * max_branch;
    }
#endif
    for (int i = 0; i < config::zero_num_parallel_games; ++i) {
        getSharedData()->actors_.emplace_back(createActor(tree_node_size, getSharedData()->networks_[i % getSharedData()->networks_.size()]));
    }
}

void ActorGroup::handleIO()
{
    std::string command;
    const int buffer_size = 10000000;
    command.reserve(buffer_size);
    while (getline(std::cin, command)) {
        std::lock_guard lock(getSharedData()->mutex_);
        commands_.push_back(command);
    }
}

void ActorGroup::handleCommand()
{
    if (!getSharedData()->do_cpu_job_) { return; }

    std::lock_guard lock(getSharedData()->mutex_);
    if (commands_.empty()) { return; }
    while (!commands_.empty()) {
        const std::string command = commands_.front();
        commands_.pop_front();

        // ignore specific command
        std::string command_prefix = ((command.find(" ") == std::string::npos) ? command : command.substr(0, command.find(" ")));
        if (ignored_commands_.count(command_prefix)) {
            std::cerr << "[ignored command] " << command << std::endl;
            continue;
        }

        // do command
        handleCommand(command_prefix, command);
    }
}

void ActorGroup::handleCommand(const std::string& command_prefix, const std::string& command)
{
    if (command_prefix == "reset_actors") {
        std::cerr << "[command] " << command << std::endl;
        for (auto& actor : getSharedData()->actors_) { actor->reset(); }
        getSharedData()->do_cpu_job_ = true;
    } else if (command_prefix == "load_model") {
        std::cerr << "[command] " << command << std::endl;
        std::vector<std::string> args = utils::stringToVector(command);
        assert(args.size() == 2);
        config::nn_file_name = args[1];
        for (auto& network : getSharedData()->networks_) { network->loadModel(config::nn_file_name, network->getGPUID()); }
    } else if (command_prefix == "update_config") {
        std::cerr << "[command] " << command << std::endl;
        assert(command.find(" ") != std::string::npos);
        config::ConfigureLoader cl;
        config::setConfiguration(cl);
        if (!cl.loadFromString(command.substr(command.find(" ") + 1))) {
            std::cerr << "Failed to load configuration string." << std::endl;
            exit(0);
        }
    } else if (command_prefix == "start") {
        std::cerr << "[command] " << command << std::endl;
        running_ = true;
    } else if (command_prefix == "stop") {
        std::cerr << "[command] " << command << std::endl;
        running_ = false;
    } else if (command_prefix == "quit") {
        std::cerr << "[command] " << command << std::endl;
#if GALCON
        if (env::galcon::GalconEnv::isSimStateCacheProfileEnabled()) {
            env::galcon::GalconEnv::dumpSimStateCacheProfile();
        }
#endif
        std::cout.flush();
        std::cerr.flush();
        _exit(0);
    }
}

bool RelabelSharedData::popTaskLocked(RelabelTask& out)
{
    if (pending_tasks_.empty()) { return false; }
    out = std::move(pending_tasks_.front());
    pending_tasks_.pop_front();
    return true;
}

bool RelabelSlaveThread::doCPUJob()
{
    auto sd = getRelabelSharedData();
    size_t actor_id = sd->getAvailableActorIndex();
    if (actor_id >= sd->actors_.size()) { return false; }

    RelabelSlot& slot = sd->slots_[actor_id];
    if (!slot.active) { return true; }

    std::shared_ptr<BaseActor>& actor = sd->actors_[actor_id];
    int network_id = static_cast<int>(actor_id % sd->networks_.size());
    int network_output_id = actor->getNNEvaluationBatchIndex();
    if (network_output_id >= 0) {
        assert(network_output_id < static_cast<int>(sd->network_outputs_[network_id].size()));
        actor->afterNNEvaluation(sd->network_outputs_[network_id][network_output_id]);
        if (actor->isSearchDone()) {
            const std::string act_str = actor->getSearchAction().toConsoleString();
            const std::string val_str = actor->getMCTSValue();
            const std::string pol_str = actor->getMCTSPolicy();
            {
                std::lock_guard lock(sd->out_mutex_);
                std::cout << "RELABEL " << slot.game_id << " " << slot.tick << " " << slot.player << " "
                          << act_str << " " << val_str << " " << pol_str << '\n';
            }
            RelabelTask next_task;
            bool has_next = false;
            {
                std::lock_guard lock(sd->mutex_);
                has_next = sd->popTaskLocked(next_task);
            }
            if (has_next) {
                slot.active = true;
                slot.game_id = next_task.game_id;
                slot.tick = next_task.tick;
                slot.player = next_task.player;
                actor->setEnvironment(next_task.env);
                actor->resetSearch();
            } else {
                slot.active = false;
                actor->resetSearch();
                return true;
            }
        }
    }
    if (slot.active) {
        actor->beforeNNEvaluation();
    }
    return true;
}

void RelabelGroup::enqueueSGFLine(int game_id, int stride, int min_tick, const std::string& sgf_line)
{
    EnvironmentLoader loader;
    if (!loader.loadFromString(sgf_line)) {
        std::cerr << "[relabel] Warning: failed to parse SGF for game_id=" << game_id << std::endl;
        return;
    }
    const auto& action_pairs = loader.getActionPairs();
    Environment env;
#if GALCON
    env.reset(loader.getMapSeed());
    const bool sim_moves = config::env_galcon_simultaneous_moves;
#else
    env.reset();
    const bool sim_moves = false;
#endif
    auto sd = getRelabelSharedData();
    const int eff_stride = std::max(1, stride);
    if (sim_moves) {
        const size_t n_ticks = action_pairs.size() / 2;
        for (size_t t = 0; t < n_ticks; ++t) {
            if (env.isTerminal()) { break; }
            if (static_cast<int>(t) >= min_tick && (static_cast<int>(t) % eff_stride == 0)) {
                for (int p = 1; p <= 2; ++p) {
                    Environment snap = env;
#if GALCON
                    snap.setTurn(p == 1 ? env::Player::kPlayer1 : env::Player::kPlayer2);
#endif
                    sd->pending_tasks_.push_back(RelabelTask{game_id, static_cast<int>(t), p, std::move(snap)});
                }
            }
#if GALCON
            if (!env.actFastReplay(action_pairs[2 * t].first)) { break; }
            if (!env.actFastReplay(action_pairs[2 * t + 1].first)) { break; }
#else
            if (!env.act(action_pairs[2 * t].first)) { break; }
            if (!env.act(action_pairs[2 * t + 1].first)) { break; }
#endif
        }
    } else {
        for (size_t i = 0; i < action_pairs.size(); ++i) {
            if (env.isTerminal()) { break; }
            if (static_cast<int>(i) >= min_tick && (static_cast<int>(i) % eff_stride == 0)) {
                const int p = (env.getTurn() == env::Player::kPlayer1) ? 1 : 2;
                sd->pending_tasks_.push_back(RelabelTask{game_id, static_cast<int>(i), p, env});
            }
#if GALCON
            if (!env.actFastReplay(action_pairs[i].first)) { break; }
#else
            if (!env.act(action_pairs[i].first)) { break; }
#endif
        }
    }
}

bool RelabelGroup::pumpStdin(size_t target_queue_size, bool& eof_reached, bool& sync_requested)
{
    auto sd = getRelabelSharedData();
    while (!eof_reached && !sync_requested && sd->pending_tasks_.size() < target_queue_size) {
        std::string line;
        if (!std::getline(std::cin, line)) {
            eof_reached = true;
            return false;
        }
        if (!line.empty() && line.back() == '\r') { line.pop_back(); }
        if (line.empty()) { continue; }
        if (line == "quit" || line == "flush") {
            eof_reached = true;
            return false;
        }
        if (line == "sync") {
            sync_requested = true;
            return true;
        }
        // Format: relabel_sgf <game_id> <stride> <min_tick> <sgf_string>
        if (line.rfind("relabel_sgf ", 0) == 0) {
            size_t p1 = line.find(' ', 12);
            if (p1 == std::string::npos) { continue; }
            size_t p2 = line.find(' ', p1 + 1);
            if (p2 == std::string::npos) { continue; }
            size_t p3 = line.find(' ', p2 + 1);
            if (p3 == std::string::npos) { continue; }
            try {
                const int game_id = std::stoi(line.substr(12, p1 - 12));
                const int stride = std::stoi(line.substr(p1 + 1, p2 - (p1 + 1)));
                const int min_tick = std::stoi(line.substr(p2 + 1, p3 - (p2 + 1)));
                const std::string sgf = line.substr(p3 + 1);
                enqueueSGFLine(game_id, stride, min_tick, sgf);
            } catch (const std::exception& e) {
                std::cerr << "[relabel] Warning: malformed relabel_sgf header (" << e.what() << ")" << std::endl;
            }
        }
    }
    return true;
}

void RelabelGroup::run()
{
    int num_threads = std::max({1, static_cast<int>(torch::cuda::device_count()), config::zero_num_threads});
    createSharedData();
    createSlaveThreads(num_threads);
    createNeuralNetworks();
    createActors();

    auto sd = getRelabelSharedData();
    sd->slots_.assign(sd->actors_.size(), RelabelSlot{});
    sd->do_cpu_job_ = true;

    const size_t target_queue = std::max<size_t>(256, sd->actors_.size() * 4);
    bool eof_reached = false;
    bool sync_requested = false;

    while (true) {
        if (sd->do_cpu_job_) {
            pumpStdin(target_queue, eof_reached, sync_requested);
            size_t active_cnt = 0;
            for (size_t i = 0; i < sd->actors_.size(); ++i) {
                if (!sd->slots_[i].active) {
                    RelabelTask task;
                    if (sd->popTaskLocked(task)) {
                        sd->slots_[i].active = true;
                        sd->slots_[i].game_id = task.game_id;
                        sd->slots_[i].tick = task.tick;
                        sd->slots_[i].player = task.player;
                        sd->actors_[i]->setEnvironment(task.env);
                        sd->actors_[i]->resetSearch();
                    }
                }
                if (sd->slots_[i].active) { ++active_cnt; }
            }
            if (active_cnt == 0) {
                if (sync_requested) {
                    std::cout << "RELABEL_SYNC\n" << std::flush;
                    sync_requested = false;
                    continue;
                }
                if (eof_reached) { break; }
                continue;
            }
        }
        sd->actor_index_ = 0;
        for (auto& t : slave_threads_) { t->start(); }
        for (auto& t : slave_threads_) { t->finish(); }
        sd->do_cpu_job_ = !sd->do_cpu_job_;
    }

    std::cout << "RELABEL_DONE\n" << std::flush;
#if GALCON
    if (env::galcon::GalconEnv::isSimStateCacheProfileEnabled()) {
        env::galcon::GalconEnv::dumpSimStateCacheProfile();
    }
#endif
    std::cerr.flush();
    _exit(0);
}

} // namespace minizero::actor
