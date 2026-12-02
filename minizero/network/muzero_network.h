#pragma once

#include "configuration.h"
#include "network.h"
#include "utils.h"
#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace minizero::network {

class MuZeroNetworkOutput : public NetworkOutput {
public:
    float value_;
    float reward_;
    std::vector<float> policy_;
    std::vector<float> policy_logits_;
    std::vector<float> hidden_state_;

    MuZeroNetworkOutput(int policy_size, int hidden_state_size)
    {
        value_ = 0.0f;
        reward_ = 0.0f;
        policy_.resize(policy_size, 0.0f);
        policy_logits_.resize(policy_size, 0.0f);
        hidden_state_.resize(hidden_state_size, 0.0f);
    }

    MuZeroNetworkOutput(float value,
                        float reward,
                        const float* policy_ptr,
                        const float* policy_logits_ptr,
                        int policy_size,
                        const float* hidden_state_ptr,
                        int hidden_state_size)
        : value_(value),
          reward_(reward),
          policy_(policy_ptr, policy_ptr + policy_size),
          policy_logits_(policy_logits_ptr, policy_logits_ptr + policy_size),
          hidden_state_(hidden_state_ptr, hidden_state_ptr + hidden_state_size)
    {
    }
};

class MuZeroNetwork : public Network {
public:
    MuZeroNetwork()
    {
        num_action_feature_channels_ = -1;
        initial_feature_size_ = recurrent_feature_size_ = recurrent_action_size_ = 0;
        input_capacity_ = 0;
        initial_input_batch_size_ = recurrent_input_batch_size_ = 0;
    }

    void loadModel(const std::string& nn_file_name, const int gpu_id) override
    {
        Network::loadModel(nn_file_name, gpu_id);

        std::vector<torch::jit::IValue> dummy;
        num_action_feature_channels_ = network_.get_method("get_num_action_feature_channels")(dummy).toInt();
        initial_feature_size_ = getNumInputChannels() * getInputChannelHeight() * getInputChannelWidth();
        recurrent_feature_size_ = getNumHiddenChannels() * getHiddenChannelHeight() * getHiddenChannelWidth();
        recurrent_action_size_ = getNumActionFeatureChannels() * getHiddenChannelHeight() * getHiddenChannelWidth();
        input_capacity_ = std::max(64, std::min(kReserved_batch_size, config::zero_num_parallel_games + 16));
        initial_input_buffer_.resize(static_cast<size_t>(input_capacity_) * static_cast<size_t>(initial_feature_size_));
        recurrent_feature_buffer_.resize(static_cast<size_t>(input_capacity_) * static_cast<size_t>(recurrent_feature_size_));
        recurrent_action_buffer_.resize(static_cast<size_t>(input_capacity_) * static_cast<size_t>(recurrent_action_size_));
        initial_overflow_inputs_.clear();
        recurrent_overflow_features_.clear();
        recurrent_overflow_actions_.clear();
        initial_input_batch_size_ = 0;
        recurrent_input_batch_size_ = 0;
    }

    std::string toString() const override
    {
        std::ostringstream oss;
        oss << Network::toString();
        oss << "Number of action feature channels: " << num_action_feature_channels_ << std::endl;
        return oss.str();
    }

    virtual int pushBackInitialData(std::vector<float> features)
    {
        assert(static_cast<int>(features.size()) == initial_feature_size_);

        int index;
        {
            std::lock_guard<std::mutex> lock(initial_mutex_);
            index = initial_input_batch_size_++;
            if (index >= input_capacity_) {
                initial_overflow_inputs_.resize(index - input_capacity_ + 1);
            }
        }
        if (index < input_capacity_) {
            std::memcpy(initial_input_buffer_.data() + static_cast<size_t>(index) * static_cast<size_t>(initial_feature_size_),
                        features.data(),
                        static_cast<size_t>(initial_feature_size_) * sizeof(float));
        } else {
            std::lock_guard<std::mutex> lock(initial_mutex_);
            initial_overflow_inputs_[index - input_capacity_] =
                torch::from_blob(features.data(), {1, getNumInputChannels(), getInputChannelHeight(), getInputChannelWidth()}).clone();
        }
        return index;
    }

    virtual int pushBackRecurrentData(std::vector<float> features, std::vector<float> actions)
    {
        assert(static_cast<int>(features.size()) == recurrent_feature_size_);
        assert(static_cast<int>(actions.size()) == recurrent_action_size_);

        int index;
        {
            std::lock_guard<std::mutex> lock(recurrent_mutex_);
            index = recurrent_input_batch_size_++;
            if (index >= input_capacity_) {
                recurrent_overflow_features_.resize(index - input_capacity_ + 1);
                recurrent_overflow_actions_.resize(index - input_capacity_ + 1);
            }
        }
        if (index < input_capacity_) {
            std::memcpy(recurrent_feature_buffer_.data() + static_cast<size_t>(index) * static_cast<size_t>(recurrent_feature_size_),
                        features.data(),
                        static_cast<size_t>(recurrent_feature_size_) * sizeof(float));
            std::memcpy(recurrent_action_buffer_.data() + static_cast<size_t>(index) * static_cast<size_t>(recurrent_action_size_),
                        actions.data(),
                        static_cast<size_t>(recurrent_action_size_) * sizeof(float));
        } else {
            std::lock_guard<std::mutex> lock(recurrent_mutex_);
            recurrent_overflow_features_[index - input_capacity_] =
                torch::from_blob(features.data(), {1, getNumHiddenChannels(), getHiddenChannelHeight(), getHiddenChannelWidth()}).clone();
            recurrent_overflow_actions_[index - input_capacity_] =
                torch::from_blob(actions.data(), {1, getNumActionFeatureChannels(), getHiddenChannelHeight(), getHiddenChannelWidth()}).clone();
        }
        return index;
    }

    virtual std::vector<std::shared_ptr<NetworkOutput>> initialInference()
    {
        assert(initial_input_batch_size_ > 0);
        c10::InferenceMode guard;
        torch::Tensor batch_input;
        if (initial_overflow_inputs_.empty()) {
            batch_input = torch::from_blob(
                              initial_input_buffer_.data(),
                              {initial_input_batch_size_, getNumInputChannels(), getInputChannelHeight(), getInputChannelWidth()},
                              torch::kFloat32)
                              .to(getDevice());
        } else {
            torch::Tensor base = torch::from_blob(
                initial_input_buffer_.data(),
                {input_capacity_, getNumInputChannels(), getInputChannelHeight(), getInputChannelWidth()},
                torch::kFloat32);
            std::vector<torch::Tensor> parts;
            parts.reserve(1 + initial_overflow_inputs_.size());
            parts.push_back(base);
            parts.insert(parts.end(), initial_overflow_inputs_.begin(), initial_overflow_inputs_.end());
            batch_input = torch::cat(parts).to(getDevice());
        }
        auto outputs = forward("initial_inference", {batch_input}, initial_input_batch_size_);
        initial_overflow_inputs_.clear();
        initial_input_batch_size_ = 0;
        return outputs;
    }

    virtual std::vector<std::shared_ptr<NetworkOutput>> recurrentInference()
    {
        assert(recurrent_input_batch_size_ > 0);
        c10::InferenceMode guard;
        torch::Tensor feat_input, act_input;
        if (recurrent_overflow_features_.empty()) {
            feat_input = torch::from_blob(
                             recurrent_feature_buffer_.data(),
                             {recurrent_input_batch_size_, getNumHiddenChannels(), getHiddenChannelHeight(), getHiddenChannelWidth()},
                             torch::kFloat32)
                             .to(getDevice());
            act_input = torch::from_blob(
                            recurrent_action_buffer_.data(),
                            {recurrent_input_batch_size_, getNumActionFeatureChannels(), getHiddenChannelHeight(), getHiddenChannelWidth()},
                            torch::kFloat32)
                            .to(getDevice());
        } else {
            torch::Tensor base_f = torch::from_blob(
                recurrent_feature_buffer_.data(),
                {input_capacity_, getNumHiddenChannels(), getHiddenChannelHeight(), getHiddenChannelWidth()},
                torch::kFloat32);
            std::vector<torch::Tensor> f_parts;
            f_parts.reserve(1 + recurrent_overflow_features_.size());
            f_parts.push_back(base_f);
            f_parts.insert(f_parts.end(), recurrent_overflow_features_.begin(), recurrent_overflow_features_.end());
            feat_input = torch::cat(f_parts).to(getDevice());

            torch::Tensor base_a = torch::from_blob(
                recurrent_action_buffer_.data(),
                {input_capacity_, getNumActionFeatureChannels(), getHiddenChannelHeight(), getHiddenChannelWidth()},
                torch::kFloat32);
            std::vector<torch::Tensor> a_parts;
            a_parts.reserve(1 + recurrent_overflow_actions_.size());
            a_parts.push_back(base_a);
            a_parts.insert(a_parts.end(), recurrent_overflow_actions_.begin(), recurrent_overflow_actions_.end());
            act_input = torch::cat(a_parts).to(getDevice());
        }
        auto outputs = forward("recurrent_inference", {feat_input, act_input}, recurrent_input_batch_size_);
        recurrent_overflow_features_.clear();
        recurrent_overflow_actions_.clear();
        recurrent_input_batch_size_ = 0;
        return outputs;
    }

    inline int getNumActionFeatureChannels() const { return num_action_feature_channels_; }
    inline int getInitialInputBatchSize() const { return initial_input_batch_size_; }
    inline int getRecurrentInputBatchSize() const { return recurrent_input_batch_size_; }

protected:
    virtual std::vector<std::shared_ptr<NetworkOutput>> forward(const std::string& method, const std::vector<torch::jit::IValue>& inputs, int batch_size)
    {
        assert(network_.find_method(method));
        c10::InferenceMode guard;

        auto forward_result = network_.get_method(method)(inputs).toGenericDict();
        auto policy_output = forward_result.at("policy").toTensor().to(at::kCPU).contiguous();
        auto policy_logits_output = forward_result.at("policy_logit").toTensor().to(at::kCPU).contiguous();
        auto value_output = forward_result.at("value").toTensor().to(at::kCPU).contiguous();
        const bool has_reward = forward_result.contains("reward");
        auto reward_output = (has_reward ? forward_result.at("reward").toTensor().to(at::kCPU).contiguous() : torch::zeros(0));
        auto hidden_state_output = forward_result.at("hidden_state").toTensor().to(at::kCPU).contiguous();
        assert(policy_output.numel() == batch_size * getActionSize());
        assert(policy_logits_output.numel() == batch_size * getActionSize());
        assert((getNetworkTypeName() != "muzero_atari" && value_output.numel() == batch_size) || (getNetworkTypeName() == "muzero_atari" && value_output.numel() == batch_size * getDiscreteValueSize()));
        assert(!has_reward || (has_reward && reward_output.numel() == batch_size * getDiscreteValueSize()));
        assert(hidden_state_output.numel() == batch_size * getNumHiddenChannels() * getHiddenChannelHeight() * getHiddenChannelWidth());

        const int policy_size = getActionSize();
        const int hidden_state_size = getNumHiddenChannels() * getHiddenChannelHeight() * getHiddenChannelWidth();
        const int discrete_value_size = getDiscreteValueSize();
        const bool is_atari = (getNetworkTypeName() == "muzero_atari");
        const float* policy_ptr = policy_output.data_ptr<float>();
        const float* logits_ptr = policy_logits_output.data_ptr<float>();
        const float* value_ptr = value_output.data_ptr<float>();
        const float* reward_ptr = has_reward ? reward_output.data_ptr<float>() : nullptr;
        const float* hidden_ptr = hidden_state_output.data_ptr<float>();
        std::vector<std::shared_ptr<NetworkOutput>> network_outputs;
        network_outputs.reserve(batch_size);
        for (int i = 0; i < batch_size; ++i) {
            float val = 0.0f;
            float rew = 0.0f;
            if (is_atari) {
                int start_value = -discrete_value_size / 2;
                val = std::accumulate(value_ptr + i * discrete_value_size,
                                      value_ptr + (i + 1) * discrete_value_size,
                                      0.0f,
                                      [&start_value](const float& sum, const float& value) { return sum + value * start_value++; });
                val = utils::invertValue(val);
                if (has_reward) {
                    start_value = -discrete_value_size / 2;
                    rew = std::accumulate(reward_ptr + i * discrete_value_size,
                                          reward_ptr + (i + 1) * discrete_value_size,
                                          0.0f,
                                          [&start_value](const float& sum, const float& value) { return sum + value * start_value++; });
                    rew = utils::invertValue(rew);
                }
            } else {
                val = value_ptr[i];
            }
            network_outputs.emplace_back(std::make_shared<MuZeroNetworkOutput>(
                val,
                rew,
                policy_ptr + static_cast<size_t>(i) * static_cast<size_t>(policy_size),
                logits_ptr + static_cast<size_t>(i) * static_cast<size_t>(policy_size),
                policy_size,
                hidden_ptr + static_cast<size_t>(i) * static_cast<size_t>(hidden_state_size),
                hidden_state_size));
        }

        return network_outputs;
    }

    int num_action_feature_channels_;
    int initial_feature_size_;
    int recurrent_feature_size_;
    int recurrent_action_size_;
    int input_capacity_;
    int initial_input_batch_size_;
    int recurrent_input_batch_size_;
    std::mutex initial_mutex_;
    std::mutex recurrent_mutex_;
    std::vector<float> initial_input_buffer_;
    std::vector<float> recurrent_feature_buffer_;
    std::vector<float> recurrent_action_buffer_;
    std::vector<torch::Tensor> initial_overflow_inputs_;
    std::vector<torch::Tensor> recurrent_overflow_features_;
    std::vector<torch::Tensor> recurrent_overflow_actions_;

    const int kReserved_batch_size = 4096;
};

} // namespace minizero::network
