#pragma once

#include "configuration.h"
#include "gpu_lock.h"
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

struct MuZeroBatchBuffers {
    torch::Tensor policy;
    torch::Tensor policy_logits;
    torch::Tensor hidden_state;
};

class MuZeroNetworkOutput : public NetworkOutput {
public:
    float value_;
    float reward_;
    FloatView policy_;
    FloatView policy_logits_;
    FloatView hidden_state_;
    std::shared_ptr<MuZeroBatchBuffers> batch_buffers_;

    MuZeroNetworkOutput(int policy_size, int hidden_state_size)
    {
        value_ = 0.0f;
        reward_ = 0.0f;
        owned_policy_.resize(policy_size, 0.0f);
        owned_policy_logits_.resize(policy_size, 0.0f);
        owned_hidden_state_.resize(hidden_state_size, 0.0f);
        policy_ = FloatView(owned_policy_);
        policy_logits_ = FloatView(owned_policy_logits_);
        hidden_state_ = FloatView(owned_hidden_state_);
    }

    MuZeroNetworkOutput(float value,
                        float reward,
                        FloatView policy,
                        FloatView policy_logits,
                        FloatView hidden_state,
                        std::shared_ptr<MuZeroBatchBuffers> batch_buffers)
        : value_(value),
          reward_(reward),
          policy_(policy),
          policy_logits_(policy_logits),
          hidden_state_(hidden_state),
          batch_buffers_(std::move(batch_buffers))
    {
    }

private:
    std::vector<float> owned_policy_;
    std::vector<float> owned_policy_logits_;
    std::vector<float> owned_hidden_state_;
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

    virtual std::vector<std::shared_ptr<NetworkOutput>> initialInference(bool need_policy = true, bool need_logits = true)
    {
        assert(initial_input_batch_size_ > 0);
        c10::InferenceMode guard;
        ScopedGpuProcessLock gpu_lock(getDevice());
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
        auto outputs = forward("initial_inference", {batch_input}, initial_input_batch_size_, need_policy, need_logits);
        initial_overflow_inputs_.clear();
        initial_input_batch_size_ = 0;
        return outputs;
    }

    virtual std::vector<std::shared_ptr<NetworkOutput>> recurrentInference(bool need_policy = true, bool need_logits = true)
    {
        assert(recurrent_input_batch_size_ > 0);
        c10::InferenceMode guard;
        ScopedGpuProcessLock gpu_lock(getDevice());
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
        auto outputs = forward("recurrent_inference", {feat_input, act_input}, recurrent_input_batch_size_, need_policy, need_logits);
        recurrent_overflow_features_.clear();
        recurrent_overflow_actions_.clear();
        recurrent_input_batch_size_ = 0;
        return outputs;
    }

    inline int getNumActionFeatureChannels() const { return num_action_feature_channels_; }
    inline int getInitialInputBatchSize() const { return initial_input_batch_size_; }
    inline int getRecurrentInputBatchSize() const { return recurrent_input_batch_size_; }

protected:
    virtual std::vector<std::shared_ptr<NetworkOutput>> forward(const std::string& method,
                                                                const std::vector<torch::jit::IValue>& inputs,
                                                                int batch_size,
                                                                bool need_policy = true,
                                                                bool need_logits = true)
    {
        assert(network_.find_method(method));
        c10::InferenceMode guard;
        ScopedGpuProcessLock gpu_lock(getDevice());

        auto forward_result = network_.get_method(method)(inputs).toGenericDict();
        auto buffers = std::make_shared<MuZeroBatchBuffers>();
        if (need_policy) {
            buffers->policy = forward_result.at("policy").toTensor().to(at::kCPU).contiguous();
            assert(buffers->policy.numel() == batch_size * getActionSize());
        }
        if (need_logits) {
            buffers->policy_logits = forward_result.at("policy_logit").toTensor().to(at::kCPU).contiguous();
            assert(buffers->policy_logits.numel() == batch_size * getActionSize());
        }
        auto value_output = forward_result.at("value").toTensor().to(at::kCPU).contiguous();
        const bool has_reward = forward_result.contains("reward");
        auto reward_output = (has_reward ? forward_result.at("reward").toTensor().to(at::kCPU).contiguous() : torch::zeros(0));
        buffers->hidden_state = forward_result.at("hidden_state").toTensor().to(at::kCPU).contiguous();
        assert((getNetworkTypeName() != "muzero_atari" && value_output.numel() == batch_size) || (getNetworkTypeName() == "muzero_atari" && value_output.numel() == batch_size * getDiscreteValueSize()));
        assert(!has_reward || (has_reward && reward_output.numel() == batch_size * getDiscreteValueSize()));
        assert(buffers->hidden_state.numel() == batch_size * getNumHiddenChannels() * getHiddenChannelHeight() * getHiddenChannelWidth());

        const int policy_size = getActionSize();
        const int hidden_state_size = getNumHiddenChannels() * getHiddenChannelHeight() * getHiddenChannelWidth();
        const int discrete_value_size = getDiscreteValueSize();
        const bool is_atari = (getNetworkTypeName() == "muzero_atari");
        const float* policy_ptr = need_policy ? buffers->policy.data_ptr<float>() : nullptr;
        const float* logits_ptr = need_logits ? buffers->policy_logits.data_ptr<float>() : nullptr;
        const float* value_ptr = value_output.data_ptr<float>();
        const float* reward_ptr = has_reward ? reward_output.data_ptr<float>() : nullptr;
        const float* hidden_ptr = buffers->hidden_state.data_ptr<float>();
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
            FloatView policy_view = need_policy
                                        ? FloatView(policy_ptr + static_cast<size_t>(i) * static_cast<size_t>(policy_size), static_cast<size_t>(policy_size))
                                        : FloatView();
            FloatView logits_view = need_logits
                                        ? FloatView(logits_ptr + static_cast<size_t>(i) * static_cast<size_t>(policy_size), static_cast<size_t>(policy_size))
                                        : FloatView();
            FloatView hidden_view(hidden_ptr + static_cast<size_t>(i) * static_cast<size_t>(hidden_state_size), static_cast<size_t>(hidden_state_size));
            network_outputs.emplace_back(std::make_shared<MuZeroNetworkOutput>(val, rew, policy_view, logits_view, hidden_view, buffers));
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
