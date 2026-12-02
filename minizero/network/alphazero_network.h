#pragma once

#include "configuration.h"
#include "network.h"
#include "utils.h"
#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace minizero::network {

class AlphaZeroNetworkOutput : public NetworkOutput {
public:
    float value_;
    std::vector<float> policy_;
    std::vector<float> policy_logits_;

    AlphaZeroNetworkOutput(int policy_size)
    {
        value_ = 0.0f;
        policy_.resize(policy_size, 0.0f);
        policy_logits_.resize(policy_size, 0.0f);
    }

    AlphaZeroNetworkOutput(float value, const float* policy_ptr, const float* policy_logits_ptr, int policy_size)
        : value_(value),
          policy_(policy_ptr, policy_ptr + policy_size),
          policy_logits_(policy_logits_ptr, policy_logits_ptr + policy_size)
    {
    }
};

class AlphaZeroNetwork : public Network {
public:
    AlphaZeroNetwork()
    {
        feature_size_ = 0;
        input_capacity_ = 0;
        clear();
    }

    void loadModel(const std::string& nn_file_name, const int gpu_id) override
    {
        assert(batch_size_ == 0); // should avoid loading model when batch size is not 0
        Network::loadModel(nn_file_name, gpu_id);
        feature_size_ = getNumInputChannels() * getInputChannelHeight() * getInputChannelWidth();
        input_capacity_ = std::max(64, std::min(kReserved_batch_size, config::zero_num_parallel_games + 16));
        input_buffer_.resize(static_cast<size_t>(input_capacity_) * static_cast<size_t>(feature_size_));
        clear();
    }

    std::string toString() const override
    {
        std::ostringstream oss;
        oss << Network::toString();
        return oss.str();
    }

    virtual int pushBack(std::vector<float> features)
    {
        assert(static_cast<int>(features.size()) == feature_size_);
        assert(batch_size_ < kReserved_batch_size);

        int index;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            index = batch_size_++;
            if (index >= input_capacity_) {
                overflow_inputs_.resize(index - input_capacity_ + 1);
            }
        }
        if (index < input_capacity_) {
            std::memcpy(input_buffer_.data() + static_cast<size_t>(index) * static_cast<size_t>(feature_size_),
                        features.data(),
                        static_cast<size_t>(feature_size_) * sizeof(float));
        } else {
            std::lock_guard<std::mutex> lock(mutex_);
            overflow_inputs_[index - input_capacity_] =
                torch::from_blob(features.data(), {1, getNumInputChannels(), getInputChannelHeight(), getInputChannelWidth()}).clone();
        }
        return index;
    }

    virtual std::vector<std::shared_ptr<NetworkOutput>> forward()
    {
        assert(batch_size_ > 0);
        c10::InferenceMode guard;
        torch::Tensor batch_input;
        if (overflow_inputs_.empty()) {
            batch_input = torch::from_blob(
                              input_buffer_.data(),
                              {batch_size_, getNumInputChannels(), getInputChannelHeight(), getInputChannelWidth()},
                              torch::kFloat32)
                              .to(getDevice());
        } else {
            torch::Tensor base = torch::from_blob(
                input_buffer_.data(),
                {input_capacity_, getNumInputChannels(), getInputChannelHeight(), getInputChannelWidth()},
                torch::kFloat32);
            std::vector<torch::Tensor> parts;
            parts.reserve(1 + overflow_inputs_.size());
            parts.push_back(base);
            parts.insert(parts.end(), overflow_inputs_.begin(), overflow_inputs_.end());
            batch_input = torch::cat(parts).to(getDevice());
        }
        auto forward_result = network_.forward(std::vector<torch::jit::IValue>{batch_input}).toGenericDict();

        auto policy_output = forward_result.at("policy").toTensor().to(at::kCPU).contiguous();
        auto policy_logits_output = forward_result.at("policy_logit").toTensor().to(at::kCPU).contiguous();
        auto value_output = forward_result.at("value").toTensor().to(at::kCPU).contiguous();
        assert(policy_output.numel() == batch_size_ * getActionSize());
        assert(policy_logits_output.numel() == batch_size_ * getActionSize());
        assert(value_output.numel() == batch_size_ * getDiscreteValueSize());

        const int policy_size = getActionSize();
        const int discrete_value_size = getDiscreteValueSize();
        const float* policy_ptr = policy_output.data_ptr<float>();
        const float* logits_ptr = policy_logits_output.data_ptr<float>();
        const float* value_ptr = value_output.data_ptr<float>();
        std::vector<std::shared_ptr<NetworkOutput>> network_outputs;
        network_outputs.reserve(batch_size_);
        for (int i = 0; i < batch_size_; ++i) {
            float val = 0.0f;
            if (discrete_value_size == 1) {
                val = value_ptr[i];
            } else {
                int start_value = -discrete_value_size / 2;
                val = std::accumulate(value_ptr + i * discrete_value_size,
                                      value_ptr + (i + 1) * discrete_value_size,
                                      0.0f,
                                      [&start_value](const float& sum, const float& value) { return sum + value * start_value++; });
                val = utils::invertValue(val);
            }
            network_outputs.emplace_back(std::make_shared<AlphaZeroNetworkOutput>(
                val,
                policy_ptr + static_cast<size_t>(i) * static_cast<size_t>(policy_size),
                logits_ptr + static_cast<size_t>(i) * static_cast<size_t>(policy_size),
                policy_size));
        }

        clear();
        return network_outputs;
    }

    inline int getBatchSize() const { return batch_size_; }

protected:
    virtual void clear()
    {
        batch_size_ = 0;
        overflow_inputs_.clear();
    }

    int batch_size_;
    int feature_size_;
    int input_capacity_;
    std::mutex mutex_;
    std::vector<float> input_buffer_;
    std::vector<torch::Tensor> overflow_inputs_;

    const int kReserved_batch_size = 4096;
};

} // namespace minizero::network
