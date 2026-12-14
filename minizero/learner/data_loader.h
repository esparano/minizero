#pragma once

#include "environment.h"
#include "paralleler.h"
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace minizero::learner {

class BaseBatchDataPtr {
public:
    BaseBatchDataPtr() {}
    virtual ~BaseBatchDataPtr() = default;
};

class BatchDataPtr : public BaseBatchDataPtr {
public:
    BatchDataPtr()
        : features_(nullptr),
          action_features_(nullptr),
          policy_(nullptr),
          value_(nullptr),
          reward_(nullptr),
          loss_scale_(nullptr),
          sampled_index_(nullptr),
          pct_pair_idx_(nullptr),
          pct_pair_weight_(nullptr),
          pct_target_(nullptr),
          pct_max_pairs_(0),
          aux_own_(nullptr),
          aux_prod_share_(nullptr),
          ms_cand_tgt_(nullptr),
          ms_cand_pct_(nullptr),
          ms_cand_pmask_(nullptr),
          ms_cand_fmask_(nullptr),
          ms_cand_weight_(nullptr),
          ms_legal_pmask_(nullptr),
          ms_legal_fmask_(nullptr),
          ms_fleet_tgt_(nullptr),
          ms_max_cands_(0) {}
    virtual ~BatchDataPtr() = default;

    float* features_;
    float* action_features_;
    float* policy_;
    float* value_;
    float* reward_;
    float* loss_scale_;
    int* sampled_index_;
    int* pct_pair_idx_;
    float* pct_pair_weight_;
    float* pct_target_;
    int pct_max_pairs_;
    int8_t* aux_own_;
    float* aux_prod_share_;
    int32_t* ms_cand_tgt_;
    int32_t* ms_cand_pct_;
    uint64_t* ms_cand_pmask_;
    uint64_t* ms_cand_fmask_;
    float* ms_cand_weight_;
    uint64_t* ms_legal_pmask_;
    uint64_t* ms_legal_fmask_;
    int32_t* ms_fleet_tgt_;
    int ms_max_cands_;
};

class ReplayBuffer {
public:
    ReplayBuffer();

    std::mutex mutex_;
    int num_data_;
    float game_priority_sum_;
    std::deque<float> game_priorities_;
    std::deque<std::deque<float>> position_priorities_;
    std::deque<EnvironmentLoader> env_loaders_;
    std::vector<double> game_priority_cdf_;
    std::vector<std::pair<int, int>> data_ranges_;
    std::vector<std::vector<double>> position_priority_cdfs_;

    void addData(const EnvironmentLoader& env_loader);
    void rebuildSamplingCache();
    std::pair<int, int> sampleEnvAndPos();
    int sampleIndex(const std::deque<float>& weight);
    int sampleCdf(const std::vector<double>& cdf);
    float getLossScale(const std::pair<int, int>& p);
};

class DataLoaderSharedData : public utils::BaseSharedData {
public:
    std::string getNextEnvString();
    int getNextBatchIndex(int count = 1);

    virtual void createDataPtr() { data_ptr_ = std::make_shared<BatchDataPtr>(); }
    inline std::shared_ptr<BatchDataPtr> getDataPtr() { return std::static_pointer_cast<BatchDataPtr>(data_ptr_); }

    bool is_loading_data_ = false;
    int batch_index_ = 0;
    ReplayBuffer replay_buffer_;
    std::mutex mutex_;
    std::deque<std::string> env_strings_;
    std::shared_ptr<BaseBatchDataPtr> data_ptr_;
};

class DataLoaderThread : public utils::BaseSlaveThread {
public:
    DataLoaderThread(int id, std::shared_ptr<utils::BaseSharedData> shared_data)
        : BaseSlaveThread(id, shared_data) {}

    void initialize() override;
    void runJob() override;
    bool isDone() override { return false; }

protected:
    virtual bool addEnvironmentLoader();
    virtual bool sampleData();

    virtual void setAlphaZeroTrainingData(int batch_index);
    virtual void setAlphaZeroTrainingDataPair(int batch_index_a, int batch_index_b);
    virtual void setMuZeroTrainingData(int batch_index);

    void writeAlphaZeroPolicy(int batch_index, const EnvironmentLoader& env_loader, int pos, utils::Rotation rotation);

    inline std::shared_ptr<DataLoaderSharedData> getSharedData() { return std::static_pointer_cast<DataLoaderSharedData>(shared_data_); }
};

class DataLoader : public utils::BaseParalleler {
public:
    DataLoader(const std::string& conf_file_name);
    ~DataLoader() { finishSampleData(); }

    void initialize() override;
    void summarize() override {}
    virtual void loadDataFromFile(const std::string& file_name);
    virtual void sampleData();
    virtual void startSampleData();
    virtual void finishSampleData();
    virtual void updatePriority(int* sampled_index, float* batch_values);

    void createSharedData() override { shared_data_ = std::make_shared<DataLoaderSharedData>(); }
    std::shared_ptr<utils::BaseSlaveThread> newSlaveThread(int id) override { return std::make_shared<DataLoaderThread>(id, shared_data_); }
    inline std::shared_ptr<DataLoaderSharedData> getSharedData() { return std::static_pointer_cast<DataLoaderSharedData>(shared_data_); }

private:
    bool is_sampling_ = false;
};

} // namespace minizero::learner
