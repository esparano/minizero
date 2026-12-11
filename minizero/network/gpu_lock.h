#pragma once

#include <torch/torch.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/file.h>
#include <sys/utsname.h>
#include <unistd.h>
#endif

namespace minizero::network {

// Cross-process + cross-thread GPU execution lock (flock on /dev/shm/minizero_gpu<id>.lock).
//
// On WSL2/Windows WDDM, simultaneous CUDA kernel execution across multiple WSL2 processes
// triggers 0x117/0x141/0x193 GPU TDR crashes. Holding this lock strictly around active
// CUDA transfers/forward passes (and calling torch::cuda::synchronize() before releasing)
// guarantees at most one WSL2 process executes CUDA kernels at a time while letting CPU
// MCTS/Galcon physics overlap across multiple local GPU SP workers, OP learners, and evals.
//
// Controlled by env vars:
//   MINIZERO_GPU_LOCK=1|0   (default: auto-enabled on WSL2, no-op on native Linux/Colab)
//   MINIZERO_GPU_LOCK_PATH  (optional override path, primarily for testing)
class ScopedGpuProcessLock {
public:
    explicit ScopedGpuProcessLock(const torch::Device& device, bool sync_cuda_on_release = true)
        : entry_(nullptr), device_(device), sync_cuda_(sync_cuda_on_release), acquired_(false)
    {
#if defined(__linux__)
        if (!device_.is_cuda() || !isEnabled()) {
            return;
        }
        const std::string path = resolveLockPath(device_);
        entry_ = getOrCreateEntry(path);
        if (!entry_) {
            return;
        }
        entry_->mtx.lock();
        if (entry_->depth == 0) {
            if (entry_->fd >= 0) {
                while (::flock(entry_->fd, LOCK_EX) != 0) {
                    if (errno != EINTR) {
                        break;
                    }
                }
            }
        }
        ++entry_->depth;
        acquired_ = true;
#endif
    }

    ScopedGpuProcessLock(const ScopedGpuProcessLock&) = delete;
    ScopedGpuProcessLock& operator=(const ScopedGpuProcessLock&) = delete;

    ~ScopedGpuProcessLock()
    {
        release();
    }

    bool release()
    {
#if defined(__linux__)
        if (!acquired_ || !entry_) {
            return false;
        }
        acquired_ = false;
        const bool is_outermost = (entry_->depth == 1);
        bool synced = false;
        if (is_outermost && sync_cuda_ && device_.is_cuda()) {
            try {
                torch::cuda::synchronize(device_.index());
                synced = true;
            } catch (...) {
            }
        }
        --entry_->depth;
        if (is_outermost && entry_->fd >= 0) {
            while (::flock(entry_->fd, LOCK_UN) != 0) {
                if (errno != EINTR) {
                    break;
                }
            }
        }
        entry_->mtx.unlock();
        entry_ = nullptr;
        return synced;
#else
        return false;
#endif
    }

    static bool isEnabled()
    {
#if defined(__linux__)
        static const bool enabled = []() -> bool {
            if (const char* v = std::getenv("MINIZERO_GPU_LOCK")) {
                std::string s(v);
                std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (s == "0" || s == "false" || s == "off" || s == "no") {
                    return false;
                }
                if (s == "1" || s == "true" || s == "on" || s == "yes") {
                    return true;
                }
            }
            if (::access("/mnt/c/Windows/System32/nvidia-smi.exe", F_OK) == 0) {
                return true;
            }
            struct utsname u {};
            if (::uname(&u) == 0) {
                std::string rel(u.release);
                std::transform(rel.begin(), rel.end(), rel.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (rel.find("microsoft") != std::string::npos || rel.find("wsl") != std::string::npos) {
                    return true;
                }
            }
            return false;
        }();
        return enabled;
#else
        return false;
#endif
    }

    static std::string resolveLockPath(const torch::Device& device)
    {
        if (const char* custom = std::getenv("MINIZERO_GPU_LOCK_PATH")) {
            if (custom[0] != '\0') {
                return std::string(custom);
            }
        }
        int logical_idx = device.has_index() ? static_cast<int>(device.index()) : 0;
        if (logical_idx < 0) {
            logical_idx = 0;
        }
        std::string gpu_tag = std::to_string(logical_idx);
        if (const char* cvd = std::getenv("CUDA_VISIBLE_DEVICES")) {
            // Map logical index through comma-separated CUDA_VISIBLE_DEVICES if present
            std::string s(cvd);
            int idx = 0;
            size_t start = 0;
            while (start <= s.size()) {
                size_t comma = s.find(',', start);
                std::string tok = (comma == std::string::npos) ? s.substr(start) : s.substr(start, comma - start);
                // trim whitespace
                size_t l = tok.find_first_not_of(" \t");
                size_t r = tok.find_last_not_of(" \t");
                if (l != std::string::npos && r != std::string::npos) {
                    tok = tok.substr(l, r - l + 1);
                } else {
                    tok.clear();
                }
                if (idx == logical_idx && !tok.empty()) {
                    // Sanitize for filename safety
                    std::string safe;
                    for (char c : tok) {
                        if (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_') {
                            safe.push_back(c);
                        }
                    }
                    if (!safe.empty()) {
                        gpu_tag = safe;
                    }
                    break;
                }
                if (comma == std::string::npos) {
                    break;
                }
                start = comma + 1;
                ++idx;
            }
        }
#if defined(__linux__)
        if (::access("/dev/shm", W_OK) == 0) {
            return "/dev/shm/minizero_gpu" + gpu_tag + ".lock";
        }
#endif
        return "/tmp/minizero_gpu" + gpu_tag + ".lock";
    }

private:
#if defined(__linux__)
    struct LockEntry {
        std::recursive_mutex mtx;
        int fd = -1;
        int depth = 0;
    };

    static LockEntry* getOrCreateEntry(const std::string& path)
    {
        static std::mutex reg_mtx;
        static std::map<std::string, std::unique_ptr<LockEntry>> registry;
        std::lock_guard<std::mutex> g(reg_mtx);
        auto it = registry.find(path);
        if (it != registry.end()) {
            return it->second.get();
        }
        auto entry = std::make_unique<LockEntry>();
        entry->fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
        LockEntry* raw = entry.get();
        registry.emplace(path, std::move(entry));
        return raw;
    }

    LockEntry* entry_;
#else
    void* entry_;
#endif
    torch::Device device_;
    bool sync_cuda_;
    bool acquired_;
};

} // namespace minizero::network
