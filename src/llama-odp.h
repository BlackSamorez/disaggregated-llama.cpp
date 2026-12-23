#pragma once

#include "llama-ext.h"
#include "llama-mmap.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

struct llama_model_loader;

// Owned by the companion. The decoder outlives all shared tensors.
struct llama_odp_source {
    struct weight {
        int    layer;
        size_t shard;
        size_t offset;
    };

    const llama_model &                             decoder;
    const llama_prefiller_storage                   storage;
    const bool                                      carve;
    llama_files                                     files;
    std::mutex                                      file_mutex;
    std::unordered_map<const ggml_tensor *, weight> weights;
    std::atomic<bool>                               in_use{ false };

    llama_odp_source(const llama_model & decoder, const llama_model & companion, const llama_model_params & params);
    void add(const ggml_tensor * t, int layer, const llama_model_loader & ml);
};

struct llama_odp_stream {
    llama_odp_stream(const llama_model & model, const std::vector<ggml_backend_t> & backends, bool offload);
    ~llama_odp_stream();

    void plan(ggml_backend_sched_t sched, bool prefill);
    void finish();
    void account(llama_memory_breakdown & result) const;

  private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
