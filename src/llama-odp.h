#pragma once

#include "llama-ext.h"

#include <atomic>
#include <initializer_list>
#include <memory>
#include <unordered_map>
#include <vector>

struct llama_model_loader;

// Owned by the companion. The decoder outlives all shared tensors.
struct llama_odp_source {
    const llama_model &                          decoder;
    const bool                                   carve;
    std::unordered_map<const ggml_tensor *, int> weights;  // physical layer by tensor
    std::atomic<bool>                            in_use{ false };

    llama_odp_source(const llama_model & decoder, const llama_model & companion, const llama_model_params & params);
    ggml_tensor * share_tensor(llama_model &                          prefiller,
                               llama_model_loader &                   ml,
                               const LLM_TN_IMPL &                    tn,
                               const std::initializer_list<int64_t> & ne,
                               int                                    flags) const;
};

struct llama_odp_stream {
    llama_odp_stream(const llama_model & model, const std::vector<ggml_backend_t> & backends, bool offload);
    ~llama_odp_stream();

    void plan(ggml_backend_sched_t sched, bool prefill);
    bool borrows_output() const;
    void finish();
    void account(llama_memory_breakdown & result) const;

  private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
