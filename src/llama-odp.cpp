#include "llama-odp.h"

#include "llama-impl.h"
#include "llama-model-loader.h"
#include "llama-model.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>
#include <unordered_set>

llama_odp_source::llama_odp_source(const llama_model &        decoder,
                                   const llama_model &        companion,
                                   const llama_model_params & params) :
    decoder(decoder),
    carve(params.prefiller_carve_out) {
    const auto & a = decoder.hparams;
    const auto & b = companion.hparams;
    if (!decoder.hdmd.weight_blocks.empty() || !decoder.hdmd.inverse_blocks.empty() ||
        !companion.hdmd.weight_blocks.empty() || !companion.hdmd.inverse_blocks.empty()) {
        throw std::runtime_error("prefiller does not support folded weights");
    }
    if (!a.causal_attn || !b.causal_attn || llama_model_has_encoder(&decoder) || !llama_model_has_decoder(&decoder)) {
        throw std::runtime_error("prefiller requires a causal decoder");
    }
    if (!decoder.tok_embd || decoder.arch != companion.arch || a.n_layer() != b.n_layer() || a.n_embd != b.n_embd ||
        a.n_embd_inp() != b.n_embd_inp() || a.n_embd_out() != b.n_embd_out() || a.n_embd_nextn() != b.n_embd_nextn() ||
        a.n_expert != b.n_expert || a.f_norm_eps != b.f_norm_eps || a.f_norm_rms_eps != b.f_norm_rms_eps) {
        throw std::runtime_error("incompatible prefiller architecture or dimensions");
    }
    if (a.is_mla() != b.is_mla() || a.n_swa != b.n_swa || a.swa_type != b.swa_type || a.n_ctx_train != b.n_ctx_train ||
        a.n_pos_per_embd() != b.n_pos_per_embd() || a.rope_type != b.rope_type || a.rope_sections != b.rope_sections ||
        a.rope_section_order != b.rope_section_order || a.rope_freq_base_train != b.rope_freq_base_train ||
        a.rope_freq_scale_train != b.rope_freq_scale_train) {
        throw std::runtime_error("incompatible prefiller attention or position encoding");
    }
    if (a.n_embd_r() != b.n_embd_r() || a.n_embd_s() != b.n_embd_s() || a.ssm_d_conv != b.ssm_d_conv ||
        a.ssm_d_state != b.ssm_d_state || a.ssm_d_inner != b.ssm_d_inner || a.ssm_dt_rank != b.ssm_dt_rank ||
        a.ssm_n_group != b.ssm_n_group || a.ple_conv_state() != b.ple_conv_state() ||
        a.ple_conv_kernel != b.ple_conv_kernel || a.ple_ngram_size != b.ple_ngram_size) {
        throw std::runtime_error("incompatible prefiller recurrent state");
    }
    if (a.indexer_head_size != b.indexer_head_size || a.indexer_kpool != b.indexer_kpool ||
        a.indexer_kpool_row != b.indexer_kpool_row || a.indexer_kpool_by_order != b.indexer_kpool_by_order) {
        throw std::runtime_error("incompatible prefiller indexer cache");
    }
    // Some hybrid models use n_ff == 0 to select layers that write state.
    for (uint32_t i = 0; i < a.n_layer(); ++i) {
        if (a.n_head(i) != b.n_head(i) || a.n_head_kv(i) != b.n_head_kv(i) ||
            a.n_embd_head_k(i) != b.n_embd_head_k(i) || a.n_embd_head_v(i) != b.n_embd_head_v(i) ||
            a.n_rot(i) != b.n_rot(i) || a.is_swa(i) != b.is_swa(i) || a.is_recr(i) != b.is_recr(i) ||
            a.kv_source(i) != b.kv_source(i) || a.has_rope(i) != b.has_rope(i) ||
            a.is_indexer_full(i) != b.is_indexer_full(i) || (a.n_ff(i) == 0) != (b.n_ff(i) == 0) ||
            a.n_expert_used(i) != b.n_expert_used(i) || a.is_ple(i) != b.is_ple(i) ||
            a.dsv4_compress_ratios[i] != b.dsv4_compress_ratios[i] || a.dsv41_kv_src[i] != b.dsv41_kv_src[i] ||
            a.dsv41_topk_src[i] != b.dsv41_topk_src[i]) {
            throw std::runtime_error(format("incompatible prefiller state at layer %u", i));
        }
    }
    const auto & v = decoder.vocab;
    const auto & w = companion.vocab;
    if (v.get_type() == LLAMA_VOCAB_TYPE_NONE || w.get_type() == LLAMA_VOCAB_TYPE_NONE ||
        v.n_tokens() != w.n_tokens() || v.get_tokenizer_model() != w.get_tokenizer_model() ||
        v.get_tokenizer_pre() != w.get_tokenizer_pre() || v.token_bos() != w.token_bos() ||
        v.token_eos() != w.token_eos() || v.token_eot() != w.token_eot()) {
        throw std::runtime_error("incompatible prefiller vocabulary");
    }
    for (uint32_t i = 0; i < v.n_tokens(); ++i) {
        const auto & lhs = v.get_token_data(i);
        const auto & rhs = w.get_token_data(i);
        if (lhs.attr != rhs.attr || lhs.text != rhs.text) {
            throw std::runtime_error(format("incompatible prefiller token %u", i));
        }
    }
    auto check_metadata = [](const llama_model & first, const llama_model & second) {
        for (const auto & kv : first.gguf_kv) {
            if (kv.first.find(".loop.") != std::string::npos || kv.first.find(".rope.") != std::string::npos) {
                auto it = second.gguf_kv.find(kv.first);
                if (it == second.gguf_kv.end() || it->second != kv.second) {
                    throw std::runtime_error("incompatible prefiller metadata: " + kv.first);
                }
            }
        }
    };
    check_metadata(decoder, companion);
    check_metadata(companion, decoder);
}

ggml_tensor * llama_odp_source::share_tensor(llama_model &                          prefiller,
                                             llama_model_loader &                   ml,
                                             const LLM_TN_IMPL &                    tn,
                                             const std::initializer_list<int64_t> & ne,
                                             int                                    flags) const {
    // A tied model can duplicate either endpoint for the other role.
    const bool    duplicate = flags & llama_model_loader::TENSOR_DUPLICATED;
    const bool    bias      = strcmp(tn.suffix, "bias") == 0;
    const bool    input     = (tn.tensor == LLM_TENSOR_TOKEN_EMBD) != duplicate;
    ggml_tensor * t         = input ? decoder.tok_embd : (bias ? decoder.output_b : decoder.output);

    if (!duplicate) {
        const auto * meta = ml.check_tensor_dims(tn.str(), ne, !(flags & llama_model_loader::TENSOR_NOT_REQUIRED),
                                                 flags & llama_model_loader::TENSOR_ALLOW_RESHAPE);
        if (!meta) {
            return nullptr;
        }
        ml.skip_tensor(meta);
        if (!bias) {
            for (const char * suffix : { "scale", "input_scale" }) {
                const LLM_TN_IMPL scale(tn.arch, tn.tensor, suffix, tn.bid, tn.xid);
                if (const auto * tensor = ml.get_tensor_meta(scale.str().c_str())) {
                    ml.skip_tensor(tensor);
                }
            }
        }
    }
    if (!t || !std::equal(ne.begin(), ne.end(), t->ne)) {
        throw std::runtime_error("incompatible shared tensor " + tn.str());
    }

    if (auto * scale = decoder.w_scales.get(t)) {
        prefiller.w_scales.scale[t] = scale;
    }
    if (auto * scale = decoder.w_scales.get_input(t)) {
        prefiller.w_scales.input_scale[t] = scale;
    }
    const auto & policy = decoder.prec_policy;
    const auto   acc    = policy.prec_acc.find(t);
    if (acc != policy.prec_acc.end()) {
        prefiller.prec_policy.set_acc(t, acc->second);
    }
    const auto src1 = policy.get_src1(t);
    if (src1 != GGML_PREC_UNDEFINED) {
        prefiller.prec_policy.set_src1(t, src1);
    }
    return t;
}

namespace {
struct odp_layer {
    size_t                           size = 0;
    std::vector<const ggml_tensor *> tensors;
};

struct odp_slot {
    ggml_backend_buffer_ptr host;
    ggml_backend_buffer_ptr device;
    ggml_backend_event_ptr  ready;
    ggml_backend_event_ptr  used;
    ggml_tensor *           bytes = nullptr;
    std::vector<uint8_t>    backup;
};

struct odp_region {
    ggml_backend_buffer_t buffer;
    uintptr_t             begin;
    size_t                size;
};

size_t add_size(size_t a, size_t b) {
    if (b > SIZE_MAX - a) {
        throw std::overflow_error("prefiller staging size overflow");
    }
    return a + b;
}
}  // namespace

struct llama_odp_stream::impl {
    llama_odp_source &         source;
    ggml_backend_t             compute = nullptr;
    ggml_backend_ptr           upload;
    ggml_backend_buffer_type_t buft      = nullptr;
    ggml_backend_buffer_type_t host_buft = nullptr;
    ggml_context_ptr           ctx;
    odp_slot                   slots[2];
    size_t                     capacity  = 0;
    bool                       borrowed  = false;
    bool                       head      = false;
    bool                       exclusive = false;

    std::map<int, odp_layer>                        layers;
    std::unordered_map<const ggml_tensor *, size_t> offsets;

    struct visit {
        int               split;
        const odp_layer * layer;
    };

    std::vector<visit>               visits;
    int                              last_split = -1;
    ggml_backend_sched_weight_stream hooks      = {};

    size_t next = 0;

    explicit impl(llama_odp_source & source) : source(source) {}

    ~impl() {
        finish();
        if (exclusive) {
            source.in_use.store(false);
        }
    }

    // Only combine adjacent decoder allocations within the same device buffer.
    bool find_regions(odp_region (&regions)[2]) {
        const auto &                    model = source.decoder;
        // Only borrow decoder projections replaced by private prefiller weights. KV scales remain live.
        std::unordered_set<std::string> projections;
        for (const auto & item : source.weights) {
            if (ggml_n_dims(item.first) >= 2) {
                projections.insert(item.first->name);
            }
        }
        // tensors_by_name follows allocation order. Simulate CUDA's default allocator only for --fit.
        const size_t            align    = ggml_backend_buft_get_alignment(buft);
        const size_t            limit    = ggml_backend_buft_get_max_size(buft);
        ggml_backend_buffer_t   previous = nullptr;
        size_t                  offset   = 0;
        std::vector<odp_region> runs;
        for (const auto & item : model.tensors_by_name) {
            auto * t = item.second;
            if (t->view_src || !t->buffer || ggml_backend_buffer_get_type(t->buffer) != buft) {
                continue;
            }
            const size_t size = add_size(ggml_backend_buft_get_alloc_size(buft, t), align - 1) / align * align;
            if (size > limit) {
                return false;
            }
            uintptr_t begin = (uintptr_t) t->data;
            if (model.no_alloc()) {
                if (previous != t->buffer || size > limit - offset) {
                    offset = 0;
                }
                begin    = offset;
                offset   = add_size(offset, size);
                previous = t->buffer;
            }
            if (!projections.count(item.first)) {
                continue;
            }
            if (!runs.empty() && begin && runs.back().buffer == t->buffer &&
                runs.back().begin + runs.back().size == begin) {
                runs.back().size = add_size(runs.back().size, size);
            } else {
                runs.push_back({ t->buffer, begin, size });
            }
        }

        int  n    = 0;
        auto take = [&](const odp_region & r) {
            if (r.begin % align != 0) {
                return;
            }
            for (size_t off = 0; n < 2 && capacity <= r.size - off; off += capacity) {
                regions[n++] = { r.buffer, r.begin + off, capacity };
            }
        };
        for (const auto & r : runs) {
            take(r);
        }
        if (n < 2 && model.output && model.output != model.tok_embd && model.output->buffer &&
            !model.output->view_src && (model.no_alloc() || model.output->data != model.tok_embd->data) &&
            ggml_backend_buffer_get_type(model.output->buffer) == buft) {
            take({ model.output->buffer, (uintptr_t) model.output->data, ggml_nbytes(model.output) });
            head = n == 2;
        }
        return n == 2;
    }

    void init(ggml_backend_t backend) {
        const auto &           model = source.decoder;
        auto *                 dev   = ggml_backend_get_device(backend);
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.async || !props.caps.events || !ggml_backend_dev_host_buffer_type(dev) ||
            strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") != 0) {
            return;
        }
        compute            = backend;
        buft               = ggml_backend_get_default_buffer_type(backend);
        host_buft          = ggml_backend_dev_host_buffer_type(dev);
        const size_t align = ggml_backend_buft_get_alignment(buft);
        for (const auto & [t, il] : source.weights) {
            auto & layer = layers[il];
            layer.tensors.push_back(t);
            offsets[t]       = layer.size;
            const size_t end = add_size(layer.size, ggml_backend_buft_get_alloc_size(buft, t));
            layer.size       = add_size(end, align - 1) / align * align;
            capacity         = std::max(capacity, layer.size);
        }
        if (!capacity || capacity > INT64_MAX / 2) {
            throw std::runtime_error("invalid prefiller layer size");
        }
        // Both slots fit the largest visit, even when a loop revisits it on the opposite parity.
        odp_region regions[2] = {};
        borrowed              = source.carve && find_regions(regions);
        if (source.carve && !borrowed) {
            LLAMA_LOG_WARN("prefiller: no safe carve-out for 2 x %.2f MiB, using dedicated buffers\n",
                           capacity / 1048576.0);
        }
        LLAMA_LOG_INFO("prefiller: %zu physical layers, 2 x %.2f MiB on %s (%s), 2 pinned host buffers\n",
                       layers.size(), capacity / 1048576.0, ggml_backend_name(backend),
                       borrowed ? (head ? "carve-out including head" : "carve-out") : "dedicated");
        if (!model.no_alloc()) {
            upload.reset(ggml_backend_dev_init(dev, nullptr));
            if (!upload) {
                throw std::runtime_error("cannot initialize prefiller upload backend");
            }
        }
        ctx.reset(ggml_init({ 2 * ggml_tensor_overhead(), nullptr, true }));
        for (int i = 0; i < 2; ++i) {
            auto & slot = slots[i];
            slot.bytes  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, capacity);
            if (!borrowed) {
                slot.device.reset(ggml_backend_buft_alloc_buffer(buft, model.no_alloc() ? 0 : capacity));
                if (!slot.device) {
                    throw std::runtime_error("cannot allocate prefiller layer buffer");
                }
            }
            auto * buffer = borrowed ? regions[i].buffer : slot.device.get();
            if (model.no_alloc()) {
                slot.bytes->buffer = buffer;
                continue;
            }
            auto * base = ggml_backend_buffer_get_base(buffer);
            void * ptr  = borrowed ? (void *) regions[i].begin : base;
            if ((uintptr_t) ptr < (uintptr_t) base || capacity > ggml_backend_buffer_get_size(buffer) ||
                (uintptr_t) ptr - (uintptr_t) base > ggml_backend_buffer_get_size(buffer) - capacity ||
                ggml_backend_tensor_alloc(buffer, slot.bytes, ptr) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("invalid prefiller device range");
            }
            slot.host.reset(ggml_backend_buft_alloc_buffer(host_buft, capacity));
            slot.ready.reset(ggml_backend_event_new(dev));
            slot.used.reset(ggml_backend_event_new(dev));
            if (!slot.host || ggml_backend_buffer_get_type(slot.host.get()) != host_buft || !slot.ready || !slot.used) {
                throw std::runtime_error("cannot allocate pinned buffers or events for prefiller");
            }
            ggml_backend_buffer_clear(slot.host.get(), 0);
            if (borrowed) {
                slot.backup.resize(capacity);
                ggml_backend_tensor_get(slot.bytes, slot.backup.data(), 0, capacity);
            }
        }
        hooks.user_data = this;
        hooks.barrier   = head ? model.output : nullptr;
        hooks.group     = [](void * user, ggml_backend_t b, const ggml_tensor * src) {
            const auto & self = *static_cast<impl *>(user);
            auto         it   = self.source.weights.find(src);
            return b == self.compute && it != self.source.weights.end() ? it->second : -1;
        };
        hooks.bind = [](void * user, int split, ggml_backend_t b, const ggml_tensor * src, ggml_tensor * dst) {
            return static_cast<impl *>(user)->bind(split, b, src, dst);
        };
        hooks.before_split = [](void * user, int split, bool barrier) {
            return static_cast<impl *>(user)->before(split, barrier);
        };
    }

    bool bind(int split, ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst) {
        auto it = source.weights.find(src);
        if (it == source.weights.end() || backend != compute) {
            return false;
        }
        const auto & layer = layers.at(it->second);
        if (visits.empty() || visits.back().layer != &layer) {
            if (last_split == split) {
                return false;
            }
            visits.push_back({ split, &layer });
        }
        last_split         = split;
        const auto * bytes = slots[(visits.size() - 1) % 2].bytes;
        // The upload includes zero padding. Backend initialization here could overwrite a live donor.
        dst->buffer        = bytes->buffer;
        dst->data          = bytes->data ? (uint8_t *) bytes->data + offsets.at(src) : nullptr;
        return true;
    }

    void upload_layer(size_t i) {
        auto & slot = slots[i % 2];
        if (i >= 2) {
            // The host buffer is free after the copy. The device buffer must wait for its last reader.
            ggml_backend_event_record(slot.used.get(), compute);
            ggml_backend_event_synchronize(slot.ready.get());
            ggml_backend_event_wait(upload.get(), slot.used.get());
        }
        const auto & layer = *visits[i].layer;
        auto *       base  = (uint8_t *) ggml_backend_buffer_get_base(slot.host.get());
        for (const auto * t : layer.tensors) {
            auto *       dst  = base + offsets.at(t);
            const size_t size = ggml_nbytes(t);
            memcpy(dst, t->data, size);
            memset(dst + size, 0, ggml_backend_buft_get_alloc_size(buft, t) - size);
        }
        ggml_backend_tensor_set_async(upload.get(), slot.bytes, base, 0, layer.size);
        ggml_backend_event_record(slot.ready.get(), upload.get());
    }

    ggml_status before(int split, bool barrier) {
        if (barrier) {
            if (next == 0 && (visits.empty() || split > visits.back().split)) {
                return GGML_STATUS_SUCCESS;
            }
            if (next != visits.size()) {
                return GGML_STATUS_FAILED;
            }
            finish();
            return GGML_STATUS_SUCCESS;
        }
        if (next < visits.size() && visits[next].split == split) {
            if (next == 0) {
                if (borrowed) {
                    ggml_backend_synchronize(compute);
                }
                upload_layer(0);
            }
            ggml_backend_event_wait(compute, slots[next % 2].ready.get());
            if (++next < visits.size()) {
                upload_layer(next);
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    void finish() {
        if (next == 0) {
            return;
        }
        ggml_backend_synchronize(upload.get());
        ggml_backend_synchronize(compute);
        if (borrowed) {
            for (auto & slot : slots) {
                ggml_backend_tensor_set(slot.bytes, slot.backup.data(), 0, capacity);
            }
        }
        next = 0;
    }
};

llama_odp_stream::llama_odp_stream(const llama_model &                 model,
                                   const std::vector<ggml_backend_t> & backends,
                                   bool                                offload) :
    pimpl(new impl(*model.prefiller->odp)) {
    if (pimpl->source.carve && !model.no_alloc()) {
        if (pimpl->source.in_use.exchange(true)) {
            throw std::runtime_error("prefiller carve-out requires exclusive model access");
        }
        pimpl->exclusive = true;
    }
    if (offload && model.n_devices() == 1 && model.n_gpu_layers() > 0 && !pimpl->source.weights.empty()) {
        for (auto * backend : backends) {
            if (ggml_backend_get_device(backend) == model.devices[0].dev) {
                pimpl->init(backend);
                break;
            }
        }
    }
    if (!pimpl->compute) {
        LLAMA_LOG_WARN("prefiller: synchronous backend path (use one CUDA device for overlap)\n");
    }
}

llama_odp_stream::~llama_odp_stream() = default;

void llama_odp_stream::plan(ggml_backend_sched_t sched, bool prefill) {
    pimpl->visits.clear();
    pimpl->last_split = -1;
    ggml_backend_sched_set_weight_stream(sched, prefill && pimpl->compute ? &pimpl->hooks : nullptr);
}

bool llama_odp_stream::borrows_output() const {
    return pimpl->head;
}

void llama_odp_stream::finish() {
    pimpl->finish();
}

void llama_odp_stream::account(llama_memory_breakdown & result) const {
    if (pimpl->compute) {
        const size_t size = 2 * pimpl->capacity;
        result[pimpl->host_buft].context += size;
        if (pimpl->borrowed) {
            result[ggml_backend_cpu_buffer_type()].context += size;
        }
        if (!pimpl->borrowed) {
            result[pimpl->buft].context += size;
        }
    }
}
