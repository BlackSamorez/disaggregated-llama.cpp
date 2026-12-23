# Offloaded disaggregated prefill (ODP) in llama.cpp

Reviewed 2026-12-23 against [BlackSamorez/disaggregated-llama.cpp master at 70138320c](https://github.com/BlackSamorez/disaggregated-llama.cpp/tree/70138320ccbce7c21f6a59cb34c2d01f786dbbbe). The [SSD prototype](https://github.com/IST-DASLab/disaggregated-llama.cpp/tree/a0557fcf59e50a3bcd241e1a7de7b151d315720b) is preserved locally as `odp-ssd-prototype`.

[Validation report and TTFT measurements](odp-validation.md) | [Packaging the published NVFP4 blocks](../../scripts/odp-repack-qwen38.py)

## Recommendation

Keep the compact decoder resident. Load a second GGUF trained for that decoder in an external framework. Share the embedding and output head, give the prefiller its own norms, and keep **one context and one live KV/recurrent state**. Choose prompt weights once per request.

The [paper](https://arxiv.org/abs/2609.26333) motivates using a higher-quality prefiller for the compute-heavy prompt and a compact decoder for generation. A pair of independently quantized checkpoints is useful for exercising the runtime. Only a model trained or evaluated for that handoff can substantiate a quality claim. The [NVFP4 release](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-NVFP4-prefiller) describes differences between the research kernels and the published fork.

**Implemented in this fork** for single-slot causal text generation with a local GGUF pair. The overlapped path targets one CUDA device. CPU and other ordinary placements use the synchronous path. Support depends on both graph builders, their state layouts and the selected backends. Loading a model in llama.cpp alone does not establish pair compatibility.

## What users would run

Use the decoder revision targeted by the trained prefiller. The filenames below are illustrative. The first example uses RAM and dedicated buffers. The second uses SSD and opts into the carve-out. Either placement works with either source.

```sh
llama-server -m decoder.gguf \
    --prefiller prefiller-mixed4.gguf --prefiller-storage ram \
    -np 1 -sm none -ngl all -c 16384 -b 8192 -ub 8192

llama-server -m decoder.gguf \
    --prefiller prefiller-mixed4.gguf --prefiller-storage ssd --prefiller-carve-out \
    -np 1 -sm none -ngl all -c 16384 -b 8192 -ub 8192
```

Set `-b` and `-ub` for the available workspace. A large microbatch amortizes transfer cost. Try a smaller value when estimating fit on a constrained device.

| Option | Behavior |
|---|---|
| `--prefiller FILE` | Load a local prefiller GGUF or the first shard of a standard split set. Omit for ordinary serving. |
| `--prefiller-storage ram` | Default. Load the offloaded weights into pageable RAM once. |
| `--prefiller-storage ssd` | Leave the matrices file-backed. Read the required ranges from the GGUF shards during prefill. The OS may cache file pages. |
| `--prefiller-carve-out` | Allow two staging slots to borrow decoder VRAM. Off by default. Fall back to dedicated buffers if a safe layout is unavailable. |
| `--no-prefiller-carve-out` | Disable borrowing, including when a preset enabled it. |

The same flags work in `llama-fit-params`. Their environment variables are `LLAMA_ARG_PREFILLER`, `LLAMA_ARG_PREFILLER_STORAGE` and `LLAMA_ARG_PREFILLER_CARVE_OUT`. Explicit storage or a positive carve-out requires a prefiller. The public `llama_prefiller_storage` enum selects `LLAMA_PREFILLER_STORAGE_RAM` (default) or `LLAMA_PREFILLER_STORAGE_SSD`. The CLI keeps an omitted option distinct from an explicit `ram` until it checks for a prefiller. The server selects a fixed pair at startup. Remote prefiller resolution and an optional short-prompt threshold are follow-ups.

```sh
llama-fit-params -m decoder.gguf --prefiller prefiller-mixed4.gguf \
    --prefiller-storage ssd --prefiller-carve-out --fit-print on \
    -sm none -ngl all -c 16384 -b 8192 -ub 8192
```

## Prefiller choices

**Accept uniform and mixed GGUFs.** The external exporter chooses the [type of each tensor](../../ggml/include/ggml.h). Use any combination supported by the model, operations and selected backends. The three recommendations below are examples. Users select the file with `--prefiller`. No new precision flag, quantizer or per-model transfer code is needed.

| Recommended export | Projection weights | What to verify with the decoder held fixed |
|---|---|---|
| Default, mixed 4-bit | Mostly `Q4_K` with higher precision where the trained model benefits, for example on selected value or FFN down projections. | Measure response quality and TTFT against decoder-only serving within the target memory budget. |
| Quality, 6-bit | Mostly `Q6_K`. Preserve the trained exceptions. | Confirm a quality gain over the mixed 4-bit pair on response loss and held-out tasks. Report additional RAM and TTFT. |
| TTFT, NVFP4 | `NVFP4` projections with the trained scales and activation behavior. Preserve other types where required. | Verify parity and native execution. Show lower median and p95 TTFT than mixed 4-bit and decoder-only in the advertised prompt range at an agreed quality budget. |

Keep training, calibration and export in the external framework. Emit ordinary GGUF metadata, tensor names, block sizes, scales and shard offsets. Standard llama.cpp quantization tools can supply mechanical test pairs where supported. No new quantization identifier or conversion tool is required for serving.

## Model compatibility

Use the model's existing [tensor declarations](../../src/llama-arch.h), [graph builder and memory factory](../../src/llama-model.h). A pair qualifies when the prefiller can consume the decoder's inputs and produce state and logits the decoder can use directly. Start with matching architectures, active layers and state layouts. The two files can differ in tensor types, private weights, shard layout and compatible fused or separate projections. Do not select support by family name, layer count, model size or a hard-coded set of tensor names.

* [Pair validation](../../src/llama-odp.cpp) checks causal architecture, hidden and state dimensions, layer count, heads, KV sources, recurrent and sliding-window layout, positions, expert counts, loop and RoPE metadata, token IDs, text and attributes. It rejects unsupported endpoints. Metadata cannot prove that the private weights were trained for this decoder. Pin both revisions in the deployment configuration.
* [The loader](../../src/llama.cpp) builds an independent tensor set with the existing architecture implementation. The decoder owns the prefiller. Each tensor retains its native type. Processor-specific repacking and decoder placement overrides are disabled for the prefiller source matrices so their byte layout stays compatible with GGUF.
* [Tensor creation](../../src/llama-model.cpp) shares the decoder's input embedding and output head, including their associated scales and output bias when declared. Supply a normal complete GGUF with its architecture's usual tied or separate head convention. The loader skips redundant endpoint payloads. A weights-only delta file is a future exporter option.
* All norms, including the final norm, stay private. So do routers, biases, convolution and recurrent weights. Small tensors follow ordinary placement. Repeating matrix weights declared for `MUL_MAT` and `MUL_MAT_ID` and their scales form the staged groups. Account for the full expert bank in each group, even when only a few experts are selected.
* Folded Hadamard transforms and tensor-parallel pairs are rejected. Unhandled operations use ordinary backend support and copies. Quantization support follows the operations, shapes, storage and kernels available for each tensor. In particular, verify NVFP4 scale handling and native execution on the intended GPU.

## Logic boundaries

| Component | Responsibility |
|---|---|
| [Arguments](../../common/arg.cpp) and [fit](../../common/fit.cpp) | Parse the opt-in settings, select placement and measure the paired load. |
| [Model](../../src/llama-model.cpp) and [ODP source](../../src/llama-odp.h) | Own the shared endpoints, private tensor layout, physical layer IDs, shard handles and offsets. Keep canonical source tensors stable. |
| [Server](../../tools/server/server-context.cpp) | Select the phase of a homogeneous batch view. Track the prefix written by the prefiller. |
| [Context](../../src/llama-context.cpp) | Own one memory module, select the graph and its scales, reserve compute space and drain the worker. |
| [ODP stream](../../src/llama-odp.cpp) | Pack layers, choose and restore donors, order the host producer, device uploads and readers. |
| [ggml scheduler](../../ggml/src/ggml-backend.cpp) | Provide optional callbacks for offload preferences, split-local destination binding and ordering before a split. Keep GGUF, phase and donor policy outside ggml. |

### Generation and speculation

The prefiller produces the logits used to sample the first token. It owns no speculative state, MTP layers, draft model, verification loop or decoder expert cache. The decoder owns the sampler and subsequent generation. Speculative verification batches may contain many tokens, so batch size cannot select the phase.

* [Target and draft parameters](../../common/speculative.cpp) are separated before memory measurement and loading. A standalone draft receives no prefiller settings. MTP uses the target's MTP context and weights. Only the main context allocates a prefiller stream.
* [The server](../../tools/server/server-context.cpp) still calls `common_speculative_process` to initialize or advance the draft's own cache from the observed tokens or target hidden states. This is separate from `common_speculative_draft`, which proposes tokens during generation. Dropping prompt ingestion would leave some drafters without their history.
* The decoder's [expert cache](../../src/llama-moe-cache.cpp) and copy callback are absent from prefiller graphs. Invalidate banks borrowed from shared compute space before prefill. Rebuild them on subsequent decoding as needed. Persistent staging and backups are context memory and cannot be shared as draft scratch.

### KV cache and replay

Use `LLAMA_PROCESS_TYPE_PREFILL` for each prompt batch, including a one-token tail. It goes through the decoder's existing `init_batch`, `mctx->apply()` and `process_ubatch`. The selected model, scales, placement callback and graph builder change together. Graph reuse already checks the model pointer. The [KV cache](../../src/llama-kv-cache.cpp) and [hybrid memory](../../src/llama-memory-hybrid.cpp) keep the same sequence IDs, positions and state. No KV serialization or copy occurs at the switch. Sample the first token from the last prompt logits. Pass that token at the next position with `LLAMA_PROCESS_TYPE_DECODE`.

The server uses `is_prompt` only in the single-slot configuration with preemption disabled. A mixed view indicates an internal scheduling error. The existing decode exception handler sends a server error, releases the slot and clears its prompt. Invalid startup options fail before inference.

For a new request, cap the common prefix at `server_slot::n_prefilled` before selecting checkpoints. This count advances only after successful prompt rows, is clamped on truncation and resets on clear. After a 1,000-token prompt and a 100-token answer, the next request can reuse at most the initial 1,000 tokens. The previous answer is processed as prompt input. This matches the choice of weights in a fresh prefill. Different microbatch boundaries can still change numerical results.

Reuse the existing checkpoint and rollback policy. A hybrid model may restore an earlier checkpoint or recompute the whole prefix. An exact cache hit still needs logits for the last token. Reusing decoder-written history across turns is a separate policy to evaluate for quality and latency, especially for SSD.

## Double-buffered transfers

Normal ggml scheduling can move host weights into split-local copies. It does not by itself guarantee next-layer uploads concurrent with the current layer. The opt-in stream uses the scheduler's actual split order, including repeated physical layers. A group ID lets the scheduler keep operations consuming the same upload in a split so the backend can fuse them. Splitting between groups can still change numerical results.

1. For a supported single CUDA device with operation offload enabled, bind the required split-local copies directly to offsets in two device slots. Prefer device execution for supported staged operations even for short tails. Other inputs keep normal scheduler handling. Bindings remain valid across reuse of the same graph.
2. Start a producer for each graph execution. In RAM mode it copies the next group into a pinned host slot. In SSD mode it seeks and reads in shard and offset order from the loader's open files. The loader also keeps lazy mappings for ordinary CPU or fallback access. File access is serialized across contexts sharing the same file handles.
3. Enqueue one packed upload on a separate backend on the same device. Record the ready event after submission. Compute waits on that event before the first consumer. The CPU waits for the prior upload before refilling its host slot. The upload stream waits for the previous reader event before overwriting its device slot.
4. Drain both streams and restore borrowed bytes before the first protected head read or the end of execution. Worker errors propagate through graph status. A new microbatch starts another sweep. Decoding uses the resident decoder.

### Sizing the carve-out

For each physical layer, align each staged allocation to `ggml_backend_buft_get_alignment` and advance by `ggml_backend_buft_get_alloc_size`, including quantization padding and scale tensors. Let `D1` and `D2` be the two largest complete layer sizes, including ties. Both pinned slots and both device slots are each sized to `D1`. This covers `D1 + D2` and any loop order, even a second visit to the largest layer on opposite parity. Resident small tensors and ordinary graph scratch are counted separately.

For example, layer sizes of 80, 120, 72 and 96 MiB require two 120 MiB slots today. An asymmetric 120 + 96 MiB arrangement is possible if the planned visits prove that the largest always uses the same slot. Two 108 MiB regions cannot fit the 120 MiB layer.

### Header checks on two different architectures

These are raw payloads before backend padding. Recompute sizes from every loaded model. The actual schedule, resident tensors and alignment determine the final reservation.

| Source | Counted weights | Largest MiB | Second MiB | Pair MiB |
|---|---|---:|---:|---:|
| [Inkling-2-Mini UD-Q4_K_M](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) | All physical block tensors, including full expert banks | 818.70 | 818.39 | 1,637.09 |
| Inkling-2-Mini UD-Q4_K_M | Expert banks and their scales alone | 789.75 | 789.75 | 1,579.50 |
| [Qwen3.8-27B UD-Q4_K_M](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4ca720788d1e01f1bff70c033e0d0028fd02e502) | Large attention, recurrent and FFN matrices | 269.18 | 254.92 | 524.10 |
| Qwen3.8-27B UD-Q6_K | Same roles | 342.07 | 327.27 | 669.34 |
| Qwen3.8-27B Q8_0 | Same roles | 387.81 | 387.81 | 775.63 |

The Inkling UD-IQ2_XXS decoder head is only 234.65 MiB. It cannot cover even one full expert bank in the example. The Qwen UD-IQ2_S head is 682.03 MiB. The two largest UD-Q6_K layers leave 12.70 MiB before padding, while two copies of the largest exceed it by 2.11 MiB. Even a large vocabulary does not guarantee a usable head.

**Traffic.** Sum actual reads and uploads over visits, including repeated passes, microbatches and checkpoint tails. For the Qwen UD-Q4_K_M example, 13.33 GiB of matrices occupy 13.36 GiB of layer spans. At 24 GiB/s link and 5 GiB/s cold disk rates, the separate costs are about 0.56 s and 2.67 s per pass before overlap. Processing 8,192 new tokens at `-ub 512` can multiply both by 16. Include restoration traffic in the same measurements.

### Where to put the two device buffers

With borrowing disabled, allocate dedicated slots. With `--prefiller-carve-out`, the [loader](../../src/llama-model-loader.cpp) groups decoder projection matrices into a separate device buffer so vectors and norms do not fragment the candidate ranges. First try idle decoder matrices whose names match private prefiller projections on the same device. Keep KV scales and other live tensors out of that set. Join only contiguous ranges in one buffer. Exclude views, input embeddings, shared scales and the output bias. If necessary, consider a separate output head and insert a scheduler barrier before the first read. Verify alignment and buffer bounds for both slots. If either fails to fit, use the dedicated path. One borrower requires exclusive access to that paired model.

Snapshot exactly the borrowed bytes to RAM once at context creation. Keep the decoder immutable between uses. Order the first upload after earlier decoder work. Restore the snapshots before decoder use and on graph failure. Restoration adds up to `2 * D1` host-to-device bytes per microbatch. The flag saves VRAM at the cost of host memory and transfer time.

A future alternative is to lend allocator-managed scratch only with a proven non-overlapping lifetime and explicit invalidation on reallocation, following the [MoE cache](../../src/llama-moe-cache.cpp). The prompt itself needs compute space, so borrowing the entire reserved prompt workspace would be unsafe. Another option is a hybrid of a smaller idle range and one dedicated slot. Keep donor selection independent of RAM versus SSD.

## Fit and out-of-memory checks

Use the paired no-allocation loader and the existing [fit machinery](../../common/fit.cpp). The graph reservation uses the larger measured prompt requirement per backend. The decoder owns KV and recurrent memory once. Include both weight sets, two pinned buffers, dedicated slots when needed and the host backup for borrowed slots. Subtract lazy file payloads from paired host fit and `--fit-print`. File-backed pages still consume reclaimable page cache.

With `--fit on`, use the normal device margins and placement logic. Check the final host requirement against `llama_get_memory_available()` when known, including Linux cgroup limits. A failed paired fit stops serving before the real load. `--fit off` skips prediction. Runtime allocation, pinning and range checks still apply. The metadata pass follows CUDA's allocation order and buffer limits when estimating contiguous ranges. The real load verifies addresses and capacity again. Use `-lv 4` to inspect the actual source, slot capacity and placement.

## Existing flags and migration

| Setting | Interaction |
|---|---|
| `-m`, `-hf`, `--offline`, `--check-tensors` | Select the decoder as usual. The prefiller is a local file. Keep normal GGUF validation. |
| `--load-mode`, `--lazy-mode`, `--no-host`, `-ot`, `--cpu-moe` | Decoder loading and placement stay independent of the prefiller's explicit storage policy. |
| `-dev`, `-sm none`, `-mg`, `-ngl`, `--no-op-offload` | Select one CUDA device with GPU layers and operation offload for overlap. Multi-device layer placement falls back to ordinary scheduling. |
| `-b`, `-ub`, `-c`, `--fit-target`, `--fit-ctx` | Control sweep count, activation scratch, KV size and device headroom. Check the actual fitted placement. |
| `-fa`, `-ctk`, `-ctv`, `--kv-offload`, `--kv-offload-dir` | Both phases use one KV configuration. File-backed KV on supported models is independent of SSD weight reads. |
| `-np`, `--kv-unified`, `--kv-unified-preempt` | Automatic parallelism becomes one slot. Reject larger counts. Disable preemption to preserve prompt provenance. |
| `--cache-prompt`, `-ctxcp`, `--checkpoint-min-step` | Preserve same-slot reuse with the boundary above. Test checkpoint tails when tuning TTFT. |
| `--cache-reuse`, `--context-shift`, `-cram`, `--cache-idle-slots` | Disable shifting, chunk relocation and global snapshots for paired serving. |
| `--spec-*`, `-md`, `--moe-cache-*` | Configure the decoder and draft as usual. The decoder must provide any required MTP layers. Test draft acceptance on the paired prompt state. |
| `--cache-disk`, `--slot-save-path`, `--lora`, `--control-vector`, `--mmproj` | Saved-state paths, adapters and multimodal serving affect prompt processing or replay and remain unsupported in this version. |
| `--prefill-assistant`, `--warmup` | Chat formatting stays independent. Measure the first full prompt separately from decoder warmup. |
| Prototype `--odp-blocks` | Package the original Qwen3.8 blocks once with [the offline helper](../../scripts/odp-repack-qwen38.py). Use `--prefiller` on the resulting ordinary GGUF. |

## Implementation sequence and verification

1. Establish decoder-only references. Validate the paired loader, endpoint identity and private norms. Use the existing [parser tests](../../tests/test-arg-parser.cpp) and [architecture round trip](../../tests/test-llama-archs.cpp). The Llama fixture compares ordinary processing with a multi-microbatch prefill, a one-token prompt tail and a one-token decode. Zero the decoder's final norm to catch accidental use of the decoder for both phases.
2. Compare CPU and CUDA logits for equal weights. Compare RAM, SSD and both carve-out settings. Check the decoder bytes after each batch, including fallback to dedicated buffers. Test a dense transformer, a hybrid model, routed MoE and repeated visits.
3. Trace uploads and kernels on separate streams. Distinguish CUDA overlap from storage performance. Measure cold SSD separately from warm page cache. Compare TTFT, time through the second generated token, generation speed, peak VRAM, resident RAM and transfer bytes for equal prompts and batches.
4. Validate multi-turn reuse, cache-disabled runs, streaming responses, rejected flags and incompatible pairs. Exercise cancellation, short reads and allocation failures before wider deployment.
5. Qualify externally trained exports. Perturb just the final norm and check first-token logits and fixed-token continuation. Compare response loss and held-out tasks against the intended decoder. Include decoder-only and a single larger model at the same memory budget. Benchmark NVFP4 on the actual target GPU before recommending a speed claim.
6. Extend to additional backends, multiple slots, snapshots, preemption and remote resolution only with tests for phase-aware replay. Persist both model revisions and the prompt boundary in any future saved cache. Review the experimental `llama_model_params` extension for ABI compatibility before upstreaming. Rebuild consumers of the fork.

### Local evidence

**Looped MoE test.** Use the [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) text backbone. The [loop implementation](../../src/models/inkling2-loop.cpp) shares physical weights across visits and expands separate KV and convolution slots. The two inspected [Unsloth GGUFs](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) have 24 physical blocks, three passes through blocks 6-17 and 48 visits. They route 8 of 128 experts per token. Full-weight B200 tests ran a UD-IQ2_XXS decoder with a UD-Q4_K_M prefiller. RAM and SSD, with both dedicated and borrowed buffers, matched on all 24 generated token IDs and their reported top-three log probabilities. The carve-out used two 818.55 MiB slots from decoder projections. A same-weight pair matched decoder-only token IDs. Its reported log probabilities differed with default CUDA fusion and matched with fusion disabled.

On a B200, the Qwen3.5-0.8B identity pair matched decoder-only output tokens and reported top-three log probabilities on three requests. Two different Qwen3.5-4B quantizations produced the same generated tokens across RAM and SSD. A follow-up restored 596 of 600 tokens and reprocessed the remaining four plus the assistant's eight tokens and three new tokens. It agreed with fresh generation on token IDs, with a maximum selected-token log probability difference of about 0.111. These are mechanics checks on ordinary quantizations.

B200 tests exercised n-gram speculation, draft-simple with a separate draft, synthetic Qwen3.5 MTP and decoder expert caching with Qwen2MoE and looped Inkling. The MTP fixture exercised rejection with random weights. It makes no prediction about acceptance rates on trained models. A separate fault-injection check verified that an out-of-range SSD read returns an error, restores the decoder and permits a retry after clearing the sequence.

**Trained NVFP4 pair.** The [validation report](odp-validation.md) measures client TTFT on an RTX 5090 with the matching Qwen3.8-27B UD-IQ1_S decoder. At 8,192 prompt tokens, the median was 1.94 s for the decoder alone, 1.11 s with RAM, 1.30 s with warm SSD pages and 3.49 s with cold SSD pages. Keep RAM as the default. File-backed storage saves resident RAM, with latency dependent on page residency. Choose the prefiller for the whole prompt. Switching automatically for short prompts would also need a cache provenance policy.

## Upstream coordination

The search on 2026-12-23 found related work on remote prefill, prefetching and memory reuse.

* [Roadmap #21266](https://github.com/ggml-org/llama.cpp/issues/21266), [POC #24901](https://github.com/ggml-org/llama.cpp/pull/24901), [RPC #27058](https://github.com/ggml-org/llama.cpp/pull/27058) and [HTTP #27004](https://github.com/ggml-org/llama.cpp/pull/27004) concern dedicated prefill workers and state transfer. Coordinate phase terminology. This local design has no remote worker or state serialization.
* [Discussion #19030](https://github.com/ggml-org/llama.cpp/discussions/19030) and [open #21067](https://github.com/ggml-org/llama.cpp/pull/21067) cover weight prefetch. [Merged #33256](https://github.com/ggml-org/llama.cpp/pull/33256) provides split-local host weight copies. [#33496](https://github.com/ggml-org/llama.cpp/pull/33496) illustrates why the allocator must know about overlap. Check [#33256's CPU KV feedback](https://github.com/ggml-org/llama.cpp/pull/33256#issuecomment-7255823328) when measuring memory.
* [Merged #33473](https://github.com/ggml-org/llama.cpp/pull/33473) lends idle prefill scratch to the MoE cache during decode. Consider its reservation and invalidation checks for future allocator reuse. Measure prompt graphs separately and require exclusive restoration for borrowed weights. [#35184](https://github.com/ggml-org/llama.cpp/pull/35184) concerns mixed-batch latency and [#33674](https://github.com/ggml-org/llama.cpp/pull/33674) covers benchmarking it.

Follow [CONTRIBUTING.md](../../CONTRIBUTING.md), [AGENTS.md](../../AGENTS.md) and [server scope](../../tools/server/README-dev.md). Discuss the local use case with maintainers first and recheck active work. Keep this design note in the fork. Human review, ownership and AI disclosure are required for an upstream contribution.
