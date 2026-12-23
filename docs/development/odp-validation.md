# Offloaded disaggregated prefill validation

Tested 2026-12-23 on the fork based on [master 70138320c](https://github.com/BlackSamorez/disaggregated-llama.cpp/tree/70138320ccbce7c21f6a59cb34c2d01f786dbbbe). See the [integration plan](odp-integration-plan.md) for pair compatibility, memory ownership and server restrictions.

## Client time to first token

**Use RAM when it fits.** On this RTX 5090, the trained NVFP4 prefiller in RAM first beat the IQ1_S decoder alone at 4,096 tokens among the powers of two tested. At 8,192 tokens it reduced median TTFT by 43%. At 512 tokens it added 725 ms. RAM Q4 came within 2% of the decoder at 4,096 to 16,384 tokens. Q6 was slower throughout. Cold SSD lost to the decoder alone at every measured length for every pair. No accuracy or training claims follow from these timings.

The decoder was [Unsloth Qwen3.8-27B-UD-IQ1_S](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4ca720788d1e01f1bff70c033e0d0028fd02e502). Q4 and Q6 refer to UD-Q4_K_M and UD-Q6_K from that same revision. NVFP4 is the [ISTA-DASLab IQ1_S prefiller](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-NVFP4-prefiller/tree/b42f9b32657ff8221bbbd705d967a1cb7806bd12). All paired columns use the opt-in carve-out.

Median client TTFT in milliseconds, rounded to the nearest millisecond. Each row uses the same prompt token IDs across configurations. Across 380 timed requests including the extra runs below, RAM and SSD agreed on both generated token IDs for each pair and length.

| Prompt tokens | Decoder only | RAM NVFP4 | RAM Q4 | RAM Q6 | Warm SSD NVFP4 | Warm SSD Q4 | Warm SSD Q6 | Cold SSD NVFP4 | Cold SSD Q4 | Cold SSD Q6 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 41 | 835 | 847 | 1100 | 1216 | 1474 | 1739 | 4432 | 5235 | 6804 |
| 256 | 65 | 839 | 848 | 1116 | 1210 | 1271 | 1706 | 4429 | 5241 | 6804 |
| 512 | 112 | 837 | 849 | 1111 | 1351 | 1263 | 1702 | 4445 | 5247 | 6797 |
| 1024 | 224 | 846 | 850 | 1117 | 1219 | 1273 | 1691 | 4450 | 3492 | 6782 |
| 2048 | 440 | 839 | 869 | 1119 | 1216 | 1285 | 1708 | 4453 | 3977 | 6813 |
| 4096 | 918 | 856 | 933 | 1130 | 1234 | 1292 | 1728 | 3418 | 4018 | 6817 |
| 8192 | 1938 | 1108 | 1916 | 2231 | 1296 | 1926 | 2218 | 3494 | 5321 | 6181 |
| 16384 | 3974 | 2365 | 4013 | 4633 | 2621 | 4033 | 4619 | 5048 | 5654 | 9259 |

A separate 6,144-token check measured 1,423 ms for the decoder and 884, 1,266 and 3,494 ms for NVFP4 from RAM, warm SSD and cold SSD. Warm SSD here measures a RAM-backed page cache plus file I/O. The OS may evict those pages under memory pressure. For a prefiller that does not fit in available RAM, use the cold column to estimate the cost of the first sweep. The short-prompt overhead and crossover depend on the host memory, storage, GPU and batch size. An automatic short-prompt bypass would need to track which weights wrote cached history.

### Measurement conditions

* One GeForce RTX 5090, PCIe 5.0 x16, Samsung 990 PRO 4 TB NVMe, 62 GiB system memory. Linux, CUDA 13.1, Release build for `120a-real`. The remote checkout used by the prototype was left intact.
* [The driver](../../scripts/odp-bench.py) times a local HTTP request from the start of the POST through receipt of the first token-bearing SSE event. It sends token IDs prepared before timing. Each request generates two tokens with greedy sampling. Model load, input tokenization and JSON serialization are outside the timed interval. No speculative decoder was enabled during TTFT measurements.
* One text slot, `-sm none -ngl all -fa on -c 16896 -b 8192 -ub 8192 -ctxcp 0 -cram 0 --fit on`. Each request disables prompt reuse. The driver checks the number of prompt tokens processed and the cache count. Each 16,384-token request runs two full sweeps.
* One warmup per length and configuration, five warm trials and three cold trials for SSD. The cold trials use `POSIX_FADV_DONTNEED` only on a private copy of the prefiller. The driver reads the server's `/proc/<pid>/io` counters before and after each request. Of 130 warm SSD trials, 129 had no physical reads. The first 128-token warm Q6 trial read 783 MiB and is included. Cold requests read 12.80, 13.36 and 17.91 GiB respectively for NVFP4, Q4 and Q6. The second sweep can reuse the first sweep's file pages. These are small samples on one system.
* The carve-out used two slots of 206.25 MiB, 269.18 MiB and 342.07 MiB respectively for NVFP4, Q4 and Q6. For NVFP4 at 8,192 tokens, dedicated buffers measured 1,079 ms in RAM and 1,271 ms on warm SSD. The carve-out saved about 413 MiB of device memory and added a host backup. Its small timing difference here includes restoration cost and run variability.

### Packaging and reproduction

The [offline helper](../../scripts/odp-repack-qwen38.py) handles the prototype's projection-only blocks. It builds an ordinary complete GGUF using the matching decoder's metadata and omitted weights. It retains the original quantized bytes, separates beta and alpha rows, and maps the two scale keys to standard `.scale` and `.input_scale` tensors. The decoder supplies the live embedding and head. The copied norms are private at runtime.

An independent read-back compared all 1,651 tensors against the source files for IQ1_S and IQ1_M. Each file contained 400 NVFP4 projections, 800 F32 scale tensors, 96 BF16 tensors and 355 tensors copied from the decoder. The current CUDA kernels use llama.cpp's activation quantization. The old fork's fixed activation scaling and research kernels were not ported. Matching the serialized parameters does not establish numerical equivalence with the prototype.

To reproduce, use the revisions above. Put the 64 IQ1_S projection files in `blocks/`. Use private files for the cold SSD runs. Run from the repository root with the usual gguf-py dependencies installed.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a-real
cmake --build build --target llama-server llama-fit-params -j 16

decoder=Qwen3.8-27B-UD-IQ1_S.gguf
PYTHONPATH=gguf-py python3 scripts/odp-repack-qwen38.py "$decoder" blocks prefiller.gguf
lengths="128 256 512 1024 2048 4096 8192 16384"
python3 scripts/odp-bench.py build/bin/llama-server "$decoder" prefiller.gguf base --lengths $lengths > base.jsonl
for file in prefiller.gguf Qwen3.8-27B-UD-Q4_K_M.gguf Qwen3.8-27B-UD-Q6_K.gguf; do
    python3 scripts/odp-bench.py build/bin/llama-server "$decoder" "$file" ram --carve-out --lengths $lengths --prefix "$file" > "$file.ram.jsonl"
    python3 scripts/odp-bench.py build/bin/llama-server "$decoder" "$file" ssd --carve-out --lengths $lengths --prefix "$file" --cold 3 > "$file.ssd.jsonl"
done
```


## Speculative decoding

The target prefiller supplies the first logits. Each drafter still consumes prompt history or target features. Only generation proposes and verifies draft tokens. [The existing server suite](../../tools/server/tests/unit/test_spec_methods.py) ran the three pinned greedy prompts with up to 128 tokens each on a B200. The models are from [ggml-org/spec-for-testing-GGUF](https://huggingface.co/ggml-org/spec-for-testing-GGUF/tree/a0736c8e98d3fe580352dacffa3fbd5e9c22a437). Each test ran with no prefiller, then with the target GGUF as a RAM prefiller and as an SSD prefiller with the carve-out.

The table reports accepted / drafted tokens. The counts were identical in the three configurations.

| Method | Target | Accepted / drafted | Verification steps | Existing thresholds |
|---|---|---:|---:|---|
| MTP | Qwen3.5-4B | 257 / 368 | 124 | Pass |
| DFlash | Qwen3-4B | 233 / 1019 | 148 | Pass |
| DSpark | Qwen3-4B | 270 / 767 | 111 | Pass |
| EAGLE-3 | Qwen3-4B | 182 / 591 | 198 | Pass |
| DFlash2 | Qwen3.8-27B | 219 / 383 | 57 | Pass |
| LiLiCorr | Nemotron-3.5-Bolt-74B-A9B | 180 / 287 | 41 | Below threshold |

**LiLiCorr also failed on unmodified master.** A separate build of `70138320c` on this B200 reproduced 62.72% acceptance and 5.3902 tokens per step. The suite expects at least 63.99% and 5.40. The thresholds are unchanged.

Two additional tests used different weights for the two phases. MTP on the Qwen3.5-4B target with a UD-IQ2_M prefiller accepted 259 / 361. DFlash2 on the Qwen3.8-27B UD-IQ1_M target with the matching trained NVFP4 prefiller accepted 310 / 484. RAM and SSD produced identical token IDs across 384 generated tokens for each pair.

A separate Qwen3.5-0.8B run exercised repeated text and code prompts. In both storage modes, draft-simple accepted 154 / 157, ngram-simple 57 / 100, ngram-map-k 55 / 71, ngram-map-k4v 54 / 71, ngram-mod 57 / 83 and ngram-cache 79 / 308. These counts establish that drafting and verification ran. They are workload-specific.

To run an individual pinned case, use the [server test requirements](../../tools/server/tests/requirements.txt) with the model files downloaded in advance. The command below isolates the selected case from the unrelated two-slot preset preload. For the unpaired control, unset the three `LLAMA_ARG_PREFILLER*` variables.

```sh
export LLAMA_SERVER_BIN_PATH="$PWD/build/bin/llama-server"
export SPEC_MODEL_DIR="$PWD/models"
export SPEC_METHODS=mtp
export LLAMA_ARG_PREFILLER="$SPEC_MODEL_DIR/Qwen3.5-4B-MTP-Q4_K_M.gguf"
export LLAMA_ARG_PREFILLER_STORAGE=ssd
export LLAMA_ARG_PREFILLER_CARVE_OUT=1
cd tools/server/tests
SLOW_TESTS=1 N_GPU_LAYERS=999 python3 -m pytest --noconftest -q -s unit/test_spec_methods.py
```

## Correctness and recovery

* Full [Inkling-2-Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) UD-IQ2_XXS decoder and UD-Q4_K_M prefiller. The 24 physical layers have 48 visits. On prompts of 513 and 12 tokens, all four combinations of source and buffer placement agreed on every generated token and the reported top-three log probabilities. Using UD-IQ2_XXS on both sides matched all 24 decoder-only token IDs. The largest selected-token log probability difference was 0.105. With CUDA fusion disabled, the reported probabilities matched exactly. The new split boundaries can change fusion decisions.
* For the mixed Inkling pair, the two 818.55 MiB slots came from decoder projections. The output head alone is about 235 MiB. The context reservation fell from 2,024 to 387 MiB on CUDA. Host context memory rose from 1,637 to 3,274 MiB for restoration. Paired `--fit-print` reported 15,121 MiB of host model memory with RAM and 234 MiB with SSD. Read these as allocation estimates. The server's general memory breakdown also counts mapped files, and page cache residency varies.
* Nsight Systems on a B200 recorded concurrent CUDA kernels during 65 of 168 layer uploads for RAM with dedicated slots and 52 of 168 for SSD with borrowed slots. The traces used Qwen3.5-0.8B and warm filesystem pages. The traces measure upload overlap. Physical disk concurrency was not measured.
* Qwen3.5-0.8B matched decoder-only output tokens and reported top-three log probabilities on three requests with all layers on GPU. Forcing decoder blocks onto CPU left only the separate head as donor. The borrowed and dedicated runs matched under that placement. CPU and CUDA prompt evaluation can produce different tokens.
* A Qwen3.5-4B follow-up restored 596 of 600 tokens. It processed the remaining four plus eight previous assistant tokens and three new ones. The generated tokens matched fresh generation, with a maximum selected-token log probability difference of 0.111. An SSE request returned eight token events.
* A fault-injection harness put a layer beyond the end of its shard. Processing returned `-3`, decoder bytes matched the original snapshot, and the next prompt succeeded after clearing sequence state. The same check rejected a second borrowing context. Changing only the prefiller's final norm changed first-token logits and preserved fixed-token decoder logits. The in-tree [architecture test](../../tests/test-llama-archs.cpp) also checks the converse by changing only the decoder norm.

## Test coverage and open items

* All 166 CPU cases passed in `test-llama-archs -s 42 -b CPU`. The targeted CUDA tests for Llama, Qwen3.5, Inkling-2 loop, Qwen2MoE and Mamba2 passed all 11 cases with and without BLAS. The parser and backend scheduler tests passed.
* On the B200, `test-backend-ops test -b CUDA0 -o MUL_MAT -p 'type_a=(q4_K|q6_K|nvfp4)' -j 4` passed 334 cases. The context test passed 13 cases and skipped eight on the CPU fixture. It passed 19 and skipped two on the CUDA Qwen3.5 fixture.
* Server checks covered an incompatible pair, an impossible memory target, a second slot and a projector URL. The final build repeated the 8,192-token NVFP4 test twice per mode after fit and error-handling changes. RAM took 1,102 and 1,103 ms. Warm SSD took 1,295 and 1,300 ms. These four checks are separate from the table.
* On the 5090, `--fit-print` estimated the paired CUDA model and context at 5,507 and 1,205 MiB, matching the runtime breakdown. The estimated host model footprint was 13,492 MiB for RAM and 397 MiB for SSD, excluding lazy data. For compute buffers, the estimate exceeded runtime by 320 MiB on CUDA and fell short by 160 MiB on the host. The decoder-only run showed the same differences. Leave headroom for estimation error and backend allocations.
* **The full CUDA architecture run is not green.** With no prefiller enabled, both this build and unmodified master aborted on the B200 in `gemma4`, `muse-glimmer`, `afmoe`, `minicpm5_moe`, `maion-coder`, `beam`, `limite` and `ricursive`. Excluding those eight architectures, all 167 remaining CUDA test cases passed on both builds with seed 42. The exclusions were command-line filters for this comparison. The suite itself still runs those cases.

Before wider use, evaluate held-out quality on the intended trained pairs and test additional architectures and backends. The server currently supports one causal text slot. The asynchronous path requires one CUDA device. Rebuild API clients because `llama_model_params` changed. The [plan](odp-integration-plan.md) lists the remaining exclusions and cache semantics.
