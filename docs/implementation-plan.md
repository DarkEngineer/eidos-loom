# Implementation Plan: Next-Concept Modeling (NCM) Inference Engine for .NET

This document presents a practical plan for building an inference engine based on the **Next-Concept
Modeling (NCM)** paradigm in the .NET ecosystem — from verification of scientific artifacts, through
a prototype of the multi-level generation loop, to memory optimization, benchmarks and production
decision criteria.

---

## 1. Architectural Context

Unlike classical *Next-Token Prediction* (NTP) models, which generate responses autoregressively
token by token, **Next-Concept Modeling** implements a two-step *coarse-to-fine* approach:

1. **Frozen multi-scale residual tokenizer (VQ-VAE):** encodes text into a hierarchy of discrete
   levels of increasing resolution ($\ell_1 < \ell_2 < \dots < \ell_K = L$).
2. **Shared Transformer (concept generator):** for each level $k \in \{1, \dots, K\}$ it predicts
   **in parallel** all codes $r_k$ based on the cumulative reconstruction of previous levels
   $\hat{z}^{(k-1)}$.
3. **Residual reconstruction and text decoder:** codes $r_k$ are mapped to vectors via codebooks
   $\mathcal{V}_k$ and reconstruction operators $R_k$, updating the state
   $\hat{z}^{(k)} = \hat{z}^{(k-1)} + R_k(e_k(r_k))$. After passing through all $K$ levels, the
   decoder turns $\hat{z}^{(K)}$ into final text tokens.

In .NET this means building a **multi-level inference engine** (*level-by-level parallel generator +
detokenizer*), where the C# layer handles orchestration, batching, buffer management and streaming
APIs, while heavy tensor operations are performed by an exported compute backend (e.g. ONNX Runtime
or native libraries).

---

## 2. Deployment Phases

### Phase 0: Artifact and contract verification (1–2 days)
* **Goal:** confirm model requirements and separate the orchestration layer from the compute
  backend.
* **Tasks:**
  * Establish hierarchy parameters: number of levels $K$, individual level lengths $\ell_k$,
    codebook sizes $|\mathcal{V}_k|$ and the definition of reconstruction operators $R_k$.
  * Verify weight availability and the ability to export components (generator, codebooks/VQ,
    decoder) to a format runnable in .NET (e.g. ONNX / native runtime).
  * Define three independent contracts:
    * `IConceptGenerator` — parallel prediction of codes $r_k$ based on $\hat{z}^{(k-1)}$ and level
      identifier $k$.
    * `IResidualReconstruction` — *lookup* in codebook $\mathcal{V}_k$, application of operator
      $R_k$ and update of $\hat{z}^{(k)}$.
    * `ITextDecoder` — conversion of the final reconstruction $\hat{z}^{(K)}$ into a token/text
      sequence for length $L$.

### Phase 1: "Lean" level-loop prototype in .NET (3–5 days)
* **Goal:** launch the full end-to-end path with cancellation support (`CancellationToken`) and
  intermediate state previews.
* **Tasks:**
  * Integrate exported graphs into .NET via thin wrappers implementing the Phase 0 contracts.
  * Implement the level-by-level generation loop:
    1. Initialize $\hat{z}^{(0)} = 0$ (or the prompt conditioning state).
    2. Iterate for $k = 1 \dots K$: call `IConceptGenerator`, sample $\ell_k$ codes $r_k$ in
       parallel, update $\hat{z}^{(k)}$ via `IResidualReconstruction`.
    3. Call `ITextDecoder` for $\hat{z}^{(K)}$ and detokenize the result into text.
  * Design the streaming contract: alongside the target `IAsyncEnumerable<string>`, expose
    events/snapshots of intermediate states (`LevelDraft`), enabling a UI preview of coarse text
    versions before level $K$ is completed.

### Phase 2: Memory management, batching and scheduler (1–2 weeks)
* **Goal:** stable operation under concurrent load and optimal VRAM/RAM utilization.
* **Tasks:**
  * **Buffer separation:** instead of a single flat KV cache for individual tokens, allocate
    separate memory pools for cumulative reconstructions $\hat{z}^{(k-1)}$, code arrays $r_{1:K}$
    and temporary decoder activations.
  * **Level-synchronous batching:** group requests in the queue by their current level $k$ (since
    $\ell_1 \ll L$), preventing different tensor shapes from being mixed in a single backend call.
  * **Length-$L$ bucketing:** reduce padding cost by assigning requests to fixed target-length
    buckets.

### Phase 3: Benchmarks and quality gates (3–5 days)
* **Goal:** objective measurement of performance gains over classical autoregressive models (NTP)
  and diffusion models (DLM).
* **NCM-specific metrics:**
  * **NFE (*Number of Function Evaluations*):** total number of generator calls (should be a small
    fraction of length $L$).
  * **TTFC (*Time to First Concept/Level*):** time to completion of the first coarse level $k=1$.
  * **Level-$K$ completion time:** total time from request submission to finished text.
  * **Execution time breakdown:** share of `IConceptGenerator` vs `IResidualReconstruction` (lookup
    + $R_k$) vs `ITextDecoder`.
* **Methodology:**
  * Tests across a matrix of different lengths $L$, with **p50, p95, p99** percentiles and peak
    VRAM/RAM usage.
  * Warm-up isolation (JIT, buffer allocation) and timestamp measurement via
    `Stopwatch.GetTimestamp()` and `System.Diagnostics.Metrics`.

### Phase 4: Ablation tests, quantization and "go / no-go" decision (3–5 days)
* **Goal:** assess deployment risk before production launch.
* **Tasks:**
  * **Separate per-component quantization:** check the impact of reduced precision independently for
    the generator (Transformer) and the frozen VQ/decoder — quantization errors in codebooks can
    significantly degrade reconstruction quality.
  * **Variable-length response analysis:** measure padding/bucketing overhead for typical length
    distributions in the target application.
  * **Production decision:** compare the quality-to-latency ratio (TTFC, total latency) and
    maintenance complexity against mature NTP engines (possibly with *speculative decoding*).
* **Status (2026-12-26):** engine-side slice complete — variable-length overhead, mixed-batch
  fragmentation, structural NCM-vs-NTP NFE comparison and proposed go/no-go criteria in
  [`docs/ablations.md`](ablations.md). Quantization ablation, real NTP latency and quality gates
  require real weights (see Phase 5).
* **Status (2026-12-31):** quantization ablation measured (chunk Z, §5 of
  [`docs/ablations.md`](ablations.md)) — simulated int8/fp16 on the real
  checkpoint: fp16 and int8-per-channel generator decision-lossless (100%
  codes, exact grid), codebook sensitive as predicted (int8 VQ degrades
  6–7% of codes, grid survives), int8 decoder output-neutral. Remaining
  Phase 4 gates (real NTP latency, perplexity harness, peak VRAM) still open.

### Phase 5: Production backend — pure-managed NCM models (no external runtime dependencies)
* **Goal:** run real NCM checkpoints inside .NET with **zero external runtime dependencies**
  (decision 2026-12-26: no ONNX Runtime, no Python at runtime; ONNX remains a dev-time validation
  reference only).
* **Weight pipeline (dev-time only):** convert HF `.pt` checkpoints (torch zip) once via `tools/`
  scripts into a flat managed binary format (JSON manifest + raw float buffers); the converter is a
  repo tool, never a runtime requirement. First target: `sudoku/easy` (~162 MB — the smallest
  complete tokenizer+generator pair; unconditional generation, no dataset needed).
* **Managed transcription (TDD, validated against the Python reference):**
  1. **Tensor kernel layer** — matmul, LayerNorm/RMSNorm, softmax, GELU, Conv1d(k=3), linear/area
     interpolation, RoPE, argmax; unit-tested against numpy fixtures. BCL-only
     (`System.Numerics.Tensors`, spans).
  2. **Model layer** — `NextConceptTransformer` (8L×8H×512d, RoPE, block-diagonal attention,
     per-level heads, level-0 queries), `MultiscaleResidualVQ` (codebooks, upsample + Phi residual
     blend, `get_next_autoregressive_input`), VQ-VAE encoder/decoder.
  3. **Backend adapters** — `IConceptGenerator` / `IResidualReconstruction` / `ITextDecoder`
     implementations + greedy/soft-decision sampling + sudoku pre-tokenizer map.
  4. **Validation ladder** — ops vs numpy fixtures → per-level logits vs reference `generate()` →
     **exact code agreement** under greedy sampling → end-to-end grid equality; Python reference
     runs dev-time only.
* **GPU path (in progress, same constraint — pure managed; vendors: NVIDIA CUDA + AMD ROCm):**
  * **G1 (first):** CPU kernel layer with SIMD via `System.Numerics.Tensors` / hand-written
    `Span<T>` loops — the baseline every GPU kernel must beat. Shipped as the pure-managed backend.
  * **G2-device (DONE — chunk F):** vendor-neutral detection layer `src/EidosLoom.Gpu` —
    `GpuDetector` probes CUDA (`libcuda.so.1`/`nvcuda.dll`) then ROCm/HIP
    (`libamdhip64.so*`/`amdhip64.dll`) via `NativeLibrary` P/Invoke against user-installed runtimes;
    no bundled binaries, graceful CPU fallback (G1) with a human-readable reason when neither is
    present. Sample flag `--gpu-info` prints the decision.

    Verified live: RTX 3060 (CUDA) + Radeon iGPU (HIP, 12.1 GiB) on the dev Windows box; clean
    fallback on the GPU-less Linux host.
  * **G2-kernels (phases 1–3l DONE — chunks G + H + J + K + L + M + N + O + P + Q + R + S + T +
    U + V; CUDA
    verified on RTX 3060, ROCm on gfx1151):** The inventory showed the dev box has **no CUDA
    toolkit** (no cuBLAS/nvrtc/cudart — bare driver only), so the kernel path pivots to
    **hand-written PTX text** — source, not a binary — JIT-compiled by the user-installed driver via
    `cuModuleLoadDataEx`/`cuLaunchKernel`: zero toolkit dependency, fully compliant with the
    no-bundled-natives rule.

    **Phase 1 (chunk G) shipped:** `GpuComputeContext` / `GpuBuffer` / `GpuKernels.SgemmF32Nn`
    (naive row-major fp32, one thread per element — the correctness reference), per-call context
    re-binding (`cuCtxSetCurrent`) so concurrent sessions share one context safely, and JIT-log
    diagnostics (`CU_JIT_ERROR_LOG_BUFFER`/`CU_JIT_INFO_LOG_BUFFER`) that surface the driver
    compiler's exact complaint.

    **Phase 2a (chunk H)** adds `sgemm_f32_nn_tiled`: shared-memory tiled SGEMM — 32×32 block tiles,
    16×16 threads with 2×2 register micro-tiles, K stepped by 16, zero-filled boundary tiles (M/N/K
    need not be tile multiples); structure grounded in proven hand-written tiled-GEMM PTX before
    writing it.

    Verified on driver 621.47 / sm_86: 1024³ max diff 9.2E-05 vs CPU oracle at **1.77 TFLOP/s — 3×
    the naive kernel's 0.59 TFLOP/s** (steady state with the one-time JIT absorbed by warm-up; the
    earlier 10 GFLOP/s figure was JIT-dominated), 256³ both kernels ≈ 0.3 TFLOP/s; 14/14 GPU facts
    green on the Windows dev box.

    **Phase 2b (chunk J)** adds `sgemm_f32_nn_batched`: the tiled kernel with a grid-z batch index
    and strides derived in-kernel from M/N/K (parameter layout identical to the single GEMM) —
    `GpuKernels.SgemmF32NnBatched` for contiguous `[batch,M,K]`/`[batch,K,N]`/`[batch,M,N]` packing,
    the layout the engine's batched decode produces.

    Verified on driver 621.47: 1024³ ×4 max diff 9.2E-05 at **2.08 TFLOP/s** (vs 1.77 single-tiled),
    256³ ×4 at **1.55 TFLOP/s** vs 0.40 single-tiled — the batch dimension restores occupancy on
    small matrices, exactly the batched-decode regime. cuBLAS / custom CUDA C stays an optional
    later optimization.

    **Phase 3c (chunk M — DONE):** the AMD ROCm kernel path, verified on a real ROCm stack (llama
    LXC — Radeon 8060S / gfx1151 / HIP 7.17). Additive `RocmComputeContext` / `RocmBuffer` /
    `RocmKernels` beside the CUDA types (the frozen CUDA API is untouched): self-contained HIP
    source is compiled **at runtime via hiprtc** (`hiprtcCreateProgram` + `hiprtcCompileProgram`
    with **no options** — probed and chosen because it auto-targets the present GPU, while
    `--offload-arch=native` fails on this stack) and launched through the HIP module API
    (`hipModuleLoadData` / `hipModuleGetFunction` / `hipModuleLaunchKernel`), everything P/Invoked
    against the user-installed `libamdhip64.so*` / `libhiprtc.so*` — bare sonames first, then
    absolute `/opt/rocm/lib` fallbacks, so detection and compute both work with no `LD_LIBRARY_PATH`
    export. First kernel: HIP SGEMM (one thread per output element, same parameter layout as the
    CUDA naive kernel). Grounding rule applied: every signature was read from the installed
    `hiprtc.h` / `hip_runtime_api.h` / `driver_types.h`, never from memory.

    Verified: context creation + SGEMM 64×48×80 **max_abs_err 0.000E+000** vs the CPU oracle on
    gfx1151; suite **156/156** on the agent and **156/156** on llama (3 gated ROCm facts incl.
    concurrent-call determinism). The `hipDeviceAttribute_t` renumbering note stands: detection uses
    only the version-stable surface (hipInit / hipGetDeviceCount / hipDeviceGetName /
    hipMemGetInfo).

    **Phase 3d (chunk N — DONE):** ROCm decode-ladder kernel parity — the seven non-GEMM ops the
    CUDA path already had (LayerNorm, RmsNorm, row softmax, exact GELU, embedding gather, rotary
    position embedding, per-row argmax) re-implemented as self-contained HIP source and JIT-compiled
    by the same hiprtc path. Additive `RocmTensorOps` mirrors `GpuTensorOps` signature-for-signature
    with an **identical kernel-parameter byte layout** (device pointers as u64, then i32/f32 scalars
    at the same offsets), so both vendors read the same arguments from the same buffers;
    `RocmComputeContext` gains seven lazy function handles (JIT-on-first-use,
    `ExecutionAndPublication`, modules tracked for dispose). Reduction kernels reproduce the CUDA
    shared-memory tree reduction with every `__syncthreads()` parked at the reconvergence point (in
    HIP C this is just `if (tid < stride) {…} __syncthreads();`); GELU uses the compiler-provided
    `erff`, softmax `expf`, the norms `sqrtf`.

    Verified on gfx1151: **7/7 gated tensor-op facts** vs the managed
    `NormOps`/`ActivationOps`/`DenseOps`/`RopeOps` oracles, plus a standalone probe — LayerNorm
    4×512 max_abs_err **9.537E-007**, masked Softmax 4×180 **4.657E-009**, GELU **4.768E-007**,
    ArgMax first-max tie-break **exact** (`[3,3,3,3,3]`); suite **163/163** on the agent and
    **163/163** on llama. One HIP pitfall recorded: hiprtc's self-contained mode has no `<math.h>`,
    so the `INFINITY` *macro* is unavailable (the math *functions* are compiler-provided and fine) —
    negative infinity is expressed via its IEEE-754 bit pattern (0xff800000) through a union.

    **Phase 3e (chunk O — DONE):** ROCm Conv1dSame — the quant_resi Phi residual blend applied at
    every decode level ($(1-r)\,h + r\cdot\mathrm{Conv1dSame}(h)$, $r=0.5$), the most universal of
    the remaining ladder kernels. Additive `RocmConvOps` beside `RocmTensorOps` (the frozen CUDA API
    and the chunk-N surface stay untouched): the self-contained HIP kernel `conv1d_same_f32`
    (same-length convolution with zero padding $k/2$, torch `nn.Conv1d` weight layout `(outC, inC,
    k)`, packed `(length, channels)` row-major fp32) JIT-compiles through the same hiprtc path and
    launches one thread per output element `(position, channel)` with the **same i-then-j
    accumulation order as the CPU oracle**, so only FMA contraction can differ — the gate is a tight
    tolerance, not bitwise. The kernel size $k$ is inferred from the weight buffer exactly like the
    managed `ConvOps.Conv1dSame` (no explicit kernel-size argument), and a null bias buffer means no
    bias.

    Verified on gfx1151: one gated fact over four shapes — the real 89×256→256 k=3 Phi shape, an
    inC≠outC case, a k=5/pad=2 case, and a no-bias case — vs the managed oracle, plus a standalone
    probe on the Phi shape at **max_abs_err 6.104E-005** (FMA-contraction drift, well inside the
    1e-3 gate); suite **164/164** on the agent and **164/164** on llama.

    **Phase 3f (chunk P — DONE):** ROCm resample — the two operators that gate every coarse→fine
    level transition: lifting a level's soft embedding up to the canonical 89-length latent
    (`InterpolateLinear`) and bringing that latent back down to each level's length
    (`InterpolateArea`), always at 256 channels. Additive `RocmResampleOps` beside
    `RocmConvOps`/`RocmTensorOps` (the frozen CUDA API and the chunk-N/O surfaces stay untouched):
    the self-contained HIP kernels `interpolate_linear_f32` (torch `interpolate` mode=linear,
    align_corners=False — source coordinate `(d+0.5)*scale - 0.5` with `scale = fromLen/toLen`,
    clamped at both edges) and `interpolate_area_f32` (adaptive floor/ceil bins with a never-empty
    guard, 64-bit bin math) each launch one thread per output element `(position, channel)` and
    reproduce the CPU index arithmetic exactly. Linear interpolation is continuous in the source
    coordinate, so only FMA contraction can drift and even a ulp-level `src` difference moves the
    output by ~slope·ulp — never a row jump; area is integer bin math plus an identical sequential
    sum, so it is bitwise exact.

    Verified on gfx1151: two gated facts over eight shapes — the real level↔canonical 89↔37/50/67
    transitions at 256 channels, identity-length, and non-integer up/down ratios — vs the managed
    oracle, plus a standalone probe: **InterpolateLinear 37→89 max_abs_err 8.941E-007** and
    **InterpolateArea 89→37 bitwise exact (0.000E+000)**; suite **166/166** on the agent and
    **166/166** on llama. The live hiprtc compiler caught a paren bug in the area kernel's
    ceil-division that the agent (which never JITs HIP) could not — the third live-GPU-caught defect
    after the GELU scale and the `add.u64` operand width.

    **Phase 3g (chunk Q — DONE):** ROCm TN attention-score GEMM — additive
    `RocmGemmOps.MatMulTransposedBF32` beside `RocmConvOps`/`RocmResampleOps`/`RocmTensorOps`
    (frozen CUDA + chunk-N/O/P surfaces untouched): the transposed-B matrix multiply c (m,n) with
    c[i,j] = dot(a row i, b row j), a (m,k) and b (n,k) row-major fp32 — one shape that is BOTH the
    attention-score pattern (q @ k^T at head_dim 64) AND the Linear pattern (y = x @ W^T with the
    torch weight stored [out_features, in_features]), the most-used GEMM in the decode ladder.
    Self-contained HIP kernel `matmul_transposed_b_f32` (one thread per output element (i,j),
    sequential dot over k) JITs via the same hiprtc path; the parameter layout is device pointers
    a/b/c as u64 then m/k/n as i32. The managed oracle accumulates with an 8-lane
    `Vector.FusedMultiplyAdd` dot, so the sequential in-kernel dot differs only by FMA rounding (a
    wrong index or shape would be O(1), not ulp-level) — gated at 1e-3, not bitwise. 1 gated fact
    over 4 shapes: square attention scores at real lengths (89 and 37, head_dim 64), a Linear-style
    non-square shape, and a k=100 case that exercises the oracle's scalar tail.

    Verified on gfx1151: standalone probe on the attention shape **max_abs_err 9.537E-006** (FMA
    drift, well inside the gate); suite **167/167** on both the agent and llama.

    **Phase 3h (chunk R — DONE):** the learned level-0 upsampler ConvTranspose1dStrided (maps the
    single level-0 query — length 1 — up to the full 89-token context with k = stride = 89 and a
    learned bias; outLength = (inLength-1)*stride + k, torch nn.ConvTranspose1d weight layout (inC,
    outC, k)) lands as the ROCm kernel conv_transpose1d_strided_f32 in a NEW additive type
    RocmConvTransposeOps beside the frozen RocmConvOps — one thread per output element (position,
    channel) gathering every (input position i, tap j = p - i*stride) in [0, k) and accumulating
    over the input channels in the oracle's exact i-then-c order, so only FMA contraction differs
    (gated 1e-3, not bitwise); parameter layout device pointers x/w/bias/y as u64 then
    inLength/inC/stride/outC/k/outLength as i32. 1 gated fact over 4 shapes (the real 1->89 @ 256ch
    upsampler, an overlapping k>stride case, a no-bias case, and an inC != outC case);

    verified on gfx1151: standalone probe on the real upsampler shape **max_abs_err 1.907E-005**
    (FMA drift, ~50x inside the gate); suite **168/168** on both the agent and llama.

    Remaining AMD work: tiled GEMM and the conv-strided parity op via the same hiprtc pattern, then
    the ROCm-backed decode adapter.
  * **G3 (phases 1–3l DONE — chunks I + J + K + L + S + T + U + V):**

    Batched generation on the managed backend (chunk I) —
    `NextConceptTransformer.EmbedPrefixBatched`/`DecodeLevelBatched` flatten N same-shape sequences
    into row-wise GEMMs that are bitwise identical to per-context decodes (attention runs per
    (sequence, head) pair; rope/mask built once per wave), `ManagedConceptGenerator` implements
    `ILevelBatchedGenerator`, and `ManagedResidualReconstruction` normalizes the scheduler's
    bucket-shaped state to the model's canonical `[L×C]` latent (plus a pooled `UpdatePooled`
    override).

    Verified: 11 new facts incl. an end-to-end `LevelSyncScheduler` run reproducing the reference
    grid through batched waves (`BatchCalls == LevelCount`, `IndividualCalls == 0`); suite 144/144
    on the agent, 144/144 on the dev box.

    **Phase 2 (chunk J — DONE):** strided-batched GPU GEMM (`sgemm_f32_nn_batched`, grid-z batch
    index, strides derived in-kernel) so the batched waves run on the RTX 3060 — 2 batched facts
    (batch=3 not-tile-aligned + batch=1 z-index guard) plus a selftest batched line; suite 146/146
    on the agent, 7/7 GPU kernel facts + selftest PASS on the dev box; batched ×4: **2.08 TFLOP/s @
    1024³, 1.55 TFLOP/s @ 256³** (vs 0.40 single-tiled — occupancy restored).

    **Phase 3a (chunk K — DONE):** the decode ladder's non-GEMM kernels as hand-written PTX —
    `GpuTensorOps.LayerNormF32`/`RmsNormF32`/`SoftmaxRowsF32`/`GeluF32` (block-per-row shared-memory
    tree reduction with the barrier parked at the reconvergence point so idle threads still reach
    it; elementwise GELU via the Abramowitz-Stegun 7.1.26 erf), mirroring the managed
    `NormOps`/`ActivationOps` semantics with a null-affine convention; the frozen `GpuKernels` SGEMM
    API is untouched (additive only).

    Four detection-gated facts vs the managed oracles (tolerance 1e-2 for tree-vs-sequential
    reduction drift); suite 150/150 on the agent, **11/11 GPU kernel facts on the dev box** — all
    four kernels JIT clean on driver 621.47 and match within 1e-2. The live GPU earned its keep:
    GELU first ran ~8e-2 off because the PTX fed `|x|` into the erf instead of `|x|·(1/√2)`, caught
    and fixed (`e1614ff`).

    **Phase 3b (chunk L — DONE):** the decode ladder's remaining non-GEMM pointwise/reduction ops as
    hand-written PTX on the additive `GpuTensorOps` surface — `EmbeddingF32` (code/token gather),
    `RopeApplyF32` (split-half rotary rotation; cos/sin tables built CPU-side via the
    torch-validated `RopeOps.BuildTables` and uploaded, kernel applies the rotation), and
    `ArgMaxRowsF32` (per-row first-max index, ties to the smaller index) — each one block per row
    (grid = rows, threads stride the row so no div/rem), argmax reusing the chunk-K shared
    `(value,index)` tree reduction with the barrier at the reconvergence point. int32 token ids /
    indices ride the float-span `GpuBuffer` through a bit-cast (its memcpy is byte-level, so no API
    change); the frozen SGEMM and chunk-K APIs stay untouched (additive only).

    Three detection-gated facts vs the managed oracles (embedding bitwise-exact, rope 1e-2, argmax
    exact index incl. a planted tie); suite **153/153** on the agent, **14/14 GPU kernel facts on
    the dev box**. The live GPU caught one more operand-width bug — `add.u64` had been fed 32-bit
    byte offsets, fixed by computing offsets with `mul.wide.u32` (64-bit result; `c7347b8`) — after
    which all three JIT clean on driver 621.47 and match.

    **Phase 3i (chunk S — DONE):** the CUDA ports of the decode ladder's conv1d-same and both
    resample operators — `conv1d_same_f32` (the quant_resi Phi blend; device pointers x/w/bias/y
    then length/inC/outC/k) and `interpolate_linear_f32`/`interpolate_area_f32` (device pointers x/y
    then fromLen/toLen/channels) — as hand-written PTX in the new additive types
    `GpuConvOps`/`GpuResampleOps` beside the frozen `GpuKernels`/`GpuTensorOps`, with three new lazy
    function handles on `GpuComputeContext`. The kernels mirror the HIP bodies' thread mapping and
    accumulation order exactly (one thread per output element; `div.u32`/`rem.u32` for the output
    index; 64-bit bin arithmetic for the area averages) so only FMA contraction can differ, and the
    parameter byte layouts are identical to the ROCm path.

    Three detection-gated facts (conv 1e-3, resample 1e-4) over the real decode shapes no-op cleanly
    off-device; suite **171/171** on the agent — the live CUDA verification landed on the RTX 3060
    (driver 621.47): all three PTX kernels JIT clean and match the managed oracle via the standalone
    probe (conv1d_same max_abs_err **4.578E-05**, interpolate_linear **8.941E-07**, interpolate_area
    **0.0** bit-exact) — tracking the ROCm ports closely (linear+area identical to ROCm; conv on par
    with its 6.104E-05).

    **Phase 3j (chunk T — DONE):** the CUDA port of the transposed-B GEMM —
    `GpuGemmOps.MatMulTransposedBF32` (`matmul_transposed_b_f32`), the NVIDIA counterpart to ROCm
    chunk Q: c[i,j] = dot(a row i, b row j), which is BOTH the attention-score pattern (q @ k^T at
    head_dim 64) AND the Linear pattern (y = x @ W^T, torch weight [out,in]) — the most-used GEMM in
    the decode ladder. New additive type beside the frozen
    `GpuKernels`/`GpuConvOps`/`GpuResampleOps`/`GpuTensorOps` (one new lazy handle on
    `GpuComputeContext`); the hand-written PTX mirrors the HIP body exactly (one thread per output
    element via `div.u32`/`rem.u32`, sequential length-k dot with `fma.rn.f32`) with the identical
    parameter byte layout (a/b/c u64 + m/k/n i32), so only FMA contraction can differ from the
    managed 8-lane Vector-FMA oracle (gated 1e-3, not bitwise). 1 detection-gated fact over 4 shapes
    (square attention 89/37 @ head_dim 64, Linear-style non-square, k=100 scalar tail) no-ops
    cleanly off-device; suite **172/172** on the agent.

    LIVE-VERIFIED on the RTX 3060 (driver 621.47): JIT clean first try, probe max_abs_err
    **7.629E-006** on the attention shape (89x64@89) — ROCm chunk Q measured 9.537E-006 on the same
    shape, the same FMA-contraction drift pattern; the chunk S numbers reproduced unchanged (conv
    4.578E-005, linear 8.941E-007, area 0.0 bit-exact).

    **Phase 3k (chunk U — DONE):** the CUDA port of the learned level-0 upsampler —
    `GpuConvTransposeOps.ConvTranspose1dStridedF32` (`conv_transpose1d_strided_f32`), the
    NVIDIA counterpart to ROCm chunk R: x (inLength, inC) -> y (outLength, outC) with
    outLength = (inLength-1)*stride + k, torch nn.ConvTranspose1d weight layout (inC,
    outC, k), a null bias buffer means no bias. New additive type beside the frozen
    `GpuKernels`/`GpuConvOps`/`GpuResampleOps`/`GpuGemmOps`/`GpuTensorOps` (one new lazy
    handle on `GpuComputeContext`); the hand-written PTX mirrors the HIP body exactly —
    one thread per output element (position, channel) gathering every (input position i,
    tap j = p - i*stride) in [0, k), the tap skip done with the wrapping-u32 unsigned
    check (`sub.u32` + one `setp.lt.u32`), i-then-c accumulation with `fma.rn.f32` —
    with the identical parameter byte layout (x/w/bias/y as u64, then inLength/inC/
    stride/outC/k/outLength as i32), so only FMA contraction can differ from the managed
    oracle (gated 1e-3, not bitwise). 1 detection-gated fact over 4 shapes (the real
    1->89 @ 256ch upsampler, an overlapping k>stride case, a no-bias case, an inC !=
    outC case) no-ops cleanly off-device; suite **173/173** on the agent.

    LIVE-VERIFIED on the RTX 3060 (driver 621.47): JIT clean, probe max_abs_err
    **1.526E-005** on the real upsampler shape (1 -> 89, k = stride = 89, 256 channels,
    learned bias) — ROCm chunk R measured 1.907E-005 on the same shape, the same
    FMA-contraction drift pattern; the chunk S/T probe numbers reproduced unchanged (conv
    4.578E-005, linear 8.941E-007, area 0.0 bit-exact, TN-GEMM 7.629E-006).

    **Phase 3l (chunk V — DONE):** the CUDA conv-strided port closes the kernel gap —
    `GpuConvStridedOps.Conv1dStridedF32` (`conv1d_strided_f32`), the learned level-0
    downsampler ConvOps.Conv1dStrided (89 -> 1 with k = stride = 89 in coarse-to-fine
    models with cf > 1; the cf = 1 sudoku/easy model skips it). New additive type beside
    the frozen `GpuKernels`/`GpuConvOps`/`GpuResampleOps`/`GpuGemmOps`/
    `GpuConvTransposeOps`/`GpuTensorOps` (one new lazy handle `ConvStridedFunction` on
    `GpuComputeContext`); the parameter contract extends Conv1dSame's (pointers x/w/bias/y
    as u64, then length/inC/outC/k as i32) with stride and outLength appended (56 B,
    offsets[10]) — CUDA defines the layout here because ROCm has no conv-strided yet; a
    future `RocmConvStridedOps` mirrors it byte for byte. The hand-written PTX mirrors the
    oracle exactly — one thread per output element (position, channel), basePos =
    p*stride, the oracle's i-then-j accumulation (x[(basePos+j)*inC+i] * w[(o*inC+i)*k+j],
    `fma.rn.f32`) — and needs no bounds-check branch because every index is in range by
    construction (no padding, no overlap past the input); only FMA contraction can differ
    from the managed oracle (gated 1e-3, not bitwise). 1 detection-gated fact over 4 shapes
    (the real 89->1 @ 256ch downsampler, an overlapping stride<k case, a no-bias case, a
    stride-1 case) no-ops cleanly off-device; suite **174/174** on the agent.

    LIVE-VERIFIED on the RTX 3060 (driver 621.47): JIT clean first try, probe
    max_abs_err **9.766E-004** on the real downsampler shape (89 -> 1, k = stride = 89,
    256 channels, learned bias) — the tightest margin in the kernel suite (gate 1e-3, held
    by 2.3%) because each output accumulates 22,784 products (~256 channels x 89 taps)
    into one fp32 accumulator of magnitude ~5,700; the relative error 1.7E-007 is
    essentially fp32 eps — accumulation drift, not a kernel defect. The chunk S/T/U probe
    numbers reproduced unchanged (conv 4.578E-005, linear 8.941E-007, area 0.0 bit-exact,
    TN-GEMM 7.629E-006, conv-transpose 1.526E-005).

    Remaining before a full GPU *decode*: the GPU-backed generator adapter reproducing
    logits/codes/grid — every kernel the ladder needs has now shipped on CUDA (conv1d-same
    and resample in chunk S, the TN-GEMM in chunk T, conv-transpose in chunk U,
    conv-strided in chunk V; the ROCm counterparts in chunks O/P/Q/R, with the ROCm
    conv-strided and tiled GEMM still pending on the AMD side).

    **Phase 3m (chunk W — DONE):** the GPU-backed decode adapter — the G3
    backend proper — ships, closing the item Phase 3l listed as remaining. New
    project `EidosLoom.Backends.Gpu` (references `EidosLoom.Gpu` +
    `EidosLoom.Model`) with `GpuDecodeAdapter.Generate`: the device mirror of
    NextConceptTransformer.Generate — prefix embedding gather + wte projection,
    the learned level-0 upsampler, per-level Phi blend / area downsample / wte
    projection / 8-block transformer / head, soft codebook feedback and
    trajectory snapshots, every managed op mapped onto a shipped kernel (Linear
    -> TN-GEMM + bias-add; MatMul -> naive SGEMM, k-ascending like the oracle;
    the rest -> the shipped norm/rope/softmax/GELU/argmax/conv/resample
    kernels). Six new glue kernels close the ladder gap — additive types
    `GpuElementwiseOps` + `GpuCopyOps` beside the frozen surfaces, one new lazy
    handle each on `GpuComputeContext`: `bias_add_f32` (the Linear tail, 32 B
    params), `scale_f32` (soft-embedding temperature; 1/T exact for T = 4, 24 B),
    `affine2_f32` (ONE kernel for the residual add (1,1), the Phi blend (0.5,
    0.5) and the score scale+mask (0.125, 1) — the exact power-of-two constants
    make both multiplies exact, so the fma chain rounds once and matches the
    managed oracles bitwise; 36 B), `head_gather_f32`/`head_scatter_f32`
    (per-head QKV column slices in/out of the fused Qkv/AttnOut buffers, 32 B)
    and `copy_block_f32` (sequence assembly, head-row extraction, trajectory
    snapshots, 32 B). Per-level rope tables, additive masks and level-embedding
    rows are precomputed host-side in the constructor; Generate allocates all
    scratch per call, so many concurrent sessions share one adapter safely.
    Suite **181/181** on the agent; 7 new detection-gated facts (3 elementwise +
    3 copy + 1 adapter).

    LIVE-VERIFIED on the RTX 3060 (driver 621.47): all six glue kernels JIT
    clean and match their oracles — the bias/scale/affine facts gate
    effectively-exact (1e-6) and the copy facts are pure copies. One test-side
    defect surfaced and was fixed: the affine mask case compares -inf legs, and
    the naive abs-difference computed NaN for matching infinities — the kernel
    was correct from the start; `AssertNear` now treats matching ±inf as equal.
    The decode-adapter fact gates on the local checkpoint (codes exact, logits
    <= 1e-3, zhats <= 1e-2, reference grid decoded through the managed VQ-VAE
    from the GPU run's own final latent). The checkpoint (~162 MB, generator +
    tokenizer safetensors) was then transferred to the CUDA box over the LAN
    (SHA-1 verified on both sides) and the FULL ladder verified live: the
    adapter fact passed in 1 s on the RTX 3060 against the managed reference —
    codes exact, logits and zhats inside their gates, reference grid out of the
    GPU run's own final latent. The G3 backend is device-complete.

* **Phase 3n — ROCm/HIP glue kernels (chunk X).** The decode-ladder glue ops got
  their AMD path: `bias_add`, `scale`, `affine2` (fmaf chain — bitwise with the
  power-of-two constants), `head_gather`, `head_scatter` and `copy_block` as
  self-contained hiprtc sources mirroring the CUDA PTX bodies exactly (same tid
  mapping, same single-rounding blend). New additive types `RocmElementwiseOps`
  / `RocmCopyOps` beside the frozen surfaces; `RocmComputeContext` gained six
  lazy kernel handles (+36/0 additive, diff-verified). Six new parity facts
  (suite 187/187 on the agent — the ROCm facts no-op there: no ROCm userspace).
  Device-verified on the llama LXC (gfx1151, HIP 7.17): all 24 ROCm facts pass.
  The first llama run surfaced a test-side allocator artifact — the copy tests
  compared the full dst buffer while the kernels only write their defined
  regions, and fresh AMD allocations are not zeroed (the CUDA ones happened to
  be); the tests now zero-fill dst (ROCm + CUDA). The ROCm decode adapter can
  now use the full ladder kernel set on AMD.

* **Phase 3o — ROCm decode adapter (chunk Y).** The AMD counterpart of the chunk-W
  CUDA adapter: `RocmDecodeAdapter` mirrors `GpuDecodeAdapter` op for op onto the
  Rocm* kernel types (same ladder, same order, same constants, same per-call
  scratch layout; shared `NcmGenerationResult`). The full 12-level ladder ran on
  gfx1151: codes exact, logits and zhats inside the same gates as CUDA, reference
  grid out of the GPU run's own final latent — 2 s for the ladder itself. Suite
  188/188 on the agent (the ROCm adapter fact no-ops there) and **188/188 on
  llama** — the first full NCM generation verified on AMD hardware, with the
  checkpoint (SHA-1-verified transfer) now living on the LXC as well. Both GPU
  decode paths are device-complete.

* **Phase 3p — tiled GEMM on the CUDA decode path (chunk AA).** Measured ground
  truth first (adaptprobe, RTX 3060 Laptop): the naive one-thread-per-element
  GEMM runs at ~0.11 TFLOP/s — ~1% of fp32 peak, issue-bound — and GEMMs are
  ~86% of the 836 ms full-ladder wall; the earlier "[1 s]" adapter fact was real
  (78 GFLOP at ~0.09 TFLOP/s — a GF/TF misread had made it look impossible).
  New PTX kernel `matmul_transposed_b_f32_tiled`: 32x32 shared-memory tiles,
  2x2 register sub-tiles, K step 16 — a structural mirror of the proven
  `sgemm_f32_nn_tiled` with the single semantic change of the B-load address
  (b is [n, k]). New additive type `GpuGemmTiledOps` (frozen `GpuGemmOps`
  untouched); one lazy handle on `GpuComputeContext`; the adapter's nine TN GEMM
  call sites plus the attention pv GEMM (NN, measured neutral at n=64, kept for
  uniformity) now run tiled. Device-verified on the RTX 3060: kernel-vs-managed
  parity over 8 shapes including non-tile-aligned boundaries, adapter regression
  exact (codes, logits, zhats, committed grid), **ladder 836 -> 206 ms (4.05x)**,
  **QKV GEMM 1.844 -> 0.142 ms (13x, 0.11 -> 1.44 TFLOP/s)**. Suite 196/196 on
  the agent (the tiled fact no-ops there: no CUDA). Numbers and caveats in
  [`docs/benchmarks.md`](benchmarks.md).
* **Phase 3q — fused attention prep on the CUDA decode path (chunk AB-1).**
  Measure first: the adaptprobe breakdown showed the post-tiled ladder is
  launch-bound — 13.25 µs effective host cost per launch x 10,693 launches
  per generation = ~142 ms of host overhead = 69% of the 206 ms wall, with
  the per-head attention loop (12 launches/head x 8 heads x 96 layer
  instances) accounting for 86% of all launches. The fp16 hypothesis
  (chunk-Z mandate) was dropped before building: fp16 cannot reduce launch
  or instruction count. New PTX kernel `qkv_prep_f32` collapses the per-head
  QKV prep (3 gathers + 2 RMSNorms + 2 ropes = 7 launches/head, 56/layer)
  into ONE launch — one thread per (row, head), mirroring the shipped
  rmsnorm_f32 and rope_apply math exactly, head-major (nh, t, hd) outputs.
  New additive type `GpuAttentionPrepOps` + non-owning
  `GpuBuffer.ViewAtByteOffset` views feed the per-head scores/pv GEMMs
  contiguous (t, hd) operands (frozen surfaces untouched); one lazy handle
  on `GpuComputeContext`. Adapter restructure: per-layer attention
  108 -> 53 launches, ladder total 10,693 -> 5,413 (-49%). Device-verified
  on the RTX 3060: kernel-vs-managed oracle parity over 3 shapes x q/k/v,
  adapter regression exact (codes, logits, zhats, committed grid),
  **ladder 206 -> 155 ms (median of 3; 5.4x cumulative from 836)**. Suite
  197/197 on the agent (the prep fact no-ops there: no CUDA). Numbers and
  caveats in [`docs/benchmarks.md`](benchmarks.md). Next: AB-2 (batched
  scores/pv GEMMs + batched mask/softmax + fused scatter -> ~3,000 launches,
  predicted ~115-130 ms).
* **Phase 3r — batched attention on the CUDA decode path (chunk AB-2).**
  AB-1's measurement left the ladder launch-bound: 5,413 launches at the
  13.25 µs effective host cost = ~72 ms of overhead inside the 155 ms wall.
  Chunk AB-2 batches the remaining per-head attention loop instead of
  shrinking it per head. New PTX kernel `sgemm_f32_tn_batched` (the chunk-AA
  tiled TN GEMM plus a grid-z batch index, strides derived in-kernel from
  m/n/k, byte-identical parameter layout) runs all nh heads' scores GEMMs in
  ONE launch; the pv GEMM reuses the existing `sgemm_f32_nn_batched`; the
  (t, t) attention mask is tiled nh times vertically at upload so the
  mask+scale affine and softmax each run as ONE call over all nh*t rows;
  new PTX kernel `head_scatter_all_f32` interleaves the head-major pv output
  into the (t, g) attention buffer in ONE launch. New additive ops:
  `GpuGemmTiledOps.MatMulTransposedBF32TiledBatched` and
  `GpuAttentionPrepOps.HeadScatterAllF32` (frozen surfaces untouched);
  head-major `ScoresAll`/`ProbsAll`/`VOutAll` scratch replaces the
  single-head buffers. Per-layer attention 53 -> 19 launches, ladder total
  5,413 -> 2,053 (-62%), matching the -35/layer x 96 launch model exactly.
  Device-verified on the RTX 3060: batched TN GEMM vs per-head managed
  oracle over 3 shapes, fused scatter bit-exact vs host index copy, adapter
  regression exact (codes, logits, zhats, committed grid), **ladder
  155 -> 124 ms (median of 3; 6.7x cumulative from 836)**. Suite 199/199 on
  the agent. At ~27 ms estimated host overhead inside a 124 ms wall the
  ladder is close to kernel-bound again; the next lever is GEMM throughput
  (tensor cores / larger tiles), not launch count. Numbers and caveats in
  [`docs/benchmarks.md`](benchmarks.md).
* **Phase 3s — GEMM throughput probe + double-buffered TN GEMM A/B (chunks AC-0/AC-1).**
  AC-0 instrumented the adaptprobe with a per-shape GEMM breakdown (every
  RunBlocks GEMM shape at its exact ladder size, shipped kernels, 100 iters
  per shape): **GEMM = 57 ms of a 127 ms wall (45%)**; mlp + fc + qkv carry
  84% of it at 1.0-1.75 TF/s (10-15% of fp32 peak); host launch overhead
  re-measured at 9.82 µs/launch = 20 ms (15%). AC-1 tested the first
  hypothesis — global-memory latency — with a double-buffered TN GEMM
  (`matmul_transposed_b_f32_tiled_db`: two shared-tile pairs, ONE barrier
  per K tile, loads of tile kt+16 overlap the compute of tile kt; output
  **bitwise identical** to the single kernel, asserted by test and
  device-verified on the RTX 3060). **A/B verdict: 49 ms vs 49 ms (1.01x) —
  neutral; the latency hypothesis is falsified.** At these shapes the
  kernel is issue/occupancy-bound: the inner loop does 4 shared loads per 4
  FMAs, so the fp32 headroom lives in the instruction mix, not in load
  latency. The db kernel ships as a verified additive op
  (`GpuGemmTiledOps.MatMulTransposedBF32TiledDb`); **no adapter swap**.
  AC-2 candidates: wider register tiling (safe, moderate) or tf32 tensor
  cores (large win, decision-level quality gates per the chunk-Z precedent).
  Numbers and caveats in [`docs/benchmarks.md`](benchmarks.md).
* **Phase 3s — wider-register-tile TN GEMM (chunk AC-2).**
  AC-1 falsified latency and pointed at the instruction mix (4 shared loads
  per 4 FMAs). The w4 kernel (`matmul_transposed_b_f32_tiled_w4`) keeps the
  32×32 block tile, grid and parameter contract but runs 64 threads (8×8)
  each computing a 4×4 register sub-tile: 8 shared loads + 16 FMAs per k
  (2 FMAs per load). tileA padded to stride 17 (bank-conflict-free A reads);
  tileB keeps stride 32 (broadcast reads). Accumulation order matches the
  single kernel, so the output is **bitwise identical** — asserted by
  `SequenceEqual` on 8 shapes plus the oracle gate. Two kernel defects
  (float-unit shared stores; a store base that lost its row term) were found
  by the device loop and localized with probe diagnostics (diff histogram +
  structured-input cases); fixed and device-verified: 0/199,680 diffs vs the
  single kernel, 4/4 GemmTiled facts. **A/B verdict: 49 ms vs 41 ms (1.20x
  median of 3)** on qkv+fc+mlp. The four per-layer TN GEMMs (qkv/cproj/fc/
  mlp proj) now use w4; cold sites (embeddings, head) stay single.
  Ladder: 124 ms → 116 ms (median of 3). Numbers and caveats in
  [`docs/benchmarks.md`](benchmarks.md).
  * **G4 (optional):** quantized kernels (int8/fp16) feeding the Phase 4 per-component quantization
    ablation.
* **Go/no-go:** criteria table in [`docs/ablations.md`](ablations.md) §3, measured with this
  backend.

---

## 3. Sources and Literature

1. **Source paper on Next-Concept Modeling (NCM):**
   * Kumbong et al. (2026), *"Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text
     Generation"*, arXiv:2610.14162.
   * Link: https://arxiv.org/abs/2610.14162
2. **Concept model context (LCM) — related approach:**
   * Barrault et al. / Meta FAIR (2024), *"Large Concept Models: Language Modeling in a Sentence
     Representation Space"*, arXiv:2412.08821.
   * Link: https://arxiv.org/abs/2412.08821
3. **.NET ecosystem tools and inference/benchmark documentation:**
   * Microsoft ONNX Runtime (running ONNX models in .NET):
     https://onnxruntime.ai/docs/get-started/with-csharp.html
   * BenchmarkDotNet (component micro-benchmarks in C#): https://benchmarkdotnet.org/
   * `System.Diagnostics.Metrics` (performance telemetry and counters):
     https://learn.microsoft.com/en-us/dotnet/core/diagnostics/metrics