# Implementation Plan: Next-Concept Modeling (NCM) Inference Engine for .NET

This document presents a practical plan for building an inference engine based on the **Next-Concept Modeling (NCM)** paradigm in the .NET ecosystem — from verification of scientific artifacts, through a prototype of the multi-level generation loop, to memory optimization, benchmarks and production decision criteria.

---

## 1. Architectural Context

Unlike classical *Next-Token Prediction* (NTP) models, which generate responses autoregressively token by token, **Next-Concept Modeling** implements a two-step *coarse-to-fine* approach:

1. **Frozen multi-scale residual tokenizer (VQ-VAE):** encodes text into a hierarchy of discrete levels of increasing resolution ($\ell_1 < \ell_2 < \dots < \ell_K = L$).
2. **Shared Transformer (concept generator):** for each level $k \in \{1, \dots, K\}$ it predicts **in parallel** all codes $r_k$ based on the cumulative reconstruction of previous levels $\hat{z}^{(k-1)}$.
3. **Residual reconstruction and text decoder:** codes $r_k$ are mapped to vectors via codebooks $\mathcal{V}_k$ and reconstruction operators $R_k$, updating the state $\hat{z}^{(k)} = \hat{z}^{(k-1)} + R_k(e_k(r_k))$. After passing through all $K$ levels, the decoder turns $\hat{z}^{(K)}$ into final text tokens.

In .NET this means building a **multi-level inference engine** (*level-by-level parallel generator + detokenizer*), where the C# layer handles orchestration, batching, buffer management and streaming APIs, while heavy tensor operations are performed by an exported compute backend (e.g. ONNX Runtime or native libraries).

---

## 2. Deployment Phases

### Phase 0: Artifact and contract verification (1–2 days)
* **Goal:** confirm model requirements and separate the orchestration layer from the compute backend.
* **Tasks:**
  * Establish hierarchy parameters: number of levels $K$, individual level lengths $\ell_k$, codebook sizes $|\mathcal{V}_k|$ and the definition of reconstruction operators $R_k$.
  * Verify weight availability and the ability to export components (generator, codebooks/VQ, decoder) to a format runnable in .NET (e.g. ONNX / native runtime).
  * Define three independent contracts:
    * `IConceptGenerator` — parallel prediction of codes $r_k$ based on $\hat{z}^{(k-1)}$ and level identifier $k$.
    * `IResidualReconstruction` — *lookup* in codebook $\mathcal{V}_k$, application of operator $R_k$ and update of $\hat{z}^{(k)}$.
    * `ITextDecoder` — conversion of the final reconstruction $\hat{z}^{(K)}$ into a token/text sequence for length $L$.

### Phase 1: "Lean" level-loop prototype in .NET (3–5 days)
* **Goal:** launch the full end-to-end path with cancellation support (`CancellationToken`) and intermediate state previews.
* **Tasks:**
  * Integrate exported graphs into .NET via thin wrappers implementing the Phase 0 contracts.
  * Implement the level-by-level generation loop:
    1. Initialize $\hat{z}^{(0)} = 0$ (or the prompt conditioning state).
    2. Iterate for $k = 1 \dots K$: call `IConceptGenerator`, sample $\ell_k$ codes $r_k$ in parallel, update $\hat{z}^{(k)}$ via `IResidualReconstruction`.
    3. Call `ITextDecoder` for $\hat{z}^{(K)}$ and detokenize the result into text.
  * Design the streaming contract: alongside the target `IAsyncEnumerable<string>`, expose events/snapshots of intermediate states (`LevelDraft`), enabling a UI preview of coarse text versions before level $K$ is completed.

### Phase 2: Memory management, batching and scheduler (1–2 weeks)
* **Goal:** stable operation under concurrent load and optimal VRAM/RAM utilization.
* **Tasks:**
  * **Buffer separation:** instead of a single flat KV cache for individual tokens, allocate separate memory pools for cumulative reconstructions $\hat{z}^{(k-1)}$, code arrays $r_{1:K}$ and temporary decoder activations.
  * **Level-synchronous batching:** group requests in the queue by their current level $k$ (since $\ell_1 \ll L$), preventing different tensor shapes from being mixed in a single backend call.
  * **Length-$L$ bucketing:** reduce padding cost by assigning requests to fixed target-length buckets.

### Phase 3: Benchmarks and quality gates (3–5 days)
* **Goal:** objective measurement of performance gains over classical autoregressive models (NTP) and diffusion models (DLM).
* **NCM-specific metrics:**
  * **NFE (*Number of Function Evaluations*):** total number of generator calls (should be a small fraction of length $L$).
  * **TTFC (*Time to First Concept/Level*):** time to completion of the first coarse level $k=1$.
  * **Level-$K$ completion time:** total time from request submission to finished text.
  * **Execution time breakdown:** share of `IConceptGenerator` vs `IResidualReconstruction` (lookup + $R_k$) vs `ITextDecoder`.
* **Methodology:**
  * Tests across a matrix of different lengths $L$, with **p50, p95, p99** percentiles and peak VRAM/RAM usage.
  * Warm-up isolation (JIT, buffer allocation) and timestamp measurement via `Stopwatch.GetTimestamp()` and `System.Diagnostics.Metrics`.

### Phase 4: Ablation tests, quantization and "go / no-go" decision (3–5 days)
* **Goal:** assess deployment risk before production launch.
* **Tasks:**
  * **Separate per-component quantization:** check the impact of reduced precision independently for the generator (Transformer) and the frozen VQ/decoder — quantization errors in codebooks can significantly degrade reconstruction quality.
  * **Variable-length response analysis:** measure padding/bucketing overhead for typical length distributions in the target application.
  * **Production decision:** compare the quality-to-latency ratio (TTFC, total latency) and maintenance complexity against mature NTP engines (possibly with *speculative decoding*).

---

## 3. Sources and Literature

1. **Source paper on Next-Concept Modeling (NCM):**
   * Kumbong et al. (2026), *"Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation"*, arXiv:2610.14162.
   * Link: https://arxiv.org/abs/2610.14162
2. **Concept model context (LCM) — related approach:**
   * Barrault et al. / Meta FAIR (2024), *"Large Concept Models: Language Modeling in a Sentence Representation Space"*, arXiv:2412.08821.
   * Link: https://arxiv.org/abs/2412.08821
3. **.NET ecosystem tools and inference/benchmark documentation:**
   * Microsoft ONNX Runtime (running ONNX models in .NET): https://onnxruntime.ai/docs/get-started/with-csharp.html
   * BenchmarkDotNet (component micro-benchmarks in C#): https://benchmarkdotnet.org/
   * `System.Diagnostics.Metrics` (performance telemetry and counters): https://learn.microsoft.com/en-us/dotnet/core/diagnostics/metrics