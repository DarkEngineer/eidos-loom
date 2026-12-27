# Eidos Loom

**A Next-Concept Modeling (NCM) inference engine for .NET** — an alternative to autoregressive next-token prediction: the model generates a *hierarchy of concept codes* from coarse to fine, and all codes within a level are generated **in parallel** (one forward pass per level).

Implementation of the NCM deployment plan (Phases 0–5) — document in [`docs/implementation-plan.md`](docs/implementation-plan.md).

## What is NCM?

Next-Concept Modeling (Kumbong et al., 2026) is a two-step *coarse-to-fine* framework:

1. **Frozen multi-scale residual tokenizer (VQ-VAE)** — encodes text into a hierarchy of K levels of discrete codes: ℓ₁ < ℓ₂ < … < ℓ_K = L, where each level k has a codebook V_k of size |V_k|.
2. **Shared Transformer (concept generator)** — for each level k it predicts **in parallel** all ℓ_k codes, conditioned on the cumulative reconstruction of previous levels ẑ⁽ᵏ⁻¹⁾.
3. **Residual reconstruction and text decoder** — ẑ⁽ᵏ⁾ = ẑ⁽ᵏ⁻¹⁾ + R_k(e_k(r_k)), where operator R_k maps selected codebook vectors (ℓ_k × d) to a length-L contribution. The decoder maps ẑ⁽ᴷ⁾ to a sequence of L tokens.

Per the paper: 21× faster than the strongest diffusion baseline on LM1B, 10× on OpenWebText, 31× on XSum — with better generative perplexity.

## Phase 0 — verification results (2026-12-25)

| Artifact | Status |
|---|---|
| Paper [arXiv:2610.14162](https://arxiv.org/abs/2610.14162) | ✅ Verified (v1, 2026-10-09; Kumbong, Khare, Mlauzi, Woen, Ding, Buchanan, Arora, Mirhoseini, Ré) |
| Reference code | ✅ Public — [HazyResearch/ncm](https://github.com/HazyResearch/ncm) (PyTorch) |
| Weights | ✅ Public — [hazyresearch/ncm-checkpoints](https://huggingface.co/collections/hazyresearch/ncm) (XSum, WMT14, Sudoku ×3, LM1B ×3, TinyStories, OWT) |
| Reference parameters (TinyStories) | K=12, ℓ=[1,8,16,24,32,40,52,64,76,92,108,128], \|V_k\|=4096, d=384, L=128, BPE 8192 |

Important architectural detail from the paper (§3.3): the decoder maps **any** reconstruction ẑ⁽ᵏ⁾ to token distributions (nested-dropout training teaches it partial reconstructions) — intermediate level previews (`LevelDraft`) are therefore a first-class scenario, not a workaround.

## Status: engine Phases 0–4 complete · Phase 5 (pure-managed production backend) in progress

- **Contracts** (`src/EidosLoom.Engine/Contracts/`): `IConceptGenerator`, `ILevelBatchedGenerator`, `IResidualReconstruction`, `ITextDecoder` — the orchestration layer is separated from the compute backend.
- **Config** (`Model/NcmModelConfig`): K, ℓ_k, |V_k|, d with full validation (ℓ strictly increasing, sizes positive).
- **Level loop** (`Core/LevelwiseGenerator`): ẑ⁽⁰⁾ = 0 → k = 1..K → codes → ẑ⁽ᵏ⁾ → preview/decoding. `CancellationToken` support, `IAsyncEnumerable<GenerationEvent>` streaming with `LevelDraft` snapshots, and NFE/TTFC/time-breakdown metrics.
- **Simulated backend** (`Backends/Simulated/`): deterministic reference for end-to-end runs without weights (tests + demo).
- **Phase 2 — memory & batching** (`Buffers/`, `Scheduling/`): `BufferPool<T>` (length-keyed, metrics, thread-safe), `LengthBuckets` (fixed target-length ladder), `LevelSyncScheduler` (level-synchronous waves grouped by bucket × level, one batched backend call per chunk via `ILevelBatchedGenerator`, pooled state buffers with a leak-free lifecycle, output trimming to the requested length), pooled reconstruction (`UpdatePooled` + `CreateBorrowed`).
- **Phase 3 — metrics & benchmarks** (`Metrics/`, `benchmarks/EidosLoom.Benchmarks/`): `RunRecorder` (p50/p95/p99 over NFE, TTFC, total time and the generator/reconstruction/decoder breakdown), `EngineMeter` (`System.Diagnostics.Metrics`), BenchmarkDotNet harness (generation length matrix, scheduler batching, pooled-vs-immutable reconstruction). Results and methodology: [`docs/benchmarks.md`](docs/benchmarks.md).
- **Phase 4 (engine-side) — ablations** ([`docs/ablations.md`](docs/ablations.md)): variable-length padding/bucketing overhead (up to +79% wall time at 71% padding — mitigation: denser ladder or scheduler bypass), mixed-batch fragmentation (≈ +10% per request), structural NCM-vs-NTP comparison (K vs L generator calls: 32–128× fewer NFE) and proposed go/no-go criteria. Quantization ablations and real NTP/quality gates need real weights (Phase 5).
- **Phase 5 — pure-managed production backend** (`src/EidosLoom.Backends.Managed/`, `src/EidosLoom.Model/`): CPU tensor kernels (norm, activation, dense/matmul, conv, resample, RoPE) over `System.Numerics.Tensors` and `Span<T>`, the managed NCM transcription (`NextConceptTransformer` + managed generator/reconstruction/decoder adapters) and a safetensors weight reader. **Zero external runtime dependencies** (decision 2026-12-26): no ONNX Runtime, no Python — ONNX is a dev-time validation reference only; HF `.pt` checkpoints are converted once by a repo tool into a flat managed binary format.
- **GPU path** (`src/EidosLoom.Gpu/`): vendor-neutral `GpuDetector` probes CUDA then ROCm/HIP via P/Invoke against user-installed runtimes — no bundled binaries, graceful CPU fallback. Kernels are hand-written source JIT-compiled at runtime: CUDA as PTX text through the driver (`cuModuleLoadDataEx`/`cuLaunchKernel`, no toolkit needed), ROCm as HIP through `hiprtc` (auto-targets the present GPU). Verified live on an RTX 3060 (CUDA, driver 621.47) and a Radeon 8060S / gfx1151 (ROCm, HIP 7.17). Kernel parity through chunk Q: SGEMM naive/tiled/strided-batched, the decode-ladder tensor ops (LayerNorm, RMSNorm, row softmax, GELU, embedding, RoPE, argmax), Conv1dSame, resample (linear/area) and the TN attention-score GEMM.
- **Tests**: 167 unit tests (xUnit, .NET 11).

### Thread safety

A single `LevelwiseGenerator` instance (and the simulated backends) can be shared across **many parallel sessions**: the loop uses only local variables, `ReconstructionState` is immutable (defensive copy in `Create`), the config exposes read-only collections (`Array.AsReadOnly`), and lazy codebook table building is thread-safe (`LazyInitializer`). Verified by `ConcurrencyTests` (16 parallel sessions on a shared engine + 8 parallel `StreamAsync` enumerations; per-seed determinism preserved). Phase 2 adds `LevelSyncScheduler` + `BufferPool<T>` — per-run state is local, rented buffers are returned on every path (including cancellation), verified by `LevelSyncSchedulerTests` (concurrent schedulers sharing one pool). Phase 3 adds `RunRecorder`/`EngineMeter` — both thread-safe under concurrent recording.

## Running

```bash
dotnet test                                       # 167 tests
dotnet run --project samples/EidosLoom.Sample     # demo: level previews + 4 parallel sessions + scheduler
dotnet run --project samples/EidosLoom.Sample -- --gpu-info       # detected GPU runtimes (CUDA + ROCm/HIP) + fallback decision
dotnet run --project samples/EidosLoom.Sample -- --gpu-selftest   # GPU SGEMM selftest (naive + tiled + strided-batched)
dotnet run -c Release --project benchmarks/EidosLoom.Benchmarks -- --stats   # p50/p95/p99 metrics demo
dotnet run -c Release --project benchmarks/EidosLoom.Benchmarks -- --job Short --filter '*'   # full benchmark matrix (26 cases)
```

## Roadmap (remaining)

- **Phase 5 completion — real weights, pure-managed** — dev-time converter from HF `.pt` checkpoints into a flat managed binary format (JSON manifest + raw float buffers; first target `sudoku/easy`, ~162 MB — the smallest complete tokenizer+generator pair), then the validation ladder: ops vs numpy fixtures → per-level logits vs the reference `generate()` → exact code agreement under greedy sampling → end-to-end grid equality. The Python reference runs dev-time only.
- **GPU-backed decode** — the generator adapter reproducing logits/codes/grid on GPU; remaining kernel ports: CUDA Conv1dSame/resample + conv-transpose/conv-strided parity, ROCm tiled GEMM. Batching gains measured with the simulated backend are small by construction (~5%) — they become dominant with a real transformer backend; peak VRAM is measurable only there.
- **Phase 4 completion** — separate quantization ablation (generator vs frozen VQ/decoder), real NTP latency + quality gates; go/no-go criteria proposed in [`docs/ablations.md`](docs/ablations.md). These need the real weights from Phase 5. Optional follow-up: quantized GPU kernels (int8/fp16).

## License

MIT — see [LICENSE](LICENSE).

## Sources

1. Kumbong et al. (2026), *Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation* — <https://arxiv.org/abs/2610.14162>
2. Barrault et al. / Meta FAIR (2024), *Large Concept Models: Language Modeling in a Sentence Representation Space* — <https://arxiv.org/abs/2412.08821>
3. Microsoft ONNX Runtime in .NET — <https://onnxruntime.ai/docs/get-started/with-csharp.html>
4. BenchmarkDotNet — <https://benchmarkdotnet.org/>
5. `System.Diagnostics.Metrics` — <https://learn.microsoft.com/en-us/dotnet/core/diagnostics/metrics>

---

*Repo: `dark-eternity/eidos-loom` (Forgejo, https://git.home.internal/dark-eternity/eidos-loom). Target: .NET 11 (STS; reverting to .NET 10 LTS = TFM change in 7 csproj files).*