# Benchmarks (Phase 3)

Measurement harness for the Phase 3 metric matrix of the NCM deployment plan:
**NFE, TTFC, level-K completion time, time breakdown (generator vs reconstruction vs
decoder), p50/p95/p99 percentiles, allocation (RAM proxy)**.

> **Scope note.** All numbers below were produced with the **simulated backend**
> (deterministic reference, no weights). They measure *engine orchestration overhead*
> and *memory behaviour* — not model FLOPs. Swap in the ONNX backend to get real
> inference numbers; the contracts are already prepared for it.

## Environment

| Item | Value |
|---|---|
| Hardware | AMD Ryzen AI MAX+ 395 w/ Radeon 8060S @ 4.59 GHz (container: 3 logical / 16 physical cores as reported by BDN), Debian GNU/Linux 13 |
| Runtime | .NET 11.0.0 (11.0.26.53018), RyuJIT x86-64-v4 |
| Harness | BenchmarkDotNet **0.16.0-preview.2** (≥ 0.16.0-preview.2 required — 0.15.x rejects the .NET 11 runtime moniker with `GetRuntimeVersion not implemented`) |
| Job | `ShortRun` (3 warmup + 3 iterations, 1 launch), `MemoryDiagnoser` |
| Date | 2026-12-26 |

## How to run

```bash
cd ~/.hermes/eidos-loom

# percentile demo (RunRecorder + EngineMeter, 100 runs, prints the p50/p95/p99 table)
dotnet run -c Release --project benchmarks/EidosLoom.Benchmarks -- --stats

# full benchmark matrix (slow)
dotnet run -c Release --project benchmarks/EidosLoom.Benchmarks

# shorter / smoke variants
dotnet run -c Release --project benchmarks/EidosLoom.Benchmarks -- --job Short --filter '*'
dotnet run -c Release --project benchmarks/EidosLoom.Benchmarks -- --job Dry --filter '*'
```

Reports land in `BenchmarkDotNet.Artifacts/results/` (repo root, gitignored).

## Benchmark classes

| Class | What it measures | Parameters |
|---|---|---|
| `GenerationBenchmarks` | Single-session generation, end-to-end wall time + allocations | L ∈ {64, 128, 256, 512}, K=4, d=32 |
| `SchedulerBenchmarks` | `LevelSyncScheduler` batched runs (8 × L=256) with a pooled `BufferPool<float>` | batch size ∈ {1, 4, 8} |
| `ReconstructionBenchmarks` | `Update` (immutable) vs `UpdatePooled` (in-place) at L=256, d=32 | baseline vs pooled |
| `StatsDemo` (`--stats`) | 100 engine runs recorded through `RunRecorder` + `EngineMeter` | — |

## Results (ShortRun job, 2026-12-26)

### 1. Generation — length matrix (K=4, d=32, simulated backend)

| L | Mean | Error | Gen0 | Allocated |
|---:|---:|---:|---:|---:|
| 64 | 18.82 μs | 7.12 μs | 4.73 | 77.53 KB |
| 128 | 34.67 μs | 28.55 μs | 9.22 | 151.38 KB |
| 256 | 63.34 μs | 18.11 μs | 18.19 | 299.07 KB |
| 512 | 126.94 μs | 12.24 μs | 36.13 | 594.25 KB |

**Interpretation:** wall time and allocations scale ~linearly with L (NFE is fixed at
K=4 by construction — eq. 4 of the paper: one forward pass per level). Allocated bytes
track the L × d state buffers plus per-level code lists.

### 2. Scheduler — batch size (8 requests × L=256, pooled buffers)

| Batch size | Mean | Allocated |
|---:|---:|---:|
| 1 | 464.7 μs | 93.14 KB |
| 4 | 441.9 μs | 86.58 KB |
| 8 | 443.4 μs | 85.48 KB |

**Interpretation:** with the simulated backend, batching changes wall time by only ~5%
(465 → 442 μs) — backend calls are ~15 μs each, so orchestration dominates. Pooling
still cuts allocations (~8%). **With a real transformer backend each generator call
becomes a forward pass and batching gains become dominant** — re-measure after the ONNX
backend lands.

### 3. Reconstruction — pooled vs immutable (L=256, d=32, level 1)

| Method | Mean | Ratio | Allocated | Alloc ratio |
|---|---:|---:|---:|---:|
| `Update` (baseline) | 7.818 μs | 1.00 | 65,680 B | 1.000 |
| `UpdatePooled` | 6.046 μs | 0.77 | 96 B | 0.001 |

**Interpretation:** the pooled path is **23% faster** and allocates **~685× less**
(96 B vs 64 KB per call) — it writes in place into a rented buffer instead of cloning
the state twice. This is the Phase 2 pooling design paying off exactly as intended.

### 4. Percentiles — RunRecorder over 100 runs (L=256, K=4, d=32)

`dotnet run -c Release --project benchmarks/EidosLoom.Benchmarks -- --stats`:

```text
Runs: 100  (L=256, K=4, d=32, simulated backend, seed = run index)
NFE                    min=    4.000  p50=    4.000  p95=    4.000  p99=    4.000  max=    4.000  mean=    4.000
TTFC (ms)              min=    0.021  p50=    0.028  p95=    0.034  p99=    0.098  max=    5.024  mean=    0.076
Total (ms)             min=    0.115  p50=    0.153  p95=    0.217  p99=    1.184  max=    6.842  mean=    0.233
Generator (ms)         min=    0.039  p50=    0.041  p95=    0.048  p99=    0.071  max=    1.341  mean=    0.055
Reconstruction (ms)    min=    0.053  p50=    0.086  p95=    0.121  p99=    0.334  max=    4.467  mean=    0.125
Decoder (ms)           min=    0.011  p50=    0.012  p95=    0.017  p99=    0.534  max=    0.927  mean=    0.028
```

**Interpretation:**
- **NFE = 4.000 at every percentile** — deterministic by construction (K levels × 1 pass).
- **Reconstruction dominates** the steady-state budget (p50 0.086 ms vs 0.041 ms
  generator, 0.012 ms decoder) — the L × d accumulation across K levels is the hot path
  in the simulated backend; with a real backend the generator share will rise.
- **p99/max outliers (1–7 ms)** are JIT/GC warm-up spikes from the first runs of the
  process; steady-state p50/p95 are two orders of magnitude tighter.

## Metrics stack (how to instrument an app)

- `RunRecorder` — `Record(GenerationStats)` per run, `Snapshot()` → `RunSnapshot` with
  `PercentileSummary` (min/p50/p95/p99/max/mean, linear interpolation) for NFE, TTFC,
  total and each breakdown component. Thread-safe.
- `EngineMeter` — `System.Diagnostics.Metrics` on meter `EidosLoom.Engine`: histograms
  `eidosloom.ttfc.ms`, `eidosloom.total.ms`, `eidosloom.generator.ms`,
  `eidosloom.reconstruction.ms`, `eidosloom.decoder.ms`, `eidosloom.nfe` and counter
  `eidosloom.runs`. Attach a `MeterListener` (tests) or an OTLP/Prometheus exporter
  (production); optional `source` tag per record.

## Caveats & next steps

1. **Simulated backend** — these are orchestration numbers. Phase 4 re-measures with the
   ONNX backend (real forward passes) and adds the **NTP baseline comparison** for the
   go/no-go decision.
2. **VRAM** — not measurable on the CPU simulated backend; the `MemoryDiagnoser`
   *Allocated* column is the RAM proxy. Peak VRAM comes with the ONNX GPU backend.
3. **ShortRun job** — initial numbers (3 iterations). Use the default job for
   publication-grade statistics.

## GPU device measurements — tiled GEMM (chunk AA, 2026-12-31)

Real-device numbers for the CUDA decode path, measured with `tools/adaptprobe`
(throwaway console probe on the RTX 3060 Laptop, Debug build, sudoku/easy
checkpoint, reference prefix): the full 12-level, 322-position NCM ladder plus a
single-GEMM microbenchmark (200 iterations, QKV shape m=130, k=512, n=1536).

| Measurement | Naive GEMM | Tiled GEMM | Speedup |
|---|---:|---:|---:|
| QKV GEMM (m=130, k=512, n=1536) | 1.844 ms (0.11 TFLOP/s) | 0.142 ms (1.44 TFLOP/s) | **13x** |
| Full decode ladder (12 levels) | 836 ms | 206 ms (median of 3 runs) | **4.05x** |

**Method.** The ladder runs through `GpuDecodeAdapter`. The naive baseline is the
chunk-W state: all GEMMs via `matmul_transposed_b_f32` (one thread per output
element, no data reuse). Chunk AA moves every TN GEMM to
`matmul_transposed_b_f32_tiled` (32x32 shared-memory tiles, 2x2 register
sub-tiles, K step 16 — a structural mirror of the proven `sgemm_f32_nn_tiled`,
with the single semantic change of the B-load address for the [n, k] layout).
The attention pv GEMM (NN, n=64) also moves to `SgemmF32NnTiled` — measured
neutral at this narrow shape (few blocks, low occupancy); kept for uniformity.

**Correctness gates (all pass on device).** Tiled kernel vs the managed oracle
over 8 shapes including non-tile-aligned boundaries (inside the 1e-2 max-abs
gate, with an any-nonzero sanity); full adapter regression — codes exact,
logits inside 1e-3, zhats inside 1e-2, committed grid exact via the managed
VQ-VAE decode of the GPU run's own final latent.

**Why the ladder is 4x when the GEMM is 13x.** GEMMs were ~86% of the naive
ladder (716 of 836 ms). After tiling, the remaining ~140 ms is non-GEMM work:
softmax/norms, resampling, glue kernels and launch overhead. The naive GEMM ran
at ~1% of the RTX 3060's fp32 peak (issue-bound); the tiled kernel reaches ~13%
— deeper register blocking / double buffering is the next lever, to be measured,
not guessed.

**Caveats.** Single-shot ladder timing varies run-to-run (206/206/208 ms median
reported; a 259 ms first-run-after-build outlier was discarded). Debug build;
Release builds and async copies would improve further. The fp16/int8 weight
paths (the chunk-Z ablation proved fp16 decision-lossless) would halve
bandwidth — deferred until the fp32 tiled path is exhausted.

## GPU device measurements — fused attention prep (chunk AB-1, 2027-01-01)

After the tiled GEMM the ladder became **launch-bound**: the adaptprobe
breakdown measured the effective per-launch host cost of the P/Invoke path at
13.25 µs, and the ladder issues **10,693 kernel launches** per generation
(1,957 GEMM + 8,736 small glue/attention kernels) — the per-head attention
loop alone (12 launches/head × 8 heads × 96 layer instances) accounted for
86% of all launches. Estimated host launch overhead: 142 ms = **69% of the
206 ms wall**. The fp16 hypothesis (the chunk-Z mandate) was dropped before
building: fp16 storage/compute does not reduce launch count or instruction
count, so it cannot help an issue/launch-bound ladder — measure before
optimizing, again.

The lever is fusion. Chunk AB-1 collapses the per-head QKV prep — 3 gathers +
2 RMSNorms + 2 ropes = 7 launches/head, 56/layer — into ONE PTX kernel
(`qkv_prep_f32`: one thread per (row, head); mirrors the shipped rmsnorm_f32
and rope_apply math exactly; head-major (nh, t, hd) outputs, so the per-head
scores/pv GEMMs keep reading contiguous (t, hd) operands via non-owning
`GpuBuffer` views). The per-layer attention sub-layer goes from 108 launches
to 53; the ladder total drops to **5,413** (−49%).

| Measurement (RTX 3060 Laptop, Debug, adaptprobe) | Before | After |
|--------------------------------------------------|--------|-------|
| Full 12-level ladder (median of 3 runs)          | 206 ms | 155 ms |
| Kernel launches per generation                   | 10,693 | 5,413 |
| Estimated host launch overhead                   | 142 ms | 53 ms |
| QKV GEMM (unchanged path)                        | 0.142 ms | 0.136 ms |

**Correctness.** Kernel-vs-managed oracle parity over 3 shapes (t = 92/130/180)
× q/k/v (NormOps.RmsNorm + RopeOps.Apply composition, 1e-2 gate); adapter
regression exact (codes, logits ≤ 1e-3, zhats ≤ 1e-2, reference grid) — 2/2
device tests, grid YES on all 3 probe runs. JIT clean first try (driver
621.47).

**Caveats.** The 1.33× ladder win is smaller than the launch arithmetic
suggests (predicted ~135 ms): the fused kernel does more work per thread
(~2,600 instructions, low occupancy) and the 13-parameter launch costs more
than the BiasAdd probe. The remaining 155 ms ≈ 53 ms host + ~100 ms GPU-side
(tiled GEMMs ~55 ms + small-kernel tail). **Next lever (AB-2):** batch the
per-head loop further — batched scores GEMM (8→1), batched mask+softmax
(16→2), batched pv GEMM (8→1), fused scatter (8→1) → ~3,000 launches,
predicted ~115–130 ms. Tensor cores and fp16 stay deferred: neither reduces
launch count.

## GPU device measurements — batched attention (chunk AB-2, 2027-01-01)

AB-1's measurement left the ladder launch-bound: 5,413 launches at the
13.25 µs effective host cost = ~72 ms of host overhead inside the 155 ms
wall, with the per-head attention loop (5 launches/head × 8 heads × 96 layer
instances) still the dominant remaining block. Chunk AB-2 batches that loop
away instead of shrinking it per head.

**What shipped.** New PTX kernel `sgemm_f32_tn_batched` — the chunk-AA tiled
transposed-B GEMM plus a grid-z batch index, with the batch strides derived
in-kernel from m/n/k, so the parameter layout is byte-identical to the single
TN GEMM — runs all nh heads' scores GEMMs in ONE launch. The pv GEMM reuses
the existing `sgemm_f32_nn_batched` (the head-major (nh, t, hd) layout the
fused prep produces already matches the batched operand contract). The (t, t)
attention mask is tiled nh times vertically at upload, so the mask+scale
affine and the softmax each run as ONE call over all nh·t rows. New PTX
kernel `head_scatter_all_f32` interleaves the head-major pv output
(out[r, h·hd + d] = in[h, r, d]) into the (t, g) attention buffer in ONE
launch. Additive surfaces only: `GpuGemmTiledOps.MatMulTransposedBF32TiledBatched`
and `GpuAttentionPrepOps.HeadScatterAllF32`; head-major `ScoresAll`/
`ProbsAll`/`VOutAll` scratch replaces the single-head `Scores`/`Probs`/`VOut`.

| Measurement (RTX 3060 Laptop, Debug, adaptprobe) | Before | After |
|--------------------------------------------------|--------|-------|
| Full 12-level ladder (median of 3 runs)          | 155 ms | 124 ms |
| Kernel launches per generation                   | 5,413  | 2,053 |
| Estimated host launch overhead                   | ~72 ms | ~27 ms |
| Cumulative speedup vs the 836 ms pre-G4 baseline | 5.4x   | 6.7x  |

Per-layer attention launches: 53 → 19 (6 GEMM + 13 small kernels); ladder
total 5,413 → 2,053 (−62%), exactly the −35/layer × 96 layer instances the
launch model predicts.

**Correctness.** Batched TN GEMM vs the per-head managed oracle over 3 shapes
(t = 92/130/180, batch = 8, 1e-2 gate); fused scatter bit-exact vs a host
index-copy oracle over 2 shapes; decode-adapter regression exact (codes,
logits ≤ 1e-3, zhats ≤ 1e-2, reference grid) — 5/5 device tests, grid YES on
all 3 probe runs. Both new kernels JIT clean first try.

**Caveats.** The 1.25× ladder win again lands below the launch arithmetic
(≈45 ms of predicted saving, measured ≈31 ms): the batched kernels do more
work per launch (grid-z batching amortises launch cost but not GPU time),
and the affine/softmax now carry nh·t rows each. At ~27 ms estimated host
overhead inside a 124 ms wall the ladder is close to kernel-bound again —
the next lever is GEMM throughput (tensor cores, larger tiles), not launch
count.

## GPU device measurements — double-buffered TN GEMM A/B (chunk AC-1, 2027-01-01)

AC-0 (probe instrumentation, same session) put GEMM at **45% of the ladder
wall** (57 ms of a 127 ms run; 2,053 launches at 9.82 µs = 20 ms host
overhead, 15%), with the three TN families carrying 84% of GEMM time:

| family | share of GEMM | rate |
|---|---|---|
| mlp (t,2048→512) | 19.7 ms | 1.0-1.3 TF/s |
| fc (t,512→2048) | 15.3 ms | 1.3-1.75 TF/s |
| qkv (t,512→1536) | 12.5 ms | 1.2-1.7 TF/s |
| scores+pv+cproj | 8.7 ms | minor |

All at 10-15% of the RTX 3060's fp32 peak. First hypothesis: global-memory
latency — a tiled kernel that computes K tile `kt` while loading tile
`kt+16` into a second shared-tile pair should hide the loads behind FMAs.

**Shipped:** `matmul_transposed_b_f32_tiled_db` — the AA tiled TN GEMM with
two shared-tile pairs (8 KB), K step 16, ONE barrier per K tile, buffer
selection via `selp` on the shared base address. Same parameter contract and
grid as the single kernel; the compute reads the same shared values in the
same FMA order, so the output is **bitwise identical** to the single-buffered
kernel — the test asserts exactly that (8 shapes: ladder sizes, non-tile-
aligned, K tails). Device-verified on the RTX 3060: oracle parity + bitwise
match, JIT clean first try. Shipped as an additive op
(`GpuGemmTiledOps.MatMulTransposedBF32TiledDb`); **no adapter swap**.

**Measured A/B (probe, exact ladder shapes, 100 iters per kernel per shape):**

| | single | double-buffered | ratio |
|---|---|---|---|
| qkv + fc + mlp, all 12 levels | 49 ms | 49 ms | **1.01x** |

Per-shape ratios scatter 0.95-1.09x — noise, no systematic win.

**Conclusion:** the latency hypothesis is falsified — at these shapes the
kernel is issue/occupancy-bound, not global-latency-bound, so hiding load
latency behind FMAs buys nothing. The fp32 headroom (1.0-1.75 TF/s vs 11+
peak) lives in the instruction mix: the inner loop does 4 shared loads per 4
FMAs. The levers that remain are wider register tiling (more FMAs per shared
load) or tensor cores (tf32/fp16 MMA) — AC-2 decides on that evidence.

## GPU device measurements — wider-register-tile TN GEMM (chunk AC-2, 2027-01-01)

AC-1 falsified global latency and pointed at the instruction mix: 4 shared
loads per 4 FMAs. Chunk AC-2 doubles the FMA-to-load ratio with a wider
register sub-tile — pure fp32, no tensor cores, bitwise-identical output.

**Kernel:** `matmul_transposed_b_f32_tiled_w4` — same 32×32 block tile, grid
and parameter contract as the AA kernel, but 64 threads (8×8) each compute a
4×4 register sub-tile → 8 shared loads + 16 FMAs per k (2 FMAs per load vs 1
before). tileA is padded to stride 17 so the four distinct-row A reads per
warp hit four distinct banks; tileB keeps stride 32 (B reads are `tx`
broadcasts — conflict-free). Accumulation order matches the single kernel, so
the output is **bitwise identical** — the test asserts `SequenceEqual` against
the single kernel on 8 shapes plus the oracle 1e-2 gate.

**Device debugging (two defects, both found by the device loop):** the
cooperative fills first used float-unit shared addresses (misaligned
`st.shared.f32` abort at odd `tx`); after the byte fix, the tileA store base
lost its row term (a `shl` overwrote `ty*272` instead of adding `tx*8`),
piling every A store into tile rows 0-3 — rows 16-31 unwritten, warp 0
nondeterministic. Probe instrumentation (diff histogram + six structured-input
cases) localized each defect. Final state on the RTX 3060: 0/199,680 diffs vs
the single kernel at m=130 k=512 n=1536, 4/4 GemmTiled facts.

**Measured A/B (probe, exact ladder shapes, 100 iters per kernel per shape):**

| | single | wider-tile | ratio |
|---|---|---|---|
| qkv + fc + mlp, all 12 levels | 49 ms | 41 ms | **1.20x** |

Median of 3 runs; stable at 1.17-1.20x across 6 runs total. Per family:
qkv 1.31-1.48x, fc 1.32-1.51x, mlp 1.04-1.32x.

**Adapter swap:** the four per-layer TN GEMMs (qkv, cproj, fc, mlp proj) now
call the w4 kernel; cold sites (prefix/level-0 embeddings, wte projection,
head) keep the single kernel. Bitwise-identical output keeps every gate's
exact meaning — device gates pass with the swap (codes EXACT, logits/zhats
within gate, grid EXACT).

**Ladder (full 12-level generation, probe, median of 3):** 124 ms → **116 ms**
(1.07x; one 138 ms outlier excluded by the median). The GEMM-only 1.20x
dilutes as expected: launch overhead (20 ms) and small kernels are unchanged.

**Conclusion:** the instruction-mix hypothesis is confirmed — 2 FMAs per load
bought 1.20x on the dominant families, where the latency fix (AC-1) bought
1.01x. The kernel remains issue/occupancy-bound; the remaining fp32 headroom
(11+ TF/s peak vs ~1.7 achieved) needs tensor cores (tf32 MMA), which per the
chunk-Z precedent requires decision-level quality gates — a follow-up only if
GEMM stays a significant share of the wall.