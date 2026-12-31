# Ablations & Production Decision Inputs (Phase 4 — engine-side slice)

Phase 4 of the plan has three tasks. This document covers the two that are
measurable **without model weights** (simulated backend) plus the quantization
ablation, now measured on the real checkpoint. One task remains blocked.

| Plan task | Status here |
|---|---|
| Variable-length response analysis (padding/bucketing overhead) | ✅ Measured below |
| Production decision vs mature NTP engines | 🟡 Structural comparison below; real latency/quality gate blocked |
| Separate per-component quantization (generator vs frozen VQ/decoder) | ✅ Measured in §5 (real weights, simulated quantization) |

All numbers: BenchmarkDotNet 0.16.0-preview.2, `ShortRun` job (3 warmup + 3
iterations), .NET 11.0.0, simulated backend, 2026-12-26. Methodology and the
Phase 3 metric matrix: [`docs/benchmarks.md`](benchmarks.md).

## 1. Variable-length padding/bucketing overhead

Question: what does length-L bucketing cost when a request does not land on a
bucket boundary? Setup: config K=4, ℓ=[2,4,8,16] (bucket minimum l_K=16),
d=32; the same request run twice through `LevelSyncScheduler` — default
power-of-two ladder (generation at bucket length, then trim) vs a custom
single-step ladder `{RequestedLength}` (zero padding). The delta isolates
bucketing cost.

| Requested | Bucket | Padding | Bucketed | Exact ladder | Wall-time overhead | Allocated (bucketed / exact) |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 128 | 28% | 27.89 μs | 21.69 μs | **+29%** | 14.47 KB / 6.96 KB (2.1×) |
| 200 | 256 | 28% | 55.57 μs | 40.77 μs | **+36%** | 24.08 KB / 9.24 KB (2.6×) |
| 300 | 512 | 71% | 104.69 μs | 58.34 μs | **+79%** | 42.00 KB / 11.50 KB (3.7×) |
| 400 | 512 | 28% | 110.50 μs | 79.22 μs | **+40%** | 43.48 KB / 13.78 KB (3.2×) |
| 500 | 512 | 2% | 109.73 μs | 97.54 μs | **+13%** | 44.95 KB / 16.08 KB (2.8×) |

**Findings:**

1. **Overhead tracks the padding fraction** — 2% padding (500→512) costs +13%
   wall time; 71% padding (300→512) costs +79%. The residual ~13% at zero-ish
   padding is the scheduler's fixed per-wave cost.
2. **Allocations grow with bucket length**, not requested length (state buffers
   are bucket × d; double-buffering keeps two live per request).
3. **Mitigation options** (for the target application's length distribution):
   a denser ladder (e.g. steps of 64 instead of powers of two) trades more
   distinct tensor shapes for less padding; or bypass the scheduler and use
   `LevelwiseGenerator` directly when padding would exceed a threshold
   (~30–40% here).

### Mixed-length batch fragmentation

Six requests `{96, 128, 200, 256, 300, 512}` → buckets `{128, 128, 256, 256,
512, 512}` = **three bucket groups per level** instead of one:

| Case | Mean | Per request | Allocated |
|---|---:|---:|---:|
| Mixed batch (6 requests, 3 bucket groups) | 365.6 μs | 60.9 μs | 108.52 KB |
| Homogeneous 8 × 256, batch 4 (Phase 3 table) | 441.9 μs | 55.2 μs | 86.58 KB |

Fragmentation costs ≈ **+10% per request** at this scale — each extra bucket
group multiplies the per-level backend calls. Acceptable for typical
distributions; worth re-measuring with the real backend, where per-call cost
dominates and group count matters more.

## 2. NCM vs NTP — structural comparison

Setup: `NtpBaseline` (benchmark project) — simulated autoregressive loop,
L tokens in L sequential steps with constant per-step cost; NCM path =
`LevelwiseGenerator` with K=4 levels, same target length and seed.

| Length (K=4) | NCM wall | NTP wall (sim) | NFE: NCM | NFE: NTP | **NFE ratio** |
|---:|---:|---:|---:|---:|---:|
| 128 | 32.6 μs | 5.0 μs | 4 | 128 | **32×** |
| 256 | 64.7 μs | 9.8 μs | 4 | 256 | **64×** |
| 512 | 128.5 μs | 19.5 μs | 4 | 512 | **128×** |

**What transfers:** the NFE structure is an algorithmic property — NCM needs
**K generator calls** (eq. 4 of the paper: one parallel forward pass per
level) vs **L sequential calls** for NTP. At the reference TinyStories
config (K=12, L=128) that is ~10.7× fewer passes; at L=512/K=4 it is 128×.

**What does NOT transfer (read carefully):** on the simulated backend the NTP
loop is *faster* in wall time (ratio 0.15) and allocates ~170× less. That is
an artifact, not a production signal:

- the simulated NCM path does real O(L × d) reconstruction work per level
  (codebook lookup + accumulation), while the simulated NTP "forward pass"
  is a trivial hash — real NTP steps are full transformer forwards with KV
  cache and dominate everything else;
- real NCM level calls are transformer passes whose cost amortizes across
  ℓ_k parallel codes — the paper's 21×/10×/31× advantages come from exactly
  this regime.

**Conclusion:** the wall-time comparison becomes meaningful only with the ONNX
backend (both paths running real inference). The harness is ready for it —
swap `NtpBaseline`'s hash step for a real model call and re-run.

## 3. Proposed go/no-go criteria (for the ONNX phase)

Decision inputs to measure with the real backend on the target workload:

| # | Criterion | GO threshold | Rationale |
|---|---|---|---|
| 1 | End-to-end latency (p50, same batch config) | NCM ≤ 20% of NTP (≥5× speedup) | Paper claims 10–31×; 5× is a conservative floor justifying the paradigm switch |
| 2 | TTFC (p95) | ≤ 25% of NTP total latency (p50) | Preview value: coarse drafts must land well before NTP finishes |
| 3 | Quality (generative perplexity, target corpus) | ≤ +10% vs NTP | Non-inferiority band for production adoption |
| 4 | Peak memory (RAM now, VRAM with GPU backend) | ≤ 1.5× NTP at same max batch | Pooling must not regress under real tensors |
| 5 | Level-synchronous batching throughput | ≥ 2× vs single requests at batch ≥ 4 | Phase 2 machinery must pay off on real calls |

**NO-GO triggers:** quality gap > 10%; memory > 2×; speedup < 2× after ONNX
integration; or codebook/decoder quantization (8-bit) degrading perplexity
> 10% — the plan's stated sensitivity of reconstruction quality to VQ
precision. *Measured proxy (chunk Z, §5): the codebook is indeed the sensitive
component — int8 VQ degrades 6–7% of intermediate codes (under the 10%
trigger, margin thin) while the final grid survives on the measured workload.*

## 4. Blocked items (require HF weights + ONNX backend)

1. ~~**Separate per-component quantization ablation**~~ — **DONE** (§5, chunk
   Z): measured on the real checkpoint with simulated quantization; the ONNX
   backend turned out not to be a prerequisite for the quality question.
2. **Real NTP latency comparison** — replace `NtpBaseline`'s simulated step
   with a mature NTP engine (e.g. llama.cpp / ONNX Runtime AR baseline) and
   re-run the §2 table for production numbers.
3. **Quality gates** — perplexity/eval harness for criterion 3.
4. **Peak VRAM** — measurable only on the GPU ONNX backend (criterion 4).

## 5. Per-component quantization ablation (measured — chunk Z)

The plan's per-component quantization question — "check the impact of reduced
precision independently for the generator (Transformer) and the frozen
VQ/decoder" — is now measured on the real sudoku/easy checkpoint.

**Method.** Simulated quantization: tensors are quantized and dequantized back
to F32 (symmetric int8 per-tensor / per-channel, or fp16), and the unchanged
fp32 managed ladder runs on them — so the table isolates the *weight*-precision
effect alone, before any int8/fp16 kernel (G4) is committed. One component
group quantized at a time; 322 greedy positions across 12 levels; one prefix;
Debug build; agent host. Reproduce with
`EIDOSLOOM_ABLATION=1 dotnet test --filter FullyQualifiedName~QuantizationAblation`.

| Config | Codes preserved | Max logit drift | Max z-hat drift | Grid | Wall |
|---|---:|---:|---:|---|---:|
| fp32 baseline (sanity) | 100.00% | 3.76E-05 | 1.72E-05 | exact | 29.5 s |
| fp16 generator | 100.00% | 7.25E-03 | 4.95E-04 | exact | 29.5 s |
| int8 per-tensor generator | 99.07% | 4.54E-01 | 6.37E-02 | exact | 29.4 s |
| int8 per-channel generator | 100.00% | 3.83E-01 | 2.70E-02 | exact | 29.4 s |
| int8 per-tensor VQ (codebook+Phi) | 92.55% | 1.04E+01 | 7.56E-01 | exact | 29.2 s |
| int8 per-channel VQ (codebook+Phi) | 93.79% | 3.07E+00 | 5.64E-01 | exact | 29.2 s |
| int8 per-tensor decoder | 100.00% | 3.76E-05 | 1.72E-05 | exact | 29.3 s |
| int8 per-tensor all | 92.24% | 1.03E+01 | 7.55E-01 | exact | 29.3 s |

The baseline drift floor (3.76E-05) is the JSON dump precision of the
committed reference logits, not engine drift. Wall times are identical across
configs by construction — simulated quantization runs the same fp32 compute;
the latency win requires the real G4 kernels.

**Findings:**

1. **fp16 on the generator is decision-lossless**: 100% codes, exact grid,
   logit drift ~7e-3 (11-bit mantissa). The safe precision cut.
2. **int8 per-channel generator is also decision-lossless on this workload**
   (100% codes, exact grid); per-tensor loses 3 of 322 codes (99.07%) yet
   still decodes to the exact grid.
3. **The codebook is the sensitive component, as the plan predicted**: int8 VQ
   degrades 6.2–7.5% of intermediate codes (92.5–93.8% preserved). The final
   grid nevertheless survives here — the §3 NO-GO trigger (codebook/decoder
   8-bit degrading quality > 10%) is not tripped on the codes metric, but the
   margin is thin and workload-dependent.
4. **The frozen decoder tolerates int8 with zero output change** (grid exact;
   generator metrics untouched by construction — the decoder runs only at
   final decode).
5. **Worst case (everything int8): the grid is still exact** — 92.24% codes.

**Go/no-go input.** GO for fp16 generator kernels (lossless) and int8
per-channel generator kernels (lossless here; the usual int8 GEMM speedup
potential to be measured with the G4 kernels). Keep the VQ codebook/Phi in
fp32/fp16 (sensitivity); int8 decoder acceptable on this workload, unproven
elsewhere. **Caveats:** single workload (sudoku/easy), single prefix, Debug
build; the perplexity gate (criterion 3) still needs the corpus harness (§4
item 3) before a production decision — the grid-exact result on one puzzle is
not a distribution proof.