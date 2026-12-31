using EidosLoom.Backends.Managed.Tensors;
using EidosLoom.Gpu;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk AA — CUDA parity for the tiled transposed-B GEMM (DenseOps.MatMulTransposedB):
/// the decode ladder's dominant cost. Measured motivation: the naive kernel (one thread
/// per output element, no reuse) runs at ~0.11 TFLOP/s on an RTX 3060 — ~1% of fp32 peak,
/// issue-bound on unshared global loads — and GEMMs account for ~86% of the 836 ms ladder
/// wall (adaptprobe, 2026-12-31). This kernel is the shared-memory-tiled mirror of the
/// proven sgemm_f32_nn_tiled: 32x32 block tiles, 2x2 register sub-tiles per thread, K
/// stepped by 16, same parameter contract as GpuGemmOps.MatMulTransposedBF32 (b stored
/// [n, k]). Shapes are the ladder's real GEMM shapes plus deliberately non-tile-aligned
/// boundaries; the gate is a tolerance (the tiled accumulation order differs from the
/// managed 8-lane FMA oracle), plus an any-nonzero sanity so a silently skipped launch
/// cannot pass.
/// </summary>
public class GpuCudaGemmTiledTests
{
    [Fact]
    public void MatMulTransposedBF32Tiled_MatchesManagedKernel_WhenAvailable()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // Real decode-ladder GEMM shapes (t = prefix + level length, from the
            // sudoku/easy geometry) plus non-aligned boundary cases exercising every
            // guard of the tiled kernel (m/n/k not multiples of the 32/32/16 tiles).
            (int m, int k, int n)[] cases =
            {
                (130, 512, 1536),  // QKV projection, mid ladder
                (92, 512, 1536),   // QKV projection, level 0
                (180, 2048, 512),  // MLP down-projection, largest level (deep K)
                (130, 512, 2048),  // MLP up-projection
                (130, 512, 512),   // attention output projection
                (130, 512, 16),    // LM head (N smaller than one tile)
                (65, 100, 33),     // every dimension non-tile-aligned
                (37, 64, 37),      // attention-score-like square-ish
            };

            foreach ((int m, int k, int n) in cases)
            {
                float[] a = DeterministicMatrix(m * k, seed: (uint)(7 + m * 13 + k));
                float[] b = DeterministicMatrix(n * k, seed: (uint)(101 + n * 29 + k));
                float[] expected = new float[m * n];
                DenseOps.MatMulTransposedB(a, m, k, b, n, expected);

                using GpuBuffer da = GpuBuffer.Allocate(context, m * k);
                using GpuBuffer db = GpuBuffer.Allocate(context, n * k);
                using GpuBuffer dc = GpuBuffer.Allocate(context, m * n);
                da.UploadFrom(a);
                db.UploadFrom(b);

                GpuGemmTiledOps.MatMulTransposedBF32Tiled(context, da, db, dc, m, k, n);
                context.Synchronize();

                float[] actual = new float[m * n];
                dc.DownloadTo(actual);

                double maxDiff = 0;
                bool anyNonZero = false;
                for (int i = 0; i < actual.Length; i++)
                {
                    maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
                    anyNonZero |= actual[i] != 0f;
                }

                Assert.True(
                    anyNonZero,
                    $"tiled kernel produced an all-zero output at m={m} k={k} n={n} — it did not run");
                Assert.True(
                    maxDiff < 1.0e-2,
                    $"tiled matmul m={m} k={k} n={n}: max abs diff {maxDiff:E2} exceeds 1e-2");
            }
        }
    }

    private static float[] DeterministicMatrix(int count, uint seed)
    {
        // Mirrors GpuCudaGemmTests: a bounded, reproducible LCG filler so the oracle
        // and the kernel see identical inputs without external state.
        float[] matrix = new float[count];
        uint state = seed;
        for (int i = 0; i < count; i++)
        {
            state = state * 1664525 + 1013904223;
            matrix[i] = ((state >> 8) & 0xFFFFFF) / 16777216.0f;
        }

        return matrix;
    }
}