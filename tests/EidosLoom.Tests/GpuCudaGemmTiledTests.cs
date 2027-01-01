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

    [Fact]
    public void MatMulTransposedBF32TiledBatched_MatchesPerHeadManagedGemm_WhenAvailable()
    {
        // Chunk AB-2: the batched transposed-B GEMM (grid-z batch index, strides
        // derived in-kernel) replaces the eight per-head scores GEMMs with ONE
        // launch per layer. Oracle: the managed DenseOps.MatMulTransposedB per
        // head over the same head-major operands. Shapes: the ladder's scores
        // shape (m = n = t, k = hd) at small/mid/large row counts, batch = nh.
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            const int hd = 64, nh = 8;
            int[] rows = [92, 130, 180];

            foreach (int t in rows)
            {
                float[] a = DeterministicMatrix(nh * t * hd, seed: (uint)(17 + t));
                float[] b = DeterministicMatrix(nh * t * hd, seed: (uint)(101 + t));
                float[] expected = new float[nh * t * t];
                float[] aH = new float[t * hd];
                float[] bH = new float[t * hd];
                float[] cH = new float[t * t];
                for (int h = 0; h < nh; h++)
                {
                    Array.Copy(a, h * t * hd, aH, 0, t * hd);
                    Array.Copy(b, h * t * hd, bH, 0, t * hd);
                    DenseOps.MatMulTransposedB(aH, t, hd, bH, t, cH);
                    Array.Copy(cH, 0, expected, h * t * t, t * t);
                }

                using GpuBuffer da = GpuBuffer.Allocate(context, nh * t * hd);
                using GpuBuffer db = GpuBuffer.Allocate(context, nh * t * hd);
                using GpuBuffer dc = GpuBuffer.Allocate(context, nh * t * t);
                da.UploadFrom(a);
                db.UploadFrom(b);

                GpuGemmTiledOps.MatMulTransposedBF32TiledBatched(context, da, db, dc, t, hd, t, nh);
                context.Synchronize();

                float[] actual = new float[nh * t * t];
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
                    $"batched tiled matmul produced an all-zero output at t={t} — it did not run");
                Assert.True(
                    maxDiff < 1.0e-2,
                    $"batched tiled matmul t={t}: max abs diff {maxDiff:E2} exceeds 1e-2");
            }
        }
    }

    [Fact]
    public void MatMulTransposedBF32TiledDb_MatchesManagedKernel_WhenAvailable()
    {
        // Chunk AC-1: the double-buffered variant (two shared-tile pairs, K
        // step 16, ONE barrier per K tile — the loads of tile kt+16 overlap
        // the compute of tile kt) must match the managed oracle AND be
        // bitwise identical to the single-buffered kernel: both accumulate one
        // FMA per k in ascending order over the same shared values, so the
        // fp32 results cannot diverge — any diff is a kernel defect, not
        // rounding. Shapes: the ladder's GEMM shapes plus non-tile-aligned
        // boundaries and a K tail (80 = 5 full K tiles of 16; the k=100 case
        // below covers a partial last tile).
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            (int m, int k, int n)[] cases =
            {
                (130, 512, 1536),  // QKV projection, mid ladder
                (92, 512, 1536),   // QKV projection, level 0
                (180, 2048, 512),  // MLP down-projection, largest level (deep K)
                (130, 512, 2048),  // MLP up-projection
                (130, 80, 512),    // K tail mid-stream (80 = 5 K tiles of 16)
                (130, 512, 512),   // attention output projection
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
                using GpuBuffer dcSingle = GpuBuffer.Allocate(context, m * n);
                using GpuBuffer dcDb = GpuBuffer.Allocate(context, m * n);
                da.UploadFrom(a);
                db.UploadFrom(b);

                GpuGemmTiledOps.MatMulTransposedBF32Tiled(context, da, db, dcSingle, m, k, n);
                GpuGemmTiledOps.MatMulTransposedBF32TiledDb(context, da, db, dcDb, m, k, n);
                context.Synchronize();

                float[] single = new float[m * n];
                float[] dbActual = new float[m * n];
                dcSingle.DownloadTo(single);
                dcDb.DownloadTo(dbActual);

                Assert.True(
                    dbActual.Any(x => x != 0f),
                    $"double-buffered kernel produced an all-zero output at m={m} k={k} n={n} — it did not run");
                Assert.True(
                    dbActual.SequenceEqual(single),
                    $"double-buffered kernel differs from the single-buffered kernel at m={m} k={k} n={n} — same FMA order, must be bitwise identical");

                double maxDiff = 0;
                for (int i = 0; i < dbActual.Length; i++)
                {
                    maxDiff = Math.Max(maxDiff, Math.Abs(dbActual[i] - expected[i]));
                }

                Assert.True(
                    maxDiff < 1.0e-2,
                    $"double-buffered matmul m={m} k={k} n={n}: max abs diff {maxDiff:E2} exceeds 1e-2");
            }
        }
    }

    [Fact]
    public void MatMulTransposedBF32TiledW4_MatchesManagedKernel_WhenAvailable()
    {
        // Chunk AC-2: the wider-register-tile variant (32x32 block tile, 64
        // threads, 4x4 register sub-tiles per thread, K step 16) must match
        // the managed oracle AND be bitwise identical to the single-buffered
        // kernel: every output element still accumulates exactly one FMA per
        // k in ascending order over the same shared values (tileA padded to
        // stride 17 only changes WHERE the values live, not the math), so
        // any diff is a kernel defect, not rounding. Same shape set as the
        // AC-1 test: ladder GEMM shapes + non-tile-aligned boundaries + K
        // tails.
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            (int m, int k, int n)[] cases =
            {
                (130, 512, 1536),  // QKV projection, mid ladder
                (92, 512, 1536),   // QKV projection, level 0
                (180, 2048, 512),  // MLP down-projection, largest level (deep K)
                (130, 512, 2048),  // MLP up-projection
                (130, 80, 512),    // K tail mid-stream (80 = 5 K tiles of 16)
                (130, 512, 512),   // attention output projection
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
                using GpuBuffer dcSingle = GpuBuffer.Allocate(context, m * n);
                using GpuBuffer dcW4 = GpuBuffer.Allocate(context, m * n);
                da.UploadFrom(a);
                db.UploadFrom(b);

                GpuGemmTiledOps.MatMulTransposedBF32Tiled(context, da, db, dcSingle, m, k, n);
                GpuGemmTiledOps.MatMulTransposedBF32TiledW4(context, da, db, dcW4, m, k, n);
                context.Synchronize();

                float[] single = new float[m * n];
                float[] w4Actual = new float[m * n];
                dcSingle.DownloadTo(single);
                dcW4.DownloadTo(w4Actual);

                Assert.True(
                    w4Actual.Any(x => x != 0f),
                    $"wider-tile kernel produced an all-zero output at m={m} k={k} n={n} — it did not run");
                Assert.True(
                    w4Actual.SequenceEqual(single),
                    $"wider-tile kernel differs from the single-buffered kernel at m={m} k={k} n={n} — same FMA order, must be bitwise identical");

                double maxDiff = 0;
                for (int i = 0; i < w4Actual.Length; i++)
                {
                    maxDiff = Math.Max(maxDiff, Math.Abs(w4Actual[i] - expected[i]));
                }

                Assert.True(
                    maxDiff < 1.0e-2,
                    $"wider-tile matmul m={m} k={k} n={n}: max abs diff {maxDiff:E2} exceeds 1e-2");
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