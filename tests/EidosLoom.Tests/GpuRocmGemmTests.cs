using EidosLoom.Backends.Managed.Tensors;
using EidosLoom.Gpu;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk Q — ROCm/HIP parity for the transposed-B GEMM (DenseOps.MatMulTransposedB):
/// c (m,n) with c[i,j] = dot(a row i, b row j), where b holds n rows of k. This single shape
/// is BOTH the attention-score pattern (q @ k^T at head_dim 64) AND the Linear pattern
/// (y = x @ W^T with the torch weight stored [out_features, in_features]) — the most-used GEMM
/// in the decode ladder. The GPU kernel maps one thread per output element (i, j) and accumulates
/// the length-k dot sequentially, while the managed oracle uses a Vector.FusedMultiplyAdd 8-lane
/// dot, so the accumulation order differs and only FMA rounding can drift (a wrong index or shape
/// would be O(1), not ulp-level). The gate is therefore a tolerance, not bitwise.
/// </summary>
public class GpuRocmGemmTests
{
    [Fact]
    public void MatMulTransposedBF32_MatchesManagedKernel_WhenAvailable()
    {
        RocmComputeContext? context = RocmComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // Square attention-score shapes (q @ k^T at real sequence lengths, head_dim 64)
            // plus non-square Linear-style shapes, including a k that exercises the oracle's
            // scalar tail (k=100 is not a multiple of the 8-lane vector width).
            (int m, int k, int n)[] cases =
            {
                (89, 64, 89),    // attention scores, canonical latent length
                (37, 64, 37),    // attention scores, smaller level
                (64, 128, 256),  // Linear-style non-square
                (32, 100, 48),   // non-square, k not a multiple of 8 (scalar tail)
            };

            foreach ((int m, int k, int n) in cases)
            {
                float[] a = DeterministicMatrix(m * k, seed: (uint)(7 + m * 13 + k));
                float[] b = DeterministicMatrix(n * k, seed: (uint)(101 + n * 29 + k));
                float[] expected = new float[m * n];
                DenseOps.MatMulTransposedB(a, m, k, b, n, expected);

                using RocmBuffer da = RocmBuffer.Allocate(context, m * k);
                using RocmBuffer db = RocmBuffer.Allocate(context, n * k);
                using RocmBuffer dc = RocmBuffer.Allocate(context, m * n);
                da.UploadFrom(a);
                db.UploadFrom(b);

                RocmGemmOps.MatMulTransposedBF32(context, da, db, dc, m, k, n);
                context.Synchronize();

                float[] actual = new float[m * n];
                dc.DownloadTo(actual);

                double maxDiff = MaxAbsDiff(actual, expected);
                Assert.True(maxDiff < 1.0e-3, $"rocm MatMulTransposedB ({m}x{k} * {n}x{k}^T) max abs diff {maxDiff:E2} exceeds 1e-3");
            }
        }
    }

    // ---- helpers (same LCG filler as the other GPU test classes) ----

    private static double MaxAbsDiff(float[] actual, float[] expected)
    {
        double max = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            max = Math.Max(max, Math.Abs(actual[i] - expected[i]));
        }
        return max;
    }

    private static float[] DeterministicMatrix(int count, uint seed)
    {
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