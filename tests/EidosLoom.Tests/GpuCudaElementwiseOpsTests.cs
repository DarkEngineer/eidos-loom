using EidosLoom.Gpu;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk W — parity for the decode-ladder glue kernels (GpuElementwiseOps):
/// bias-add (the Linear tail), scale (the soft-embedding temperature) and the
/// two-input affine blend that covers the residual add (1,1), the Phi blend
/// (0.5, 0.5) and the attention-score scale+mask (0.125, 1) in ONE kernel. With
/// these exact power-of-two constants every kernel result is bitwise equal to
/// the managed oracle: the multiplies are exact, so the fma chain (fma(b, beta,
/// 0) then fma(a, alpha, that)) rounds exactly once per element — the same
/// single rounding as the oracle's `alpha*a + beta*b`. The gate is therefore
/// tight, not the 1e-3 FMA-contraction class. Gated: with a CUDA runtime it
/// validates the PTX kernels against inline oracles; without one it asserts the
/// graceful degradation contract.
/// </summary>
public class GpuCudaElementwiseOpsTests
{
    [Fact]
    public void BiasAddF32_MatchesOracle_WhenAvailable()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            (int rows, int cols)[] cases = { (7, 16), (3, 512), (1, 1) };
            foreach ((int rows, int cols) in cases)
            {
                float[] g = DeterministicMatrix(rows * cols, seed: (uint)(11 + rows + cols));
                float[] bias = DeterministicMatrix(cols, seed: (uint)(23 + cols));
                float[] expected = new float[rows * cols];
                for (int r = 0; r < rows; r++)
                {
                    for (int c = 0; c < cols; c++)
                    {
                        expected[r * cols + c] = g[r * cols + c] + bias[c];
                    }
                }

                using GpuBuffer deviceG = GpuBuffer.Allocate(context, rows * cols);
                using GpuBuffer deviceBias = GpuBuffer.Allocate(context, cols);
                using GpuBuffer deviceOut = GpuBuffer.Allocate(context, rows * cols);
                deviceG.UploadFrom(g);
                deviceBias.UploadFrom(bias);

                GpuElementwiseOps.BiasAddF32(context, deviceG, deviceBias, deviceOut, rows, cols);
                context.Synchronize();

                float[] actual = new float[rows * cols];
                deviceOut.DownloadTo(actual);
                AssertNear(expected, actual, $"bias_add rows={rows} cols={cols}");
            }
        }
    }

    [Fact]
    public void ScaleF32_MatchesOracle_WhenAvailable()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            (float alpha, int count)[] cases = { (0.25f, 1024), (1.5f, 322), (0.25f, 1) };
            foreach ((float alpha, int count) in cases)
            {
                float[] x = DeterministicMatrix(count, seed: (uint)(31 + count));
                float[] expected = new float[count];
                for (int i = 0; i < count; i++)
                {
                    expected[i] = alpha * x[i];
                }

                using GpuBuffer deviceX = GpuBuffer.Allocate(context, count);
                using GpuBuffer deviceOut = GpuBuffer.Allocate(context, count);
                deviceX.UploadFrom(x);

                GpuElementwiseOps.ScaleF32(context, deviceX, alpha, deviceOut, count);
                context.Synchronize();

                float[] actual = new float[count];
                deviceOut.DownloadTo(actual);
                AssertNear(expected, actual, $"scale alpha={alpha} count={count}");
            }
        }
    }

    [Fact]
    public void Affine2F32_MatchesOracle_WhenAvailable()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // The three constant pairs the decode ladder actually uses: the
            // residual add (1,1), the Phi blend (0.5, 0.5) and the attention
            // score scale+mask (0.125, 1) — the mask leg carries -inf and 0
            // entries like the real per-level attention masks.
            (float alpha, float beta, bool maskLike)[] cases =
            {
                (1.0f, 1.0f, false),
                (0.5f, 0.5f, false),
                (0.125f, 1.0f, true),
            };

            foreach ((float alpha, float beta, bool maskLike) in cases)
            {
                const int count = 2048;
                float[] a = DeterministicMatrix(count, seed: 41);
                float[] b = DeterministicMatrix(count, seed: 43);
                if (maskLike)
                {
                    // Every 13th entry becomes -inf (upper-triangle-like mask),
                    // the rest stay 0 — the oracle handles -inf identically.
                    for (int i = 0; i < count; i++)
                    {
                        b[i] = (i % 13 == 0) ? float.NegativeInfinity : 0.0f;
                    }
                }

                float[] expected = new float[count];
                for (int i = 0; i < count; i++)
                {
                    expected[i] = alpha * a[i] + beta * b[i];
                }

                using GpuBuffer deviceA = GpuBuffer.Allocate(context, count);
                using GpuBuffer deviceB = GpuBuffer.Allocate(context, count);
                using GpuBuffer deviceOut = GpuBuffer.Allocate(context, count);
                deviceA.UploadFrom(a);
                deviceB.UploadFrom(b);

                GpuElementwiseOps.Affine2F32(context, deviceA, deviceB, alpha, beta, deviceOut, count);
                context.Synchronize();

                float[] actual = new float[count];
                deviceOut.DownloadTo(actual);
                AssertNear(expected, actual, $"affine2 alpha={alpha} beta={beta} maskLike={maskLike}");
            }
        }
    }

    // ---- helpers (same LCG filler as the other GPU test classes) ----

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

    private static void AssertNear(float[] expected, float[] actual, string what)
    {
        double maxDiff = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            // Matching ±inf entries are equal, not NaN apart — the mask-like
            // affine case carries -inf legs on both sides.
            double diff = expected[i] == actual[i] ? 0.0 : Math.Abs(actual[i] - expected[i]);
            maxDiff = Math.Max(maxDiff, diff);
        }

        Assert.True(maxDiff < 1.0e-6, $"{what} max abs diff {maxDiff:E2} exceeds 1e-6 (exact-constant kernels must be effectively exact)");
    }
}