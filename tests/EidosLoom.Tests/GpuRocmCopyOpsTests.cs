using EidosLoom.Gpu;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk X — ROCm/HIP parity for the decode-ladder copy kernels (RocmCopyOps):
/// the per-head QKV gather/scatter (strided block copies in and out of the fused
/// Qkv / AttnOut buffers) and the flat block copy (sequence assembly, head-row
/// extraction, trajectory snapshots). All three are pure copies — the gate is
/// "effectively exact", same contract as the embedding gather. The HIP sources
/// mirror the CUDA PTX index arithmetic exactly. Gated: with a ROCm runtime it
/// validates the kernels against inline index oracles; without one it asserts
/// the graceful degradation contract.
/// </summary>
public class GpuRocmCopyOpsTests
{
    [Fact]
    public void HeadGatherF32_MatchesOracle_WhenAvailable()
    {
        RocmComputeContext? context = RocmComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // (rows, srcRowStride, colOff, cols) — the Qkv buffer is rows x
            // (3*G) and each head's q/k/v block is a 64-wide column slice.
            (int rows, int stride, int colOff, int cols)[] cases =
            {
                (5, 16, 3, 4),
                (9, 24, 8, 8),
                (3, 64, 0, 64),   // full-width row (colOff 0)
            };

            foreach ((int rows, int stride, int colOff, int cols) in cases)
            {
                float[] src = DeterministicMatrix(rows * stride, seed: (uint)(17 + rows + stride + colOff + cols));
                float[] expected = new float[rows * cols];
                for (int r = 0; r < rows; r++)
                {
                    for (int c = 0; c < cols; c++)
                    {
                        expected[r * cols + c] = src[r * stride + colOff + c];
                    }
                }

                using RocmBuffer deviceSrc = RocmBuffer.Allocate(context, rows * stride);
                using RocmBuffer deviceDst = RocmBuffer.Allocate(context, rows * cols);
                deviceSrc.UploadFrom(src);

                RocmCopyOps.HeadGatherF32(context, deviceSrc, deviceDst, rows, stride, colOff, cols);
                context.Synchronize();

                float[] actual = new float[rows * cols];
                deviceDst.DownloadTo(actual);
                AssertNear(expected, actual, $"head_gather rows={rows} stride={stride} colOff={colOff} cols={cols}");
            }
        }
    }

    [Fact]
    public void HeadScatterF32_MatchesOracle_WhenAvailable()
    {
        RocmComputeContext? context = RocmComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            (int rows, int cols, int dstStride, int colOff)[] cases =
            {
                (5, 4, 16, 3),
                (9, 8, 24, 8),
                (3, 64, 64, 0),   // full-width row (colOff 0)
            };

            foreach ((int rows, int cols, int dstStride, int colOff) in cases)
            {
                float[] src = DeterministicMatrix(rows * cols, seed: (uint)(29 + rows + cols + dstStride + colOff));
                float[] expected = new float[rows * dstStride];
                for (int r = 0; r < rows; r++)
                {
                    for (int c = 0; c < cols; c++)
                    {
                        expected[r * dstStride + colOff + c] = src[r * cols + c];
                    }
                }

                using RocmBuffer deviceSrc = RocmBuffer.Allocate(context, rows * cols);
                using RocmBuffer deviceDst = RocmBuffer.Allocate(context, rows * dstStride);
                // Zero-fill dst: device memory is not zeroed on the AMD path, and the
                // kernel only writes the scattered columns — the unwritten cells must be
                // deterministic (0) for the full-buffer comparison.
                deviceDst.UploadFrom(new float[rows * dstStride]);
                deviceSrc.UploadFrom(src);

                RocmCopyOps.HeadScatterF32(context, deviceSrc, deviceDst, rows, dstStride, colOff, cols);
                context.Synchronize();

                float[] actual = new float[rows * dstStride];
                deviceDst.DownloadTo(actual);
                AssertNear(expected, actual, $"head_scatter rows={rows} cols={cols} dstStride={dstStride} colOff={colOff}");
            }
        }
    }

    [Fact]
    public void CopyBlockF32_MatchesOracle_WhenAvailable()
    {
        RocmComputeContext? context = RocmComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            (int srcLen, int srcOff, int dstOff, int count)[] cases =
            {
                (16, 3, 7, 11),
                (1024, 0, 0, 1024),   // whole-buffer copy
                (200, 150, 5, 50),    // tail slice
            };

            foreach ((int srcLen, int srcOff, int dstOff, int count) in cases)
            {
                float[] src = DeterministicMatrix(srcLen, seed: (uint)(37 + srcLen + srcOff + dstOff + count));
                float[] expected = new float[dstOff + count];
                Array.Copy(src, srcOff, expected, dstOff, count);

                using RocmBuffer deviceSrc = RocmBuffer.Allocate(context, srcLen);
                using RocmBuffer deviceDst = RocmBuffer.Allocate(context, dstOff + count);
                // Zero-fill dst: the kernel only writes [dstOff, dstOff+count); the cells
                // before the block are device memory and not zeroed on the AMD path.
                deviceDst.UploadFrom(new float[dstOff + count]);
                deviceSrc.UploadFrom(src);

                RocmCopyOps.CopyBlockF32(context, deviceSrc, srcOff, deviceDst, dstOff, count);
                context.Synchronize();

                float[] actual = new float[dstOff + count];
                deviceDst.DownloadTo(actual);
                AssertNear(expected, actual, $"copy_block srcOff={srcOff} dstOff={dstOff} count={count}");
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
            // Matching ±inf entries are equal, not NaN apart — pure copies of
            // finite data never hit this, but the helper mirrors the elementwise
            // tests for consistency.
            double diff = expected[i] == actual[i] ? 0.0 : Math.Abs(actual[i] - expected[i]);
            maxDiff = Math.Max(maxDiff, diff);
        }

        Assert.True(maxDiff < 1.0e-6, $"{what} max abs diff {maxDiff:E2} exceeds 1e-6 (pure copies must be effectively exact)");
    }
}