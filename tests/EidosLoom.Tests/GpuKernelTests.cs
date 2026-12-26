using EidosLoom.Gpu;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk G — GPU compute offload (G2-kernels phase 1): device context, buffer memory, and
/// the PTX SGEMM kernel on the CUDA driver API. Every fact is gated: with a GPU present it
/// validates against an independent CPU reference; without one it asserts the graceful
/// degradation contract (never throws, human-readable reason). Runs meaningfully on both
/// the GPU-less dev host and a CUDA machine — no silent skips.
/// </summary>
public class GpuKernelTests
{
    [Fact]
    public void GpuComputeContext_TryCreate_NeverThrows_ReasonWhenUnavailable()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
        }
        else
        {
            Assert.Equal(GpuVendor.Cuda, context.Vendor);
            Assert.False(string.IsNullOrWhiteSpace(context.Device.Name));
            context.Dispose();
        }
    }

    [Fact]
    public void SgemmF32Nn_MatchesCpuReference_WhenAvailable()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            const int m = 48;
            const int n = 40;
            const int k = 56; // deliberately non-square: catches row/col index bugs

            float[] a = DeterministicMatrix(m * k, seed: 1);
            float[] b = DeterministicMatrix(k * n, seed: 2);
            float[] expected = NaiveSgemm(a, b, m, n, k);

            using GpuBuffer deviceA = GpuBuffer.Allocate(context, m * k);
            using GpuBuffer deviceB = GpuBuffer.Allocate(context, k * n);
            using GpuBuffer deviceC = GpuBuffer.Allocate(context, m * n);
            deviceA.UploadFrom(a);
            deviceB.UploadFrom(b);

            GpuKernels.SgemmF32Nn(context, deviceA, deviceB, deviceC, m, n, k);
            context.Synchronize();

            float[] actual = new float[m * n];
            deviceC.DownloadTo(actual);

            double maxDiff = 0;
            bool anyNonZero = false;
            for (int i = 0; i < actual.Length; i++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
                anyNonZero |= actual[i] != 0f;
            }

            Assert.True(anyNonZero, "kernel produced an all-zero output — it did not run");
            Assert.True(maxDiff < 1.0e-2, $"sgemm max abs diff {maxDiff:E2} exceeds 1e-2");
        }
    }

    [Fact]
    public void SgemmF32Nn_ConcurrentCalls_ShareContext_Deterministically()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            const int size = 32;
            float[] a = DeterministicMatrix(size * size, seed: 7);
            float[] b = DeterministicMatrix(size * size, seed: 9);
            float[] expected = NaiveSgemm(a, b, size, size, size);

            Parallel.For(0, 4, _ =>
            {
                using GpuBuffer deviceA = GpuBuffer.Allocate(context, size * size);
                using GpuBuffer deviceB = GpuBuffer.Allocate(context, size * size);
                using GpuBuffer deviceC = GpuBuffer.Allocate(context, size * size);
                deviceA.UploadFrom(a);
                deviceB.UploadFrom(b);

                GpuKernels.SgemmF32Nn(context, deviceA, deviceB, deviceC, size, size, size);
                context.Synchronize();

                float[] actual = new float[size * size];
                deviceC.DownloadTo(actual);
                for (int i = 0; i < actual.Length; i++)
                {
                    Assert.True(Math.Abs(actual[i] - expected[i]) < 1.0e-2, "concurrent sgemm diverged from the CPU reference");
                }
            });
        }
    }

    [Fact]
    public void SgemmF32NnTiled_MatchesCpuReference_WhenAvailable()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // Deliberately NOT tile-aligned: M=100 (3x32+4), N=68 (2x32+4),
            // K=52 (3x16+4) — exercises every boundary guard in the tiled kernel.
            const int m = 100;
            const int n = 68;
            const int k = 52;

            float[] a = DeterministicMatrix(m * k, seed: 11);
            float[] b = DeterministicMatrix(k * n, seed: 13);
            float[] expected = NaiveSgemm(a, b, m, n, k);

            using GpuBuffer deviceA = GpuBuffer.Allocate(context, m * k);
            using GpuBuffer deviceB = GpuBuffer.Allocate(context, k * n);
            using GpuBuffer deviceC = GpuBuffer.Allocate(context, m * n);
            deviceA.UploadFrom(a);
            deviceB.UploadFrom(b);

            GpuKernels.SgemmF32NnTiled(context, deviceA, deviceB, deviceC, m, n, k);
            context.Synchronize();

            float[] actual = new float[m * n];
            deviceC.DownloadTo(actual);

            double maxDiff = 0;
            bool anyNonZero = false;
            for (int i = 0; i < actual.Length; i++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
                anyNonZero |= actual[i] != 0f;
            }

            Assert.True(anyNonZero, "tiled kernel produced an all-zero output — it did not run");
            Assert.True(maxDiff < 1.0e-2, $"tiled sgemm max abs diff {maxDiff:E2} exceeds 1e-2");
        }
    }

    [Fact]
    public void SgemmF32NnTiled_RectSize_MatchesCpuReference_WhenAvailable()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // Tile-aligned but rectangular (M != N != K): catches tile-index
            // transposition bugs that square-size tests cannot see.
            const int m = 96;
            const int n = 64;
            const int k = 128;

            float[] a = DeterministicMatrix(m * k, seed: 17);
            float[] b = DeterministicMatrix(k * n, seed: 19);
            float[] expected = NaiveSgemm(a, b, m, n, k);

            using GpuBuffer deviceA = GpuBuffer.Allocate(context, m * k);
            using GpuBuffer deviceB = GpuBuffer.Allocate(context, k * n);
            using GpuBuffer deviceC = GpuBuffer.Allocate(context, m * n);
            deviceA.UploadFrom(a);
            deviceB.UploadFrom(b);

            GpuKernels.SgemmF32NnTiled(context, deviceA, deviceB, deviceC, m, n, k);
            context.Synchronize();

            float[] actual = new float[m * n];
            deviceC.DownloadTo(actual);

            double maxDiff = 0;
            for (int i = 0; i < actual.Length; i++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
            }

            Assert.True(maxDiff < 1.0e-2, $"tiled sgemm max abs diff {maxDiff:E2} exceeds 1e-2");
        }
    }

    [Fact]
    public void SgemmF32NnBatched_MatchesCpuReference_WhenAvailable()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // Batch of deliberately NOT tile-aligned matrices (M=100, N=68,
            // K=52 — the tiled fact's boundary guards, multiplied through the
            // batch index: catches per-matrix stride/offset bugs).
            const int batch = 3;
            const int m = 100;
            const int n = 68;
            const int k = 52;

            float[] a = new float[batch * m * k];
            float[] b = new float[batch * k * n];
            float[] expected = new float[batch * m * n];
            for (int i = 0; i < batch; i++)
            {
                FillDeterministic(a, i * m * k, m * k, seed: (uint)(11 + i));
                FillDeterministic(b, i * k * n, k * n, seed: (uint)(13 + i));
                float[] block = NaiveSgemm(a.AsSpan(i * m * k, m * k), b.AsSpan(i * k * n, k * n), m, n, k);
                block.CopyTo(expected, i * m * n);
            }

            using GpuBuffer deviceA = GpuBuffer.Allocate(context, batch * m * k);
            using GpuBuffer deviceB = GpuBuffer.Allocate(context, batch * k * n);
            using GpuBuffer deviceC = GpuBuffer.Allocate(context, batch * m * n);
            deviceA.UploadFrom(a);
            deviceB.UploadFrom(b);

            GpuKernels.SgemmF32NnBatched(context, deviceA, deviceB, deviceC, m, n, k, batch);
            context.Synchronize();

            float[] actual = new float[batch * m * n];
            deviceC.DownloadTo(actual);

            double maxDiff = 0;
            bool anyNonZero = false;
            for (int i = 0; i < actual.Length; i++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
                anyNonZero |= actual[i] != 0f;
            }

            Assert.True(anyNonZero, "batched kernel produced an all-zero output — it did not run");
            Assert.True(maxDiff < 1.0e-2, $"batched sgemm max abs diff {maxDiff:E2} exceeds 1e-2");
        }
    }

    [Fact]
    public void SgemmF32NnBatched_BatchOne_MatchesCpuReference_WhenAvailable()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // batch=1 with a rectangular tile-aligned shape: the batch offset
            // must be exactly zero for the first matrix — catches z-index
            // arithmetic bugs that only show up at batch 0.
            const int m = 96;
            const int n = 64;
            const int k = 128;

            float[] a = DeterministicMatrix(m * k, seed: 17);
            float[] b = DeterministicMatrix(k * n, seed: 19);
            float[] expected = NaiveSgemm(a, b, m, n, k);

            using GpuBuffer deviceA = GpuBuffer.Allocate(context, m * k);
            using GpuBuffer deviceB = GpuBuffer.Allocate(context, k * n);
            using GpuBuffer deviceC = GpuBuffer.Allocate(context, m * n);
            deviceA.UploadFrom(a);
            deviceB.UploadFrom(b);

            GpuKernels.SgemmF32NnBatched(context, deviceA, deviceB, deviceC, m, n, k, 1);
            context.Synchronize();

            float[] actual = new float[m * n];
            deviceC.DownloadTo(actual);

            double maxDiff = 0;
            for (int i = 0; i < actual.Length; i++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
            }

            Assert.True(maxDiff < 1.0e-2, $"batched sgemm (batch=1) max abs diff {maxDiff:E2} exceeds 1e-2");
        }
    }

    private static float[] DeterministicMatrix(int count, uint seed)
    {
        float[] matrix = new float[count];
        FillDeterministic(matrix, 0, count, seed);
        return matrix;
    }

    /// <summary>LCG filler writing `count` values into `target` at `offset` (same stream as DeterministicMatrix).</summary>
    private static void FillDeterministic(float[] target, int offset, int count, uint seed)
    {
        uint state = seed;
        for (int i = 0; i < count; i++)
        {
            state = state * 1664525 + 1013904223;
            target[offset + i] = ((state >> 8) & 0xFFFFFF) / 16777216.0f;
        }
    }

    /// <summary>Independent naive oracle (row-major): C = A·B.</summary>
    private static float[] NaiveSgemm(ReadOnlySpan<float> a, ReadOnlySpan<float> b, int m, int n, int k)
    {
        float[] c = new float[m * n];
        for (int row = 0; row < m; row++)
        {
            for (int col = 0; col < n; col++)
            {
                float acc = 0f;
                for (int t = 0; t < k; t++)
                {
                    acc += a[row * k + t] * b[t * n + col];
                }

                c[row * n + col] = acc;
            }
        }

        return c;
    }
}