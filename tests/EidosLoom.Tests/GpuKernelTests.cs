using EidosLoom.Backends.Managed.Tensors;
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

    // ---- Chunk K (G3 phase 3a): the decode ladder's non-GEMM kernels ----
    // Each fact runs the GPU kernel against the managed CPU kernel (the same
    // NormOps/ActivationOps the torch-validated backend uses) on identical
    // input. Reduction order differs (tree vs sequential), so the gate is a
    // tolerance, not bitwise equality — last-ulp mean/variance drift is expected.

    [Fact]
    public void LayerNormF32_MatchesManagedKernel_WhenAvailable()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // dim=512: threads stride twice (transformer hidden). dim=100: below
            // blockDim, so idle threads must contribute zero to the reduction.
            (int rows, int dim)[] shapes = { (5, 512), (3, 100) };
            float[] weight = DeterministicMatrix(512, seed: 23);
            float[] bias = DeterministicMatrix(512, seed: 29);

            foreach ((int rows, int dim) in shapes)
            {
                float[] x = DeterministicMatrix(rows * dim, seed: (uint)(31 + dim));
                float[] expected = new float[rows * dim];
                NormOps.LayerNorm(x, expected, rows, dim, weight.AsSpan(0, dim), bias.AsSpan(0, dim), 1e-6f);

                using GpuBuffer deviceX = GpuBuffer.Allocate(context, rows * dim);
                using GpuBuffer deviceW = GpuBuffer.Allocate(context, dim);
                using GpuBuffer deviceB = GpuBuffer.Allocate(context, dim);
                using GpuBuffer deviceY = GpuBuffer.Allocate(context, rows * dim);
                deviceX.UploadFrom(x);
                deviceW.UploadFrom(weight.AsSpan(0, dim));
                deviceB.UploadFrom(bias.AsSpan(0, dim));

                GpuTensorOps.LayerNormF32(context, deviceX, deviceW, deviceB, deviceY, rows, dim, 1e-6f);
                context.Synchronize();

                float[] actual = new float[rows * dim];
                deviceY.DownloadTo(actual);

                double maxDiff = 0;
                for (int i = 0; i < actual.Length; i++)
                {
                    maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
                }

                Assert.True(maxDiff < 1.0e-2, $"LayerNorm (rows={rows}, dim={dim}) max abs diff {maxDiff:E2} exceeds 1e-2");
            }

            // Weight-only variant (the decoder's ln_f has no bias): a null bias
            // buffer means "no affine bias", matching the managed empty-span rule.
            {
                const int rows = 2;
                const int dim = 256;
                float[] x = DeterministicMatrix(rows * dim, seed: 37);
                float[] expected = new float[rows * dim];
                NormOps.LayerNorm(x, expected, rows, dim, weight.AsSpan(0, dim), ReadOnlySpan<float>.Empty, 1e-6f);

                using GpuBuffer deviceX = GpuBuffer.Allocate(context, rows * dim);
                using GpuBuffer deviceW = GpuBuffer.Allocate(context, dim);
                using GpuBuffer deviceY = GpuBuffer.Allocate(context, rows * dim);
                deviceX.UploadFrom(x);
                deviceW.UploadFrom(weight.AsSpan(0, dim));

                GpuTensorOps.LayerNormF32(context, deviceX, deviceW, null, deviceY, rows, dim, 1e-6f);
                context.Synchronize();

                float[] actual = new float[rows * dim];
                deviceY.DownloadTo(actual);

                double maxDiff = 0;
                for (int i = 0; i < actual.Length; i++)
                {
                    maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
                }

                Assert.True(maxDiff < 1.0e-2, $"LayerNorm (weight-only) max abs diff {maxDiff:E2} exceeds 1e-2");
            }
        }
    }

    [Fact]
    public void RmsNormF32_MatchesManagedKernel_WhenAvailable()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // head_dim=64 (the qk-norm shape, below blockDim) plus a full-block dim=256.
            (int rows, int dim)[] shapes = { (16, 64), (2, 256) };
            float[] weight = DeterministicMatrix(256, seed: 41);

            foreach ((int rows, int dim) in shapes)
            {
                float[] x = DeterministicMatrix(rows * dim, seed: (uint)(43 + dim));
                float[] expected = new float[rows * dim];
                NormOps.RmsNorm(x, expected, rows, dim, weight.AsSpan(0, dim), 1e-6f);

                using GpuBuffer deviceX = GpuBuffer.Allocate(context, rows * dim);
                using GpuBuffer deviceW = GpuBuffer.Allocate(context, dim);
                using GpuBuffer deviceY = GpuBuffer.Allocate(context, rows * dim);
                deviceX.UploadFrom(x);
                deviceW.UploadFrom(weight.AsSpan(0, dim));

                GpuTensorOps.RmsNormF32(context, deviceX, deviceW, deviceY, rows, dim, 1e-6f);
                context.Synchronize();

                float[] actual = new float[rows * dim];
                deviceY.DownloadTo(actual);

                double maxDiff = 0;
                for (int i = 0; i < actual.Length; i++)
                {
                    maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
                }

                Assert.True(maxDiff < 1.0e-2, $"RmsNorm (rows={rows}, dim={dim}) max abs diff {maxDiff:E2} exceeds 1e-2");
            }
        }
    }

    [Fact]
    public void SoftmaxRowsF32_MatchesManagedKernel_WhenAvailable()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // Attention-context shape with a mask: every 6th entry is -inf and
            // must map to 0 after exp, exactly like the CPU kernel. Plus dim=32.
            (int rows, int dim)[] shapes = { (4, 180), (1, 32) };

            foreach ((int rows, int dim) in shapes)
            {
                float[] x = DeterministicMatrix(rows * dim, seed: (uint)(47 + dim));
                for (int r = 0; r < rows; r++)
                {
                    for (int t = 0; t < dim; t += 6)
                    {
                        x[r * dim + t] = float.NegativeInfinity;
                    }
                }

                float[] expected = new float[rows * dim];
                ActivationOps.SoftmaxRows(x, expected, rows, dim);

                using GpuBuffer deviceX = GpuBuffer.Allocate(context, rows * dim);
                using GpuBuffer deviceY = GpuBuffer.Allocate(context, rows * dim);
                deviceX.UploadFrom(x);

                GpuTensorOps.SoftmaxRowsF32(context, deviceX, deviceY, rows, dim);
                context.Synchronize();

                float[] actual = new float[rows * dim];
                deviceY.DownloadTo(actual);

                double maxDiff = 0;
                for (int i = 0; i < actual.Length; i++)
                {
                    maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
                }

                Assert.True(maxDiff < 1.0e-2, $"Softmax (rows={rows}, dim={dim}) max abs diff {maxDiff:E2} exceeds 1e-2");
            }
        }
    }

    [Fact]
    public void GeluF32_MatchesManagedKernel_WhenAvailable()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // count=1000: a 4-block grid with a partial last block. Values mapped
            // to [-3, 3] so the erf odd-symmetry path is exercised (not just x >= 0).
            const int count = 1000;
            float[] raw = DeterministicMatrix(count, seed: 53);
            float[] x = new float[count];
            for (int i = 0; i < count; i++)
            {
                x[i] = raw[i] * 6f - 3f;
            }

            float[] expected = new float[count];
            ActivationOps.Gelu(x, expected);

            using GpuBuffer deviceX = GpuBuffer.Allocate(context, count);
            using GpuBuffer deviceY = GpuBuffer.Allocate(context, count);
            deviceX.UploadFrom(x);

            GpuTensorOps.GeluF32(context, deviceX, deviceY, count);
            context.Synchronize();

            float[] actual = new float[count];
            deviceY.DownloadTo(actual);

            double maxDiff = 0;
            for (int i = 0; i < actual.Length; i++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
            }

            Assert.True(maxDiff < 1.0e-2, $"Gelu max abs diff {maxDiff:E2} exceeds 1e-2");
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