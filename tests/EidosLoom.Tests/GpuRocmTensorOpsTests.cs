using EidosLoom.Backends.Managed.Tensors;
using EidosLoom.Gpu;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk N — ROCm/HIP parity for the decode ladder's non-GEMM kernels: the chunk-K/chunk-L
/// surface (LayerNorm, RmsNorm, row softmax, exact GELU, embedding gather, rotary position
/// embedding, per-row argmax) re-implemented as HIP source that the user-installed hiprtc
/// JIT-compiles for the current AMD GPU. Every fact is gated: with an ROCm runtime present it
/// validates the HIP kernel against the managed CPU kernel (the torch-validated NormOps /
/// ActivationOps / DenseOps / RopeOps the production backend uses) on identical input; without
/// one it asserts the graceful degradation contract (never throws, human-readable reason) — so
/// it runs meaningfully on the GPU-less dev host, a CUDA machine, and an ROCm machine alike,
/// with no silent skips. Reduction order differs from the CPU kernels (tree vs sequential), so
/// the gate is a tolerance, not bitwise equality — last-ulp mean/variance drift is expected.
/// </summary>
public class GpuRocmTensorOpsTests
{
    [Fact]
    public void LayerNormF32_MatchesManagedKernel_WhenAvailable()
    {
        RocmComputeContext? context = RocmComputeContext.TryCreate(out string? reason);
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

                using RocmBuffer deviceX = RocmBuffer.Allocate(context, rows * dim);
                using RocmBuffer deviceW = RocmBuffer.Allocate(context, dim);
                using RocmBuffer deviceB = RocmBuffer.Allocate(context, dim);
                using RocmBuffer deviceY = RocmBuffer.Allocate(context, rows * dim);
                deviceX.UploadFrom(x);
                deviceW.UploadFrom(weight.AsSpan(0, dim));
                deviceB.UploadFrom(bias.AsSpan(0, dim));

                RocmTensorOps.LayerNormF32(context, deviceX, deviceW, deviceB, deviceY, rows, dim, 1e-6f);
                context.Synchronize();

                float[] actual = new float[rows * dim];
                deviceY.DownloadTo(actual);

                double maxDiff = 0;
                for (int i = 0; i < actual.Length; i++)
                {
                    maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
                }

                Assert.True(maxDiff < 1.0e-2, $"rocm LayerNorm (rows={rows}, dim={dim}) max abs diff {maxDiff:E2} exceeds 1e-2");
            }

            // Weight-only variant (the decoder's ln_f has no bias): a null bias
            // buffer means "no affine bias", matching the managed empty-span rule.
            {
                const int rows = 2;
                const int dim = 256;
                float[] x = DeterministicMatrix(rows * dim, seed: 37);
                float[] expected = new float[rows * dim];
                NormOps.LayerNorm(x, expected, rows, dim, weight.AsSpan(0, dim), ReadOnlySpan<float>.Empty, 1e-6f);

                using RocmBuffer deviceX = RocmBuffer.Allocate(context, rows * dim);
                using RocmBuffer deviceW = RocmBuffer.Allocate(context, dim);
                using RocmBuffer deviceY = RocmBuffer.Allocate(context, rows * dim);
                deviceX.UploadFrom(x);
                deviceW.UploadFrom(weight.AsSpan(0, dim));

                RocmTensorOps.LayerNormF32(context, deviceX, deviceW, null, deviceY, rows, dim, 1e-6f);
                context.Synchronize();

                float[] actual = new float[rows * dim];
                deviceY.DownloadTo(actual);

                double maxDiff = 0;
                for (int i = 0; i < actual.Length; i++)
                {
                    maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
                }

                Assert.True(maxDiff < 1.0e-2, $"rocm LayerNorm (weight-only) max abs diff {maxDiff:E2} exceeds 1e-2");
            }
        }
    }

    [Fact]
    public void RmsNormF32_MatchesManagedKernel_WhenAvailable()
    {
        RocmComputeContext? context = RocmComputeContext.TryCreate(out string? reason);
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

                using RocmBuffer deviceX = RocmBuffer.Allocate(context, rows * dim);
                using RocmBuffer deviceW = RocmBuffer.Allocate(context, dim);
                using RocmBuffer deviceY = RocmBuffer.Allocate(context, rows * dim);
                deviceX.UploadFrom(x);
                deviceW.UploadFrom(weight.AsSpan(0, dim));

                RocmTensorOps.RmsNormF32(context, deviceX, deviceW, deviceY, rows, dim, 1e-6f);
                context.Synchronize();

                float[] actual = new float[rows * dim];
                deviceY.DownloadTo(actual);

                double maxDiff = 0;
                for (int i = 0; i < actual.Length; i++)
                {
                    maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
                }

                Assert.True(maxDiff < 1.0e-2, $"rocm RmsNorm (rows={rows}, dim={dim}) max abs diff {maxDiff:E2} exceeds 1e-2");
            }
        }
    }

    [Fact]
    public void SoftmaxRowsF32_MatchesManagedKernel_WhenAvailable()
    {
        RocmComputeContext? context = RocmComputeContext.TryCreate(out string? reason);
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

                using RocmBuffer deviceX = RocmBuffer.Allocate(context, rows * dim);
                using RocmBuffer deviceY = RocmBuffer.Allocate(context, rows * dim);
                deviceX.UploadFrom(x);

                RocmTensorOps.SoftmaxRowsF32(context, deviceX, deviceY, rows, dim);
                context.Synchronize();

                float[] actual = new float[rows * dim];
                deviceY.DownloadTo(actual);

                double maxDiff = 0;
                for (int i = 0; i < actual.Length; i++)
                {
                    maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
                }

                Assert.True(maxDiff < 1.0e-2, $"rocm Softmax (rows={rows}, dim={dim}) max abs diff {maxDiff:E2} exceeds 1e-2");
            }
        }
    }

    [Fact]
    public void GeluF32_MatchesManagedKernel_WhenAvailable()
    {
        RocmComputeContext? context = RocmComputeContext.TryCreate(out string? reason);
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

            using RocmBuffer deviceX = RocmBuffer.Allocate(context, count);
            using RocmBuffer deviceY = RocmBuffer.Allocate(context, count);
            deviceX.UploadFrom(x);

            RocmTensorOps.GeluF32(context, deviceX, deviceY, count);
            context.Synchronize();

            float[] actual = new float[count];
            deviceY.DownloadTo(actual);

            double maxDiff = 0;
            for (int i = 0; i < actual.Length; i++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
            }

            Assert.True(maxDiff < 1.0e-2, $"rocm Gelu max abs diff {maxDiff:E2} exceeds 1e-2");
        }
    }

    [Fact]
    public void EmbeddingF32_MatchesManagedKernel_WhenAvailable()
    {
        RocmComputeContext? context = RocmComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            const int vocab = 16;
            const int dim = 64;
            const int outRows = 7;

            float[] table = DeterministicMatrix(vocab * dim, seed: 61);
            float[] idf = DeterministicMatrix(outRows, seed: 67);
            int[] ids = new int[outRows];
            for (int i = 0; i < outRows; i++)
            {
                ids[i] = (int)(idf[i] * vocab);   // [0,1) * vocab -> [0,vocab)
            }

            float[] expected = new float[outRows * dim];
            DenseOps.Embedding(table, vocab, dim, ids, expected);

            // ids are int32; the buffer memcpy is byte-level, so bit-cast for transport.
            float[] idsAsFloat = new float[outRows];
            for (int i = 0; i < outRows; i++)
            {
                idsAsFloat[i] = BitConverter.Int32BitsToSingle(ids[i]);
            }

            using RocmBuffer deviceTable = RocmBuffer.Allocate(context, vocab * dim);
            using RocmBuffer deviceIds = RocmBuffer.Allocate(context, outRows);
            using RocmBuffer deviceY = RocmBuffer.Allocate(context, outRows * dim);
            deviceTable.UploadFrom(table);
            deviceIds.UploadFrom(idsAsFloat);

            RocmTensorOps.EmbeddingF32(context, deviceTable, deviceIds, deviceY, outRows, dim);
            context.Synchronize();

            float[] actual = new float[outRows * dim];
            deviceY.DownloadTo(actual);

            double maxDiff = 0;
            for (int i = 0; i < actual.Length; i++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
            }

            // A gather is a pure copy — expect it effectively exact.
            Assert.True(maxDiff < 1.0e-6, $"rocm Embedding max abs diff {maxDiff:E2} exceeds 1e-6 (a gather must be exact)");
        }
    }

    [Fact]
    public void RopeApplyF32_MatchesManagedKernel_WhenAvailable()
    {
        RocmComputeContext? context = RocmComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // head_dim=64 is the qk-norm shape; 128 exercises a wider half. Positions
            // are 0..rows-1 (a level's fixed positions), rope base 10000 like the checkpoint.
            (int rows, int headDim)[] shapes = { (6, 64), (2, 128) };

            foreach ((int rows, int headDim) in shapes)
            {
                int[] positions = new int[rows];
                for (int t = 0; t < rows; t++)
                {
                    positions[t] = t;
                }

                float[] cos = new float[rows * headDim];
                float[] sin = new float[rows * headDim];
                RopeOps.BuildTables(positions, headDim, 10000f, cos, sin);

                float[] x = DeterministicMatrix(rows * headDim, seed: (uint)(71 + headDim));
                float[] expected = new float[rows * headDim];
                RopeOps.Apply(x, rows, headDim, cos, sin, expected);

                using RocmBuffer deviceX = RocmBuffer.Allocate(context, rows * headDim);
                using RocmBuffer deviceCos = RocmBuffer.Allocate(context, rows * headDim);
                using RocmBuffer deviceSin = RocmBuffer.Allocate(context, rows * headDim);
                using RocmBuffer deviceY = RocmBuffer.Allocate(context, rows * headDim);
                deviceX.UploadFrom(x);
                deviceCos.UploadFrom(cos);
                deviceSin.UploadFrom(sin);

                RocmTensorOps.RopeApplyF32(context, deviceX, deviceCos, deviceSin, deviceY, rows, headDim);
                context.Synchronize();

                float[] actual = new float[rows * headDim];
                deviceY.DownloadTo(actual);

                double maxDiff = 0;
                for (int i = 0; i < actual.Length; i++)
                {
                    maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
                }

                Assert.True(maxDiff < 1.0e-2, $"rocm Rope (rows={rows}, headDim={headDim}) max abs diff {maxDiff:E2} exceeds 1e-2");
            }
        }
    }

    [Fact]
    public void ArgMaxRowsF32_MatchesManagedKernel_WhenAvailable()
    {
        RocmComputeContext? context = RocmComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // dim=16 is the logit shape; dim=300 exceeds blockDim so threads stride.
            // Each row gets a planted tie (two entries at 2.0, above the [0,1) noise)
            // so first-max tie semantics are exercised deterministically.
            (int rows, int dim)[] shapes = { (5, 16), (2, 300) };

            foreach ((int rows, int dim) in shapes)
            {
                float[] x = DeterministicMatrix(rows * dim, seed: (uint)(73 + dim));
                const int tieA = 3;
                const int tieB = 11;
                for (int r = 0; r < rows; r++)
                {
                    x[r * dim + tieA] = 2.0f;
                    x[r * dim + tieB] = 2.0f;
                }

                int[] expected = new int[rows];
                DenseOps.ArgMaxRows(x, rows, dim, expected);

                using RocmBuffer deviceX = RocmBuffer.Allocate(context, rows * dim);
                using RocmBuffer deviceOut = RocmBuffer.Allocate(context, rows);
                deviceX.UploadFrom(x);

                RocmTensorOps.ArgMaxRowsF32(context, deviceX, deviceOut, rows, dim);
                context.Synchronize();

                float[] raw = new float[rows];
                deviceOut.DownloadTo(raw);
                int[] actual = new int[rows];
                for (int r = 0; r < rows; r++)
                {
                    actual[r] = BitConverter.SingleToInt32Bits(raw[r]);
                }

                for (int r = 0; r < rows; r++)
                {
                    // Indices must match exactly (first-max: the planted tie at 3 and 11
                    // resolves to 3 on both sides).
                    Assert.Equal(expected[r], actual[r]);
                }
            }
        }
    }

    // ---- helpers (same LCG filler as GpuKernelTests / GpuRocmKernelTests) ----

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
}