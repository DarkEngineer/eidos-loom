using EidosLoom.Gpu;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk M — ROCm/HIP compute offload: the hiprtc JIT context, device memory, and the
/// HIP SGEMM kernel on the AMD HIP runtime (libamdhip64 + libhiprtc). Every fact is
/// gated: with an AMD ROCm runtime present it validates against an independent CPU
/// reference; without one it asserts the graceful degradation contract (never throws,
/// human-readable reason) — so it runs meaningfully on the GPU-less dev host, a CUDA
/// machine, and an ROCm machine alike, with no silent skips.
/// </summary>
public class GpuRocmKernelTests
{
    [Fact]
    public void RocmComputeContext_TryCreate_NeverThrows_ReasonWhenUnavailable()
    {
        RocmComputeContext? context = RocmComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
        }
        else
        {
            Assert.Equal(GpuVendor.Rocm, context.Vendor);
            Assert.False(string.IsNullOrWhiteSpace(context.Device.Name));
            context.Dispose();
        }
    }

    [Fact]
    public void RocmSgemmF32Nn_MatchesCpuReference_WhenAvailable()
    {
        RocmComputeContext? context = RocmComputeContext.TryCreate(out string? reason);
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

            using RocmBuffer deviceA = RocmBuffer.Allocate(context, m * k);
            using RocmBuffer deviceB = RocmBuffer.Allocate(context, k * n);
            using RocmBuffer deviceC = RocmBuffer.Allocate(context, m * n);
            deviceA.UploadFrom(a);
            deviceB.UploadFrom(b);

            RocmKernels.SgemmF32Nn(context, deviceA, deviceB, deviceC, m, n, k);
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
            Assert.True(maxDiff < 1.0e-2, $"rocm sgemm max abs diff {maxDiff:E2} exceeds 1e-2");
        }
    }

    [Fact]
    public void RocmSgemmF32Nn_ConcurrentCalls_ShareContext_Deterministically()
    {
        RocmComputeContext? context = RocmComputeContext.TryCreate(out string? reason);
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
                using RocmBuffer deviceA = RocmBuffer.Allocate(context, size * size);
                using RocmBuffer deviceB = RocmBuffer.Allocate(context, size * size);
                using RocmBuffer deviceC = RocmBuffer.Allocate(context, size * size);
                deviceA.UploadFrom(a);
                deviceB.UploadFrom(b);

                RocmKernels.SgemmF32Nn(context, deviceA, deviceB, deviceC, size, size, size);
                context.Synchronize();

                float[] actual = new float[size * size];
                deviceC.DownloadTo(actual);
                for (int i = 0; i < actual.Length; i++)
                {
                    Assert.True(Math.Abs(actual[i] - expected[i]) < 1.0e-2, "concurrent rocm sgemm diverged from the CPU reference");
                }
            });
        }
    }

    // ---- helpers (same LCG filler + naive oracle as GpuKernelTests) ----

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