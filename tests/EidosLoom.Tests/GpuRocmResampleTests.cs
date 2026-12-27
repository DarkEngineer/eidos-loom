using EidosLoom.Backends.Managed.Tensors;
using EidosLoom.Gpu;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk P — ROCm/HIP parity for the two resample kernels that gate every coarse→fine
/// level transition (ResampleOps.InterpolateLinear / InterpolateArea, matching
/// torch.nn.functional.interpolate on (length, channels) row-major fp32). The model uses
/// InterpolateLinear to lift a level's soft embedding up to the canonical 89-length latent
/// and InterpolateArea to bring that latent back down to each level's length, always at
/// 256 channels. Both GPU kernels map one thread per output element (position, channel)
/// and reproduce the CPU index arithmetic exactly — linear's align_corners=False source
/// coordinate with left/right clamps, area's floor/ceil adaptive bins with the never-empty
/// guard — so only FMA contraction can drift (and linear interpolation is continuous in the
/// source coordinate, so even a ulp-level src difference moves the output by ~slope·ulp).
/// The gate is therefore a tight tolerance, not bitwise.
/// </summary>
public class GpuRocmResampleTests
{
    [Fact]
    public void InterpolateLinearF32_MatchesManagedKernel_WhenAvailable()
    {
        RocmComputeContext? context = RocmComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // Real level↔canonical transitions (89-length latent, 256 channels) plus
            // identity-length and a small non-integer ratio for generality.
            (int fromLen, int toLen, int channels)[] cases =
            {
                (37, 89, 256),  // upsample: level 37 → canonical 89
                (89, 50, 256),  // downsample: canonical 89 → level 50
                (16, 16, 64),   // identity length
                (10, 7, 32),    // non-integer ratio
            };

            foreach ((int fromLen, int toLen, int channels) in cases)
            {
                float[] x = DeterministicMatrix(fromLen * channels, seed: (uint)(13 + fromLen * 31 + channels));
                float[] expected = new float[toLen * channels];
                ResampleOps.InterpolateLinear(x, fromLen, toLen, channels, expected);

                using RocmBuffer deviceX = RocmBuffer.Allocate(context, fromLen * channels);
                using RocmBuffer deviceY = RocmBuffer.Allocate(context, toLen * channels);
                deviceX.UploadFrom(x);

                RocmResampleOps.InterpolateLinearF32(context, deviceX, deviceY, fromLen, toLen, channels);
                context.Synchronize();

                float[] actual = new float[toLen * channels];
                deviceY.DownloadTo(actual);

                double maxDiff = MaxAbsDiff(actual, expected);
                Assert.True(maxDiff < 1.0e-4, $"rocm InterpolateLinear ({fromLen}→{toLen}, ch={channels}) max abs diff {maxDiff:E2} exceeds 1e-4");
            }
        }
    }

    [Fact]
    public void InterpolateAreaF32_MatchesManagedKernel_WhenAvailable()
    {
        RocmComputeContext? context = RocmComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // Downsample (canonical 89 → level), upsample (empty adaptive bins exercised by
            // out > in), and a small non-integer ratio.
            (int fromLen, int toLen, int channels)[] cases =
            {
                (89, 37, 256),  // downsample: canonical 89 → level 37
                (89, 67, 256),  // downsample: canonical 89 → level 67
                (7, 10, 64),    // upsample: out > in (never-empty guard path)
                (10, 7, 64),    // downsample: non-integer ratio
            };

            foreach ((int fromLen, int toLen, int channels) in cases)
            {
                float[] x = DeterministicMatrix(fromLen * channels, seed: (uint)(29 + fromLen * 17 + channels));
                float[] expected = new float[toLen * channels];
                ResampleOps.InterpolateArea(x, fromLen, toLen, channels, expected);

                using RocmBuffer deviceX = RocmBuffer.Allocate(context, fromLen * channels);
                using RocmBuffer deviceY = RocmBuffer.Allocate(context, toLen * channels);
                deviceX.UploadFrom(x);

                RocmResampleOps.InterpolateAreaF32(context, deviceX, deviceY, fromLen, toLen, channels);
                context.Synchronize();

                float[] actual = new float[toLen * channels];
                deviceY.DownloadTo(actual);

                double maxDiff = MaxAbsDiff(actual, expected);
                Assert.True(maxDiff < 1.0e-4, $"rocm InterpolateArea ({fromLen}→{toLen}, ch={channels}) max abs diff {maxDiff:E2} exceeds 1e-4");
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