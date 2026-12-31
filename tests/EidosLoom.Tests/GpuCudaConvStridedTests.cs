using EidosLoom.Backends.Managed.Tensors;
using EidosLoom.Gpu;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk V — CUDA parity for the learned level-0 downsampler
/// (ConvOps.Conv1dStrided: strided convolution without padding,
/// outLength = (length - k) / stride + 1, torch nn.Conv1d weight layout
/// (outC, inC, k), packed (length, channels) row-major fp32). This is the operator
/// that maps the 89-token level-0 context down to the single level-0 query with
/// k = stride = 89 and a learned bias in coarse-to-fine models (cf > 1); the
/// cf = 1 sudoku/easy model skips it, so this is the parity op that completes the
/// CUDA conv ladder. The parameter contract extends GpuConvOps.Conv1dSameF32's
/// (same pointer block x, w, bias, y, then length, inC, outC, k) with the new
/// stride and outLength appended, so a future ROCm port can mirror it byte for
/// byte. Gated: with a CUDA runtime it validates the PTX kernel against the
/// managed CPU oracle on identical input; without one it asserts the graceful
/// degradation contract.
/// </summary>
public class GpuCudaConvStridedTests
{
    [Fact]
    public void Conv1dStridedF32_MatchesManagedKernel_WhenAvailable()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // The real level-0 downsampler shape (length 89 -> outLength 1,
            // k = stride = 89, inC = outC = 256, learned bias) plus an overlapping
            // strided case, a no-bias case, and a stride-1 case for generality.
            (int length, int inC, int stride, int k, int outC, bool withBias)[] cases =
            {
                (89, 256, 89, 89, 256, true),  // the real learned level-0 downsampler (89 -> 1)
                (37, 16, 2, 5, 8, true),       // stride < k: windows overlap, multi-position output
                (20, 8, 3, 3, 4, false),       // no bias (null pointer), inC != outC
                (10, 4, 1, 3, 6, true),        // stride 1, k > 1
            };

            foreach ((int length, int inC, int stride, int k, int outC, bool withBias) in cases)
            {
                int outLength = (length - k) / stride + 1;
                float[] x = DeterministicMatrix(length * inC, seed: (uint)(11 + length + inC));
                float[] w = DeterministicMatrix(outC * inC * k, seed: (uint)(17 + outC * k));
                float[] bias = withBias ? DeterministicMatrix(outC, seed: (uint)(23 + outC)) : [];
                float[] expected = new float[outLength * outC];
                ConvOps.Conv1dStrided(x, length, inC, w, stride, bias, outC, expected);

                using GpuBuffer deviceX = GpuBuffer.Allocate(context, length * inC);
                using GpuBuffer deviceW = GpuBuffer.Allocate(context, outC * inC * k);
                using GpuBuffer deviceY = GpuBuffer.Allocate(context, outLength * outC);
                deviceX.UploadFrom(x);
                deviceW.UploadFrom(w);

                using GpuBuffer? deviceBias = withBias ? GpuBuffer.Allocate(context, outC) : null;
                deviceBias?.UploadFrom(bias);

                GpuConvStridedOps.Conv1dStridedF32(context, deviceX, deviceW, deviceBias, deviceY, length, inC, stride, outC);
                context.Synchronize();

                float[] actual = new float[outLength * outC];
                deviceY.DownloadTo(actual);

                double maxDiff = 0;
                for (int i = 0; i < actual.Length; i++)
                {
                    maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
                }

                Assert.True(maxDiff < 1.0e-3, $"cuda Conv1dStrided (len={length}, inC={inC}, stride={stride}, k={k}, outC={outC}, bias={withBias}) max abs diff {maxDiff:E2} exceeds 1e-3");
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
}