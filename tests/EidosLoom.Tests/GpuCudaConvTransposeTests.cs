using EidosLoom.Backends.Managed.Tensors;
using EidosLoom.Gpu;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk U — CUDA parity for the learned level-0 upsampler
/// (ConvOps.ConvTranspose1dStrided: strided transposed convolution without padding,
/// outLength = (inLength-1)*stride + k, torch nn.ConvTranspose1d weight layout
/// (inC, outC, k), packed (length, channels) row-major fp32). This is the operator
/// that maps the single learned level-0 query (length 1) up to the full 89-token
/// context with k = stride = 89 and a learned bias, so it gates the first level of
/// every generation. The NVIDIA counterpart to ROCm chunk R: the PTX kernel mirrors
/// the HIP body exactly (one thread per output element (position, channel) gathering
/// every (input position i, tap j = p - i*stride) in [0, k) and accumulating over
/// the input channels in the oracle's i-then-c order), so only FMA contraction can
/// differ — the gate is a tight tolerance, not bitwise. Gated: with a CUDA runtime
/// it validates the PTX kernel against the managed CPU oracle on identical input;
/// without one it asserts the graceful degradation contract.
/// </summary>
public class GpuCudaConvTransposeTests
{
    [Fact]
    public void ConvTranspose1dStridedF32_MatchesManagedKernel_WhenAvailable()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // The real level-0 upsampler shape (inLength 1 -> outLength 89, k = stride = 89,
            // inC = outC = 256, learned bias) plus an overlapping k>stride case, a no-bias
            // case, and an inC != outC case for generality.
            (int inLength, int inC, int stride, int k, int outC, bool withBias)[] cases =
            {
                (1, 256, 89, 89, 256, true),   // the real learned level-0 upsampler (1 -> 89)
                (2, 8, 2, 5, 4, true),          // k > stride: taps overlap onto shared outputs
                (1, 16, 8, 8, 16, false),       // no bias (null pointer)
                (3, 16, 4, 4, 8, true),         // inC != outC, multi-position input
            };

            foreach ((int inLength, int inC, int stride, int k, int outC, bool withBias) in cases)
            {
                int outLength = (inLength - 1) * stride + k;
                float[] x = DeterministicMatrix(inLength * inC, seed: (uint)(11 + inLength + inC));
                float[] w = DeterministicMatrix(inC * outC * k, seed: (uint)(17 + outC * k));
                float[] bias = withBias ? DeterministicMatrix(outC, seed: (uint)(23 + outC)) : [];
                float[] expected = new float[outLength * outC];
                ConvOps.ConvTranspose1dStrided(x, inLength, inC, w, stride, bias, outC, expected);

                using GpuBuffer deviceX = GpuBuffer.Allocate(context, inLength * inC);
                using GpuBuffer deviceW = GpuBuffer.Allocate(context, inC * outC * k);
                using GpuBuffer deviceY = GpuBuffer.Allocate(context, outLength * outC);
                deviceX.UploadFrom(x);
                deviceW.UploadFrom(w);

                using GpuBuffer? deviceBias = withBias ? GpuBuffer.Allocate(context, outC) : null;
                deviceBias?.UploadFrom(bias);

                GpuConvTransposeOps.ConvTranspose1dStridedF32(context, deviceX, deviceW, deviceBias, deviceY, inLength, inC, stride, outC);
                context.Synchronize();

                float[] actual = new float[outLength * outC];
                deviceY.DownloadTo(actual);

                double maxDiff = 0;
                for (int i = 0; i < actual.Length; i++)
                {
                    maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
                }

                Assert.True(maxDiff < 1.0e-3, $"cuda ConvTranspose1dStrided (inLen={inLength}, inC={inC}, stride={stride}, k={k}, outC={outC}, bias={withBias}) max abs diff {maxDiff:E2} exceeds 1e-3");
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