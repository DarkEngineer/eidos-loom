using EidosLoom.Backends.Managed.Tensors;
using EidosLoom.Gpu;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk O — ROCm/HIP parity for the Phi residual blend's same-length Conv1d
/// (ConvOps.Conv1dSame: k odd, zero padding k/2, torch nn.Conv1d weight layout
/// (outC, inC, k), packed (length, channels) row-major fp32). This is the
/// quant_resi operator applied at every decode level, so it is the most
/// universal of the remaining ladder kernels. Gated: with an ROCm runtime it
/// validates the HIP kernel against the managed CPU oracle on identical input;
/// without one it asserts the graceful degradation contract. The GPU thread
/// maps one output element (position, channel) per thread with the SAME
/// i-then-j accumulation order as the CPU oracle, so only FMA contraction can
/// differ — the gate is a tight tolerance, not bitwise.
/// </summary>
public class GpuRocmConvTests
{
    [Fact]
    public void Conv1dSameF32_MatchesManagedKernel_WhenAvailable()
    {
        RocmComputeContext? context = RocmComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // The Phi-blend shape (inC = outC = 256, k = 3, a full 89-token level)
            // plus smaller / asymmetric / k=5 / no-bias variants for generality.
            (int length, int inC, int outC, int k, bool withBias)[] cases =
            {
                (89, 256, 256, 3, true),   // the real quant_resi Phi shape
                (40, 64, 32, 3, true),     // inC != outC
                (20, 16, 16, 5, true),     // k = 5 -> pad = 2
                (32, 64, 64, 3, false),    // no bias (null pointer)
            };

            foreach ((int length, int inC, int outC, int k, bool withBias) in cases)
            {
                float[] x = DeterministicMatrix(length * inC, seed: (uint)(11 + length + inC));
                float[] w = DeterministicMatrix(outC * inC * k, seed: (uint)(17 + outC * k));
                float[] bias = withBias ? DeterministicMatrix(outC, seed: (uint)(23 + outC)) : [];
                float[] expected = new float[length * outC];
                ConvOps.Conv1dSame(x, length, inC, w, bias, outC, expected);

                using RocmBuffer deviceX = RocmBuffer.Allocate(context, length * inC);
                using RocmBuffer deviceW = RocmBuffer.Allocate(context, outC * inC * k);
                using RocmBuffer deviceY = RocmBuffer.Allocate(context, length * outC);
                deviceX.UploadFrom(x);
                deviceW.UploadFrom(w);

                using RocmBuffer? deviceBias = withBias ? RocmBuffer.Allocate(context, outC) : null;
                deviceBias?.UploadFrom(bias);

                RocmConvOps.Conv1dSameF32(context, deviceX, deviceW, deviceBias, deviceY, length, inC, outC);
                context.Synchronize();

                float[] actual = new float[length * outC];
                deviceY.DownloadTo(actual);

                double maxDiff = 0;
                for (int i = 0; i < actual.Length; i++)
                {
                    maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
                }

                Assert.True(maxDiff < 1.0e-3, $"rocm Conv1dSame (len={length}, inC={inC}, outC={outC}, k={k}, bias={withBias}) max abs diff {maxDiff:E2} exceeds 1e-3");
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