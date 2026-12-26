namespace EidosLoom.Backends.Managed.Tensors;

/// <summary>
/// 1-D convolution kernels for the pure-managed NCM backend, covering the VQ path:
/// the Phi residual block's same-length Conv1d(k=3, pad=1) and the learned level-0
/// samplers' strided Conv1d / ConvTranspose1d (k=89, s=89 for the 89-token context).
/// Data is packed (length, channels) row-major fp32; weights use torch layouts:
/// Conv1d (outC, inC, k) and ConvTranspose1d (inC, outC, k). Kernel size is inferred
/// from the weight length. Empty bias spans mean "no bias". Correctness-first scalar
/// loops — SIMD is the G1 pass and must not change these signatures.
/// </summary>
public static class ConvOps
{
    /// <summary>
    /// Same-length convolution with zero padding k/2 (odd kernels): x (length, inC)
    /// -> y (length, outC). w is (outC, inC, k) row-major, torch nn.Conv1d layout.
    /// </summary>
    public static void Conv1dSame(ReadOnlySpan<float> x, int length, int inC, ReadOnlySpan<float> w, ReadOnlySpan<float> bias, int outC, Span<float> y)
    {
        int k = w.Length / (outC * inC);
        int pad = k / 2;
        for (int l = 0; l < length; l++)
        {
            for (int o = 0; o < outC; o++)
            {
                float acc = bias.IsEmpty ? 0f : bias[o];
                int wBase = o * inC * k;
                for (int i = 0; i < inC; i++)
                {
                    int wRow = wBase + i * k;
                    for (int j = 0; j < k; j++)
                    {
                        int src = l + j - pad;
                        if ((uint)src < (uint)length)
                        {
                            acc += x[src * inC + i] * w[wRow + j];
                        }
                    }
                }
                y[l * outC + o] = acc;
            }
        }
    }

    /// <summary>
    /// Strided convolution without padding: outLength = (length - k) / stride + 1
    /// (floor, matching torch). The learned level-0 downsampler maps 89 -> 1 with
    /// k = stride = 89. x (length, inC) -> y (outLength, outC); w is (outC, inC, k).
    /// </summary>
    public static void Conv1dStrided(ReadOnlySpan<float> x, int length, int inC, ReadOnlySpan<float> w, int stride, ReadOnlySpan<float> bias, int outC, Span<float> y)
    {
        int k = w.Length / (outC * inC);
        int outLength = (length - k) / stride + 1;
        for (int p = 0; p < outLength; p++)
        {
            int basePos = p * stride;
            for (int o = 0; o < outC; o++)
            {
                float acc = bias.IsEmpty ? 0f : bias[o];
                int wBase = o * inC * k;
                for (int i = 0; i < inC; i++)
                {
                    int wRow = wBase + i * k;
                    for (int j = 0; j < k; j++)
                    {
                        acc += x[(basePos + j) * inC + i] * w[wRow + j];
                    }
                }
                y[p * outC + o] = acc;
            }
        }
    }

    /// <summary>
    /// Strided transposed convolution without padding: outLength = (inLength - 1) *
    /// stride + k. The learned level-0 upsampler maps 1 -> 89 with k = stride = 89.
    /// x (inLength, inC) -> y (outLength, outC); w is (inC, outC, k), torch
    /// nn.ConvTranspose1d layout. Bias is added once per output position.
    /// </summary>
    public static void ConvTranspose1dStrided(ReadOnlySpan<float> x, int inLength, int inC, ReadOnlySpan<float> w, int stride, ReadOnlySpan<float> bias, int outC, Span<float> y)
    {
        int k = w.Length / (inC * outC);
        int outLength = (inLength - 1) * stride + k;

        for (int p = 0; p < outLength; p++)
        {
            for (int o = 0; o < outC; o++)
            {
                y[p * outC + o] = bias.IsEmpty ? 0f : bias[o];
            }
        }

        for (int i = 0; i < inLength; i++)
        {
            for (int j = 0; j < k; j++)
            {
                int outPos = i * stride + j;
                if (outPos >= outLength)
                {
                    continue;
                }
                int yBase = outPos * outC;
                for (int c = 0; c < inC; c++)
                {
                    float xv = x[i * inC + c];
                    int wBase = c * outC * k + j;
                    for (int o = 0; o < outC; o++)
                    {
                        y[yBase + o] += xv * w[wBase + o * k];
                    }
                }
            }
        }
    }
}