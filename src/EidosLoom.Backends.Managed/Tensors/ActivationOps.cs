namespace EidosLoom.Backends.Managed.Tensors;

/// <summary>
/// Activation and reduction kernels. Softmax is the numerically stable form
/// (row max subtracted before exp). Gelu is the exact erf-based variant that
/// torch.nn.functional.gelu uses by default (approximate='none').
/// </summary>
public static class ActivationOps
{
    private const float InvSqrt2 = 0.70710678f; // 1/sqrt(2), fp32 rounding is within tolerance

    /// <summary>Row-wise softmax over a (rows, dim) tensor.</summary>
    public static void SoftmaxRows(ReadOnlySpan<float> x, Span<float> y, int rows, int dim)
    {
        for (int r = 0; r < rows; r++)
        {
            ReadOnlySpan<float> xr = x.Slice(r * dim, dim);
            Span<float> yr = y.Slice(r * dim, dim);

            float max = xr[0];
            for (int t = 1; t < dim; t++)
            {
                if (xr[t] > max)
                {
                    max = xr[t];
                }
            }

            float sum = 0f;
            for (int t = 0; t < dim; t++)
            {
                float e = MathF.Exp(xr[t] - max);
                yr[t] = e;
                sum += e;
            }

            float inv = 1f / sum;
            for (int t = 0; t < dim; t++)
            {
                yr[t] *= inv;
            }
        }
    }

    /// <summary>Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))).</summary>
    public static void Gelu(ReadOnlySpan<float> x, Span<float> y)
    {
        for (int i = 0; i < x.Length; i++)
        {
            y[i] = 0.5f * x[i] * (1f + Erf(x[i] * InvSqrt2));
        }
    }

    /// <summary>
    /// erf via the Abramowitz-Stegun 7.1.26 approximation (max absolute error
    /// 1.5e-7) with odd symmetry. If exact-code agreement later demands more
    /// precision, swap in a higher-order rational form — the signature stays.
    /// </summary>
    public static float Erf(float x)
    {
        const float P = 0.3275911f;
        const float A1 = 0.254829592f;
        const float A2 = -0.284496736f;
        const float A3 = 1.421413741f;
        const float A4 = -1.453152027f;
        const float A5 = 1.061405429f;

        float sign = x < 0 ? -1f : 1f;
        float ax = MathF.Abs(x);
        float t = 1f / (1f + P * ax);
        float poly = t * (A1 + t * (A2 + t * (A3 + t * (A4 + t * A5))));
        float e = 1f - poly * MathF.Exp(-ax * ax);
        return sign * e;
    }
}