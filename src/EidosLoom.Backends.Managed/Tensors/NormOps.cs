namespace EidosLoom.Backends.Managed.Tensors;

/// <summary>
/// Normalization kernels for the pure-managed NCM backend. LayerNorm uses the
/// biased variance of torch nn.LayerNorm; RmsNorm skips centering (torch
/// nn.RMSNorm / F.rms_norm). Empty weight/bias spans mean "no affine parameters".
/// </summary>
public static class NormOps
{
    /// <summary>
    /// y = (x - mean) / sqrt(var + eps) [* weight (+ bias)] per row of dim features.
    /// </summary>
    public static void LayerNorm(ReadOnlySpan<float> x, Span<float> y, int rows, int dim, ReadOnlySpan<float> weight, ReadOnlySpan<float> bias, float eps)
    {
        for (int r = 0; r < rows; r++)
        {
            ReadOnlySpan<float> xr = x.Slice(r * dim, dim);
            Span<float> yr = y.Slice(r * dim, dim);

            float mean = 0f;
            for (int t = 0; t < dim; t++)
            {
                mean += xr[t];
            }
            mean /= dim;

            float variance = 0f;
            for (int t = 0; t < dim; t++)
            {
                float d = xr[t] - mean;
                variance += d * d;
            }
            variance /= dim;

            float inv = 1f / MathF.Sqrt(variance + eps);
            for (int t = 0; t < dim; t++)
            {
                float v = (xr[t] - mean) * inv;
                if (!weight.IsEmpty)
                {
                    v *= weight[t];
                }
                if (!bias.IsEmpty)
                {
                    v += bias[t];
                }
                yr[t] = v;
            }
        }
    }

    /// <summary>
    /// y = x / sqrt(mean(x^2) + eps) [* weight] per row — no centering.
    /// </summary>
    public static void RmsNorm(ReadOnlySpan<float> x, Span<float> y, int rows, int dim, ReadOnlySpan<float> weight, float eps)
    {
        for (int r = 0; r < rows; r++)
        {
            ReadOnlySpan<float> xr = x.Slice(r * dim, dim);
            Span<float> yr = y.Slice(r * dim, dim);

            float sumSq = 0f;
            for (int t = 0; t < dim; t++)
            {
                sumSq += xr[t] * xr[t];
            }
            float inv = 1f / MathF.Sqrt(sumSq / dim + eps);
            for (int t = 0; t < dim; t++)
            {
                float v = xr[t] * inv;
                if (!weight.IsEmpty)
                {
                    v *= weight[t];
                }
                yr[t] = v;
            }
        }
    }
}