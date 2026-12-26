namespace EidosLoom.Backends.Managed.Tensors;

/// <summary>
/// 1-D resampling kernels matching torch.nn.functional.interpolate on
/// (length, channels) row-major data: mode="linear" (align_corners=False) and
/// mode="area" (adaptive bin averages; bins may overlap for non-integer ratios,
/// exactly like torch's adaptive pooling). Used for the VQ latent resampling and
/// per-level preview downsampling of the NCM pipeline.
/// </summary>
public static class ResampleOps
{
    /// <summary>Linear interpolation along the length axis: x (fromLen, channels) -> y (toLen, channels).</summary>
    public static void InterpolateLinear(ReadOnlySpan<float> x, int fromLen, int toLen, int channels, Span<float> y)
    {
        float scale = (float)fromLen / toLen;
        for (int d = 0; d < toLen; d++)
        {
            // torch align_corners=False source coordinate, clamped at the left edge
            float src = (d + 0.5f) * scale - 0.5f;
            if (src < 0f)
            {
                src = 0f;
            }

            int lo = (int)src;
            if (lo >= fromLen - 1)
            {
                x.Slice((fromLen - 1) * channels, channels).CopyTo(y.Slice(d * channels, channels));
                continue;
            }

            float lam = src - lo;
            ReadOnlySpan<float> loRow = x.Slice(lo * channels, channels);
            ReadOnlySpan<float> hiRow = x.Slice((lo + 1) * channels, channels);
            Span<float> outRow = y.Slice(d * channels, channels);
            for (int c = 0; c < channels; c++)
            {
                outRow[c] = (1f - lam) * loRow[c] + lam * hiRow[c];
            }
        }
    }

    /// <summary>Adaptive area average along the length axis (torch mode="area").</summary>
    public static void InterpolateArea(ReadOnlySpan<float> x, int fromLen, int toLen, int channels, Span<float> y)
    {
        for (int d = 0; d < toLen; d++)
        {
            // torch adaptive pooling bins: start = floor(i*in/out), end = ceil((i+1)*in/out)
            int start = (int)((long)d * fromLen / toLen);
            int end = (int)((((long)d + 1) * fromLen + toLen - 1) / toLen);
            if (end <= start)
            {
                end = start + 1; // never-empty guard (matches torch for out > in)
            }

            float inv = 1f / (end - start);
            Span<float> outRow = y.Slice(d * channels, channels);
            for (int c = 0; c < channels; c++)
            {
                float sum = 0f;
                for (int l = start; l < end; l++)
                {
                    sum += x[l * channels + c];
                }
                outRow[c] = sum * inv;
            }
        }
    }
}