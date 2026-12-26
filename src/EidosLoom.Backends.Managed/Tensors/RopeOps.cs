namespace EidosLoom.Backends.Managed.Tensors;

/// <summary>
/// Rotary position embedding kernels for the pure-managed NCM backend, mirroring
/// the reference models/common.py: precompute_rope_cos_sin builds the tables
/// (inv_freq[j] = 1 / base^(j/half), each frequency duplicated into two adjacent
/// slots) and apply_rotary_emb rotates split-half pairs (dimension d pairs with
/// d + headDim/2). Rows are (position, headDim) fp32, row-major.
/// </summary>
public static class RopeOps
{
    /// <summary>
    /// Builds cos/sin tables for the given positions. Each output row is headDim
    /// wide: slots [0, half) and [half, headDim) hold the same cos/sin of
    /// position * inv_freq[j]. <paramref name="cosOut"/> and <paramref name="sinOut"/>
    /// must each hold positions.Length * headDim floats.
    /// </summary>
    public static void BuildTables(ReadOnlySpan<int> positions, int headDim, float ropeBase, Span<float> cosOut, Span<float> sinOut)
    {
        int half = headDim / 2;
        var invFreq = new float[half];
        for (int j = 0; j < half; j++)
        {
            invFreq[j] = 1f / MathF.Pow(ropeBase, j / (float)half);
        }

        for (int t = 0; t < positions.Length; t++)
        {
            float pos = positions[t];
            for (int j = 0; j < half; j++)
            {
                float f = pos * invFreq[j];
                float c = MathF.Cos(f);
                float s = MathF.Sin(f);
                cosOut[t * headDim + j] = c;
                cosOut[t * headDim + half + j] = c;
                sinOut[t * headDim + j] = s;
                sinOut[t * headDim + half + j] = s;
            }
        }
    }

    /// <summary>
    /// Applies rotary embedding: y[t,d] = x[t,d]*cos[t,d] + rot[t,d]*sin[t,d] where
    /// rot is [-x2, x1] over the two halves of the row (torch apply_rotary_emb).
    /// x and y must not alias — the rotation reads first-half values that in-place
    /// writes would already have overwritten.
    /// </summary>
    public static void Apply(ReadOnlySpan<float> x, int rows, int headDim, ReadOnlySpan<float> cos, ReadOnlySpan<float> sin, Span<float> y)
    {
        int half = headDim / 2;
        for (int t = 0; t < rows; t++)
        {
            int rowBase = t * headDim;
            for (int d = 0; d < headDim; d++)
            {
                float rot = d < half ? -x[rowBase + d + half] : x[rowBase + d - half];
                y[rowBase + d] = x[rowBase + d] * cos[rowBase + d] + rot * sin[rowBase + d];
            }
        }
    }
}