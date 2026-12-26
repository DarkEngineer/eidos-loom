using System.Numerics;

namespace EidosLoom.Backends.Managed.Tensors;

/// <summary>
/// Dense linear-algebra kernels for the pure-managed NCM backend.
/// All tensors are row-major fp32 spans with explicit shapes. Dot products use
/// System.Numerics.Vector FMA lanes (TensorPrimitives is absent from this BCL
/// lineage); signatures are frozen — the wider G1 performance pass covers the
/// remaining kernels (norm/conv/resample/rope).
/// </summary>
public static class DenseOps
{
    /// <summary>Dot product of equal-length spans: SIMD FMA lanes + scalar tail.</summary>
    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        Vector<float> acc = Vector<float>.Zero;
        int i = 0;
        int lanes = Vector<float>.Count;
        for (; i + lanes <= a.Length; i += lanes)
        {
            acc = Vector.FusedMultiplyAdd(new Vector<float>(a.Slice(i)), new Vector<float>(b.Slice(i)), acc);
        }

        float sum = 0f;
        for (int t = 0; t < lanes; t++)
        {
            sum += acc[t];
        }

        for (; i < a.Length; i++)
        {
            sum += a[i] * b[i];
        }

        return sum;
    }

    /// <summary>
    /// y (m,n) = x (m,k) @ w(n,k)^T + bias(n). <paramref name="w"/> uses the torch
    /// nn.Linear layout (out_features, in_features), row-major. An empty
    /// <paramref name="bias"/> span means "no bias".
    /// </summary>
    public static void Linear(ReadOnlySpan<float> x, int m, int k, ReadOnlySpan<float> w, int n, ReadOnlySpan<float> bias, Span<float> y)
    {
        for (int i = 0; i < m; i++)
        {
            ReadOnlySpan<float> xi = x.Slice(i * k, k);
            for (int j = 0; j < n; j++)
            {
                float acc = bias.IsEmpty ? 0f : bias[j];
                acc += Dot(xi, w.Slice(j * k, k));
                y[i * n + j] = acc;
            }
        }
    }

    /// <summary>c (m,n) = a (m,k) @ b (k,n); <paramref name="b"/> is row-major (k rows of n).</summary>
    public static void MatMul(ReadOnlySpan<float> a, int m, int k, ReadOnlySpan<float> b, int n, Span<float> c)
    {
        // Transpose b into (n,k) so every inner product is a contiguous dot.
        Span<float> bt = k * n <= 8192 ? stackalloc float[k * n] : new float[k * n];
        for (int t = 0; t < k; t++)
        {
            ReadOnlySpan<float> brow = b.Slice(t * n, n);
            for (int j = 0; j < n; j++)
            {
                bt[j * k + t] = brow[j];
            }
        }

        for (int i = 0; i < m; i++)
        {
            ReadOnlySpan<float> ai = a.Slice(i * k, k);
            for (int j = 0; j < n; j++)
            {
                c[i * n + j] = Dot(ai, bt.Slice(j * k, k));
            }
        }
    }

    /// <summary>
    /// c (m,n) with c[i,j] = dot(a row i, b row j); <paramref name="b"/> holds n rows
    /// of k (transposed-B GEMM — the linear/attention score pattern).
    /// </summary>
    public static void MatMulTransposedB(ReadOnlySpan<float> a, int m, int k, ReadOnlySpan<float> b, int n, Span<float> c)
    {
        for (int i = 0; i < m; i++)
        {
            ReadOnlySpan<float> ai = a.Slice(i * k, k);
            for (int j = 0; j < n; j++)
            {
                c[i * n + j] = Dot(ai, b.Slice(j * k, k));
            }
        }
    }

    /// <summary>Gathers rows: out (ids.Length, dim) from table (vocab, dim).</summary>
    public static void Embedding(ReadOnlySpan<float> table, int vocab, int dim, ReadOnlySpan<int> ids, Span<float> rows)
    {
        for (int i = 0; i < ids.Length; i++)
        {
            int id = ids[i];
            if ((uint)id >= (uint)vocab)
            {
                throw new ArgumentOutOfRangeException(nameof(ids), $"id {id} outside [0,{vocab})");
            }
            table.Slice(id * dim, dim).CopyTo(rows.Slice(i * dim, dim));
        }
    }

    /// <summary>Index of the first maximal value (numpy/torch argmax tie semantics).</summary>
    public static int ArgMax(ReadOnlySpan<float> row)
    {
        int best = 0;
        float bestVal = row[0];
        for (int i = 1; i < row.Length; i++)
        {
            if (row[i] > bestVal)
            {
                bestVal = row[i];
                best = i;
            }
        }
        return best;
    }

    /// <summary>Per-row argmax over a (rows, dim) tensor.</summary>
    public static void ArgMaxRows(ReadOnlySpan<float> x, int rows, int dim, Span<int> outIdx)
    {
        for (int r = 0; r < rows; r++)
        {
            outIdx[r] = ArgMax(x.Slice(r * dim, dim));
        }
    }
}