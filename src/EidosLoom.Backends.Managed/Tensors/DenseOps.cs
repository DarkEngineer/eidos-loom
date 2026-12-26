namespace EidosLoom.Backends.Managed.Tensors;

/// <summary>
/// Dense linear-algebra kernels for the pure-managed NCM backend.
/// All tensors are row-major fp32 spans with explicit shapes. Correctness-first
/// scalar loops — the SIMD pass (Vector&lt;T&gt; / TensorPrimitives) lands with the
/// G1 performance work and must not change these signatures.
/// </summary>
public static class DenseOps
{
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
                ReadOnlySpan<float> wj = w.Slice(j * k, k);
                float acc = bias.IsEmpty ? 0f : bias[j];
                for (int t = 0; t < k; t++)
                {
                    acc += xi[t] * wj[t];
                }
                y[i * n + j] = acc;
            }
        }
    }

    /// <summary>c (m,n) = a (m,k) @ b (k,n); <paramref name="b"/> is row-major (k rows of n).</summary>
    public static void MatMul(ReadOnlySpan<float> a, int m, int k, ReadOnlySpan<float> b, int n, Span<float> c)
    {
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                float acc = 0f;
                for (int t = 0; t < k; t++)
                {
                    acc += a[i * k + t] * b[t * n + j];
                }
                c[i * n + j] = acc;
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
                ReadOnlySpan<float> bj = b.Slice(j * k, k);
                float acc = 0f;
                for (int t = 0; t < k; t++)
                {
                    acc += ai[t] * bj[t];
                }
                c[i * n + j] = acc;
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