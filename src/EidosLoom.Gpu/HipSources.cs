namespace EidosLoom.Gpu;

/// <summary>
/// Hand-written HIP kernel sources (chunk M). HIP is C++ SOURCE TEXT — the user-installed
/// ROCm runtime JIT-compiles it through hiprtc at load time, auto-targeting the current AMD
/// GPU, so EidosLoom bundles no native binaries and needs no ROCm toolkit or offline compiler.
/// Each kernel is self-contained (builtins only, no #include) and mirrors the indexing of its
/// CUDA PTX counterpart so both vendors produce identical results.
/// </summary>
internal static class HipSources
{
    /// <summary>
    /// sgemm_f32_nn — C[M,N] = A[M,K] · B[K,N], all row-major fp32, one thread per output
    /// element with a serial k-loop. Mirrors PtxSources.SgemmF32Nn exactly (same tid →
    /// row/col mapping, same accumulation order, same parameter order A, B, C then M, N, K),
    /// so the ROCm and CUDA paths are numerically interchangeable.
    /// </summary>
    public const string SgemmF32Nn = """
extern "C" __global__ void sgemm_f32_nn(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (tid >= total)
    {
        return;
    }

    int row = tid / N;
    int col = tid % N;

    const float* aRow = A + row * K;
    const float* bCol = B + col;
    float acc = 0.0f;
    for (int t = 0; t < K; ++t)
    {
        acc += aRow[t] * bCol[t * N];
    }

    C[row * N + col] = acc;
}
""";
}