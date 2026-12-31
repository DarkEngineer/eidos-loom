namespace EidosLoom.Gpu;

/// <summary>
/// Hand-written HIP kernel sources (chunks M + N). HIP is C++ SOURCE TEXT — the user-installed
/// ROCm runtime JIT-compiles it through hiprtc at load time, auto-targeting the current AMD
/// GPU, so EidosLoom bundles no native binaries and needs no ROCm toolkit or offline compiler.
/// Each kernel is self-contained (builtins + standard device math only, no #include) and mirrors
/// the indexing / reduction semantics of its CUDA PTX counterpart so both vendors produce
/// identical results. Reduction kernels park every __syncthreads() at the reconvergence point
/// (outside any divergent `tid < stride` branch) so idle threads still reach the block barrier —
/// the chunk-K idiom, which HIP C expresses naturally.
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

    /// <summary>
    /// ln_f32 — LayerNorm per row: y = (x - mean) / sqrt(var + eps) [* weight (+ bias)], the
    /// biased-variance form of torch nn.LayerNorm. Two shared-memory tree reductions (row sum,
    /// then sum of squared deviations); one block (256 threads) per row, threads stride the row
    /// so any dim works. A null weight/bias pointer means "no affine parameter". Mirrors
    /// PtxSources.LnF32. Parameters: pointers x, y, w, b (u64), then dim (i32) and eps (f32).
    /// </summary>
    public const string LnF32 = """
extern "C" __global__ void ln_f32(
    const float* __restrict__ x, float* __restrict__ y,
    const float* __restrict__ w, const float* __restrict__ b,
    int dim, float eps)
{
    __shared__ float red[256];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = row * dim;
    const bool hasW = (w != nullptr);
    const bool hasB = (b != nullptr);

    // phase 1: row sum -> mean
    float sum = 0.0f;
    for (int t = tid; t < dim; t += 256)
    {
        sum += x[base + t];
    }
    red[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1)
    {
        if (tid < stride) { red[tid] += red[tid + stride]; }
        __syncthreads();
    }
    const float mean = red[0] / (float)dim;
    __syncthreads();

    // phase 2: sum of squared deviations -> variance
    float sq = 0.0f;
    for (int t = tid; t < dim; t += 256)
    {
        float d = x[base + t] - mean;
        sq += d * d;
    }
    red[tid] = sq;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1)
    {
        if (tid < stride) { red[tid] += red[tid + stride]; }
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(red[0] / (float)dim + eps);

    // phase 3: normalize (+ optional affine)
    for (int t = tid; t < dim; t += 256)
    {
        float v = (x[base + t] - mean) * inv;
        if (hasW) { v *= w[t]; }
        if (hasB) { v += b[t]; }
        y[base + t] = v;
    }
}
""";

    /// <summary>
    /// rmsnorm_f32 — RmsNorm per row: y = x / sqrt(mean(x^2) + eps) [* weight], no centering,
    /// no bias. A single shared-memory tree reduction; one block per row. A null weight pointer
    /// means "no affine parameter". Mirrors PtxSources.RmsNormF32. Parameters: pointers x, y, w
    /// (u64), then dim (i32) and eps (f32).
    /// </summary>
    public const string RmsNormF32 = """
extern "C" __global__ void rmsnorm_f32(
    const float* __restrict__ x, float* __restrict__ y,
    const float* __restrict__ w, int dim, float eps)
{
    __shared__ float red[256];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = row * dim;
    const bool hasW = (w != nullptr);

    float sq = 0.0f;
    for (int t = tid; t < dim; t += 256)
    {
        float v = x[base + t];
        sq += v * v;
    }
    red[tid] = sq;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1)
    {
        if (tid < stride) { red[tid] += red[tid + stride]; }
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(red[0] / (float)dim + eps);

    for (int t = tid; t < dim; t += 256)
    {
        float v = x[base + t] * inv;
        if (hasW) { v *= w[t]; }
        y[base + t] = v;
    }
}
""";

    /// <summary>
    /// softmax_rows_f32 — numerically stable row softmax (row max subtracted before exp),
    /// matching the managed ActivationOps.SoftmaxRows. -inf inputs map to 0 after exp, so
    /// additive attention masks need no special handling. Three phases (row max, sum of
    /// exp(x - max), normalize), one block per row. Mirrors PtxSources.SoftmaxRowsF32.
    /// Parameters: pointers x, y (u64), then dim (i32).
    /// </summary>
    public const string SoftmaxRowsF32 = """
extern "C" __global__ void softmax_rows_f32(
    const float* __restrict__ x, float* __restrict__ y, int dim)
{
    __shared__ float red[256];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = row * dim;

    // phase 1: row max. Negative infinity via the IEEE-754 bit pattern: hiprtc's
    // self-contained mode has no <math.h>, so the INFINITY macro is unavailable (the
    // math FUNCTIONS sqrtf/erff/expf are compiler-provided and fine).
    union { unsigned int bits; float value; } negInfUnion;
    negInfUnion.bits = 0xff800000u;
    float mx = negInfUnion.value;
    for (int t = tid; t < dim; t += 256)
    {
        float v = x[base + t];
        if (v > mx) { mx = v; }
    }
    red[tid] = mx;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            float other = red[tid + stride];
            if (other > red[tid]) { red[tid] = other; }
        }
        __syncthreads();
    }
    const float rowMax = red[0];
    __syncthreads();

    // phase 2: sum of exp(x - max)
    float sum = 0.0f;
    for (int t = tid; t < dim; t += 256)
    {
        sum += expf(x[base + t] - rowMax);
    }
    red[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1)
    {
        if (tid < stride) { red[tid] += red[tid + stride]; }
        __syncthreads();
    }
    const float inv = 1.0f / red[0];

    // phase 3: y = exp(x - max) * inv
    for (int t = tid; t < dim; t += 256)
    {
        y[base + t] = expf(x[base + t] - rowMax) * inv;
    }
}
""";

    /// <summary>
    /// gelu_f32 — exact GELU: y = 0.5 * x * (1 + erf(x / sqrt(2))), elementwise (one thread per
    /// element), using the accurate device erf (erff). Matches the managed ActivationOps.Gelu
    /// (the Abramowitz-Stegun erf and erff agree to ~1e-7, far inside the 1e-2 gate). Mirrors
    /// PtxSources.GeluF32. Parameters: pointers x, y (u64), then count (i32); grid =
    /// ceil(count / 256).
    /// </summary>
    public const string GeluF32 = """
extern "C" __global__ void gelu_f32(
    const float* __restrict__ x, float* __restrict__ y, int count)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) { return; }
    const float xv = x[idx];
    const float e = erff(xv * 0.70710678118654752440f);
    y[idx] = 0.5f * xv * (1.0f + e);
}
""";

    /// <summary>
    /// embedding_gather — y[i, d] = table[ids[i], d], the code/token embedding gather
    /// (DenseOps.Embedding). One block per output row (grid = outRows); the block's threads
    /// stride the row so any dim works. ids are int32 token ids (non-negative). A pure copy, so
    /// the result is bitwise exact. Mirrors PtxSources.EmbeddingGather. Parameters: pointers
    /// table, ids, y (u64), then dim (i32).
    /// </summary>
    public const string EmbeddingGather = """
extern "C" __global__ void embedding_gather(
    const float* __restrict__ table, const int* __restrict__ ids,
    float* __restrict__ y, int dim)
{
    const int row = blockIdx.x;
    const int id = ids[row];
    const int tableBase = id * dim;
    const int outBase = row * dim;
    for (int d = threadIdx.x; d < dim; d += 256)
    {
        y[outBase + d] = table[tableBase + d];
    }
}
""";

    /// <summary>
    /// rope_apply — rotary position embedding, split-half rotation (RopeOps.Apply): the cos/sin
    /// tables are built CPU-side and uploaded; this applies y[t,d] = x[t,d]*cos[t,d] +
    /// rot*sin[t,d] with rot = d &lt; half ? -x[t,d+half] : x[t,d-half]. One block per row
    /// (grid = rows); threads stride the head_dim. Mirrors PtxSources.RopeApply. Parameters:
    /// pointers x, cos, sin, y (u64), then headDim (i32, even).
    /// </summary>
    public const string RopeApply = """
extern "C" __global__ void rope_apply(
    const float* __restrict__ x, const float* __restrict__ cosT,
    const float* __restrict__ sinT, float* __restrict__ y, int headDim)
{
    const int row = blockIdx.x;
    const int base = row * headDim;
    const int half = headDim / 2;
    for (int d = threadIdx.x; d < headDim; d += 256)
    {
        const int partner = (d < half) ? (d + half) : (d - half);
        const float xv = x[base + d];
        const float rotRaw = x[base + partner];
        const float rot = (d < half) ? -rotRaw : rotRaw;
        y[base + d] = xv * cosT[base + d] + rot * sinT[base + d];
    }
}
""";

    /// <summary>
    /// argmax_rows — per-row first-max index (DenseOps.ArgMaxRows): out[row] = the smallest
    /// column index attaining the row maximum (ties resolve to the FIRST index, matching the
    /// managed strict `>` scan). One block per row (grid = rows); 256 threads stride the row
    /// tracking a local (value, index), then combine through a shared tree reduction (larger
    /// value wins; equal value → smaller index). The barrier sits at the reconvergence point.
    /// The index is written as u32 (callers bit-cast on download). Mirrors PtxSources.ArgMaxRows.
    /// Parameters: pointers x, out (u64), then dim (i32).
    /// </summary>
    public const string ArgMaxRows = """
extern "C" __global__ void argmax_rows(
    const float* __restrict__ x, unsigned* __restrict__ out, int dim)
{
    __shared__ float redVal[256];
    __shared__ unsigned redIdx[256];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = row * dim;

    // Negative infinity via the IEEE-754 bit pattern (hiprtc self-contained mode has no
    // <math.h>, so the INFINITY macro is unavailable).
    union { unsigned int bits; float value; } negInfUnion;
    negInfUnion.bits = 0xff800000u;
    float bestVal = negInfUnion.value;
    int bestIdx = 0;
    for (int d = tid; d < dim; d += 256)
    {
        float v = x[base + d];
        if (v > bestVal) { bestVal = v; bestIdx = d; }
    }
    redVal[tid] = bestVal;
    redIdx[tid] = (unsigned)bestIdx;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            const float ov = redVal[tid + stride];
            const unsigned oidx = redIdx[tid + stride];
            if (ov > redVal[tid] || (ov == redVal[tid] && oidx < redIdx[tid]))
            {
                redVal[tid] = ov;
                redIdx[tid] = oidx;
            }
        }
        __syncthreads();
    }

    if (tid == 0) { out[row] = redIdx[0]; }
}
""";

    /// <summary>
    /// conv1d_same_f32 — same-length 1-D convolution with zero padding k/2 (odd kernels),
    /// matching the managed ConvOps.Conv1dSame (the quant_resi Phi blend applied at every
    /// decode level). x (length, inC) -> y (length, outC); w is torch nn.Conv1d layout
    /// (outC, inC, k); a null bias pointer means "no bias". One thread per output element
    /// (position, channel) with the SAME i-then-j accumulation order as the CPU oracle, so
    /// only FMA contraction can differ from it. Parameters: pointers x, w, bias, y (u64),
    /// then length, inC, outC, k (i32); grid = ceil(length*outC / 256).
    /// </summary>
    public const string Conv1dSameF32 = """
extern "C" __global__ void conv1d_same_f32(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ bias, float* __restrict__ y,
    int length, int inC, int outC, int k)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = length * outC;
    if (tid >= total) { return; }
    const int l = tid / outC;
    const int o = tid % outC;
    const int pad = k / 2;
    float acc = (bias != nullptr) ? bias[o] : 0.0f;
    const int wBase = o * inC * k;
    for (int i = 0; i < inC; i++)
    {
        const int wRow = wBase + i * k;
        for (int j = 0; j < k; j++)
        {
            const int src = l + j - pad;
            if ((unsigned)src < (unsigned)length)
            {
                acc += x[src * inC + i] * w[wRow + j];
            }
        }
    }
    y[l * outC + o] = acc;
}
""";

    /// <summary>
    /// conv_transpose1d_strided_f32 — strided transposed 1-D convolution WITHOUT padding,
    /// matching the managed ConvOps.ConvTranspose1dStrided (the learned level-0 upsampler that
    /// maps the single level-0 query — length 1 — up to the full context with k = stride).
    /// x (inLength, inC) -> y (outLength, outC) with outLength = (inLength-1)*stride + k; w is
    /// torch nn.ConvTranspose1d layout (inC, outC, k); a null bias pointer means "no bias".
    /// One thread per output element (position p, channel o) GATHERS every (input position i,
    /// tap j) with i*stride + j == p — tap j = p - i*stride, skipped when outside [0, k) — and
    /// accumulates x[i*inC+c] * w[(c*outC+o)*k + j] over the input channels in the SAME i-then-c
    /// order as the CPU oracle, so only FMA contraction can differ. Parameters: pointers x, w,
    /// bias, y (u64), then inLength, inC, stride, outC, k, outLength (i32); grid =
    /// ceil(outLength*outC / 256).
    /// </summary>
    public const string ConvTranspose1dStridedF32 = """
extern "C" __global__ void conv_transpose1d_strided_f32(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ bias, float* __restrict__ y,
    int inLength, int inC, int stride, int outC, int k, int outLength)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = outLength * outC;
    if (tid >= total) { return; }
    const int p = tid / outC;
    const int o = tid % outC;
    float acc = (bias != nullptr) ? bias[o] : 0.0f;
    for (int i = 0; i < inLength; i++)
    {
        const int j = p - i * stride;
        if (j < 0 || j >= k) { continue; }
        for (int c = 0; c < inC; c++)
        {
            acc += x[i * inC + c] * w[(c * outC + o) * k + j];
        }
    }
    y[p * outC + o] = acc;
}
""";

    /// <summary>
    /// interpolate_linear_f32 — linear interpolation along the length axis (torch
    /// interpolate mode="linear", align_corners=False), matching the managed
    /// ResampleOps.InterpolateLinear: x (fromLen, channels) -> y (toLen, channels), packed
    /// row-major fp32. Source coordinate src = (d+0.5)*scale - 0.5 with scale = fromLen/toLen,
    /// clamped at the left edge; the last source row is clamped when lo >= fromLen-1; otherwise
    /// (1-lam)*x[lo] + lam*x[lo+1]. One thread per output element (position, channel); grid =
    /// ceil(toLen*channels / 256). Parameters: pointers x, y (u64), then fromLen, toLen, channels
    /// (i32). Linear interpolation is continuous in src, so only FMA contraction can drift vs the
    /// CPU oracle (by ~slope*ulp), never a row jump.
    /// </summary>
    public const string InterpolateLinearF32 = """
extern "C" __global__ void interpolate_linear_f32(
    const float* __restrict__ x, float* __restrict__ y,
    int fromLen, int toLen, int channels)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = toLen * channels;
    if (tid >= total) { return; }
    const int d = tid / channels;
    const int c = tid % channels;
    const float scale = (float)fromLen / (float)toLen;
    float src = (d + 0.5f) * scale - 0.5f;
    if (src < 0.0f) { src = 0.0f; }
    const int lo = (int)src;
    if (lo >= fromLen - 1)
    {
        y[d * channels + c] = x[(fromLen - 1) * channels + c];
        return;
    }
    const float lam = src - (float)lo;
    y[d * channels + c] = (1.0f - lam) * x[lo * channels + c] + lam * x[(lo + 1) * channels + c];
}
""";

    /// <summary>
    /// interpolate_area_f32 — adaptive area average along the length axis (torch
    /// interpolate mode="area"), matching the managed ResampleOps.InterpolateArea: bins are
    /// start = floor(d*fromLen/toLen), end = ceil((d+1)*fromLen/toLen) with a never-empty guard
    /// (end = start+1 when they collide, the out > in case), each output = the bin mean. Bin
    /// bounds use 64-bit integer math exactly like the CPU oracle. One thread per output element;
    /// grid = ceil(toLen*channels / 256). Parameters: pointers x, y (u64), then fromLen, toLen,
    /// channels (i32). The per-channel sum runs in the same sequential order as the CPU oracle.
    /// </summary>
    public const string InterpolateAreaF32 = """
extern "C" __global__ void interpolate_area_f32(
    const float* __restrict__ x, float* __restrict__ y,
    int fromLen, int toLen, int channels)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = toLen * channels;
    if (tid >= total) { return; }
    const int d = tid / channels;
    const int c = tid % channels;
    int start = (int)((long long)d * fromLen / toLen);
    const long long endNum = ((long long)d + 1) * fromLen + toLen - 1;
    int end = (int)(endNum / toLen);
    if (end <= start) { end = start + 1; }
    const float inv = 1.0f / (float)(end - start);
    float sum = 0.0f;
    for (int l = start; l < end; l++)
    {
        sum += x[l * channels + c];
    }
    y[d * channels + c] = sum * inv;
}
""";

    /// <summary>
    /// matmul_transposed_b_f32 — the transposed-B GEMM (DenseOps.MatMulTransposedB): c (m,n) with
    /// c[i,j] = dot(a row i, b row j), a (m,k) and b (n,k) row-major fp32. This single shape is BOTH
    /// the attention-score pattern (q @ k^T at head_dim 64) AND the Linear pattern (y = x @ W^T with the
    /// torch weight stored [out_features, in_features]). One thread per output element (i, j); grid =
    /// ceil(m*n / 256). The managed oracle accumulates with an 8-lane Vector.FusedMultiplyAdd dot, so the
    /// sequential in-kernel dot differs only by FMA rounding — the parity gate is a tolerance, not
    /// bitwise. Parameters: pointers a, b, c (u64), then m, k, n (i32).
    /// </summary>
    public const string MatMulTransposedBF32 = """
extern "C" __global__ void matmul_transposed_b_f32(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c,
    int m, int k, int n)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = m * n;
    if (tid >= total) { return; }
    const int i = tid / n;
    const int j = tid % n;
    float acc = 0.0f;
    for (int kk = 0; kk < k; kk++)
    {
        acc += a[i * k + kk] * b[j * k + kk];
    }
    c[i * n + j] = acc;
}
""";

    /// <summary>
    /// bias_add_f32 — out[tid] = g[tid] + bias[tid % cols]: the Linear tail the
    /// decode ladder needs beside the GEMMs (every DenseOps.Linear is a
    /// transposed-B GEMM plus a per-column bias add). One thread per element;
    /// out may alias g (in-place — the ladder does exactly that on the prefix
    /// embedding, so no __restrict__ here). Mirrors PtxSources.BiasAddF32;
    /// parameters: pointers g, bias, out, then rows, cols.
    /// </summary>
    public const string BiasAddF32 = """
extern "C" __global__ void bias_add_f32(
    const float* g, const float* bias, float* out,
    int rows, int cols)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * cols;
    if (tid >= total) { return; }
    out[tid] = g[tid] + bias[tid % cols];
}
""";

    /// <summary>
    /// scale_f32 — out[i] = alpha * x[i]: the soft-embedding temperature scale
    /// (logits / softTemperature with alpha = 1/T exact for T = 4). One thread
    /// per element. Mirrors PtxSources.ScaleF32; parameters: pointers x, out,
    /// then count, alpha.
    /// </summary>
    public const string ScaleF32 = """
extern "C" __global__ void scale_f32(
    const float* x, float* out,
    int count, float alpha)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) { return; }
    out[tid] = alpha * x[tid];
}
""";

    /// <summary>
    /// affine2_f32 — out = a * alpha + b * beta via fmaf(b, beta, 0) then
    /// fmaf(a, alpha, that): ONE kernel for the decode ladder's three two-input
    /// blends — the residual add (1,1), the Phi blend (0.5, 0.5) and the
    /// attention-score scale+mask (0.125, 1). With the ladder's exact
    /// power-of-two constants both multiplies are exact, so the chain rounds
    /// exactly once per element — bitwise equal to the managed oracles and to
    /// the CUDA PTX body. One thread per element; out may alias a or b. Mirrors
    /// PtxSources.Affine2F32; parameters: pointers a, b, out, then count,
    /// alpha, beta.
    /// </summary>
    public const string Affine2F32 = """
extern "C" __global__ void affine2_f32(
    const float* a, const float* b, float* out,
    int count, float alpha, float beta)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) { return; }
    const float t = fmaf(b[tid], beta, 0.0f);
    out[tid] = fmaf(a[tid], alpha, t);
}
""";

    /// <summary>
    /// head_gather_f32 — dst[r, c] = src[r, colOff + c]: the per-head QKV
    /// extraction out of the fused (rows, 3*G) Qkv buffer (one 64-wide column
    /// slice per head). One thread per output element; grid =
    /// ceil(rows*cols / 256). Mirrors PtxSources.HeadGatherF32; parameters:
    /// pointers src, dst, then rows, srcRowStride, colOff, cols.
    /// </summary>
    public const string HeadGatherF32 = """
extern "C" __global__ void head_gather_f32(
    const float* src, float* dst,
    int rows, int srcRowStride, int colOff, int cols)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * cols;
    if (tid >= total) { return; }
    const int r = tid / cols;
    const int c = tid % cols;
    dst[tid] = src[r * srcRowStride + colOff + c];
}
""";

    /// <summary>
    /// head_scatter_f32 — dst[r, colOff + c] = src[r, c]: the per-head context
    /// write-back into the fused (rows, G) AttnOut buffer (inverse of
    /// head_gather). One thread per output element; grid =
    /// ceil(rows*cols / 256). Mirrors PtxSources.HeadScatterF32; parameters:
    /// pointers src, dst, then rows, dstRowStride, colOff, cols.
    /// </summary>
    public const string HeadScatterF32 = """
extern "C" __global__ void head_scatter_f32(
    const float* src, float* dst,
    int rows, int dstRowStride, int colOff, int cols)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * cols;
    if (tid >= total) { return; }
    const int r = tid / cols;
    const int c = tid % cols;
    dst[r * dstRowStride + colOff + c] = src[tid];
}
""";

    /// <summary>
    /// copy_block_f32 — dst[dstOff + i] = src[srcOff + i]: the flat block copy
    /// the ladder needs where GpuBuffer has no slicing (sequence assembly from
    /// prefix/level halves, head-row extraction out of the final LayerNorm
    /// output, trajectory snapshots). Offsets are float counts. One thread per
    /// element; grid = ceil(count / 256). Mirrors PtxSources.CopyBlockF32;
    /// parameters: pointers src, dst, then srcOff, dstOff, count (the mixed
    /// pointer/scalar ABI lands on the same packed layout as the CUDA storage).
    /// </summary>
    public const string CopyBlockF32 = """
extern "C" __global__ void copy_block_f32(
    const float* src, int srcOff,
    float* dst, int dstOff, int count)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) { return; }
    dst[dstOff + tid] = src[srcOff + tid];
}
""";
}