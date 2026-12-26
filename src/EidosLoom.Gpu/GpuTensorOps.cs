using System.Buffers.Binary;

namespace EidosLoom.Gpu;

/// <summary>
/// GPU elementwise/reduction kernels for the decode ladder: LayerNorm, RmsNorm, row softmax,
/// exact GELU (chunk K), plus embedding gather, rotary position embedding, and per-row argmax
/// (chunk L) — the non-GEMM ops the transformer body needs, mirroring the managed
/// NormOps/ActivationOps/DenseOps/RopeOps semantics (one block per row, 256 threads,
/// shared-memory tree reduction). GEMM launches stay in <see cref="GpuKernels"/>.
/// Same asynchronous contract: call <see cref="GpuComputeContext.Synchronize"/> before
/// reading results.
/// </summary>
public static class GpuTensorOps
{
    private const int ThreadsPerBlock = 256;

    /// <summary>True when the vendor has a shipped kernel path (CUDA only for now).</summary>
    public static bool IsKernelSupported(GpuVendor vendor) => vendor == GpuVendor.Cuda;

    /// <summary>
    /// y = (x - mean) / sqrt(var + eps) [* weight (+ bias)] per row of `dim` features — the
    /// biased-variance LayerNorm of torch nn.LayerNorm. A null `weight`/`bias` buffer means
    /// "no affine parameter" (the managed empty-span convention). One block per row; threads
    /// stride the row so any dim works. Asynchronous: Synchronize before reading `y`.
    /// </summary>
    public static unsafe void LayerNormF32(
        GpuComputeContext context, GpuBuffer x, GpuBuffer? weight, GpuBuffer? bias, GpuBuffer y,
        int rows, int dim, float eps)
    {
        ValidateRows(context, x, y, rows, dim);
        ValidateAffine(dim, weight, bias);

        context.Bind();

        Span<byte> storage = stackalloc byte[40];
        Span<int> offsets = stackalloc int[6];
        WritePointer(storage.Slice(0, 8), x.DevicePointer);
        WritePointer(storage.Slice(8, 8), y.DevicePointer);
        WritePointer(storage.Slice(16, 8), weight is null ? default : weight.DevicePointer);
        WritePointer(storage.Slice(24, 8), bias is null ? default : bias.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(32, 4), dim);
        BinaryPrimitives.WriteSingleLittleEndian(storage.Slice(36, 4), eps);

        offsets[0] = 0;
        offsets[1] = 8;
        offsets[2] = 16;
        offsets[3] = 24;
        offsets[4] = 32;
        offsets[5] = 36;

        LaunchWithParams(context, context.LnFunction, rows, storage, offsets);
    }

    /// <summary>
    /// y = x / sqrt(mean(x^2) + eps) [* weight] per row of `dim` features — RmsNorm (no
    /// centering, no bias), matching the managed NormOps.RmsNorm. One block per row.
    /// Asynchronous: Synchronize before reading `y`.
    /// </summary>
    public static unsafe void RmsNormF32(
        GpuComputeContext context, GpuBuffer x, GpuBuffer weight, GpuBuffer y,
        int rows, int dim, float eps)
    {
        ValidateRows(context, x, y, rows, dim);
        ValidateAffine(dim, weight, null);

        context.Bind();

        Span<byte> storage = stackalloc byte[32];
        Span<int> offsets = stackalloc int[5];
        WritePointer(storage.Slice(0, 8), x.DevicePointer);
        WritePointer(storage.Slice(8, 8), y.DevicePointer);
        WritePointer(storage.Slice(16, 8), weight.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(24, 4), dim);
        BinaryPrimitives.WriteSingleLittleEndian(storage.Slice(28, 4), eps);

        offsets[0] = 0;
        offsets[1] = 8;
        offsets[2] = 16;
        offsets[3] = 24;
        offsets[4] = 28;

        LaunchWithParams(context, context.RmsNormFunction, rows, storage, offsets);
    }

    /// <summary>
    /// Numerically stable row softmax (row max subtracted before exp), matching the managed
    /// ActivationOps.SoftmaxRows. -inf inputs map to 0 after exp, so additive attention masks
    /// need no special handling. One block per row. Asynchronous: Synchronize before reading `y`.
    /// </summary>
    public static unsafe void SoftmaxRowsF32(
        GpuComputeContext context, GpuBuffer x, GpuBuffer y, int rows, int dim)
    {
        ValidateRows(context, x, y, rows, dim);

        context.Bind();

        Span<byte> storage = stackalloc byte[20];
        Span<int> offsets = stackalloc int[3];
        WritePointer(storage.Slice(0, 8), x.DevicePointer);
        WritePointer(storage.Slice(8, 8), y.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(16, 4), dim);

        offsets[0] = 0;
        offsets[1] = 8;
        offsets[2] = 16;

        LaunchWithParams(context, context.SoftmaxFunction, rows, storage, offsets);
    }

    /// <summary>
    /// Exact GELU, y = 0.5 * x * (1 + erf(x / sqrt(2))), elementwise (one thread per element),
    /// matching the managed ActivationOps.Gelu. grid = ceil(count / 256). Asynchronous:
    /// Synchronize before reading `y`.
    /// </summary>
    public static unsafe void GeluF32(
        GpuComputeContext context, GpuBuffer x, GpuBuffer y, int count)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(x);
        ArgumentNullException.ThrowIfNull(y);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);

        long needed = (long)count * 4;
        if (x.LengthBytes < needed || y.LengthBytes < needed)
        {
            throw new ArgumentException("a GPU buffer is too small for the requested element count");
        }

        context.Bind();

        Span<byte> storage = stackalloc byte[20];
        Span<int> offsets = stackalloc int[3];
        WritePointer(storage.Slice(0, 8), x.DevicePointer);
        WritePointer(storage.Slice(8, 8), y.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(16, 4), count);

        offsets[0] = 0;
        offsets[1] = 8;
        offsets[2] = 16;

        int gridX = (count + ThreadsPerBlock - 1) / ThreadsPerBlock;
        LaunchWithParams(context, context.GeluFunction, gridX, storage, offsets);
    }

    /// <summary>
    /// y[i, d] = table[ids[i], d] — the code/token embedding gather (DenseOps.Embedding).
    /// One block per output row (grid = outRows); the block's threads stride the row so any
    /// dim works. ids are int32 token ids (non-negative). A pure copy, so the result is
    /// bitwise exact. Asynchronous: Synchronize before reading `y`.
    /// </summary>
    public static unsafe void EmbeddingF32(
        GpuComputeContext context, GpuBuffer table, GpuBuffer ids, GpuBuffer y,
        int outRows, int dim)
    {
        ValidateEmbedding(context, table, ids, y, outRows, dim);

        context.Bind();

        Span<byte> storage = stackalloc byte[28];
        Span<int> offsets = stackalloc int[4];
        WritePointer(storage.Slice(0, 8), table.DevicePointer);
        WritePointer(storage.Slice(8, 8), ids.DevicePointer);
        WritePointer(storage.Slice(16, 8), y.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(24, 4), dim);

        offsets[0] = 0;
        offsets[1] = 8;
        offsets[2] = 16;
        offsets[3] = 24;

        LaunchWithParams(context, context.EmbeddingFunction, outRows, storage, offsets);
    }

    /// <summary>
    /// Rotary position embedding, split-half rotation (RopeOps.Apply): the cos/sin tables are
    /// built CPU-side and uploaded; this applies y[t,d] = x[t,d]*cos[t,d] + rot*sin[t,d] with
    /// rot = d &lt; half ? -x[t,d+half] : x[t,d-half]. One block per row (grid = rows); threads
    /// stride the head_dim. Asynchronous: Synchronize before reading `y`.
    /// </summary>
    public static unsafe void RopeApplyF32(
        GpuComputeContext context, GpuBuffer x, GpuBuffer cos, GpuBuffer sin, GpuBuffer y,
        int rows, int headDim)
    {
        ValidateRope(context, x, cos, sin, y, rows, headDim);

        context.Bind();

        Span<byte> storage = stackalloc byte[36];
        Span<int> offsets = stackalloc int[5];
        WritePointer(storage.Slice(0, 8), x.DevicePointer);
        WritePointer(storage.Slice(8, 8), cos.DevicePointer);
        WritePointer(storage.Slice(16, 8), sin.DevicePointer);
        WritePointer(storage.Slice(24, 8), y.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(32, 4), headDim);

        offsets[0] = 0;
        offsets[1] = 8;
        offsets[2] = 16;
        offsets[3] = 24;
        offsets[4] = 32;

        LaunchWithParams(context, context.RopeFunction, rows, storage, offsets);
    }

    /// <summary>
    /// Per-row first-max index (DenseOps.ArgMaxRows): out[row] = the smallest column index
    /// attaining the row maximum (ties resolve to the first index, matching the managed strict
    /// `>` scan). One block per row (grid = rows); threads stride the row and combine
    /// (value, index) pairs through a shared tree reduction. The index is u32 — bit-cast on
    /// download. Asynchronous: Synchronize before reading `out`.
    /// </summary>
    public static unsafe void ArgMaxRowsF32(
        GpuComputeContext context, GpuBuffer x, GpuBuffer outIdx, int rows, int dim)
    {
        ValidateArgMaxRows(context, x, outIdx, rows, dim);

        context.Bind();

        Span<byte> storage = stackalloc byte[20];
        Span<int> offsets = stackalloc int[3];
        WritePointer(storage.Slice(0, 8), x.DevicePointer);
        WritePointer(storage.Slice(8, 8), outIdx.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(16, 4), dim);

        offsets[0] = 0;
        offsets[1] = 8;
        offsets[2] = 16;

        LaunchWithParams(context, context.ArgMaxFunction, rows, storage, offsets);
    }

    private static void ValidateRows(GpuComputeContext context, GpuBuffer x, GpuBuffer y, int rows, int dim)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(x);
        ArgumentNullException.ThrowIfNull(y);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dim);

        long needed = (long)rows * dim * 4;
        if (x.LengthBytes < needed || y.LengthBytes < needed)
        {
            throw new ArgumentException("a GPU buffer is too small for the requested row count and dim");
        }
    }

    private static void ValidateAffine(int dim, GpuBuffer? weight, GpuBuffer? bias)
    {
        long needed = (long)dim * 4;
        if (weight is not null && weight.LengthBytes < needed)
        {
            throw new ArgumentException("the affine weight GPU buffer is too small for the requested dim");
        }

        if (bias is not null && bias.LengthBytes < needed)
        {
            throw new ArgumentException("the affine bias GPU buffer is too small for the requested dim");
        }
    }

    private static void ValidateEmbedding(
        GpuComputeContext context, GpuBuffer table, GpuBuffer ids, GpuBuffer y, int outRows, int dim)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(table);
        ArgumentNullException.ThrowIfNull(ids);
        ArgumentNullException.ThrowIfNull(y);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(outRows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dim);

        if (y.LengthBytes < (long)outRows * dim * 4)
        {
            throw new ArgumentException("the output GPU buffer is too small for outRows*dim floats");
        }

        if (ids.LengthBytes < (long)outRows * 4)
        {
            throw new ArgumentException("the ids GPU buffer is too small for outRows int32 entries");
        }

        if (table.LengthBytes < (long)dim * 4)
        {
            throw new ArgumentException("the table GPU buffer is too small for at least one embedding row");
        }
    }

    private static void ValidateRope(
        GpuComputeContext context, GpuBuffer x, GpuBuffer cos, GpuBuffer sin, GpuBuffer y,
        int rows, int headDim)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(x);
        ArgumentNullException.ThrowIfNull(cos);
        ArgumentNullException.ThrowIfNull(sin);
        ArgumentNullException.ThrowIfNull(y);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headDim);

        long needed = (long)rows * headDim * 4;
        if (x.LengthBytes < needed || cos.LengthBytes < needed
            || sin.LengthBytes < needed || y.LengthBytes < needed)
        {
            throw new ArgumentException("a GPU buffer is too small for the requested rows and headDim");
        }
    }

    private static void ValidateArgMaxRows(GpuComputeContext context, GpuBuffer x, GpuBuffer outIdx, int rows, int dim)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(x);
        ArgumentNullException.ThrowIfNull(outIdx);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dim);

        if (x.LengthBytes < (long)rows * dim * 4)
        {
            throw new ArgumentException("the input GPU buffer is too small for the requested rows and dim");
        }

        if (outIdx.LengthBytes < (long)rows * 4)
        {
            throw new ArgumentException("the output GPU buffer is too small for one u32 index per row");
        }
    }

    private static void WritePointer(Span<byte> target, UIntPtr pointer)
        => BinaryPrimitives.WriteUInt64LittleEndian(target, pointer.ToUInt64());

    private static unsafe void LaunchWithParams(
        GpuComputeContext context, UIntPtr function, int gridX,
        Span<byte> storage, Span<int> offsets)
    {
        // Kernel parameters live in stack memory; kernelParams points at each value. The
        // storage stackalloc'd by the caller stays alive for the synchronous launch.
        Span<nint> pointers = stackalloc nint[offsets.Length];
        fixed (byte* storagePin = storage)
        fixed (nint* pointersPin = pointers)
        {
            nint storageAddress = (nint)storagePin;
            for (int i = 0; i < offsets.Length; i++)
            {
                pointers[i] = storageAddress + offsets[i];
            }

            int status = context.Api.LaunchKernel(
                function,
                (uint)gridX, 1, 1,
                ThreadsPerBlock, 1, 1,
                0, UIntPtr.Zero,
                (IntPtr)pointersPin, IntPtr.Zero);
            if (status != 0)
            {
                throw new InvalidOperationException($"cuLaunchKernel failed ({GpuComputeContext.DescribeError(context.Api, status)})");
            }
        }
    }
}