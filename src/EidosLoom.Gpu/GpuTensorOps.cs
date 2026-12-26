using System.Buffers.Binary;

namespace EidosLoom.Gpu;

/// <summary>
/// GPU elementwise/reduction kernels for the decode ladder (chunk K): LayerNorm, RmsNorm,
/// row softmax, and exact GELU as hand-written PTX — the non-GEMM ops the transformer body
/// needs, mirroring the managed NormOps/ActivationOps semantics (one block per row, 256
/// threads, shared-memory tree reduction). GEMM launches stay in <see cref="GpuKernels"/>.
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