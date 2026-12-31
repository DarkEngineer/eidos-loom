using System.Buffers.Binary;

namespace EidosLoom.Gpu;

/// <summary>
/// CUDA copy launches (chunk W) — the strided and flat block copies the decode
/// adapter needs where GpuBuffer has no slicing: the per-head QKV gather/scatter
/// (column slices in and out of the fused Qkv / AttnOut buffers) and the flat
/// block copy (sequence assembly, head-row extraction, trajectory snapshots).
/// All three are pure copies — bitwise exact. NEW type beside the frozen
/// surfaces (the frozen-surface rule — new GPU ops land in new additive types).
/// Same asynchronous contract: call <see cref="GpuComputeContext.Synchronize"/>
/// before reading results.
/// </summary>
public static class GpuCopyOps
{
    private const int ThreadsPerBlock = 256;

    /// <summary>True when the vendor has a shipped kernel path (CUDA only for now).</summary>
    public static bool IsKernelSupported(GpuVendor vendor) => vendor == GpuVendor.Cuda;

    /// <summary>
    /// dst[r, c] = src[r, srcRowStride slice at colOff + c] — the per-head
    /// extraction out of a fused (rows, srcRowStride) buffer (the Qkv gather:
    /// one head's 64-wide q/k/v column slice into a contiguous (rows, cols)
    /// buffer). One thread per output element; grid = ceil(rows*cols / 256).
    /// Asynchronous: Synchronize before reading `dst`.
    /// </summary>
    public static unsafe void HeadGatherF32(
        GpuComputeContext context, GpuBuffer src, GpuBuffer dst,
        int rows, int srcRowStride, int colOff, int cols)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(src);
        ArgumentNullException.ThrowIfNull(dst);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(srcRowStride);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(cols);
        ArgumentOutOfRangeException.ThrowIfNegative(colOff);

        if (colOff + cols > srcRowStride)
        {
            throw new ArgumentException("the column slice [colOff, colOff+cols) exceeds srcRowStride");
        }

        if (src.LengthBytes < (long)rows * srcRowStride * 4)
        {
            throw new ArgumentException("the src GPU buffer is too small for rows*srcRowStride floats");
        }

        if (dst.LengthBytes < (long)rows * cols * 4)
        {
            throw new ArgumentException("the dst GPU buffer is too small for rows*cols floats");
        }

        context.Bind();

        Span<byte> storage = stackalloc byte[32];
        Span<int> offsets = stackalloc int[6];
        WritePointer(storage.Slice(0, 8), src.DevicePointer);
        WritePointer(storage.Slice(8, 8), dst.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(16, 4), rows);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(20, 4), srcRowStride);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(24, 4), colOff);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(28, 4), cols);
        offsets[0] = 0;
        offsets[1] = 8;
        offsets[2] = 16;
        offsets[3] = 20;
        offsets[4] = 24;
        offsets[5] = 28;

        long total = (long)rows * cols;
        int gridX = (int)((total + ThreadsPerBlock - 1) / ThreadsPerBlock);
        LaunchWithParams(context, context.HeadGatherFunction, gridX, storage, offsets);
    }

    /// <summary>
    /// dst[r, dstRowStride slice at colOff + c] = src[r, c] — the per-head
    /// write-back into a fused (rows, dstRowStride) buffer (the AttnOut scatter:
    /// one head's contiguous (rows, cols) context into its 64-wide column
    /// slice). Inverse of <see cref="HeadGatherF32"/>. One thread per output
    /// element; grid = ceil(rows*cols / 256). Asynchronous: Synchronize before
    /// reading `dst`.
    /// </summary>
    public static unsafe void HeadScatterF32(
        GpuComputeContext context, GpuBuffer src, GpuBuffer dst,
        int rows, int dstRowStride, int colOff, int cols)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(src);
        ArgumentNullException.ThrowIfNull(dst);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dstRowStride);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(cols);
        ArgumentOutOfRangeException.ThrowIfNegative(colOff);

        if (colOff + cols > dstRowStride)
        {
            throw new ArgumentException("the column slice [colOff, colOff+cols) exceeds dstRowStride");
        }

        if (src.LengthBytes < (long)rows * cols * 4)
        {
            throw new ArgumentException("the src GPU buffer is too small for rows*cols floats");
        }

        if (dst.LengthBytes < (long)rows * dstRowStride * 4)
        {
            throw new ArgumentException("the dst GPU buffer is too small for rows*dstRowStride floats");
        }

        context.Bind();

        Span<byte> storage = stackalloc byte[32];
        Span<int> offsets = stackalloc int[6];
        WritePointer(storage.Slice(0, 8), src.DevicePointer);
        WritePointer(storage.Slice(8, 8), dst.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(16, 4), rows);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(20, 4), dstRowStride);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(24, 4), colOff);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(28, 4), cols);
        offsets[0] = 0;
        offsets[1] = 8;
        offsets[2] = 16;
        offsets[3] = 20;
        offsets[4] = 24;
        offsets[5] = 28;

        long total = (long)rows * cols;
        int gridX = (int)((total + ThreadsPerBlock - 1) / ThreadsPerBlock);
        LaunchWithParams(context, context.HeadScatterFunction, gridX, storage, offsets);
    }

    /// <summary>
    /// dst[dstOffset + i] = src[srcOffset + i] — the flat block copy (float
    /// offsets) for the ladder's offset reads and writes: sequence assembly
    /// from the prefix/level halves, the head-row extraction out of the final
    /// LayerNorm output, trajectory snapshots. One thread per element; grid =
    /// ceil(count / 256). Asynchronous: Synchronize before reading `dst`.
    /// </summary>
    public static unsafe void CopyBlockF32(
        GpuComputeContext context, GpuBuffer src, int srcOffset, GpuBuffer dst, int dstOffset, int count)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(src);
        ArgumentNullException.ThrowIfNull(dst);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);
        ArgumentOutOfRangeException.ThrowIfNegative(srcOffset);
        ArgumentOutOfRangeException.ThrowIfNegative(dstOffset);

        if (src.LengthBytes < ((long)srcOffset + count) * 4)
        {
            throw new ArgumentException("the src GPU buffer is too small for srcOffset+count floats");
        }

        if (dst.LengthBytes < ((long)dstOffset + count) * 4)
        {
            throw new ArgumentException("the dst GPU buffer is too small for dstOffset+count floats");
        }

        context.Bind();

        Span<byte> storage = stackalloc byte[32];
        Span<int> offsets = stackalloc int[5];
        WritePointer(storage.Slice(0, 8), src.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(8, 4), srcOffset);
        WritePointer(storage.Slice(16, 8), dst.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(24, 4), dstOffset);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(28, 4), count);
        offsets[0] = 0;
        offsets[1] = 8;
        offsets[2] = 16;
        offsets[3] = 24;
        offsets[4] = 28;

        int gridX = (count + ThreadsPerBlock - 1) / ThreadsPerBlock;
        LaunchWithParams(context, context.CopyBlockFunction, gridX, storage, offsets);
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