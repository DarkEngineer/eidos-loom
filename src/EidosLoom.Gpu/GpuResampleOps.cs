using System.Buffers.Binary;

namespace EidosLoom.Gpu;

/// <summary>
/// CUDA resample launches (chunk S) — the NVIDIA path for the two operators that gate every
/// coarse→fine level transition: linear interpolation (lift a level's soft embedding up to the
/// canonical latent) and adaptive area averaging (bring that latent back down to each level).
/// The PTX sources are JIT-compiled by the user-installed NVIDIA driver at module load (no
/// bundled natives, no CUDA toolkit). The kernel-parameter byte layout (device pointers x, y as
/// u64, then fromLen, toLen, channels as i32) matches the PTX kernel signatures exactly and is
/// identical to the ROCm path (RocmResampleOps), so the two backends share one parameter
/// contract. Same asynchronous contract: call <see cref="GpuComputeContext.Synchronize"/> before
/// reading results.
/// </summary>
public static class GpuResampleOps
{
    private const int ThreadsPerBlock = 256;

    /// <summary>True when the vendor has a shipped resample kernel path (CUDA for now).</summary>
    public static bool IsKernelSupported(GpuVendor vendor) => vendor == GpuVendor.Cuda;

    /// <summary>
    /// Linear interpolation along the length axis (torch interpolate mode="linear",
    /// align_corners=False), matching the managed ResampleOps.InterpolateLinear:
    /// x (fromLen, channels) -> y (toLen, channels), row-major fp32. One thread per output
    /// element; grid = ceil(toLen*channels / 256). Asynchronous: Synchronize before reading `y`.
    /// </summary>
    public static void InterpolateLinearF32(
        GpuComputeContext context, GpuBuffer x, GpuBuffer y, int fromLen, int toLen, int channels)
        => Resample(context, context.LinearResampleFunction, x, y, fromLen, toLen, channels, "InterpolateLinear");

    /// <summary>
    /// Adaptive area average along the length axis (torch interpolate mode="area"), matching the
    /// managed ResampleOps.InterpolateArea: floor/ceil adaptive bins with a never-empty guard,
    /// each output the bin mean. x (fromLen, channels) -> y (toLen, channels). One thread per
    /// output element; grid = ceil(toLen*channels / 256). Asynchronous: Synchronize before reading `y`.
    /// </summary>
    public static void InterpolateAreaF32(
        GpuComputeContext context, GpuBuffer x, GpuBuffer y, int fromLen, int toLen, int channels)
        => Resample(context, context.AreaResampleFunction, x, y, fromLen, toLen, channels, "InterpolateArea");

    private static unsafe void Resample(
        GpuComputeContext context, UIntPtr function, GpuBuffer x, GpuBuffer y,
        int fromLen, int toLen, int channels, string opName)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(x);
        ArgumentNullException.ThrowIfNull(y);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(fromLen);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(toLen);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);

        if (x.LengthBytes < (long)fromLen * channels * 4)
        {
            throw new ArgumentException("the input GPU buffer is too small for fromLen*channels floats");
        }

        if (y.LengthBytes < (long)toLen * channels * 4)
        {
            throw new ArgumentException("the output GPU buffer is too small for toLen*channels floats");
        }

        context.Bind();

        // Kernel parameters live in stack memory; kernelParams points at each value.
        Span<byte> storage = stackalloc byte[28];
        Span<int> offsets = stackalloc int[5];
        WritePointer(storage.Slice(0, 8), x.DevicePointer);
        WritePointer(storage.Slice(8, 8), y.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(16, 4), fromLen);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(20, 4), toLen);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(24, 4), channels);
        offsets[0] = 0;
        offsets[1] = 8;
        offsets[2] = 16;
        offsets[3] = 20;
        offsets[4] = 24;

        long total = (long)toLen * channels;
        int gridX = (int)((total + ThreadsPerBlock - 1) / ThreadsPerBlock);

        Span<nint> pointers = stackalloc nint[5];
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
                throw new InvalidOperationException($"{opName}: cuLaunchKernel failed ({GpuComputeContext.DescribeError(context.Api, status)})");
            }
        }
    }

    private static void WritePointer(Span<byte> target, UIntPtr pointer)
        => BinaryPrimitives.WriteUInt64LittleEndian(target, pointer.ToUInt64());
}
