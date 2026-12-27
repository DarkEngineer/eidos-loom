using System.Buffers.Binary;

namespace EidosLoom.Gpu;

/// <summary>
/// CUDA convolution launches (chunk S) — the NVIDIA path for the decode ladder's conv
/// operators, starting with the same-length Conv1d that implements the quant_resi Phi
/// blend applied at every level. The PTX source is JIT-compiled by the user-installed
/// NVIDIA driver at module load (no bundled natives, no CUDA toolkit). The
/// kernel-parameter byte layout (device pointers x, w, bias, y as u64, then length, inC,
/// outC, k as i32) matches the PTX kernel signature exactly and is identical to the ROCm
/// path (RocmConvOps), so the two backends share one parameter contract. Same
/// asynchronous contract: call <see cref="GpuComputeContext.Synchronize"/> before reading
/// results.
/// </summary>
public static class GpuConvOps
{
    private const int ThreadsPerBlock = 256;

    /// <summary>True when the vendor has a shipped conv kernel path (CUDA for now).</summary>
    public static bool IsKernelSupported(GpuVendor vendor) => vendor == GpuVendor.Cuda;

    /// <summary>
    /// Same-length 1-D convolution with zero padding k/2 (odd kernels), matching the managed
    /// ConvOps.Conv1dSame: x (length, inC) -> y (length, outC), torch nn.Conv1d weight layout
    /// (outC, inC, k). The kernel size k is inferred from the weight buffer exactly like the
    /// CPU oracle (w floats / (inC*outC)). A null `bias` buffer means "no bias". One thread per
    /// output element; grid = ceil(length*outC / 256). Asynchronous: Synchronize before reading `y`.
    /// </summary>
    public static unsafe void Conv1dSameF32(
        GpuComputeContext context, GpuBuffer x, GpuBuffer w, GpuBuffer? bias, GpuBuffer y,
        int length, int inC, int outC)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(x);
        ArgumentNullException.ThrowIfNull(w);
        ArgumentNullException.ThrowIfNull(y);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(length);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inC);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(outC);

        if (x.LengthBytes < (long)length * inC * 4)
        {
            throw new ArgumentException("the input GPU buffer is too small for length*inC floats");
        }

        if (y.LengthBytes < (long)length * outC * 4)
        {
            throw new ArgumentException("the output GPU buffer is too small for length*outC floats");
        }

        long weightFloats = w.LengthBytes / 4;
        long channelKernel = (long)inC * outC;
        if (weightFloats < channelKernel || weightFloats % channelKernel != 0)
        {
            throw new ArgumentException("the weight GPU buffer must hold a whole number of (inC, outC, k) kernels");
        }

        int k = (int)(weightFloats / channelKernel);
        if (k <= 0)
        {
            throw new ArgumentException("the inferred kernel size must be positive");
        }

        if (bias is not null && bias.LengthBytes < (long)outC * 4)
        {
            throw new ArgumentException("the bias GPU buffer is too small for outC floats");
        }

        context.Bind();

        Span<byte> storage = stackalloc byte[48];
        Span<int> offsets = stackalloc int[8];
        WritePointer(storage.Slice(0, 8), x.DevicePointer);
        WritePointer(storage.Slice(8, 8), w.DevicePointer);
        WritePointer(storage.Slice(16, 8), bias is null ? default : bias.DevicePointer);
        WritePointer(storage.Slice(24, 8), y.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(32, 4), length);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(36, 4), inC);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(40, 4), outC);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(44, 4), k);

        offsets[0] = 0;
        offsets[1] = 8;
        offsets[2] = 16;
        offsets[3] = 24;
        offsets[4] = 32;
        offsets[5] = 36;
        offsets[6] = 40;
        offsets[7] = 44;

        long total = (long)length * outC;
        int gridX = (int)((total + ThreadsPerBlock - 1) / ThreadsPerBlock);
        LaunchWithParams(context, context.ConvSameFunction, gridX, storage, offsets);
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
