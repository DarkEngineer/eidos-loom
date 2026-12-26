using System.Buffers.Binary;

namespace EidosLoom.Gpu;

/// <summary>
/// GPU kernel launches (chunk G — G2-kernels phase 1). Phase 1 ships one kernel: row-major
/// fp32 SGEMM (C = A·B) as hand-written PTX text loaded through the CUDA driver API — PTX is
/// source, JIT-compiled by the user-installed driver, so nothing native is bundled and no
/// CUDA toolkit is required. Naive one-thread-per-element on purpose: correctness first;
/// tiling/batching lands with G3.
/// </summary>
public static class GpuKernels
{
    private const int ThreadsPerBlock = 256;

    /// <summary>True when the vendor has a shipped kernel path (CUDA only for now).</summary>
    public static bool IsKernelSupported(GpuVendor vendor) => vendor == GpuVendor.Cuda;

    /// <summary>
    /// C[M,N] = A[M,K] · B[K,N], all row-major fp32, on the context's device. Asynchronous:
    /// call <see cref="GpuComputeContext.Synchronize"/> before reading results back.
    /// </summary>
    public static unsafe void SgemmF32Nn(GpuComputeContext context, GpuBuffer a, GpuBuffer b, GpuBuffer c, int m, int n, int k)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        ArgumentNullException.ThrowIfNull(c);
        if (m <= 0 || n <= 0 || k <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(m), "GEMM dimensions must be positive");
        }

        if (a.LengthBytes < (long)m * k * 4 || b.LengthBytes < (long)k * n * 4 || c.LengthBytes < (long)m * n * 4)
        {
            throw new ArgumentException("a GPU buffer is too small for the requested GEMM dimensions");
        }

        long total = (long)m * n;
        if (total == 0)
        {
            return;
        }

        context.Bind();
        UIntPtr function = context.SgemmFunction;
        int gridX = (int)((total + ThreadsPerBlock - 1) / ThreadsPerBlock);

        // Kernel parameters live in stack memory; kernelParams points at each value.
        Span<byte> storage = stackalloc byte[48];
        Span<nint> pointers = stackalloc nint[6];
        BinaryPrimitives.WriteUInt64LittleEndian(storage.Slice(0, 8), a.DevicePointer.ToUInt64());
        BinaryPrimitives.WriteUInt64LittleEndian(storage.Slice(8, 8), b.DevicePointer.ToUInt64());
        BinaryPrimitives.WriteUInt64LittleEndian(storage.Slice(16, 8), c.DevicePointer.ToUInt64());
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(24, 4), m);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(28, 4), n);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(32, 4), k);

        fixed (byte* storagePin = storage)
        fixed (nint* pointersPin = pointers)
        {
            nint storageAddress = (nint)storagePin;
            pointers[0] = storageAddress;
            pointers[1] = storageAddress + 8;
            pointers[2] = storageAddress + 16;
            pointers[3] = storageAddress + 24;
            pointers[4] = storageAddress + 28;
            pointers[5] = storageAddress + 32;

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