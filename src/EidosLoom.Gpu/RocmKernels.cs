using System.Buffers.Binary;

namespace EidosLoom.Gpu;

/// <summary>
/// ROCm/HIP kernel launches (chunk M) — the AMD counterpart of <see cref="GpuKernels"/>.
/// Phase 1 ships the naive row-major fp32 SGEMM (one thread per output element) as HIP
/// source text that the user-installed hiprtc JIT-compiles for the current AMD GPU, so
/// nothing native is bundled and no ROCm toolkit is required. The kernel-parameter layout
/// matches the CUDA kernel exactly (pointers A, B, C as u64, then M, N, K as i32), so both
/// vendors produce identical results from the same buffers.
/// </summary>
public static class RocmKernels
{
    private const int ThreadsPerBlock = 256;

    /// <summary>True when the vendor has a shipped kernel path (ROCm for now).</summary>
    public static bool IsKernelSupported(GpuVendor vendor) => vendor == GpuVendor.Rocm;

    /// <summary>
    /// C[M,N] = A[M,K] · B[K,N], all row-major fp32, on the context's device — naive kernel
    /// (one thread per output element; the correctness reference and the small-size path).
    /// Asynchronous: call <see cref="RocmComputeContext.Synchronize"/> before reading results.
    /// </summary>
    public static unsafe void SgemmF32Nn(RocmComputeContext context, RocmBuffer a, RocmBuffer b, RocmBuffer c, int m, int n, int k)
    {
        Validate(context, a, b, c, m, n, k);
        long total = (long)m * n;
        if (total == 0)
        {
            return;
        }

        context.Bind();
        int gridX = (int)((total + ThreadsPerBlock - 1) / ThreadsPerBlock);
        LaunchSgemm(context, context.SgemmFunction, a, b, c, m, n, k, gridX);
    }

    private static void Validate(RocmComputeContext context, RocmBuffer a, RocmBuffer b, RocmBuffer c, int m, int n, int k)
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
    }

    private static unsafe void LaunchSgemm(
        RocmComputeContext context, UIntPtr function, RocmBuffer a, RocmBuffer b, RocmBuffer c,
        int m, int n, int k, int gridX)
    {
        // Kernel parameters live in stack memory; kernelParams points at each value. The byte
        // layout mirrors GpuKernels.LaunchSgemm exactly so the CUDA and HIP kernels read the
        // same arguments (3 device pointers as u64, then M, N, K as i32).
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

            int status = context.Api.HipModuleLaunchKernel(
                function,
                (uint)gridX, 1, 1,
                ThreadsPerBlock, 1, 1,
                0, UIntPtr.Zero,
                (IntPtr)pointersPin, IntPtr.Zero);
            if (status != 0)
            {
                throw new InvalidOperationException($"hipModuleLaunchKernel failed ({RocmComputeContext.DescribeError(context.Api, status)})");
            }
        }
    }
}