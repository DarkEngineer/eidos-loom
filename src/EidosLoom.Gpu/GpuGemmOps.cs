using System.Buffers.Binary;

namespace EidosLoom.Gpu;

/// <summary>
/// CUDA GEMM-variant launches (chunk T) — the NVIDIA path for the transposed-B matrix multiply
/// (DenseOps.MatMulTransposedB): c (m,n) with c[i,j] = dot(a row i, b row j), where a is (m,k) and
/// b is (n,k) row-major fp32. This single shape is BOTH the attention-score pattern (q @ k^T at
/// head_dim 64) AND the Linear pattern (y = x @ W^T with the torch weight stored [out_features,
/// in_features]) — the most-used GEMM in the decode ladder. The PTX source is JIT-compiled by the
/// user-installed NVIDIA driver at module load (no bundled natives, no CUDA toolkit). The
/// kernel-parameter byte layout (device pointers a, b, c as u64, then m, k, n as i32) matches the
/// PTX kernel signature exactly and is identical to the ROCm path (RocmGemmOps), so the two backends
/// share one parameter contract. Same asynchronous contract: call
/// <see cref="GpuComputeContext.Synchronize"/> before reading results.
/// </summary>
public static class GpuGemmOps
{
    private const int ThreadsPerBlock = 256;

    /// <summary>True when the vendor has a shipped GEMM-variant kernel path (CUDA for now).</summary>
    public static bool IsKernelSupported(GpuVendor vendor) => vendor == GpuVendor.Cuda;

    /// <summary>
    /// Transposed-B GEMM matching the managed DenseOps.MatMulTransposedB: a (m,k) @ b (n,k)^T -> c
    /// (m,n), row-major fp32, c[i,j] = sum_kk a[i,kk]*b[j,kk]. One thread per output element;
    /// grid = ceil(m*n / 256). Asynchronous: Synchronize before reading `c`.
    /// </summary>
    public static unsafe void MatMulTransposedBF32(
        GpuComputeContext context, GpuBuffer a, GpuBuffer b, GpuBuffer c, int m, int k, int n)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        ArgumentNullException.ThrowIfNull(c);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(m);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(k);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(n);

        if (a.LengthBytes < (long)m * k * 4)
        {
            throw new ArgumentException("the a GPU buffer is too small for m*k floats");
        }

        if (b.LengthBytes < (long)n * k * 4)
        {
            throw new ArgumentException("the b GPU buffer is too small for n*k floats");
        }

        if (c.LengthBytes < (long)m * n * 4)
        {
            throw new ArgumentException("the c GPU buffer is too small for m*n floats");
        }

        context.Bind();

        Span<byte> storage = stackalloc byte[36];
        Span<int> offsets = stackalloc int[6];
        WritePointer(storage.Slice(0, 8), a.DevicePointer);
        WritePointer(storage.Slice(8, 8), b.DevicePointer);
        WritePointer(storage.Slice(16, 8), c.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(24, 4), m);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(28, 4), k);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(32, 4), n);
        offsets[0] = 0;
        offsets[1] = 8;
        offsets[2] = 16;
        offsets[3] = 24;
        offsets[4] = 28;
        offsets[5] = 32;

        long total = (long)m * n;
        int gridX = (int)((total + ThreadsPerBlock - 1) / ThreadsPerBlock);
        LaunchWithParams(context, context.MatMulTransposedBFunction, gridX, storage, offsets);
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