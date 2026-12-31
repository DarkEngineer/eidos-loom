using System.Buffers.Binary;

namespace EidosLoom.Gpu;

/// <summary>
/// CUDA tiled GEMM-variant launches (chunk AA) — the performance path for the transposed-B
/// matrix multiply (DenseOps.MatMulTransposedB) with the SAME parameter contract as
/// <see cref="GpuGemmOps.MatMulTransposedBF32"/> (a (m,k) @ b (n,k)^T -> c (m,n), b stored
/// [n, k] row-major fp32). Motivation (measured with tools/adaptprobe on an RTX 3060,
/// 2026-12-31): the naive one-thread-per-element kernel runs at ~0.11 TFLOP/s — ~1% of fp32
/// peak, issue-bound on unshared global loads — and GEMMs account for ~86% of the 836 ms
/// decode-ladder wall. The PTX kernel is the shared-memory-tiled mirror of sgemm_f32_nn_tiled:
/// 32x32 block tiles, 2x2 register sub-tiles per thread, K stepped by 16, grid =
/// (ceil(n/32), ceil(m/32)), 256 threads. The only semantic difference vs the naive kernel is
/// the accumulation order (k-tile + 2x2 blocking), so results differ only at FMA-rounding
/// level. The PTX source is JIT-compiled by the user-installed NVIDIA driver at module load
/// (no bundled natives, no CUDA toolkit). Same asynchronous contract: call
/// <see cref="GpuComputeContext.Synchronize"/> before reading results.
/// </summary>
public static class GpuGemmTiledOps
{
    private const int TileSize = 32;
    private const int ThreadsPerBlock = 256;

    /// <summary>True when the vendor has a shipped tiled GEMM-variant kernel path (CUDA for now).</summary>
    public static bool IsKernelSupported(GpuVendor vendor) => vendor == GpuVendor.Cuda;

    /// <summary>
    /// Transposed-B GEMM matching the managed DenseOps.MatMulTransposedB: a (m,k) @ b (n,k)^T -> c
    /// (m,n), row-major fp32, c[i,j] = sum_kk a[i,kk]*b[j,kk] — the shared-memory-tiled kernel.
    /// Asynchronous: Synchronize before reading `c`.
    /// </summary>
    public static unsafe void MatMulTransposedBF32Tiled(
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

        // Identical parameter contract to GpuGemmOps.MatMulTransposedBF32: pointers a, b, c as
        // u64, then m, k, n as i32 — the PTX kernel signature matches byte for byte.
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

        int gridX = (n + TileSize - 1) / TileSize;
        int gridY = (m + TileSize - 1) / TileSize;
        LaunchWithParams(context, context.MatMulTransposedBTiledFunction, gridX, gridY, storage, offsets);
    }

    private static void WritePointer(Span<byte> target, UIntPtr pointer)
        => BinaryPrimitives.WriteUInt64LittleEndian(target, pointer.ToUInt64());

    private static unsafe void LaunchWithParams(
        GpuComputeContext context, UIntPtr function, int gridX, int gridY,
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
                (uint)gridX, (uint)gridY, 1,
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