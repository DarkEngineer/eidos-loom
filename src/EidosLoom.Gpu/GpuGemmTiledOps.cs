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
    private const int WideTileThreads = 64; // chunk AC-2 w4 kernel: 8x8 threads, 4x4 sub-tiles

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
        LaunchWithParams(context, context.MatMulTransposedBTiledFunction, gridX, gridY, 1, ThreadsPerBlock, storage, offsets);
    }

    /// <summary>
    /// Batched transposed-B GEMM (chunk AB-2): C[batch] = A[batch] · B[batch]^T
    /// with A [batch, m, k], B [batch, n, k], C [batch, m, n] packed
    /// contiguously (row-major fp32) — the head-major attention layout the fused
    /// prep produces. The same tiled kernel as <see cref="MatMulTransposedBF32Tiled"/>
    /// with a grid-z batch index and strides derived in-kernel from m/n/k; the
    /// parameter layout is identical. Asynchronous: Synchronize before reading c.
    /// </summary>
    public static unsafe void MatMulTransposedBF32TiledBatched(
        GpuComputeContext context, GpuBuffer a, GpuBuffer b, GpuBuffer c,
        int m, int k, int n, int batch)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        ArgumentNullException.ThrowIfNull(c);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(m);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(k);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(n);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batch);

        if (a.LengthBytes < (long)m * k * batch * 4)
        {
            throw new ArgumentException("the a GPU buffer is too small for batch*m*k floats");
        }

        if (b.LengthBytes < (long)n * k * batch * 4)
        {
            throw new ArgumentException("the b GPU buffer is too small for batch*n*k floats");
        }

        if (c.LengthBytes < (long)m * n * batch * 4)
        {
            throw new ArgumentException("the c GPU buffer is too small for batch*m*n floats");
        }

        context.Bind();

        // Identical parameter contract to the single kernel: pointers a, b, c as
        // u64, then m, k, n as i32 — the batch strides and index are derived
        // in-kernel (grid-z), so the parameter block matches byte for byte.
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
        LaunchWithParams(context, context.SgemmTnBatchedFunction, gridX, gridY, batch, ThreadsPerBlock, storage, offsets);
    }

    /// <summary>
    /// Double-buffered variant (chunk AC-1): identical math and parameter
    /// contract to <see cref="MatMulTransposedBF32Tiled"/> — bitwise-identical
    /// fp32 output (same FMA order over the same shared values) — but two
    /// shared-tile pairs let the loads of K tile kt+16 overlap the compute of
    /// tile kt, hiding global-memory latency behind FMAs. Measured motivation:
    /// the AC-0 breakdown put the three big TN families (qkv/fc/mlp) at
    /// 1.0-1.75 TF/s (10-15% of fp32 peak) = 37% of the ladder wall.
    /// Asynchronous: Synchronize before reading c.
    /// </summary>
    public static unsafe void MatMulTransposedBF32TiledDb(
        GpuComputeContext context, GpuBuffer a, GpuBuffer b, GpuBuffer c,
        int m, int k, int n)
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

        // Identical parameter contract to the single kernel: pointers a, b, c as
        // u64, then m, k, n as i32 (36-byte storage).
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
        LaunchWithParams(context, context.MatMulTransposedBTiledDbFunction, gridX, gridY, 1, ThreadsPerBlock, storage, offsets);
    }

    /// <summary>
    /// Wider-register-tile variant (chunk AC-2): identical math, parameter
    /// contract, and grid to <see cref="MatMulTransposedBF32Tiled"/> —
    /// bitwise-identical fp32 output — but 64 threads (8x8) each computing a
    /// 4x4 register sub-tile: 8 shared loads + 16 FMAs per k instead of 4 +
    /// 4, doubling the FMA-per-load ratio that AC-1's falsified latency
    /// hypothesis proved is the fp32 bottleneck. tileA is padded to stride
    /// 17 for bank-conflict-free distinct-row reads. Asynchronous:
    /// Synchronize before reading c.
    /// </summary>
    public static unsafe void MatMulTransposedBF32TiledW4(
        GpuComputeContext context, GpuBuffer a, GpuBuffer b, GpuBuffer c,
        int m, int k, int n)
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

        // Identical parameter contract to the single kernel: pointers a, b, c as
        // u64, then m, k, n as i32 (36-byte storage).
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
        LaunchWithParams(context, context.MatMulTransposedBTiledW4Function, gridX, gridY, 1, WideTileThreads, storage, offsets);
    }

    private static void WritePointer(Span<byte> target, UIntPtr pointer)
        => BinaryPrimitives.WriteUInt64LittleEndian(target, pointer.ToUInt64());

    private static unsafe void LaunchWithParams(
        GpuComputeContext context, UIntPtr function, int gridX, int gridY,
        int gridZ, int threadsPerBlock, Span<byte> storage, Span<int> offsets)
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
                (uint)gridX, (uint)gridY, (uint)gridZ,
                (uint)threadsPerBlock, 1, 1,
                0, UIntPtr.Zero,
                (IntPtr)pointersPin, IntPtr.Zero);
            if (status != 0)
            {
                throw new InvalidOperationException($"cuLaunchKernel failed ({GpuComputeContext.DescribeError(context.Api, status)})");
            }
        }
    }
}