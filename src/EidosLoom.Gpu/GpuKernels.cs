using System.Buffers.Binary;

namespace EidosLoom.Gpu;

/// <summary>
/// GPU kernel launches. Phase 1 (chunk G) shipped a naive row-major fp32 SGEMM (one thread
/// per output element) as hand-written PTX — source text the user-installed driver JITs, so
/// nothing native is bundled and no CUDA toolkit is required. Phase 2 (chunk H) adds the
/// shared-memory tiled variant: 32x32 block tiles, 2x2 outputs per thread, K stepped by 16 —
/// the structure that makes GPU offload beat the CPU backend instead of regressing against
/// it. Phase 2b (chunk J) adds the strided-batched variant (grid-z batch index, strides
/// derived in-kernel): the layout the engine's batched decode already produces.
/// </summary>
public static class GpuKernels
{
    private const int ThreadsPerBlock = 256;

    /// <summary>Output tile side of the tiled kernel (32x32 block tile, 2x2 thread tile).</summary>
    private const int TileSize = 32;

    /// <summary>True when the vendor has a shipped kernel path (CUDA only for now).</summary>
    public static bool IsKernelSupported(GpuVendor vendor) => vendor == GpuVendor.Cuda;

    /// <summary>
    /// C[M,N] = A[M,K] · B[K,N], all row-major fp32, on the context's device — naive kernel
    /// (one thread per output element; the correctness reference and the small-size path).
    /// Asynchronous: call <see cref="GpuComputeContext.Synchronize"/> before reading results.
    /// </summary>
    public static unsafe void SgemmF32Nn(GpuComputeContext context, GpuBuffer a, GpuBuffer b, GpuBuffer c, int m, int n, int k)
    {
        Validate(context, a, b, c, m, n, k);
        long total = (long)m * n;
        if (total == 0)
        {
            return;
        }

        context.Bind();
        int gridX = (int)((total + ThreadsPerBlock - 1) / ThreadsPerBlock);
        LaunchSgemm(context, context.SgemmFunction, a, b, c, m, n, k, gridX, 1);
    }

    /// <summary>
    /// C[M,N] = A[M,K] · B[K,N], all row-major fp32 — shared-memory tiled kernel (32x32 block
    /// tiles, 2x2 outputs per thread, K stepped by 16). Same asynchronous contract as
    /// <see cref="SgemmF32Nn"/>; preferred for larger problems.
    /// </summary>
    public static unsafe void SgemmF32NnTiled(GpuComputeContext context, GpuBuffer a, GpuBuffer b, GpuBuffer c, int m, int n, int k)
    {
        Validate(context, a, b, c, m, n, k);
        long total = (long)m * n;
        if (total == 0)
        {
            return;
        }

        context.Bind();
        int gridX = (n + TileSize - 1) / TileSize;
        int gridY = (m + TileSize - 1) / TileSize;
        LaunchSgemm(context, context.SgemmFunctionTiled, a, b, c, m, n, k, gridX, gridY);
    }

    /// <summary>
    /// C[M,N] = A[M,K] · B[K,N] for `batch` independent matrices packed
    /// contiguously (A [batch,M,K], B [batch,K,N], C [batch,M,N], row-major
    /// fp32) — the layout the engine's batched decode already produces. The
    /// tiled kernel with a grid-z batch index; strides are computed in-kernel
    /// from M/N/K, so the parameter layout matches the single GEMM. Same
    /// asynchronous contract as <see cref="SgemmF32Nn"/>.
    /// </summary>
    public static unsafe void SgemmF32NnBatched(
        GpuComputeContext context, GpuBuffer a, GpuBuffer b, GpuBuffer c,
        int m, int n, int k, int batch)
    {
        Validate(context, a, b, c, m, n, k, batch);
        long total = (long)m * n * batch;
        if (total == 0)
        {
            return;
        }

        context.Bind();
        int gridX = (n + TileSize - 1) / TileSize;
        int gridY = (m + TileSize - 1) / TileSize;
        LaunchSgemm(context, context.SgemmFunctionBatched, a, b, c, m, n, k, gridX, gridY, batch);
    }

    private static void Validate(GpuComputeContext context, GpuBuffer a, GpuBuffer b, GpuBuffer c, int m, int n, int k, int batch = 1)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        ArgumentNullException.ThrowIfNull(c);
        if (m <= 0 || n <= 0 || k <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(m), "GEMM dimensions must be positive");
        }

        if (batch <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(batch), "batch must be positive");
        }

        if (a.LengthBytes < (long)m * k * batch * 4 || b.LengthBytes < (long)k * n * batch * 4 || c.LengthBytes < (long)m * n * batch * 4)
        {
            throw new ArgumentException("a GPU buffer is too small for the requested GEMM dimensions");
        }
    }

    private static unsafe void LaunchSgemm(
        GpuComputeContext context, UIntPtr function, GpuBuffer a, GpuBuffer b, GpuBuffer c,
        int m, int n, int k, int gridX, int gridY, int gridZ = 1)
    {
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
                (uint)gridX, (uint)gridY, (uint)gridZ,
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