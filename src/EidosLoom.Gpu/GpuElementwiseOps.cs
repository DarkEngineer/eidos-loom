using System.Buffers.Binary;

namespace EidosLoom.Gpu;

/// <summary>
/// CUDA decode-ladder glue launches (chunk W) — the two small elementwise/copy
/// kernels the decode adapter needs beside the shipped GEMM/norm/conv/resample
/// kernels: bias-add (the Linear tail), scale (the soft-embedding temperature)
/// and the two-input affine blend (residual add, Phi blend, attention-score
/// scale+mask — one kernel, three constant pairs), plus the per-head
/// QKV gather/scatter and the flat block copy. With the ladder's exact
/// power-of-two constants (1, 0.5, 0.125, 0.25) every blend is bitwise equal
/// to its managed oracle; the copies are pure. NEW types beside the frozen
/// surfaces (the frozen-surface rule — new GPU ops land in new additive
/// types). Same asynchronous contract: call
/// <see cref="GpuComputeContext.Synchronize"/> before reading results.
/// </summary>
public static class GpuElementwiseOps
{
    private const int ThreadsPerBlock = 256;

    /// <summary>True when the vendor has a shipped kernel path (CUDA only for now).</summary>
    public static bool IsKernelSupported(GpuVendor vendor) => vendor == GpuVendor.Cuda;

    /// <summary>
    /// out[r, c] = g[r, c] + bias[c] — the per-column bias add that completes a
    /// GEMM into a managed DenseOps.Linear (matching its single-add rounding).
    /// <paramref name="outBuffer"/> may alias <paramref name="g"/> (in-place;
    /// one thread per element, load-before-store). Asynchronous: Synchronize
    /// before reading `out`.
    /// </summary>
    public static unsafe void BiasAddF32(
        GpuComputeContext context, GpuBuffer g, GpuBuffer bias, GpuBuffer outBuffer, int rows, int cols)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(g);
        ArgumentNullException.ThrowIfNull(bias);
        ArgumentNullException.ThrowIfNull(outBuffer);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(cols);

        if (g.LengthBytes < (long)rows * cols * 4)
        {
            throw new ArgumentException("the g GPU buffer is too small for rows*cols floats");
        }

        if (bias.LengthBytes < (long)cols * 4)
        {
            throw new ArgumentException("the bias GPU buffer is too small for cols floats");
        }

        if (outBuffer.LengthBytes < (long)rows * cols * 4)
        {
            throw new ArgumentException("the out GPU buffer is too small for rows*cols floats");
        }

        context.Bind();

        Span<byte> storage = stackalloc byte[32];
        Span<int> offsets = stackalloc int[5];
        WritePointer(storage.Slice(0, 8), g.DevicePointer);
        WritePointer(storage.Slice(8, 8), bias.DevicePointer);
        WritePointer(storage.Slice(16, 8), outBuffer.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(24, 4), rows);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(28, 4), cols);
        offsets[0] = 0;
        offsets[1] = 8;
        offsets[2] = 16;
        offsets[3] = 24;
        offsets[4] = 28;

        long total = (long)rows * cols;
        int gridX = (int)((total + ThreadsPerBlock - 1) / ThreadsPerBlock);
        LaunchWithParams(context, context.BiasAddFunction, gridX, storage, offsets);
    }

    /// <summary>
    /// out[i] = alpha * x[i] — the soft-embedding temperature scale (the
    /// managed oracle divides by softTemperature; with T = 4 the divisor is an
    /// exact power of two, so multiply-by-1/T is bitwise identical). One thread
    /// per element. Asynchronous: Synchronize before reading `out`.
    /// </summary>
    public static unsafe void ScaleF32(
        GpuComputeContext context, GpuBuffer x, float alpha, GpuBuffer outBuffer, int count)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(x);
        ArgumentNullException.ThrowIfNull(outBuffer);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);

        if (x.LengthBytes < (long)count * 4)
        {
            throw new ArgumentException("the x GPU buffer is too small for count floats");
        }

        if (outBuffer.LengthBytes < (long)count * 4)
        {
            throw new ArgumentException("the out GPU buffer is too small for count floats");
        }

        context.Bind();

        Span<byte> storage = stackalloc byte[24];
        Span<int> offsets = stackalloc int[4];
        WritePointer(storage.Slice(0, 8), x.DevicePointer);
        WritePointer(storage.Slice(8, 8), outBuffer.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(16, 4), count);
        BinaryPrimitives.WriteSingleLittleEndian(storage.Slice(20, 4), alpha);
        offsets[0] = 0;
        offsets[1] = 8;
        offsets[2] = 16;
        offsets[3] = 20;

        int gridX = (count + ThreadsPerBlock - 1) / ThreadsPerBlock;
        LaunchWithParams(context, context.ScaleFunction, gridX, storage, offsets);
    }

    /// <summary>
    /// out = a * alpha + b * beta — one kernel for the decode ladder's three
    /// two-input blends: the residual add (1,1), the Phi blend (0.5, 0.5) and
    /// the attention-score scale+mask (0.125, 1). With exact power-of-two
    /// constants both multiplies are exact, so the fma chain rounds exactly
    /// once per element — bitwise equal to the managed oracles.
    /// <paramref name="outBuffer"/> may alias <paramref name="a"/> or
    /// <paramref name="b"/> (in-place). Asynchronous: Synchronize before
    /// reading `out`.
    /// </summary>
    public static unsafe void Affine2F32(
        GpuComputeContext context, GpuBuffer a, GpuBuffer b, float alpha, float beta,
        GpuBuffer outBuffer, int count)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        ArgumentNullException.ThrowIfNull(outBuffer);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);

        if (a.LengthBytes < (long)count * 4)
        {
            throw new ArgumentException("the a GPU buffer is too small for count floats");
        }

        if (b.LengthBytes < (long)count * 4)
        {
            throw new ArgumentException("the b GPU buffer is too small for count floats");
        }

        if (outBuffer.LengthBytes < (long)count * 4)
        {
            throw new ArgumentException("the out GPU buffer is too small for count floats");
        }

        context.Bind();

        Span<byte> storage = stackalloc byte[36];
        Span<int> offsets = stackalloc int[6];
        WritePointer(storage.Slice(0, 8), a.DevicePointer);
        WritePointer(storage.Slice(8, 8), b.DevicePointer);
        WritePointer(storage.Slice(16, 8), outBuffer.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(24, 4), count);
        BinaryPrimitives.WriteSingleLittleEndian(storage.Slice(28, 4), alpha);
        BinaryPrimitives.WriteSingleLittleEndian(storage.Slice(32, 4), beta);
        offsets[0] = 0;
        offsets[1] = 8;
        offsets[2] = 16;
        offsets[3] = 24;
        offsets[4] = 28;
        offsets[5] = 32;

        int gridX = (count + ThreadsPerBlock - 1) / ThreadsPerBlock;
        LaunchWithParams(context, context.Affine2Function, gridX, storage, offsets);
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