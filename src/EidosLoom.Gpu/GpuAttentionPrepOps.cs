using System.Buffers.Binary;

namespace EidosLoom.Gpu;

/// <summary>
/// Fused attention-prep launches (chunk AB-1): the per-head QKV gather + q/k
/// RMSNorm + rope sequence (7 kernel launches per head — the decode ladder's
/// launch-count driver, measured at ~13.25 us/launch host cost on an RTX 3060
/// with ~10.7k launches per generation) collapses into ONE launch. One thread
/// per (row, head): gathers q/k/v rows from the fused (t, 3g) [q | k | v] QKV
/// buffer, applies the shipped rmsnorm_f32 math (y = x/sqrt(mean(x^2)+eps)*w)
/// and rope_apply split-half rotation to q and k, and copies v through. The
/// outputs are head-major (nh, t, hd) so the per-head scores/pv GEMMs keep
/// reading contiguous (t, hd) operands. The PTX source is JIT-compiled by the
/// user-installed NVIDIA driver at module load (no bundled natives, no CUDA
/// toolkit). Same asynchronous contract: call
/// <see cref="GpuComputeContext.Synchronize"/> before reading results.
/// </summary>
public static class GpuAttentionPrepOps
{
    private const int ThreadsPerBlock = 256;

    /// <summary>True when the vendor has a shipped fused attention-prep path (CUDA for now).</summary>
    public static bool IsKernelSupported(GpuVendor vendor) => vendor == GpuVendor.Cuda;

    /// <summary>
    /// Fused per-head attention prep: q/k/v gather + q/k RMSNorm + rope in one
    /// launch. qkv is (t, 3g) [q | k | v] row-major; qnW/knW are (hd) norm
    /// weights; cos/sin are (t*hd) rope tables; qOut/kOut/vOut are head-major
    /// (nh, t, hd). Asynchronous: Synchronize before reading the outputs.
    /// </summary>
    public static unsafe void QkvPrepF32(
        GpuComputeContext context, GpuBuffer qkv, GpuBuffer qnW, GpuBuffer knW,
        GpuBuffer cos, GpuBuffer sin, GpuBuffer qOut, GpuBuffer kOut, GpuBuffer vOut,
        int t, int g, int hd, int nh, float eps)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(qkv);
        ArgumentNullException.ThrowIfNull(qnW);
        ArgumentNullException.ThrowIfNull(knW);
        ArgumentNullException.ThrowIfNull(cos);
        ArgumentNullException.ThrowIfNull(sin);
        ArgumentNullException.ThrowIfNull(qOut);
        ArgumentNullException.ThrowIfNull(kOut);
        ArgumentNullException.ThrowIfNull(vOut);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(t);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(g);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hd);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(nh);

        if (qkv.LengthBytes < (long)t * 3 * g * 4)
        {
            throw new ArgumentException("the qkv GPU buffer is too small for t*3g floats");
        }

        if (qnW.LengthBytes < (long)hd * 4 || knW.LengthBytes < (long)hd * 4)
        {
            throw new ArgumentException("the norm-weight GPU buffers are too small for hd floats");
        }

        if (cos.LengthBytes < (long)t * hd * 4 || sin.LengthBytes < (long)t * hd * 4)
        {
            throw new ArgumentException("the cos/sin GPU buffers are too small for t*hd floats");
        }

        long outFloats = (long)nh * t * hd;
        if (qOut.LengthBytes < outFloats * 4 || kOut.LengthBytes < outFloats * 4 || vOut.LengthBytes < outFloats * 4)
        {
            throw new ArgumentException("the output GPU buffers are too small for nh*t*hd floats");
        }

        context.Bind();

        // Parameter layout (matches the PTX signature byte for byte): 8 device
        // pointers as u64, then t, g, hd, nh as u32, then eps as f32.
        Span<byte> storage = stackalloc byte[84];
        Span<int> offsets = stackalloc int[13];
        WritePointer(storage.Slice(0, 8), qkv.DevicePointer);
        WritePointer(storage.Slice(8, 8), qnW.DevicePointer);
        WritePointer(storage.Slice(16, 8), knW.DevicePointer);
        WritePointer(storage.Slice(24, 8), cos.DevicePointer);
        WritePointer(storage.Slice(32, 8), sin.DevicePointer);
        WritePointer(storage.Slice(40, 8), qOut.DevicePointer);
        WritePointer(storage.Slice(48, 8), kOut.DevicePointer);
        WritePointer(storage.Slice(56, 8), vOut.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(64, 4), t);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(68, 4), g);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(72, 4), hd);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(76, 4), nh);
        BinaryPrimitives.WriteSingleLittleEndian(storage.Slice(80, 4), eps);
        offsets[0] = 0;
        offsets[1] = 8;
        offsets[2] = 16;
        offsets[3] = 24;
        offsets[4] = 32;
        offsets[5] = 40;
        offsets[6] = 48;
        offsets[7] = 56;
        offsets[8] = 64;
        offsets[9] = 68;
        offsets[10] = 72;
        offsets[11] = 76;
        offsets[12] = 80;

        int gridX = (t * nh + ThreadsPerBlock - 1) / ThreadsPerBlock;
        LaunchWithParams(context, context.QkvPrepFunction, gridX, storage, offsets);
    }

    /// <summary>
    /// Fused head scatter (chunk AB-2): copies the head-major pv output
    /// (nh, t, hd) into the interleaved (t, nh*hd) attention buffer —
    /// out[r, h*hd + d] = in[h, r, d] — in ONE launch (the per-head scatter was
    /// 8 launches per layer). outBuf must hold t*g floats with g = nh*hd.
    /// Asynchronous: Synchronize before reading the output.
    /// </summary>
    public static unsafe void HeadScatterAllF32(
        GpuComputeContext context, GpuBuffer vIn, GpuBuffer outBuf,
        int t, int g, int hd, int nh)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(vIn);
        ArgumentNullException.ThrowIfNull(outBuf);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(t);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(g);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hd);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(nh);

        if (vIn.LengthBytes < (long)nh * t * hd * 4)
        {
            throw new ArgumentException("the input GPU buffer is too small for nh*t*hd floats");
        }

        if (outBuf.LengthBytes < (long)t * g * 4)
        {
            throw new ArgumentException("the output GPU buffer is too small for t*g floats");
        }

        context.Bind();

        // Parameter layout (matches the PTX signature byte for byte): 2 device
        // pointers as u64, then t, g, hd, nh as u32.
        Span<byte> storage = stackalloc byte[32];
        Span<int> offsets = stackalloc int[6];
        WritePointer(storage.Slice(0, 8), vIn.DevicePointer);
        WritePointer(storage.Slice(8, 8), outBuf.DevicePointer);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(16, 4), t);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(20, 4), g);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(24, 4), hd);
        BinaryPrimitives.WriteInt32LittleEndian(storage.Slice(28, 4), nh);
        offsets[0] = 0;
        offsets[1] = 8;
        offsets[2] = 16;
        offsets[3] = 20;
        offsets[4] = 24;
        offsets[5] = 28;

        int gridX = (t * nh + ThreadsPerBlock - 1) / ThreadsPerBlock;
        LaunchWithParams(context, context.HeadScatterAllFunction, gridX, storage, offsets);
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