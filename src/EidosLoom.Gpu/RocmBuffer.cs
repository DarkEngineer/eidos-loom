namespace EidosLoom.Gpu;

/// <summary>
/// A device-memory allocation on the ROCm/HIP runtime (chunk M) — the AMD counterpart of
/// <see cref="GpuBuffer"/>, backed by hipMalloc/hipMemcpy/hipFree. Upload/download re-bind
/// the owning context on the calling thread first; callers must Synchronize the context
/// before downloading results a kernel produced. Thread-safe: the handle is immutable and
/// the HIP runtime serializes memory calls per device.
/// </summary>
public sealed class RocmBuffer : IDisposable
{
    // hipMemcpyKind (driver_types.h): HostToHost=0, HostToDevice=1, DeviceToHost=2,
    // DeviceToDevice=3, Default=4. Only the two host<->device directions are used here.
    private const int HipMemcpyHostToDevice = 1;
    private const int HipMemcpyDeviceToHost = 2;

    private readonly RocmComputeContext _owner;
    private bool _disposed;

    /// <summary>Opaque device pointer (HIP handle), usable as a kernel parameter.</summary>
    public UIntPtr DevicePointer { get; }

    /// <summary>Allocation size in bytes.</summary>
    public long LengthBytes { get; }

    private RocmBuffer(RocmComputeContext owner, UIntPtr devicePointer, long lengthBytes)
    {
        _owner = owner;
        DevicePointer = devicePointer;
        LengthBytes = lengthBytes;
    }

    /// <summary>Allocates space for <paramref name="floatCount"/> floats on the context's device.</summary>
    public static RocmBuffer Allocate(RocmComputeContext context, int floatCount)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(floatCount);

        context.Bind();
        long bytes = (long)floatCount * 4;
        int status = context.Api.HipMalloc(out UIntPtr devicePointer, (UIntPtr)bytes);
        if (status != 0)
        {
            throw new InvalidOperationException($"hipMalloc failed ({RocmComputeContext.DescribeError(context.Api, status)})");
        }

        return new RocmBuffer(context, devicePointer, bytes);
    }

    /// <summary>Host → device copy of the whole buffer (floats, row-major).</summary>
    public unsafe void UploadFrom(ReadOnlySpan<float> host)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((long)host.Length * 4 != LengthBytes)
        {
            throw new ArgumentException($"expected {LengthBytes / 4} floats, got {host.Length}", nameof(host));
        }

        _owner.Bind();
        fixed (float* source = host)
        {
            int status = _owner.Api.HipMemcpy((IntPtr)DevicePointer, (IntPtr)source, (UIntPtr)LengthBytes, HipMemcpyHostToDevice);
            if (status != 0)
            {
                throw new InvalidOperationException($"hipMemcpy(HostToDevice) failed ({RocmComputeContext.DescribeError(_owner.Api, status)})");
            }
        }
    }

    /// <summary>Device → host copy of the whole buffer. Synchronize the context first for kernel results.</summary>
    public unsafe void DownloadTo(Span<float> host)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((long)host.Length * 4 != LengthBytes)
        {
            throw new ArgumentException($"expected {LengthBytes / 4} floats, got {host.Length}", nameof(host));
        }

        _owner.Bind();
        fixed (float* destination = host)
        {
            int status = _owner.Api.HipMemcpy((IntPtr)destination, (IntPtr)DevicePointer, (UIntPtr)LengthBytes, HipMemcpyDeviceToHost);
            if (status != 0)
            {
                throw new InvalidOperationException($"hipMemcpy(DeviceToHost) failed ({RocmComputeContext.DescribeError(_owner.Api, status)})");
            }
        }
    }

    /// <summary>Frees the device allocation (best effort).</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        try
        {
            _owner.Bind();
            _owner.Api.HipFree(DevicePointer);
        }
        catch (Exception)
        {
            // Best-effort teardown.
        }
        finally
        {
            _disposed = true;
        }
    }
}