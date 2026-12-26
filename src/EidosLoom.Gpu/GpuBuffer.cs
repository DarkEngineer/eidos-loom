namespace EidosLoom.Gpu;

/// <summary>
/// A device-memory allocation (chunk G). Upload/download re-bind the owning context on
/// the calling thread first; callers must Synchronize the context before downloading
/// results a kernel produced. Thread-safe: the handle is immutable and the driver
/// serializes memory calls per context.
/// </summary>
public sealed class GpuBuffer : IDisposable
{
    private readonly GpuComputeContext _owner;
    private bool _disposed;

    /// <summary>Opaque device pointer (driver handle), usable as a kernel parameter.</summary>
    public UIntPtr DevicePointer { get; }

    /// <summary>Allocation size in bytes.</summary>
    public long LengthBytes { get; }

    private GpuBuffer(GpuComputeContext owner, UIntPtr devicePointer, long lengthBytes)
    {
        _owner = owner;
        DevicePointer = devicePointer;
        LengthBytes = lengthBytes;
    }

    /// <summary>Allocates space for <paramref name="floatCount"/> floats on the context's device.</summary>
    public static GpuBuffer Allocate(GpuComputeContext context, int floatCount)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(floatCount);

        context.Bind();
        long bytes = (long)floatCount * 4;
        int status = context.Api.MemAlloc(out UIntPtr devicePointer, (UIntPtr)bytes);
        if (status != 0)
        {
            throw new InvalidOperationException($"cuMemAlloc failed ({GpuComputeContext.DescribeError(context.Api, status)})");
        }

        return new GpuBuffer(context, devicePointer, bytes);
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
            int status = _owner.Api.MemcpyHtoD(DevicePointer, (IntPtr)source, (UIntPtr)LengthBytes);
            if (status != 0)
            {
                throw new InvalidOperationException($"cuMemcpyHtoD failed ({GpuComputeContext.DescribeError(_owner.Api, status)})");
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
            int status = _owner.Api.MemcpyDtoH((IntPtr)destination, DevicePointer, (UIntPtr)LengthBytes);
            if (status != 0)
            {
                throw new InvalidOperationException($"cuMemcpyDtoH failed ({GpuComputeContext.DescribeError(_owner.Api, status)})");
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
            _owner.Api.MemFree(DevicePointer);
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