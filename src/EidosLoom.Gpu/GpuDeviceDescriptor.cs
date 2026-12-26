namespace EidosLoom.Gpu;

/// <summary>Immutable snapshot of one detected GPU device (thread-safe to share).</summary>
public sealed record GpuDeviceDescriptor
{
    /// <summary>Owning runtime vendor.</summary>
    public required GpuVendor Vendor { get; init; }

    /// <summary>Zero-based device index within the runtime.</summary>
    public required int Index { get; init; }

    /// <summary>Human-readable device name as reported by the driver.</summary>
    public required string Name { get; init; }

    /// <summary>Total global memory in bytes; 0 when the runtime does not report it.</summary>
    public required ulong VramBytes { get; init; }

    /// <summary>
    /// Streaming-multiprocessor / compute-unit count. CUDA only for now: the HIP
    /// hipDeviceAttribute_t enum is renumbered across ROCm releases, so attribute
    /// queries are intentionally skipped there (stays null) until G3 grounds them
    /// per runtime version.
    /// </summary>
    public int? MultiprocessorCount { get; init; }

    /// <summary>CUDA compute capability (major, minor); null for ROCm or when unreported.</summary>
    public (int Major, int Minor)? ComputeCapability { get; init; }
}