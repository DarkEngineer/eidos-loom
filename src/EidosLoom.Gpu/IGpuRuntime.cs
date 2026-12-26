namespace EidosLoom.Gpu;

/// <summary>
/// A probed GPU compute runtime (CUDA driver API or ROCm HIP runtime API).
/// Implementations never throw from probing: a missing driver/library/export simply
/// yields IsAvailable=false plus an UnavailableReason, so callers fall back to the
/// CPU backend (G1). Thread-safe after construction — the probe runs once and the
/// cached descriptors are immutable.
/// </summary>
public interface IGpuRuntime
{
    /// <summary>Vendor of this runtime.</summary>
    GpuVendor Vendor { get; }

    /// <summary>True when the runtime loaded, initialized, and reports at least one device.</summary>
    bool IsAvailable { get; }

    /// <summary>Why the runtime is unavailable; null when it is available.</summary>
    string? UnavailableReason { get; }

    /// <summary>Number of compute-capable devices reported by the driver.</summary>
    int DeviceCount { get; }

    /// <summary>Descriptor for one device, or null when out of range or the probe failed.</summary>
    GpuDeviceDescriptor? GetDescriptor(int index);
}