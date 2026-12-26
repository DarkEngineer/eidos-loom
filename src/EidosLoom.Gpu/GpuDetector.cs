namespace EidosLoom.Gpu;

/// <summary>
/// Probes GPU runtimes in vendor-priority order (CUDA → ROCm) and falls back to the
/// pure-managed CPU backend (G1) when none is available. Thread-safe: the default probe
/// runs once per process (Lazy); the pure selection overload accepts injected runtimes.
/// </summary>
public static class GpuDetector
{
    private static readonly Lazy<IGpuRuntime?> DefaultRuntime =
        new(ProbeDefault, LazyThreadSafetyMode.ExecutionAndPublication);

    /// <summary>The process-wide preferred runtime, or null when no GPU is available (CPU fallback G1).</summary>
    public static IGpuRuntime? PreferredRuntime => DefaultRuntime.Value;

    /// <summary>Descriptors from every available runtime (CUDA first, then ROCm) — for diagnostics.</summary>
    public static IReadOnlyList<GpuDeviceDescriptor> DescribeAll()
    {
        List<GpuDeviceDescriptor> all = [];
        foreach (IGpuRuntime runtime in new IGpuRuntime[] { new CudaRuntime(), new RocmRuntime() })
        {
            if (!runtime.IsAvailable)
            {
                continue;
            }

            for (int index = 0; index < runtime.DeviceCount; index++)
            {
                if (runtime.GetDescriptor(index) is { } descriptor)
                {
                    all.Add(descriptor);
                }
            }
        }

        return all;
    }

    /// <summary>
    /// Pure selection: the first available runtime in vendor-priority order (Cuda before
    /// Rocm), or null when nothing is available — the caller then uses the CPU backend (G1).
    /// </summary>
    public static IGpuRuntime? SelectRuntime(IEnumerable<IGpuRuntime> candidates)
    {
        foreach (IGpuRuntime candidate in candidates
                     .Where(c => c.Vendor != GpuVendor.None)
                     .OrderBy(c => (int)c.Vendor))
        {
            if (candidate.IsAvailable)
            {
                return candidate;
            }
        }

        return null;
    }

    private static IGpuRuntime? ProbeDefault() => SelectRuntime([new CudaRuntime(), new RocmRuntime()]);
}