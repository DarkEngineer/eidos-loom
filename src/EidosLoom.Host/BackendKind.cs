namespace EidosLoom.Host;

/// <summary>
/// Compute backend a run may use. <see cref="Auto"/> probes the GPU runtimes
/// (vendor priority CUDA → ROCm) and falls back to <see cref="Managed"/> when
/// none is available.
/// </summary>
public enum BackendKind
{
    /// <summary>Probe the runtimes and pick the best available (CUDA → ROCm → Managed).</summary>
    Auto,

    /// <summary>The pure-managed CPU backend — always available.</summary>
    Managed,

    /// <summary>The CUDA compute path (requires an NVIDIA driver).</summary>
    Cuda,

    /// <summary>The ROCm/HIP compute path (requires an AMD ROCm runtime).</summary>
    Rocm,
}