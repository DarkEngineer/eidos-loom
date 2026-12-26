namespace EidosLoom.Gpu;

/// <summary>GPU vendor of a detected compute runtime.</summary>
public enum GpuVendor
{
    /// <summary>No GPU runtime detected — generation falls back to the CPU backend (G1).</summary>
    None = 0,

    /// <summary>NVIDIA via the CUDA driver API (libcuda.so.1 / nvcuda.dll).</summary>
    Cuda = 1,

    /// <summary>AMD via the ROCm HIP runtime (libamdhip64.so / amdhip64.dll).</summary>
    Rocm = 2,
}