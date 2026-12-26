using System.Runtime.InteropServices;

namespace EidosLoom.Gpu;

/// <summary>
/// Loads user-installed GPU driver/runtime libraries by candidate soname and resolves
/// exports to native addresses. EidosLoom never bundles native code: a missing library
/// or export simply makes the runtime unavailable (graceful CPU fallback, G1).
/// </summary>
internal static class DriverLoader
{
    /// <summary>Tries each candidate library name in order; returns the first that loads.</summary>
    public static bool TryLoad(string[] candidates, out IntPtr handle, out string reason)
    {
        foreach (string candidate in candidates)
        {
            if (NativeLibrary.TryLoad(candidate, out handle))
            {
                reason = candidate;
                return true;
            }
        }

        handle = IntPtr.Zero;
        reason = $"none of [{string.Join(", ", candidates)}] could be loaded";
        return false;
    }

    /// <summary>Resolves one exported function address, or null when absent (older runtime).</summary>
    public static IntPtr? TryExport(IntPtr handle, string name) =>
        NativeLibrary.TryGetExport(handle, name, out IntPtr address) ? address : null;
}