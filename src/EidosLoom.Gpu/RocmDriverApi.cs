using System.Runtime.InteropServices;

namespace EidosLoom.Gpu;

/// <summary>
/// The AMD ROCm/HIP surface needed for compute (chunk M): device memory, hiprtc JIT
/// compilation, HIP module loading, and kernel launch. Exports resolve against the
/// user-installed runtime (libamdhip64.so* + libhiprtc.so*) — never bundled. Because ROCm
/// is frequently installed under /opt/rocm/lib without being on the dynamic-loader path,
/// each library is tried by bare soname first and then by its absolute /opt/rocm location,
/// so detection and compute both work without an LD_LIBRARY_PATH export.
/// </summary>
internal static class RocmDriverApi
{
    // ---- hip runtime (libamdhip64) ----

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int HipInitDelegate(uint flags);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int HipSetDeviceDelegate(int device);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int HipDeviceSynchronizeDelegate();

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int HipMallocDelegate(out UIntPtr devicePointer, UIntPtr bytes);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int HipFreeDelegate(UIntPtr devicePointer);

    // hipMemcpy(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind): both
    // pointers are void*, so they marshal as IntPtr (the device handle is cast at the call).
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int HipMemcpyDelegate(IntPtr destination, IntPtr source, UIntPtr bytes, int kind);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int HipModuleLoadDataDelegate(out UIntPtr module, IntPtr image);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int HipModuleGetFunctionDelegate(out UIntPtr function, UIntPtr module, IntPtr name);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int HipModuleLaunchKernelDelegate(
        UIntPtr function,
        uint gridDimX, uint gridDimY, uint gridDimZ,
        uint blockDimX, uint blockDimY, uint blockDimZ,
        uint sharedMemBytes, UIntPtr stream,
        IntPtr kernelParameters, IntPtr extra);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int HipModuleUnloadDelegate(UIntPtr module);

    // const char* hipGetErrorString(hipError_t): returns the message pointer directly
    // (unlike cuGetErrorString, which writes through an out-parameter).
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate IntPtr HipGetErrorStringDelegate(int error);

    // ---- hiprtc (libhiprtc) ----

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int HipRtcCreateProgramDelegate(
        out UIntPtr program, IntPtr source, IntPtr name,
        int numHeaders, IntPtr headers, IntPtr includeNames);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int HipRtcCompileProgramDelegate(UIntPtr program, int numOptions, IntPtr options);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int HipRtcGetCodeSizeDelegate(UIntPtr program, out UIntPtr codeSize);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int HipRtcGetCodeDelegate(UIntPtr program, IntPtr code);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int HipRtcGetProgramLogSizeDelegate(UIntPtr program, out UIntPtr logSize);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int HipRtcGetProgramLogDelegate(UIntPtr program, IntPtr log);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int HipRtcDestroyProgramDelegate(ref UIntPtr program);

    /// <summary>
    /// Resolved export set. HipInit / HipModuleUnload / HipGetErrorString and the hiprtc
    /// log+destroy entry points are optional (diagnostics and teardown only); everything
    /// else is required for compute.
    /// </summary>
    internal sealed record RocmFunctions(
        HipInitDelegate? HipInit,
        HipSetDeviceDelegate HipSetDevice,
        HipDeviceSynchronizeDelegate HipDeviceSynchronize,
        HipMallocDelegate HipMalloc,
        HipFreeDelegate HipFree,
        HipMemcpyDelegate HipMemcpy,
        HipModuleLoadDataDelegate HipModuleLoadData,
        HipModuleGetFunctionDelegate HipModuleGetFunction,
        HipModuleLaunchKernelDelegate HipModuleLaunchKernel,
        HipModuleUnloadDelegate? HipModuleUnload,
        HipGetErrorStringDelegate? HipGetErrorString,
        HipRtcCreateProgramDelegate HipRtcCreateProgram,
        HipRtcCompileProgramDelegate HipRtcCompileProgram,
        HipRtcGetCodeSizeDelegate HipRtcGetCodeSize,
        HipRtcGetCodeDelegate HipRtcGetCode,
        HipRtcGetProgramLogSizeDelegate? HipRtcGetProgramLogSize,
        HipRtcGetProgramLogDelegate? HipRtcGetProgramLog,
        HipRtcDestroyProgramDelegate? HipRtcDestroyProgram);

    private static readonly string[] HipRuntimeCandidates =
    [
        "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so.5", "libamdhip64.so",
        "/opt/rocm/lib/libamdhip64.so.7", "/opt/rocm/lib/libamdhip64.so",
        "amdhip64.dll",
    ];

    private static readonly string[] HipRtcCandidates =
    [
        "libhiprtc.so.7", "libhiprtc.so.6", "libhiprtc.so",
        "/opt/rocm/lib/libhiprtc.so.7", "/opt/rocm/lib/libhiprtc.so",
        "hiprtc.dll",
    ];

    /// <summary>Resolves the full compute export set; false + reason when anything required is missing.</summary>
    public static bool TryResolve(out RocmFunctions functions, out string reason)
    {
        if (!DriverLoader.TryLoad(HipRuntimeCandidates, out IntPtr hipHandle, out string hipReason))
        {
            functions = null!;
            reason = hipReason;
            return false;
        }

        if (!DriverLoader.TryLoad(HipRtcCandidates, out IntPtr rtcHandle, out string rtcReason))
        {
            functions = null!;
            reason = $"libamdhip64 loaded ({hipReason}) but libhiprtc is missing: {rtcReason}";
            return false;
        }

        HipInitDelegate? hipInit = Resolve<HipInitDelegate>(hipHandle, "hipInit");
        HipSetDeviceDelegate? hipSetDevice = Resolve<HipSetDeviceDelegate>(hipHandle, "hipSetDevice");
        HipDeviceSynchronizeDelegate? hipDeviceSynchronize = Resolve<HipDeviceSynchronizeDelegate>(hipHandle, "hipDeviceSynchronize");
        HipMallocDelegate? hipMalloc = Resolve<HipMallocDelegate>(hipHandle, "hipMalloc");
        HipFreeDelegate? hipFree = Resolve<HipFreeDelegate>(hipHandle, "hipFree");
        HipMemcpyDelegate? hipMemcpy = Resolve<HipMemcpyDelegate>(hipHandle, "hipMemcpy");
        HipModuleLoadDataDelegate? hipModuleLoadData = Resolve<HipModuleLoadDataDelegate>(hipHandle, "hipModuleLoadData");
        HipModuleGetFunctionDelegate? hipModuleGetFunction = Resolve<HipModuleGetFunctionDelegate>(hipHandle, "hipModuleGetFunction");
        HipModuleLaunchKernelDelegate? hipModuleLaunchKernel = Resolve<HipModuleLaunchKernelDelegate>(hipHandle, "hipModuleLaunchKernel");
        HipModuleUnloadDelegate? hipModuleUnload = Resolve<HipModuleUnloadDelegate>(hipHandle, "hipModuleUnload");
        HipGetErrorStringDelegate? hipGetErrorString = Resolve<HipGetErrorStringDelegate>(hipHandle, "hipGetErrorString");

        HipRtcCreateProgramDelegate? hipRtcCreateProgram = Resolve<HipRtcCreateProgramDelegate>(rtcHandle, "hiprtcCreateProgram");
        HipRtcCompileProgramDelegate? hipRtcCompileProgram = Resolve<HipRtcCompileProgramDelegate>(rtcHandle, "hiprtcCompileProgram");
        HipRtcGetCodeSizeDelegate? hipRtcGetCodeSize = Resolve<HipRtcGetCodeSizeDelegate>(rtcHandle, "hiprtcGetCodeSize");
        HipRtcGetCodeDelegate? hipRtcGetCode = Resolve<HipRtcGetCodeDelegate>(rtcHandle, "hiprtcGetCode");
        HipRtcGetProgramLogSizeDelegate? hipRtcGetProgramLogSize = Resolve<HipRtcGetProgramLogSizeDelegate>(rtcHandle, "hiprtcGetProgramLogSize");
        HipRtcGetProgramLogDelegate? hipRtcGetProgramLog = Resolve<HipRtcGetProgramLogDelegate>(rtcHandle, "hiprtcGetProgramLog");
        HipRtcDestroyProgramDelegate? hipRtcDestroyProgram = Resolve<HipRtcDestroyProgramDelegate>(rtcHandle, "hiprtcDestroyProgram");

        if (hipSetDevice is null || hipDeviceSynchronize is null || hipMalloc is null || hipFree is null
            || hipMemcpy is null || hipModuleLoadData is null || hipModuleGetFunction is null || hipModuleLaunchKernel is null
            || hipRtcCreateProgram is null || hipRtcCompileProgram is null || hipRtcGetCodeSize is null || hipRtcGetCode is null)
        {
            functions = null!;
            reason = "libamdhip64/libhiprtc are missing required compute exports " +
                     "(hipMalloc/hipMemcpy/hipModuleLoadData/hipModuleGetFunction/hipModuleLaunchKernel/hiprtcCompileProgram/hiprtcGetCode)";
            return false;
        }

        functions = new RocmFunctions(
            hipInit, hipSetDevice, hipDeviceSynchronize, hipMalloc, hipFree, hipMemcpy,
            hipModuleLoadData, hipModuleGetFunction, hipModuleLaunchKernel, hipModuleUnload, hipGetErrorString,
            hipRtcCreateProgram, hipRtcCompileProgram, hipRtcGetCodeSize, hipRtcGetCode,
            hipRtcGetProgramLogSize, hipRtcGetProgramLog, hipRtcDestroyProgram);
        reason = string.Empty;
        return true;
    }

    private static TDelegate? Resolve<TDelegate>(IntPtr handle, params string[] names)
        where TDelegate : Delegate
    {
        foreach (string name in names)
        {
            if (DriverLoader.TryExport(handle, name) is IntPtr address)
            {
                return Marshal.GetDelegateForFunctionPointer<TDelegate>(address);
            }
        }

        return null;
    }
}