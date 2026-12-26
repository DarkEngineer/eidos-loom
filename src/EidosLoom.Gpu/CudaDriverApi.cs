using System.Runtime.InteropServices;

namespace EidosLoom.Gpu;

/// <summary>
/// The CUDA driver-API surface needed for compute (chunk G): context lifecycle, device
/// memory, PTX module loading, and kernel launch. Exports resolve against the
/// user-installed driver (nvcuda.dll / libcuda.so.1) with _v2-first name fallbacks;
/// a missing export degrades to "unavailable" instead of throwing.
/// </summary>
internal static class CudaDriverApi
{
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int CtxCreateDelegate(out UIntPtr context, uint flags, int device);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int CtxSetCurrentDelegate(UIntPtr context);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int CtxDestroyDelegate(UIntPtr context);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int CtxSynchronizeDelegate();

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int MemAllocDelegate(out UIntPtr devicePointer, UIntPtr bytes);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int MemFreeDelegate(UIntPtr devicePointer);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int MemcpyHtoDDelegate(UIntPtr destination, IntPtr source, UIntPtr bytes);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int MemcpyDtoHDelegate(IntPtr destination, UIntPtr source, UIntPtr bytes);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int ModuleLoadDataExDelegate(out UIntPtr module, IntPtr image, uint optionCount, IntPtr options, IntPtr optionValues);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int ModuleGetFunctionDelegate(out UIntPtr function, UIntPtr module, IntPtr name);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int LaunchKernelDelegate(
        UIntPtr function,
        uint gridDimX, uint gridDimY, uint gridDimZ,
        uint blockDimX, uint blockDimY, uint blockDimZ,
        uint sharedMemBytes, UIntPtr stream,
        IntPtr kernelParameters, IntPtr extra);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int GetErrorNameDelegate(int result, out IntPtr name);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int GetErrorStringDelegate(int result, out IntPtr message);

    /// <summary>
    /// Resolved export set. CtxDestroy / GetErrorName / GetErrorString are optional
    /// (cleanup and diagnostics only); everything else is required for compute.
    /// </summary>
    internal sealed record ComputeFunctions(
        CtxCreateDelegate CtxCreate,
        CtxSetCurrentDelegate CtxSetCurrent,
        CtxDestroyDelegate? CtxDestroy,
        CtxSynchronizeDelegate CtxSynchronize,
        MemAllocDelegate MemAlloc,
        MemFreeDelegate MemFree,
        MemcpyHtoDDelegate MemcpyHtoD,
        MemcpyDtoHDelegate MemcpyDtoH,
        ModuleLoadDataExDelegate ModuleLoadDataEx,
        ModuleGetFunctionDelegate ModuleGetFunction,
        LaunchKernelDelegate LaunchKernel,
        GetErrorNameDelegate? GetErrorName,
        GetErrorStringDelegate? GetErrorString);

    private static readonly string[] LibraryCandidates = ["libcuda.so.1", "libcuda.so", "nvcuda.dll"];

    /// <summary>Resolves the full compute export set; false + reason when anything required is missing.</summary>
    public static bool TryResolve(out ComputeFunctions functions, out string reason)
    {
        if (!DriverLoader.TryLoad(LibraryCandidates, out IntPtr handle, out string loadReason))
        {
            functions = null!;
            reason = loadReason;
            return false;
        }

        CtxCreateDelegate? ctxCreate = Resolve<CtxCreateDelegate>(handle, "cuCtxCreate_v2", "cuCtxCreate");
        CtxSetCurrentDelegate? ctxSetCurrent = Resolve<CtxSetCurrentDelegate>(handle, "cuCtxSetCurrent");
        CtxDestroyDelegate? ctxDestroy = Resolve<CtxDestroyDelegate>(handle, "cuCtxDestroy_v2", "cuCtxDestroy");
        CtxSynchronizeDelegate? ctxSynchronize = Resolve<CtxSynchronizeDelegate>(handle, "cuCtxSynchronize");
        MemAllocDelegate? memAlloc = Resolve<MemAllocDelegate>(handle, "cuMemAlloc_v2", "cuMemAlloc");
        MemFreeDelegate? memFree = Resolve<MemFreeDelegate>(handle, "cuMemFree_v2", "cuMemFree");
        MemcpyHtoDDelegate? memcpyHtoD = Resolve<MemcpyHtoDDelegate>(handle, "cuMemcpyHtoD_v2", "cuMemcpyHtoD");
        MemcpyDtoHDelegate? memcpyDtoH = Resolve<MemcpyDtoHDelegate>(handle, "cuMemcpyDtoH_v2", "cuMemcpyDtoH");
        ModuleLoadDataExDelegate? moduleLoad = Resolve<ModuleLoadDataExDelegate>(handle, "cuModuleLoadDataEx");
        ModuleGetFunctionDelegate? moduleGetFunction = Resolve<ModuleGetFunctionDelegate>(handle, "cuModuleGetFunction");
        LaunchKernelDelegate? launchKernel = Resolve<LaunchKernelDelegate>(handle, "cuLaunchKernel");
        GetErrorNameDelegate? getErrorName = Resolve<GetErrorNameDelegate>(handle, "cuGetErrorName");
        GetErrorStringDelegate? getErrorString = Resolve<GetErrorStringDelegate>(handle, "cuGetErrorString");

        if (ctxCreate is null || ctxSetCurrent is null || ctxSynchronize is null
            || memAlloc is null || memFree is null || memcpyHtoD is null || memcpyDtoH is null
            || moduleLoad is null || moduleGetFunction is null || launchKernel is null)
        {
            functions = null!;
            reason = "libcuda is missing required compute exports (cuCtxCreate/cuMemAlloc/cuMemcpy/cuModuleLoad/cuLaunchKernel)";
            return false;
        }

        functions = new ComputeFunctions(
            ctxCreate, ctxSetCurrent, ctxDestroy, ctxSynchronize,
            memAlloc, memFree, memcpyHtoD, memcpyDtoH,
            moduleLoad, moduleGetFunction, launchKernel,
            getErrorName, getErrorString);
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