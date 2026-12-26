using System.Runtime.InteropServices;

namespace EidosLoom.Gpu;

/// <summary>
/// NVIDIA CUDA driver API runtime (libcuda.so.1 / nvcuda.dll), probed via P/Invoke
/// against the user-installed driver — no bundled binaries. CUdevice_attribute values
/// are grounded in cuda.h and stable across CUDA versions: MULTIPROCESSOR_COUNT=16,
/// COMPUTE_CAPABILITY_MAJOR=75, COMPUTE_CAPABILITY_MINOR=76. Thread-safe: the probe
/// runs once in the constructor; cached descriptors are immutable.
/// </summary>
public sealed class CudaRuntime : IGpuRuntime
{
    private const int CuSuccess = 0;
    private const int AttrMultiprocessorCount = 16;
    private const int AttrComputeCapabilityMajor = 75;
    private const int AttrComputeCapabilityMinor = 76;
    private const int MaxNameLength = 256;

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int CuInitDelegate(uint flags);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int CuDeviceGetCountDelegate(out int count);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int CuDeviceGetNameDelegate(IntPtr name, int length, int device);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int CuDeviceTotalMemDelegate(out UIntPtr bytes, int device);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int CuDeviceGetAttributeDelegate(out int value, int attribute, int device);

    private readonly GpuDeviceDescriptor?[] _descriptors = [];

    /// <inheritdoc />
    public GpuVendor Vendor => GpuVendor.Cuda;

    /// <inheritdoc />
    public bool IsAvailable { get; }

    /// <inheritdoc />
    public string? UnavailableReason { get; }

    /// <inheritdoc />
    public int DeviceCount => _descriptors.Length;

    /// <summary>Probes the CUDA driver once; never throws (missing driver ⇒ unavailable).</summary>
    public CudaRuntime()
    {
        if (!DriverLoader.TryLoad(["libcuda.so.1", "libcuda.so", "nvcuda.dll"], out IntPtr handle, out string loadReason))
        {
            IsAvailable = false;
            UnavailableReason = loadReason;
            return;
        }

        IntPtr? initAddress = DriverLoader.TryExport(handle, "cuInit");
        IntPtr? countAddress = DriverLoader.TryExport(handle, "cuDeviceGetCount");
        IntPtr? nameAddress = DriverLoader.TryExport(handle, "cuDeviceGetName");
        if (initAddress is null || countAddress is null || nameAddress is null)
        {
            IsAvailable = false;
            UnavailableReason = "libcuda is missing required exports (cuInit/cuDeviceGetCount/cuDeviceGetName)";
            return;
        }

        CuInitDelegate cuInit = Marshal.GetDelegateForFunctionPointer<CuInitDelegate>(initAddress.Value);
        CuDeviceGetCountDelegate getCount = Marshal.GetDelegateForFunctionPointer<CuDeviceGetCountDelegate>(countAddress.Value);
        CuDeviceGetNameDelegate getName = Marshal.GetDelegateForFunctionPointer<CuDeviceGetNameDelegate>(nameAddress.Value);
        CuDeviceTotalMemDelegate? totalMem = ResolveTotalMem(handle);
        CuDeviceGetAttributeDelegate? getAttribute = ResolveGetAttribute(handle);

        int status = cuInit(0);
        if (status != CuSuccess)
        {
            IsAvailable = false;
            UnavailableReason = $"cuInit failed (CUresult {status}) — no usable NVIDIA driver/GPU";
            return;
        }

        status = getCount(out int count);
        if (status != CuSuccess)
        {
            IsAvailable = false;
            UnavailableReason = $"cuDeviceGetCount failed (CUresult {status})";
            return;
        }

        if (count <= 0)
        {
            IsAvailable = false;
            UnavailableReason = "driver loaded but reports no CUDA-capable devices";
            return;
        }

        List<GpuDeviceDescriptor?> built = new(count);
        for (int index = 0; index < count; index++)
        {
            built.Add(ProbeDevice(index, getName, totalMem, getAttribute));
        }

        _descriptors = [.. built];
        IsAvailable = true;
    }

    /// <inheritdoc />
    public GpuDeviceDescriptor? GetDescriptor(int index) =>
        index >= 0 && index < _descriptors.Length ? _descriptors[index] : null;

    /// <summary>cuDeviceTotalMem_v2 is the stable export; the pre-12.0 plain name is a fallback.</summary>
    private static CuDeviceTotalMemDelegate? ResolveTotalMem(IntPtr handle)
    {
        IntPtr? address = DriverLoader.TryExport(handle, "cuDeviceTotalMem_v2")
            ?? DriverLoader.TryExport(handle, "cuDeviceTotalMem");
        return address is IntPtr resolved
            ? Marshal.GetDelegateForFunctionPointer<CuDeviceTotalMemDelegate>(resolved)
            : null;
    }

    private static CuDeviceGetAttributeDelegate? ResolveGetAttribute(IntPtr handle) =>
        DriverLoader.TryExport(handle, "cuDeviceGetAttribute") is IntPtr address
            ? Marshal.GetDelegateForFunctionPointer<CuDeviceGetAttributeDelegate>(address)
            : null;

    private static GpuDeviceDescriptor? ProbeDevice(
        int index,
        CuDeviceGetNameDelegate getName,
        CuDeviceTotalMemDelegate? totalMem,
        CuDeviceGetAttributeDelegate? getAttribute)
    {
        string? name = QueryName(index, getName);
        if (name is null)
        {
            return null;
        }

        ulong vramBytes = 0;
        if (totalMem is not null && totalMem(out UIntPtr bytes, index) == CuSuccess)
        {
            vramBytes = (ulong)bytes;
        }

        int? major = QueryAttribute(index, getAttribute, AttrComputeCapabilityMajor);
        int? minor = QueryAttribute(index, getAttribute, AttrComputeCapabilityMinor);

        return new GpuDeviceDescriptor
        {
            Vendor = GpuVendor.Cuda,
            Index = index,
            Name = name,
            VramBytes = vramBytes,
            MultiprocessorCount = QueryAttribute(index, getAttribute, AttrMultiprocessorCount),
            ComputeCapability = major is int majorValue && minor is int minorValue ? (majorValue, minorValue) : null,
        };
    }

    private static string? QueryName(int device, CuDeviceGetNameDelegate getName)
    {
        byte[] buffer = new byte[MaxNameLength];
        GCHandle pinned = GCHandle.Alloc(buffer, GCHandleType.Pinned);
        try
        {
            IntPtr pointer = pinned.AddrOfPinnedObject();
            // No length argument: stop at the driver's NUL terminator instead of
            // carrying the fixed buffer's trailing zeros into the name.
            return getName(pointer, MaxNameLength, device) == CuSuccess
                ? Marshal.PtrToStringAnsi(pointer)
                : null;
        }
        finally
        {
            pinned.Free();
        }
    }

    private static int? QueryAttribute(int device, CuDeviceGetAttributeDelegate? getAttribute, int attribute) =>
        getAttribute is not null && getAttribute(out int value, attribute, device) == CuSuccess ? value : null;
}