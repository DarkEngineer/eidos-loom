using System.Runtime.InteropServices;

namespace EidosLoom.Gpu;

/// <summary>
/// AMD ROCm HIP runtime (libamdhip64.so* / amdhip64.dll), probed via P/Invoke against
/// the user-installed runtime — no bundled binaries. Only version-stable entry points
/// are used (hipInit, hipGetDeviceCount, hipDeviceGetName, hipSetDevice, hipMemGetInfo):
/// the hipDeviceAttribute_t enum is renumbered across ROCm releases, so attribute
/// queries are intentionally skipped (MultiprocessorCount stays null) until G3 grounds
/// them per runtime version. Thread-safe: the probe runs once; descriptors immutable.
/// </summary>
public sealed class RocmRuntime : IGpuRuntime
{
    private const int HipSuccess = 0;
    private const int MaxNameLength = 256;

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int HipInitDelegate(uint flags);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int HipGetDeviceCountDelegate(out int count);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int HipDeviceGetNameDelegate(IntPtr name, int length, int device);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int HipSetDeviceDelegate(int device);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int HipMemGetInfoDelegate(out UIntPtr free, out UIntPtr total);

    private readonly GpuDeviceDescriptor?[] _descriptors = [];

    /// <inheritdoc />
    public GpuVendor Vendor => GpuVendor.Rocm;

    /// <inheritdoc />
    public bool IsAvailable { get; }

    /// <inheritdoc />
    public string? UnavailableReason { get; }

    /// <inheritdoc />
    public int DeviceCount => _descriptors.Length;

    /// <summary>Probes the HIP runtime once; never throws (missing runtime ⇒ unavailable).</summary>
    public RocmRuntime()
    {
        // ROCm is often installed under /opt/rocm/lib without being on the dynamic-loader
        // path, so after the bare sonames we also try the absolute location (no
        // LD_LIBRARY_PATH export required). .so.7 covers ROCm 7.x alongside .so.6/.so.5.
        if (!DriverLoader.TryLoad(
                [
                    "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so.5", "libamdhip64.so",
                    "/opt/rocm/lib/libamdhip64.so.7", "/opt/rocm/lib/libamdhip64.so",
                    "amdhip64.dll",
                ],
                out IntPtr handle,
                out string loadReason))
        {
            IsAvailable = false;
            UnavailableReason = loadReason;
            return;
        }

        IntPtr? initAddress = DriverLoader.TryExport(handle, "hipInit");
        IntPtr? countAddress = DriverLoader.TryExport(handle, "hipGetDeviceCount");
        IntPtr? nameAddress = DriverLoader.TryExport(handle, "hipDeviceGetName");
        if (initAddress is null || countAddress is null || nameAddress is null)
        {
            IsAvailable = false;
            UnavailableReason = "libamdhip64 is missing required exports (hipInit/hipGetDeviceCount/hipDeviceGetName)";
            return;
        }

        HipInitDelegate hipInit = Marshal.GetDelegateForFunctionPointer<HipInitDelegate>(initAddress.Value);
        HipGetDeviceCountDelegate getCount = Marshal.GetDelegateForFunctionPointer<HipGetDeviceCountDelegate>(countAddress.Value);
        HipDeviceGetNameDelegate getName = Marshal.GetDelegateForFunctionPointer<HipDeviceGetNameDelegate>(nameAddress.Value);
        HipSetDeviceDelegate? setDevice = DriverLoader.TryExport(handle, "hipSetDevice") is IntPtr setAddress
            ? Marshal.GetDelegateForFunctionPointer<HipSetDeviceDelegate>(setAddress)
            : null;
        HipMemGetInfoDelegate? memGetInfo = DriverLoader.TryExport(handle, "hipMemGetInfo") is IntPtr memAddress
            ? Marshal.GetDelegateForFunctionPointer<HipMemGetInfoDelegate>(memAddress)
            : null;

        int status = hipInit(0);
        if (status != HipSuccess)
        {
            IsAvailable = false;
            UnavailableReason = $"hipInit failed (hipError_t {status}) — no usable AMD GPU/ROCm runtime";
            return;
        }

        status = getCount(out int count);
        if (status != HipSuccess)
        {
            IsAvailable = false;
            UnavailableReason = $"hipGetDeviceCount failed (hipError_t {status})";
            return;
        }

        if (count <= 0)
        {
            IsAvailable = false;
            UnavailableReason = "runtime loaded but reports no HIP-capable devices";
            return;
        }

        List<GpuDeviceDescriptor?> built = new(count);
        for (int index = 0; index < count; index++)
        {
            built.Add(ProbeDevice(index, setDevice, getName, memGetInfo));
        }

        _descriptors = [.. built];
        IsAvailable = true;
    }

    /// <inheritdoc />
    public GpuDeviceDescriptor? GetDescriptor(int index) =>
        index >= 0 && index < _descriptors.Length ? _descriptors[index] : null;

    private static GpuDeviceDescriptor? ProbeDevice(
        int index,
        HipSetDeviceDelegate? setDevice,
        HipDeviceGetNameDelegate getName,
        HipMemGetInfoDelegate? memGetInfo)
    {
        // hipMemGetInfo reports the CURRENT device — select it first when available.
        setDevice?.Invoke(index);

        string? name = QueryName(index, getName);
        if (name is null)
        {
            return null;
        }

        ulong vramBytes = 0;
        if (memGetInfo is not null && memGetInfo(out _, out UIntPtr total) == HipSuccess)
        {
            vramBytes = (ulong)total;
        }

        return new GpuDeviceDescriptor
        {
            Vendor = GpuVendor.Rocm,
            Index = index,
            Name = name,
            VramBytes = vramBytes,
        };
    }

    private static string? QueryName(int device, HipDeviceGetNameDelegate getName)
    {
        byte[] buffer = new byte[MaxNameLength];
        GCHandle pinned = GCHandle.Alloc(buffer, GCHandleType.Pinned);
        try
        {
            IntPtr pointer = pinned.AddrOfPinnedObject();
            // No length argument: stop at the driver's NUL terminator instead of
            // carrying the fixed buffer's trailing zeros into the name.
            return getName(pointer, MaxNameLength, device) == HipSuccess
                ? Marshal.PtrToStringAnsi(pointer)
                : null;
        }
        finally
        {
            pinned.Free();
        }
    }
}