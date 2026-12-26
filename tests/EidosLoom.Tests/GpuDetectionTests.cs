using EidosLoom.Gpu;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk F — GPU device detection: CUDA (driver API) and ROCm/HIP (runtime API) probes
/// with graceful degradation to the CPU backend (G1). The real-probe facts must hold on
/// machines with and without GPU runtimes installed — no GPU present ⇒ unavailable plus
/// a human-readable reason, never an exception.
/// </summary>
public class GpuDetectionTests
{
    /// <summary>Deterministic stand-in for a probed runtime.</summary>
    private sealed class FakeGpuRuntime(GpuVendor vendor, bool available, int deviceCount, string? reason = null) : IGpuRuntime
    {
        public GpuVendor Vendor { get; } = vendor;
        public bool IsAvailable { get; } = available;
        public string? UnavailableReason { get; } = reason;
        public int DeviceCount { get; } = deviceCount;

        public GpuDeviceDescriptor? GetDescriptor(int index) =>
            index >= 0 && index < DeviceCount
                ? new GpuDeviceDescriptor
                {
                    Vendor = vendor,
                    Index = index,
                    Name = $"fake-{vendor}-{index}",
                    VramBytes = 8UL << 30,
                }
                : null;
    }

    [Fact]
    public void SelectRuntime_PrefersCudaOverRocm_RegardlessOfOrder()
    {
        IGpuRuntime cuda = new FakeGpuRuntime(GpuVendor.Cuda, true, 1);
        IGpuRuntime rocm = new FakeGpuRuntime(GpuVendor.Rocm, true, 1);
        Assert.Same(cuda, GpuDetector.SelectRuntime([rocm, cuda]));
        Assert.Same(cuda, GpuDetector.SelectRuntime([cuda, rocm]));
    }

    [Fact]
    public void SelectRuntime_FallsBackToRocmWhenCudaUnavailable()
    {
        IGpuRuntime cuda = new FakeGpuRuntime(GpuVendor.Cuda, false, 0, "libcuda.so.1 not found");
        IGpuRuntime rocm = new FakeGpuRuntime(GpuVendor.Rocm, true, 1);
        Assert.Same(rocm, GpuDetector.SelectRuntime([cuda, rocm]));
    }

    [Fact]
    public void SelectRuntime_ReturnsNullWhenNothingAvailable_CpuFallbackG1()
    {
        IGpuRuntime cuda = new FakeGpuRuntime(GpuVendor.Cuda, false, 0, "no driver");
        IGpuRuntime rocm = new FakeGpuRuntime(GpuVendor.Rocm, false, 0, "no runtime");
        Assert.Null(GpuDetector.SelectRuntime([cuda, rocm]));
    }

    [Fact]
    public void SelectRuntime_IgnoresNoneVendorCandidates()
    {
        IGpuRuntime none = new FakeGpuRuntime(GpuVendor.None, true, 1);
        Assert.Null(GpuDetector.SelectRuntime([none]));
    }

    [Fact]
    public void FakeRuntime_GetDescriptor_OutOfRange_ReturnsNull()
    {
        IGpuRuntime runtime = new FakeGpuRuntime(GpuVendor.Cuda, true, 2);
        Assert.NotNull(runtime.GetDescriptor(1));
        Assert.Null(runtime.GetDescriptor(2));
        Assert.Null(runtime.GetDescriptor(-1));
    }

    [Fact]
    public void CudaRuntime_RealProbe_NeverThrows()
    {
        CudaRuntime runtime = new(); // must not throw on machines without libcuda/nvcuda.dll
        if (runtime.IsAvailable)
        {
            Assert.True(runtime.DeviceCount > 0);
            Assert.Null(runtime.UnavailableReason);
            for (int i = 0; i < runtime.DeviceCount; i++)
            {
                GpuDeviceDescriptor? d = runtime.GetDescriptor(i);
                Assert.NotNull(d);
                Assert.Equal(GpuVendor.Cuda, d.Vendor);
                Assert.False(string.IsNullOrWhiteSpace(d.Name));
            }
        }
        else
        {
            Assert.False(string.IsNullOrEmpty(runtime.UnavailableReason));
            Assert.Equal(0, runtime.DeviceCount);
        }
    }

    [Fact]
    public void RocmRuntime_RealProbe_NeverThrows()
    {
        RocmRuntime runtime = new(); // must not throw on machines without libamdhip64/amdhip64.dll
        if (runtime.IsAvailable)
        {
            Assert.True(runtime.DeviceCount > 0);
            Assert.Null(runtime.UnavailableReason);
            for (int i = 0; i < runtime.DeviceCount; i++)
            {
                GpuDeviceDescriptor? d = runtime.GetDescriptor(i);
                Assert.NotNull(d);
                Assert.Equal(GpuVendor.Rocm, d.Vendor);
                Assert.False(string.IsNullOrWhiteSpace(d.Name));
            }
        }
        else
        {
            Assert.False(string.IsNullOrEmpty(runtime.UnavailableReason));
            Assert.Equal(0, runtime.DeviceCount);
        }
    }

    [Fact]
    public void DescribeAll_NeverThrows_AndDescriptorsAreSane()
    {
        IReadOnlyList<GpuDeviceDescriptor> all = GpuDetector.DescribeAll();
        foreach (GpuDeviceDescriptor d in all)
        {
            Assert.NotEqual(GpuVendor.None, d.Vendor);
            Assert.False(string.IsNullOrWhiteSpace(d.Name));
        }
    }

    [Fact]
    public void PreferredRuntime_IsNullOrAvailable()
    {
        IGpuRuntime? preferred = GpuDetector.PreferredRuntime;
        Assert.True(preferred is null || preferred.IsAvailable);
    }
}