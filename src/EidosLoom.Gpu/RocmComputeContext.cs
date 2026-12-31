using System.Runtime.InteropServices;
using System.Text;

namespace EidosLoom.Gpu;

/// <summary>
/// A bound ROCm/HIP compute context (chunk M): device memory, hiprtc JIT module loading,
/// and kernel launches re-bind the device per call (hipSetDevice), so many concurrent
/// sessions can share one context safely. HIP source is compiled at runtime by the
/// user-installed hiprtc — auto-targeting the current AMD GPU — so nothing native is bundled
/// and no offline ROCm toolkit is required. This is the AMD counterpart of
/// <see cref="GpuComputeContext"/>; the two are independent (a machine prefers one runtime).
/// </summary>
public sealed class RocmComputeContext : IDisposable
{
    private readonly RocmDriverApi.RocmFunctions _api;
    private readonly Lazy<UIntPtr> _sgemmFunction;
    private readonly Lazy<UIntPtr> _lnFunction;
    private readonly Lazy<UIntPtr> _rmsNormFunction;
    private readonly Lazy<UIntPtr> _softmaxFunction;
    private readonly Lazy<UIntPtr> _geluFunction;
    private readonly Lazy<UIntPtr> _embeddingFunction;
    private readonly Lazy<UIntPtr> _ropeFunction;
    private readonly Lazy<UIntPtr> _argMaxFunction;
    private readonly Lazy<UIntPtr> _convSameFunction;
    private readonly Lazy<UIntPtr> _convTransposeStridedFunction;
    private readonly Lazy<UIntPtr> _linearResampleFunction;
    private readonly Lazy<UIntPtr> _areaResampleFunction;
    private readonly Lazy<UIntPtr> _matMulTransposedBFunction;
    private readonly Lazy<UIntPtr> _biasAddFunction;
    private readonly Lazy<UIntPtr> _scaleFunction;
    private readonly Lazy<UIntPtr> _affine2Function;
    private readonly Lazy<UIntPtr> _headGatherFunction;
    private readonly Lazy<UIntPtr> _headScatterFunction;
    private readonly Lazy<UIntPtr> _copyBlockFunction;
    private readonly List<UIntPtr> _loadedModules = [];
    private readonly object _moduleLock = new();
    private bool _disposed;

    /// <summary>Vendor of the runtime backing this context.</summary>
    public GpuVendor Vendor { get; } = GpuVendor.Rocm;

    /// <summary>Descriptor of the device the context is bound to.</summary>
    public GpuDeviceDescriptor Device { get; }

    /// <summary>Zero-based device index within the runtime.</summary>
    public int DeviceIndex { get; }

    internal RocmDriverApi.RocmFunctions Api => _api;

    private RocmComputeContext(RocmDriverApi.RocmFunctions api, GpuDeviceDescriptor device, int deviceIndex)
    {
        _api = api;
        Device = device;
        DeviceIndex = deviceIndex;
        _sgemmFunction = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.SgemmF32Nn, "sgemm_f32_nn"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _lnFunction = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.LnF32, "ln_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _rmsNormFunction = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.RmsNormF32, "rmsnorm_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _softmaxFunction = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.SoftmaxRowsF32, "softmax_rows_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _geluFunction = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.GeluF32, "gelu_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _embeddingFunction = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.EmbeddingGather, "embedding_gather"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _ropeFunction = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.RopeApply, "rope_apply"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _argMaxFunction = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.ArgMaxRows, "argmax_rows"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _convSameFunction = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.Conv1dSameF32, "conv1d_same_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _convTransposeStridedFunction = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.ConvTranspose1dStridedF32, "conv_transpose1d_strided_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _linearResampleFunction = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.InterpolateLinearF32, "interpolate_linear_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _areaResampleFunction = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.InterpolateAreaF32, "interpolate_area_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _matMulTransposedBFunction = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.MatMulTransposedBF32, "matmul_transposed_b_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _biasAddFunction = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.BiasAddF32, "bias_add_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _scaleFunction = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.ScaleF32, "scale_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _affine2Function = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.Affine2F32, "affine2_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _headGatherFunction = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.HeadGatherF32, "head_gather_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _headScatterFunction = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.HeadScatterF32, "head_scatter_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _copyBlockFunction = new Lazy<UIntPtr>(
            () => LoadKernel(HipSources.CopyBlockF32, "copy_block_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
    }

    /// <summary>
    /// Creates a context on the preferred runtime's AMD device, or returns null with a
    /// human-readable reason. Never throws — the detection contract carries over.
    /// </summary>
    public static RocmComputeContext? TryCreate(out string? reason, int deviceIndex = 0)
    {
        reason = null;
        IGpuRuntime? runtime = GpuDetector.PreferredRuntime;
        if (runtime is null)
        {
            reason = "no GPU runtime detected — the CPU backend (G1) stays in charge";
            return null;
        }

        if (runtime.Vendor != GpuVendor.Rocm)
        {
            reason = $"ROCm compute offload requires an AMD ROCm/HIP runtime, but the preferred runtime is {runtime.Vendor}";
            return null;
        }

        if (!RocmDriverApi.TryResolve(out RocmDriverApi.RocmFunctions api, out string apiReason))
        {
            reason = apiReason;
            return null;
        }

        if (deviceIndex < 0 || deviceIndex >= runtime.DeviceCount)
        {
            reason = $"device index {deviceIndex} out of range (the runtime reports {runtime.DeviceCount} device(s))";
            return null;
        }

        GpuDeviceDescriptor? device = runtime.GetDescriptor(deviceIndex);
        if (device is null)
        {
            reason = $"device {deviceIndex} could not be probed";
            return null;
        }

        try
        {
            // hipInit is idempotent and already ran during detection; calling it again keeps
            // the context self-sufficient even if it is ever created outside the detector path.
            if (api.HipInit is { } hipInit)
            {
                int initStatus = hipInit(0);
                if (initStatus != 0)
                {
                    reason = $"hipInit failed ({DescribeError(api, initStatus)})";
                    return null;
                }
            }

            int status = api.HipSetDevice(deviceIndex);
            if (status != 0)
            {
                reason = $"hipSetDevice failed ({DescribeError(api, status)})";
                return null;
            }

            return new RocmComputeContext(api, device, deviceIndex);
        }
        catch (Exception ex)
        {
            reason = $"context creation failed: {ex.Message}";
            return null;
        }
    }

    /// <summary>
    /// Binds this context to the calling thread. Every operation does this first —
    /// cheap, and it makes a shared context safe across concurrent sessions.
    /// </summary>
    public void Bind()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int status = _api.HipSetDevice(DeviceIndex);
        if (status != 0)
        {
            throw new InvalidOperationException($"hipSetDevice failed ({DescribeError(_api, status)})");
        }
    }

    /// <summary>Blocks until all prior work on this context has completed.</summary>
    public void Synchronize()
    {
        Bind();
        int status = _api.HipDeviceSynchronize();
        if (status != 0)
        {
            throw new InvalidOperationException($"hipDeviceSynchronize failed ({DescribeError(_api, status)})");
        }
    }

    internal UIntPtr SgemmFunction => _sgemmFunction.Value;

    internal UIntPtr LnFunction => _lnFunction.Value;

    internal UIntPtr RmsNormFunction => _rmsNormFunction.Value;

    internal UIntPtr SoftmaxFunction => _softmaxFunction.Value;

    internal UIntPtr GeluFunction => _geluFunction.Value;

    internal UIntPtr EmbeddingFunction => _embeddingFunction.Value;

    internal UIntPtr RopeFunction => _ropeFunction.Value;

    internal UIntPtr ArgMaxFunction => _argMaxFunction.Value;

    internal UIntPtr ConvSameFunction => _convSameFunction.Value;

    internal UIntPtr ConvTransposeStridedFunction => _convTransposeStridedFunction.Value;

    internal UIntPtr LinearResampleFunction => _linearResampleFunction.Value;

    internal UIntPtr AreaResampleFunction => _areaResampleFunction.Value;

    internal UIntPtr MatMulTransposedBFunction => _matMulTransposedBFunction.Value;

    internal UIntPtr BiasAddFunction => _biasAddFunction.Value;

    internal UIntPtr ScaleFunction => _scaleFunction.Value;

    internal UIntPtr Affine2Function => _affine2Function.Value;

    internal UIntPtr HeadGatherFunction => _headGatherFunction.Value;

    internal UIntPtr HeadScatterFunction => _headScatterFunction.Value;

    internal UIntPtr CopyBlockFunction => _copyBlockFunction.Value;

    /// <summary>
    /// Compiles HIP source text through hiprtc and resolves <paramref name="kernelName"/> to a
    /// launchable function handle. No compile options are passed: hiprtc auto-targets the
    /// architecture of the current device (validated bit-exact on gfx1151). The loaded module
    /// is tracked so <see cref="Dispose"/> can release it.
    /// </summary>
    private UIntPtr LoadKernel(string hipSource, string kernelName)
    {
        Bind();

        byte[] source = Encoding.UTF8.GetBytes(hipSource + "\0");
        GCHandle pinnedSource = GCHandle.Alloc(source, GCHandleType.Pinned);
        byte[] nameBytes = Encoding.UTF8.GetBytes(kernelName + "\0");
        GCHandle pinnedName = GCHandle.Alloc(nameBytes, GCHandleType.Pinned);

        UIntPtr program = UIntPtr.Zero;
        try
        {
            int status = _api.HipRtcCreateProgram(
                out program,
                pinnedSource.AddrOfPinnedObject(),
                pinnedName.AddrOfPinnedObject(),
                0, IntPtr.Zero, IntPtr.Zero);
            if (status != 0)
            {
                throw new InvalidOperationException($"hiprtcCreateProgram failed (hiprtcResult {status})");
            }

            status = _api.HipRtcCompileProgram(program, 0, IntPtr.Zero);
            if (status != 0)
            {
                throw new InvalidOperationException(
                    $"hiprtcCompileProgram failed (hiprtcResult {status}). {ReadProgramLog(program)}");
            }

            status = _api.HipRtcGetCodeSize(program, out UIntPtr codeSize);
            if (status != 0)
            {
                throw new InvalidOperationException($"hiprtcGetCodeSize failed (hiprtcResult {status})");
            }

            byte[] code = new byte[checked((int)codeSize.ToUInt64())];
            GCHandle pinnedCode = GCHandle.Alloc(code, GCHandleType.Pinned);
            try
            {
                status = _api.HipRtcGetCode(program, pinnedCode.AddrOfPinnedObject());
                if (status != 0)
                {
                    throw new InvalidOperationException($"hiprtcGetCode failed (hiprtcResult {status})");
                }

                status = _api.HipModuleLoadData(out UIntPtr module, pinnedCode.AddrOfPinnedObject());
                if (status != 0)
                {
                    throw new InvalidOperationException($"hipModuleLoadData failed ({DescribeError(_api, status)})");
                }

                lock (_moduleLock)
                {
                    _loadedModules.Add(module);
                }

                status = _api.HipModuleGetFunction(out UIntPtr function, module, pinnedName.AddrOfPinnedObject());
                if (status != 0)
                {
                    throw new InvalidOperationException($"hipModuleGetFunction failed ({DescribeError(_api, status)})");
                }

                return function;
            }
            finally
            {
                pinnedCode.Free();
            }
        }
        finally
        {
            if (program != UIntPtr.Zero && _api.HipRtcDestroyProgram is { } destroyProgram)
            {
                destroyProgram(ref program);
            }

            pinnedName.Free();
            pinnedSource.Free();
        }
    }

    private string ReadProgramLog(UIntPtr program)
    {
        if (_api.HipRtcGetProgramLogSize is null || _api.HipRtcGetProgramLog is null)
        {
            return "(no compiler log available)";
        }

        try
        {
            _api.HipRtcGetProgramLogSize(program, out UIntPtr logSize);
            long size = checked((long)logSize.ToUInt64());
            if (size <= 1)
            {
                return "(empty compiler log)";
            }

            byte[] log = new byte[size];
            GCHandle pinned = GCHandle.Alloc(log, GCHandleType.Pinned);
            try
            {
                _api.HipRtcGetProgramLog(program, pinned.AddrOfPinnedObject());
                int end = Array.IndexOf(log, (byte)0);
                string text = end >= 0 ? Encoding.UTF8.GetString(log, 0, end) : Encoding.UTF8.GetString(log);
                return string.IsNullOrWhiteSpace(text) ? "(empty compiler log)" : text.Trim();
            }
            finally
            {
                pinned.Free();
            }
        }
        catch (Exception)
        {
            return "(compiler log unreadable)";
        }
    }

    internal static string DescribeError(RocmDriverApi.RocmFunctions api, int status)
    {
        if (api.HipGetErrorString is { } getErrorString)
        {
            IntPtr message = getErrorString(status);
            if (message != IntPtr.Zero)
            {
                string? text = Marshal.PtrToStringAnsi(message);
                if (!string.IsNullOrEmpty(text))
                {
                    return text;
                }
            }
        }

        return $"hipError_t {status}";
    }

    /// <summary>Releases the context (best effort; teardown must not crash shutdown).</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        try
        {
            Bind();
            foreach (UIntPtr module in _loadedModules)
            {
                _api.HipModuleUnload?.Invoke(module);
            }

            _loadedModules.Clear();
        }
        catch (Exception)
        {
            // Best-effort teardown.
        }
        finally
        {
            _disposed = true;
        }
    }
}