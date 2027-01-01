using System.Runtime.InteropServices;
using System.Text;

namespace EidosLoom.Gpu;

/// <summary>
/// A bound CUDA compute context (chunk G): device memory, PTX module loading, and kernel
/// launches re-bind the context per call (cuCtxSetCurrent), so many concurrent sessions
/// can share one context safely. ROCm compute offload is intentionally not created here
/// yet — kernel compilation needs a user-installed toolchain (ROCm: hipRTC) that no
/// testable machine has so far; TryCreate reports that plainly instead.
/// </summary>
public sealed class GpuComputeContext : IDisposable
{
    private readonly CudaDriverApi.ComputeFunctions _api;
    private readonly UIntPtr _context;
    private readonly Lazy<UIntPtr> _sgemmFunction;
    private readonly Lazy<UIntPtr> _sgemmFunctionTiled;
    private readonly Lazy<UIntPtr> _sgemmFunctionBatched;
    private readonly Lazy<UIntPtr> _lnFunction;
    private readonly Lazy<UIntPtr> _rmsNormFunction;
    private readonly Lazy<UIntPtr> _softmaxFunction;
    private readonly Lazy<UIntPtr> _geluFunction;
    private readonly Lazy<UIntPtr> _embeddingFunction;
    private readonly Lazy<UIntPtr> _ropeFunction;
    private readonly Lazy<UIntPtr> _argMaxFunction;
    private readonly Lazy<UIntPtr> _convSameFunction;
    private readonly Lazy<UIntPtr> _linearResampleFunction;
    private readonly Lazy<UIntPtr> _areaResampleFunction;
    private readonly Lazy<UIntPtr> _matMulTransposedBFunction;
    private readonly Lazy<UIntPtr> _matMulTransposedBTiledFunction;
    private readonly Lazy<UIntPtr> _qkvPrepFunction;
    private readonly Lazy<UIntPtr> _sgemmTnBatchedFunction;
    private readonly Lazy<UIntPtr> _headScatterAllFunction;
    private readonly Lazy<UIntPtr> _matMulTransposedBTiledDbFunction;
    private readonly Lazy<UIntPtr> _matMulTransposedBTiledW4Function;
    private readonly Lazy<UIntPtr> _convTransposeStridedFunction;
    private readonly Lazy<UIntPtr> _convStridedFunction;
    private readonly Lazy<UIntPtr> _biasAddFunction;
    private readonly Lazy<UIntPtr> _scaleFunction;
    private readonly Lazy<UIntPtr> _affine2Function;
    private readonly Lazy<UIntPtr> _headGatherFunction;
    private readonly Lazy<UIntPtr> _headScatterFunction;
    private readonly Lazy<UIntPtr> _copyBlockFunction;
    private bool _disposed;

    /// <summary>Vendor of the runtime backing this context.</summary>
    public GpuVendor Vendor { get; } = GpuVendor.Cuda;

    /// <summary>Descriptor of the device the context is bound to.</summary>
    public GpuDeviceDescriptor Device { get; }

    /// <summary>Zero-based device index within the runtime.</summary>
    public int DeviceIndex { get; }

    internal CudaDriverApi.ComputeFunctions Api => _api;

    private GpuComputeContext(CudaDriverApi.ComputeFunctions api, UIntPtr context, GpuDeviceDescriptor device, int deviceIndex)
    {
        _api = api;
        _context = context;
        Device = device;
        DeviceIndex = deviceIndex;
        _sgemmFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.SgemmF32Nn, "sgemm_f32_nn"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _sgemmFunctionTiled = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.SgemmF32NnTiled, "sgemm_f32_nn_tiled"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _sgemmFunctionBatched = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.SgemmF32NnBatched, "sgemm_f32_nn_batched"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _lnFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.LnF32, "ln_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _rmsNormFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.RmsNormF32, "rmsnorm_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _softmaxFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.SoftmaxRowsF32, "softmax_rows_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _geluFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.GeluF32, "gelu_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _embeddingFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.EmbeddingGather, "embedding_gather"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _ropeFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.RopeApply, "rope_apply"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _argMaxFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.ArgMaxRows, "argmax_rows"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _convSameFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.Conv1dSameF32, "conv1d_same_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _linearResampleFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.InterpolateLinearF32, "interpolate_linear_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _areaResampleFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.InterpolateAreaF32, "interpolate_area_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _matMulTransposedBFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.MatMulTransposedBF32, "matmul_transposed_b_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _matMulTransposedBTiledFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.MatMulTransposedBF32Tiled, "matmul_transposed_b_f32_tiled"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _qkvPrepFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.QkvPrepF32, "qkv_prep_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _sgemmTnBatchedFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.SgemmF32TnBatched, "sgemm_f32_tn_batched"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _headScatterAllFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.HeadScatterAllF32, "head_scatter_all_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _matMulTransposedBTiledDbFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.MatMulTransposedBF32TiledDb, "matmul_transposed_b_f32_tiled_db"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _matMulTransposedBTiledW4Function = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.MatMulTransposedBF32TiledW4, "matmul_transposed_b_f32_tiled_w4"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _convTransposeStridedFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.ConvTranspose1dStridedF32, "conv_transpose1d_strided_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _convStridedFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.Conv1dStridedF32, "conv1d_strided_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _biasAddFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.BiasAddF32, "bias_add_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _scaleFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.ScaleF32, "scale_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _affine2Function = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.Affine2F32, "affine2_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _headGatherFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.HeadGatherF32, "head_gather_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _headScatterFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.HeadScatterF32, "head_scatter_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
        _copyBlockFunction = new Lazy<UIntPtr>(
            () => LoadFunction(PtxSources.CopyBlockF32, "copy_block_f32"),
            LazyThreadSafetyMode.ExecutionAndPublication);
    }

    /// <summary>
    /// Creates a context on the preferred runtime's device, or returns null with a
    /// human-readable reason. Never throws — the detection contract carries over.
    /// </summary>
    public static GpuComputeContext? TryCreate(out string? reason, int deviceIndex = 0)
    {
        reason = null;
        IGpuRuntime? runtime = GpuDetector.PreferredRuntime;
        if (runtime is null)
        {
            reason = "no GPU runtime detected — the CPU backend (G1) stays in charge";
            return null;
        }

        if (runtime.Vendor != GpuVendor.Cuda)
        {
            reason = $"{runtime.Vendor} compute offload is pending — kernel compilation needs a user-installed toolchain (ROCm: hipRTC) that no testable machine has yet; ROCm stays detection-only for now";
            return null;
        }

        if (!CudaDriverApi.TryResolve(out CudaDriverApi.ComputeFunctions api, out string apiReason))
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
            int status = api.CtxCreate(out UIntPtr context, 0, deviceIndex);
            if (status != 0)
            {
                reason = $"cuCtxCreate failed ({DescribeError(api, status)})";
                return null;
            }

            return new GpuComputeContext(api, context, device, deviceIndex);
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
        int status = _api.CtxSetCurrent(_context);
        if (status != 0)
        {
            throw new InvalidOperationException($"cuCtxSetCurrent failed ({DescribeError(_api, status)})");
        }
    }

    /// <summary>Blocks until all prior work on this context has completed.</summary>
    public void Synchronize()
    {
        Bind();
        int status = _api.CtxSynchronize();
        if (status != 0)
        {
            throw new InvalidOperationException($"cuCtxSynchronize failed ({DescribeError(_api, status)})");
        }
    }

    internal UIntPtr SgemmFunction => _sgemmFunction.Value;

    internal UIntPtr SgemmFunctionTiled => _sgemmFunctionTiled.Value;

    internal UIntPtr SgemmFunctionBatched => _sgemmFunctionBatched.Value;

    internal UIntPtr LnFunction => _lnFunction.Value;

    internal UIntPtr RmsNormFunction => _rmsNormFunction.Value;

    internal UIntPtr SoftmaxFunction => _softmaxFunction.Value;

    internal UIntPtr GeluFunction => _geluFunction.Value;

    internal UIntPtr EmbeddingFunction => _embeddingFunction.Value;

    internal UIntPtr RopeFunction => _ropeFunction.Value;

    internal UIntPtr ArgMaxFunction => _argMaxFunction.Value;

    internal UIntPtr ConvSameFunction => _convSameFunction.Value;

    internal UIntPtr LinearResampleFunction => _linearResampleFunction.Value;

    internal UIntPtr AreaResampleFunction => _areaResampleFunction.Value;

    internal UIntPtr MatMulTransposedBFunction => _matMulTransposedBFunction.Value;

    internal UIntPtr MatMulTransposedBTiledFunction => _matMulTransposedBTiledFunction.Value;

    internal UIntPtr QkvPrepFunction => _qkvPrepFunction.Value;

    internal UIntPtr SgemmTnBatchedFunction => _sgemmTnBatchedFunction.Value;

    internal UIntPtr HeadScatterAllFunction => _headScatterAllFunction.Value;

    internal UIntPtr MatMulTransposedBTiledDbFunction => _matMulTransposedBTiledDbFunction.Value;

    internal UIntPtr MatMulTransposedBTiledW4Function => _matMulTransposedBTiledW4Function.Value;

    internal UIntPtr ConvTransposeStridedFunction => _convTransposeStridedFunction.Value;

    internal UIntPtr ConvStridedFunction => _convStridedFunction.Value;

    internal UIntPtr BiasAddFunction => _biasAddFunction.Value;

    internal UIntPtr ScaleFunction => _scaleFunction.Value;

    internal UIntPtr Affine2Function => _affine2Function.Value;

    internal UIntPtr HeadGatherFunction => _headGatherFunction.Value;

    internal UIntPtr HeadScatterFunction => _headScatterFunction.Value;

    internal UIntPtr CopyBlockFunction => _copyBlockFunction.Value;

    private UIntPtr LoadFunction(string ptx, string functionName)
    {
        Bind();

        // PTX is source text: the driver JIT-compiles it for the actual GPU at load time.
        byte[] image = Encoding.ASCII.GetBytes(ptx + "\0");
        GCHandle pinnedImage = GCHandle.Alloc(image, GCHandleType.Pinned);

        // When the driver's PTX compiler rejects the source, its exact complaint lands in
        // these logs instead of an opaque error code. CU_JIT_* constants grounded against
        // the official CUDA driver API documentation (TYPES group): INFO_LOG_BUFFER = 3,
        // INFO_LOG_BUFFER_SIZE_BYTES = 4, ERROR_LOG_BUFFER = 5, ERROR_LOG_BUFFER_SIZE_BYTES = 6.
        const int LogSize = 4096;
        byte[] infoLog = new byte[LogSize];
        byte[] errorLog = new byte[LogSize];
        GCHandle pinnedInfo = GCHandle.Alloc(infoLog, GCHandleType.Pinned);
        GCHandle pinnedError = GCHandle.Alloc(errorLog, GCHandleType.Pinned);

        try
        {
            unsafe
            {
                Span<uint> options = stackalloc uint[4];
                options[0] = 3;
                options[1] = 4;
                options[2] = 5;
                options[3] = 6;

                Span<uint> sizes = stackalloc uint[1];
                sizes[0] = LogSize;

                Span<nint> values = stackalloc nint[4];
                fixed (uint* optionsPin = options)
                fixed (uint* sizesPin = sizes)
                fixed (nint* valuesPin = values)
                {
                    values[0] = pinnedInfo.AddrOfPinnedObject();
                    values[1] = (IntPtr)sizesPin;
                    values[2] = pinnedError.AddrOfPinnedObject();
                    values[3] = (IntPtr)sizesPin;

                    int status = _api.ModuleLoadDataEx(
                        out UIntPtr module,
                        pinnedImage.AddrOfPinnedObject(),
                        4,
                        (IntPtr)optionsPin,
                        (IntPtr)valuesPin);
                    if (status != 0)
                    {
                        throw new InvalidOperationException(
                            $"cuModuleLoadDataEx failed ({DescribeError(_api, status)}). " +
                            $"JIT error log: {ReadLog(errorLog)}. JIT info log: {ReadLog(infoLog)}");
                    }

                    byte[] name = Encoding.ASCII.GetBytes(functionName + "\0");
                    GCHandle pinnedName = GCHandle.Alloc(name, GCHandleType.Pinned);
                    try
                    {
                        status = _api.ModuleGetFunction(out UIntPtr function, module, pinnedName.AddrOfPinnedObject());
                        if (status != 0)
                        {
                            throw new InvalidOperationException($"cuModuleGetFunction failed ({DescribeError(_api, status)})");
                        }

                        return function;
                    }
                    finally
                    {
                        pinnedName.Free();
                    }
                }
            }
        }
        finally
        {
            pinnedError.Free();
            pinnedInfo.Free();
            pinnedImage.Free();
        }
    }

    private static string ReadLog(byte[] buffer)
    {
        int end = Array.IndexOf(buffer, (byte)0);
        string text = end >= 0 ? Encoding.ASCII.GetString(buffer, 0, end) : Encoding.ASCII.GetString(buffer);
        return string.IsNullOrWhiteSpace(text) ? "(empty)" : text.Trim();
    }

    internal static string DescribeError(CudaDriverApi.ComputeFunctions api, int status)
    {
        if (api.GetErrorString is { } getErrorString && getErrorString(status, out IntPtr message) == 0)
        {
            string? text = Marshal.PtrToStringAnsi(message);
            if (!string.IsNullOrEmpty(text))
            {
                return text;
            }
        }

        return $"CUresult {status}";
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
            _api.CtxSetCurrent(_context);
            _api.CtxDestroy?.Invoke(_context);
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